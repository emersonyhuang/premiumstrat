"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

SQLite-backed trade journal. Two tables:
  - trades: one row per position, entry through exit (schema fixed by the project spec).
  - decisions: an audit trail of every sizing decision, stop-loss trigger, and
    profit-target trigger, with the numeric inputs that drove it — auditability
    over cleverness, per risk/bankroll.py's design goal.

`mode` is always 'backtest' or 'paper', enforced by a CHECK constraint — there is no
'live' value anywhere in this schema.
"""
from __future__ import annotations

import csv
import json
import sqlite3
import uuid
from pathlib import Path

import pandas as pd

TRADES_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    strategy TEXT NOT NULL,
    underlying TEXT NOT NULL,
    structure TEXT NOT NULL,
    entry_ts TEXT NOT NULL,
    expiration TEXT,
    strikes TEXT,
    entry_iv REAL,
    entry_delta REAL,
    credit_received REAL,
    exit_ts TEXT,
    exit_price REAL,
    exit_reason TEXT,
    realized_pnl REAL,
    size_multiplier REAL DEFAULT 1.0,
    bpr REAL DEFAULT 0.0,
    run_id TEXT,
    legs_json TEXT,
    baseline_iv REAL,
    implied_move_pct REAL,
    entry_underlying_price REAL,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper'))
);
"""

DECISIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    trade_id TEXT,
    decision_type TEXT NOT NULL,
    inputs_json TEXT NOT NULL,
    outcome TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('backtest', 'paper'))
);
"""

# Generic, strategy-agnostic persistent state store (2026-08-30 -- see MEMORY
# earnings_premium_v2_composite_score_gating_fix.md's sibling finding: the
# recent-breach cooldown in strategies/earnings_premium_v2.py was PURE
# in-memory state, invisible to this journal, and therefore silently reset
# to empty on every paper-trading process restart -- every "paper earnings
# run" CLI invocation is a fresh OS process with a brand-new strategy object,
# unlike a backtest run's single long-lived process. This table exists so
# ANY strategy-level state that must survive a process restart has one place
# to live, instead of a one-off column bolted onto `trades` per state type
# (as `baseline_iv`/`implied_move_pct`/etc. were for open-position recovery
# above -- appropriate for per-position data that's naturally 1:1 with a
# trade row, but wrong for state like "N cooldown events remaining for this
# ticker" that has no associated trade_id at all once the position that
# triggered it has already closed).
#
# (ticker, state_type) is the natural key -- one strategy can track several
# INDEPENDENT kinds of per-ticker state (cooldown today; conceivably a
# richness-baseline override, a manual blocklist flag, or similar in the
# future) without them colliding. `state_value` is a JSON blob, not a bare
# scalar column, so a new state_type can carry whatever shape it needs
# without a schema migration -- see StateManager below.
#
# `expires_at`, deliberately: cooldown itself is EVENT-count-based (skip the
# next N earnings events for this ticker), not calendar-time-based -- there
# is no way to know in advance which future date the Nth event will land on,
# since earnings dates are irregular and not all known this far ahead. So
# `expires_at` is NOT how a cooldown row's lifetime is decided for that state
# type -- it's decremented and deleted once state_value's embedded count
# reaches zero (see StateManager.decrement_and_maybe_delete). The column
# still exists and is honored generically for any FUTURE state_type that
# genuinely is calendar-bound (e.g. a temporary manual override good until a
# specific date) -- StateManager.load_active already filters expired rows
# out by expires_at when it's set, so a future caller gets that behavior for
# free without this table needing another migration.
STRATEGY_STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS earnings_strategy_state (
    ticker TEXT NOT NULL,
    state_type TEXT NOT NULL,
    state_value TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    PRIMARY KEY (ticker, state_type)
);
"""


def new_id() -> str:
    return uuid.uuid4().hex


class TradeLogger:
    def __init__(self, db_path: str | Path = "journal/trades.sqlite3"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(TRADES_SCHEMA)
        self._migrate_add_size_multiplier_column()
        self._migrate_add_bpr_column()
        self._migrate_add_run_id_column()
        self._migrate_add_legs_json_column()
        self._migrate_add_earnings_state_columns()
        self._conn.execute(DECISIONS_SCHEMA)
        self._conn.execute(STRATEGY_STATE_SCHEMA)
        self._conn.commit()

    def _migrate_add_size_multiplier_column(self) -> None:
        """
        A trades.sqlite3 file created before size_multiplier existed won't get
        it from CREATE TABLE IF NOT EXISTS (that's a no-op once the table
        already exists) — add it here so older on-disk journals keep working.
        """
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        if "size_multiplier" not in columns:
            self._conn.execute("ALTER TABLE trades ADD COLUMN size_multiplier REAL DEFAULT 1.0")
            self._conn.commit()

    def _migrate_add_bpr_column(self) -> None:
        """Same reasoning as _migrate_add_size_multiplier_column, for the bpr column."""
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        if "bpr" not in columns:
            self._conn.execute("ALTER TABLE trades ADD COLUMN bpr REAL DEFAULT 0.0")
            self._conn.commit()

    def _migrate_add_run_id_column(self) -> None:
        """Same reasoning as _migrate_add_size_multiplier_column, for the run_id column.
        Rows written before this migration (or by callers that never pass run_id, e.g.
        paper trading -- see BacktestEngine vs PaperEngine's docstrings) get NULL, which
        is the correct "not part of any isolated backtest evaluation" value, not a bug."""
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        if "run_id" not in columns:
            self._conn.execute("ALTER TABLE trades ADD COLUMN run_id TEXT")
            self._conn.commit()

    def _migrate_add_legs_json_column(self) -> None:
        """
        Same reasoning as _migrate_add_size_multiplier_column, for the
        legs_json column. Rows written before this migration (or by any caller
        that doesn't pass `legs`) get NULL here -- the `strikes` column alone
        (bare numbers, no call_put/side/qty) isn't enough to tell a short put
        from a long protective wing, so callers that need to faithfully
        reconstruct an open position's legs (see execution/state_recovery.py)
        must treat a NULL/missing legs_json row as unrecoverable, not guess.
        """
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        if "legs_json" not in columns:
            self._conn.execute("ALTER TABLE trades ADD COLUMN legs_json TEXT")
            self._conn.commit()

    def _migrate_add_earnings_state_columns(self) -> None:
        """
        Same reasoning as _migrate_add_size_multiplier_column, for
        baseline_iv/implied_move_pct/entry_underlying_price. Added specifically
        so strategies.earnings_premium.EarningsPosition can be reconstructed
        exactly on paper-trading state recovery -- without these, a restarted
        process has no faithful way to know the pre-event baseline IV or
        implied move an already-open earnings straddle was sized against, the
        same "lossy bare data" problem legs_json was added to solve for legs
        (see execution/state_recovery.py's module docstring). Rows written
        before this migration (or by ETF-premium trades, which don't use these
        fields at all) get NULL.
        """
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        for column in ("baseline_iv", "implied_move_pct", "entry_underlying_price"):
            if column not in columns:
                self._conn.execute(f"ALTER TABLE trades ADD COLUMN {column} REAL")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TradeLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- trades -------------------------------------------------------------

    def record_entry(
        self,
        trade_id: str,
        strategy: str,
        underlying: str,
        structure: str,
        entry_ts: str,
        expiration: str | None,
        strikes: list,
        entry_iv: float | None,
        entry_delta: float | None,
        credit_received: float | None,
        mode: str,
        size_multiplier: float = 1.0,
        bpr: float = 0.0,
        run_id: str | None = None,
        legs: list[dict] | None = None,
        baseline_iv: float | None = None,
        implied_move_pct: float | None = None,
        entry_underlying_price: float | None = None,
    ) -> None:
        """
        `legs`, if given, is a list of {"call_put", "side", "strike", "qty"}
        dicts (see risk.bankroll.Leg) persisted as legs_json -- structured
        enough to rebuild a TradeProposal's legs faithfully later (see
        execution/state_recovery.py), unlike `strikes` (bare numbers only,
        kept for backward-compat/human-readable display). Optional so every
        existing caller/test that only passes `strikes` keeps working; a row
        without `legs` simply can't be used to resume an open position later.

        `baseline_iv`/`implied_move_pct`/`entry_underlying_price` are used
        only by strategies.earnings_premium.EarningsPosition -- persisted so
        an open earnings position can be reconstructed exactly on paper-
        trading state recovery (see execution/earnings_state_recovery.py)
        instead of guessed at. NULL for ETF-premium trades, which don't use them.
        """
        if mode not in ("backtest", "paper"):
            raise ValueError(f"mode must be 'backtest' or 'paper', got {mode!r}")
        self._conn.execute(
            """
            INSERT INTO trades (
                trade_id, strategy, underlying, structure, entry_ts, expiration,
                strikes, entry_iv, entry_delta, credit_received, size_multiplier, bpr, run_id, legs_json,
                baseline_iv, implied_move_pct, entry_underlying_price, mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade_id,
                strategy,
                underlying,
                structure,
                entry_ts,
                expiration,
                json.dumps(strikes),
                entry_iv,
                entry_delta,
                credit_received,
                size_multiplier,
                bpr,
                run_id,
                json.dumps(legs) if legs is not None else None,
                baseline_iv,
                implied_move_pct,
                entry_underlying_price,
                mode,
            ),
        )
        self._conn.commit()

    def record_exit(
        self,
        trade_id: str,
        exit_ts: str,
        exit_price: float,
        exit_reason: str,
        realized_pnl: float,
    ) -> None:
        cur = self._conn.execute(
            """
            UPDATE trades
            SET exit_ts = ?, exit_price = ?, exit_reason = ?, realized_pnl = ?
            WHERE trade_id = ?
            """,
            (exit_ts, exit_price, exit_reason, realized_pnl, trade_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"No trade with trade_id={trade_id!r} to record an exit for")
        self._conn.commit()

    def get_trades(self, mode: str | None = None, run_id: str | None = None) -> pd.DataFrame:
        query = "SELECT * FROM trades"
        clauses = []
        params: list = []
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        return pd.read_sql_query(query, self._conn, params=tuple(params))

    def get_open_trades(self, mode: str | None = None) -> pd.DataFrame:
        """
        Rows with no exit_ts yet -- see execution/state_recovery.py, which
        uses this (mode='paper') to rebuild PaperEngine/EtfPremiumStrategy
        state after a process restart, since neither lives anywhere else
        between separate CLI invocations of this project's paper-trading commands.
        """
        query = "SELECT * FROM trades WHERE exit_ts IS NULL"
        params: list = []
        if mode is not None:
            query += " AND mode = ?"
            params.append(mode)
        return pd.read_sql_query(query, self._conn, params=tuple(params))

    def get_run_ids(self, mode: str | None = None) -> pd.DataFrame:
        """
        Lists every distinct backtest run_id present in the journal (most recent
        first, by entry_ts), with row counts and date range -- lets you find the
        run_id for a specific backtest invocation without guessing. Paper trades
        (run_id IS NULL, since paper trading accumulates continuously rather than
        being scoped to one isolated evaluation -- see BacktestEngine vs
        PaperEngine) are excluded.
        """
        query = """
            SELECT run_id, COUNT(*) AS trade_count, MIN(entry_ts) AS earliest_entry, MAX(entry_ts) AS latest_entry
            FROM trades
            WHERE run_id IS NOT NULL
        """
        params: list = []
        if mode is not None:
            query += " AND mode = ?"
            params.append(mode)
        query += " GROUP BY run_id ORDER BY latest_entry DESC"
        return pd.read_sql_query(query, self._conn, params=tuple(params))

    def export_trades_csv(self, path: str | Path, mode: str | None = None) -> None:
        df = self.get_trades(mode=mode)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)

    # -- decisions (audit trail) ---------------------------------------------

    def record_decision(
        self,
        decision_type: str,
        inputs: dict,
        outcome: str,
        mode: str,
        ts: str,
        trade_id: str | None = None,
        decision_id: str | None = None,
    ) -> str:
        if mode not in ("backtest", "paper"):
            raise ValueError(f"mode must be 'backtest' or 'paper', got {mode!r}")
        decision_id = decision_id or new_id()
        self._conn.execute(
            """
            INSERT INTO decisions (decision_id, ts, trade_id, decision_type, inputs_json, outcome, mode)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (decision_id, ts, trade_id, decision_type, json.dumps(inputs), outcome, mode),
        )
        self._conn.commit()
        return decision_id

    def get_decisions(self, mode: str | None = None, trade_id: str | None = None) -> pd.DataFrame:
        query = "SELECT * FROM decisions"
        clauses = []
        params: list = []
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if trade_id is not None:
            clauses.append("trade_id = ?")
            params.append(trade_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        return pd.read_sql_query(query, self._conn, params=tuple(params))

    # -- generic strategy state (cooldowns and any future persisted state) --

    def save_state(
        self, ticker: str, state_type: str, value: dict, now_ts: str, expires_at: str | None = None
    ) -> None:
        """
        Upsert one (ticker, state_type) row. `value` is any JSON-serializable
        dict -- callers own its shape entirely; this table never inspects it.
        `now_ts` is caller-supplied (not `datetime.now()` read here) so tests
        can pin exact timestamps and so backtest callers can stamp it with
        simulated `as_of_date` instead of wall-clock time, keeping this table
        usable identically in both modes -- same discipline every other
        `record_*` method in this class already follows (see `record_entry`'s
        caller-supplied `entry_ts`).
        """
        created_at = now_ts
        existing = self._conn.execute(
            "SELECT created_at FROM earnings_strategy_state WHERE ticker = ? AND state_type = ?",
            (ticker, state_type),
        ).fetchone()
        if existing is not None:
            created_at = existing[0]
        self._conn.execute(
            """
            INSERT INTO earnings_strategy_state (ticker, state_type, state_value, created_at, updated_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, state_type) DO UPDATE SET
                state_value = excluded.state_value,
                updated_at = excluded.updated_at,
                expires_at = excluded.expires_at
            """,
            (ticker, state_type, json.dumps(value), created_at, now_ts, expires_at),
        )
        self._conn.commit()

    def delete_state(self, ticker: str, state_type: str) -> None:
        self._conn.execute(
            "DELETE FROM earnings_strategy_state WHERE ticker = ? AND state_type = ?", (ticker, state_type)
        )
        self._conn.commit()

    def load_state(self, state_type: str, now_ts: str | None = None) -> pd.DataFrame:
        """
        Every row for `state_type`. When `now_ts` is given, rows whose
        `expires_at` is set AND has already passed (`expires_at <= now_ts`,
        plain ISO-string comparison -- both are always written in the same
        `date.isoformat()`/`datetime.isoformat()` format elsewhere in this
        project) are excluded -- rows with expires_at IS NULL never expire by
        this mechanism (see STRATEGY_STATE_SCHEMA's comment: cooldown's own
        expiry is count-based, not date-based, and always leaves expires_at
        NULL, so this filter is a no-op for cooldown rows specifically and
        only matters for a future calendar-bound state_type).
        """
        query = "SELECT * FROM earnings_strategy_state WHERE state_type = ?"
        params: list = [state_type]
        if now_ts is not None:
            query += " AND (expires_at IS NULL OR expires_at > ?)"
            params.append(now_ts)
        return pd.read_sql_query(query, self._conn, params=tuple(params))

    def delete_expired_state(self, now_ts: str) -> int:
        """Purges every row (any state_type) whose expires_at has passed. Returns the row count deleted."""
        cur = self._conn.execute(
            "DELETE FROM earnings_strategy_state WHERE expires_at IS NOT NULL AND expires_at <= ?", (now_ts,)
        )
        self._conn.commit()
        return cur.rowcount
