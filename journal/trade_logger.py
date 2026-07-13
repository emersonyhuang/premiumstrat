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


def new_id() -> str:
    return uuid.uuid4().hex


class TradeLogger:
    def __init__(self, db_path: str | Path = "journal/trades.sqlite3"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(TRADES_SCHEMA)
        self._migrate_add_size_multiplier_column()
        self._conn.execute(DECISIONS_SCHEMA)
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
    ) -> None:
        if mode not in ("backtest", "paper"):
            raise ValueError(f"mode must be 'backtest' or 'paper', got {mode!r}")
        self._conn.execute(
            """
            INSERT INTO trades (
                trade_id, strategy, underlying, structure, entry_ts, expiration,
                strikes, entry_iv, entry_delta, credit_received, size_multiplier, mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def get_trades(self, mode: str | None = None) -> pd.DataFrame:
        query = "SELECT * FROM trades"
        params: tuple = ()
        if mode is not None:
            query += " WHERE mode = ?"
            params = (mode,)
        return pd.read_sql_query(query, self._conn, params=params)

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
