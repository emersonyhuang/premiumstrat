"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Generic, future-proof persistence layer for strategy-level state that must
survive a process restart -- built 2026-08-30 specifically to fix the
recent-breach cooldown's silent live/paper inertness (see MEMORY
earnings_premium_v2_composite_score_gating_fix.md and this module's own
STATE_AUDIT.md for the full finding), but deliberately NOT cooldown-specific
at its core: `StateManager.save`/`load`/`delete`/`purge_expired` operate on
any `(ticker, state_type, value_dict)` triple, backed by
journal.trade_logger.TradeLogger's `earnings_strategy_state` table. A future
strategy-state need (a manual ticker blocklist, a temporary richness-baseline
override, anything else that must outlive one process) plugs in by choosing a
new `state_type` string and calling save/load directly -- no schema
migration, no changes to this file, no changes to BacktestEngine/PaperEngine.

Why this lives in `execution/`, not `strategies/`: mirrors
execution/earnings_state_recovery.py's existing separation -- strategy
modules describe WHAT decisions to make; this module (like that one) is
solely concerned with HOW state gets in and out of durable storage, so a
strategy class never needs to import journal.trade_logger directly. The
strategy instead receives a plain callback (see `make_cooldown_sink` below)
and calls it when its own in-memory state changes; StateManager owns every
detail of how that gets persisted.

Backtest vs paper parity, by construction, not by testing alone: a
BacktestEngine run never constructs a StateManager at all (the CLI layer
simply doesn't pass one) -- a strategy with no cooldown_sink behaves EXACTLY
as it always has, keeping cooldown state purely in the one long-lived Python
process's memory for the run's whole duration, which is already correct
there (see strategies/earnings_premium_v2.py's own docstring on why that's
sufficient in backtest mode). Paper mode passes a real StateManager bound to
the same trades.sqlite3 the run's PaperEngine already writes to. Both modes
run the identical build_entry_proposal/_on_position_closed code path; the
only difference is whether cooldown changes ALSO get written through to a
row that survives process exit. tests/test_strategy_state.py's restart-
simulation tests are the automated proof this equivalence actually holds,
not just an architectural claim.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from journal.trade_logger import TradeLogger

logger = logging.getLogger(__name__)

COOLDOWN_STATE_TYPE = "recent_breach_cooldown"


@dataclass
class StateRebuildSummary:
    cooldowns_restored: dict[str, int] = field(default_factory=dict)
    state_errors: list[str] = field(default_factory=list)  # rows that existed but couldn't be parsed -- see rebuild()


class StateManager:
    """
    Thin wrapper around TradeLogger's earnings_strategy_state table. One
    instance is bound to one TradeLogger (hence one trades.sqlite3 file) --
    construct alongside the TradeLogger the same way PaperEngine/BacktestEngine
    already are (see alpha_bot_engine.py's cmd_paper_earnings_run).
    """

    def __init__(self, trade_logger: TradeLogger):
        self.logger = trade_logger

    def save(self, ticker: str, state_type: str, value: dict, now_ts: str, expires_at: str | None = None) -> None:
        self.logger.save_state(ticker, state_type, value, now_ts, expires_at=expires_at)

    def load(self, state_type: str, now_ts: str | None = None) -> dict[str, dict]:
        """{ticker: value_dict} for every non-expired row of this state_type. A row whose
        state_value isn't valid JSON is skipped (logged, not raised) -- see rebuild()'s
        `state_errors`, the corrupted-state case the restart-simulation tests cover."""
        import json

        df = self.logger.load_state(state_type, now_ts=now_ts)
        result: dict[str, dict] = {}
        for _, row in df.iterrows():
            try:
                result[row["ticker"]] = json.loads(row["state_value"])
            except (TypeError, ValueError) as exc:
                logger.warning("Corrupted state row skipped: ticker=%s state_type=%s: %s", row["ticker"], state_type, exc)
        return result

    def delete(self, ticker: str, state_type: str) -> None:
        self.logger.delete_state(ticker, state_type)

    def purge_expired(self, now_ts: str) -> int:
        return self.logger.delete_expired_state(now_ts)

    # -- cooldown-specific convenience (the one state_type that exists today) --

    def make_cooldown_sink(self) -> Callable[[str, int, str], None]:
        """
        Returns a closure `(ticker, events_remaining, as_of_iso) -> None` --
        pass this as EarningsPremiumV2Strategy's `cooldown_sink` constructor
        arg. Deletes the row once events_remaining hits 0 rather than storing
        a 0 (matches _cooldown_remaining's own in-memory convention of "no
        entry == not in cooldown" -- see build_entry_proposal's `.get(ticker, 0)`).
        Deliberately a closure, not a bound method the strategy calls directly
        on a StateManager instance, so the strategy module never needs to
        import this one at all -- it only ever sees a plain callable.
        """
        def _sink(ticker: str, events_remaining: int, as_of_iso: str) -> None:
            if events_remaining <= 0:
                self.delete(ticker, COOLDOWN_STATE_TYPE)
            else:
                self.save(ticker, COOLDOWN_STATE_TYPE, {"events_remaining": events_remaining}, now_ts=as_of_iso)
        return _sink

    def rebuild(self, strategy, now_ts: str | None = None) -> StateRebuildSummary:
        """
        Call once, immediately after constructing a fresh strategy instance
        and BEFORE its first on_bar/build_entry_proposal call of a (re)started
        process -- mirrors execution/earnings_state_recovery.py's
        rebuild_paper_state_earnings, which this is meant to run alongside,
        not replace (that function still owns open_positions/cumulative_*;
        this owns cooldown and any future strategy_state.py-backed state).

        `now_ts`, if given, filters out any row whose (calendar-bound, not
        cooldown's own) expires_at has already passed -- see StateManager's
        module docstring and STRATEGY_STATE_SCHEMA's comment for why cooldown
        rows never actually use expires_at today.

        Mutates `strategy._cooldown_remaining` directly (same pattern
        rebuild_paper_state_earnings already uses for strategy.open_positions
        etc.) rather than going through a strategy method -- there is no
        cooldown-specific method on the strategy to call TO; the dict is the
        state.
        """
        summary = StateRebuildSummary()
        raw = self.load(COOLDOWN_STATE_TYPE, now_ts=now_ts)
        for ticker, blob in raw.items():
            try:
                remaining = int(blob["events_remaining"])
            except (KeyError, TypeError, ValueError) as exc:
                summary.state_errors.append(f"{ticker}: malformed cooldown state {blob!r} ({exc})")
                continue
            if remaining > 0:
                strategy._cooldown_remaining[ticker] = remaining
                summary.cooldowns_restored[ticker] = remaining
        return summary
