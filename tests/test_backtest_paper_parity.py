"""
Backtest-vs-paper state-transition parity harness (2026-08-30 Phase 0 audit
deliverable). Scope, stated plainly: this verifies that the ONE thing that
was ever actually different between backtest and paper mode -- cooldown
state transitions across a process boundary -- now produces IDENTICAL
decisions in both "shapes" of execution. It does not re-derive general
BacktestEngine-vs-PaperEngine fill/sizing/P&L parity, which was already true
by construction before this fix (both engines drive the exact same
strategy.on_bar/build_entry_proposal/size_earnings_entry code -- see
backtest/engine.py's own module docstring -- and only differ at the
fill/journal-write layer, a distinction this module doesn't touch).

The harness runs the SAME scripted sequence of (day, ticker, event) through
two drivers:

  - `run_backtest_shaped`: ONE strategy object, constructed once, driven
    across every day in the sequence -- exactly what BacktestEngine does
    (one long-lived process, one Python object, for the whole run).
  - `run_paper_shaped`: a BRAND NEW strategy object every single day, wired
    to a StateManager bound to a SHARED TradeLogger/database -- exactly what
    happens between two separate `paper earnings run` CLI invocations (one
    fresh OS process per day).

Both drivers are handed the identical script and produce a day-by-day
outcome log. `assert_parity` diffs the two logs and raises with a readable
mismatch report (ticker/day/expected/actual) if they ever disagree -- this
IS the "mismatch report" deliverable, surfaced as a normal assertion failure
rather than a separate generated file, so it shows up directly in pytest
output.
"""
from __future__ import annotations

from datetime import date, timedelta

import config
from execution.strategy_state import StateManager
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import StubEarningsCalendarProvider
from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy


class _NullDataSource:
    """build_entry_proposal is never actually reached in this harness's script
    (every ticker is always in cooldown by construction -- see the scripted
    sequence below) -- this fixture exists only so the strategy can be
    constructed; any real data-source call would indicate the script drifted
    from its intended "cooldown always short-circuits first" shape."""

    def __getattr__(self, name):
        def _boom(*args, **kwargs):
            raise AssertionError(f"parity script should never reach data_source.{name}")
        return _boom


def _outcome_for(strategy, ticker: str, as_of: date) -> str:
    """Runs one candidate evaluation and returns a compact outcome string --
    either the cooldown-skip outcome, or 'not_in_cooldown' if it fell through
    (which the exploding data source would then turn into a real exception --
    the script below is built so this branch is never actually exercised,
    same reasoning as _NullDataSource's docstring)."""
    remaining_before = strategy._cooldown_remaining.get(ticker, 0)
    if remaining_before <= 0:
        return "not_in_cooldown"
    strategy.build_entry_proposal(ticker, as_of, as_of + timedelta(days=1))
    return strategy.decision_log[-1]["outcome"]


def run_backtest_shaped(script: list[tuple[date, str, str | None]]) -> list[str]:
    """`script` entries are (day, ticker, breach_ticker_or_None) -- on days
    where breach_ticker is not None, that ticker's cooldown is armed (as if
    _manage_exits had just booked a breach_exit for it) BEFORE evaluating the
    day's candidate. Returns one outcome string per script entry."""
    strategy = EarningsPremiumV2Strategy(_NullDataSource(), StubEarningsCalendarProvider({}))
    outcomes = []
    for day, ticker, breach_ticker in script:
        strategy._last_as_of_date = day
        if breach_ticker is not None:
            strategy._on_position_closed(breach_ticker, "breach_exit", -1000.0)
        outcomes.append(_outcome_for(strategy, ticker, day))
    return outcomes


def run_paper_shaped(script: list[tuple[date, str, str | None]], tmp_path) -> list[str]:
    """Same script, but a brand-new strategy object every day (sharing one
    on-disk database via a StateManager) -- the actual shape of separate
    `paper earnings run` CLI invocations."""
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)
    outcomes = []
    try:
        for day, ticker, breach_ticker in script:
            strategy = EarningsPremiumV2Strategy(
                _NullDataSource(), StubEarningsCalendarProvider({}), cooldown_sink=state_manager.make_cooldown_sink()
            )
            state_manager.rebuild(strategy, now_ts=day.isoformat())
            strategy._last_as_of_date = day
            if breach_ticker is not None:
                strategy._on_position_closed(breach_ticker, "breach_exit", -1000.0)
            outcomes.append(_outcome_for(strategy, ticker, day))
    finally:
        logger.close()
    return outcomes


def assert_parity(script, backtest_outcomes, paper_outcomes) -> None:
    mismatches = [
        f"  day {i} ({d.isoformat()}, ticker={t}): backtest={b!r} paper={p!r}"
        for i, ((d, t, _), b, p) in enumerate(zip(script, backtest_outcomes, paper_outcomes))
        if b != p
    ]
    if mismatches:
        raise AssertionError("Backtest/paper state-transition parity mismatch:\n" + "\n".join(mismatches))


# -- scripts --------------------------------------------------------------------------


def _cooldown_lifecycle_script() -> list[tuple[date, str, str | None]]:
    """One ticker (XYZ), one breach, then evaluated on each of its next
    EARNINGS_V2_COOLDOWN_EVENTS+1 earnings events (quarterly-spaced, as a real
    calendar would be) -- the exact scenario this whole fix is about."""
    assert config.EARNINGS_V2_COOLDOWN_EVENTS == 3, "script assumes the live default of 3 events"
    base = date(2025, 1, 30)
    script = [(base, "XYZ", "XYZ")]  # day 0: breach fires AND XYZ is itself the candidate evaluated
    for q in range(1, 5):  # 4 more quarterly events: 3 should be skipped, the 4th should not be
        script.append((base + timedelta(days=91 * q), "XYZ", None))
    return script


def _multi_ticker_interleaved_script() -> list[tuple[date, str, str | None]]:
    """Two independent tickers with staggered breaches -- proves cooldown
    state doesn't cross-contaminate between tickers in either driver."""
    assert config.EARNINGS_V2_COOLDOWN_EVENTS == 3
    base = date(2025, 3, 1)
    return [
        (base, "AAA", "AAA"),
        (base + timedelta(days=10), "BBB", "BBB"),
        (base + timedelta(days=91), "AAA", None),
        (base + timedelta(days=95), "BBB", None),
        (base + timedelta(days=182), "AAA", None),
        (base + timedelta(days=186), "BBB", None),
        (base + timedelta(days=273), "AAA", None),  # AAA's cooldown should have just expired
        (base + timedelta(days=277), "BBB", None),  # BBB's cooldown should have just expired
    ]


def test_parity_cooldown_lifecycle(tmp_path):
    script = _cooldown_lifecycle_script()
    backtest_outcomes = run_backtest_shaped(script)
    paper_outcomes = run_paper_shaped(script, tmp_path)

    # The whole point of this fix: BEFORE it, paper_outcomes would have been
    # ["cooldown_skipped", "not_in_cooldown", "not_in_cooldown", "not_in_cooldown", "not_in_cooldown"]
    # (a fresh, cooldown-blind strategy object every single day) while
    # backtest_outcomes was already correct. Assert both are now identical
    # AND assert the actual expected shape, so a future regression that made
    # BOTH drivers wrong in the same way wouldn't slip past parity alone.
    # day0 (breach arms at 3, then immediately evaluated -> decrements to 2,
    # skipped) + 3 more skips (q1: 2->1, q2: 1->0) then clears from q3 onward.
    assert backtest_outcomes == ["cooldown_skipped", "cooldown_skipped", "cooldown_skipped", "not_in_cooldown", "not_in_cooldown"]
    assert_parity(script, backtest_outcomes, paper_outcomes)


def test_parity_multi_ticker_interleaved(tmp_path):
    script = _multi_ticker_interleaved_script()
    backtest_outcomes = run_backtest_shaped(script)
    paper_outcomes = run_paper_shaped(script, tmp_path)
    assert_parity(script, backtest_outcomes, paper_outcomes)
    # AAA's window: skip, skip, skip, then clear on the 4th post-breach event.
    assert [o for i, o in enumerate(backtest_outcomes) if script[i][1] == "AAA"] == [
        "cooldown_skipped", "cooldown_skipped", "cooldown_skipped", "not_in_cooldown",
    ]


def test_assert_parity_actually_detects_a_real_mismatch():
    """Sanity-checks the harness itself: assert_parity must fail loudly on a
    genuine disagreement, not just always pass silently."""
    import pytest

    script = [(date(2025, 1, 1), "XYZ", None)]
    with pytest.raises(AssertionError, match="parity mismatch"):
        assert_parity(script, ["cooldown_skipped"], ["not_in_cooldown"])
