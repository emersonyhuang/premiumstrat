"""
Restart-simulation tests for execution/strategy_state.py -- the fix for the
2026-08-30 audit finding that strategies.earnings_premium_v2's recent-breach
cooldown was pure in-memory state, silently reset to empty on every real
paper-trading process restart (see that module's own docstring for the full
finding, and execution/strategy_state.py's module docstring for the fix).

These tests deliberately simulate a process restart by constructing a BRAND
NEW EarningsPremiumV2Strategy instance against the SAME underlying
TradeLogger/database -- exactly what happens between two separate
`paper earnings run` CLI invocations -- rather than calling methods
repeatedly on one long-lived object (which is what a backtest run does, and
which was never the bug: see test_backtest_style_persistence_never_needed
below for that contrast made explicit).
"""
from __future__ import annotations

from datetime import date

import config
from execution.strategy_state import COOLDOWN_STATE_TYPE, StateManager
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import StubEarningsCalendarProvider
from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy


class _ExplodingDataSource:
    """Raises if ANY method is actually called -- proves a cooldown-skipped candidate
    short-circuits before touching data, same fixture tests/test_earnings_premium_v2.py uses."""

    def __getattr__(self, name):
        def _boom(*args, **kwargs):
            raise AssertionError(f"cooldown should have skipped before calling data_source.{name}")
        return _boom


def _new_strategy(state_manager: StateManager) -> EarningsPremiumV2Strategy:
    """Simulates 'a fresh process starts a new paper-trading cycle' -- a brand
    new strategy object, wired to the SAME state_manager/database a prior
    (now-destroyed) process would have used."""
    return EarningsPremiumV2Strategy(
        _ExplodingDataSource(), StubEarningsCalendarProvider({}), cooldown_sink=state_manager.make_cooldown_sink()
    )


# -- single restart -----------------------------------------------------------------


def test_single_restart_restores_an_armed_cooldown(tmp_path):
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)

    # Cycle 1: a position breaches, arming a 3-event cooldown.
    strategy1 = _new_strategy(state_manager)
    strategy1._last_as_of_date = date(2025, 6, 2)
    strategy1._on_position_closed("XYZ", "breach_exit", -5000.0)
    assert strategy1._cooldown_remaining["XYZ"] == config.EARNINGS_V2_COOLDOWN_EVENTS

    # Process "restarts": a brand new strategy object, no in-memory carryover at all.
    strategy2 = _new_strategy(state_manager)
    assert strategy2._cooldown_remaining == {}  # nothing survives without an explicit rebuild call

    summary = state_manager.rebuild(strategy2, now_ts="2025-06-03")
    assert strategy2._cooldown_remaining["XYZ"] == config.EARNINGS_V2_COOLDOWN_EVENTS
    assert summary.cooldowns_restored == {"XYZ": config.EARNINGS_V2_COOLDOWN_EVENTS}
    assert summary.state_errors == []

    # And the restored cooldown actually SKIPS a real candidate -- not just a
    # dict value that happens to be right but is never actually consulted.
    result = strategy2.build_entry_proposal("XYZ", date(2025, 6, 5), date(2025, 6, 6))
    assert result is None
    assert strategy2.decision_log[-1]["outcome"] == "cooldown_skipped"

    logger.close()


def test_single_restart_with_no_persisted_state_is_a_clean_noop(tmp_path):
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)
    strategy = _new_strategy(state_manager)

    summary = state_manager.rebuild(strategy, now_ts="2025-06-03")

    assert summary.cooldowns_restored == {}
    assert summary.state_errors == []
    assert strategy._cooldown_remaining == {}
    logger.close()


# -- multiple restarts, decrementing correctly across each one ----------------------


def test_multiple_restarts_decrement_the_persisted_count_correctly(tmp_path):
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)

    strategy = _new_strategy(state_manager)
    strategy._last_as_of_date = date(2025, 1, 1)
    strategy._on_position_closed("XYZ", "breach_exit", -1000.0)  # arms at EARNINGS_V2_COOLDOWN_EVENTS (3)
    assert config.EARNINGS_V2_COOLDOWN_EVENTS == 3, "test assumes the live default of 3 events"

    expected_after_each_restart = [2, 1, 0]
    for i, expected in enumerate(expected_after_each_restart):
        # Simulate a fresh process for each of the ticker's next 3 earnings events.
        fresh = _new_strategy(state_manager)
        state_manager.rebuild(fresh, now_ts=f"2025-0{i + 2}-01")
        result = fresh.build_entry_proposal("XYZ", date(2025, i + 2, 1), date(2025, i + 2, 2))
        assert result is None, f"restart {i}: should still be skipped by cooldown"
        assert fresh.decision_log[-1]["outcome"] == "cooldown_skipped"
        if expected > 0:
            assert fresh._cooldown_remaining["XYZ"] == expected
        else:
            assert "XYZ" not in fresh._cooldown_remaining  # fully consumed, row deleted

    # A 4th restart, AFTER the cooldown fully expired, must fall through to
    # real evaluation (hits the exploding data source) -- proves it doesn't
    # resurrect or get stuck at 0 forever.
    final = _new_strategy(state_manager)
    state_manager.rebuild(final, now_ts="2025-05-01")
    assert final._cooldown_remaining == {}
    import pytest
    with pytest.raises(AssertionError, match="cooldown should have skipped"):
        final.build_entry_proposal("XYZ", date(2025, 5, 1), date(2025, 5, 2))

    logger.close()


def test_cooldown_expires_correctly_row_is_deleted_not_left_at_zero(tmp_path):
    """The 'expired cooldown' case, stated the way the task asked for it:
    once the persisted count reaches zero, the row itself is gone from the
    table -- not present-with-value-zero. Verified directly against the
    table, not just the in-memory dict."""
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)
    state_manager.save("XYZ", COOLDOWN_STATE_TYPE, {"events_remaining": 1}, now_ts="2025-01-01")

    strategy = _new_strategy(state_manager)
    state_manager.rebuild(strategy, now_ts="2025-01-02")
    strategy.build_entry_proposal("XYZ", date(2025, 1, 2), date(2025, 1, 3))  # decrements 1 -> 0

    remaining_rows = logger.load_state(COOLDOWN_STATE_TYPE)
    assert remaining_rows.empty, "the row must be deleted once events_remaining hits 0, not stored as 0"
    logger.close()


# -- corrupted / missing state -------------------------------------------------------


def test_corrupted_state_row_is_skipped_not_raised(tmp_path):
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)
    # Directly write a malformed row -- valid JSON but missing the expected key.
    state_manager.save("BADTICK", COOLDOWN_STATE_TYPE, {"unexpected_shape": True}, now_ts="2025-01-01")
    state_manager.save("GOODTICK", COOLDOWN_STATE_TYPE, {"events_remaining": 2}, now_ts="2025-01-01")

    strategy = _new_strategy(state_manager)
    summary = state_manager.rebuild(strategy, now_ts="2025-01-02")

    assert "BADTICK" not in strategy._cooldown_remaining
    assert strategy._cooldown_remaining["GOODTICK"] == 2
    assert len(summary.state_errors) == 1
    assert "BADTICK" in summary.state_errors[0]
    logger.close()


def test_corrupted_json_row_is_skipped_not_raised(tmp_path):
    """Same as above, but the state_value column itself isn't valid JSON at all
    (e.g. hand-edited or written by a future incompatible version) -- exercises
    StateManager.load's own try/except, not rebuild's key-lookup guard."""
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    logger._conn.execute(
        "INSERT INTO earnings_strategy_state (ticker, state_type, state_value, created_at, updated_at, expires_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("MALFORMED", COOLDOWN_STATE_TYPE, "{not valid json", "2025-01-01", "2025-01-01", None),
    )
    logger._conn.commit()
    state_manager = StateManager(logger)

    strategy = _new_strategy(state_manager)
    summary = state_manager.rebuild(strategy, now_ts="2025-01-02")

    assert "MALFORMED" not in strategy._cooldown_remaining
    assert strategy._cooldown_remaining == {}
    assert summary.cooldowns_restored == {}
    logger.close()


# -- generic expires_at filtering (for a future calendar-bound state_type) ----------


def test_generic_expires_at_filtering_excludes_past_rows(tmp_path):
    """Cooldown itself never sets expires_at (see STRATEGY_STATE_SCHEMA's
    comment -- it's event-count-based, not date-based), but the underlying
    StateManager.load/save machinery supports calendar-bound expiry generically
    for any FUTURE state_type. Verified directly here since nothing in the
    live strategy exercises it yet."""
    logger = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    state_manager = StateManager(logger)
    state_manager.save("XYZ", "some_future_state_type", {"flag": True}, now_ts="2025-01-01", expires_at="2025-01-05")

    still_active = state_manager.load("some_future_state_type", now_ts="2025-01-03")
    assert "XYZ" in still_active

    after_expiry = state_manager.load("some_future_state_type", now_ts="2025-01-06")
    assert "XYZ" not in after_expiry

    unfiltered = state_manager.load("some_future_state_type")  # no now_ts -- returns everything regardless of age
    assert "XYZ" in unfiltered
    logger.close()


# -- proves the backtest path never needed any of this in the first place -----------


def test_backtest_style_persistence_never_needed(tmp_path):
    """
    Contrast case: a strategy constructed with NO cooldown_sink (exactly how
    every backtest script in this project constructs EarningsPremiumV2Strategy)
    behaves identically to before this fix -- purely in-memory, correct for
    the entire duration of one long-lived process, no database involved at all.
    This is not a bug fix target; it documents that the fix is additive and
    doesn't change backtest behavior.
    """
    strategy = EarningsPremiumV2Strategy(_ExplodingDataSource(), StubEarningsCalendarProvider({}))
    assert strategy.cooldown_sink is None
    strategy._last_as_of_date = date(2025, 1, 1)
    strategy._on_position_closed("XYZ", "breach_exit", -1000.0)
    assert strategy._cooldown_remaining["XYZ"] == config.EARNINGS_V2_COOLDOWN_EVENTS
    # Same object, same process, same run -- exactly a backtest's shape.
    result = strategy.build_entry_proposal("XYZ", date(2025, 1, 2), date(2025, 1, 3))
    assert result is None
    assert strategy.decision_log[-1]["outcome"] == "cooldown_skipped"
