"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
from datetime import date, timedelta

import pandas as pd
import pytest

import config
from backtest.engine import BacktestEngine
from gateway.chain_parser import CHAIN_COLUMNS
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import (
    EarningsPremiumStrategy,
    StubEarningsCalendarProvider,
    check_iv_crush_exit,
    check_time_stop,
    decide_exit,
    implied_move_pct,
    is_breach,
    sanity_check_implied_move,
    should_hold_for_crush,
)


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


# -- pure decision functions ------------------------------------------------------


def test_implied_move_pct_basic():
    assert implied_move_pct(straddle_mid=10.0, underlying_price=100.0) == pytest.approx(0.10)


def test_implied_move_pct_zero_price_is_nan():
    import math

    assert math.isnan(implied_move_pct(10.0, 0.0))


def test_sanity_check_implied_move_passes_without_history():
    assert sanity_check_implied_move(0.02, []) is True


def test_sanity_check_implied_move_rejects_collapsed_implied_move():
    # implied move is far below the historical average -> looks stale/mispriced
    assert sanity_check_implied_move(0.01, [0.08, 0.09, 0.07], min_ratio=0.5) is False


def test_sanity_check_implied_move_passes_reasonable_implied_move():
    assert sanity_check_implied_move(0.07, [0.08, 0.09, 0.07], min_ratio=0.5) is True


def test_is_breach_true_when_realized_exceeds_implied():
    assert is_breach(realized_move_pct=0.12, implied_move_pct_=0.08, breach_multiplier=1.0) is True


def test_is_breach_false_when_realized_within_implied():
    assert is_breach(realized_move_pct=0.05, implied_move_pct_=0.08, breach_multiplier=1.0) is False


def test_should_hold_for_crush_true_within_threshold():
    assert should_hold_for_crush(realized_move_pct=0.08, implied_move_pct_=0.08, crush_wait_threshold=1.1) is True


def test_should_hold_for_crush_false_beyond_threshold():
    assert should_hold_for_crush(realized_move_pct=0.10, implied_move_pct_=0.08, crush_wait_threshold=1.1) is False


def test_check_iv_crush_exit_true_when_crushed_to_baseline():
    assert check_iv_crush_exit(current_iv=0.32, baseline_iv=0.30, pct=0.10) is True


def test_check_iv_crush_exit_false_when_still_elevated():
    assert check_iv_crush_exit(current_iv=0.50, baseline_iv=0.30, pct=0.10) is False


def test_check_time_stop():
    assert check_time_stop(elapsed_minutes=90, max_hold_minutes=90) is True
    assert check_time_stop(elapsed_minutes=89, max_hold_minutes=90) is False


# -- decide_exit branching (the four documented outcomes) -------------------------


def test_decide_exit_breach_takes_priority_over_everything():
    reason = decide_exit(
        realized_move_pct=0.15, implied_move_pct_=0.08, current_iv=0.10, baseline_iv=0.30, elapsed_minutes=5
    )
    assert reason == "breach_exit"


def test_decide_exit_iv_crush_when_holding_and_crushed():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.31, baseline_iv=0.30, elapsed_minutes=30
    )
    assert reason == "iv_crush_exit"


def test_decide_exit_time_stop_when_holding_and_not_crushed_but_time_elapsed():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=95
    )
    assert reason == "time_stop"


def test_decide_exit_none_when_still_within_hold_window_and_not_crushed():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=10
    )
    assert reason is None


# -- strategy integration (on_bar entry + exit) -----------------------------------


def _chain_row(strike, call_put, delta, mid=5.0, oi=200, vol=50, dte=1):
    spread = mid * 0.02
    return {
        "code": f"FAKE.{call_put}.{strike}", "strike": strike, "call_put": call_put,
        "bid": round(mid - spread, 2), "ask": round(mid + spread, 2), "mid": mid, "last": mid,
        "iv": 0.40, "delta": delta, "gamma": 0.02, "theta": -0.05, "vega": 0.1,
        "open_interest": oi, "volume": vol, "dte": dte,
    }


def _atm_straddle_chain():
    rows = [_chain_row(100.0, "CALL", 0.50), _chain_row(100.0, "PUT", -0.50)]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


class FakeDataSource:
    def __init__(self, spot_by_date, chain, historical_iv_level=None):
        self.spot_by_date = spot_by_date
        self.chain = chain
        self.historical_iv_level = historical_iv_level

    def get_spot(self, ticker, quote_date):
        return self.spot_by_date[quote_date]

    def get_chain(self, ticker, expiration, quote_date, strikes=None):
        return self.chain

    def get_iv_series(self, ticker):
        if self.historical_iv_level is None:
            raise LookupError("no historical IV configured for this fake data source")
        dates = pd.bdate_range(end=min(self.spot_by_date) - timedelta(days=1), periods=10)
        return pd.Series(self.historical_iv_level, index=dates)


def test_scan_and_enter_opens_position_for_tonights_candidate(logger):
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar)

    strategy.on_bar(engine, day1)

    assert "XYZ" in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 1
    assert trades.iloc[0]["structure"] == "short_straddle"


def test_scan_and_enter_respects_max_names_per_night(monkeypatch, logger):
    monkeypatch.setattr(config, "EARNINGS_MAX_NAMES_PER_NIGHT", 1)
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["AAA", "BBB"]})
    strategy = EarningsPremiumStrategy(ds, calendar)

    strategy.on_bar(engine, day1)

    assert len(strategy.open_positions) == 1


def test_manage_exits_breach_closes_position_immediately(logger):
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    # big overnight move -> breach vs the straddle's implied move
    ds = FakeDataSource({day1: 100.0, day2: 130.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar)

    strategy.on_bar(engine, day1)
    assert "XYZ" in strategy.open_positions

    strategy.on_bar(engine, day2)

    assert "XYZ" not in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    closed = trades[trades["exit_ts"].notna()]
    assert closed.iloc[0]["exit_reason"] == "breach_exit"


def test_manage_exits_holds_position_when_within_move_and_not_crushed(monkeypatch, logger):
    # The spec's IV-crush/time-stop rules are written for intraday polling
    # (default max hold: 90 minutes); on_bar only advances once per calendar
    # day, so one day already exceeds that under default config. Widen the
    # time-stop for this test so the "still holding" branch is reachable at
    # daily granularity — see the module docstring's documented limitation.
    monkeypatch.setattr(config, "EARNINGS_MAX_HOLD_MINUTES", 4 * 24 * 60)
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    # tiny move, and historical (pre-event) IV well below the chain's current
    # event-elevated IV -> not yet crushed back down -> should keep holding
    ds = FakeDataSource({day1: 100.0, day2: 100.5}, _atm_straddle_chain(), historical_iv_level=0.25)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar)

    strategy.on_bar(engine, day1)
    strategy.on_bar(engine, day2)

    assert "XYZ" in strategy.open_positions
