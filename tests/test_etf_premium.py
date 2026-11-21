"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
from backtest.data_loader import DataNotFoundError
from backtest.engine import BacktestEngine
from gateway.chain_parser import CHAIN_COLUMNS
from journal.trade_logger import TradeLogger
from risk import position_sizing, vrp_sizing
from strategies import vrp_screen
from strategies.etf_premium import (
    EtfPremiumState,
    EtfPremiumStrategy,
    StubMacroCalendarProvider,
    TranchePlan,
    next_weekly_expiration,
)


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


def _chain_row(strike, call_put, delta, mid=2.0, oi=500, vol=100, dte=7):
    spread = mid * 0.02
    return {
        "code": f"FAKE.{call_put}.{strike}",
        "strike": strike,
        "call_put": call_put,
        "bid": round(mid - spread, 2),
        "ask": round(mid + spread, 2),
        "mid": mid,
        "last": mid,
        "iv": 0.18,
        "delta": delta,
        "gamma": 0.01,
        "theta": -0.02,
        "vega": 0.05,
        "open_interest": oi,
        "volume": vol,
        "dte": dte,
    }


def _standard_chain():
    rows = [
        _chain_row(520.0, "CALL", 0.20),
        _chain_row(480.0, "PUT", -0.20),
        _chain_row(540.0, "CALL", 0.05, mid=0.30),  # deep-OTM wings realistically price far below the short legs
        _chain_row(460.0, "PUT", -0.05, mid=0.30),
    ]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


class FakeDataSource:
    def __init__(self, price_series, iv_series, chain):
        self.price_series = price_series
        self.iv_series = iv_series
        self.chain = chain

    def get_price_series(self, ticker):
        # Matches HistoricalDataSource's real contract: DataNotFoundError for
        # a ticker with no ingested data, not a bare KeyError.
        if ticker not in self.price_series:
            raise DataNotFoundError(f"No price history for {ticker!r} in this FakeDataSource")
        return self.price_series[ticker]

    def get_iv_series(self, ticker):
        if ticker not in self.iv_series:
            raise DataNotFoundError(f"No IV history for {ticker!r} in this FakeDataSource")
        return self.iv_series[ticker]

    def get_spot(self, ticker, quote_date):
        s = self.price_series[ticker]
        s = s[s.index <= pd.Timestamp(quote_date)]
        return float(s.iloc[-1])

    def get_chain(self, ticker, expiration, quote_date, strikes=None):
        return self.chain


def _price_series(n, start_price=500.0, daily_sigma=0.003, seed=1, start="2024-01-02"):
    rng = np.random.default_rng(seed)
    log_rets = rng.normal(0.0, daily_sigma, n)
    prices = start_price * np.exp(np.cumsum(log_rets))
    return pd.Series(prices, index=pd.bdate_range(start=start, periods=n))


def _flat_iv(n, level=0.20, start="2024-01-02"):
    return pd.Series(level, index=pd.bdate_range(start=start, periods=n))


def _iv_series_high_history_recent_step_down(n, historical_level=0.35, current_level=0.25, step_at=270, start="2024-01-02"):
    """
    IV history that's *elevated* throughout (so mean_vrp > 0 against quiet
    realized vol, and iv_percentile at `current_level` is low relative to its
    own history) while still being high enough vs. quiet realized vol for
    VRP_Spread to land in the dynamic-sizing 3x/iron-condor band at `current_level`.
    A flat IV series fails this: it always sits at its own 100th percentile.
    """
    series = pd.Series(historical_level, index=pd.bdate_range(start=start, periods=n))
    series.iloc[step_at:] = current_level
    return series


# -- screen_universe --------------------------------------------------------------


def test_screen_universe_skips_ticker_without_ingested_iv_data(monkeypatch, caplog):
    from strategies.etf_premium import EtfPremiumStrategy as EPS

    monkeypatch.setattr(config, "ETF_BASKET", ["SPY", "IWM"])

    # IWM has no iv_series entry at all -> FakeDataSource.get_iv_series raises
    # DataNotFoundError, matching HistoricalDataSource's real contract for a
    # ticker whose IV hasn't been ingested yet (see backtest.data_loader.
    # ingest_ibkr_output) -- screen_universe must skip it, not crash.
    prices = {"SPY": _price_series(300), "IWM": _price_series(300, seed=2)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    with caplog.at_level("DEBUG", logger=EPS.__module__):
        screen = strategy.screen_universe(as_of_date=date(2024, 6, 3))

    assert "IWM" not in set(screen["ticker"])
    assert "SPY" in set(screen["ticker"])
    assert any("Skipping ticker" in message and "IWM" in message for message in caplog.messages)


def test_screen_universe_skips_gracefully_when_price_exists_but_iv_does_not(monkeypatch):
    # Unlike the old IV_PROXY_SYMBOL_MAP design (where a ticker "configured"
    # with a proxy but missing its cache file failed loudly, distinct from an
    # unconfigured ticker's silent skip), every ticker is on equal footing
    # now: IBKR's IV is per-ticker, not a curated proxy map, so there's no
    # "should have data" vs "not expected to" distinction left to enforce --
    # a ticker not yet ingested (whether that's "never wired up" or "just
    # haven't run download-data for it yet") is always a graceful skip here.
    # Catching a genuine "forgot to ingest" mistake is validate-universe's
    # job (run before a real backtest), not screen_universe's.
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = {"SPY": _price_series(300)}
    ds = FakeDataSource(prices, {}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    screen = strategy.screen_universe(as_of_date=date(2024, 6, 3))
    assert "SPY" not in set(screen["ticker"]) if not screen.empty else True


# -- next_weekly_expiration -----------------------------------------------------


def test_next_weekly_expiration_lands_on_friday():
    result = next_weekly_expiration(date(2025, 7, 9), target_dte=7, tolerance_days=2)  # 2025-07-09 is a Wednesday
    assert result.weekday() == 4


def test_next_weekly_expiration_within_tolerance_of_target():
    as_of = date(2025, 7, 9)
    result = next_weekly_expiration(as_of, target_dte=7, tolerance_days=2)
    assert abs((result - as_of).days - 7) <= 2


def test_next_weekly_expiration_falls_back_when_no_friday_in_tolerance():
    # tolerance=0 with a target_dte that doesn't land on a Friday forces the fallback path
    as_of = date(2025, 7, 9)  # Wednesday
    result = next_weekly_expiration(as_of, target_dte=5, tolerance_days=0)  # +5 days = Monday, not Friday
    assert result.weekday() == 4
    assert result >= as_of


# -- build_entry_proposal ---------------------------------------------------------


def test_build_entry_proposal_selects_target_delta_strikes():
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    built = strategy.build_entry_proposal("SPY", as_of_date=date(2024, 6, 3))
    assert built is not None
    proposal, meta = built
    strikes = {leg.call_put: leg.strike for leg in proposal.legs}
    assert strikes["CALL"] == 520.0
    assert strikes["PUT"] == 480.0
    assert all(leg.side == "SHORT" for leg in proposal.legs)


def test_build_entry_proposal_returns_none_when_liquidity_insufficient():
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    illiquid_chain = pd.DataFrame(
        [_chain_row(520.0, "CALL", 0.20, oi=1, vol=0), _chain_row(480.0, "PUT", -0.20, oi=1, vol=0)],
        columns=CHAIN_COLUMNS,
    )
    ds = FakeDataSource(prices, ivs, illiquid_chain)
    strategy = EtfPremiumStrategy(ds)

    built = strategy.build_entry_proposal("SPY", as_of_date=date(2024, 6, 3))
    assert built is None


def test_build_entry_proposal_returns_none_when_no_strike_within_delta_tolerance():
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    far_chain = pd.DataFrame(
        [_chain_row(600.0, "CALL", 0.45), _chain_row(400.0, "PUT", -0.45)], columns=CHAIN_COLUMNS
    )
    ds = FakeDataSource(prices, ivs, far_chain)
    strategy = EtfPremiumStrategy(ds)

    built = strategy.build_entry_proposal("SPY", as_of_date=date(2024, 6, 3))
    assert built is None


# -- enter_position / on_bar ----------------------------------------------------


def test_enter_position_books_trade_and_updates_state(logger):
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[250]
    trade_id = strategy.enter_position(engine, "SPY", as_of)

    assert trade_id is not None
    assert strategy.state["SPY"].open_trade_ids == [trade_id]
    assert strategy.state["SPY"].proposals
    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 1
    assert trades.iloc[0]["credit_received"] > 0


def test_enter_position_clamps_qty_to_available_portfolio_headroom(logger, monkeypatch):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices["SPY"].index[250]

    # Simulate a portfolio that's already booked a good chunk of its BPR
    # headroom -- exactly the scenario a concurrently in-flight tranche plan
    # for ANOTHER ticker would create (see position_sizing.headroom_capped_qty's
    # docstring). Headroom = nav*ceiling - portfolio_open_bpr*MARGIN_EXPANSION_BUFFER,
    # so this leaves 1,000,000*0.40 - 100,000*1.75 = $225,000 of room -- enough
    # for a handful of contracts, not the full 1000 requested.
    engine.portfolio_open_bpr = 100_000.0

    trade_id = strategy.enter_position(engine, "SPY", as_of, qty=1000, size_multiplier=1.0)

    assert trade_id is not None
    booked_qty = strategy.state["SPY"].proposals[0].legs[0].qty
    assert 0 < booked_qty < 1000  # clamped down, not the full requested amount

    # the ACTUAL booked BPR must respect the (buffered) portfolio ceiling --
    # this is the real invariant the bug broke
    projected_pct = (engine.portfolio_open_bpr) / engine.net_liq
    assert projected_pct <= config.BPR_HARD_CAP_PCT_OF_NAV + 1e-6


def test_enter_position_returns_none_when_no_portfolio_headroom_left(logger, monkeypatch):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices["SPY"].index[250]

    # Portfolio already at (buffered) capacity -- zero headroom left for anything.
    engine.portfolio_open_bpr = 1_000_000.0 * config.BPR_HARD_CAP_PCT_OF_NAV

    trade_id = strategy.enter_position(engine, "SPY", as_of, qty=10, size_multiplier=3.0)

    assert trade_id is None
    assert not strategy.state.get("SPY", EtfPremiumState()).open_trade_ids
    assert logger.get_trades(mode="backtest").empty


def test_enter_position_flat_mode_does_not_apply_headroom_cap(logger, monkeypatch):
    # Flat/baseline mode (ETF_DYNAMIC_SIZING_ENABLED=False) predates BPR-based
    # sizing entirely -- the older stress-based bankroll.check_trade_risk gate
    # is its only capital check, and that must stay true (this mode is the
    # "baseline" a scaled backtest compares against).
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices["SPY"].index[250]

    engine.portfolio_open_bpr = 1_000_000.0 * config.BPR_HARD_CAP_PCT_OF_NAV  # "full", if this mode checked it

    trade_id = strategy.enter_position(engine, "SPY", as_of, qty=1)

    assert trade_id is not None  # unaffected -- flat mode never applies the BPR headroom cap
    assert strategy.state["SPY"].proposals[0].legs[0].qty == 1


def test_on_bar_skips_ticker_with_open_position(monkeypatch, logger):
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ivs["SPY"].iloc[-30:] = 0.10  # ensure iv_percentile is low enough to pass
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)

    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[250]
    strategy.state["SPY"].open_trade_ids = ["already-open"]

    strategy.on_bar(engine, as_of)

    # no new trade should have been entered since a position is already open
    assert logger.get_trades(mode="backtest").empty


def test_on_bar_resets_rotation_count_when_requalified(monkeypatch, logger):
    prices = {"SPY": _price_series(300, daily_sigma=0.003)}
    ivs = {"SPY": _flat_iv(300, level=0.20)}
    # lower IV starting well before the as_of_date used below, so the trimmed
    # (as-of) view of the series actually reflects a low current IV percentile
    ivs["SPY"].iloc[200:] = 0.10
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)

    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    strategy = EtfPremiumStrategy(ds)
    strategy.state["SPY"].rotation_count = config.ETF_ROTATION_WEEKS

    as_of = prices["SPY"].index[250]
    strategy.on_bar(engine, as_of)

    assert strategy.state["SPY"].rotation_count == 0
    assert strategy.state["SPY"].open_trade_ids


# -- iron condor construction (build_entry_proposal / enter_position) -----------


def test_build_entry_proposal_iron_condor_adds_long_wing_legs():
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    built = strategy.build_entry_proposal("SPY", as_of_date=date(2024, 6, 3), qty=2, iron_condor=True)
    assert built is not None
    proposal, meta = built

    assert proposal.structure == "iron_condor"
    assert len(proposal.legs) == 4
    short_legs = [leg for leg in proposal.legs if leg.side == "SHORT"]
    long_legs = [leg for leg in proposal.legs if leg.side == "LONG"]
    assert {leg.call_put for leg in short_legs} == {"CALL", "PUT"}
    assert {leg.call_put for leg in long_legs} == {"CALL", "PUT"}
    assert all(leg.qty == 2 for leg in proposal.legs)
    # wings are further from spot than the short strikes they protect
    long_call = next(leg for leg in long_legs if leg.call_put == "CALL")
    short_call = next(leg for leg in short_legs if leg.call_put == "CALL")
    assert long_call.strike > short_call.strike
    long_put = next(leg for leg in long_legs if leg.call_put == "PUT")
    short_put = next(leg for leg in short_legs if leg.call_put == "PUT")
    assert long_put.strike < short_put.strike


def test_build_entry_proposal_iron_condor_returns_none_without_wing_strikes():
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    # only near-the-money strikes -- no 5-delta wings available
    near_chain = pd.DataFrame(
        [_chain_row(520.0, "CALL", 0.20), _chain_row(480.0, "PUT", -0.20)], columns=CHAIN_COLUMNS
    )
    ds = FakeDataSource(prices, ivs, near_chain)
    strategy = EtfPremiumStrategy(ds)

    built = strategy.build_entry_proposal("SPY", as_of_date=date(2024, 6, 3), iron_condor=True)
    assert built is None  # never silently falls back to an unprotected naked position


def test_enter_position_iron_condor_sets_defined_risk_and_nets_wing_cost(logger):
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[250]
    trade_id = strategy.enter_position(engine, "SPY", as_of, qty=1, iron_condor=True, size_multiplier=2.0)

    assert trade_id is not None
    proposal = strategy.state["SPY"].proposals[0]
    assert proposal.structure == "iron_condor"
    assert proposal.size_multiplier == pytest.approx(2.0)
    assert proposal.max_theoretical_loss is not None
    assert proposal.max_theoretical_loss > 0
    # net credit is strictly less than a naked strangle's gross credit, since buying wings costs money
    naive_gross_credit = (2.0 + 2.0) * 100.0  # both short legs' mid, matches _standard_chain(), qty=1
    assert proposal.credit_received < naive_gross_credit

    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["structure"] == "iron_condor"
    assert trades.iloc[0]["size_multiplier"] == pytest.approx(2.0)


# -- VRP sizing helpers (_current_iv / _rolling_rv) ------------------------------


def test_current_iv_returns_last_value_as_of_date():
    ivs = _flat_iv(300, level=0.18)
    ds = FakeDataSource({"SPY": _price_series(300)}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    result = strategy._current_iv("SPY", ivs.index[100])
    assert result == pytest.approx(0.18)


def test_current_iv_none_when_no_data_as_of_date():
    ivs = _flat_iv(300, level=0.18, start="2024-06-01")
    ds = FakeDataSource({"SPY": _price_series(300, start="2024-06-01")}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    result = strategy._current_iv("SPY", date(2020, 1, 1))  # long before any IV history exists
    assert result is None


# -- units-mismatch guard (raw percentage-point IV like 18.5 instead of 0.185) ---


def test_current_iv_rejects_implausible_percentage_point_value(caplog):
    # exactly the bug scenario reported: a VIX-style reading (18.5) that was
    # never divided by 100 into a decimal fraction (0.185)
    ivs = _flat_iv(300, level=18.5)
    ds = FakeDataSource({"SPY": _price_series(300)}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    with caplog.at_level("WARNING", logger="strategies.etf_premium"):
        result = strategy._current_iv("SPY", ivs.index[100])

    assert result is None  # treated as missing data, not sized off a units bug
    assert any("implausible" in message and "18.5" in message for message in caplog.messages)


def test_current_iv_rejects_reading_above_absolute_safety_cap(caplog):
    # a value like TLT's real ^MOVE-proxy-derived reading (e.g. 1.2, i.e. a
    # raw MOVE index level of 120 run through the VIX-style /100 scale) is
    # NOT a units bug in the "forgot to divide by 100" sense -- it's well
    # under VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL (5.0) -- but must still be
    # rejected by the tighter absolute cap (VRP_SIZING_ABSOLUTE_IV_CAP=0.80)
    ivs = _flat_iv(300, level=1.2)
    ds = FakeDataSource({"SPY": _price_series(300)}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    with caplog.at_level("WARNING", logger="strategies.etf_premium"):
        result = strategy._current_iv("SPY", ivs.index[100])

    assert result is None
    assert any("absolute safety cap" in message for message in caplog.messages)


def test_current_iv_accepts_legitimate_extreme_but_plausible_decimal_vol():
    # a real 2024-08-05-style spike (VIX ~38.6% -> 0.386 decimal) must NOT trip the guard
    ivs = _flat_iv(300, level=0.386)
    ds = FakeDataSource({"SPY": _price_series(300)}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    result = strategy._current_iv("SPY", ivs.index[100])
    assert result == pytest.approx(0.386)


def test_rolling_rv_rejects_implausible_percentage_point_value(caplog):
    # a price series whose realized vol comes out absurdly large (e.g. a data
    # scale bug) should be treated the same way as an implausible IV
    prices = _price_series(300, daily_sigma=2.0, seed=9)  # nonsensically huge daily moves
    ds = FakeDataSource({"SPY": prices}, {"SPY": _flat_iv(300)}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    with caplog.at_level("WARNING", logger="strategies.etf_premium"):
        result = strategy._rolling_rv("SPY", prices.index[100])

    assert result is None
    assert any("implausible" in message for message in caplog.messages)


def test_plan_dynamic_entry_skips_cleanly_when_iv_has_units_bug(logger):
    # end-to-end: the exact reported symptom must NOT reproduce as "always
    # 1.0x" -- with the guard in place, a units-bugged IV cache instead
    # produces no plan at all (fails safe rather than sizing off garbage)
    ivs = _flat_iv(300, level=18.5)  # raw VIX points, not decimal
    ds = FakeDataSource({"SPY": _price_series(300, daily_sigma=0.002, seed=11)}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    plan = strategy._plan_dynamic_entry(engine, "SPY", ivs.index[280])
    assert plan is None


# -- bar-by-bar VRP_Spread / size_multiplier logging -----------------------------


def test_measure_vrp_logs_debug_sizing_line_at_debug_level(caplog):
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _iv_series_high_history_recent_step_down(300)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    with caplog.at_level("DEBUG", logger="strategies.etf_premium"):
        result = strategy._measure_vrp("SPY", as_of)

    assert result is not None
    current_iv, rolling_rv, vrp_spread, multiplier = result
    logged = [r for r in caplog.records if "DEBUG SIZING" in r.message]
    assert len(logged) == 1
    assert logged[0].levelname == "DEBUG"
    expected = (
        f"DEBUG SIZING | Ticker: SPY | IV: {current_iv:.4f} | RV: {rolling_rv:.4f} "
        f"| Spread: {vrp_spread:.4f} | Multiplier: {multiplier:.2f}"
    )
    assert logged[0].message == expected


def test_measure_vrp_logs_multiplier_as_zero_when_spread_is_not_positive(caplog):
    # multiplier is None (trade skipped) whenever VRP_Spread <= 0 -- the log
    # line must still render (as 0.00), not raise trying to %.2f-format None
    prices = _price_series(300, daily_sigma=0.05, seed=6)  # loud realized vol
    ivs = _flat_iv(300, level=0.05)  # low IV relative to realized vol -> spread <= 0
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    with caplog.at_level("DEBUG", logger="strategies.etf_premium"):
        result = strategy._measure_vrp("SPY", as_of)

    assert result is not None
    _, _, vrp_spread, multiplier = result
    assert vrp_spread <= 0
    assert multiplier is None
    logged = [r for r in caplog.records if "DEBUG SIZING" in r.message]
    assert len(logged) == 1
    assert "Multiplier: 0.00" in logged[0].message


def test_measure_vrp_does_not_print_and_is_silent_without_logging_configured(capsys):
    # regression guard: this diagnostic must go through the logger, not
    # print() -- print() output would show up here even with no logging
    # configuration, since capsys captures stdout regardless of log setup
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _iv_series_high_history_recent_step_down(300)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    strategy._measure_vrp("SPY", as_of)

    out = capsys.readouterr().out
    assert "DEBUG SIZING" not in out


def test_measure_vrp_returns_none_and_skips_logging_the_spread_line_without_data():
    ds = FakeDataSource({"SPY": _price_series(300)}, {"SPY": _flat_iv(300)}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    result = strategy._measure_vrp("SPY", date(2020, 1, 1))  # before any history exists
    assert result is None


def test_spread_percentile_returns_nan_without_data():
    ds = FakeDataSource({}, {}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    assert math.isnan(strategy._spread_percentile("SPY", date(2024, 6, 1), current_spread=0.10))


def test_spread_percentile_computes_a_bounded_value_with_data():
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _flat_iv(300, level=0.20)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]
    current_iv, rolling_rv, vrp_spread, _multiplier = strategy._measure_vrp("SPY", as_of)

    pctile = strategy._spread_percentile("SPY", as_of, vrp_spread)
    assert not math.isnan(pctile)
    assert 0.0 <= pctile <= 100.0


def test_plan_dynamic_entry_uses_tightened_delta_when_adaptive_delta_enabled(logger, monkeypatch):
    monkeypatch.setattr(config, "ADAPTIVE_DELTA_ENABLED", True)
    monkeypatch.setattr(config, "ADAPTIVE_DELTA_PERCENTILE_THRESHOLD", 80)
    monkeypatch.setattr(config, "ADAPTIVE_DELTA_TIGHTENED", 0.15)

    chain = pd.DataFrame(
        [
            _chain_row(520.0, "CALL", 0.20),
            _chain_row(480.0, "PUT", -0.20),
            _chain_row(530.0, "CALL", 0.15),  # tighter-delta strike -- only chosen if target_delta narrows
            _chain_row(470.0, "PUT", -0.15),
            _chain_row(540.0, "CALL", 0.05, mid=0.30),
            _chain_row(460.0, "PUT", -0.05, mid=0.30),
        ],
        columns=CHAIN_COLUMNS,
    )

    n = 300
    prices = _price_series(n, daily_sigma=0.002, seed=11)  # quiet, stable realized vol throughout
    # IV steps UP recently -- today's VRP_Spread ranks near the top of its own
    # trailing history, well above ADAPTIVE_DELTA_PERCENTILE_THRESHOLD.
    ivs = pd.Series(0.10, index=prices.index)
    ivs.iloc[270:] = 0.30
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, chain)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    plan = strategy._plan_dynamic_entry(engine, "SPY", as_of)

    assert plan is not None
    assert plan.target_delta == pytest.approx(0.15)


def test_plan_dynamic_entry_keeps_flat_delta_when_adaptive_delta_disabled(logger, monkeypatch):
    monkeypatch.setattr(config, "ADAPTIVE_DELTA_ENABLED", False)  # explicit -- this is also the project default
    chain = pd.DataFrame(
        [
            _chain_row(520.0, "CALL", 0.20),
            _chain_row(480.0, "PUT", -0.20),
            _chain_row(530.0, "CALL", 0.15),
            _chain_row(470.0, "PUT", -0.15),
            _chain_row(540.0, "CALL", 0.05, mid=0.30),
            _chain_row(460.0, "PUT", -0.05, mid=0.30),
        ],
        columns=CHAIN_COLUMNS,
    )
    n = 300
    prices = _price_series(n, daily_sigma=0.002, seed=11)
    ivs = pd.Series(0.10, index=prices.index)
    ivs.iloc[270:] = 0.30
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, chain)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    plan = strategy._plan_dynamic_entry(engine, "SPY", as_of)

    assert plan is not None
    assert plan.target_delta == pytest.approx(config.ETF_TARGET_DELTA)


def test_spread_persistence_returns_nan_without_data():
    ds = FakeDataSource({}, {}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    assert math.isnan(strategy._spread_persistence("SPY", date(2024, 6, 1)))


def test_spread_persistence_computes_fraction_of_tradeable_days_in_lookback():
    n = 300
    prices = _price_series(n, daily_sigma=0.002, seed=11)
    ivs = _flat_iv(n, level=0.20)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    persistence = strategy._spread_persistence("SPY", as_of)

    assert not math.isnan(persistence)
    assert 0.0 <= persistence <= 1.0


def test_measure_vrp_persistence_throttles_multiplier_when_spread_has_not_reliably_held(monkeypatch):
    # VRP_SIZING_PERSISTENCE_ENABLED defaults to False (see config.py) -- this
    # test exercises the throttle MECHANISM itself, which is still fully wired
    # and available, independent of the ambient default.
    monkeypatch.setattr(config, "VRP_SIZING_PERSISTENCE_ENABLED", True)
    n = 300
    step_at = 280
    prices = _price_series(n, daily_sigma=0.002, seed=11)  # quiet, stable realized vol
    as_of = prices.index[step_at]

    # Series A: spread stays comfortably tradeable through the whole trailing
    # persistence lookback -> persistence ~1.0, no throttle applied.
    steady_iv = _flat_iv(n, level=0.20)

    # Series B: IDENTICAL to series A on `as_of` itself -- current_iv, rolling_rv,
    # VRP_Spread, and the raw (pre-persistence) size multiplier are all the same
    # -- but the spread has been flip-flopping tradeable/not-tradeable through the
    # persistence lookback window leading up to as_of. The multiplier should come
    # out lower despite an identical "today" reading.
    flicker_iv = steady_iv.copy()
    lookback = config.VRP_SIZING_PERSISTENCE_LOOKBACK_DAYS
    for i in range(step_at - lookback, step_at, 2):
        flicker_iv.iloc[i] = 0.05  # low enough that VRP_Spread <= min_tradeable that day

    strategy_steady = EtfPremiumStrategy(FakeDataSource({"SPY": prices}, {"SPY": steady_iv}, _standard_chain()))
    strategy_flicker = EtfPremiumStrategy(FakeDataSource({"SPY": prices}, {"SPY": flicker_iv}, _standard_chain()))

    current_iv_steady, rolling_rv_steady, spread_steady, multiplier_steady = strategy_steady._measure_vrp("SPY", as_of)
    current_iv_flicker, rolling_rv_flicker, spread_flicker, multiplier_flicker = strategy_flicker._measure_vrp("SPY", as_of)

    assert current_iv_steady == pytest.approx(current_iv_flicker)  # identical "today" IV reading
    assert spread_steady == pytest.approx(spread_flicker)  # identical raw VRP_Spread
    assert multiplier_flicker < multiplier_steady  # throttled despite the identical raw signal


def test_measure_vrp_skips_persistence_throttle_when_disabled(monkeypatch):
    monkeypatch.setattr(config, "VRP_SIZING_PERSISTENCE_ENABLED", False)
    n = 300
    step_at = 280
    prices = _price_series(n, daily_sigma=0.002, seed=11)
    as_of = prices.index[step_at]

    flicker_iv = _flat_iv(n, level=0.20)
    lookback = config.VRP_SIZING_PERSISTENCE_LOOKBACK_DAYS
    for i in range(step_at - lookback, step_at, 2):
        flicker_iv.iloc[i] = 0.05

    strategy = EtfPremiumStrategy(FakeDataSource({"SPY": prices}, {"SPY": flicker_iv}, _standard_chain()))
    _, _, vrp_spread, multiplier = strategy._measure_vrp("SPY", as_of)

    assert multiplier == pytest.approx(vrp_sizing.compute_size_multiplier(vrp_spread))  # no throttle applied


def test_rolling_rv_matches_vrp_screen_realized_vol():
    prices = _price_series(300, daily_sigma=0.01, seed=5)
    ds = FakeDataSource({"SPY": prices}, {"SPY": _flat_iv(300)}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    as_of = prices.index[250]
    result = strategy._rolling_rv("SPY", as_of)

    expected_series = vrp_screen.realized_vol(prices, window=config.VRP_SIZING_RV_WINDOW_DAYS)
    expected = float(expected_series[expected_series.index <= pd.Timestamp(as_of)].dropna().iloc[-1])
    assert result == pytest.approx(expected)


def test_rolling_rv_none_when_insufficient_history():
    prices = _price_series(5)  # far fewer than VRP_SIZING_RV_WINDOW_DAYS
    ds = FakeDataSource({"SPY": prices}, {"SPY": _flat_iv(5)}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    assert strategy._rolling_rv("SPY", prices.index[-1]) is None


# -- dynamic entry planning (_plan_dynamic_entry / _start_dynamic_entry) ---------


def test_plan_dynamic_entry_none_when_vrp_spread_non_positive(logger):
    prices = _price_series(300, daily_sigma=0.05, seed=6)  # loud realized vol
    ivs = _flat_iv(300, level=0.05)  # low IV relative to realized vol -> spread <= 0
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    plan = strategy._plan_dynamic_entry(engine, "SPY", prices.index[280])
    assert plan is None


def test_jump_fraction_returns_nan_without_data():
    ds = FakeDataSource({}, {}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    assert math.isnan(strategy._jump_fraction("SPY", date(2024, 6, 1)))


def test_jump_fraction_computes_a_bounded_value_with_data():
    prices = _price_series(300, daily_sigma=0.01, seed=7)
    ds = FakeDataSource({"SPY": prices}, {"SPY": _flat_iv(300)}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    jf = strategy._jump_fraction("SPY", prices.index[280])
    assert not math.isnan(jf)
    assert 0.0 <= jf <= 1.0


def test_plan_dynamic_entry_skips_when_jump_fraction_exceeds_max(logger, monkeypatch):
    # identical healthy-edge fixture to test_plan_dynamic_entry_matches_independently_computed_sizing
    # below (which proves this scenario normally DOES produce a plan) -- forcing
    # _jump_fraction to report a high value (isolating the gate's wiring from
    # compute_jump_fraction's own math, which is separately tested in
    # test_vrp_screen.py) should block entry once it exceeds MAX_JUMP_FRACTION.
    monkeypatch.setattr(config, "MAX_JUMP_FRACTION", 0.5)
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _flat_iv(300, level=0.25)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    monkeypatch.setattr(strategy, "_jump_fraction", lambda ticker, as_of_date: 0.9)

    plan = strategy._plan_dynamic_entry(engine, "SPY", prices.index[280])
    assert plan is None


def test_plan_dynamic_entry_allows_entry_when_jump_fraction_below_max(logger, monkeypatch):
    monkeypatch.setattr(config, "MAX_JUMP_FRACTION", 0.5)
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _flat_iv(300, level=0.25)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    monkeypatch.setattr(strategy, "_jump_fraction", lambda ticker, as_of_date: 0.1)

    plan = strategy._plan_dynamic_entry(engine, "SPY", prices.index[280])
    assert plan is not None


def test_in_macro_avoidance_window_false_with_default_stub_provider():
    ds = FakeDataSource({}, {}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)
    assert strategy._in_macro_avoidance_window(date(2024, 6, 12)) is False


def test_in_macro_avoidance_window_true_on_event_date():
    ds = FakeDataSource({}, {}, _standard_chain())
    calendar = StubMacroCalendarProvider(dates={date(2024, 6, 12)})
    strategy = EtfPremiumStrategy(ds, calendar_provider=calendar)
    assert strategy._in_macro_avoidance_window(date(2024, 6, 12)) is True


def test_in_macro_avoidance_window_true_within_window(monkeypatch):
    monkeypatch.setattr(config, "FOMC_AVOIDANCE_WINDOW_DAYS", 1)
    ds = FakeDataSource({}, {}, _standard_chain())
    calendar = StubMacroCalendarProvider(dates={date(2024, 6, 12)})
    strategy = EtfPremiumStrategy(ds, calendar_provider=calendar)
    assert strategy._in_macro_avoidance_window(date(2024, 6, 11)) is True
    assert strategy._in_macro_avoidance_window(date(2024, 6, 13)) is True


def test_in_macro_avoidance_window_false_outside_window(monkeypatch):
    monkeypatch.setattr(config, "FOMC_AVOIDANCE_WINDOW_DAYS", 1)
    ds = FakeDataSource({}, {}, _standard_chain())
    calendar = StubMacroCalendarProvider(dates={date(2024, 6, 12)})
    strategy = EtfPremiumStrategy(ds, calendar_provider=calendar)
    assert strategy._in_macro_avoidance_window(date(2024, 6, 10)) is False
    assert strategy._in_macro_avoidance_window(date(2024, 6, 14)) is False


def test_plan_dynamic_entry_skips_when_in_macro_avoidance_window(logger):
    # identical healthy-edge fixture to test_plan_dynamic_entry_matches_independently_computed_sizing
    # below (which proves this scenario normally DOES produce a plan) -- only
    # difference is a calendar provider flagging as_of_date as an event date.
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _flat_iv(300, level=0.25)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    as_of = prices.index[280]
    calendar = StubMacroCalendarProvider(dates={as_of.date()})
    strategy = EtfPremiumStrategy(ds, calendar_provider=calendar)

    plan = strategy._plan_dynamic_entry(engine, "SPY", as_of)
    assert plan is None


def test_plan_dynamic_entry_matches_independently_computed_sizing(logger):
    prices = _price_series(300, daily_sigma=0.002, seed=11)  # quiet realized vol
    ivs = _flat_iv(300, level=0.25)  # elevated IV relative to quiet realized vol
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    # ground truth, computed the same way the strategy does internally but independently here
    rv_series = vrp_screen.realized_vol(prices, window=config.VRP_SIZING_RV_WINDOW_DAYS)
    rolling_rv = float(rv_series[rv_series.index <= pd.Timestamp(as_of)].dropna().iloc[-1])
    expected_spread = vrp_sizing.compute_vrp_spread(0.25, rolling_rv)
    expected_multiplier = vrp_sizing.compute_size_multiplier(expected_spread)
    assert expected_multiplier is not None  # sanity-check the scenario actually triggers an entry
    expected_iron_condor = vrp_sizing.requires_iron_condor(expected_multiplier)

    chain = _standard_chain()
    wing_call = chain[(chain["call_put"] == "CALL") & (chain["strike"] == 540.0)].iloc[0]
    wing_put = chain[(chain["call_put"] == "PUT") & (chain["strike"] == 460.0)].iloc[0]
    expected_sizing = position_sizing.size_dynamic_entry(
        nav=engine.net_liq,
        portfolio_open_bpr=engine.portfolio_open_bpr,
        ticker_open_bpr=engine.bpr_by_ticker.get("SPY", 0.0),
        vrp_multiplier=expected_multiplier,
        is_iron_condor=expected_iron_condor,
        spot=float(prices.iloc[280]),
        call_strike=520.0,
        put_strike=480.0,
        call_mid=2.0,
        put_mid=2.0,
        call_delta=0.20,
        put_delta=-0.20,
        current_iv=0.25,
        rolling_rv=rolling_rv,
        contract_multiplier=100.0,
        wing_call_strike=float(wing_call["strike"]),
        wing_put_strike=float(wing_put["strike"]),
        wing_call_mid=float(wing_call["mid"]),
        wing_put_mid=float(wing_put["mid"]),
    )
    assert expected_sizing.qty > 0  # sanity-check the scenario actually sizes a nonzero position

    plan = strategy._plan_dynamic_entry(engine, "SPY", as_of)
    assert plan is not None
    assert plan.multiplier == pytest.approx(expected_multiplier)
    assert plan.total_qty == expected_sizing.qty
    assert plan.tranche_qtys == vrp_sizing.tranche_quantities(plan.total_qty)
    assert sum(plan.tranche_qtys) == plan.total_qty
    assert plan.is_iron_condor == expected_iron_condor


def test_start_dynamic_entry_does_not_set_a_plan_when_spread_non_positive(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.05, seed=6)
    ivs = _flat_iv(300, level=0.05)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    strategy._start_dynamic_entry(engine, "SPY", prices.index[280])
    assert strategy.state["SPY"].tranche_plan is None
    assert strategy.state["SPY"].open_trade_ids == []


def test_start_dynamic_entry_with_zero_first_tranche_leaves_plan_active_and_no_trade(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    # Force a plan whose first tranche is 0 contracts (total_qty=1 with the
    # default .34/.33/.33 weights -> tranche_qtys = [0, 1, 0]).
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ds = FakeDataSource({"SPY": prices}, {"SPY": _flat_iv(300)}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    forced_plan = TranchePlan(
        total_qty=1, tranche_qtys=[0, 1, 0], expiration=next_weekly_expiration(as_of), multiplier=1.0
    )
    strategy.state["SPY"].tranche_plan = forced_plan
    strategy._enter_next_tranche(engine, "SPY", as_of, forced_plan)

    assert strategy.state["SPY"].open_trade_ids == []  # tranche 1 was 0 contracts, nothing entered
    assert strategy.state["SPY"].tranche_plan is not None  # plan not complete -- 2 tranches remain
    assert strategy.state["SPY"].tranche_plan.tranches_done == 1


# -- continuing / abandoning an in-progress tranche plan -------------------------


def test_continue_tranche_plan_enters_next_tranche_when_conditions_still_hold(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _flat_iv(300, level=0.25)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    plan = TranchePlan(total_qty=3, tranche_qtys=[1, 1, 1], expiration=next_weekly_expiration(as_of), multiplier=3.0)
    strategy.state["SPY"].tranche_plan = plan

    strategy._continue_tranche_plan(engine, "SPY", as_of, passed={"SPY"})

    assert len(strategy.state["SPY"].open_trade_ids) == 1
    assert plan.tranches_done == 1
    assert strategy.state["SPY"].tranche_plan is plan  # still in progress (2 tranches left)


def test_continue_tranche_plan_abandons_when_ticker_no_longer_passes_screen(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ds = FakeDataSource({"SPY": prices}, {"SPY": _flat_iv(300)}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    plan = TranchePlan(total_qty=3, tranche_qtys=[1, 1, 1], expiration=next_weekly_expiration(as_of), multiplier=3.0)
    strategy.state["SPY"].tranche_plan = plan

    strategy._continue_tranche_plan(engine, "SPY", as_of, passed=set())  # SPY no longer passing

    assert strategy.state["SPY"].tranche_plan is None
    assert strategy.state["SPY"].open_trade_ids == []


def test_continue_tranche_plan_abandons_when_vrp_spread_turns_non_positive(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.05, seed=6)  # loud realized vol
    ivs = _flat_iv(300, level=0.05)  # spread <= 0 by the time we continue
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    plan = TranchePlan(total_qty=3, tranche_qtys=[1, 1, 1], expiration=next_weekly_expiration(as_of), multiplier=3.0)
    strategy.state["SPY"].tranche_plan = plan

    strategy._continue_tranche_plan(engine, "SPY", as_of, passed={"SPY"})

    assert strategy.state["SPY"].tranche_plan is None
    assert strategy.state["SPY"].open_trade_ids == []


# -- full on_bar dynamic-sizing integration --------------------------------------


def test_on_bar_dynamic_sizing_disabled_preserves_flat_baseline_behavior(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _iv_series_high_history_recent_step_down(300)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    strategy.on_bar(engine, prices.index[280])

    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 1
    assert trades.iloc[0]["structure"] == "short_strangle"
    assert trades.iloc[0]["size_multiplier"] == pytest.approx(1.0)


def test_on_bar_dynamic_sizing_stages_tranches_across_consecutive_days(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    # This scenario deliberately drives sizing to the 3.0x multiplier cap (the
    # top of the sizing range) to exercise iron-condor conversion. At that
    # extreme, BPR_TICKER_CAP_PCT_OF_NAV's own headroom can size a tranche
    # large enough to trip risk/bankroll.py's independent, structure-agnostic
    # MAX_RISK_PER_TRADE_PCT safety gate -- a real, intentional defense-in-depth
    # interaction (see config.py's BPR_TICKER_CAP_PCT_OF_NAV comment), not a bug.
    # Raised here so this test stays focused on tranche-staging mechanics rather
    # than that separate interaction.
    monkeypatch.setattr(config, "MAX_RISK_PER_TRADE_PCT", 0.15)
    # Same reasoning as MAX_RISK_PER_TRADE_PCT above -- SPY's iron condor at
    # the 3x sizing cap would otherwise also trip MAX_NOTIONAL_PCT_OF_NAV_PER_
    # TRADE's independent gross-notional gate (see config.py's comment) and
    # round a tranche down to 0, which is that gate doing its job correctly,
    # not something this tranche-staging-mechanics test is about.
    monkeypatch.setattr(config, "MAX_NOTIONAL_PCT_OF_NAV_PER_TRADE", 1.0)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.002, seed=11)  # quiet realized vol
    # elevated IV history with a recent step-down to 0.25: passes the existing
    # VRP screen (mean_vrp > 0, iv_percentile < 80) *and* lands VRP_Spread
    # (0.25 - quiet RV) comfortably >= 0.15 -> multiplier caps at 3x -> iron condor
    ivs = _iv_series_high_history_recent_step_down(300)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    # sanity-check the scenario really does pass the screen and land at the 3x cap before relying on it
    as_of0 = prices.index[280]
    screen = strategy.screen_universe(as_of0)
    assert "SPY" in set(screen.loc[screen["passed"], "ticker"])
    rv_series = vrp_screen.realized_vol(prices, window=config.VRP_SIZING_RV_WINDOW_DAYS)
    rolling_rv = float(rv_series[rv_series.index <= pd.Timestamp(as_of0)].dropna().iloc[-1])
    assert vrp_sizing.compute_size_multiplier(vrp_sizing.compute_vrp_spread(0.25, rolling_rv)) == pytest.approx(3.0)

    trading_days = prices.index[280:283]  # 3 consecutive days, matching ETF_TRANCHE_COUNT
    for d in trading_days:
        strategy.on_bar(engine, d)

    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 3  # one tranche entered per day, per ETF_TRANCHE_WEIGHTS' 3 nonzero splits
    assert set(trades["structure"]) == {"iron_condor"}
    assert all(m == pytest.approx(3.0) for m in trades["size_multiplier"])
    assert strategy.state["SPY"].tranche_plan is None  # plan completed
    assert len(strategy.state["SPY"].open_trade_ids) == 3

    # NAV-aware Kelly/BPR sizing (risk/position_sizing.py) should deploy far more
    # than the old flat "1-3 contracts" scale -- this is the whole point of the
    # sizing refactor (drastic capital under-utilization was the reported bug)
    assert trades["bpr"].sum() / engine.starting_net_liq > 0.01

    assert strategy.state["SPY"].rotation_count == 0
    assert strategy.state["SPY"].open_trade_ids


def test_on_bar_logs_sizing_signal_even_for_a_ticker_that_fails_the_screen(monkeypatch, logger, caplog):
    """
    Regression test for the reported bug: a ticker that ultimately isn't
    traded this bar (fails the pre-existing VRP screen, here) must still get
    its VRP sizing signal measured and logged. Before the fix, _measure_vrp
    was only reachable *after* the has_open_position/screen-pass gates, so a
    blocked ticker produced zero output.
    """
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.05, seed=6)  # loud realized vol -> fails mean_vrp > 0
    ivs = _flat_iv(300, level=0.05)  # low IV relative to realized vol
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    screen = strategy.screen_universe(as_of)
    assert "SPY" not in set(screen.loc[screen["passed"], "ticker"])  # confirm the scenario actually fails the screen

    with caplog.at_level("DEBUG", logger="strategies.etf_premium"):
        strategy.on_bar(engine, as_of)

    assert logger.get_trades(mode="backtest").empty  # no trade was entered...
    assert any("DEBUG SIZING | Ticker: SPY" in m for m in caplog.messages)  # ...but the signal was still measured and logged


def test_on_bar_prints_sizing_signal_even_when_ticker_already_has_an_open_position(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _iv_series_high_history_recent_step_down(300)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    as_of = prices.index[280]

    strategy.state["SPY"].open_trade_ids = ["already-open"]  # simulate an existing open position
    calls = {"n": 0}
    original = strategy._measure_vrp

    def _counting_measure_vrp(ticker, d):
        calls["n"] += 1
        return original(ticker, d)

    monkeypatch.setattr(strategy, "_measure_vrp", _counting_measure_vrp)

    strategy.on_bar(engine, as_of)

    assert calls["n"] == 1  # measured exactly once despite the ticker already having a position open
    assert logger.get_trades(mode="backtest").empty  # and no second entry was attempted


def test_on_bar_measures_each_ticker_exactly_once_per_bar(monkeypatch, logger):
    """Guards against the double-measurement (and double-print) footgun the shared-measurement cache exists to avoid."""
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = _price_series(300, daily_sigma=0.002, seed=11)
    ivs = _iv_series_high_history_recent_step_down(300)
    ds = FakeDataSource({"SPY": prices}, {"SPY": ivs}, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    calls = {"n": 0}
    original = strategy._measure_vrp

    def _counting_measure_vrp(ticker, d):
        calls["n"] += 1
        return original(ticker, d)

    monkeypatch.setattr(strategy, "_measure_vrp", _counting_measure_vrp)

    strategy.on_bar(engine, prices.index[280])

    assert calls["n"] == 1


def test_on_bar_skips_measurement_for_ticker_without_ingested_iv_data(monkeypatch, logger, caplog):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    monkeypatch.setattr(config, "ETF_BASKET", ["IWM"])
    ds = FakeDataSource({"IWM": _price_series(300)}, {}, _standard_chain())  # no IV series configured at all
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    with caplog.at_level("DEBUG", logger="strategies.etf_premium"):
        strategy.on_bar(engine, _price_series(300).index[100])  # must not crash with a DataNotFoundError

    assert any("No ingested IV data" in m for m in caplog.messages)
