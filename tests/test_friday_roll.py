"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import numpy as np
import pandas as pd
import pytest

import config
from backtest.engine import BacktestEngine
from gateway.chain_parser import CHAIN_COLUMNS
from journal.trade_logger import TradeLogger
from risk import bankroll, friday_roll
from strategies.etf_premium import EtfPremiumStrategy


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


def _chain_row(strike, call_put, delta, mid=2.0, oi=500, vol=100, dte=7):
    spread = mid * 0.02
    return {
        "code": f"FAKE.{call_put}.{strike}", "strike": strike, "call_put": call_put,
        "bid": round(mid - spread, 2), "ask": round(mid + spread, 2), "mid": mid, "last": mid,
        "iv": 0.18, "delta": delta, "gamma": 0.01, "theta": -0.02, "vega": 0.05,
        "open_interest": oi, "volume": vol, "dte": dte,
    }


def _standard_chain():
    rows = [_chain_row(520.0, "CALL", 0.20), _chain_row(480.0, "PUT", -0.20)]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


class FakeDataSource:
    def __init__(self, price_series, iv_series, chain, spot_override=None):
        self.price_series = price_series
        self.iv_series = iv_series
        self.chain = chain
        self.spot_override = spot_override or {}

    def get_price_series(self, ticker):
        return self.price_series[ticker]

    def get_iv_series(self, ticker):
        return self.iv_series[ticker]

    def get_spot(self, ticker, quote_date):
        if quote_date in self.spot_override:
            return self.spot_override[quote_date]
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


# -- evaluate_expiring_strangle ---------------------------------------------------


def test_evaluate_expiring_strangle_expires_when_comfortably_between_strikes():
    assert friday_roll.evaluate_expiring_strangle(500.0, call_strike=520.0, put_strike=480.0) == "expire"


def test_evaluate_expiring_strangle_closes_call_when_at_risk():
    # buffer_pct default 0.01 -> call at risk once spot >= 520*(0.99) = 514.8
    assert friday_roll.evaluate_expiring_strangle(516.0, call_strike=520.0, put_strike=480.0) == "close_call"


def test_evaluate_expiring_strangle_closes_put_when_at_risk():
    assert friday_roll.evaluate_expiring_strangle(484.0, call_strike=520.0, put_strike=480.0) == "close_put"


def test_evaluate_expiring_strangle_closes_both_when_strikes_are_tight():
    # a degenerate/tight strangle where spot sits within buffer of both strikes at once
    assert friday_roll.evaluate_expiring_strangle(500.0, call_strike=501.0, put_strike=499.0) == "close_both"


# -- close_expiring_position -----------------------------------------------------


def test_close_expiring_position_worthless_keeps_full_credit(monkeypatch, logger):
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", as_of)
    state = strategy.state["SPY"]
    trade_id, proposal = state.open_trade_ids[0], state.proposals[0]
    credit = proposal.credit_received

    realized_pnl = friday_roll.close_expiring_position(engine, trade_id, proposal, "expire", spot=500.0, as_of_date=as_of)

    assert realized_pnl == pytest.approx(credit)  # both legs expire worthless -> keep the full credit
    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["exit_reason"] == "expired"


def test_close_expiring_position_close_call_pays_intrinsic_value(monkeypatch, logger):
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", as_of)
    state = strategy.state["SPY"]
    trade_id, proposal = state.open_trade_ids[0], state.proposals[0]
    credit = proposal.credit_received

    # spot breaches the 520 short call by $10
    realized_pnl = friday_roll.close_expiring_position(engine, trade_id, proposal, "close_call", spot=530.0, as_of_date=as_of)

    # buying back the call costs ~ intrinsic ($10) * 100 plus slippage; the put still expires worthless
    assert realized_pnl < credit
    assert realized_pnl == pytest.approx(credit - 10.0 * 100 * (1 + config.BACKTEST_SLIPPAGE_PCT), rel=0.01)


# -- estimate_cost_to_close --------------------------------------------------------


def test_estimate_cost_to_close_naked_strangle_buys_back_both_short_legs(monkeypatch, logger):
    monkeypatch.setattr(config, "BACKTEST_SLIPPAGE_PCT", 0.0)  # isolate from slippage for a clean hand-computation
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", as_of)
    proposal = strategy.state["SPY"].proposals[0]

    cost = friday_roll.estimate_cost_to_close(engine, proposal, _standard_chain())
    assert cost == pytest.approx(4.0 * 100)  # both legs at mid=2.0, contract_multiplier=100


def test_estimate_cost_to_close_returns_none_when_a_leg_is_missing_from_the_chain(monkeypatch, logger):
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", as_of)
    proposal = strategy.state["SPY"].proposals[0]

    thin_chain = pd.DataFrame([_chain_row(520.0, "CALL", 0.20)], columns=CHAIN_COLUMNS)  # put leg missing
    assert friday_roll.estimate_cost_to_close(engine, proposal, thin_chain) is None


def test_estimate_cost_to_close_nets_long_wing_proceeds_for_iron_condor(monkeypatch, logger):
    monkeypatch.setattr(config, "BACKTEST_SLIPPAGE_PCT", 0.0)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    chain = pd.DataFrame(
        [
            _chain_row(520.0, "CALL", 0.20, mid=2.0),
            _chain_row(480.0, "PUT", -0.20, mid=2.0),
            _chain_row(540.0, "CALL", 0.05, mid=0.50),
            _chain_row(460.0, "PUT", -0.05, mid=0.50),
        ],
        columns=CHAIN_COLUMNS,
    )
    ds = FakeDataSource(prices, ivs, chain)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", as_of, iron_condor=True)
    proposal = strategy.state["SPY"].proposals[0]
    assert proposal.structure == "iron_condor"

    cost = friday_roll.estimate_cost_to_close(engine, proposal, chain)
    # buy back both shorts (2.0+2.0), sell both longs back (0.50+0.50) -- net (4.0-1.0)*100
    assert cost == pytest.approx(3.0 * 100)


# -- check_early_exits --------------------------------------------------------------


def test_check_early_exits_triggers_stop_loss_and_resets_state(monkeypatch, logger):
    monkeypatch.setattr(config, "BACKTEST_SLIPPAGE_PCT", 0.0)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    entry_date = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = prices["SPY"].index[47].date()  # a week later -- not today
    proposal = strategy.state["SPY"].proposals[0]
    credit = proposal.credit_received

    # blow the underlying's mid way out -- cost to close now far exceeds
    # STOP_LOSS_MULTIPLE_OF_CREDIT (default 2.0) x credit
    stressed_chain = _standard_chain().copy()
    stressed_chain["mid"] = credit  # each leg's mid alone already implies 2x credit round-trip
    ds.chain = stressed_chain

    check_date = prices["SPY"].index[41]
    results = friday_roll.check_early_exits(engine, strategy, check_date, mode="backtest")

    assert len(results) == 1
    assert results[0]["reason"] == "stop_loss"
    assert not strategy.state["SPY"].open_trade_ids  # state reset, ticker free to re-enter
    assert strategy.state["SPY"].tranche_plan is None

    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[-1]["exit_reason"] == "stop_loss"
    assert trades.iloc[-1]["realized_pnl"] < 0


def test_check_early_exits_triggers_profit_target(monkeypatch, logger):
    monkeypatch.setattr(config, "BACKTEST_SLIPPAGE_PCT", 0.0)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    entry_date = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = prices["SPY"].index[47].date()

    # collapse mid toward zero -- captured pct comfortably clears
    # PROFIT_TARGET_PCT_OF_MAX_CREDIT (default 0.60)
    cheap_chain = _standard_chain().copy()
    cheap_chain["mid"] = 0.10
    ds.chain = cheap_chain

    check_date = prices["SPY"].index[41]
    results = friday_roll.check_early_exits(engine, strategy, check_date, mode="backtest")

    assert len(results) == 1
    assert results[0]["reason"] == "profit_target"
    assert not strategy.state["SPY"].open_trade_ids


def test_check_early_exits_leaves_position_open_when_no_rule_triggers(monkeypatch, logger):
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    entry_date = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = prices["SPY"].index[47].date()
    original_trade_id = strategy.state["SPY"].open_trade_ids[0]

    check_date = prices["SPY"].index[41]  # chain unchanged -- nowhere near either threshold
    results = friday_roll.check_early_exits(engine, strategy, check_date, mode="backtest")

    assert results == []
    assert strategy.state["SPY"].open_trade_ids == [original_trade_id]


def test_check_early_exits_skips_position_expiring_today(monkeypatch, logger):
    # today IS the scheduled roll date -- run_friday_roll's job, not this function's
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    entry_date = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", entry_date)
    expiration_date = prices["SPY"].index[47].date()
    strategy.state["SPY"].expiration = expiration_date

    stressed_chain = _standard_chain().copy()
    stressed_chain["mid"] = 1000.0
    ds.chain = stressed_chain

    results = friday_roll.check_early_exits(engine, strategy, expiration_date, mode="backtest")

    assert results == []
    assert strategy.state["SPY"].open_trade_ids  # untouched -- run_friday_roll handles today


def test_check_early_exits_leaves_position_open_when_chain_cannot_be_priced(monkeypatch, logger):
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    entry_date = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = prices["SPY"].index[47].date()
    original_trade_id = strategy.state["SPY"].open_trade_ids[0]

    ds.chain = pd.DataFrame(columns=CHAIN_COLUMNS)  # empty -- can't be priced today

    check_date = prices["SPY"].index[41]
    results = friday_roll.check_early_exits(engine, strategy, check_date, mode="backtest")

    assert results == []
    assert strategy.state["SPY"].open_trade_ids == [original_trade_id]


def test_check_early_exits_partial_exit_keeps_remaining_tranches_open(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)
    monkeypatch.setattr(config, "BACKTEST_SLIPPAGE_PCT", 0.0)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    entry_date = prices["SPY"].index[40]
    expiration_date = prices["SPY"].index[47].date()
    strategy.enter_position(engine, "SPY", entry_date, expiration=expiration_date)
    strategy.enter_position(engine, "SPY", entry_date, expiration=expiration_date)  # a second independent tranche
    state = strategy.state["SPY"]
    assert len(state.open_trade_ids) == 2
    surviving_id, stopped_id = state.open_trade_ids[0], state.open_trade_ids[1]

    # only stop out the second tranche: patch bankroll.evaluate_exit to trigger
    # only for that specific trade_id, isolating the "partial exit" bookkeeping
    # from needing two different real chains for two identical-strike tranches
    original_evaluate_exit = bankroll.evaluate_exit

    def _selective_evaluate_exit(*, trade_id, **kwargs):
        return original_evaluate_exit(trade_id=trade_id, **kwargs) if trade_id == stopped_id else None

    monkeypatch.setattr(bankroll, "evaluate_exit", _selective_evaluate_exit)
    stressed_chain = _standard_chain().copy()
    stressed_chain["mid"] = 1000.0
    ds.chain = stressed_chain

    check_date = prices["SPY"].index[41]
    results = friday_roll.check_early_exits(engine, strategy, check_date, mode="backtest")

    assert len(results) == 1
    assert results[0]["trade_id"] == stopped_id
    assert strategy.state["SPY"].open_trade_ids == [surviving_id]  # ticker still has an open position


# -- run_friday_roll integration --------------------------------------------------


def test_run_friday_roll_closes_and_reenters_when_still_qualified(monkeypatch, logger):
    # exercises the flat-sizing reentry path specifically (log_margin_sequencing
    # is only called there -- the dynamic-sizing path is covered separately by
    # test_run_friday_roll_reenters_via_dynamic_sizing_when_enabled), so this
    # must not depend on ETF_DYNAMIC_SIZING_ENABLED's ambient default
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(300, daily_sigma=0.003)}
    ivs = {"SPY": _flat_iv(300, level=0.20)}
    ivs["SPY"].iloc[200:] = 0.10  # keeps current IV percentile low so it still qualifies on requalification

    entry_date = prices["SPY"].index[250]
    expiration_date = prices["SPY"].index[257].date()  # a week later, treated as the expiration
    # Pin spot at both evaluation dates so it lines up with the static chain's
    # hardcoded 480/520 strikes, regardless of the (otherwise realistic, noisy)
    # price path used to drive the VRP screen's realized-vol calculation.
    spot_override = {entry_date.date(): 500.0, expiration_date: 500.0}
    ds = FakeDataSource(prices, ivs, _standard_chain(), spot_override=spot_override)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = expiration_date  # force this position to "expire" on our test date
    strategy.state["SPY"].rotation_count = 0

    results = friday_roll.run_friday_roll(engine, strategy, expiration_date, mode="backtest")

    assert len(results) == 1
    assert results[0]["ticker"] == "SPY"
    assert results[0]["decision"] == "expire"

    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 2  # original position closed, new one opened
    assert trades.iloc[0]["exit_reason"] == "expired"
    assert strategy.state["SPY"].open_trade_ids  # reentered

    decisions = logger.get_decisions()
    assert "margin_sequencing" in set(decisions["decision_type"])


def test_run_friday_roll_rotates_out_when_disqualified_at_rotation_limit(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(300, daily_sigma=0.05)}  # loud realized vol -> negative VRP
    ivs = {"SPY": _flat_iv(300, level=0.08)}  # IV well below realized vol -> fails VRP screen

    entry_date = prices["SPY"].index[250]
    expiration_date = prices["SPY"].index[257].date()
    spot_override = {entry_date.date(): 500.0, expiration_date: 500.0}
    ds = FakeDataSource(prices, ivs, _standard_chain(), spot_override=spot_override)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = expiration_date
    strategy.state["SPY"].rotation_count = config.ETF_ROTATION_WEEKS - 1  # this roll would hit the cap

    results = friday_roll.run_friday_roll(engine, strategy, expiration_date, mode="backtest")

    assert results[0]["reentered_trade_id"] is None
    assert strategy.state["SPY"].open_trade_ids == []  # rotated out, not reentered


# -- EtfPremiumWithRoll (multi-day backtest composition) -------------------------


def test_etf_premium_with_roll_reenters_automatically_across_a_multiday_run(monkeypatch, logger):
    """
    Regression test: strategy.on_bar alone only ever opens one position per
    ticker and never closes it, so a multi-day backtest would silently stop
    trading a ticker forever after its first fill. EtfPremiumWithRoll must roll
    the position through its weekly expiration without any extra CLI/test glue.
    """
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(300, daily_sigma=0.003)}
    ivs = {"SPY": _flat_iv(300, level=0.20)}
    ivs["SPY"].iloc[200:] = 0.10  # keeps IV percentile low enough to qualify throughout

    # Pin spot at 500 for every date in the run so it stays centered between the
    # static chain's 480/520 strikes across every weekly roll.
    all_dates = [d.date() for d in prices["SPY"].index]
    spot_override = {d: 500.0 for d in all_dates}
    ds = FakeDataSource(prices, ivs, _standard_chain(), spot_override=spot_override)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)
    runner = friday_roll.EtfPremiumWithRoll(strategy, mode="backtest")

    trading_days = list(prices["SPY"].index[250:280])  # spans at least two weekly expirations
    engine.run(runner, trading_days)

    trades = logger.get_trades(mode="backtest")
    assert len(trades) >= 2  # the original entry plus at least one roll


# -- iron condor closing (multi-leg, generic short/long handling) ----------------


def _wide_chain():
    # includes 5-delta wing strikes, unlike _standard_chain()'s 2 rows
    rows = [
        _chain_row(520.0, "CALL", 0.20),
        _chain_row(480.0, "PUT", -0.20),
        _chain_row(540.0, "CALL", 0.05, mid=0.30),  # deep-OTM wings realistically price far below the short legs
        _chain_row(460.0, "PUT", -0.05, mid=0.30),
    ]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


def test_close_expiring_position_iron_condor_settles_long_wings_at_intrinsic(monkeypatch, logger):
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _wide_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[40]
    strategy.enter_position(engine, "SPY", as_of, iron_condor=True)
    trade_id, proposal = strategy.state["SPY"].open_trade_ids[0], strategy.state["SPY"].proposals[0]
    assert proposal.structure == "iron_condor"
    credit = proposal.credit_received

    # spot breaches the short call (520) but stays well inside the long wing (540)
    realized_pnl = friday_roll.close_expiring_position(engine, trade_id, proposal, "close_call", spot=530.0, as_of_date=as_of)

    # the short call costs money to close, the long call wing is worthless at 530 (< 540),
    # the short/long puts both expire worthless -- net effect strictly worse than keeping full credit
    assert realized_pnl < credit
    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["exit_reason"] == "rolled"


def test_close_expiring_position_iron_condor_long_wing_pays_out_when_itm(monkeypatch, logger, tmp_path):
    """
    An iron condor's protective wing should sharply slow the rate of further
    loss once the underlying moves past it — a 10-point move fully inside the
    520/540 "at risk" zone (where the wing is still worthless) costs roughly
    the full slippage-adjusted intrinsic move; an equal 10-point move already
    well past the 540 wing should cost far less, since the long wing gains
    almost exactly what the short call loses (the two aren't billed identical
    fill mechanics — the short leg is actively closed with slippage, the long
    wing just settles at intrinsic — so the offset isn't pixel-perfect, but it
    must still be dramatically smaller than the unprotected zone's growth).
    """
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    prices = {"SPY": _price_series(60)}
    ivs = {"SPY": _flat_iv(60)}
    ds = FakeDataSource(prices, ivs, _wide_chain())
    as_of = prices["SPY"].index[40]

    def _pnl_at(spot, db_name):
        lg = TradeLogger(db_path=tmp_path / db_name)
        eng = BacktestEngine(ds, lg, starting_net_liq=1_000_000.0)
        strat = EtfPremiumStrategy(ds)
        strat.enter_position(eng, "SPY", as_of, iron_condor=True)
        trade_id, proposal = strat.state["SPY"].open_trade_ids[0], strat.state["SPY"].proposals[0]
        pnl = friday_roll.close_expiring_position(eng, trade_id, proposal, "close_call", spot=spot, as_of_date=as_of)
        lg.close()
        return pnl

    # both inside the uncapped zone (short strike 520 < spot < wing 540) -- wing is worthless at both points
    pnl_525 = _pnl_at(525.0, "a.sqlite3")
    pnl_535 = _pnl_at(535.0, "b.sqlite3")
    uncapped_delta = abs(pnl_535 - pnl_525)

    # both well past the wing (540) -- wing gains should nearly offset the short call's further losses
    pnl_585 = _pnl_at(585.0, "c.sqlite3")
    pnl_595 = _pnl_at(595.0, "d.sqlite3")
    capped_delta = abs(pnl_595 - pnl_585)

    assert capped_delta < uncapped_delta / 5  # dramatically smaller loss growth once the wing engages


# -- dynamic-sizing reentry through the Friday roll -------------------------------


def test_run_friday_roll_reenters_via_dynamic_sizing_when_enabled(monkeypatch, logger):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setattr(config, "CLOSE_FOR_DUST", False)
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    # This scenario deliberately drives sizing to the 3.0x multiplier cap to
    # guarantee the iron-condor conversion. At that extreme,
    # BPR_TICKER_CAP_PCT_OF_NAV's own headroom can size the re-entry large
    # enough to trip risk/bankroll.py's independent, structure-agnostic
    # MAX_RISK_PER_TRADE_PCT safety gate -- a real, intentional defense-in-depth
    # interaction (see config.py's BPR_TICKER_CAP_PCT_OF_NAV comment), not a bug.
    # Raised here so this test stays focused on re-entry/sizing mechanics rather
    # than that separate interaction.
    monkeypatch.setattr(config, "MAX_RISK_PER_TRADE_PCT", 0.15)

    prices = {"SPY": _price_series(300, daily_sigma=0.002)}  # quiet realized vol
    # elevated IV history with a recent step-down keeps the existing screen
    # passing (mean_vrp > 0, iv_percentile < 80) while landing VRP_Spread well
    # past the 0.15 cap -> multiplier=3x -> guarantees a nonzero first tranche
    # and triggers the iron-condor conversion (needs _wide_chain()'s wing strikes)
    ivs = {"SPY": pd.Series(0.35, index=prices["SPY"].index)}
    ivs["SPY"].iloc[270:] = 0.25

    entry_date = prices["SPY"].index[280]
    expiration_date = prices["SPY"].index[287].date()
    spot_override = {entry_date.date(): 500.0, expiration_date: 500.0}
    ds = FakeDataSource(prices, ivs, _wide_chain(), spot_override=spot_override)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EtfPremiumStrategy(ds)

    # flat-sized initial position (dynamic sizing wasn't consulted for this
    # helper call, matching how build_order/enter_position is used directly in tests)
    strategy.enter_position(engine, "SPY", entry_date)
    strategy.state["SPY"].expiration = expiration_date
    strategy.state["SPY"].rotation_count = 0

    results = friday_roll.run_friday_roll(engine, strategy, expiration_date, mode="backtest")

    assert results[0]["reentered_trade_id"] is not None
    state = strategy.state["SPY"]
    assert state.open_trade_ids
    assert state.proposals[0].structure == "iron_condor"
    assert state.proposals[0].size_multiplier == pytest.approx(3.0)
