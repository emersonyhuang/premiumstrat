"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
from backtest.engine import BacktestEngine
from gateway.chain_parser import CHAIN_COLUMNS
from journal.trade_logger import TradeLogger
from strategies.etf_premium import EtfPremiumStrategy, next_weekly_expiration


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
        _chain_row(540.0, "CALL", 0.05),
        _chain_row(460.0, "PUT", -0.05),
    ]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


class FakeDataSource:
    def __init__(self, price_series, iv_series, chain):
        self.price_series = price_series
        self.iv_series = iv_series
        self.chain = chain

    def get_price_series(self, ticker):
        return self.price_series[ticker]

    def get_iv_series(self, ticker):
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


# -- screen_universe --------------------------------------------------------------


def test_screen_universe_skips_ticker_without_iv_proxy_mapping(monkeypatch, caplog):
    from strategies.etf_premium import EtfPremiumStrategy as EPS

    monkeypatch.setattr(config, "ETF_BASKET", ["SPY", "IWM"])
    monkeypatch.setattr(f"{EPS.__module__}.IV_PROXY_SYMBOL_MAP", {"SPY": "^VIX"})

    # IWM has no iv_series entry at all — if screen_universe tried to fetch it
    # anyway, this FakeDataSource would raise KeyError (standing in for the
    # real HistoricalDataSource's DataNotFoundError when no IV cache file
    # exists for an unconfigured ticker).
    prices = {"SPY": _price_series(300), "IWM": _price_series(300, seed=2)}
    ivs = {"SPY": _flat_iv(300)}
    ds = FakeDataSource(prices, ivs, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    with caplog.at_level("DEBUG", logger=EPS.__module__):
        screen = strategy.screen_universe(as_of_date=date(2024, 6, 3))

    assert "IWM" not in set(screen["ticker"])
    assert "SPY" in set(screen["ticker"])
    assert any("Skipping ticker" in message and "IWM" in message for message in caplog.messages)


def test_screen_universe_raises_when_mapped_ticker_is_missing_iv_data(monkeypatch):
    # SPY *is* configured (has a proxy entry) but its IV data is missing —
    # this should still fail loudly, not be silently skipped, since that would
    # hide a real "forgot to run download-data" mistake.
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    prices = {"SPY": _price_series(300)}
    ds = FakeDataSource(prices, {}, _standard_chain())
    strategy = EtfPremiumStrategy(ds)

    with pytest.raises(KeyError):
        strategy.screen_universe(as_of_date=date(2024, 6, 3))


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
    assert strategy.state["SPY"].open_trade_id == trade_id
    assert strategy.state["SPY"].proposal is not None
    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 1
    assert trades.iloc[0]["credit_received"] > 0


def test_on_bar_skips_ticker_with_open_position(monkeypatch, logger):
    prices = {"SPY": _price_series(300)}
    ivs = {"SPY": _flat_iv(300)}
    ivs["SPY"].iloc[-30:] = 0.10  # ensure iv_percentile is low enough to pass
    ds = FakeDataSource(prices, ivs, _standard_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)

    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    strategy = EtfPremiumStrategy(ds)

    as_of = prices["SPY"].index[250]
    strategy.state["SPY"].open_trade_id = "already-open"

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
    assert strategy.state["SPY"].open_trade_id is not None
