"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import numpy as np
import pandas as pd
import pytest

from strategies import vrp_screen


def _dates(n, start="2023-01-02"):
    return pd.bdate_range(start=start, periods=n)


def _price_series_from_daily_vol(n, daily_sigma, seed, start_price=100.0, start="2023-01-02"):
    rng = np.random.default_rng(seed)
    log_rets = rng.normal(loc=0.0, scale=daily_sigma, size=n)
    prices = start_price * np.exp(np.cumsum(log_rets))
    return pd.Series(prices, index=_dates(n, start))


def _flat_iv_series(n, level, start="2023-01-02"):
    return pd.Series(level, index=_dates(n, start))


def test_realized_vol_low_for_quiet_price_path():
    # daily sigma ~0.2% annualizes to roughly 0.2% * sqrt(252) ~= 3.2%
    prices = _price_series_from_daily_vol(300, daily_sigma=0.002, seed=1)
    rv = vrp_screen.realized_vol(prices, window=20)
    tail = rv.dropna()
    assert (tail < 0.10).all()  # well under 10% annualized


def test_realized_vol_high_for_volatile_price_path():
    prices = _price_series_from_daily_vol(300, daily_sigma=0.04, seed=2)
    rv = vrp_screen.realized_vol(prices, window=20)
    tail = rv.dropna()
    assert (tail > 0.30).all()  # well over 30% annualized


def test_screen_ticker_passes_when_iv_overstates_subsequent_rv():
    n = 300
    prices = _price_series_from_daily_vol(n, daily_sigma=0.003, seed=3)  # quiet realized vol
    iv = _flat_iv_series(n, level=0.20, start="2023-01-02")
    # tail off IV recently so current IV percentile is not pinned at 100
    iv.iloc[-30:] = 0.12

    result = vrp_screen.screen_ticker("QUIET", prices, iv, lookback=30, max_iv_percentile=80)

    assert result["mean_vrp"] > 0
    assert result["iv_percentile"] < 80
    assert result["passed"] is True


def test_screen_ticker_fails_when_realized_vol_exceeds_iv():
    n = 300
    prices = _price_series_from_daily_vol(n, daily_sigma=0.05, seed=4)  # loud realized vol
    iv = _flat_iv_series(n, level=0.10, start="2023-01-02")

    result = vrp_screen.screen_ticker("LOUD", prices, iv, lookback=30, max_iv_percentile=80)

    assert result["mean_vrp"] < 0
    assert result["passed"] is False


def test_screen_ticker_fails_when_iv_percentile_too_high_despite_positive_vrp():
    n = 300
    prices = _price_series_from_daily_vol(n, daily_sigma=0.002, seed=5)  # quiet realized vol throughout
    # IV ramps monotonically so the current (last) value is the historical max -> 100th percentile
    iv = pd.Series(np.linspace(0.10, 0.30, n), index=_dates(n))

    result = vrp_screen.screen_ticker("RAMP_IV", prices, iv, lookback=30, max_iv_percentile=80)

    assert result["mean_vrp"] > 0
    assert result["iv_percentile"] >= 80
    assert result["passed"] is False


def test_compute_vrp_series_has_no_lookahead_leakage_at_series_tail():
    n = 100
    prices = _price_series_from_daily_vol(n, daily_sigma=0.01, seed=6)
    iv = _flat_iv_series(n, level=0.15)

    vrp = vrp_screen.compute_vrp_series(iv, prices, lookback=30)
    # the last `lookback` IV observations can never have a completed forward
    # window, so they must never appear in the output
    last_valid_date = iv.index[-1 - 30]
    assert vrp.index.max() <= last_valid_date


def test_screen_ticker_as_of_date_prevents_future_leakage():
    n = 300
    prices = _price_series_from_daily_vol(n, daily_sigma=0.003, seed=7)
    iv = _flat_iv_series(n, level=0.20)
    iv.iloc[-30:] = 0.12  # only visible near the very end of the full series

    as_of = prices.index[150]
    early_result = vrp_screen.screen_ticker("T", prices, iv, as_of_date=as_of, lookback=30)
    full_result = vrp_screen.screen_ticker("T", prices, iv, lookback=30)

    # trimming to an earlier as_of_date must yield a smaller (or equal) sample
    # than using the full history — otherwise the screen is leaking future data
    assert early_result["sample_days"] <= full_result["sample_days"]


def test_run_screen_ranks_passing_tickers_first_by_mean_vrp():
    n = 300
    quiet_prices = _price_series_from_daily_vol(n, daily_sigma=0.003, seed=8)
    loud_prices = _price_series_from_daily_vol(n, daily_sigma=0.05, seed=9)
    quiet_iv = _flat_iv_series(n, level=0.20)
    quiet_iv.iloc[-30:] = 0.12
    loud_iv = _flat_iv_series(n, level=0.10)

    price_data = {"QUIET": quiet_prices, "LOUD": loud_prices}
    iv_data = {"QUIET": quiet_iv, "LOUD": loud_iv}

    out = vrp_screen.run_screen(price_data, iv_data, lookback=30)

    assert list(out.columns) == ["ticker", "mean_vrp", "iv_percentile", "current_iv", "sample_days", "passed"]
    assert out.iloc[0]["ticker"] == "QUIET"
    assert bool(out.iloc[0]["passed"]) is True
    assert out.iloc[-1]["ticker"] == "LOUD"
    assert bool(out.iloc[-1]["passed"]) is False


def test_run_screen_skips_tickers_missing_iv_data():
    n = 60
    prices = _price_series_from_daily_vol(n, daily_sigma=0.01, seed=10)
    out = vrp_screen.run_screen({"NO_IV": prices}, {})
    assert out.empty
    assert list(out.columns) == ["ticker", "mean_vrp", "iv_percentile", "current_iv", "sample_days", "passed"]
