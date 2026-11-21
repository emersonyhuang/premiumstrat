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


def _ohlc_from_daily_vol(n, daily_sigma, seed, start_price=100.0, start="2023-01-02", intraday_range=0.001):
    """OHLC with no overnight gap (open == prior close) and a thin intraday
    excursion -- isolates the estimator's sensitivity to the underlying path's
    volatility level without an overnight-gap component muddying the picture."""
    rng = np.random.default_rng(seed)
    log_rets = rng.normal(loc=0.0, scale=daily_sigma, size=n)
    closes = start_price * np.exp(np.cumsum(log_rets))
    opens = np.empty(n)
    opens[0] = start_price
    opens[1:] = closes[:-1]
    highs = np.maximum(opens, closes) * (1 + intraday_range)
    lows = np.minimum(opens, closes) * (1 - intraday_range)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=_dates(n, start))


def test_realized_vol_yang_zhang_quiet_path_lower_than_volatile_path():
    quiet = _ohlc_from_daily_vol(300, daily_sigma=0.002, seed=1)
    volatile = _ohlc_from_daily_vol(300, daily_sigma=0.04, seed=2)
    quiet_rv = vrp_screen.realized_vol_yang_zhang(quiet, window=20).dropna()
    volatile_rv = vrp_screen.realized_vol_yang_zhang(volatile, window=20).dropna()
    assert quiet_rv.mean() < volatile_rv.mean()
    assert (quiet_rv < 0.10).all()


def test_realized_vol_yang_zhang_captures_overnight_gap_invisible_to_close_to_close():
    # Close is dead flat every day (100 -> 100 -> 100...), so close-to-close
    # realized_vol() reads ~0 -- but the ticker gaps hard at the open each day
    # and reverts to flat by the close, which is exactly the overnight risk a
    # close-only estimator can never see. Yang-Zhang, using open/high/low too,
    # must pick this up.
    n = 60
    idx = _dates(n)
    rng = np.random.default_rng(4)
    closes = np.full(n, 100.0)
    gaps = rng.choice([0.05, -0.05], size=n)
    opens = 100.0 * np.exp(gaps)
    highs = np.maximum(opens, closes)
    lows = np.minimum(opens, closes)

    close_series = pd.Series(closes, index=idx)
    ohlc = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)

    close_to_close = vrp_screen.realized_vol(close_series, window=20).dropna()
    yang_zhang = vrp_screen.realized_vol_yang_zhang(ohlc, window=20).dropna()

    assert (close_to_close < 0.01).all()  # the close series is literally flat
    assert (yang_zhang > 0.30).all()  # overnight gaps are large and real


class _FakeSourceWithOhlc:
    def __init__(self, ohlc):
        self._ohlc = ohlc

    def get_price_ohlc(self, ticker):
        return self._ohlc

    def get_price_series(self, ticker):
        raise AssertionError("should not fall back to close-only when OHLC is available")


class _FakeSourceCloseOnly:
    def __init__(self, close_series):
        self._close_series = close_series

    def get_price_ohlc(self, ticker):
        return None

    def get_price_series(self, ticker):
        return self._close_series


def test_realized_vol_from_source_uses_yang_zhang_when_ohlc_available():
    ohlc = _ohlc_from_daily_vol(100, daily_sigma=0.02, seed=5)
    source = _FakeSourceWithOhlc(ohlc)
    expected = vrp_screen.realized_vol_yang_zhang(ohlc, window=20)
    actual = vrp_screen.realized_vol_from_source(source, "SPY", window=20)
    pd.testing.assert_series_equal(actual, expected)


def test_realized_vol_from_source_falls_back_to_close_to_close_without_ohlc():
    prices = _price_series_from_daily_vol(100, daily_sigma=0.02, seed=6)
    source = _FakeSourceCloseOnly(prices)
    expected = vrp_screen.realized_vol(prices, window=20)
    actual = vrp_screen.realized_vol_from_source(source, "SPY", window=20)
    pd.testing.assert_series_equal(actual, expected)


def test_bipower_variation_matches_realized_vol_for_a_smooth_diffusive_path():
    # a genuinely diffusive path (no isolated jumps) should have BPV close to
    # ordinary realized_vol() -- the two estimators should broadly agree
    # absent jumps, since jump-robustness only matters when jumps exist
    prices = _price_series_from_daily_vol(300, daily_sigma=0.01, seed=7)
    rv = vrp_screen.realized_vol(prices, window=60).dropna()
    bpv = vrp_screen.compute_bipower_variation(prices, window=60).dropna()
    common = rv.index.intersection(bpv.index)
    ratio = (bpv[common] / rv[common]).mean()
    assert 0.7 < ratio < 1.3  # roughly comparable, not wildly different


def test_bipower_variation_is_dampened_relative_to_realized_vol_with_an_isolated_jump():
    # inject one large isolated one-day jump into an otherwise quiet path --
    # ordinary realized_vol() (sum of squared returns) fully counts it, while
    # bipower variation (product of adjacent returns) dampens it because the
    # jump's neighbors are quiet
    n = 300
    rng = np.random.default_rng(8)
    log_rets = rng.normal(0.0, 0.002, n)
    log_rets[150] = 0.15  # one isolated +15% jump day
    prices = pd.Series(100.0 * np.exp(np.cumsum(log_rets)), index=_dates(n))

    # rolling(window).iloc[k] covers [k-window+1, k] -- pick k comfortably
    # inside [150, 150+window-1] so the jump at index 150 is still in-window
    window = 60
    as_of_idx = 150 + window // 2
    rv = vrp_screen.realized_vol(prices, window=window).iloc[as_of_idx]
    bpv = vrp_screen.compute_bipower_variation(prices, window=window).iloc[as_of_idx]
    assert bpv < rv


def test_jump_fraction_low_for_smooth_diffusive_path():
    prices = _price_series_from_daily_vol(300, daily_sigma=0.01, seed=7)
    jf = vrp_screen.compute_jump_fraction(prices, window=60).dropna()
    assert (jf < 0.3).mean() > 0.8  # mostly low jump fraction, no jumps injected


def test_jump_fraction_high_shortly_after_an_isolated_jump():
    n = 300
    rng = np.random.default_rng(8)
    log_rets = rng.normal(0.0, 0.002, n)
    log_rets[150] = 0.15
    prices = pd.Series(100.0 * np.exp(np.cumsum(log_rets)), index=_dates(n))

    window = 60
    jf = vrp_screen.compute_jump_fraction(prices, window=window).iloc[150 + window // 2]
    assert jf > 0.5


def test_jump_fraction_is_bounded_zero_to_one():
    prices = _price_series_from_daily_vol(300, daily_sigma=0.03, seed=9)
    jf = vrp_screen.compute_jump_fraction(prices, window=30).dropna()
    assert (jf >= 0.0).all()
    assert (jf <= 1.0).all()


def test_jump_fraction_nan_when_realized_vol_is_zero():
    # a perfectly flat price series has realized_vol() == 0 -- the jump
    # fraction ratio is undefined (0/0), must be NaN not a divide-by-zero error
    prices = pd.Series([100.0] * 100, index=_dates(100))
    jf = vrp_screen.compute_jump_fraction(prices, window=20)
    assert jf.dropna().empty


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
