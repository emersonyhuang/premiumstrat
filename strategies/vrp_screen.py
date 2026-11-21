"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

VRP (volatility risk premium) screen: for each candidate ticker, compares historical
implied volatility against the realized volatility that subsequently materialized,
and ranks tickers by whether IV has tended to overstate realized vol.

This module is pure computation over price/IV history (pandas Series in, DataFrame
out) — it never touches the gateway or the backtest engine, so it can be unit tested
against synthetic price series in isolation.

Look-ahead bias note: `compute_vrp_series` deliberately compares each historical IV
observation against the realized vol that *subsequently* occurred (via a backward
shift), which is exactly the retrospective comparison a VRP backtest needs. This is
NOT a live trading signal by itself — it only produces a value once the forward
window has actually elapsed. Callers (including the backtest engine) must pass in
only price/IV history known as of the evaluation date; the trailing NaNs this
function produces near the end of the series are the mechanism that prevents
look-ahead leakage, not an incidental side effect to be "cleaned up".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from gateway.chain_parser import iv_percentile

TRADING_DAYS_PER_YEAR = 252


def realized_vol(price_series: pd.Series, window: int | None = None) -> pd.Series:
    """Trailing annualized close-to-close realized volatility over `window` days."""
    window = window or config.REALIZED_VOL_WINDOW_DAYS
    log_returns = np.log(price_series / price_series.shift(1))
    return log_returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def realized_vol_yang_zhang(ohlc: pd.DataFrame, window: int | None = None) -> pd.Series:
    """
    Trailing annualized Yang-Zhang realized volatility over `window` days.

    Close-to-close realized_vol() only sees the daily closing print, so it's
    blind to overnight gap risk -- the move between yesterday's close and
    today's open. That matters most for currency-hedged and single-country ETFs
    in this basket, which routinely gap on overnight/overseas news. Yang-Zhang
    (Yang & Zhang, 2000) decomposes variance into an overnight term, an
    open-to-close term, and the drift-independent Rogers-Satchell term, and
    combines them with the estimator's derived weight `k`:

        YZ_variance = V_overnight + k * V_open_to_close + (1 - k) * V_rogers_satchell
        k = 0.34 / (1.34 + (window + 1) / (window - 1))

    `ohlc` must have open/high/low/close columns (see
    backtest.data_loader.load_price_ohlc_history); use realized_vol() when only
    close prices are available.
    """
    window = window or config.REALIZED_VOL_WINDOW_DAYS
    o, h, l, c = ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"]
    prev_close = c.shift(1)

    overnight = np.log(o / prev_close)
    open_to_close = np.log(c / o)
    rogers_satchell = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)

    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    yz_variance = (
        overnight.rolling(window).var()
        + k * open_to_close.rolling(window).var()
        + (1 - k) * rogers_satchell.rolling(window).mean()
    )
    # Estimator noise can push the combined variance slightly negative in small
    #/quiet samples; clip before sqrt rather than propagate NaN from a real
    # (if noisy) reading.
    return np.sqrt(yz_variance.clip(lower=0.0) * TRADING_DAYS_PER_YEAR)


def realized_vol_from_source(data_source, ticker: str, window: int | None = None) -> pd.Series:
    """
    Yang-Zhang realized vol when `data_source` has open/high/low/close history
    for `ticker` (captures overnight gap risk); falls back to close-to-close
    realized_vol() when it only has close prices (e.g. an older cache or a
    non-IBKR data source). This is the one place callers should go through
    rather than calling realized_vol/realized_vol_yang_zhang directly, so the
    fallback logic lives in exactly one spot.
    """
    ohlc = data_source.get_price_ohlc(ticker) if hasattr(data_source, "get_price_ohlc") else None
    if ohlc is not None:
        return realized_vol_yang_zhang(ohlc, window=window)
    return realized_vol(data_source.get_price_series(ticker), window=window)


def compute_bipower_variation(price_series: pd.Series, window: int | None = None) -> pd.Series:
    """
    Trailing annualized bipower variation (Barndorff-Nielsen & Shephard) over
    `window` days, expressed as a volatility (sqrt of variance) so it's
    directly comparable to realized_vol()'s units:

        BPV_variance = (pi/2) * mean(|r_t| * |r_{t-1}|) * 252

    Unlike ordinary realized variance (sum/mean of squared returns, what
    realized_vol() is built on), which counts any single large-return day at
    full weight, bipower variation is a JUMP-ROBUST estimator: an isolated
    jump return r_t gets dampened by being multiplied against its (typically
    much smaller) neighboring return |r_{t-1}|, so BPV estimates the
    CONTINUOUS/diffusive component of volatility alone. Comparing this
    against ordinary realized_vol() over the same window isolates how much of
    a ticker's recent vol came from discrete jumps vs. smooth day-to-day
    diffusion -- see compute_jump_fraction.
    """
    window = window or config.REALIZED_VOL_WINDOW_DAYS
    log_returns = np.log(price_series / price_series.shift(1))
    abs_products = log_returns.abs() * log_returns.abs().shift(1)
    bpv_variance = (np.pi / 2) * abs_products.rolling(window).mean() * TRADING_DAYS_PER_YEAR
    return np.sqrt(bpv_variance.clip(lower=0.0))


def compute_jump_fraction(price_series: pd.Series, window: int | None = None) -> pd.Series:
    """
    Fraction (0.0-1.0, clipped) of trailing realized variance attributable to
    JUMPS rather than continuous diffusion: 1 - (BPV_variance / RV_variance),
    comparing bipower variation (jump-robust, see compute_bipower_variation)
    against ordinary close-to-close realized_vol() over the same window. A
    short-strangle/condor seller is short gamma against TAIL JUMPS
    specifically, not smooth diffusion -- a rich-looking IV/RV spread driven
    mostly by one past jump (a Fed surprise, an EM currency shock, a
    commodity supply shock) rather than genuinely elevated day-to-day vol is
    a materially different, non-earnings risk this project's earnings-
    calendar/FOMC-window avoidance doesn't otherwise catch. NaN where
    realized_vol() is exactly 0 (no diffusion at all -- the ratio is
    undefined, not "all jump").
    """
    window = window or config.REALIZED_VOL_WINDOW_DAYS
    rv = realized_vol(price_series, window=window)
    bpv = compute_bipower_variation(price_series, window=window)
    rv_variance = rv ** 2
    bpv_variance = bpv ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        jump_fraction = 1.0 - (bpv_variance / rv_variance)
    jump_fraction = jump_fraction.where(rv_variance > 0)
    return jump_fraction.clip(lower=0.0, upper=1.0)


def compute_vrp_series(iv_series: pd.Series, price_series: pd.Series, lookback: int | None = None) -> pd.Series:
    """
    vrp_series = iv_series - realized_vol_series.shift(-lookback), where
    realized_vol_series is computed with a window matching `lookback` (the IV's
    constant-maturity tenor), so IV(t) is compared against the RV that actually
    materialized over [t, t+lookback]. NaN at the head (rolling warm-up) and tail
    (forward window not yet elapsed) are dropped.
    """
    lookback = lookback or config.IV_RV_MATURITY_DAYS
    rv = realized_vol(price_series, window=lookback)

    common_idx = iv_series.index.intersection(rv.index)
    iv_aligned = iv_series.reindex(common_idx)
    rv_aligned = rv.reindex(common_idx)

    forward_rv = rv_aligned.shift(-lookback)
    return (iv_aligned - forward_rv).dropna()


def screen_ticker(
    ticker: str,
    price_series: pd.Series,
    iv_series: pd.Series,
    as_of_date=None,
    lookback: int | None = None,
    max_iv_percentile: float | None = None,
) -> dict:
    """
    Screens a single ticker. If `as_of_date` is given, price/IV history is trimmed
    to that date first, so the caller controls exactly what's "known" at evaluation
    time — this is the look-ahead-bias guard for backtest callers.
    """
    lookback = lookback or config.IV_RV_MATURITY_DAYS
    max_pctile = max_iv_percentile if max_iv_percentile is not None else config.MAX_IV_PERCENTILE

    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date)
        price_series = price_series[price_series.index <= cutoff]
        iv_series = iv_series[iv_series.index <= cutoff]

    vrp = compute_vrp_series(iv_series, price_series, lookback=lookback)
    mean_vrp = float(vrp.mean()) if not vrp.empty else float("nan")
    sample_days = int(vrp.shape[0])

    current_iv = float(iv_series.iloc[-1]) if not iv_series.empty else float("nan")
    iv_pctile = iv_percentile(iv_series, current_iv=current_iv, lookback_days=config.IV_RV_LOOKBACK_DAYS)

    passed = bool(
        not np.isnan(mean_vrp) and mean_vrp > 0 and not np.isnan(iv_pctile) and iv_pctile < max_pctile
    )

    return {
        "ticker": ticker,
        "mean_vrp": mean_vrp,
        "iv_percentile": iv_pctile,
        "current_iv": current_iv,
        "sample_days": sample_days,
        "passed": passed,
    }


def run_screen(
    price_data: dict[str, pd.Series],
    iv_data: dict[str, pd.Series],
    as_of_date=None,
    lookback: int | None = None,
    max_iv_percentile: float | None = None,
) -> pd.DataFrame:
    """
    Runs `screen_ticker` over every ticker present in both `price_data` and
    `iv_data`, returning a ranked watchlist DataFrame (passing tickers first,
    ranked by mean_vrp descending).
    """
    rows = []
    for ticker in price_data:
        if ticker not in iv_data:
            continue
        rows.append(
            screen_ticker(
                ticker,
                price_data[ticker],
                iv_data[ticker],
                as_of_date=as_of_date,
                lookback=lookback,
                max_iv_percentile=max_iv_percentile,
            )
        )

    columns = ["ticker", "mean_vrp", "iv_percentile", "current_iv", "sample_days", "passed"]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows, columns=columns)
    return df.sort_values(["passed", "mean_vrp"], ascending=[False, False]).reset_index(drop=True)
