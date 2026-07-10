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
