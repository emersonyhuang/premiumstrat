"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Normalizes raw Moomoo option-chain and market-snapshot payloads into a single
DataFrame with strike, call_put, bid/ask/mid, Greeks, and liquidity fields. The
parsing functions here are pure (records in, DataFrame out) so they can be exercised
in tests without a live OpenD connection, and reused unmodified by the backtest
engine's modeled-chain path. Only `fetch_option_chain_snapshot` touches the gateway.
"""
from __future__ import annotations

import logging
from datetime import date, datetime

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

CHAIN_COLUMNS = [
    "code",
    "strike",
    "call_put",
    "bid",
    "ask",
    "mid",
    "last",
    "iv",
    "delta",
    "gamma",
    "theta",
    "vega",
    "open_interest",
    "volume",
    "dte",
]


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def parse_chain_records(chain_records: list[dict]) -> pd.DataFrame:
    """Normalizes get_option_chain() records into code/strike/call_put/expiration."""
    if not chain_records:
        return pd.DataFrame(columns=["code", "strike", "call_put", "expiration"])
    df = pd.DataFrame(chain_records)
    out = pd.DataFrame(
        {
            "code": df["code"],
            "strike": pd.to_numeric(df["strike_price"], errors="coerce"),
            "call_put": df["option_type"].astype(str).str.upper().map({"CALL": "CALL", "PUT": "PUT"}),
            "expiration": df["strike_time"].apply(_to_date),
        }
    )
    return out


def parse_snapshot_records(snapshot_records: list[dict]) -> pd.DataFrame:
    """Normalizes get_market_snapshot() records into bid/ask/last/Greeks/liquidity."""
    if not snapshot_records:
        return pd.DataFrame(
            columns=["code", "bid", "ask", "last", "iv", "delta", "gamma", "theta", "vega", "open_interest", "volume"]
        )
    df = pd.DataFrame(snapshot_records)
    out = pd.DataFrame(
        {
            "code": df["code"],
            "bid": pd.to_numeric(df.get("bid_price"), errors="coerce"),
            "ask": pd.to_numeric(df.get("ask_price"), errors="coerce"),
            "last": pd.to_numeric(df.get("last_price"), errors="coerce"),
            "iv": pd.to_numeric(df.get("option_implied_volatility"), errors="coerce"),
            "delta": pd.to_numeric(df.get("option_delta"), errors="coerce"),
            "gamma": pd.to_numeric(df.get("option_gamma"), errors="coerce"),
            "theta": pd.to_numeric(df.get("option_theta"), errors="coerce"),
            "vega": pd.to_numeric(df.get("option_vega"), errors="coerce"),
            "open_interest": pd.to_numeric(df.get("option_open_interest"), errors="coerce"),
            "volume": pd.to_numeric(df.get("volume"), errors="coerce"),
        }
    )
    return out


def build_normalized_chain(
    chain_df: pd.DataFrame,
    snapshot_df: pd.DataFrame,
    quote_date,
    max_spread_pct_of_mid: float | None = None,
) -> pd.DataFrame:
    """
    Merges chain metadata with snapshot quotes, computes mid/dte, and rejects
    illiquid strikes (bid <= 0, or (ask - bid) / mid exceeding the configured
    fraction of mid). Returns a DataFrame matching CHAIN_COLUMNS.
    """
    max_spread_pct = max_spread_pct_of_mid or config.MAX_BID_ASK_SPREAD_PCT_OF_MID
    quote_date = _to_date(quote_date)

    merged = chain_df.merge(snapshot_df, on="code", how="inner")
    if merged.empty:
        logger.debug(
            "build_normalized_chain: 0 rows after merging %d chain rows with %d snapshot rows on 'code' "
            "-- codes didn't match at all (check code formatting), not a liquidity issue",
            len(chain_df), len(snapshot_df),
        )
        return pd.DataFrame(columns=CHAIN_COLUMNS)

    merged["mid"] = ((merged["bid"] + merged["ask"]) / 2).round(2)
    merged["dte"] = merged["expiration"].apply(lambda d: (d - quote_date).days)

    has_bid = merged["bid"] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        spread_pct = (merged["ask"] - merged["bid"]) / merged["mid"]
    within_spread = spread_pct <= max_spread_pct
    has_mid = merged["mid"] > 0
    liquid = has_bid & within_spread & has_mid

    filtered = merged.loc[liquid].copy()
    if filtered.empty:
        logger.debug(
            "build_normalized_chain: filtered %d merged rows down to 0 -- "
            "%d/%d had no bid, %d/%d exceeded max_spread_pct=%.2f (min observed spread_pct=%.3f), %d/%d had no mid",
            len(merged),
            (~has_bid).sum(), len(merged),
            (~within_spread & has_bid).sum(), len(merged), max_spread_pct,
            spread_pct[has_bid].min() if has_bid.any() else float("nan"),
            (~has_mid).sum(), len(merged),
        )
    filtered = filtered.rename(columns={"strike": "strike"})
    return filtered[CHAIN_COLUMNS].reset_index(drop=True)


def select_by_delta(
    chain_df: pd.DataFrame,
    target_delta: float,
    side: str,
    tolerance: float | None = None,
) -> pd.Series | None:
    """
    Returns the row (as a Series) from chain_df whose |delta| is closest to
    target_delta on the requested side ("CALL" or "PUT"), within `tolerance`.
    Returns None if no row qualifies.
    """
    tol = config.DELTA_SELECTION_TOLERANCE if tolerance is None else tolerance
    side = side.upper()
    candidates = chain_df[chain_df["call_put"] == side].copy()
    if candidates.empty:
        return None
    candidates["delta_diff"] = (candidates["delta"].abs() - target_delta).abs()
    candidates = candidates[candidates["delta_diff"] <= tol]
    if candidates.empty:
        return None
    best = candidates.sort_values("delta_diff").iloc[0]
    return best.drop(labels=["delta_diff"])


def iv_percentile(iv_series: pd.Series, current_iv: float | None = None, lookback_days: int | None = None) -> float:
    """
    Percentile rank (0-100) of current_iv (defaults to the series' last value)
    within the trailing `lookback_days` window of iv_series.
    """
    lookback = lookback_days or config.IV_RV_LOOKBACK_DAYS
    window = iv_series.dropna().iloc[-lookback:]
    if window.empty:
        return float("nan")
    reference = current_iv if current_iv is not None else window.iloc[-1]
    return float((window <= reference).mean() * 100)


def iv_rank(iv_series: pd.Series, current_iv: float | None = None, lookback_days: int | None = None) -> float:
    """
    (current_iv - min) / (max - min) * 100 over the trailing `lookback_days`
    window of iv_series.
    """
    lookback = lookback_days or config.IV_RV_LOOKBACK_DAYS
    window = iv_series.dropna().iloc[-lookback:]
    if window.empty:
        return float("nan")
    reference = current_iv if current_iv is not None else window.iloc[-1]
    lo, hi = window.min(), window.max()
    if hi == lo:
        return 0.0
    return float((reference - lo) / (hi - lo) * 100)


def fetch_option_chain_snapshot(client, underlying: str, expiration_date, quote_date=None) -> pd.DataFrame:
    """
    Live-gateway integration path (paper mode only): pulls the chain for
    `expiration_date` and a market snapshot of every returned option code, then
    normalizes them into the standard chain DataFrame. Backtesting never calls
    this function.
    """
    exp = _to_date(expiration_date)
    quote_date = _to_date(quote_date) if quote_date is not None else date.today()

    chain_records = client.get_option_chain(underlying, start=exp.isoformat(), end=exp.isoformat())
    chain_df = parse_chain_records(chain_records)
    if chain_df.empty:
        return pd.DataFrame(columns=CHAIN_COLUMNS)

    codes = chain_df["code"].tolist()
    snapshot_records = client.get_market_snapshot(codes)
    snapshot_df = parse_snapshot_records(snapshot_records)

    return build_normalized_chain(chain_df, snapshot_df, quote_date)
