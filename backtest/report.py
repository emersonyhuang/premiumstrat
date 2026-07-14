"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Backtest performance reporting: equity curve, max drawdown, per-trade PnL
distribution, win rate, average VRP captured, and the fraction of the backtest
period that rested on MODELED (Black-Scholes) chain prices vs. real HISTORICAL
chain snapshots. Every report carries `DISCLAIMER` — backtested results are
hypothetical and must never be presented as a forecast or a guarantee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from journal.trade_logger import TradeLogger

DISCLAIMER = (
    "Backtested results are hypothetical, subject to look-ahead and survivorship "
    "biases, and do not guarantee future paper or live performance."
)

TRADING_DAYS_PER_YEAR = 252


def _closed_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    return trades_df[trades_df["exit_ts"].notna()].copy()


def compute_equity_curve(trades_df: pd.DataFrame) -> pd.Series:
    """Cumulative realized PnL, indexed by exit_ts, over closed trades only."""
    closed = _closed_trades(trades_df).sort_values("exit_ts")
    if closed.empty:
        return pd.Series(dtype=float)
    curve = closed.set_index("exit_ts")["realized_pnl"].cumsum()
    return curve


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return 0.0
    running_peak = equity_curve.cummax()
    drawdown = running_peak - equity_curve
    return float(drawdown.max())


def compute_win_rate(trades_df: pd.DataFrame) -> float:
    closed = _closed_trades(trades_df)
    if closed.empty:
        return float("nan")
    return float((closed["realized_pnl"] > 0).mean())


def compute_pnl_distribution(trades_df: pd.DataFrame) -> dict:
    closed = _closed_trades(trades_df)
    pnl = closed["realized_pnl"].astype(float)
    if pnl.empty:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "count": int(pnl.shape[0]),
        "mean": float(pnl.mean()),
        "std": float(pnl.std()) if pnl.shape[0] > 1 else 0.0,
        "median": float(pnl.median()),
        "min": float(pnl.min()),
        "max": float(pnl.max()),
    }


def _realized_vol_over_window(price_series: pd.Series, start_ts, end_ts) -> float:
    start_ts, end_ts = pd.Timestamp(start_ts), pd.Timestamp(end_ts)
    window = price_series[(price_series.index >= start_ts) & (price_series.index <= end_ts)]
    if window.shape[0] < 2:
        return float("nan")
    log_returns = np.log(window / window.shift(1)).dropna()
    if log_returns.empty:
        return float("nan")
    return float(log_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def compute_avg_vrp_captured(trades_df: pd.DataFrame, price_data: dict[str, pd.Series] | None) -> float:
    """
    Average of (entry_iv - realized vol actually observed over the holding
    period) across closed trades — how much of the sold vol premium was, in
    hindsight, "real" edge versus vol that subsequently materialized anyway.
    Requires `price_data` (ticker -> price Series); returns NaN without it.
    """
    if not price_data:
        return float("nan")
    closed = _closed_trades(trades_df)
    if closed.empty:
        return float("nan")

    captured = []
    for _, row in closed.iterrows():
        prices = price_data.get(row["underlying"])
        if prices is None or pd.isna(row["entry_iv"]):
            continue
        rv = _realized_vol_over_window(prices, row["entry_ts"], row["exit_ts"])
        if not np.isnan(rv):
            captured.append(row["entry_iv"] - rv)

    if not captured:
        return float("nan")
    return float(np.mean(captured))


def compute_pnl_by_size_multiplier(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups closed trades by size_multiplier (rounded to 1 decimal, so tiny
    floating-point drift doesn't fragment an otherwise-identical bucket) and
    reports count/win_rate/mean/total PnL per bucket. A backtest with dynamic
    VRP sizing disabled (config.ETF_DYNAMIC_SIZING_ENABLED=False) has a single
    1.0x bucket — that's the "baseline" row to compare a scaled run against.
    """
    closed = _closed_trades(trades_df)
    columns = ["size_multiplier", "count", "win_rate", "mean_pnl", "total_pnl"]
    if closed.empty:
        return pd.DataFrame(columns=columns)

    closed = closed.copy()
    closed["size_multiplier"] = closed["size_multiplier"].fillna(1.0).round(1)
    grouped = (
        closed.groupby("size_multiplier")["realized_pnl"]
        .agg(count="count", win_rate=lambda s: float((s > 0).mean()), mean_pnl="mean", total_pnl="sum")
        .reset_index()
        .sort_values("size_multiplier")
        .reset_index(drop=True)
    )
    grouped["count"] = grouped["count"].astype(int)
    return grouped[columns]


def compute_chain_quality_fraction(chain_source_counts: dict | None) -> float:
    """Fraction of chain rows served that were MODELED rather than real HISTORICAL data."""
    if not chain_source_counts:
        return float("nan")
    modeled = chain_source_counts.get("MODELED", 0)
    historical = chain_source_counts.get("HISTORICAL", 0)
    total = modeled + historical
    if total == 0:
        return float("nan")
    return modeled / total


def generate_report(
    trade_logger: TradeLogger,
    mode: str = "backtest",
    price_data: dict[str, pd.Series] | None = None,
    chain_source_counts: dict | None = None,
    start=None,
    end=None,
) -> dict:
    """Builds a full backtest report dict from the trade journal. No forward-looking projections."""
    trades_df = trade_logger.get_trades(mode=mode)
    if start is not None or end is not None:
        entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if start is not None:
            trades_df = trades_df[entry_ts >= pd.Timestamp(start)]
            entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if end is not None:
            trades_df = trades_df[entry_ts <= pd.Timestamp(end)]

    equity_curve = compute_equity_curve(trades_df)
    return {
        "mode": mode,
        "trade_count": int(trades_df.shape[0]),
        "closed_trade_count": int(_closed_trades(trades_df).shape[0]),
        "equity_curve": equity_curve,
        "max_drawdown": compute_max_drawdown(equity_curve),
        "win_rate": compute_win_rate(trades_df),
        "pnl_distribution": compute_pnl_distribution(trades_df),
        "pnl_by_size_multiplier": compute_pnl_by_size_multiplier(trades_df),
        "avg_vrp_captured": compute_avg_vrp_captured(trades_df, price_data),
        "modeled_chain_fraction": compute_chain_quality_fraction(chain_source_counts),
        "disclaimer": DISCLAIMER,
    }
