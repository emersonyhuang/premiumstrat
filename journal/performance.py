"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

General-purpose journal analytics for the `report` CLI command (any mode — not
backtest-specific concepts like modeled-vs-historical chain fraction, which live in
backtest/report.py). Computes win rate, average PnL per trade, PnL distribution and
variance, correlation of strategy returns to the underlying's market returns, and
current portfolio-level Greeks exposure. Reuses backtest.report's win-rate/PnL
helpers rather than duplicating them. No forward-looking return projections are
generated anywhere in this module — it reports what happened, not what will happen.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.report import compute_pnl_by_size_multiplier, compute_pnl_distribution, compute_win_rate
from journal.trade_logger import TradeLogger


def compute_avg_pnl_per_trade(trades_df: pd.DataFrame) -> float:
    dist = compute_pnl_distribution(trades_df)
    return dist["mean"]


def compute_strategy_market_correlation(trades_df: pd.DataFrame, market_price_series: pd.Series | None) -> float:
    """
    Pearson correlation between each closed trade's realized return (realized_pnl
    normalized by the credit/premium at risk) and the underlying market's return
    over that trade's holding period. Requires at least two comparable closed
    trades with market data; otherwise NaN.
    """
    if market_price_series is None:
        return float("nan")
    closed = trades_df[trades_df["exit_ts"].notna()]
    if closed.empty:
        return float("nan")

    strategy_returns, market_returns = [], []
    for _, row in closed.iterrows():
        entry_ts, exit_ts = pd.Timestamp(row["entry_ts"]), pd.Timestamp(row["exit_ts"])
        window = market_price_series[(market_price_series.index >= entry_ts) & (market_price_series.index <= exit_ts)]
        if window.shape[0] < 2:
            continue
        market_return = (window.iloc[-1] - window.iloc[0]) / window.iloc[0]
        denom = abs(row["credit_received"]) if row["credit_received"] else 1.0
        strategy_return = row["realized_pnl"] / denom
        strategy_returns.append(strategy_return)
        market_returns.append(market_return)

    if len(strategy_returns) < 2:
        return float("nan")
    corr = np.corrcoef(strategy_returns, market_returns)[0, 1]
    return float(corr) if not np.isnan(corr) else float("nan")


def compute_portfolio_greeks_exposure(leg_snapshots: list[dict]) -> dict:
    """
    Aggregates net portfolio Greeks from a list of currently-open leg snapshots,
    each a dict with keys: side ("SHORT"|"LONG"), qty, delta, gamma, theta, vega.
    Per-contract exposure (not multiplied by a contract multiplier) — callers
    fetch each leg's current Greeks from live/backtest chain data before calling
    this; it does no data fetching itself.
    """
    totals = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    for leg in leg_snapshots:
        sign = 1.0 if leg.get("side", "LONG").upper() == "LONG" else -1.0
        qty = leg.get("qty", 1)
        for greek in totals:
            totals[greek] += sign * qty * leg.get(greek, 0.0)
    return totals


def generate_performance_report(
    trade_logger: TradeLogger,
    mode: str | None = None,
    market_price_series: pd.Series | None = None,
    leg_snapshots: list[dict] | None = None,
    start=None,
    end=None,
) -> dict:
    """Builds a performance report dict from the journal, filterable by mode and entry-date range."""
    trades_df = trade_logger.get_trades(mode=mode)
    if start is not None or end is not None:
        entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if start is not None:
            trades_df = trades_df[entry_ts >= pd.Timestamp(start)]
            entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if end is not None:
            trades_df = trades_df[entry_ts <= pd.Timestamp(end)]

    return {
        "mode": mode,
        "trade_count": int(trades_df.shape[0]),
        "closed_trade_count": int(trades_df["exit_ts"].notna().sum()),
        "win_rate": compute_win_rate(trades_df),
        "avg_pnl_per_trade": compute_avg_pnl_per_trade(trades_df),
        "pnl_distribution": compute_pnl_distribution(trades_df),
        "pnl_by_size_multiplier": compute_pnl_by_size_multiplier(trades_df),
        "strategy_market_correlation": compute_strategy_market_correlation(trades_df, market_price_series),
        "portfolio_greeks_exposure": (
            compute_portfolio_greeks_exposure(leg_snapshots) if leg_snapshots is not None else None
        ),
    }


def export_report_csv(report: dict, path: str | Path) -> None:
    """Flattens a performance report dict to a simple two-column CSV (metric, value)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in report.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    writer.writerow([f"{key}.{sub_key}", sub_value])
            elif isinstance(value, pd.DataFrame):
                # e.g. pnl_by_size_multiplier: one bucket per row, keyed by its first column's value
                bucket_col = value.columns[0]
                for _, row in value.iterrows():
                    for col in value.columns[1:]:
                        writer.writerow([f"{key}[{row[bucket_col]}].{col}", row[col]])
            else:
                writer.writerow([key, value])
