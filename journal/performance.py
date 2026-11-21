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

from backtest.report import (
    compute_pnl_by_size_multiplier,
    compute_pnl_by_underlying,
    compute_pnl_distribution,
    compute_win_rate,
)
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


def debug_market_correlation_alignment(trades_df: pd.DataFrame, market_price_series: pd.Series | None) -> dict:
    """
    Diagnoses why compute_strategy_market_correlation returned nan (or would).
    Checks each of its early-return/skip conditions independently and reports
    which one(s) are actually responsible, rather than leaving you to guess
    between "no benchmark series", "no closed trades", "every trade's window
    fell outside the benchmark's date range", and "fewer than 2 usable
    (trade, market-return) pairs survived alignment".

    Returns a dict:
      - market_price_series_provided: bool
      - market_price_series_date_range: (min, max) or None
      - closed_trade_count: int
      - trades_date_range: (min entry_ts, max exit_ts) or None
      - trades_outside_market_date_range: int -- entry/exit falls outside the
        benchmark series entirely (a date-alignment problem, not missing data)
      - trades_with_insufficient_window: int -- overlaps the benchmark series
        but has < 2 points in the [entry_ts, exit_ts] window (e.g. a same-day
        entry/exit, or a benchmark series with gaps wider than the hold time)
      - usable_pairs: int -- what compute_strategy_market_correlation actually
        computed a return pair from
      - strategy_returns_zero_variance / market_returns_zero_variance: bool --
        a real (non-nan) corrcoef is still undefined/nan if either series is
        constant, e.g. every trade held for exactly one calendar day against a
        benchmark series that only updates weekly
      - diagnosis: a plain-English string naming the actual cause
    """
    result = {
        "market_price_series_provided": market_price_series is not None,
        "market_price_series_date_range": None,
        "closed_trade_count": 0,
        "trades_date_range": None,
        "trades_outside_market_date_range": 0,
        "trades_with_insufficient_window": 0,
        "usable_pairs": 0,
        "strategy_returns_zero_variance": False,
        "market_returns_zero_variance": False,
        "diagnosis": None,
    }

    if market_price_series is None:
        result["diagnosis"] = (
            "market_price_series was never supplied to compute_strategy_market_correlation -- "
            "this is the most common cause. See alpha_bot_engine.py's 'report' command, which "
            "must load a benchmark series (e.g. via --benchmark) and pass it through."
        )
        return result
    result["market_price_series_date_range"] = (market_price_series.index.min(), market_price_series.index.max())

    closed = trades_df[trades_df["exit_ts"].notna()]
    result["closed_trade_count"] = int(closed.shape[0])
    if closed.empty:
        result["diagnosis"] = "No closed trades in trades_df (only closed trades have both an entry_ts and exit_ts)."
        return result
    result["trades_date_range"] = (pd.Timestamp(closed["entry_ts"].min()), pd.Timestamp(closed["exit_ts"].max()))

    strategy_returns, market_returns = [], []
    for _, row in closed.iterrows():
        entry_ts, exit_ts = pd.Timestamp(row["entry_ts"]), pd.Timestamp(row["exit_ts"])
        if exit_ts < market_price_series.index.min() or entry_ts > market_price_series.index.max():
            result["trades_outside_market_date_range"] += 1
            continue
        window = market_price_series[(market_price_series.index >= entry_ts) & (market_price_series.index <= exit_ts)]
        if window.shape[0] < 2:
            result["trades_with_insufficient_window"] += 1
            continue
        market_return = (window.iloc[-1] - window.iloc[0]) / window.iloc[0]
        denom = abs(row["credit_received"]) if row["credit_received"] else 1.0
        strategy_returns.append(row["realized_pnl"] / denom)
        market_returns.append(market_return)

    result["usable_pairs"] = len(strategy_returns)
    if strategy_returns:
        result["strategy_returns_zero_variance"] = bool(np.isclose(np.std(strategy_returns), 0.0))
        result["market_returns_zero_variance"] = bool(np.isclose(np.std(market_returns), 0.0))

    if result["usable_pairs"] < 2:
        if result["trades_outside_market_date_range"] == result["closed_trade_count"]:
            result["diagnosis"] = (
                "Every closed trade's entry/exit falls entirely outside the benchmark series' "
                "date range -- a date-index misalignment (e.g. the benchmark cache wasn't "
                "downloaded/refreshed for this backtest's date range)."
            )
        elif result["trades_with_insufficient_window"] > 0:
            result["diagnosis"] = (
                "Trades overlap the benchmark's date range but each window has fewer than 2 "
                "benchmark price points (e.g. same-day entry/exit, or the benchmark series has "
                "gaps -- weekends/holidays not being handled the same way in both series)."
            )
        else:
            result["diagnosis"] = f"Only {result['usable_pairs']} usable (trade, market-return) pair(s) survived alignment; need >= 2."
    elif result["strategy_returns_zero_variance"] or result["market_returns_zero_variance"]:
        which = []
        if result["strategy_returns_zero_variance"]:
            which.append("strategy returns")
        if result["market_returns_zero_variance"]:
            which.append("market returns")
        result["diagnosis"] = (
            f"{' and '.join(which)} have ~zero variance across the {result['usable_pairs']} usable "
            "pairs (e.g. every trade realized an identical P&L, or the benchmark was flat over "
            "every trade's holding window) -- Pearson correlation is undefined for a constant series."
        )
    else:
        result["diagnosis"] = (
            f"No nan-causing condition found ({result['usable_pairs']} usable pairs, both series have "
            "variance) -- compute_strategy_market_correlation should return a real value; re-check it directly."
        )
    return result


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
    run_id: str | None = None,
) -> dict:
    """
    Builds a performance report dict from the journal, filterable by mode,
    entry-date range, and run_id. Pass `run_id` (see TradeLogger.get_run_ids /
    BacktestEngine.run_id) to scope this to one specific backtest evaluation --
    the journal persists across every CLI invocation, so re-running the same
    date window otherwise accumulates every prior run's trades into this report.
    """
    trades_df = trade_logger.get_trades(mode=mode, run_id=run_id)
    if start is not None or end is not None:
        entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if start is not None:
            trades_df = trades_df[entry_ts >= pd.Timestamp(start)]
            entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if end is not None:
            trades_df = trades_df[entry_ts <= pd.Timestamp(end)]

    return {
        "mode": mode,
        "run_id": run_id if run_id is not None else "(all runs -- pass run_id to scope to one)",
        "trade_count": int(trades_df.shape[0]),
        "closed_trade_count": int(trades_df["exit_ts"].notna().sum()),
        "win_rate": compute_win_rate(trades_df),
        "avg_pnl_per_trade": compute_avg_pnl_per_trade(trades_df),
        "pnl_distribution": compute_pnl_distribution(trades_df),
        "pnl_by_size_multiplier": compute_pnl_by_size_multiplier(trades_df),
        "pnl_by_underlying": compute_pnl_by_underlying(trades_df),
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
