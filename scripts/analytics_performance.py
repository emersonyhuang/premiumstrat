#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Performance analytics off output/analytics/trades_master.csv: equity curve,
drawdown, rolling PnL/win-rate/profit-factor/expectancy, monthly returns,
trade-outcome distribution, and Sharpe/Sortino.

IMPORTANT convention, stated explicitly because this differs from the usual
daily-bar definition: this strategy trades EVENTS, not a fixed calendar
cadence (some days have 0 trades, some have several) -- so "Sharpe/Sortino
ratio over time" here is computed on a rolling window of PER-TRADE returns
(realized_pnl / bpr, i.e. return on capital actually risked for that trade),
NOT annualized to a daily/yearly rate the way a continuously-traded
strategy's Sharpe would be. Treat these as a relative, comparable-to-itself
measure of risk-adjusted consistency across time and across parameter
sweeps, not as a Sharpe ratio directly comparable to a buy-and-hold index's.

Usage:
    python scripts/analytics_performance.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STARTING_NAV = 1_000_000.0


def rolling_sharpe(returns: pd.Series, window: int) -> pd.Series:
    mean = returns.rolling(window).mean()
    std = returns.rolling(window).std(ddof=1)
    return (mean / std.replace(0, np.nan))


def rolling_sortino(returns: pd.Series, window: int) -> pd.Series:
    def _sortino(x):
        downside = x[x < 0]
        dd = np.std(downside, ddof=1) if len(downside) > 1 else np.nan
        return np.mean(x) / dd if dd and dd > 0 else np.nan
    return returns.rolling(window).apply(_sortino, raw=True)


def rolling_profit_factor(pnl: pd.Series, window: int) -> pd.Series:
    def _pf(x):
        wins = x[x > 0].sum()
        losses = -x[x < 0].sum()
        return wins / losses if losses > 0 else np.nan
    return pnl.rolling(window).apply(_pf, raw=True)


def rolling_max_drawdown_pct(pnl: pd.Series, window: int, running_nav_at_window_start: pd.Series) -> pd.Series:
    """
    The worst peak-to-trough drawdown WITHIN each rolling window's own
    cumulative sub-path (not the running-max-since-inception drawdown the
    main `drawdown_pct` series already tracks) -- i.e. "how bad did it get
    during just this stretch of N trades", as a % of the NAV level the
    window started at. Different question from the whole-history drawdown
    curve: a window can show a real, sharp double-digit-percent drawdown
    even while the strategy's all-time equity curve is still climbing.
    """
    def _window_dd(values, nav_start):
        sub_equity = nav_start + np.cumsum(values)
        sub_peak = np.maximum.accumulate(sub_equity)
        dd = (sub_equity - sub_peak) / sub_peak
        return dd.min()
    out = [np.nan] * len(pnl)
    vals = pnl.values
    navs = running_nav_at_window_start.values
    for i in range(window - 1, len(pnl)):
        out[i] = _window_dd(vals[i - window + 1 : i + 1], navs[i - window + 1])
    return pd.Series(out, index=pnl.index)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/performance.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"])
    df = df.sort_values("exit_ts").reset_index(drop=True)
    pnl = df["realized_pnl"]
    per_trade_return = (df["realized_pnl"] / df["bpr"].replace(0, np.nan)).fillna(0.0)

    equity = STARTING_NAV + pnl.cumsum()
    running_max = equity.cummax()
    drawdown_dollars = equity - running_max
    drawdown_pct = drawdown_dollars / running_max

    rolling30_pnl = pnl.rolling(30).sum()
    rolling50_pnl = pnl.rolling(50).sum()
    rolling30_winrate = df["is_win"].rolling(30).mean()
    rolling30_pf = rolling_profit_factor(pnl, 30)
    rolling30_sharpe = rolling_sharpe(per_trade_return, 30)
    rolling30_sortino = rolling_sortino(per_trade_return, 30)
    rolling30_expectancy = pnl.rolling(30).mean()  # == "rolling average trade" -- same statistic, both names used downstream
    nav_at_trade_start = equity.shift(1).fillna(STARTING_NAV)
    rolling30_maxdd = rolling_max_drawdown_pct(pnl, 30, nav_at_trade_start)

    # monthly returns heatmap: sum of realized_pnl per (year, month), as % of NAV at that month's start
    df["month"] = df["exit_ts"].dt.to_period("M").astype(str)
    monthly_pnl = df.groupby("month")["realized_pnl"].sum()
    month_start_equity = equity.groupby(df["month"]).first() - df.groupby("month")["realized_pnl"].sum()  # approx equity entering the month
    monthly_pct = (monthly_pnl / STARTING_NAV * 100)  # simple % of starting NAV, avoids compounding-base ambiguity

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    total_days = (df["exit_ts"].max() - df["entry_ts"].min()).days
    cagr = (equity.iloc[-1] / STARTING_NAV) ** (365.25 / total_days) - 1 if total_days > 0 else float("nan")

    summary = {
        "starting_nav": STARTING_NAV,
        "ending_equity": float(equity.iloc[-1]),
        "total_pnl": float(pnl.sum()),
        "total_trades": int(len(df)),
        "win_rate": float(df["is_win"].mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
        "expectancy": float(pnl.mean()),
        "max_drawdown_dollars": float(drawdown_dollars.min()),
        "max_drawdown_pct": float(drawdown_pct.min()),
        "cagr": float(cagr),
        "days_in_period": int(total_days),
        "overall_sharpe_per_trade": float(per_trade_return.mean() / per_trade_return.std(ddof=1)),
        "overall_sortino_per_trade": float(per_trade_return.mean() / per_trade_return[per_trade_return < 0].std(ddof=1)) if (per_trade_return < 0).sum() > 1 else None,
    }

    series = {
        "exit_dates": df["exit_ts"].dt.strftime("%Y-%m-%d").tolist(),
        "equity": equity.round(2).tolist(),
        "drawdown_pct": (drawdown_pct * 100).round(3).tolist(),
        "rolling30_pnl": rolling30_pnl.round(2).where(rolling30_pnl.notna(), None).tolist(),
        "rolling50_pnl": rolling50_pnl.round(2).where(rolling50_pnl.notna(), None).tolist(),
        "rolling30_winrate": rolling30_winrate.round(4).where(rolling30_winrate.notna(), None).tolist(),
        "rolling30_profit_factor": rolling30_pf.round(3).where(np.isfinite(rolling30_pf), None).tolist(),
        "rolling30_sharpe": rolling30_sharpe.round(3).where(np.isfinite(rolling30_sharpe), None).tolist(),
        "rolling30_sortino": rolling30_sortino.round(3).where(np.isfinite(rolling30_sortino), None).tolist(),
        "rolling30_expectancy": rolling30_expectancy.round(2).where(rolling30_expectancy.notna(), None).tolist(),
        "rolling30_avg_trade": rolling30_expectancy.round(2).where(rolling30_expectancy.notna(), None).tolist(),
        "rolling30_max_drawdown_pct": (rolling30_maxdd * 100).round(3).where(rolling30_maxdd.notna(), None).tolist(),
        "monthly_labels": monthly_pct.index.tolist(),
        "monthly_pct_of_starting_nav": monthly_pct.round(3).tolist(),
        "pnl_histogram_raw": pnl.round(0).tolist(),
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"summary": summary, "series": series}, f, default=str)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote series data -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
