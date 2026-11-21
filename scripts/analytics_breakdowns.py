#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Trade breakdown analytics off output/analytics/trades_master.csv -- one
group-by table per requested dimension (structure, rated/cold-start, SIC
sector, ticker, quarter, earnings season, VIX regime, win_prob/tail_risk/
richness/size buckets), each reporting trade count, win rate, avg return,
avg PnL, profit factor, expectancy, and a drawdown-contribution proxy.

`drawdown_contribution` definition, stated explicitly since "per-group
drawdown" isn't a standard, unambiguous quantity (drawdown is a property of
the COMBINED equity path, not cleanly separable): the sum of this group's
losing trades' realized_pnl that occurred while the OVERALL portfolio's
equity curve was below its running peak at that trade's exit -- i.e. "how
much did this group add to the pain during periods the book was already
underwater," not an isolated what-if of trading this group alone.

Usage:
    python scripts/analytics_breakdowns.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STARTING_NAV = 1_000_000.0


def _group_stats(df: pd.DataFrame, group_col: str, in_drawdown: pd.Series) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby(group_col, observed=True, dropna=False):
        pnl = g["realized_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        dd_contribution = g.loc[in_drawdown.reindex(g.index, fill_value=False), "realized_pnl"].clip(upper=0).sum()
        ret = g["return_on_bpr"].dropna().values if "return_on_bpr" in g else np.array([])
        sharpe = float(np.mean(ret) / np.std(ret, ddof=1)) if len(ret) > 1 and np.std(ret, ddof=1) > 0 else None
        downside = ret[ret < 0]
        sortino = float(np.mean(ret) / np.std(downside, ddof=1)) if len(downside) > 1 and np.std(downside, ddof=1) > 0 else None
        rows.append({
            "group": str(name),
            "trades": len(g),
            "win_rate": float(g["is_win"].mean()) if len(g) else None,
            "avg_return_on_bpr": float(g["return_on_bpr"].mean()) if "return_on_bpr" in g and g["return_on_bpr"].notna().any() else None,
            "avg_pnl": float(pnl.mean()) if len(g) else None,
            "total_pnl": float(pnl.sum()),
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
            "expectancy": float(pnl.mean()) if len(g) else None,
            "drawdown_contribution": float(dd_contribution),
            "sharpe_per_trade": sharpe,
            "sortino_per_trade": sortino,
        })
    result = pd.DataFrame(rows).sort_values("total_pnl", ascending=False)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/breakdowns.json")
    parser.add_argument("--min-ticker-trades", type=int, default=2, help="Min trades for a ticker to appear in the per-ticker breakdown (avoids n=1 noise dominating).")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"])
    df = df.sort_values("exit_ts").reset_index(drop=True)
    equity = STARTING_NAV + df["realized_pnl"].cumsum()
    in_drawdown = equity < equity.cummax()
    df["rated_or_cold_start"] = np.where(df["is_cold_start"], "cold_start", "rated")

    dims = {
        "structure": "structure",
        "rated_vs_cold_start": "rated_or_cold_start",
        "sic_sector": "sic_description",
        "quarter": "quarter",
        "earnings_season": "earnings_season",
        "vix_regime": "vix_regime",
        "win_prob_bucket": "win_prob_bucket",
        "tail_risk_bucket": "tail_risk_bucket",
        "richness_bucket": "richness_bucket",
        "iv30_rv30_bucket": "iv30_rv30_bucket",
        "kelly_size_bucket": "size_bucket",
    }

    output = {}
    for label, col in dims.items():
        table = _group_stats(df, col, in_drawdown)
        output[label] = table.to_dict(orient="records")
        print(f"\n=== {label} ===")
        print(table.to_string(index=False))

    ticker_counts = df["underlying"].value_counts()
    qualifying_tickers = ticker_counts[ticker_counts >= args.min_ticker_trades].index
    ticker_table = _group_stats(df[df["underlying"].isin(qualifying_tickers)], "underlying", in_drawdown)
    output["ticker"] = ticker_table.to_dict(orient="records")
    print(f"\n=== ticker (>= {args.min_ticker_trades} trades, {len(ticker_table)} tickers) ===")
    print(f"Best 10 by total P&L:\n{ticker_table.head(10).to_string(index=False)}")
    print(f"\nWorst 10 by total P&L:\n{ticker_table.tail(10).to_string(index=False)}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(output, f, default=str)
    print(f"\nWrote all breakdowns -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
