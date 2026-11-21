#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Phase 3 of the 2026-08-30 dashboard extension: a full per-ticker research
table (>=2 trades), extending scripts/analytics_breakdowns.py's existing
"ticker" breakdown with max loss/max gain and average realized/implied move
ratio (joined from scripts/analytics_exit_mechanics.py's per-trade output).
Categorizes tickers as best/worst/most-consistent/most-volatile.

Usage:
    python scripts/analytics_ticker_research.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--per-trade-csv", default="output/analytics/exit_mechanics_per_trade.csv")
    parser.add_argument("--out-json", default="output/analytics/ticker_research.json")
    parser.add_argument("--min-trades", type=int, default=2)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv)
    df["return_on_bpr"] = df["realized_pnl"] / df["bpr"].replace(0, np.nan)
    if Path(args.per_trade_csv).exists():
        per_trade = pd.read_csv(args.per_trade_csv)
        df = df.merge(per_trade[["trade_id", "realized_over_implied"]], on="trade_id", how="left")
    else:
        df["realized_over_implied"] = np.nan

    rows = []
    for ticker, g in df.groupby("ticker"):
        if len(g) < args.min_trades:
            continue
        pnl = g["realized_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        ret = g["return_on_bpr"].dropna().values
        sharpe = float(np.mean(ret) / np.std(ret, ddof=1)) if len(ret) > 1 and np.std(ret, ddof=1) > 0 else None
        downside = ret[ret < 0]
        sortino = float(np.mean(ret) / np.std(downside, ddof=1)) if len(downside) > 1 and np.std(downside, ddof=1) > 0 else None
        rows.append({
            "ticker": ticker, "trades": int(len(g)),
            "total_pnl": float(pnl.sum()), "avg_pnl": float(pnl.mean()), "expectancy": float(pnl.mean()),
            "win_rate": float((pnl > 0).mean()),
            "sharpe_per_trade": sharpe, "sortino_per_trade": sortino,
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
            "avg_realized_over_implied": float(g["realized_over_implied"].mean()) if g["realized_over_implied"].notna().any() else None,
            "max_loss": float(pnl.min()), "max_gain": float(pnl.max()),
            "pnl_std": float(pnl.std(ddof=1)) if len(g) > 1 else 0.0,
        })
    tdf = pd.DataFrame(rows)

    def top(col, n=15, ascending=False):
        return tdf.sort_values(col, ascending=ascending).head(n)[
            ["ticker", "trades", "total_pnl", "win_rate", "sharpe_per_trade", "profit_factor", "max_loss", "max_gain"]
        ].to_dict("records")

    report = {
        "ticker_count": int(len(tdf)),
        "table": tdf.sort_values("total_pnl", ascending=False).to_dict("records"),
        "best_by_total_pnl": top("total_pnl"),
        "worst_by_total_pnl": top("total_pnl", ascending=True),
        "most_consistent": tdf[tdf["trades"] >= 3].sort_values("pnl_std").head(15)[
            ["ticker", "trades", "total_pnl", "win_rate", "pnl_std"]].to_dict("records"),
        "most_volatile": tdf[tdf["trades"] >= 3].sort_values("pnl_std", ascending=False).head(15)[
            ["ticker", "trades", "total_pnl", "win_rate", "pnl_std", "max_loss", "max_gain"]].to_dict("records"),
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, default=str)

    print(f"{report['ticker_count']} tickers with >= {args.min_trades} trades\n")
    print("=== Best 10 by total P&L ===")
    for r in report["best_by_total_pnl"][:10]:
        print(f"  {r['ticker']:6s} n={r['trades']:2d}  ${r['total_pnl']:>9,.0f}  win_rate={r['win_rate']:.2f}  max_loss=${r['max_loss']:>8,.0f}  max_gain=${r['max_gain']:>9,.0f}")
    print("\n=== Worst 10 by total P&L ===")
    for r in report["worst_by_total_pnl"][:10]:
        print(f"  {r['ticker']:6s} n={r['trades']:2d}  ${r['total_pnl']:>9,.0f}  win_rate={r['win_rate']:.2f}  max_loss=${r['max_loss']:>8,.0f}  max_gain=${r['max_gain']:>9,.0f}")
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
