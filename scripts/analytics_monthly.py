#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Monthly & annual performance analytics (Phase 1c of the 2026-08-30 dashboard
extension): a year x month returns-heatmap grid, monthly trade count/win
rate/profit factor, a year-over-year table, and best/worst months -- all
from output/analytics/trades_master.csv.

Usage:
    python scripts/analytics_monthly.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STARTING_NAV = 1_000_000.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/monthly.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"]).sort_values("exit_ts")
    df["year"] = df["exit_ts"].dt.year
    df["month"] = df["exit_ts"].dt.month
    df["ym"] = df["exit_ts"].dt.to_period("M").astype(str)

    def _stats(sub: pd.DataFrame) -> dict:
        pnl = sub["realized_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        return {
            "trades": int(len(sub)),
            "total_pnl": float(pnl.sum()),
            "pct_of_starting_nav": float(pnl.sum() / STARTING_NAV * 100),
            "win_rate": float((pnl > 0).mean()) if len(sub) else None,
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
        }

    monthly = {ym: _stats(sub) for ym, sub in df.groupby("ym")}

    # -- heatmap grid: rows=years, cols=1..12, cell=% of starting NAV --
    years = sorted(df["year"].unique())
    grid = []
    for y in years:
        row = []
        for m in range(1, 13):
            sub = df[(df["year"] == y) & (df["month"] == m)]
            row.append(round(float(sub["realized_pnl"].sum() / STARTING_NAV * 100), 3) if not sub.empty else None)
        grid.append(row)

    # -- year-over-year --
    yoy = {int(y): _stats(sub) for y, sub in df.groupby("year")}

    ranked_months = sorted(monthly.items(), key=lambda kv: kv[1]["total_pnl"])
    worst5 = ranked_months[:5]
    best5 = ranked_months[-5:][::-1]

    report = {
        "monthly": monthly,
        "heatmap_years": years,
        "heatmap_grid_pct_of_starting_nav": grid,
        "year_over_year": yoy,
        "best_months": [{"month": k, **v} for k, v in best5],
        "worst_months": [{"month": k, **v} for k, v in worst5],
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, default=str)

    print("=== Year-over-year ===")
    for y, s in sorted(yoy.items()):
        print(f"  {y}: {s['trades']:4d} trades, ${s['total_pnl']:>10,.0f} ({s['pct_of_starting_nav']:+.2f}% of starting NAV), win_rate={s['win_rate']:.3f}")
    print("\n=== Best 5 months ===")
    for m, s in best5:
        print(f"  {m}: ${s['total_pnl']:>10,.0f} ({s['trades']} trades)")
    print("\n=== Worst 5 months ===")
    for m, s in worst5:
        print(f"  {m}: ${s['total_pnl']:>10,.0f} ({s['trades']} trades)")
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
