#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Trade-level distribution analytics (Phase 1 of the 2026-08-30 dashboard
extension request): histograms/summary stats for trade P&L, return-on-BPR,
holding period, credit received, and position size -- all read directly from
output/analytics/trades_master.csv, no synthetic data.

Two distributions the original request also asked for -- realized-move/
implied-move ratio and IV crush -- are NOT computed here: the trade journal
doesn't persist the underlying's exit-day spot price or exit-day IV (only
entry-side fields are stored), so they can't be read off this CSV directly.
They're computed separately in scripts/analytics_exit_mechanics.py via a
real replay against the same historical price/IV series the backtest itself
used -- not fabricated, just a different (heavier) computation path.

Usage:
    python scripts/analytics_distributions.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _hist(values: pd.Series, bins: int = 30) -> dict:
    values = values.dropna()
    if values.empty:
        return {"counts": [], "bin_edges": [], "n": 0}
    counts, edges = np.histogram(values, bins=bins)
    return {
        "counts": counts.tolist(),
        "bin_edges": [round(float(e), 4) for e in edges],
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "p10": float(values.quantile(0.10)),
        "p90": float(values.quantile(0.90)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/distributions.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"])
    df["holding_days"] = (df["exit_ts"] - df["entry_ts"]).dt.days
    df["return_on_bpr"] = df["realized_pnl"] / df["bpr"].replace(0, np.nan)

    report = {
        "pnl": _hist(df["realized_pnl"], bins=40),
        "return_on_bpr": _hist(df["return_on_bpr"].clip(-2, 2), bins=40),  # clipped for a readable axis -- a handful of tiny-BPR trades produce extreme ratios that would otherwise blow out the bin width for everything else
        "holding_period_days": _hist(df["holding_days"], bins=int(df["holding_days"].max() - df["holding_days"].min() + 1) if df["holding_days"].nunique() > 1 else 5),
        "credit_received": _hist(df["credit_received"], bins=40),
        "bpr_position_size": _hist(df["bpr"], bins=40),
        "by_structure": {
            structure: {
                "pnl": _hist(sub["realized_pnl"], bins=30),
                "return_on_bpr": _hist(sub["return_on_bpr"].clip(-2, 2), bins=30),
            }
            for structure, sub in df.groupby("structure")
        },
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, default=str)

    for key in ("pnl", "return_on_bpr", "holding_period_days", "credit_received", "bpr_position_size"):
        d = report[key]
        print(f"{key:24s} n={d['n']:4d}  mean={d['mean']:>12,.2f}  median={d['median']:>12,.2f}  "
              f"std={d['std']:>12,.2f}  [{d['min']:.2f}, {d['max']:.2f}]  p10={d['p10']:.2f}  p90={d['p90']:.2f}")

    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
