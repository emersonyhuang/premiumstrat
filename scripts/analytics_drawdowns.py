#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Drawdown-episode detection (Phase 1d of the 2026-08-30 dashboard extension):
walks the trade-by-trade equity curve and identifies every distinct
peak-to-recovery episode, ranked by depth, with start/end date, duration (in
trades and calendar days), trade count, and dominant loss reason within
that episode.

A "drawdown episode" here is defined the standard way: begins the first
trade AFTER a new equity peak, ends at the first trade that makes a NEW peak
again (a full recovery) -- an episode still in progress at the end of the
data is included and marked open=True.

Usage:
    python scripts/analytics_drawdowns.py --trades-csv output/analytics/trades_master.csv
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
    parser.add_argument("--out-json", default="output/analytics/drawdowns.json")
    parser.add_argument("--min-depth-pct", type=float, default=0.05, help="only report episodes deeper than this %% of NAV at the peak (default 0.05%%)")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"]).sort_values("exit_ts").reset_index(drop=True)
    pnl = df["realized_pnl"].values
    equity = STARTING_NAV + np.cumsum(pnl)
    running_peak = np.maximum.accumulate(equity)
    is_underwater = equity < running_peak

    episodes = []
    i = 0
    n = len(df)
    while i < n:
        if not is_underwater[i]:
            i += 1
            continue
        start = i
        peak_value = running_peak[i]
        while i < n and equity[i] < peak_value:
            i += 1
        end = i - 1  # last trade still underwater (inclusive)
        recovered = i < n  # False if the data ended while still underwater
        depth_dollars = float((equity[start:end + 1] - peak_value).min())
        depth_pct = depth_dollars / peak_value * 100
        if abs(depth_pct) < args.min_depth_pct:
            continue
        sub = df.iloc[start:end + 1]
        loss_reason_counts = sub[sub["realized_pnl"] < 0]["exit_reason"].value_counts()
        episodes.append({
            "start_date": df.iloc[start]["exit_ts"].strftime("%Y-%m-%d"),
            "end_date": df.iloc[end]["exit_ts"].strftime("%Y-%m-%d"),
            "recovered": bool(recovered),
            "depth_dollars": round(depth_dollars, 2),
            "depth_pct_of_nav": round(depth_pct, 4),
            "duration_trades": int(end - start + 1),
            "duration_calendar_days": int((df.iloc[end]["exit_ts"] - df.iloc[start]["exit_ts"]).days),
            "trades_in_episode": int(len(sub)),
            "losing_trades_in_episode": int((sub["realized_pnl"] < 0).sum()),
            "dominant_loss_reason": (loss_reason_counts.index[0] if len(loss_reason_counts) else None),
            "dominant_loss_reason_count": (int(loss_reason_counts.iloc[0]) if len(loss_reason_counts) else 0),
            "tickers_involved": sorted(str(t) for t in sub["ticker"].dropna().unique().tolist()),
        })

    episodes.sort(key=lambda e: e["depth_dollars"])  # most negative (deepest) first

    report = {
        "starting_nav": STARTING_NAV,
        "min_depth_pct_filter": args.min_depth_pct,
        "episode_count": len(episodes),
        "episodes": episodes,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, default=str)

    print(f"Found {len(episodes)} drawdown episodes deeper than {args.min_depth_pct}% of NAV\n")
    for e in episodes[:15]:
        status = "OPEN" if not e["recovered"] else "recovered"
        print(f"  {e['start_date']} -> {e['end_date']} ({status}): {e['depth_pct_of_nav']:+.3f}% (${e['depth_dollars']:>9,.0f}), "
              f"{e['duration_trades']:3d} trades / {e['duration_calendar_days']:4d} days, "
              f"dominant loss: {e['dominant_loss_reason']} x{e['dominant_loss_reason_count']}")
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
