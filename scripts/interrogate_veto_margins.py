#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Interrogation Q2: "Find cases where the strategy barely passed a veto versus
cases where it passed by a huge margin. Compare their outcomes."

Uses the FULL decision log (canonical_decision_log.json -- includes vetoed
candidates too, not just funded trades) to compute each PASSING candidate's
margin over each of the three veto layers, then compares outcomes between
the thinnest-margin decile and the widest-margin decile for the layer that
actually binds (VRP-richness -- liquidity never binds, tail-risk rarely
binds, per the funnel already on the dashboard).

Usage:
    python scripts/interrogate_veto_margins.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import config


def main() -> int:
    raw = json.load(open("output/analytics/canonical_decision_log.json"))
    log = pd.DataFrame(raw)

    trades = pd.read_csv("output/analytics/trades_master.csv")
    trades_by_key = trades.set_index(["ticker", "date"])

    # -- Layer 3 (VRP richness) margin: richness_z - EARNINGS_V2_MIN_RICHNESS_Z --
    passed_richness = log[(log["failed_layer"].isna()) | (log["failed_layer"] == "")].copy()
    passed_richness = passed_richness[passed_richness["richness_z"].notna()]
    passed_richness["richness_margin"] = passed_richness["richness_z"] - config.EARNINGS_V2_MIN_RICHNESS_Z

    passed_richness["key"] = list(zip(passed_richness["ticker"], passed_richness["date"]))
    trades["key"] = list(zip(trades["ticker"], trades["date"]))
    merged = passed_richness.merge(trades[["key", "realized_pnl", "is_win", "exit_reason"]], on="key", how="inner")

    merged = merged.sort_values("richness_margin")
    n = len(merged)
    decile_n = max(n // 10, 1)
    thinnest = merged.iloc[:decile_n]
    widest = merged.iloc[-decile_n:]

    def summarize(sub, label):
        pnl = sub["realized_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        return {
            "label": label, "n": int(len(sub)),
            "margin_range": [round(float(sub["richness_margin"].min()), 3), round(float(sub["richness_margin"].max()), 3)],
            "win_rate": float((pnl > 0).mean()),
            "avg_pnl": float(pnl.mean()),
            "total_pnl": float(pnl.sum()),
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
        }

    thin_summary = summarize(thinnest, "Thinnest margin (barely passed)")
    wide_summary = summarize(widest, "Widest margin (passed by a huge amount)")

    # -- Layer 2 (tail-risk hard veto) margin: worst_ratio distance to the hard cutoff, among PASSERS only --
    passed_tail = log[(log["failed_layer"].isna()) | (log["failed_layer"] == "")].copy()
    passed_tail = passed_tail[passed_tail["worst_ratio"].notna()]
    passed_tail["tail_margin"] = config.EARNINGS_V2_HARD_VETO_WORST_RATIO - passed_tail["worst_ratio"]  # bigger = further from the veto line = "safer"
    passed_tail["key"] = list(zip(passed_tail["ticker"], passed_tail["date"]))
    merged_tail = passed_tail.merge(trades[["key", "realized_pnl", "is_win"]], on="key", how="inner").sort_values("tail_margin")
    n_t = len(merged_tail)
    dn_t = max(n_t // 10, 1)
    thin_tail = summarize(merged_tail.iloc[:dn_t].rename(columns={"tail_margin": "richness_margin"}), "Closest to tail-risk veto")
    wide_tail = summarize(merged_tail.iloc[-dn_t:].rename(columns={"tail_margin": "richness_margin"}), "Furthest from tail-risk veto")

    report = {
        "richness_margin_decile_comparison": {"thinnest": thin_summary, "widest": wide_summary},
        "tail_risk_margin_decile_comparison": {"closest_to_veto": thin_tail, "furthest_from_veto": wide_tail},
    }
    Path("output/analytics/interrogation_veto_margins.json").write_text(json.dumps(report, default=str, indent=2))

    print("=== VRP-richness margin: thinnest-pass decile vs widest-pass decile ===")
    for s in (thin_summary, wide_summary):
        pf = s["profit_factor"]
        pf_str = f"{pf:.2f}" if pf is not None and np.isfinite(pf) else str(pf)
        print(f"  {s['label']:38s} n={s['n']:3d}  margin={s['margin_range']}  win_rate={s['win_rate']:.3f}  "
              f"avg_pnl=${s['avg_pnl']:>8,.0f}  total_pnl=${s['total_pnl']:>10,.0f}  PF={pf_str}")

    print("\n=== Tail-risk veto distance: closest-to-veto decile vs furthest-from-veto decile ===")
    for s in (thin_tail, wide_tail):
        pf = s["profit_factor"]
        pf_str = f"{pf:.2f}" if pf is not None and np.isfinite(pf) else str(pf)
        print(f"  {s['label']:38s} n={s['n']:3d}  margin={s['margin_range']}  win_rate={s['win_rate']:.3f}  "
              f"avg_pnl=${s['avg_pnl']:>8,.0f}  total_pnl=${s['total_pnl']:>10,.0f}  PF={pf_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
