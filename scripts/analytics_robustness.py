#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Phase 7 (2026-08-30 dashboard extension): stability/sensitivity analysis
over every real parameter sweep already run this session
(output/analytics/parameter_lab.json), flagging parameters whose optimum
looks sharp/narrow (higher overfit risk) vs. broad/flat (more robust) --
plus a pointer to the walk-forward and VIX-regime robustness work already
done and published earlier this session (not re-run here, just consolidated
for the dashboard's Phase 7 section, per "reuse existing analytics outputs
where possible").

"Local sensitivity" here: the Sharpe range across all tested points of a
parameter, divided by the number of points -- a coarse per-step slope. Not
a substitute for a real dense grid, but honest given only 2-4 real points
exist per parameter (see parameter_lab.json's own scope note).

Usage:
    python scripts/analytics_robustness.py
"""
from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    lab = json.load(open("output/analytics/parameter_lab.json"))
    rows = []
    for param, spec in lab["sweeps"].items():
        pts = [p for p in spec["points"] if p.get("sharpe") is not None]
        if len(pts) < 2:
            continue
        sharpes = [p["sharpe"] for p in pts]
        pnls = [p["pnl"] for p in pts]
        current = next((p for p in pts if p.get("note") == "current"), None)
        sharpe_range = max(sharpes) - min(sharpes)
        pnl_range_pct = (max(pnls) - min(pnls)) / max(pnls) * 100 if max(pnls) else 0
        # crude overfit flag: current point sits at (or very near) the extreme
        # of the tested range on Sharpe, with a wide P&L swing across the
        # sweep -- i.e. small parameter changes could plausibly have landed
        # on a materially different-looking "best" config.
        is_narrow = current is not None and abs(current["sharpe"] - max(sharpes)) < 1e-9 and pnl_range_pct > 20
        rows.append({
            "param": param,
            "n_points_tested": len(pts),
            "sharpe_range": round(sharpe_range, 4),
            "pnl_range_pct": round(pnl_range_pct, 1),
            "current_value": spec.get("current_value"),
            "current_is_local_sharpe_max": bool(current is not None and abs(current["sharpe"] - max(sharpes)) < 1e-9),
            "robustness_flag": "narrow/steep -- watch for overfit" if is_narrow else "broad/stable",
        })

    rows.sort(key=lambda r: -r["pnl_range_pct"])

    report = {
        "per_parameter_stability": rows,
        "walk_forward_note": (
            "Genuine walk-forward validation (expanding-window, out-of-sample only) was already built and run "
            "earlier this session for the composite-score ranking question -- see "
            "output/analytics/composite_score_walkforward.json and the dashboard's Research & Optimization "
            "section. That result REPLICATED across two different backtest configs (a real robustness check), "
            "while a separate walk-forward interaction-mining result did NOT replicate and was downgraded -- "
            "both outcomes are the actual point of doing this, not just running one and reporting it."
        ),
        "regime_note": (
            "VIX-regime and earnings-season breakdowns already exist (output/analytics/breakdowns.json, "
            "dashboard's Regime Analysis panel) -- non-monotonic: calm has the best risk-adjusted quality, "
            "'elevated' (not crisis) the worst."
        ),
    }
    Path("output/analytics/robustness.json").write_text(json.dumps(report, default=str))

    print("=== Per-parameter stability (sorted by P&L range %, widest first) ===")
    for r in rows:
        print(f"  {r['param']:38s} n={r['n_points_tested']}  Sharpe_range={r['sharpe_range']:.3f}  "
              f"PnL_range={r['pnl_range_pct']:.1f}%  current={r['current_value']!s:6s}  {r['robustness_flag']}")
    print("\nWrote -> output/analytics/robustness.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
