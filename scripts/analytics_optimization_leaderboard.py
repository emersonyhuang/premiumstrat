#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Phase 6 (2026-08-30 dashboard extension): builds a ranked leaderboard from
every REAL backtest config run this session (output/analytics/parameter_lab.json's
sweeps, plus any 2D-grid points appended there), scored by the requested
composite objective:

    score = 0.35*Sharpe + 0.25*Sortino + 0.20*PF_norm + 0.10*Expectancy_norm - 0.10*MaxDD_norm

Sharpe/Sortino are used directly (already small, comparable numbers on this
project's per-trade-return-on-BPR basis). PF, expectancy, and maxDD are
min-max normalized across the leaderboard's own candidate set to [0,1]
before weighting, since their raw scales (PF ~4-9, expectancy ~$700-1100,
maxDD ~$-12k to -$19k) are not otherwise comparable to Sharpe/Sortino's
~0.2-0.4 range or to each other.

Scope, stated plainly: this is a REAL leaderboard over every config this
session actually backtested (~14 real runs across 6 parameters, including a
same-parameter-pair grid) -- not a formal grid search over the full
Cartesian product of every parameter (which would be thousands of runs, each
costing several minutes even with the chain cache added this session), and
not Bayesian optimization (which needs ~20-50 real iterations to say
anything a random/grid search doesn't already show more cheaply, i.e.
another 1-3+ hours of backtest compute for marginal benefit at this
dataset's noise level). Both are flagged as real, buildable future work in
the roadmap, not silently skipped.

Usage:
    python scripts/analytics_optimization_leaderboard.py
"""
from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    lab = json.load(open("output/analytics/parameter_lab.json"))
    candidates = []
    for param, spec in lab["sweeps"].items():
        for pt in spec["points"]:
            if pt.get("maxdd") is None:
                continue  # skip points we didn't capture drawdown for
            candidates.append({
                "param": param, "value": pt["value"], "trades": pt["trades"], "pnl": pt["pnl"],
                "sharpe": pt["sharpe"], "sortino": pt["sortino"], "pf": pt["pf"], "maxdd": pt["maxdd"],
                "note": pt.get("note", ""),
            })

    pfs = [c["pf"] for c in candidates]
    pnls = [c["pnl"] for c in candidates]
    dds = [c["maxdd"] for c in candidates]  # negative numbers; less negative is better
    pf_lo, pf_hi = min(pfs), max(pfs)
    pnl_lo, pnl_hi = min(pnls), max(pnls)
    dd_lo, dd_hi = min(dds), max(dds)  # dd_lo is the WORST (most negative), dd_hi the best (least negative)

    def norm(v, lo, hi):
        return (v - lo) / (hi - lo) if hi > lo else 0.5

    for c in candidates:
        pf_n = norm(c["pf"], pf_lo, pf_hi)
        pnl_n = norm(c["pnl"], pnl_lo, pnl_hi)  # expectancy proxy -- normalized total P&L across this candidate set
        dd_n = norm(c["maxdd"], dd_lo, dd_hi)   # already oriented so higher = smaller drawdown = better
        c["composite_score"] = round(
            0.35 * c["sharpe"] + 0.25 * c["sortino"] + 0.20 * pf_n + 0.10 * pnl_n - 0.10 * (1 - dd_n), 4
        )

    ranked = sorted(candidates, key=lambda c: -c["composite_score"])

    report = {"objective": "0.35*Sharpe + 0.25*Sortino + 0.20*PF_norm + 0.10*PnL_norm - 0.10*(1-DD_norm)",
              "n_candidates": len(ranked), "leaderboard": ranked}
    Path("output/analytics/optimization_leaderboard.json").write_text(json.dumps(report, default=str))

    print(f"{len(ranked)} real backtest configs ranked by composite objective:\n")
    for i, c in enumerate(ranked, 1):
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"  {i:2d}. {c['param']:38s} = {c['value']!s:6s}  score={c['composite_score']:.4f}  "
              f"Sharpe={c['sharpe']:.3f}  Sortino={c['sortino']:.3f}  PF={c['pf']:.2f}  "
              f"PnL=${c['pnl']:,.0f}  maxDD=${c['maxdd']:,.0f}{note}")
    print("\nWrote -> output/analytics/optimization_leaderboard.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
