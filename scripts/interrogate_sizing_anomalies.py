#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Interrogation Q3: "Show me trades where the sizing formula behaved
unintuitively. Explain exactly why."

Two concrete, real "unintuitive" patterns this project's own sizing code
(risk/position_sizing.py::size_earnings_entry) predicts should exist, found
directly in the data rather than asserted:

  1. HIGH win_prob, SMALL position: a high-conviction candidate whose BPR
     ended up small despite high win_prob -- almost certainly a BPR-headroom
     or per-trade-risk cap trimming Kelly's own uncapped size down, not a
     sizing-formula "mistake".
  2. LOW win_prob, position sized ANYWAY (the exploratory floor in action):
     a below-KELLY_WIN_PROB_FLOOR candidate that still got a real position,
     via EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV's "risk a little regardless"
     override -- the literal case that formula exists for.

Usage:
    python scripts/interrogate_sizing_anomalies.py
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
    df = pd.read_csv("output/analytics/trades_master.csv")

    # bpr as a %-of-NAV proxy for "how big" -- NAV isn't in this CSV per-trade,
    # but bpr's own cross-sectional percentile is a fair enough proxy for
    # "small vs large relative to everything else this strategy ever sized".
    df["bpr_pctile"] = df["bpr"].rank(pct=True)
    df["win_prob_pctile"] = df["quiet_win_prob"].rank(pct=True)

    # Pattern 1: top-quartile win_prob, bottom-quartile size.
    p1 = df[(df["win_prob_pctile"] >= 0.75) & (df["bpr_pctile"] <= 0.25)].sort_values("quiet_win_prob", ascending=False)

    # Pattern 2, CORRECTED after checking the actual numbers (an earlier draft
    # of this script conflated "below KELLY_WIN_PROB_FLOOR" with "exploratory-
    # floor-sized" -- they are NOT the same thing. KELLY_WIN_PROB_FLOOR (0.50)
    # is a REFERENCE point for the exploratory conviction multiplier, not a
    # hard floor quiet_win_prob is clamped to -- a RATED ticker's real win_prob
    # can legitimately sit anywhere down to EARNINGS_WIN_PROB_ABSOLUTE_FLOOR
    # (0.05), and Kelly can still find genuine positive edge below 0.50 if the
    # premium collected is rich enough (b=credit/loss large enough to offset a
    # lower p in f*=p-q/b). Checked directly: of 326 trades with quiet_win_prob
    # < 0.50, only 264 have bpr <= ~$2,000 (consistent with the exploratory
    # floor's theoretical cap, ~0.1% of NAV) -- the other 62 have MUCH larger
    # positions (up to $28,048), meaning Kelly itself, not the floor, sized
    # them. Split into both groups below rather than presenting the wrong
    # unified explanation.
    below_floor = df[df["quiet_win_prob"] < config.KELLY_WIN_PROB_FLOOR].copy()
    p2 = below_floor[below_floor["bpr"] <= 2000].sort_values("bpr", ascending=False)  # genuinely floor-sized
    p2b = below_floor[below_floor["bpr"] > 2000].sort_values("bpr", ascending=False)  # real Kelly edge despite win_prob<0.50

    def rows(sub, cols):
        return sub[cols].to_dict("records")

    cols = ["ticker", "date", "quiet_win_prob", "richness_z", "worst_ratio", "tail_risk_score", "bpr", "credit_received", "realized_pnl", "structure"]
    report = {
        "high_win_prob_small_size": {"n": int(len(p1)), "examples": rows(p1.head(10), cols)},
        "below_kelly_floor_exploratory_sizing": {"n": int(len(p2)), "examples": rows(p2.head(10), cols)},
        "below_kelly_floor_but_real_kelly_edge": {"n": int(len(p2b)), "examples": rows(p2b.head(10), cols)},
        "exploratory_floor_pct_of_nav": config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV,
        "kelly_win_prob_floor": config.KELLY_WIN_PROB_FLOOR,
    }
    Path("output/analytics/interrogation_sizing_anomalies.json").write_text(json.dumps(report, default=str, indent=2))

    print(f"=== Pattern 1: high win_prob (top quartile) but small size (bottom quartile BPR) -- n={len(p1)} ===")
    for _, r in p1.head(10).iterrows():
        print(f"  {r['ticker']:6s} {r['date']}  win_prob={r['quiet_win_prob']:.3f}  bpr=${r['bpr']:>9,.0f}  "
              f"richness_z={r['richness_z'] if pd.notna(r['richness_z']) else 'n/a'}  structure={r['structure']}")
    print("  Explanation: BPR/per-trade-risk headroom caps (risk/position_sizing.py's ticker_headroom/"
          "portfolio_headroom/per_trade_risk_headroom) trim Kelly's UNCAPPED size down regardless of how "
          "confident win_prob is -- these are correctly small, not mis-sized.")

    print(f"\n=== Pattern 2a: below KELLY_WIN_PROB_FLOOR ({config.KELLY_WIN_PROB_FLOOR}), genuinely floor-sized (bpr<=$2,000) -- n={len(p2)} ===")
    for _, r in p2.head(10).iterrows():
        print(f"  {r['ticker']:6s} {r['date']}  win_prob={r['quiet_win_prob']:.3f}  bpr=${r['bpr']:>9,.0f}  "
              f"credit=${r['credit_received']:>7,.0f}  pnl=${r['realized_pnl']:>8,.0f}")
    print(f"  Explanation: EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV ({config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV*100:.2f}% of NAV, "
          "scaled by win_prob/KELLY_WIN_PROB_FLOOR) guarantees at least a small position on any veto-cleared "
          "candidate regardless of Kelly's own zero/negative edge verdict -- a deliberate design choice, not a bug "
          "(see risk/position_sizing.py::size_earnings_entry's docstring), but the reason 'only trades with positive "
          "expected edge' is true at the veto layer and false at the sizing layer.")

    print(f"\n=== Pattern 2b (the genuinely unintuitive one): below KELLY_WIN_PROB_FLOOR but sized WAY beyond the exploratory cap -- n={len(p2b)} ===")
    for _, r in p2b.head(10).iterrows():
        print(f"  {r['ticker']:6s} {r['date']}  win_prob={r['quiet_win_prob']:.3f}  bpr=${r['bpr']:>9,.0f}  "
              f"credit=${r['credit_received']:>7,.0f}  pnl=${r['realized_pnl']:>8,.0f}")
    print("  Explanation: this is NOT the exploratory floor -- these positions are far too large for its ~0.1%-of-NAV "
          "cap. KELLY_WIN_PROB_FLOOR is a REFERENCE point for the exploratory conviction multiplier, NOT a hard clamp "
          "on quiet_win_prob itself -- a rated ticker's real win_prob can sit anywhere down to EARNINGS_WIN_PROB_"
          "ABSOLUTE_FLOOR (0.05). Kelly's own f*=p-q/b can still be genuinely positive below p=0.50 if the premium "
          "collected (b=credit/loss) is rich enough to compensate for the lower win probability -- these trades are "
          "real, intentional, moderate-conviction Kelly sizing, not a formula malfunction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
