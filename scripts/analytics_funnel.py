#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Decision funnel from the full canonical decision log (not just booked
trades) -- shows exactly how many candidates enter each V2 pipeline stage,
how many get rejected there, and the rejection rate, in the ACTUAL order
build_entry_proposal/enter_position checks them:

  0. Recent-breach cooldown (categorical skip, cheapest check)
  1. Liquidity (tradability)
  2. Tail-risk hard veto (event-risk exclusion)
  3. VRP-richness requirement
  -> win_prob estimate assigned (rated Wilson-bound or cold-start IV30/RV30)
  -> composite_score computed, structure chosen
  $. Kelly/BPR sizing (the "iron_condor_could_not_size_skipped" / silent
     naked-strangle qty<=0 rejections happen here -- NOT visible as a
     separate decision_log outcome for strangles, only for iron_condor;
     see the caveat printed below).

Usage:
    python scripts/analytics_funnel.py --decision-log output/analytics/canonical_decision_log.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--decision-log", default="output/analytics/canonical_decision_log.json")
    parser.add_argument("--out-json", default="output/analytics/funnel.json")
    args = parser.parse_args(argv)

    log = json.load(open(args.decision_log))
    total = len(log)

    cooldown_skipped = sum(1 for d in log if d.get("outcome") == "cooldown_skipped")
    evaluated_past_cooldown = total - cooldown_skipped

    # Everything past cooldown either has failed_layer set (1/2/3) or passed=True.
    past_cooldown = [d for d in log if d.get("outcome") != "cooldown_skipped"]
    layer1_failed = sum(1 for d in past_cooldown if d.get("failed_layer") == "1_tradability")
    layer2_failed = sum(1 for d in past_cooldown if d.get("failed_layer") == "2_event_risk_exclusion")
    layer3_failed = sum(1 for d in past_cooldown if d.get("failed_layer") == "3_vrp_requirement")
    passed_all_layers = sum(1 for d in past_cooldown if d.get("passed") is True)
    no_chain = sum(1 for d in past_cooldown if d.get("outcome") == "no_chain_or_legs")

    traded_strangle = sum(1 for d in log if d.get("outcome") == "traded_strangle")
    traded_iron_condor = sum(1 for d in log if d.get("outcome") == "traded_iron_condor")
    ic_fallback = sum(1 for d in log if d.get("outcome") == "traded_strangle_fallback_no_wings")
    ic_could_not_size = sum(1 for d in log if d.get("outcome") == "iron_condor_could_not_size_skipped")

    funnel = [
        {"stage": "0_recent_breach_cooldown", "entering": total, "rejected": cooldown_skipped, "rejection_pct": cooldown_skipped / total, "remaining": evaluated_past_cooldown},
        {"stage": "1_liquidity", "entering": evaluated_past_cooldown, "rejected": layer1_failed, "rejection_pct": layer1_failed / evaluated_past_cooldown if evaluated_past_cooldown else None, "remaining": evaluated_past_cooldown - layer1_failed},
        {"stage": "2_tail_risk_hard_veto", "entering": evaluated_past_cooldown - layer1_failed, "rejected": layer2_failed, "rejection_pct": layer2_failed / (evaluated_past_cooldown - layer1_failed) if (evaluated_past_cooldown - layer1_failed) else None, "remaining": evaluated_past_cooldown - layer1_failed - layer2_failed},
        {"stage": "3_vrp_richness", "entering": evaluated_past_cooldown - layer1_failed - layer2_failed, "rejected": layer3_failed, "rejection_pct": layer3_failed / (evaluated_past_cooldown - layer1_failed - layer2_failed) if (evaluated_past_cooldown - layer1_failed - layer2_failed) else None, "remaining": passed_all_layers},
        {"stage": "kelly_bpr_sizing (strangle path, implicit)", "entering": passed_all_layers - traded_iron_condor - ic_could_not_size - ic_fallback, "rejected": (passed_all_layers - traded_iron_condor - ic_could_not_size - ic_fallback) - traded_strangle, "rejection_pct": None, "remaining": traded_strangle},
        {"stage": "kelly_bpr_sizing (iron_condor path, explicit)", "entering": traded_iron_condor + ic_could_not_size, "rejected": ic_could_not_size, "rejection_pct": ic_could_not_size / (traded_iron_condor + ic_could_not_size) if (traded_iron_condor + ic_could_not_size) else None, "remaining": traded_iron_condor},
    ]

    print(f"Total decision-log entries: {total}")
    for row in funnel:
        pct = f"{row['rejection_pct']*100:.1f}%" if row["rejection_pct"] is not None else "n/a"
        print(f"  {row['stage']:45s} entering={row['entering']:5d}  rejected={row['rejected']:5d} ({pct})  remaining={row['remaining']:5d}")

    print(f"\nCAVEAT: the strangle path's Kelly/BPR sizing rejection is IMPLICIT (a qty<=0 strangle candidate "
          f"returns None from enter_position with no separate decision_log outcome -- only iron_condor logs "
          f"'iron_condor_could_not_size_skipped' explicitly). The strangle-path row above is inferred by "
          f"subtraction (passed-all-layers minus iron_condor outcomes minus actual traded_strangle count), "
          f"not read directly from a logged field -- treat it as an estimate, not as precise as the other rows.")
    print(f"\nFinal outcomes: traded_strangle={traded_strangle}  traded_iron_condor={traded_iron_condor}  "
          f"iron_condor_could_not_size_skipped={ic_could_not_size}  strangle_fallback_no_wings={ic_fallback}  "
          f"no_chain_or_legs={no_chain}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({
            "funnel": funnel,
            "final_outcomes": {
                "traded_strangle": traded_strangle, "traded_iron_condor": traded_iron_condor,
                "iron_condor_could_not_size_skipped": ic_could_not_size, "strangle_fallback_no_wings": ic_fallback,
                "no_chain_or_legs": no_chain, "cooldown_skipped": cooldown_skipped,
            },
        }, f, default=str)
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
