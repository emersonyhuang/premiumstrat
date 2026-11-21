#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Interrogation Q1: "Show me the 20 trades where the strategy's decision was
most surprising relative to its normal behavior. Explain why each happened."

Operationalized precisely (not left vague): fits a simple, honest baseline --
logistic regression of is_win on quiet_win_prob and richness_z alone (the
two features every method this project has tried ranks as dominant) -- on a
temporal 70% train split, then scores EVERY trade's predicted win probability
from that model. "Surprising" = the trade where the ACTUAL outcome (win=1,
loss=0) is furthest from what that simple, honest model expected -- i.e. the
biggest |actual - predicted| residual. A trade the model was highly
confident about that went the other way is exactly what "surprising" should
mean; a trade near the model's own uncertainty (predicted ~0.5) is NOT
surprising even if it happened to lose.

Usage:
    python scripts/interrogate_surprising_trades.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def main() -> int:
    df = pd.read_csv("output/analytics/trades_master.csv", parse_dates=["entry_ts", "exit_ts"]).sort_values("entry_ts").reset_index(drop=True)

    feat_cols = ["quiet_win_prob", "richness_z"]
    sub = df.dropna(subset=feat_cols + ["is_win"]).copy()
    split = int(len(sub) * 0.7)
    train, score_all = sub.iloc[:split], sub

    mu, sigma = train[feat_cols].mean(), train[feat_cols].std()
    sigma = sigma.replace(0, 1.0)
    X_train = (train[feat_cols] - mu) / sigma
    model = LogisticRegression(max_iter=2000).fit(X_train, train["is_win"].astype(int))

    X_all = (score_all[feat_cols] - mu) / sigma
    sub["predicted_win_prob"] = model.predict_proba(X_all)[:, 1]
    sub["actual"] = sub["is_win"].astype(int)
    sub["surprise"] = (sub["actual"] - sub["predicted_win_prob"]).abs()

    top20 = sub.sort_values("surprise", ascending=False).head(20)

    results = []
    for _, r in top20.iterrows():
        direction = "LOST despite high predicted win_prob" if r["actual"] == 0 and r["predicted_win_prob"] > 0.6 else \
                    "WON despite low predicted win_prob" if r["actual"] == 1 and r["predicted_win_prob"] < 0.4 else \
                    "outcome diverged from the model's expectation"
        results.append({
            "ticker": r["ticker"], "date": r["entry_ts"].strftime("%Y-%m-%d"),
            "predicted_win_prob": round(float(r["predicted_win_prob"]), 3),
            "actual_outcome": "WIN" if r["actual"] == 1 else "LOSS",
            "surprise_score": round(float(r["surprise"]), 3),
            "realized_pnl": float(r["realized_pnl"]),
            "quiet_win_prob": round(float(r["quiet_win_prob"]), 3),
            "richness_z": round(float(r["richness_z"]), 3) if pd.notna(r["richness_z"]) else None,
            "worst_ratio": round(float(r["worst_ratio"]), 3) if pd.notna(r["worst_ratio"]) else None,
            "exit_reason": r["exit_reason"],
            "direction": direction,
        })

    Path("output/analytics/interrogation_surprising_trades.json").write_text(json.dumps(results, default=str, indent=2))

    print(f"Model: quiet_win_prob + richness_z only, temporal split, train n={len(train)}")
    print(f"\n=== 20 most surprising trades ===\n")
    for r in results:
        print(f"  {r['ticker']:6s} {r['date']}  predicted={r['predicted_win_prob']:.3f}  actual={r['actual_outcome']:5s}  "
              f"pnl=${r['realized_pnl']:>9,.0f}  richness_z={r['richness_z']!s:>7s}  worst_ratio={r['worst_ratio']!s:>6s}  "
              f"exit={r['exit_reason']}  -- {r['direction']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
