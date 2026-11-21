#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Phase 2 of the 2026-08-30 dashboard extension: univariate decile analysis
(win rate / expectancy / profit factor / avg return by decile) and
predictive-power summary statistics (Information Coefficient == Spearman
rank correlation, mutual information) for every feature available in
output/analytics/trades_master.csv. Complements
scripts/analytics_feature_importance.py (logistic/permutation/GBM/mutual-
information model-based importance) with a model-FREE, purely descriptive
view -- deciles make it possible to see NON-monotonic relationships a linear
or tree-based importance score can hide.

Usage:
    python scripts/analytics_edge_decomposition.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

FEATURES = [
    "quiet_win_prob", "richness_z", "worst_ratio", "tail_risk_score", "liquidity_score",
    "implied_move_pct", "iv30_rv30_ratio", "entry_iv", "credit_received", "bpr",
    "composite_score", "vix_percentile", "sue_variance",
]


def _deciles(df: pd.DataFrame, feature: str) -> list[dict] | None:
    sub = df[[feature, "is_win", "realized_pnl", "return_on_bpr"]].dropna()
    if len(sub) < 20 or sub[feature].nunique() < 5:
        return None
    try:
        sub = sub.copy()
        sub["decile"] = pd.qcut(sub[feature], 10, labels=False, duplicates="drop")
    except ValueError:
        return None
    out = []
    for d, g in sub.groupby("decile"):
        pnl = g["realized_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        out.append({
            "decile": int(d), "n": int(len(g)),
            "feature_range": [float(g[feature].min()), float(g[feature].max())],
            "win_rate": float(g["is_win"].mean()),
            "expectancy": float(pnl.mean()),
            "avg_return_on_bpr": float(g["return_on_bpr"].mean()),
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
        })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/edge_decomposition.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv)
    df["return_on_bpr"] = df["realized_pnl"] / df["bpr"].replace(0, np.nan)

    deciles = {}
    predictive_power = []
    for feat in FEATURES:
        if feat not in df.columns:
            continue
        d = _deciles(df, feat)
        if d is not None:
            deciles[feat] = d

        sub = df[[feat, "is_win"]].dropna()
        if len(sub) < 20 or sub[feat].nunique() < 2:
            continue
        ic, ic_p = spearmanr(sub[feat], sub["is_win"])
        try:
            mi = mutual_info_classif(sub[[feat]].values, sub["is_win"].values, random_state=0, n_neighbors=3)[0]
        except Exception:
            mi = None
        predictive_power.append({
            "feature": feat, "n": int(len(sub)),
            "information_coefficient": float(ic) if ic is not None and not np.isnan(ic) else None,
            "ic_p_value": float(ic_p) if ic_p is not None and not np.isnan(ic_p) else None,
            "mutual_information": float(mi) if mi is not None else None,
        })

    predictive_power.sort(key=lambda r: -abs(r["information_coefficient"] or 0))

    report = {"deciles": deciles, "predictive_power": predictive_power}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, default=str)

    print("=== Predictive power (ranked by |Information Coefficient| = Spearman rank correlation vs is_win) ===")
    for r in predictive_power:
        ic = r["information_coefficient"]
        mi = r["mutual_information"]
        sig = "*" if (r["ic_p_value"] or 1) < 0.05 else " "
        print(f"  {r['feature']:20s} IC={ic:+.4f}{sig} (p={r['ic_p_value']:.4f})  MI={mi:.4f}" if ic is not None and mi is not None else f"  {r['feature']:20s} n/a")

    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
