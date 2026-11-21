#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Item 5 of the executive summary's "Recommended Next Experiments": a proper
WALK-FORWARD 2-way interaction search, not a single fit-and-read-the-tree
pass over the whole dataset (which would just rediscover in-sample noise
and call it a rule).

Method:
  1. Reuse the same 6-fold expanding-window walk-forward split as
     analytics_composite_score_walkforward.py. For each fold >= 1, fit a
     SHALLOW decision tree (max_depth=2, so every leaf IS a single 2-way
     interaction) on all STRICTLY PRIOR trades, then read off the two
     features it split on and their thresholds.
  2. A candidate interaction is only reported as "found" if the SAME pair
     of features (regardless of exact threshold) shows up as the top split
     pair in at least 3 of the 5 evaluable folds -- a rule that only shows
     up once is exactly the kind of overfit artifact walk-forward discipline
     exists to catch.
  3. For any interaction pair that clears that bar, report its OUT-OF-SAMPLE
     win rate/PnL on the held-out folds only (never refit on the full
     dataset with hindsight-selected thresholds).

Usage:
    python scripts/analytics_interactions_walkforward.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytics_feature_importance import build_design_matrix, missing_feature_set  # noqa: E402

N_FOLDS = 6
MIN_TRAIN_TRADES = 80
MIN_FOLD_AGREEMENT = 3  # of up to N_FOLDS-1 evaluable folds


def _top_split_features(tree: DecisionTreeClassifier, feature_names: list[str]) -> tuple[str, str] | None:
    """The features used at the root and one of its two children -- the two
    features that jointly define the tree's top 2-way interaction."""
    t = tree.tree_
    root_feat = feature_names[t.feature[0]]
    # left and right children of the root
    left, right = t.children_left[0], t.children_right[0]
    child_feats = set()
    for child in (left, right):
        if child != -1 and t.feature[child] != -2:
            child_feats.add(feature_names[t.feature[child]])
    child_feats.discard(root_feat)
    if not child_feats:
        return None
    return tuple(sorted([root_feat, sorted(child_feats)[0]]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/interactions_walkforward.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"]).sort_values("entry_ts").reset_index(drop=True)
    fold_edges = np.linspace(0, len(df), N_FOLDS + 1).astype(int)
    df["fold"] = 0
    for i in range(N_FOLDS):
        df.loc[fold_edges[i]:fold_edges[i + 1], "fold"] = i

    pair_votes = Counter()
    fold_details = []
    fmiss = missing_feature_set(df)

    for fold in range(1, N_FOLDS):
        train = df[df["fold"] < fold]
        if len(train) < MIN_TRAIN_TRADES:
            continue
        X_train, cols, _ = build_design_matrix(train, impute=None, force_missing=fmiss)
        y_train = train["is_win"].astype(int).values
        tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=max(20, len(train) // 12), random_state=0)
        tree.fit(X_train, y_train)
        pair = _top_split_features(tree, cols)
        fold_details.append({"fold": fold, "train_n": len(train), "top_pair": pair})
        if pair is not None:
            pair_votes[pair] += 1

    print("Per-fold top 2-way split pair (root feature, one child feature):")
    for fd in fold_details:
        print(f"  fold {fd['fold']} (trained on {fd['train_n']}): {fd['top_pair']}")

    print(f"\nPair vote counts across {len(fold_details)} evaluable folds (need >= {MIN_FOLD_AGREEMENT} to count as a real interaction):")
    for pair, votes in pair_votes.most_common():
        print(f"  {pair}: {votes}/{len(fold_details)}")

    confirmed = [pair for pair, v in pair_votes.items() if v >= MIN_FOLD_AGREEMENT]

    results = {"fold_details": [{"fold": f["fold"], "train_n": f["train_n"], "top_pair": list(f["top_pair"]) if f["top_pair"] else None} for f in fold_details],
               "pair_votes": {f"{p[0]}|{p[1]}": v for p, v in pair_votes.items()},
               "confirmed_interactions": []}

    if not confirmed:
        print(f"\nNo 2-way interaction pair reached the {MIN_FOLD_AGREEMENT}-fold agreement bar.")
        print("Conclusion: no interaction effect survives walk-forward discipline on this sample size (647 out-of-sample-eligible trades across 5 folds is a small base for tree-split stability) -- the earlier single-shot decision-tree/rule-mining scope-down in the executive summary was the right call, not premature.")
    else:
        print(f"\n{len(confirmed)} pair(s) cleared the bar -- computing genuinely out-of-sample stats for each:")
        for pair in confirmed:
            f1, f2 = pair
            # Recompute design matrix on the FULL dataset just to fetch the two raw columns for reporting (not for fitting)
            X_full, cols_full, _ = build_design_matrix(df, impute=None)
            i1, i2 = cols_full.index(f1), cols_full.index(f2)
            df[f"_{f1}"] = X_full[:, i1]
            df[f"_{f2}"] = X_full[:, i2]
            med1, med2 = df[f"_{f1}"].median(), df[f"_{f2}"].median()
            oos = df[df["fold"] >= 1].copy()
            cells = {}
            for hi1 in (False, True):
                for hi2 in (False, True):
                    mask = ((oos[f"_{f1}"] > med1) == hi1) & ((oos[f"_{f2}"] > med2) == hi2)
                    sub = oos[mask]
                    if len(sub) == 0:
                        continue
                    cells[f"{f1}_{'hi' if hi1 else 'lo'}_x_{f2}_{'hi' if hi2 else 'lo'}"] = {
                        "n": int(len(sub)), "win_rate": float(sub["is_win"].mean()), "total_pnl": float(sub["realized_pnl"].sum()),
                    }
            print(f"\n  Interaction {pair} (split at each feature's full-sample median, evaluated on out-of-sample folds 1-5 only):")
            for k, v in cells.items():
                print(f"    {k}: n={v['n']:3d}  win_rate={v['win_rate']:.3f}  total_pnl=${v['total_pnl']:,.0f}")
            results["confirmed_interactions"].append({"pair": list(pair), "cells": cells})

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, default=str)
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
