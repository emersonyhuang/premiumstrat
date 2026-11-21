#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Feature importance analysis off output/analytics/trades_master.csv: which
inputs actually distinguish a winning trade from a losing one, using four
independent methods (so no single method's blind spot goes unchecked):
logistic regression coefficients, permutation importance, mutual
information, and gradient-boosted-tree importance (scikit-learn).

Point-in-time discipline: train/test split is TEMPORAL (first 70% of trades
by entry date), not random -- a random split would leak future-period
information into what's meant to validate out-of-sample generalization,
same discipline this project applies everywhere else.

Usage:
    python scripts/analytics_feature_importance.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

FEATURES = [
    "quiet_win_prob", "richness_z", "liquidity_score", "tail_risk_score",
    "iv30_rv30_ratio", "vix_percentile", "sue_variance", "bpr", "implied_move_pct",
]


def build_design_matrix(df: pd.DataFrame, impute: dict | None = None, force_missing: set | None = None) -> tuple[np.ndarray, list[str], dict]:
    """
    force_missing: feature names that must get a `_missing` indicator column
    regardless of whether THIS particular subset has any missing values --
    needed whenever this is called separately on two subsets of one dataset
    (e.g. a temporal train/test split, or a walk-forward fold) that don't
    necessarily share the same missingness pattern. Passing `impute` alone
    only propagates train's pattern onto test, not the reverse (test having
    missing values in a feature train never did) -- callers that split a
    dataset should compute this from the FULL frame before splitting and
    pass it to BOTH calls, so both sides always agree on the column set.
    """
    cols, means, arrays = [], {}, []
    df = df.copy()
    df["is_iron_condor"] = (df["structure"] == "iron_condor").astype(float)
    df["is_cold_start_num"] = df["is_cold_start"].astype(float)
    feats = FEATURES + ["is_iron_condor", "is_cold_start_num"]
    force_missing = force_missing or set()
    for feat in feats:
        series = df[feat].astype(float)
        missing = series.isna()
        fill = impute[feat] if impute is not None else float(series.mean())
        means[feat] = fill
        arrays.append(series.fillna(fill).values)
        cols.append(feat)
        if missing.any() or feat in force_missing or (impute is not None and impute.get(f"{feat}__has_missing")):
            arrays.append(missing.astype(float).values)
            cols.append(f"{feat}_missing")
            means[f"{feat}__has_missing"] = True
    return np.column_stack(arrays), cols, means


def missing_feature_set(df: pd.DataFrame) -> set:
    """Which of FEATURES have at least one missing value anywhere in df -- compute on the FULL dataset before splitting, then pass to every build_design_matrix call on a subset so all subsets agree on the column set."""
    return {feat for feat in FEATURES if df[feat].astype(float).isna().any()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/feature_importance.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"]).sort_values("entry_ts").reset_index(drop=True)
    split_idx = int(len(df) * 0.7)
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]
    print(f"Train: {len(train)} trades ({train['entry_ts'].min().date()} to {train['entry_ts'].max().date()})")
    print(f"Test:  {len(test)} trades ({test['entry_ts'].min().date()} to {test['entry_ts'].max().date()})")

    fmiss = missing_feature_set(df)
    X_train_raw, cols, impute = build_design_matrix(train, impute=None, force_missing=fmiss)
    X_test_raw, cols2, _ = build_design_matrix(test, impute=impute, force_missing=fmiss)
    assert cols == cols2

    mu, sigma = X_train_raw.mean(0), X_train_raw.std(0)
    sigma[sigma == 0] = 1.0
    X_train = (X_train_raw - mu) / sigma
    X_test = (X_test_raw - mu) / sigma
    y_train, y_test = train["is_win"].astype(int).values, test["is_win"].astype(int).values

    results = {}

    # -- logistic regression -------------------------------------------------------
    logit = LogisticRegression(max_iter=2000, C=1.0)
    logit.fit(X_train, y_train)
    auc_train = roc_auc_score(y_train, logit.predict_proba(X_train)[:, 1])
    auc_test = roc_auc_score(y_test, logit.predict_proba(X_test)[:, 1])
    fpr, tpr, _ = roc_curve(y_test, logit.predict_proba(X_test)[:, 1])
    results["logistic"] = {
        "coefficients": dict(zip(cols, logit.coef_[0].round(4).tolist())),
        "intercept": float(logit.intercept_[0]),
        "auc_train": float(auc_train), "auc_test": float(auc_test),
        "roc_fpr": fpr[::max(1, len(fpr)//50)].round(4).tolist(),
        "roc_tpr": tpr[::max(1, len(tpr)//50)].round(4).tolist(),
    }
    print(f"\nLogistic regression: train AUC={auc_train:.4f}  test AUC={auc_test:.4f}")

    # -- permutation importance (on the held-out test set, against the fitted logit) --
    perm = permutation_importance(logit, X_test, y_test, n_repeats=30, random_state=0, scoring="roc_auc")
    results["permutation_importance"] = dict(zip(cols, perm.importances_mean.round(5).tolist()))

    # -- mutual information (train set) ---------------------------------------------
    mi = mutual_info_classif(X_train, y_train, random_state=0)
    results["mutual_information"] = dict(zip(cols, mi.round(5).tolist()))

    # -- gradient boosted trees -------------------------------------------------------
    gbm = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0)
    gbm.fit(X_train, y_train)
    auc_gbm_train = roc_auc_score(y_train, gbm.predict_proba(X_train)[:, 1])
    auc_gbm_test = roc_auc_score(y_test, gbm.predict_proba(X_test)[:, 1])
    results["gbm"] = {
        "feature_importance": dict(zip(cols, gbm.feature_importances_.round(5).tolist())),
        "auc_train": float(auc_gbm_train), "auc_test": float(auc_gbm_test),
    }
    print(f"GBM: train AUC={auc_gbm_train:.4f}  test AUC={auc_gbm_test:.4f}")

    # -- random forest (Phase 2, 2026-08-30) -------------------------------------------
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=10, random_state=0, n_jobs=-1)
    rf.fit(X_train, y_train)
    auc_rf_train = roc_auc_score(y_train, rf.predict_proba(X_train)[:, 1])
    auc_rf_test = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    results["random_forest"] = {
        "feature_importance": dict(zip(cols, rf.feature_importances_.round(5).tolist())),
        "auc_train": float(auc_rf_train), "auc_test": float(auc_rf_test),
    }
    print(f"Random forest: train AUC={auc_rf_train:.4f}  test AUC={auc_rf_test:.4f}")

    print("\n=== Ranked by |logistic coefficient| ===")
    for k, v in sorted(results["logistic"]["coefficients"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:28s} {v:+.4f}")
    print("\n=== Ranked by permutation importance (test-set AUC drop) ===")
    for k, v in sorted(results["permutation_importance"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:+.5f}")
    print("\n=== Ranked by GBM feature_importances_ ===")
    for k, v in sorted(results["gbm"]["feature_importance"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:.5f}")
    print("\n=== Ranked by mutual information ===")
    for k, v in sorted(results["mutual_information"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:.5f}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, default=str)
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
