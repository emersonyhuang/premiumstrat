#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Fits and honestly evaluates the cross-sectional statistical model the user
asked for (2026-08-28): given ONLY features knowable before an earnings
event -- not a curated per-ticker backtest-selection history -- what's the
probability a stock's realized move stays inside its implied move?

Reads scripts/build_cross_sectional_earnings_dataset.py's output (one row
per historical earnings event across the FULL cached-ticker universe, not
just the 87-ticker pool). Fits an L2-regularized logistic regression (no
sklearn/statsmodels available in this environment -- see requirements; this
uses scipy.optimize + numpy only, consistent with this project's existing
hand-rolled-math convention, e.g. backtest/data_loader.py's own Black-
Scholes pricer) predicting P(blowout) = P(realized_move_pct >
implied_move_pct) from standardized features. Missing features are
mean-imputed WITH an explicit missing-indicator dummy per feature (not
silently zero-filled) so the model can use "this feature is unavailable"
as information in its own right -- critical for cold-start tickers where
own_hist_* is unavailable by construction.

Split is TEMPORAL, not random (research design doc Section 17 / this
project's standing OOS-leakage discipline): train on events strictly before
--split-date (default 2025-01-28, matching this project's existing
earnings_calendar_train/_test convention), evaluate on events on/after it.
A random split would leak future market regimes into training.

Reports, split into ALL test events vs. the COLD-START subset specifically
(own_hist_n == 0 -- i.e. this ticker's first calendar-listed earnings event,
where the existing per-ticker screen has literally nothing to go on and a
cross-sectional model is the ONLY thing that could possibly work):
  - AUC (Mann-Whitney U formulation, no sklearn needed) and Brier score
  - the fitted coefficient table itself (the actual "math formula" --
    standardized-feature logistic-regression weights, log-odds units)
  - a baseline comparison: AUC using ONLY own_hist_mean_ratio (the existing
    per-ticker approach) vs. the full cross-sectional model, on the SAME
    test rows where own_hist_mean_ratio is available, so the two are
    compared on equal footing rather than the full model getting credit
    for events the baseline can't even attempt.

Usage:
    python scripts/fit_blowout_model.py --dataset-csv output/earnings_cross_sectional_dataset.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

FEATURES = [
    "own_hist_mean_ratio",
    "own_hist_blowout_rate",
    "log1p_own_hist_n",
    "iv_richness_z",
    "vol_ratio_20_60",
    "realized_vol_20d",
    "mkt_relative_move_20d",
    "vix_percentile",
    "sue_variance",
    "peer_spillover_mean_ratio",
    "peer_spillover_blowout_rate",
]


def auc_mann_whitney(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """AUC via the Mann-Whitney U statistic -- no sklearn needed. None if only one class present."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = pd.Series(np.concatenate([pos, neg])).rank().values
    rank_sum_pos = ranks[: len(pos)].sum()
    u = rank_sum_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def build_design_matrix(
    df: pd.DataFrame,
    impute: dict[str, float] | None = None,
    add_missing_indicator: dict[str, bool] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, float], dict[str, bool]]:
    """
    Mean-impute (using TRAIN-set means, passed in via `impute` when building
    the test matrix -- never re-derive imputation stats from test data) each
    feature, adding a same-named `{feat}_missing` indicator column. Whether a
    feature gets a `_missing` column at all is decided ONCE from the TRAIN set
    (`add_missing_indicator`, passed through unchanged for the test build) --
    otherwise a feature with zero missing values in train but some in test
    (or vice versa) would silently produce a different column layout for the
    two matrices. Returns the raw (unstandardized) design matrix, its column
    names, the imputation means used, and the missing-indicator decision map
    (so the caller can reuse both for the test set).
    """
    work = df.copy()
    work["log1p_own_hist_n"] = np.log1p(work["own_hist_n"].fillna(0))
    cols: list[str] = []
    means: dict[str, float] = {}
    indicator_decisions: dict[str, bool] = {}
    arrays = []
    for feat in FEATURES:
        series = work[feat].astype(float)
        missing = series.isna()
        fill_value = impute[feat] if impute is not None else float(series.mean())
        means[feat] = fill_value
        filled = series.fillna(fill_value)
        arrays.append(filled.values)
        cols.append(feat)
        want_indicator = missing.any() if add_missing_indicator is None else add_missing_indicator[feat]
        indicator_decisions[feat] = want_indicator
        if want_indicator:
            arrays.append(missing.astype(float).values)
            cols.append(f"{feat}_missing")
    X = np.column_stack(arrays)
    return X, cols, means, indicator_decisions


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """L2-regularized logistic regression via scipy L-BFGS-B on the negative log-likelihood. X must include an intercept column."""
    n, p = X.shape

    def neg_log_lik_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = X @ w
        z = np.clip(z, -30, 30)
        prob = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        nll = -np.sum(y * np.log(prob + eps) + (1 - y) * np.log(1 - prob + eps))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)  # don't regularize intercept
        grad = X.T @ (prob - y)
        grad[1:] += l2 * w[1:]
        return nll + reg, grad

    w0 = np.zeros(p)
    result = minimize(neg_log_lik_and_grad, w0, jac=True, method="L-BFGS-B")
    return result.x


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-csv", default="output/earnings_cross_sectional_dataset.csv")
    parser.add_argument("--split-date", default="2025-01-28")
    parser.add_argument("--l2", type=float, default=2.0)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.dataset_csv, parse_dates=["entry_date"])
    df["y"] = df["blowout"].astype(int)
    split = pd.Timestamp(args.split_date)
    train = df[df["entry_date"] < split].dropna(subset=["y"])
    test = df[df["entry_date"] >= split].dropna(subset=["y"])
    print(f"Train: {len(train)} events (< {args.split_date}); Test: {len(test)} events (>= {args.split_date})")
    print(f"Train blowout rate: {train['y'].mean():.3f}; Test blowout rate: {test['y'].mean():.3f}")

    X_train_raw, cols, impute_means, indicator_decisions = build_design_matrix(train, impute=None, add_missing_indicator=None)
    X_test_raw, cols_test, _, _ = build_design_matrix(test, impute=impute_means, add_missing_indicator=indicator_decisions)
    assert cols == cols_test, "train/test column mismatch"

    mu = X_train_raw.mean(axis=0)
    sigma = X_train_raw.std(axis=0)
    sigma[sigma == 0] = 1.0
    X_train_std = (X_train_raw - mu) / sigma
    X_test_std = (X_test_raw - mu) / sigma

    X_train = np.column_stack([np.ones(len(X_train_std)), X_train_std])
    X_test = np.column_stack([np.ones(len(X_test_std)), X_test_std])
    y_train = train["y"].values.astype(float)
    y_test = test["y"].values.astype(float)

    w = fit_logistic_l2(X_train, y_train, l2=args.l2)

    def predict(X):
        z = np.clip(X @ w, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    train_probs = predict(X_train)
    test_probs = predict(X_test)

    print("\n--- Fitted formula (standardized-feature logistic regression, log-odds units) ---")
    print(f"  intercept: {w[0]:+.4f}")
    for name, coef in zip(cols, w[1:]):
        print(f"  {name:32s} {coef:+.4f}")

    print("\n--- Full cross-sectional model ---")
    print(f"  Train AUC: {auc_mann_whitney(y_train, train_probs):.4f}  Brier: {brier_score(y_train, train_probs):.4f}")
    auc_test = auc_mann_whitney(y_test, test_probs)
    print(f"  Test  AUC: {auc_test:.4f}  Brier: {brier_score(y_test, test_probs):.4f}")

    # cold-start subset: this ticker's very first calendar-listed event --
    # own_hist_* is unavailable by construction, exactly the case the
    # existing per-ticker screen (analyze_earnings_ticker_quality.py) can
    # say NOTHING about, and the whole reason a cross-sectional model matters.
    cold_mask = test["own_hist_n"].fillna(0).values == 0
    if cold_mask.sum() > 5:
        auc_cold = auc_mann_whitney(y_test[cold_mask], test_probs[cold_mask])
        print(f"\n--- Cold-start test subset (own_hist_n == 0, n={int(cold_mask.sum())}) ---")
        print(f"  blowout rate: {y_test[cold_mask].mean():.3f}")
        print(f"  AUC using ONLY market/price features (no per-ticker history exists): {auc_cold}")

    # baseline: the existing per-ticker approach (own_hist_mean_ratio alone),
    # evaluated on the SAME rows where it's actually available, vs the full
    # model on those same rows -- an apples-to-apples comparison.
    has_hist = test["own_hist_mean_ratio"].notna().values
    if has_hist.sum() > 5:
        baseline_score = test.loc[has_hist, "own_hist_mean_ratio"].values
        auc_baseline = auc_mann_whitney(y_test[has_hist], baseline_score)
        auc_full_same_rows = auc_mann_whitney(y_test[has_hist], test_probs[has_hist])
        print(f"\n--- Baseline comparison, restricted to n={int(has_hist.sum())} test rows with own-ticker history ---")
        print(f"  AUC using ONLY own_hist_mean_ratio (existing per-ticker screen): {auc_baseline:.4f}")
        print(f"  AUC using full cross-sectional model (same rows):               {auc_full_same_rows:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
