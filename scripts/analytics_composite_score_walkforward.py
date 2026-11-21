#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Re-does analytics_composite_score.py's ranking comparison with GENUINE walk-
forward validation instead of one static 70/30 split -- the executive
summary's own stated limitation ("this can only re-rank already-funded
trades... via an actual backtest re-run", and more subtly: a single split
means the "fitted" scores for the test portion are legitimate out-of-sample,
but the training portion's scores are in-sample and could look better than
they'd really be live).

Method: expanding-window walk-forward across N_FOLDS sequential folds by
entry date. Fold i's every trade is scored using a model fit ONLY on folds
0..i-1's trades (never itself or the future) -- fold 0 has no prior data
and is excluded from the comparison entirely, same as any walk-forward
study's unavoidable warm-up period. This is a materially stronger claim
than the single-split version: EVERY scored trade here is genuinely out-of-
sample relative to the model that scored it.

Usage:
    python scripts/analytics_composite_score_walkforward.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytics_feature_importance import build_design_matrix, missing_feature_set  # noqa: E402

N_FOLDS = 6
MIN_TRAIN_TRADES = 80  # skip folds where the trailing training set is too thin to fit meaningfully


def _stats_for_subset(df: pd.DataFrame) -> dict:
    pnl = df["realized_pnl"].values
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    ret = df["return_on_bpr"].dropna().values
    sharpe = float(np.mean(ret) / np.std(ret, ddof=1)) if len(ret) > 1 and np.std(ret, ddof=1) > 0 else None
    return {
        "n": len(df), "total_pnl": float(pnl.sum()),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
        "sharpe_per_trade": sharpe,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/composite_score_walkforward.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"]).sort_values("entry_ts").reset_index(drop=True)
    fold_edges = np.linspace(0, len(df), N_FOLDS + 1).astype(int)
    df["fold"] = 0
    for i in range(N_FOLDS):
        df.loc[fold_edges[i]:fold_edges[i + 1], "fold"] = i

    df["score_walkforward"] = np.nan
    scored_mask = np.zeros(len(df), dtype=bool)
    fmiss = missing_feature_set(df)

    for fold in range(1, N_FOLDS):
        train = df[df["fold"] < fold]
        test_idx = df.index[df["fold"] == fold]
        if len(train) < MIN_TRAIN_TRADES:
            print(f"Fold {fold}: skipped, only {len(train)} prior trades (< {MIN_TRAIN_TRADES})")
            continue
        X_train_raw, cols, impute = build_design_matrix(train, impute=None, force_missing=fmiss)
        X_test_raw, _, _ = build_design_matrix(df.loc[test_idx], impute=impute, force_missing=fmiss)
        mu, sigma = X_train_raw.mean(0), X_train_raw.std(0)
        sigma[sigma == 0] = 1.0
        model = LogisticRegression(max_iter=2000).fit((X_train_raw - mu) / sigma, train["is_win"].astype(int).values)
        probs = model.predict_proba((X_test_raw - mu) / sigma)[:, 1]
        df.loc[test_idx, "score_walkforward"] = probs
        scored_mask[test_idx] = True
        print(f"Fold {fold}: trained on {len(train)} prior trades, scored {len(test_idx)} out-of-sample trades")

    scored = df[scored_mask].copy()
    print(f"\nTotal genuinely out-of-sample scored trades: {len(scored)} / {len(df)} (fold 0 excluded, no prior data to train on)")

    results = {}
    cutoffs = {"top10pct": 0.10, "top20pct": 0.20, "top25pct": 0.25, "all": 1.0}
    for scorer, label in [("composite_score", "current"), ("score_walkforward", "walk-forward logistic")]:
        results[label] = {}
        ranked = scored.sort_values(scorer, ascending=False)
        for clabel, frac in cutoffs.items():
            n = max(1, int(len(ranked) * frac))
            results[label][clabel] = _stats_for_subset(ranked.iloc[:n])

    print("\n=== Walk-forward composite score comparison (genuinely out-of-sample only) ===")
    for clabel in cutoffs:
        print(f"\n--- {clabel} ---")
        for label in ("current", "walk-forward logistic"):
            r = results[label][clabel]
            pf = r["profit_factor"]
            pf_str = f"{pf:.2f}" if pf is not None and np.isfinite(pf) else str(pf)
            print(f"  {label:24s} n={r['n']:4d}  pnl=${r['total_pnl']:>10,.0f}  win_rate={r['win_rate']:.3f}  PF={pf_str:>6s}  sharpe={r['sharpe_per_trade']:.3f}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, default=str)
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
