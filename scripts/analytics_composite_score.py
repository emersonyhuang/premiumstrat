#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Is strategies/earnings_premium_v2.py's composite_score formula
(win_prob * richness_norm * liquidity_score * (1 - tail_risk_score)) leaving
edge on the table? Compares four ways of RANKING the same already-funded
trades against what actually happened, at three cutoffs (top 10/20/25%) and
across the whole set: (1) the current multiplicative score, (2) a weighted
linear score (fitted logistic coefficients used as weights, additively),
(3) the fitted logistic model's own probability output, (4) the GBM's
probability output.

IMPORTANT interpretive caveat, stated up front: this can only re-rank trades
that were ALREADY funded (the sizing/veto pipeline already decided to trade
them) -- it cannot show what a different score would have let through that
the current one rejected. It answers "among what we did trade, would a
different ranking have concentrated capital on the better outcomes" -- a
real, useful question, but a narrower one than "is the whole architecture
optimal."

Usage:
    python scripts/analytics_composite_score.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from analytics_feature_importance import FEATURES, build_design_matrix  # noqa: E402
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _sharpe(returns: np.ndarray) -> float:
    return float(np.mean(returns) / np.std(returns, ddof=1)) if len(returns) > 1 and np.std(returns, ddof=1) > 0 else float("nan")


def _stats_for_subset(df: pd.DataFrame) -> dict:
    pnl = df["realized_pnl"].values
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    return {
        "n": len(df),
        "total_pnl": float(pnl.sum()),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
        "sharpe_per_trade": _sharpe(df["return_on_bpr"].dropna().values),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/composite_score.json")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"]).sort_values("entry_ts").reset_index(drop=True)
    split_idx = int(len(df) * 0.7)
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]

    X_train_raw, cols, impute = build_design_matrix(train, impute=None)
    X_test_raw, _, _ = build_design_matrix(df, impute=impute)  # score ALL rows (train+test) for the ranking comparison
    mu, sigma = X_train_raw.mean(0), X_train_raw.std(0)
    sigma[sigma == 0] = 1.0
    X_all = (X_test_raw - mu) / sigma
    y_train = train["is_win"].astype(int).values

    logit = LogisticRegression(max_iter=2000).fit((X_train_raw - mu) / sigma, y_train)
    gbm = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0).fit((X_train_raw - mu) / sigma, y_train)

    df["score_current"] = df["composite_score"]
    df["score_logit_prob"] = logit.predict_proba(X_all)[:, 1]
    df["score_gbm_prob"] = gbm.predict_proba(X_all)[:, 1]
    # weighted linear: same standardized features, logistic coefficients as fixed weights, summed additively
    df["score_weighted_linear"] = X_all @ logit.coef_[0]

    scorers = ["score_current", "score_weighted_linear", "score_logit_prob", "score_gbm_prob"]
    cutoffs = {"top10pct": 0.10, "top20pct": 0.20, "top25pct": 0.25, "all": 1.0}

    results = {}
    for scorer in scorers:
        results[scorer] = {}
        ranked = df.sort_values(scorer, ascending=False)
        for label, frac in cutoffs.items():
            n = max(1, int(len(ranked) * frac))
            subset = ranked.iloc[:n]
            results[scorer][label] = _stats_for_subset(subset)

    print("=== Composite score comparison (ranking already-funded trades) ===")
    for label in cutoffs:
        print(f"\n--- {label} ---")
        for scorer in scorers:
            r = results[scorer][label]
            pf = r["profit_factor"]
            pf_str = f"{pf:.2f}" if pf is not None and np.isfinite(pf) else str(pf)
            print(f"  {scorer:22s} n={r['n']:4d}  pnl=${r['total_pnl']:>10,.0f}  win_rate={r['win_rate']:.3f}  PF={pf_str:>6s}  sharpe/trade={r['sharpe_per_trade']:.3f}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, default=str)
    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
