---
name: earnings_premium_v2_liquidity_score_constant
description: "liquidity_score is a hard constant 1.0 for every backtest trade (MODELED chains have no real OI/volume) -- its zero feature-importance is a backtest-data artifact, not proof it's irrelevant live. Do not drop it from composite_score based on backtest analytics."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-30T19:04:11.131Z
---

`compute_liquidity_score` in `strategies/earnings_premium_v2.py` special-cases `chain_source == "MODELED"` to always return `1.0` (a deliberate "don't penalize what isn't measurable" choice, not a bug — see the function's own docstring). Every full-universe backtest run this project has ever produced uses 100% MODELED chains (`chain_source_counts` always shows `HISTORICAL: 0`), so `liquidity_score` has **zero variance across all 776+ trades in every dataset analyzed** (`df['liquidity_score'].nunique() == 1`).

**Why this matters:** the analytics pipeline's feature-importance work (logistic coefficient, permutation importance, mutual information, GBM — all 4 methods, on two separate dataset snapshots) found `liquidity_score` contributes exactly 0.0 importance. The executive summary's original finding #3 read this as "carries no further ranking information, candidate for simplifying the formula." That conclusion is wrong as stated: a constant column is *mathematically guaranteed* to show zero importance regardless of whether liquidity genuinely matters — the backtest simply cannot test this term at all, because it never varies. Live/paper trading uses real IBKR chains with real open interest/volume, where this term would have real variance and could matter.

**How to apply:** do not drop `liquidity_score` from `composite_score`'s multiplicative formula based on backtest feature-importance evidence — that evidence is structurally incapable of speaking to this question. If this needs re-testing, it requires either real historical chain data (not MODELED) or a live/paper trading sample with real OI/volume variance, not another backtest re-run. Related: [[earnings_premium_v2_composite_score_no_gating]].
