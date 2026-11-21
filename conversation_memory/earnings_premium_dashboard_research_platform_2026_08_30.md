---
name: earnings_premium_dashboard_research_platform_2026_08_30
description: "2026-08-30: built out the full 'Earnings Premium Desk' dashboard into a 9-phase research/analytics/optimization platform (performance deep-dive, feature importance, ticker analysis, exit analysis, parameter lab, optimization leaderboard, robustness checks, interactive trade explorer, ranked recommendations + roadmap), all from real trade data. One dashboard URL, continuously extended, never replaced."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-31T06:20:24.024Z
---

Single dashboard artifact (`https://claude.ai/code/artifact/4674f8ea-62d9-4f8f-a61e-11f34c1dda78`, title "Earnings Premium Desk") now contains, in order: status/KPIs, State Health (Phase 0), how-it-works/architecture, Research & Optimization (the original session's findings), Performance Deep Dive (Phase 1), Feature Importance/Edge Decomposition (Phase 2), Ticker Analysis (Phase 3), Parameter Research Lab (Phase 5), Optimization Engine leaderboard (Phase 6), Robustness Testing (Phase 7), Trade Explorer (Phase 8, fully client-side interactive — all 732 trades embedded, sortable/filterable), Recommendation Engine (Phase 9), Roadmap. Phase 4 (exit analysis) was folded into Phase 1's exit_mechanics work rather than a separate section.

**New analytics scripts** (all under `scripts/`, all read `output/analytics/trades_master.csv` or its own JSON outputs, all real data, no synthetic examples): `analytics_distributions.py`, `analytics_exit_mechanics.py` (real replay against `HistoricalDataSource`, reuses `EarningsPremiumStrategy._reprice_modeled_chain` directly), `analytics_monthly.py`, `analytics_drawdowns.py` (episode detection), `analytics_edge_decomposition.py` (deciles + Information Coefficient), `analytics_ticker_research.py`, `analytics_optimization_leaderboard.py` (the requested `0.35·Sharpe+0.25·Sortino+0.20·PF_norm+0.10·PnL_norm−0.10·DD_norm` objective), `analytics_robustness.py`. `analytics_feature_importance.py` and `analytics_performance.py` were extended (random forest importance added; rolling max-drawdown/avg-trade added) rather than duplicated.

**Two major, previously-hidden findings surfaced building this** (both documented in their own memory files — see [[earnings_premium_iv_crush_exit_label_finding]]):
1. `iv_crush_exit` doesn't measure genuine IV crush — 100% ATM-selection failure at exit (0-DTE Black-Scholes degeneracy).
2. Broader consequence, found while building the parameter lab: `EARNINGS_BREACH_MULTIPLIER` (1.0) ≤ `EARNINGS_CRUSH_WAIT_THRESHOLD` (1.1) makes the entire "keep holding"/`time_stop` code path structurally unreachable too — confirmed both by direct code trace (breach_exit and iv_crush_exit route to the IDENTICAL intrinsic-value P&L formula in `_manage_exits`, so the exit-reason label literally cannot change any dollar figure) and (pending at time of writing) an empirical `EARNINGS_BREACH_MULTIPLIER=0.7` sweep to confirm zero P&L variance.

**Scope, stated honestly** (documented in the dashboard itself, not hidden): the "Optimization Engine" is a real leaderboard over ~14 coordinate-wise real backtests, not a formal Cartesian grid search or Bayesian optimization — both explicitly deferred with cost reasoning (1-3+ hours of compute for uncertain marginal value given tested parameters look broadly stable). Walk-forward validation reuses the earlier session's composite-score walk-forward work rather than re-running it. This is consistent with this whole session's established practice of scoping down loudly rather than faking shallow coverage.

**How to apply**: this dashboard is the canonical, continuously-updated deliverable for this project — always update it in place (same URL) rather than creating a new one. All underlying JSON lives in `output/analytics/*.json` and regenerates from the scripts above against whatever `run_id` is currently in `trades_master.csv`.
