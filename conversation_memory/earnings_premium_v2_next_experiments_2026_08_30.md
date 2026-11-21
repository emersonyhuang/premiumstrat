---
name: earnings_premium_v2_next_experiments_2026_08_30
description: "2026-08-30: worked the executive summary's 'Recommended Next Experiments' list end to end. Final live config: EARNINGS_KELLY_FRACTION=0.15, EARNINGS_V2_COOLDOWN_EVENTS=3 (both changed from prior defaults, both swept and verified). Canonical result: 732 trades, $776,397 P&L, Sharpe 0.361, Sortino 0.325, PF 8.71, maxDD -$12,434."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-30T19:33:29.713Z
---

Worked all 6 items from `output/analytics/executive_summary.md`'s "Recommended Next Experiments" list, in priority order, on the post-cold-start-fix/post-both-iron-condor-fixes baseline (run_id `04c5e1105cd5`, 776 trades, $626,990).

**Config changes made and verified** (703/703 tests pass, full canonical backtest re-run confirms the combined effect):
- `EARNINGS_KELLY_FRACTION`: 0.25 → **0.15**. Swept 0.125/0.15/0.175; all three beat 0.25 on every metric (Sharpe/Sortino/PF/PnL). 0.15 chosen over 0.125 for PF/PnL edge despite 0.125's marginally higher Sharpe (difference within documented single-path noise).
- `EARNINGS_V2_COOLDOWN_EVENTS`: 1 → **3**. Swept 0/1/2/3 (non-monotonic — 2 events is a real dip). 3 wins Sharpe/Sortino/PF *and* has the smallest max drawdown of any point, at a ~2.5% P&L cost.
- **Kept unchanged, with sweep evidence now in config.py comments**: `EARNINGS_V2_HARD_VETO_WORST_RATIO` (5.0 — tested 4.0/6.0, both worse), `EARNINGS_V2_MIN_LIQUIDITY_SCORE` (0.5 — tested 0.7, byte-identical result, confirms liquidity_score is a backtest constant, see [[earnings_premium_v2_liquidity_score_constant]]), `EARNINGS_V2_MIN_RICHNESS_Z` (0.0 — tested 0.5/1.0, real Sharpe gains but disproportionate 35-62% P&L cost, rejected).

**Combined final canonical result** (Kelly=0.15 + cooldown=3 together, everything else unchanged): 732 trades, $776,397 P&L, Sharpe 0.361, Sortino 0.325, PF 8.71, win rate 77.7%, maxDD -$12,434 — better than the pre-this-session baseline on every metric simultaneously, not just P&L.

**Findings that reshaped rather than completed the list**:
- Item 6 ("drop `liquidity_score`, it shows zero importance") was **reversed**: it's a hard constant 1.0 on every backtest trade (MODELED chains have no real OI/volume), so zero importance is a backtest-testability limit, not evidence of live irrelevance. See [[earnings_premium_v2_liquidity_score_constant]].
- Item 3 ("wire a blended score into real selection") surfaced a bigger architectural fact: `composite_score` currently has **zero influence on trade selection** — the real per-night gate is a win_prob-only pre-fetch sort/truncate that runs before `composite_score` is even computed, and it binds on 56% of nights. Making the blend real requires restructuring `_scan_and_enter`, not a formula change — scoped down to its own follow-up task given this file's recent stateful-bug history. See [[earnings_premium_v2_composite_score_no_gating]].
- Item 5 (walk-forward interaction mining) found one interaction that survives out-of-sample cross-validation: `implied_move_pct` × `quiet_win_prob` both high → 86.8% win rate / $302,726 P&L vs. 70-77% / $24k-110k for the other three quadrants.

**How to apply:** if asked "what's the live earnings_premium config," these are the current values (0.15 Kelly, 3-event cooldown) — not the ones in older memories/docstrings written before 2026-08-30. If the composite-score restructure ([[earnings_premium_v2_composite_score_no_gating]]) is picked up later, treat it as a fresh, carefully-tested piece of work, not a quick follow-on.
