---
name: earnings_premium_exploratory_floor_counterfactual
description: "Real counterfactual backtest, 2026-08-31: disabling EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV (the exploratory sizing floor) cuts trade count 80.6% (732->142) but only costs 9.3% of P&L, while Sharpe goes 0.361->1.234, Sortino 0.325->2.111, PF 8.71->29.38, win rate 77.7%->91.5%, maxDD -$12,434->-$6,864. Third confirmation of the same structural pattern (richness threshold, composite-score-gating capacity, now this): broadening participation trades real risk-adjusted quality for volume in this strategy. Highest-priority open recommendation from this session's interrogation work, not yet acted on."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-31T18:28:26.816Z
---

Real backtest re-run (`EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV=0.0` vs. the live default 0.001, everything else unchanged, run_id `9863bc6e4596`):

| | Live (floor enabled) | No floor |
|---|---|---|
| Trades | 732 | 142 |
| P&L | $776,397 | $704,442 |
| Sharpe | 0.361 | **1.234** |
| Sortino | 0.325 | **2.111** |
| PF | 8.71 | **29.38** |
| Win rate | 77.7% | 91.5% |
| Max drawdown | -$12,434 | **-$6,864** |

The 590 floor-driven trades collectively add only ~$71,955 (~$122/trade average) while dragging every risk-adjusted metric down substantially. Per this project's own stated evaluation priority (Sharpe > Sortino > PF > PnL > drawdown), removing the floor is a large win on every top-priority metric at a real but modest P&L cost.

**Pattern recognition — this is the THIRD time this exact shape has shown up this session**: (1) tightening the VRP-richness threshold from 0.0→0.5→1.0 raised Sharpe modestly while cutting P&L 35-62%; (2) the composite-score-gating capacity sweep (5/7/10/15 names/night) showed MORE capacity = worse Sharpe/PF at every point tested; (3) now the exploratory floor shows the same thing at a much starker magnitude. **This strategy's edge concentrates heavily in a smaller, high-conviction subset of its trades** — every mechanism that broadens participation beyond that subset dilutes risk-adjusted quality, consistently, across three independent parameters.

**Status**: NOT deployed. This is flagged as the single highest-priority open recommendation from the 2026-08-31 interrogation pass (see the System Anatomy artifact's Counterfactual Explorer section), but disabling the floor is a real behavioral change (dramatically fewer trades) that deserves explicit confirmation before flipping, unlike the smaller Kelly/cooldown tuning changes made earlier. Do not silently deploy without discussing the trade-off (5x fewer trades is a big operational/diversification change even if the metrics favor it).

**How to apply**: if asked "what's the biggest lever left untouched," this is it. If asked to actually deploy it, confirm with the user first — the magnitude of the trade-count reduction (80%) is large enough that it changes the strategy's basic operating character (from broad-and-shallow to narrow-and-deep), not just a parameter tweak.

**VALIDATED, 2026-08-31** (see [[earnings_premium_validation_2026_08_31]] and the "Execution & Sizing Validation" artifact): rigorously tested as a hypothesis, not just an aggregate before/after. Instrumented the canonical backtest to capture the real per-trade `kelly_base_fraction` (the literal Kelly-edge quantity the strategy computes) for every one of the 732 trades. Result: 586 trades (80.1%) have zero/negative Kelly edge and got their entire size from the floor — they contribute only 5.4% of P&L on 19.2% of capital, PF 1.55, Sharpe/trade 0.11, vs. PF 15-93 and Sharpe 0.9-1.5 across the four positive-edge quartiles. Confirmed NOT concentrated in a few lucky trades (removing the best 5 floor-off trades *raises* its Sharpe) and confirmed via **independent quarter-by-quarter walk-forward: floor-off beats floor-on in 7/7 quarters**. A more surgical alternative also surfaced: within the floor-only bucket, win_prob≤0.30 (151 trades) is net negative (-$3,539) while win_prob 0.30-0.50 (415 trades) carries nearly all of the bucket's positive contribution — a win_prob>0.30 gate on exploratory sizing specifically, not blanket floor-off, is a real untested middle option. Also found: reducing the floor's dollar target would mostly be a no-op, since 74.7% of floor-only trades are already pinned at the code's hard "guarantee ≥1 contract" fallback, not the dollar target itself.
