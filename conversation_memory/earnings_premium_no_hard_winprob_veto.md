---
name: earnings-premium-no-hard-winprob-veto
description: "alpha_bot_engine's earnings_premium strategies must never hard-cut a trade to zero size on low win_prob/quality — size it small instead, always."
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-26T14:53:10.615Z
---

In `alpha_bot_engine` (the earnings-VRP options bot), never implement a categorical hard veto that rejects a trade purely because a ticker's win_prob / historical-quality score is low. Risk must scale continuously down toward a small floor, never hard-cut to zero.

**Why:** This is an explicit, already-settled user design decision from 2026-07-29 (see `config.py`'s `EARNINGS_WIN_PROB_ABSOLUTE_FLOOR` docstring: "if a stock did poorly but there's a valid trade entry, we will risk a little... if the stock does good all the time we can take more risk"). It was nearly violated again on 2026-08-26 while building `strategies/earnings_premium_v2.py`: a first-pass Section-19-style hierarchical veto cascade (from a user-supplied quant research doc) added a Layer-4 hard cutoff on Wilson-bound win_prob (`quiet_win_prob < 0.55 → reject`). Live-verified: this rejected 82% of candidates and cut an 18-month, 87-ticker in-sample backtest's realized P&L from legacy's $915,222 to $327,184 — almost entirely by zeroing out marginal-win_prob tickers that Kelly/BPR sizing would otherwise have traded small and profitably. Removed before shipping; win_prob now only feeds `composite_score` (ranking) and the inherited Kelly/BPR sizing, never a categorical gate.

**How to apply:** When implementing or reviewing any new gating/veto logic in this project's earnings or ETF premium strategies (or porting ideas from an external research doc that recommends hard probability thresholds), check whether the gate is keyed on win_prob/quality alone. If so, replace it with continuous size-scaling (Kelly/BPR sizing already does this) rather than a reject/accept cutoff. Hard vetoes are still fine for genuinely categorical concerns — illiquidity, an extreme/outlier tail-loss history, no priced premium at all — just not for "this ticker's track record is mediocre." See also [[earnings_premium_selection_bias]].
