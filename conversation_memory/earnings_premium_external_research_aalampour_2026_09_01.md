---
name: earnings_premium_external_research_aalampour_2026_09_01
description: "2026-09-01: reviewed two math papers from aalampour.com for fit against the earnings_premium project's open problems. Cross-Universe Symbolic Regression Tournament (CU-SRT) is immediately actionable (no data blocker) for the ticker-selection-bias question and re-deriving decompose_event_iv. The cross-impact/model-reduction paper is a good future fit for legging-risk modeling but blocked on real depth data this project doesn't have."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-09-01T22:48:00.761Z
---

Full assessment: https://claude.ai/code/artifact/480bf781-2cb8-475a-ab0d-05482bcf734b ("Two Papers, Applied")

**Paper 1 — "Passivity-Preserving Model Reduction for Transient Cross-Impact"** (aalampour.com/works/spectral-cross-impact, Mar 2026): decomposes a cross-impact kernel into exponential relaxation modes (Stieltjes propagator), with a built-in guarantee that the reduced model can't fabricate arbitrage. Moderate fit: could formalize this project's still-unwired legging-risk/multi-leg-sequencing model (`check_leg_sequencing_slippage` exists, tested, never called). Weak fit for the liquidity-at-size gap specifically — that's a prior data problem (no OI/volume anywhere) this paper doesn't solve. Needs real bid/ask depth data to calibrate against, which this project doesn't have — shelved, not implementable today.

**Paper 2 — "The Cross-Universe Symbolic Regression Tournament (CU-SRT)"** (aalampour.com/works/cu-srt, May 2025): discovers a generalizable equation by deliberately overfitting per-dataset ("universe") candidates, then killing anything that doesn't survive cross-universe testing — exponential-decay guarantee on spurious survivors, finite-sample confidence bound. **Strong fit, immediately runnable, no data blocker**, on two of this project's oldest open questions:
1. The standing ticker-selection-bias concern ([[earnings_premium_selection_bias]]) — treat sectors/quarters/DTE buckets as universes, re-derive the win_prob/richness scoring as a CU-SRT survivor instead of one fitted model.
2. Re-deriving `decompose_event_iv` — this project's own forensics already found it disagrees with real DoltHub quotes by ~48% median (see [[earnings_premium_edge_measurement_correction_2026_09_01]]); use the 400-trade real coverage, split by ticker/IV-regime/DTE, as CU-SRT universes.

Moderate fit, also runnable now: validating the cold-start IV30/RV30 feature choice wasn't just the first thing that worked; testing whether `skew_features` (confirmed real via the skew-fingerprint forensics tool, but a confirmed dead read in the strategy) actually predicts anything robustly before ever wiring it into a decision.

**How to apply**: nothing has been implemented yet — this is a fit assessment only, explicitly not an implementation, per how it was scoped. If asked to prototype one, CU-SRT applied to `decompose_event_iv` or the ticker-selection question is the highest-value, lowest-blocker starting point (data already exists); the cross-impact paper should wait for real depth data.
