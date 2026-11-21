---
name: earnings_premium_validation_2026_08_31
description: "2026-08-31 controlled validation pass on the two biggest open earnings_premium findings (paper execution realism, exploratory floor hypothesis) — full write-up published as the 'Execution & Sizing Validation' artifact. No production strategy code changed."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-31T18:28:51.958Z
---

Ranked validation roadmap produced (full detail in the artifact, https://claude.ai/code/artifact/7edb0285-62e3-49b9-a41c-b082b47e92cd):

1. **Highest priority, unresolved**: real chain data coverage. The live strategy's own canonical backtest is 100% synthetic pricing (0 of 701,490 chain rows are real historical quotes) — every other conclusion in this project inherits this uncertainty until a real chain source covering the actual full-universe entry dates exists (not just the 87-ticker/~32-sparse-dates dolthub cache).
2. Build the shared bid/ask-aware execution abstraction and re-run the canonical backtest through it (see [[earnings_premium_paper_never_places_real_orders]] for the trace + quantification).
3. Out-of-sample ticker selection test — pre-existing, still unresolved (see [[earnings_premium_selection_bias]]).
4. Manual single real paper order through TWS/IBKR before any scheduled real-order use.
5. Win_prob>0.30-gated exploratory sizing — a real, surgical, un-run intermediate alternative to blanket floor-off (see [[earnings_premium_exploratory_floor_counterfactual]]).
6. Independent-of-sizing skill check for the conviction-bucket gradient (rule out circularity with the sizing formula's own inputs).
7. Multi-leg timing / partial-fill simulation — currently unmodeled in both engines.

**How to apply**: this is the reference point for "what's been validated vs. still assumed" going forward. The exploratory-floor conclusion is now as well-validated as backtest-only evidence permits (conviction buckets on the real `kelly_base_fraction`, concentration check, 7/7-quarter walk-forward). The execution-realism conclusion is directionally strong (real measured degradation) but still bounded by finding #1's 100%-synthetic-chains gap. Per the user's explicit sequencing, the interactive Strategy Explorer visual lab was deferred until this validation pass completed — it's the natural next step now, but confirm with the user before starting it.
