---
name: earnings_premium_v2_composite_score_no_gating
description: "composite_score currently has zero influence on which earnings-premium candidates get traded -- the real per-night gate is a pre-fetch, win_prob-only sort/truncate to 10 names that runs BEFORE composite_score is even computed, and it binds on 56% of backtest nights."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-30T19:04:42.708Z
---

Traced the actual candidate-selection code path (`strategies/earnings_premium.py::_scan_and_enter`, inherited unchanged by `EarningsPremiumV2Strategy`): each night's earnings candidates are sorted by static, pre-fetch `ticker_quality` win_prob and truncated to `config.EARNINGS_MAX_NAMES_PER_NIGHT` (10) **before** `build_entry_proposal` runs at all. `composite_score` (win_prob × richness × liquidity × tail-risk) is only computed *inside* `build_entry_proposal`, i.e. strictly *after* this cap has already discarded everything else — it never participates in deciding what gets evaluated or admitted. It exists today purely as a decision-log/dashboard field.

This is not a rare edge case: on the canonical backtest, **192 of 343 trading nights (56%) hit the 10-candidate cap exactly**, meaning the win_prob-only pre-filter is the actual gatekeeper on the majority of nights.

**Why this matters:** any research finding of the form "a smarter composite_score would rank/select trades better" (e.g. the walk-forward logistic-blend finding — see the analytics dashboard's Research & Optimization section) cannot currently be realized by changing the score formula alone. Making it real requires moving the 10-name truncation to *after* veto+score computation for the whole night's candidate set — a genuine restructure of `_scan_and_enter`/`build_entry_proposal`'s call boundary, not a config tweak.

**Why this is a real refactor, not a quick fix**: `build_entry_proposal` currently has two *stateful* side effects buried mid-function — the cooldown counter decrement and the `_last_structure_choice` mutation (see [[earnings_premium_v2_iron_condor_never_sizes]] for the bug history around exactly this kind of state). A naive "call build_entry_proposal twice per candidate" (once to probe/score, once to commit) would double-fire both. Doing this correctly means splitting build_entry_proposal into a pure evaluate-and-score phase and a separate commit phase.

**How to apply:** if asked to "wire the better score into real trade selection," this refactor — not a formula change — is the actual work item. Treat it as its own dedicated task with new tests given this file's recent bug history, not a same-session bolt-on.
