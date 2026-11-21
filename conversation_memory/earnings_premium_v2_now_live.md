---
name: earnings_premium_v2_now_live
description: "EarningsPremiumV2Strategy replaced legacy EarningsPremiumStrategy as the actual live/paper strategy on 2026-08-28, alongside expanding to the full ~2,014-ticker rated universe. Reverses the prior \"V2 is backtest-only\" decision."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-29T07:00:55.835Z
---

2026-08-28: `alpha_bot_engine.py`'s `cmd_paper_earnings_run` (both the normal 16:15 ET cycle and the 09:45 ET `--exits-only` early-exit cycle) now construct `EarningsPremiumV2Strategy` instead of legacy `EarningsPremiumStrategy`. This reverses an explicit prior decision (documented in `earnings_premium_v2.py`'s own module docstring, now updated) to keep V2 backtest-only until further validation.

**Why:** a chain of validated findings this session justified it:
- A from-scratch cross-sectional model (52k events, 2,380 tickers) confirmed V2's `win_prob × richness_z` architecture already captures the real signal — see [[earnings_premium_cross_sectional_model_no_win]].
- A full-universe V2 backtest (no hand-curation, ~2,014 rated tickers via `output/earnings_ticker_quality_summary.csv`) produced HIGHER aggregate P&L than the curated 87-pool ($588,622 vs $434,678) with peak portfolio BPR essentially unchanged (11.43% vs 11.40%) — real signal, not curve-fit survivorship from the 87-pool's own selection-biased construction (see [[earnings_premium_selection_bias]]).
- The one new tail-risk pattern that surfaced (SHOO: three `breach_exit`s in one run, each worse than the last, because ratings are static and never update from the strategy's own recent experience) was traced and fixed: `config.EARNINGS_V2_COOLDOWN_*` + `EarningsPremiumV2Strategy._on_position_closed` now categorically skip a ticker's next earnings event after a breach.
- A genuine cold-start fix (`config.EARNINGS_V2_COLD_START_IVRV_*`, `compute_cold_start_win_prob`/`compute_iv30_rv30_ratio`) replaces the flat 0.50 default for unrated tickers with a real, out-of-sample-validated estimate (cold-start AUC ~0.50 → 0.62-0.65).

**Important nuance discovered along the way:** there was never an actual ticker-pool restriction at the CLI layer — `cmd_paper_earnings_run` always loaded `output/earnings_ticker_quality_summary.csv` unfiltered (2,258 rows). The "87-ticker pool" framing only ever applied to separate backtest-comparison scripts. So "switching to the full universe" was really just the STRATEGY CLASS switch (legacy → V2); the ticker-rating data source didn't change.

**Still true, not fixed by this switch:** [[earnings_premium_v2_iron_condor_never_sizes]] — the iron_condor structure still doesn't provide real tail-risk protection on this pool. Not a blocker for the switch since `choose_structure`'s failure mode is a graceful `traded_strangle_fallback_no_wings`/`iron_condor_could_not_size_skipped`, not a crash or silent unprotected trade.

**How to apply:** if asked "what's actually live," the answer is now V2 with the full rated universe, not legacy with the 87-pool. Watch paper-trading logs for `cooldown_skipped` and `cold_start_win_prob` decision-log fields to confirm both new mechanisms are firing in practice, not just in backtest.
