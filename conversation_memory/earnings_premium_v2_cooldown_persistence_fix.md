---
name: earnings_premium_v2_cooldown_persistence_fix
description: "2026-08-30 Phase 0 fix: the recent-breach cooldown was pure in-memory state, silently reset to empty on every paper-trading process restart (each `paper earnings run` invocation is a fresh OS process). Fixed with a new earnings_strategy_state table + StateManager, verified by restart-simulation and backtest/paper parity tests."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-31T05:45:33.843Z
---

Full account in `STATE_AUDIT.md` (repo root) and the "System Anatomy" artifact's audit finding #1. Summary for future sessions:

**The bug**: `EarningsPremiumV2Strategy._cooldown_remaining` (armed on a `breach_exit`, decremented on each subsequent evaluation, meant to skip a ticker's next 3 earnings events after blowing out) lived only in a Python dict. `cmd_paper_earnings_run` constructs a brand-new strategy object every invocation; `rebuild_paper_state_earnings` only ever restored `open_positions`/cumulative BPR/PnL counters, never cooldown. Result: cooldown protection was 100% inert in real paper trading, while working perfectly in backtest (one long-lived process per run). All 707 tests passed the whole time — none simulated a process restart.

**The fix**:
- New `earnings_strategy_state` table in `journal/trade_logger.py` (`ticker, state_type, state_value JSON, created_at, updated_at, expires_at`), generic — not cooldown-specific — via `save_state`/`load_state`/`delete_state`/`delete_expired_state`.
- New `execution/strategy_state.py::StateManager` wraps that table; `make_cooldown_sink()` returns a callback the strategy calls on every cooldown change; `rebuild(strategy, now_ts=...)` restores `_cooldown_remaining` at process start.
- `EarningsPremiumV2Strategy` gained an optional `cooldown_sink` constructor arg (default `None` — backtest passes nothing, unchanged in-memory-only behavior, which is correct there) and a `_manage_exits` override that stamps `_last_as_of_date` so the sink can timestamp writes without changing `_on_position_closed`'s fixed 3-arg signature.
- Wired into both `alpha_bot_engine.py::cmd_paper_earnings_run` code paths (normal + `--exits-only`).
- Cooldown's own "expiry" is event-count-based (decrements to 0 → row deleted), not `expires_at`-based — `expires_at` exists in the schema for a future calendar-bound state type, tested separately.

**Verification**: `tests/test_strategy_state.py` (8 tests: single/multiple restarts, corrupted JSON, corrupted shape, missing state, generic expiry) + `tests/test_backtest_paper_parity.py` (3 tests: a "one long-lived object" driver and a "fresh object every day, shared DB" driver produce byte-identical cooldown decisions across a scripted multi-quarter scenario). 725/725 total tests pass.

**Dashboard**: new "State Health" panel (live snapshot of the table — currently 0 active cooldowns since no paper cycle has run against it yet) plus a new alert explaining the fix.

**How to apply**: this was Phase 0 of a much larger "extend the dashboard with a full research/analytics/optimization platform" request (Phases 1-9: performance analytics, feature importance, ticker/exit analysis, a parameter sweep lab, an optimization engine, robustness/walk-forward testing, a trade explorer, a recommendation engine). Phase 0 is done; the rest is being worked incrementally, reusing the substantial analytics infrastructure already built earlier in this same session (see [[earnings_premium_v2_composite_score_gating_fix]] and related memories) rather than rebuilt from scratch.
