# Earnings Premium — Strategy State Audit
**2026-08-30, Phase 0 deliverable.** Every variable in `strategies/earnings_premium.py` / `strategies/earnings_premium_v2.py` that can influence a *future* trading decision, where it lives, and whether it survives a real paper/live process restart.

## Why this exists

`cmd_paper_earnings_run` (in `alpha_bot_engine.py`) is a CLI command, invoked once per trading cycle by an external scheduler (Task Scheduler/cron). **Every invocation is a brand-new OS process.** A backtest run, by contrast, constructs one strategy object and drives it through hundreds of trading days inside one long-lived Python process. Any state that lives only in a Python attribute — with nothing written to durable storage — is therefore invisible to the *next* paper cycle, even though it persisted flawlessly across every day of a backtest. This audit exists to find every such variable before adding anything else on top of them.

## Full state inventory

| Variable | Created | Modified | Persists (pre-fix)? | Persists (post-fix)? | Persistence mechanism | Rebuild mechanism | Risk if lost |
|---|---|---|---|---|---|---|---|
| `open_positions` (base class) | `EarningsPremiumStrategy.__init__` | `_manage_exits` (entry adds via `enter_position`, exit removes) | ❌ No | ✅ Yes (already fixed, 2026-07-29) | Full row in `trades` table (`legs_json`, `baseline_iv`, `implied_move_pct`, `entry_underlying_price`) | `execution/earnings_state_recovery.py::rebuild_paper_state_earnings` | An open position becomes invisible to exit-checking — sits open forever, un-monitored |
| `cumulative_bpr_by_ticker` / `cumulative_bpr_total` | `EarningsPremiumStrategy.__init__` | every `enter_position` call | ❌ No | ✅ Yes (already fixed) | Summed from every `earnings_premium` trade row (open + closed) with a `bpr` value | `rebuild_paper_state_earnings` | `position_sizing.concentration_capped_qty`'s diversification floor silently disabled — resets to "nothing deployed yet" every cycle |
| `cumulative_trade_count` | `EarningsPremiumStrategy.__init__` | every `enter_position` call | ❌ No | ✅ Yes (already fixed) | Row count from the same query above | `rebuild_paper_state_earnings` | `EARNINGS_CONCENTRATION_CAP_MIN_TRADES`'s bootstrap gate never trips within one cycle — concentration cap permanently inert in practice |
| `cumulative_realized_pnl_by_ticker` / `_total` | `EarningsPremiumStrategy.__init__` | every exit in `_manage_exits` | ❌ No | ✅ Yes (already fixed) | Summed from closed `earnings_premium` trades' `realized_pnl` | `rebuild_paper_state_earnings` | `position_sizing.profit_capped_qty`'s profit-concentration cap silently disabled |
| **`_cooldown_remaining`** | `EarningsPremiumV2Strategy.__init__` | `_on_position_closed` (arm), `build_entry_proposal` (decrement) | ❌ **No — this audit's finding** | ✅ **Yes (this fix)** | `earnings_strategy_state` table, `state_type='recent_breach_cooldown'` | `execution/strategy_state.py::StateManager.rebuild` | A ticker that just blew out its implied move gets **zero** real protection from immediately trading it again the next cycle |
| `_last_structure_choice` | `EarningsPremiumV2Strategy.__init__` | set at the end of `build_entry_proposal`, popped in `enter_position` | N/A by design | N/A by design | None — pure single-call scratch state | None needed | None — invalidated (popped) at the top of every `build_entry_proposal` call regardless, so staleness across a restart is structurally impossible even without persistence |
| `_last_probe_log_entry` | `EarningsPremiumV2Strategy.__init__` | set during a `dry_run=True` probe, popped by `_scan_and_enter` once selection is resolved | N/A by design | N/A by design | None — single-`on_bar`-call scratch state | None needed | None — resolved (popped) before the same `on_bar` call returns |
| `decision_log` (in-memory list) | `EarningsPremiumV2Strategy.__init__` | every `build_entry_proposal` call | ⚠️ Durable via a side channel, not the object itself | ⚠️ Same | `alpha_bot_engine.py::_log_decisions` appends the WHOLE list to `logs/earnings_decisions.jsonl` at the end of each cycle | N/A — write-only append log, never read back into the object | None for trading decisions (nothing reads it back); loses only the *audit trail* if the write-out step is skipped |
| `worst_ratios` / `ticker_quality` / `iv_richness_baseline` / `surprise_history` / `vix_series` | Constructor args | Never (read-only for the strategy's lifetime) | N/A — reloaded fresh from CSV/cache every cycle by design | N/A | Source-of-truth files (`output/earnings_ticker_quality_summary.csv`, IV/price cache, `output/vix_history.csv`) | Reloaded at the top of every `cmd_paper_earnings_run` invocation | None — these are deliberately point-in-time snapshots re-read every cycle, not meant to be "remembered" across cycles at all |
| `HistoricalDataSource._chain_cache` (backtest only) | `HistoricalDataSource.__init__` | every `get_chain` call | N/A — backtest-only, one process per run | N/A | In-memory only, by design (pure performance cache — see `backtest/data_loader.py`) | N/A | None — `LiveDataSource` (paper mode) never constructs this cache at all; irrelevant outside backtest |

**Bottom line: `_cooldown_remaining` was the only stateful variable in this strategy that (a) is genuinely intended to persist across multiple future trading days and (b) had no persistence mechanism at all.** Every other piece of "future-decision-relevant" state was either already durable (open positions, cumulative counters) or correctly scoped to a single call/cycle and needs no persistence.

## Architecture: before and after

```
BEFORE (cooldown silently reset every cycle):

  Day 1 process              Day 2 process (NEW, unrelated)
  ┌─────────────────┐        ┌─────────────────┐
  │ Strategy()       │        │ Strategy()       │  <- _cooldown_remaining = {} again
  │ _cooldown_remaining={}│   │ _cooldown_remaining={}│
  │ breach -> {XYZ:3}│        │ (no memory of it)│
  │ process exits    │   X    │ XYZ trades again,│
  │ (state discarded)│        │  fully unprotected│
  └─────────────────┘        └─────────────────┘

AFTER (this fix):

  Day 1 process                              Day 2 process (NEW)
  ┌─────────────────┐                        ┌──────────────────────┐
  │ Strategy(cooldown_sink=...)               │ Strategy(cooldown_sink=...) │
  │ breach -> {XYZ:3}                         │ StateManager.rebuild()      │
  │ cooldown_sink writes                      │  reads earnings_strategy_   │
  │  {ticker:XYZ, events_remaining:3}    ───► │  state -> {XYZ:3} restored  │
  │  to earnings_strategy_state table         │ XYZ correctly skipped again │
  └─────────────────┘                        └──────────────────────┘
```

## What was and wasn't fixed

- **Fixed**: `_cooldown_remaining` now round-trips through `journal/trade_logger.py`'s new `earnings_strategy_state` table via `execution/strategy_state.py::StateManager`, wired into both `cmd_paper_earnings_run` code paths (the normal 16:15 ET cycle and the `--exits-only` 09:45 ET cycle).
- **Verified, not just implemented**: `tests/test_strategy_state.py` (8 restart-simulation tests: single restart, multiple restarts with correct decrementing, corrupted-JSON state, corrupted-shape state, missing state, generic calendar-based expiry) and `tests/test_backtest_paper_parity.py` (3 tests proving a "one long-lived object" driver and a "fresh object every day, shared database" driver produce byte-identical cooldown decisions across a scripted multi-quarter scenario).
- **Deliberately not changed**: `open_positions`/cumulative BPR/cumulative P&L were already durable before this fix (via the pre-existing `rebuild_paper_state_earnings`) — left untouched.
- **Not addressed by this fix, flagged for awareness**: the underlying trigger event for a cooldown (`breach_exit`) itself depends on `_manage_exits` running at all, which depends on the external scheduler actually invoking the CLI reliably (see the System Anatomy artifact's audit finding #7 on scheduling fragility) — persistence doesn't help if the process that would have armed the cooldown never ran.
