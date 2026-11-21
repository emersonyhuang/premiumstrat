"""
Validation instrumentation for the exploratory-floor hypothesis test (see
MEMORY earnings_premium_exploratory_floor_counterfactual.md) and the paper-
execution-realism quantification. Does NOT modify any production strategy
file -- monkeypatches risk.position_sizing.size_earnings_entry in-process
only, to capture the actual kelly_qty / exploratory_qty / kelly_base_fraction
/ slippage_adjusted_ev the strategy computed for every candidate that reached
sizing, keyed by (ticker, as_of_date) via frame introspection (enter_position
calls size_earnings_entry directly in its own frame -- no wrapper layers).

Re-runs the EXACT canonical full-universe real-floor backtest (see
scratchpad/run_pool_v2_full_universe_realfloor.py) into a SEPARATE journal db
(does not touch journal/trades.sqlite3) so this is safe to re-run any number
of times without disturbing the real canonical trade history trades_master.csv
was built from. Also captures HistoricalDataSource.chain_source_counts
(MODELED vs HISTORICAL) as a byproduct -- answers "how much of the canonical
run's pricing is synthetic Black-Scholes vs a real dolthub historical quote".

Usage:
    python scratchpad/run_pool_v2_validation_instrumented.py
"""
import sys, os, json, inspect
import pandas as pd
sys.path.insert(0, '.')
import config
from risk import position_sizing
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import StubEarningsCalendarProvider, load_ticker_quality_win_probs, load_ticker_iv_richness_baseline
from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy, load_ticker_worst_ratios, load_ticker_surprise_history
from risk.market_regime import load_vix_history

import importlib.util
BASE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location("run_pool_test", os.path.join(BASE, "run_pool_test.py"))
rpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpt)

CALENDAR = "output/earnings_calendar_extended_v67.csv"
QUALITY_CSV = "output/earnings_ticker_quality_summary.csv"
POOL_FILE = "scratchpad/pool_full_rated.txt"
INSTRUMENTED_DB = os.path.join(BASE, "validation_instrumented_slip38.sqlite3")

with open(POOL_FILE) as f:
    pool = set(f.read().split())

gappy = rpt.find_stale_tickers()
cal = rpt.load_calendar(CALENDAR, gappy)
tq_all = load_ticker_quality_win_probs(QUALITY_CSV)
ticker_quality = {t: v for t, v in tq_all.items() if t in pool}
iv_baseline_all = load_ticker_iv_richness_baseline(QUALITY_CSV)
iv_baseline = {t: v for t, v in iv_baseline_all.items() if t in ticker_quality}
worst_ratios_all = load_ticker_worst_ratios(QUALITY_CSV)
worst_ratios = {t: v for t, v in worst_ratios_all.items() if t in ticker_quality}

TRADING_DAYS = list(pd.bdate_range('2025-01-28', '2026-07-27'))

# -- instrumentation: capture every size_earnings_entry call's internals ----
CAPTURED = []
_orig_size_earnings_entry = position_sizing.size_earnings_entry


def _capturing_size_earnings_entry(**kwargs):
    result = _orig_size_earnings_entry(**kwargs)
    frame = inspect.currentframe().f_back
    ticker = frame.f_locals.get("ticker")
    as_of_date = frame.f_locals.get("as_of_date")
    CAPTURED.append({
        "ticker": ticker,
        "as_of_date": str(as_of_date),
        "win_prob": kwargs.get("win_prob"),
        "is_iron_condor": kwargs.get("is_iron_condor"),
        "kelly_base_fraction": result.kelly_base_fraction,
        "per_contract_bpr": result.per_contract_bpr,
        "slippage_adjusted_ev": result.slippage_adjusted_ev,
        "final_qty": result.qty,
        "projected_bpr_dollars": result.projected_bpr_dollars,
    })
    return result


position_sizing.size_earnings_entry = _capturing_size_earnings_entry
# earnings_premium.py did `from risk import ... position_sizing` (module ref, not
# a direct name import) and calls position_sizing.size_earnings_entry(...) --
# confirmed via grep before writing this patch -- so patching the module
# attribute is sufficient; no per-module re-patch needed.

if os.path.exists(INSTRUMENTED_DB):
    os.remove(INSTRUMENTED_DB)

config.BACKTEST_SLIPPAGE_PCT = 0.38  # realistic-execution scenario (Scenario B), for the point-9 bucket re-test

ds = HistoricalDataSource()
with TradeLogger(db_path=INSTRUMENTED_DB) as logger:
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    strategy = EarningsPremiumV2Strategy(
        ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality,
        iv_richness_baseline=iv_baseline, worst_ratios=worst_ratios,
        surprise_history=load_ticker_surprise_history(), vix_series=load_vix_history(),
    )
    summary = engine.run(strategy, TRADING_DAYS)

print("SUMMARY:", json.dumps(summary))
print("Captured sizing calls:", len(CAPTURED))
print("Chain source counts:", ds.chain_source_counts)

with TradeLogger(db_path=INSTRUMENTED_DB) as logger:
    trades = logger.get_trades(run_id=summary["run_id"])
closed = trades[trades["exit_ts"].notna()].copy()
print(f"Closed trades: {len(closed)}  (expect 732 to match the canonical run)")
print(f"Total realized_pnl: {closed['realized_pnl'].astype(float).sum():.2f}  (expect ~776397 to match canonical)")

sizing_df = pd.DataFrame(CAPTURED)
sizing_df.to_csv(os.path.join(BASE, "validation_sizing_calls_slip38.csv"), index=False)
closed.to_csv(os.path.join(BASE, "validation_instrumented_trades_slip38.csv"), index=False)
with open(os.path.join(BASE, "validation_chain_source_counts_slip38.json"), "w") as f:
    json.dump({"summary": summary, "chain_source_counts": ds.chain_source_counts,
               "n_sizing_calls": len(CAPTURED)}, f, indent=2)
print("Wrote validation_sizing_calls_slip38.csv, validation_instrumented_trades_slip38.csv, validation_chain_source_counts_slip38.json")
