"""
Tests the actual question behind "expand the ticker universe beyond the 87":
does strategies/earnings_premium_v2.py's validated screen (Wilson-bound
win_prob + richness_z + tail-risk veto + liquidity gate + cold-start iv30_
rv30 fallback) still produce a sane result WITHOUT the hand-curated 87-ticker
pre-selection (which was itself built via in-sample marginal-backtest-P&L
selection -- see MEMORY earnings_premium_selection_bias.md)?

_scan_and_enter already evaluates EVERY ticker reporting earnings each night
regardless of pool (see scratchpad/run_pool_test.py's find_stale_tickers
docstring) -- pool_tickers here only controls which tickers get REAL ratings
(ticker_quality/iv_baseline/worst_ratios) vs. the cold-start fallback. So
this run's candidate-evaluation COUNT should match the 87-pool run almost
exactly; what changes is how many candidates have real historical ratings
feeding their score instead of a fallback.

Run from the alpha_bot_engine repo root:
    python scratchpad/run_pool_v2_full_universe.py output/earnings_calendar_extended_v67.csv output/earnings_ticker_quality_summary.csv scratchpad/pool_full_rated.txt
"""
import sys, json, os
from unittest import mock
import pandas as pd
sys.path.insert(0, '.')
import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import StubEarningsCalendarProvider, load_ticker_quality_win_probs, load_ticker_iv_richness_baseline
from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy, load_ticker_worst_ratios

import importlib.util
spec = importlib.util.spec_from_file_location("run_pool_test", os.path.join(os.path.dirname(__file__), "run_pool_test.py"))
rpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpt)

calendar_path, quality_csv_path, pool_file = sys.argv[1], sys.argv[2], sys.argv[3]
SWEEP_KEY = sys.argv[4] if len(sys.argv) > 4 else None
SWEEP_VAL = float(sys.argv[5]) if len(sys.argv) > 5 else None
if SWEEP_KEY:
    print(f'Sweeping {SWEEP_KEY} -> {SWEEP_VAL}')
    setattr(config, SWEEP_KEY, SWEEP_VAL)
with open(pool_file) as f:
    pool = set(f.read().split())
print(f"Pool: {len(pool)} tickers (vs. 87 in the curated baseline)")

gappy = rpt.find_stale_tickers()
cal = rpt.load_calendar(calendar_path, gappy)
tq_all = load_ticker_quality_win_probs(quality_csv_path)
ticker_quality = {t: v for t, v in tq_all.items() if t in pool}
iv_baseline_all = load_ticker_iv_richness_baseline(quality_csv_path)
iv_baseline = {t: v for t, v in iv_baseline_all.items() if t in ticker_quality}
worst_ratios_all = load_ticker_worst_ratios(quality_csv_path)
worst_ratios = {t: v for t, v in worst_ratios_all.items() if t in ticker_quality}
print(f"Rated tickers actually resolved: {len(ticker_quality)}")

TRADING_DAYS = list(pd.bdate_range('2025-01-28', '2026-07-27'))


def run_v2():
    # real production default -- NOT disabled, unlike the other comparison scripts (see investigation)
    ds = HistoricalDataSource()
    with TradeLogger(db_path='journal/trades.sqlite3') as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
        strategy = EarningsPremiumV2Strategy(
            ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality,
            iv_richness_baseline=iv_baseline, worst_ratios=worst_ratios,
        )
        summary = engine.run(strategy, TRADING_DAYS)
    return summary, strategy.decision_log


print("\n=== Running V2 (full rated universe) ===")
v2_summary, decision_log = run_v2()
print("V2 SUMMARY:", json.dumps(v2_summary))

out_dir = os.path.dirname(__file__)
with open(os.path.join(out_dir, "v2_full_universe_decision_log.json"), "w") as f:
    json.dump(decision_log, f, default=str)
print(f"\nWrote {len(decision_log)} decision-log entries to v2_full_universe_decision_log.json")

with TradeLogger(db_path='journal/trades.sqlite3') as logger:
    v2_trades = logger.get_trades(run_id=v2_summary["run_id"])

closed = v2_trades[v2_trades["exit_ts"].notna()].copy()
closed["realized_pnl"] = closed["realized_pnl"].astype(float)
by_ticker = closed.groupby(["underlying", "structure"])["realized_pnl"].agg(["sum", "min", "count"]).sort_values("min")
print(f"\n=== V2 FULL UNIVERSE: WORST 20 TICKERS ===")
print(by_ticker.head(20).to_string())
print(f"\n=== V2 FULL UNIVERSE: BEST 10 TICKERS ===")
print(by_ticker.sort_values("sum", ascending=False).head(10).to_string())
closed.to_csv(os.path.join(out_dir, "v2_full_universe_closed_trades.csv"), index=False)

print(f"\nDistinct tickers traded: {closed['underlying'].nunique()}")
print(f"Tickers traded that were COLD-START (not in the {len(ticker_quality)}-ticker rated pool): "
      f"{sum(1 for t in closed['underlying'].unique() if t not in ticker_quality)}")

outcomes = pd.Series([d.get("outcome", d.get("failed_layer", "unknown")) for d in decision_log]).value_counts()
print("\n=== V2 DECISION OUTCOMES (all build_entry_proposal calls) ===")
print(outcomes.to_string())

vetoed = [d for d in decision_log if not d.get("passed", True) and d.get("failed_layer")]
if vetoed:
    layer_counts = pd.Series([d["failed_layer"] for d in vetoed]).value_counts().sort_index()
    print("\n=== V2 VETO LAYER BREAKDOWN (rejected candidates only) ===")
    print(layer_counts.to_string())

structure_counts = pd.Series([d["outcome"] for d in decision_log if d.get("outcome", "").startswith("traded_")]).value_counts()
print("\n=== V2 STRUCTURE MIX (traded candidates only) ===")
print(structure_counts.to_string())

# How much of the traded book came from cold-start (unrated) tickers specifically?
cold_start_trades = closed[~closed["underlying"].isin(ticker_quality.keys())]
print(f"\n=== COLD-START-ONLY SLICE (tickers with no rating in the {len(ticker_quality)}-pool) ===")
print(f"Trades: {len(cold_start_trades)}  P&L: {cold_start_trades['realized_pnl'].sum():.2f}  "
      f"Worst: {cold_start_trades['realized_pnl'].min() if len(cold_start_trades) else float('nan'):.2f}")
