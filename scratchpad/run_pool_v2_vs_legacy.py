"""
Backtest comparison: strategies/earnings_premium.py (legacy, LIVE strategy) vs
strategies/earnings_premium_v2.py (new hierarchical-veto-cascade variant),
over the same 87-ticker pool, same correct calendar/quality CSV as this
session's other pool backtests (earnings_calendar_extended_v67.csv /
earnings_ticker_quality_summary.csv -- NOT output/earnings_calendar.csv, which
is the partial Phase-1 OOS pull, see this session's earlier calendar-mixup
correction).

Run from the alpha_bot_engine repo root:
    python <this file> output/earnings_calendar_extended_v67.csv output/earnings_ticker_quality_summary.csv pool_87.txt
"""
import sys, json, os
from unittest import mock
import pandas as pd
sys.path.insert(0, '.')
import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider, load_ticker_quality_win_probs, load_ticker_iv_richness_baseline
from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy, load_ticker_worst_ratios

import importlib.util
spec = importlib.util.spec_from_file_location("run_pool_test", os.path.join(os.path.dirname(__file__), "run_pool_test.py"))
rpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpt)

calendar_path, quality_csv_path, pool_file = sys.argv[1], sys.argv[2], sys.argv[3]
with open(pool_file) as f:
    pool = set(f.read().split())

gappy = rpt.find_stale_tickers()
cal = rpt.load_calendar(calendar_path, gappy)
tq_all = load_ticker_quality_win_probs(quality_csv_path)
ticker_quality = {t: v for t, v in tq_all.items() if t in pool}
iv_baseline_all = load_ticker_iv_richness_baseline(quality_csv_path)
iv_baseline = {t: v for t, v in iv_baseline_all.items() if t in ticker_quality}
worst_ratios_all = load_ticker_worst_ratios(quality_csv_path)
worst_ratios = {t: v for t, v in worst_ratios_all.items() if t in ticker_quality}

TRADING_DAYS = list(pd.bdate_range('2025-01-28', '2026-07-27'))


def run_legacy():
    with mock.patch.object(config, 'EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV', 0.0):
        ds = HistoricalDataSource()
        with TradeLogger(db_path='journal/trades.sqlite3') as logger:
            engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
            strategy = EarningsPremiumStrategy(ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality, iv_richness_baseline=iv_baseline)
            summary = engine.run(strategy, TRADING_DAYS)
    return summary


def run_v2():
    with mock.patch.object(config, 'EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV', 0.0):
        ds = HistoricalDataSource()
        with TradeLogger(db_path='journal/trades.sqlite3') as logger:
            engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
            strategy = EarningsPremiumV2Strategy(
                ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality,
                iv_richness_baseline=iv_baseline, worst_ratios=worst_ratios,
            )
            summary = engine.run(strategy, TRADING_DAYS)
    return summary, strategy.decision_log


print("=== Running LEGACY (naked strangle, live strategy) ===")
legacy_summary = run_legacy()
print("LEGACY SUMMARY:", json.dumps(legacy_summary))

print("\n=== Running V2 (hierarchical veto cascade + structure choice) ===")
v2_summary, decision_log = run_v2()
print("V2 SUMMARY:", json.dumps(v2_summary))

out_dir = os.path.dirname(__file__)
with open(os.path.join(out_dir, "v2_decision_log.json"), "w") as f:
    json.dump(decision_log, f, default=str)
print(f"\nWrote {len(decision_log)} decision-log entries to v2_decision_log.json")

with TradeLogger(db_path='journal/trades.sqlite3') as logger:
    legacy_trades = logger.get_trades(run_id=legacy_summary["run_id"])
    v2_trades = logger.get_trades(run_id=v2_summary["run_id"])

for name, trades in (("LEGACY", legacy_trades), ("V2", v2_trades)):
    closed = trades[trades["exit_ts"].notna()].copy()
    closed["realized_pnl"] = closed["realized_pnl"].astype(float)
    by_ticker = closed.groupby(["underlying", "structure"])["realized_pnl"].agg(["sum", "min", "count"]).sort_values("min")
    print(f"\n=== {name}: WORST 15 TICKERS ===")
    print(by_ticker.head(15).to_string())
    closed.to_csv(os.path.join(out_dir, f"{name.lower()}_closed_trades.csv"), index=False)

# -- veto funnel summary --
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
