"""
Cross of exploratory-floor setting x realistic-execution slippage -- answers
"does the conviction concentration survive realistic friction" (point 9 of
the research plan), NOT "should we deploy floor-off" (explicitly not decided
here; both config values are restored after the run regardless of outcome).

Usage:
    python scratchpad/run_pool_v2_floor_x_slippage.py <floor_pct> <slippage_pct> <db_path>
"""
import sys, json, os
import pandas as pd
sys.path.insert(0, '.')
import config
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

floor_pct = float(sys.argv[1])
slippage_pct = float(sys.argv[2])
db_path = sys.argv[3]

CALENDAR = "output/earnings_calendar_extended_v67.csv"
QUALITY_CSV = "output/earnings_ticker_quality_summary.csv"
POOL_FILE = "scratchpad/pool_full_rated.txt"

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

orig_slippage = config.BACKTEST_SLIPPAGE_PCT
orig_floor = config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV
config.BACKTEST_SLIPPAGE_PCT = slippage_pct
config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV = floor_pct
try:
    if os.path.exists(db_path):
        os.remove(db_path)
    ds = HistoricalDataSource()
    with TradeLogger(db_path=db_path) as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
        strategy = EarningsPremiumV2Strategy(
            ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality,
            iv_richness_baseline=iv_baseline, worst_ratios=worst_ratios,
            surprise_history=load_ticker_surprise_history(), vix_series=load_vix_history(),
        )
        summary = engine.run(strategy, TRADING_DAYS)
    with TradeLogger(db_path=db_path) as logger:
        trades = logger.get_trades(run_id=summary["run_id"])
finally:
    config.BACKTEST_SLIPPAGE_PCT = orig_slippage
    config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV = orig_floor

closed = trades[trades["exit_ts"].notna()].copy()
closed["realized_pnl"] = closed["realized_pnl"].astype(float)
pnl = closed["realized_pnl"]
wins = pnl[pnl > 0].sum()
losses = -pnl[pnl < 0].sum()
pf = wins / losses if losses > 0 else float("inf")
sharpe = pnl.mean() / pnl.std(ddof=1) if len(pnl) > 1 and pnl.std(ddof=1) > 0 else float("nan")
downside = pnl[pnl < 0]
dd_dev = downside.std(ddof=1) if len(downside) > 1 else float("nan")
sortino = pnl.mean() / dd_dev if dd_dev and dd_dev > 0 else float("nan")
result = {
    "floor_pct": floor_pct, "slippage_pct": slippage_pct,
    "n_trades": len(closed), "total_pnl": round(pnl.sum(), 0), "win_rate": round((pnl > 0).mean(), 4),
    "profit_factor": round(pf, 3) if pf != float("inf") else "inf",
    "sharpe_per_trade": round(sharpe, 4), "sortino_per_trade": round(sortino, 4) if sortino == sortino else None,
    "avg_pnl": round(pnl.mean(), 1),
    "max_drawdown": round((pnl.cumsum() - pnl.cumsum().cummax()).min(), 0),
    "run_id": summary["run_id"],
}
print("RESULT:", json.dumps(result))
with open(db_path.replace(".sqlite3", "_result.json"), "w") as f:
    json.dump(result, f, indent=2)
