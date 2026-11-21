"""
Realistic-execution-friction sensitivity sweep for the canonical full-universe
real-floor V2 backtest. Re-runs the SAME canonical run (see
scratchpad/run_pool_v2_full_universe_realfloor.py) at different
config.BACKTEST_SLIPPAGE_PCT values -- an existing, already-validated sweep
pattern (same shape as cmd_sweep_kelly/cmd_sweep_vrp_spread in
alpha_bot_engine.py), NOT a new mechanism and NOT a change to any strategy
file. Restores config.BACKTEST_SLIPPAGE_PCT afterward regardless of outcome.

The slippage_pct values swept here are chosen as HALF the real historical
near-ATM bid/ask spread-pct-of-mid percentiles measured directly from
backtest/_cache/dolthub_chains/*.csv (87 tickers, real DOLTHUB_HISTORICAL
quotes) -- see scratchpad/dolthub_spread_stats.py. simulate_fill's slippage_pct
is a ONE-SIDED haircut off mid (e.g. "sell 2% below mid"), so a full
far-touch cross (pay ask when buying, receive bid when selling) corresponds
to slippage_pct == half_spread_pct == spread_pct_of_mid / 2. Sweep points:
  0.02  -- current backtest default (kept as the reference point)
  0.065 -- half of the 25th-pct near-ATM (any DTE) real spread (13%/2)
  0.15  -- half of the median near-ATM (any DTE) real spread (30%/2)
  0.38  -- half of the median near-ATM SHORT-DTE (<=3, matches this
           strategy's actual 1-DTE straddle) real spread (77%/2) -- the
           single most instrument-matched point in this sweep.

Usage:
    python scratchpad/run_pool_v2_slippage_sweep.py <slippage_pct> <db_path>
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

slippage_pct = float(sys.argv[1])
db_path = sys.argv[2]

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
config.BACKTEST_SLIPPAGE_PCT = slippage_pct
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

closed = trades[trades["exit_ts"].notna()].copy()
closed["realized_pnl"] = closed["realized_pnl"].astype(float)
pnl = closed["realized_pnl"]
wins = pnl[pnl > 0].sum()
losses = -pnl[pnl < 0].sum()
pf = wins / losses if losses > 0 else float("inf")
sharpe = pnl.mean() / pnl.std(ddof=1) if len(pnl) > 1 and pnl.std(ddof=1) > 0 else float("nan")
result = {
    "slippage_pct": slippage_pct,
    "n_trades": len(closed),
    "total_pnl": round(pnl.sum(), 0),
    "win_rate": round((pnl > 0).mean(), 4),
    "profit_factor": round(pf, 3) if pf != float("inf") else "inf",
    "sharpe_per_trade": round(sharpe, 4),
    "avg_pnl": round(pnl.mean(), 1),
    "max_drawdown": round((pnl.cumsum() - pnl.cumsum().cummax()).min(), 0),
    "run_id": summary["run_id"],
}
print("RESULT:", json.dumps(result))
with open(db_path.replace(".sqlite3", "_result.json"), "w") as f:
    json.dump(result, f, indent=2)
