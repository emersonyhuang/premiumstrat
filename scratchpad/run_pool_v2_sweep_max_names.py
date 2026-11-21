"""
Sweeps config.EARNINGS_MAX_NAMES_PER_NIGHT under the NEW composite_score-
gated _scan_and_enter (2026-08-30 fix). Now that the per-night cap is
applied AFTER veto (picking the top-N by composite_score among candidates
that actually passed), the same numeric cap value behaves differently than
it did under the old pre-fetch win_prob sort -- worth re-tuning, not
assuming 10 is still right. Run from the repo root:

    python scratchpad/run_pool_v2_sweep_max_names.py output/earnings_calendar_extended_v67.csv output/earnings_ticker_quality_summary.csv scratchpad/pool_full_rated.txt
"""
import sys, json, os
import numpy as np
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


def run_v2():
    ds = HistoricalDataSource()
    with TradeLogger(db_path='journal/trades.sqlite3') as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
        strategy = EarningsPremiumV2Strategy(
            ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality,
            iv_richness_baseline=iv_baseline, worst_ratios=worst_ratios,
        )
        summary = engine.run(strategy, TRADING_DAYS)
    return summary


def metrics_for(run_id):
    with TradeLogger(db_path='journal/trades.sqlite3') as logger:
        df = logger.get_trades(run_id=run_id)
    df = df[df["exit_ts"].notna()].copy()
    df["realized_pnl"] = df["realized_pnl"].astype(float)
    pnl = df["realized_pnl"].values
    ret = (df["realized_pnl"] / df["bpr"].astype(float)).replace([np.inf, -np.inf], np.nan).dropna().values
    sharpe = ret.mean() / ret.std(ddof=1) if len(ret) > 1 else float("nan")
    downside = ret[ret < 0]
    sortino = ret.mean() / downside.std(ddof=1) if len(downside) > 1 else float("nan")
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
    equity = 1_000_000 + np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak).min()
    return {
        "n": len(df), "pnl": float(pnl.sum()), "sharpe": float(sharpe), "sortino": float(sortino),
        "pf": float(pf), "win_rate": float((pnl > 0).mean()), "maxDD": float(dd), "worst": float(pnl.min()),
    }


for max_names in (5, 7, 10, 15):
    config.EARNINGS_MAX_NAMES_PER_NIGHT = max_names
    summary = run_v2()
    m = metrics_for(summary["run_id"])
    print(f"MAX_NAMES={max_names:2d}  run_id={summary['run_id']}  n={m['n']:4d}  pnl=${m['pnl']:>10,.0f}  "
          f"sharpe={m['sharpe']:.3f}  sortino={m['sortino']:.3f}  PF={m['pf']:.2f}  win_rate={m['win_rate']:.3f}  "
          f"maxDD=${m['maxDD']:>9,.0f}  worst=${m['worst']:>8,.0f}")
