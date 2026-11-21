"""
Re-runs the exact full-universe V2 backtest with size_earnings_entry
instrumented to print the REAL portfolio_open_bpr/ticker_open_bpr/win_prob
it's called with for a target set of tickers -- settles whether "could not
size" is really about capital competition from other open positions, or
purely about the wing-economics/Kelly-edge math in isolation (already ruled
out for TSN specifically via a clean-slate reconstruction).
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
from risk import position_sizing

import importlib.util
spec = importlib.util.spec_from_file_location("run_pool_test", os.path.join(os.path.dirname(__file__), "run_pool_test.py"))
rpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpt)

TARGETS = {"TSN": "2025-01-31", "POWI": "2025-02-06", "EPC": "2025-02-07"}

with open('scratchpad/pool_full_rated.txt') as f:
    pool = set(f.read().split())

gappy = rpt.find_stale_tickers()
cal = rpt.load_calendar('output/earnings_calendar_extended_v67.csv', gappy)
tq_all = load_ticker_quality_win_probs('output/earnings_ticker_quality_summary.csv')
ticker_quality = {t: v for t, v in tq_all.items() if t in pool}
iv_baseline_all = load_ticker_iv_richness_baseline('output/earnings_ticker_quality_summary.csv')
iv_baseline = {t: v for t, v in iv_baseline_all.items() if t in ticker_quality}
worst_ratios_all = load_ticker_worst_ratios('output/earnings_ticker_quality_summary.csv')
worst_ratios = {t: v for t, v in worst_ratios_all.items() if t in ticker_quality}

TRADING_DAYS = list(pd.bdate_range('2025-01-28', '2026-07-27'))

real_size_earnings_entry = position_sizing.size_earnings_entry

def instrumented(*, nav, portfolio_open_bpr, ticker_open_bpr, win_prob, is_iron_condor=False, **kwargs):
    result = real_size_earnings_entry(nav=nav, portfolio_open_bpr=portfolio_open_bpr, ticker_open_bpr=ticker_open_bpr, win_prob=win_prob, is_iron_condor=is_iron_condor, **kwargs)
    return result

with mock.patch.object(config, 'EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV', 0.0) if False else mock.patch.object(config, '_dummy_never', 0, create=True):
    pass

ds = HistoricalDataSource()

# Patch size_earnings_entry to log for our target tickers specifically --
# need access to `ticker`, which isn't passed to size_earnings_entry itself,
# so instead we patch EarningsPremiumStrategy.enter_position at the call site.
from strategies import earnings_premium as ep_mod
real_enter_position = ep_mod.EarningsPremiumStrategy.enter_position

def patched_enter_position(self, engine, ticker, as_of_date, expiration, mode):
    from strategies.earnings_premium import _to_date
    d = _to_date(as_of_date).isoformat()
    if ticker in TARGETS and TARGETS[ticker] == d:
        print(f"\n=== {ticker} {d} REAL engine state at call time ===")
        print(f"engine.net_liq: {engine.net_liq:,.2f}")
        print(f"engine.portfolio_open_bpr: {engine.portfolio_open_bpr:,.2f}")
        print(f"engine.bpr_by_ticker.get({ticker}): {engine.bpr_by_ticker.get(ticker, 0.0):,.2f}")
        print(f"self.cumulative_trade_count: {self.cumulative_trade_count}")
    result = real_enter_position(self, engine, ticker, as_of_date, expiration, mode)
    if ticker in TARGETS and TARGETS[ticker] == d:
        print(f"enter_position result: trade_id={result}")
    return result

ep_mod.EarningsPremiumStrategy.enter_position = patched_enter_position

try:
    with TradeLogger(db_path='journal/trades.sqlite3') as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
        strategy = EarningsPremiumV2Strategy(
            ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality,
            iv_richness_baseline=iv_baseline, worst_ratios=worst_ratios,
        )
        with mock.patch.object(config, 'EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV', config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV):
            summary = engine.run(strategy, TRADING_DAYS[:20])  # only need the first few weeks to cover our targets
finally:
    ep_mod.EarningsPremiumStrategy.enter_position = real_enter_position

print("\nDone (partial run, just enough to cover the target dates).")
