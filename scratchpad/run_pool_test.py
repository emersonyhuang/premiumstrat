import sys, csv, json, os
from datetime import datetime
from unittest import mock
import pandas as pd
sys.path.insert(0, '.')
import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider, load_ticker_quality_win_probs, load_ticker_iv_richness_baseline

def find_stale_tickers(cache_dir='backtest/_cache/prices', min_last_date='2026-06-01', max_first_date='2025-01-01', max_gap_days=7):
    # max_gap_days tightened 60 -> 7 on 2026-08-28 (matching config.MAX_STALE_
    # LOOKUP_DAYS exactly) after expanding from the curated 87-ticker pool to
    # the full ~2,258-ticker rated universe crashed on JBIO: a mid-series gap
    # of only 16 days -- well under the old 60-day threshold, but well over
    # MAX_STALE_LOOKUP_DAYS -- that the 87-pool run never surfaced because
    # JBIO's unrated (flat KELLY_WIN_PROB_FLOOR) win_prob kept it sorted below
    # EARNINGS_MAX_NAMES_PER_NIGHT's truncation on every crowded night it
    # reported. Once JBIO had a real rating, it ranked high enough to actually
    # reach build_entry_proposal's data fetch for the first time. This is a
    # real, generalizable risk of ticker-universe expansion, not a one-off:
    # more real ratings changes truncation order, which can surface latent
    # data gaps in tickers that were always on the calendar but never
    # actually got evaluated before.
    """Any ticker whose cached price series doesn't reach min_last_date (stale
    END, e.g. ARTNA), doesn't start early enough (thin START coverage, e.g.
    PNFP -- only 140 rows from 2026-01-02), OR has a large GAP in the middle
    of an otherwise-fine-looking range (e.g. INV -- min/max span 2021-2026
    fine, but a real 266-day hole around 2025-02 to 2025-11, live-verified
    2026-08-09) -- auto-discovered instead of a manually maintained list,
    since _scan_and_enter evaluates EVERY ticker reporting earnings that
    night regardless of whether it's in the curated pool, so a single bad
    ticker anywhere in the full calendar can crash a run with
    DataNotFoundError even though it's nothing to do with the pool being
    tested. max_first_date is deliberately looser than the ~2020-01 request
    start -- this only needs to catch tickers whose history is drastically
    short (a whole strategy lookback window's worth missing), not flag
    every legitimately-recent IPO. max_gap_days=60 is deliberately generous
    -- normal daily-data holiday/weekend gaps are a few days at most, so
    anything past 60 is a real hole, not noise."""
    end_cutoff = pd.Timestamp(min_last_date)
    start_cutoff = pd.Timestamp(max_first_date)
    stale = set()
    for f in os.listdir(cache_dir):
        ticker = f.replace('.csv', '')
        df = pd.read_csv(os.path.join(cache_dir, f))
        if df.empty or pd.Timestamp(df['date'].max()) < end_cutoff or pd.Timestamp(df['date'].min()) > start_cutoff:
            stale.add(ticker)
            continue
        dates = pd.to_datetime(df['date']).sort_values()
        if dates.diff().dt.days.max() > max_gap_days:
            stale.add(ticker)
    return stale

def load_calendar(path, gappy):
    cal = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['ticker'] in gappy: continue
            d = datetime.strptime(row['date'][:10], '%Y-%m-%d').date()
            cal.setdefault(d, []).append(row['ticker'])
    return cal

def run_pool(calendar_path, quality_csv_path, pool_tickers, gappy=None):
    gappy = find_stale_tickers() if gappy is None else (gappy | find_stale_tickers())
    cal = load_calendar(calendar_path, gappy)
    tq_all = load_ticker_quality_win_probs(quality_csv_path)
    ticker_quality = {t: v for t, v in tq_all.items() if t in pool_tickers}
    iv_baseline_all = load_ticker_iv_richness_baseline(quality_csv_path)
    iv_baseline = {t: v for t, v in iv_baseline_all.items() if t in ticker_quality}

    with mock.patch.object(config, 'EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV', 0.0):
        ds = HistoricalDataSource()
        with TradeLogger(db_path='journal/trades.sqlite3') as logger:
            engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
            strategy = EarningsPremiumStrategy(ds, StubEarningsCalendarProvider(cal), ticker_quality=ticker_quality, iv_richness_baseline=iv_baseline)
            trading_days = list(pd.bdate_range('2025-01-28', '2026-07-27'))
            summary = engine.run(strategy, trading_days)
    return summary, ticker_quality

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--calendar', required=True)
    p.add_argument('--quality-csv', required=True)
    p.add_argument('--pool', nargs='+', required=True)
    p.add_argument('--gappy', nargs='*', default=[])
    args = p.parse_args()
    summary, tq = run_pool(args.calendar, args.quality_csv, set(args.pool), set(args.gappy))
    print(json.dumps(summary))
    print('pool win_probs:', {t: round(v,4) for t,v in sorted(tq.items(), key=lambda x:-x[1])})
