#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Historical earnings-date downloader using yfinance's Ticker.get_earnings_dates(),
a free alternative to scripts/download_earnings_calendar.py's AlphaVantage source.
Same output CSV shape (`date,ticker`) so the two are drop-in interchangeable /
mergeable -- see strategies/earnings_premium.py's EarningsCalendarProvider
docstring for why this project doesn't hardcode a single paid vendor.

Why this exists alongside the AlphaVantage script rather than replacing it:
AlphaVantage's free tier caps at 25 requests/day (one request = one ticker's
full history), which was the actual bottleneck slowing down ticker-universe
expansion work in this project (2026-08-05/06). yfinance has no comparable
daily cap -- live-verified 2026-08-07, a 28-ticker batch that would have taken
2+ days on AlphaVantage's free tier ran in under a minute here. Kept as a
SEPARATE script (matching this project's existing pattern of one script per
calendar source -- see download_earnings_calendar_forward.py and
download_earnings_calendar_quantquote.py) rather than a flag on the
AlphaVantage script, since the two have almost nothing in common
operationally (no API key, no resumable daily-quota loop, no per-ticker JSON
payload shape).

Before/after-market timing (the part most likely to silently produce a wrong
entry date -- same caveat as download_earnings_calendar.py's module
docstring): yfinance's get_earnings_dates() does NOT expose an explicit
"reportTime" field the way AlphaVantage's EARNINGS endpoint does. Instead,
each event's index Timestamp itself carries a real, ticker-specific
Eastern-time hour -- live-verified 2026-08-07 against KO/JNJ/PG (consistently
6-8 AM ET, i.e. genuinely before-market reporters) vs. MSFT (consistently
4 PM ET, i.e. genuinely after-market) -- so this script infers BMO/AMC from
that hour instead of a separate field:
  - hour < BEFORE_MARKET_HOUR_CUTOFF (9 AM ET, safely before the 9:30 open)
    -> BMO -> entry_date = the PRIOR trading day (enter at that close,
       expecting the report before the next day's open)
  - hour >= AFTER_MARKET_HOUR_CUTOFF (4 PM ET, at/after the close)
    -> AMC -> entry_date = the report date itself (enter at that day's close)
  - anything else (a timestamp landing DURING the trading session, 9 AM-4 PM
    ET) is DROPPED, not guessed -- same "don't silently mislabel timing"
    discipline the AlphaVantage script applies to an unclear reportTime.

Round-trip caching gotcha (live-verified 2026-08-07): naively re-loading a
cached CSV via `pd.read_csv(..., parse_dates=[0])` silently returns the index
as plain strings, not Timestamps, when different rows carry different UTC
offsets (DST changes across a year of quarterly reports) -- `to_datetime`
raises "Mixed timezones detected" unless `utc=True` is passed explicitly, and
naively leaving it in UTC after that would shift every hour by 4-5 and break
the BMO/AMC classification above. `_load_cached` handles both steps: parse
with utc=True, then convert BACK to America/New_York so the local hour is
correct again.

Usage
------------------------------------------------------------------------------
    python scripts/download_earnings_calendar_yfinance.py --tickers AAPL MSFT NVDA ... \
        --start 2020-01-01 --end 2026-07-27 --output output/earnings_calendar_yfinance.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path("output/earnings_raw_yfinance")
DEFAULT_OUTPUT = Path("output/earnings_calendar_yfinance.csv")
SECONDS_BETWEEN_REQUESTS = 1.0  # no formal daily cap like AlphaVantage's, but a light
# delay avoids tripping Yahoo's own anti-scraping throttling on a large ticker batch.
DEFAULT_LIMIT = 40  # quarterly events requested per ticker -- comfortably covers this
# project's 5-year lookback (config.EARNINGS_TICKER_QUALITY window) with room to spare;
# yfinance itself caps how far back some tickers' history actually goes regardless.
BEFORE_MARKET_HOUR_CUTOFF = 9  # ET hour strictly below this -> before-market-open (BMO)
AFTER_MARKET_HOUR_CUTOFF = 16  # ET hour at/above this -> after-market-close (AMC)


def _previous_trading_day(d: date) -> date:
    """Calendar-only Mon-Fri approximation -- kept IDENTICAL to download_earnings_
    calendar.py's helper of the same name so both scripts' output is consistent
    for a ticker that happens to have data in both."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:  # Sat=5, Sun=6
        prev -= timedelta(days=1)
    return prev


def rows_from_earnings_dates_df(ticker: str, df: pd.DataFrame | None, start: date, end: date) -> list[tuple[date, str]]:
    """
    Pure function -- converts a yfinance get_earnings_dates()-shaped DataFrame
    (tz-aware Eastern-time Timestamp index, one row per historical event) into
    (entry_date, ticker) rows using the BMO/AMC-from-timestamp-hour convention
    documented in this module's docstring. Safe to call with df=None or an
    empty DataFrame (returns []) -- callers should treat that as "no data for
    this ticker", not an error.
    """
    if df is None or df.empty:
        return []
    out = []
    for ts in df.index:
        if pd.isna(ts):
            continue
        report_date = ts.date()
        hour = ts.hour
        if hour < BEFORE_MARKET_HOUR_CUTOFF:
            entry_date = _previous_trading_day(report_date)
        elif hour >= AFTER_MARKET_HOUR_CUTOFF:
            entry_date = report_date
        else:
            continue  # during trading hours -- ambiguous, don't guess
        if start <= entry_date <= end:
            out.append((entry_date, ticker))
    return out


def fetch_earnings_dates(ticker: str, limit: int = DEFAULT_LIMIT) -> pd.DataFrame:
    """I/O: hits Yahoo Finance via yfinance. Raises on failure -- caller decides how to handle."""
    import yfinance as yf

    return yf.Ticker(ticker).get_earnings_dates(limit=limit)


def _load_cached(cache_path: Path) -> pd.DataFrame:
    """
    Reverses fetch_and_cache's `df.to_csv(cache_path)` -- see this module's
    docstring for why naive `parse_dates=[0]` silently fails (mixed UTC
    offsets across a year of quarterly reports) and must go through
    `utc=True` before converting back to America/New_York.
    """
    df = pd.read_csv(cache_path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df


def fetch_and_cache(ticker: str, cache_dir: Path, limit: int = DEFAULT_LIMIT) -> pd.DataFrame | None:
    """
    Only writes to cache_dir on a genuinely non-empty result -- an empty or
    failed fetch must NOT be cached as if it were a real "this ticker has no
    earnings history" answer, same lesson learned live-verified 2026-08-06 in
    download_earnings_calendar.py's fetch_and_cache (a rate-limited/errored
    AlphaVantage response written to disk permanently blocked every future
    retry for that ticker). Returns None (not an exception) on empty/failed
    fetch so main()'s loop can just print-and-continue to the next ticker.
    """
    try:
        df = fetch_earnings_dates(ticker, limit=limit)
    except Exception as exc:
        print(f"  {ticker}: fetch failed ({exc}) -- skipping, will retry on next run")
        return None
    if df is None or df.empty:
        print(f"  {ticker}: no earnings-dates data returned by yfinance -- skipping")
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_dir / f"{ticker}.csv")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2020, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 7, 27))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Max quarterly events requested per ticker")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rebuild-csv", action="store_true", help="Skip fetching; just rebuild the CSV from whatever's already cached")
    args = parser.parse_args(argv)

    if not args.rebuild_csv:
        for ticker in args.tickers:
            cache_path = args.cache_dir / f"{ticker}.csv"
            if cache_path.exists():
                continue
            print(f"Fetching {ticker}...")
            fetch_and_cache(ticker, args.cache_dir, limit=args.limit)
            time.sleep(SECONDS_BETWEEN_REQUESTS)

    all_rows: list[tuple[date, str]] = []
    missing = []
    for ticker in args.tickers:
        cache_path = args.cache_dir / f"{ticker}.csv"
        if not cache_path.exists():
            missing.append(ticker)
            continue
        df = _load_cached(cache_path)
        all_rows.extend(rows_from_earnings_dates_df(ticker, df, args.start, args.end))

    if missing:
        print(f"{len(missing)} of {len(args.tickers)} tickers not yet cached (no usable yfinance data): {missing[:10]}"
              f"{'...' if len(missing) > 10 else ''}")

    if not all_rows:
        print("No usable earnings entries found in cached data -- nothing written.")
        return 1

    out_df = pd.DataFrame(sorted(set(all_rows)), columns=["date", "ticker"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Written {len(out_df)} rows ({len(args.tickers) - len(missing)}/{len(args.tickers)} tickers cached) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
