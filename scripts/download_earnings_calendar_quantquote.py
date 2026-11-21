#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Historical earnings-date downloader using QuantQuote's earnings-calendar API
(https://quantquote.com/data/earnings-dates/), tried as a faster alternative to
scripts/download_earnings_calendar.py's Alpha Vantage pull (25 requests/day,
one ticker per request). QuantQuote's endpoint returns a GLOBAL calendar (every
ticker reporting in a date range) per call, live-verified 2026-07-27 against a
real historical range: 26,257 real entries for all of 2024 in one request, EPS
figures matching known real reports (e.g. GOOGL/MSFT 2024-01-30 after_close,
AAPL/AMZN/META 2024-02-01 after_close), plus a populated release_time field
("before_open"/"after_close"/null) -- so unlike Finnhub (verified 2026-07-27 to
be upcoming-only on its free tier despite its docs), this one genuinely serves
historical data for free.

The real constraint here is NOT a request-rate cap -- it's history DEPTH.
QuantQuote's free ("Starter") tier only serves data from (today - 3 years)
onward, live-verified 2026-07-27: a request for 2023-01-01..2023-12-31 got
403'd with "Your Starter plan allows data from 2023-07-27 onwards." Every
other project backtest in this repo uses a 2021-2025 window; this script's
data cannot extend that far back on the free tier, so any analysis built on
its output is necessarily over a shorter, more recent window (2023-07-27
onward) -- state that explicitly in report/backtest labeling, don't silently
mix it with the deeper Alpha Vantage / IBKR history.

Per-call range is also capped at 365 days (live-verified: a >365-day range
gets a 400), so this script chunks automatically.

Setup
------------------------------------------------------------------------------
1. Free key at https://quantquote.com/ (Starter tier, no cost)
2. Add it to your .env file (see .env.example): QUANTQUOTE_API_KEY=...
3. pip install requests python-dotenv pandas

Usage
------------------------------------------------------------------------------
    python scripts/download_earnings_calendar_quantquote.py --tickers AAPL MSFT NVDA ...
    # defaults to the free tier's earliest available start if --start is omitted
    # or falls before it

Date-alignment note (same convention as download_earnings_calendar.py):
strategies/earnings_premium.py's EarningsCalendarProvider.get_earnings_tonight
(as_of_date) means "confirmed earnings event between as_of_date's close and
the next trading day's open" -- i.e. the CSV's `date` column is the day the
strategy should ENTER, not necessarily QuantQuote's own `date` field:
  - release_time "after_close" on date D  -> entry date is D
  - release_time "before_open" on date D  -> entry date is the prior trading day
  - null/missing release_time -- excluded (same reasoning as the Alpha Vantage
    script: this strategy's enter-at-close/exit-at-next-open mechanism doesn't
    cleanly cover an unknown-timing report).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

FREE_TIER_HISTORY_YEARS = 3
MAX_RANGE_DAYS = 365
BASE_URL = "https://api.quantquote.com/v1/earnings_release/calendar"


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def _previous_trading_day(d: date) -> date:
    """Calendar-only approximation (Mon-Fri, no holiday calendar) -- see
    download_earnings_calendar.py's identical helper for the same rationale."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= timedelta(days=1)
    return prev


def fetch_chunk(start: date, end: date, api_key: str) -> list[dict]:
    import requests

    url = f"{BASE_URL}/{start.isoformat()}/{end.isoformat()}"
    resp = requests.get(url, params={"type": "json", "sort": "asc", "api_key": api_key}, timeout=30)
    resp.raise_for_status()
    return resp.json()["data"]["earnings_release_data"]


def fetch_all(start: date, end: date, api_key: str) -> list[dict]:
    rows = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=MAX_RANGE_DAYS - 1), end)
        print(f"Fetching {chunk_start} to {chunk_end}...")
        rows.extend(fetch_chunk(chunk_start, chunk_end, api_key))
        chunk_start = chunk_end + timedelta(days=1)
    return rows


def rows_to_calendar(raw_entries: list[dict], tickers: set[str]) -> list[tuple[date, str]]:
    out = []
    for entry in raw_entries:
        symbol = entry.get("ticker")
        if symbol not in tickers:
            continue
        release_time = entry.get("release_time")
        date_str = entry.get("date")
        if not date_str:
            continue
        report_date = date.fromisoformat(date_str[:10])
        if release_time == "after_close":
            entry_date = report_date
        elif release_time == "before_open":
            entry_date = _previous_trading_day(report_date)
        else:
            continue
        out.append((entry_date, symbol))
    return out


def main(argv: list[str] | None = None) -> int:
    _load_env()
    import os

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=None,
                         help="Defaults to (today - 3 years + 1 day), the free tier's earliest allowed start")
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--output", type=Path, default=Path("output/earnings_calendar_quantquote.csv"))
    args = parser.parse_args(argv)

    api_key = os.environ.get("QUANTQUOTE_API_KEY")
    if not api_key:
        print("QUANTQUOTE_API_KEY not set -- sign up free at https://quantquote.com/, "
              "then add QUANTQUOTE_API_KEY=... to your .env file (see .env.example).")
        return 1

    earliest_allowed = date.today().replace(year=date.today().year - FREE_TIER_HISTORY_YEARS) + timedelta(days=1)
    start = args.start or earliest_allowed
    if start < earliest_allowed:
        print(f"--start {start} is before the free tier's earliest allowed date ({earliest_allowed}) -- "
              f"clamping to {earliest_allowed}. Pass a paid-tier key's window explicitly to override.")
        start = earliest_allowed

    tickers = set(args.tickers)
    raw = fetch_all(start, args.end, api_key)
    print(f"{len(raw)} raw entries fetched across all tickers; filtering to {len(tickers)} requested tickers...")
    rows = rows_to_calendar(raw, tickers)

    if not rows:
        print("No usable earnings entries found for the requested tickers -- nothing written.")
        return 1

    df = pd.DataFrame(sorted(set(rows)), columns=["date", "ticker"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    found_tickers = sorted(df["ticker"].unique())
    missing = sorted(tickers - set(found_tickers))
    print(f"Written {len(df)} rows ({len(found_tickers)}/{len(tickers)} tickers had usable events) to {args.output}")
    if missing:
        print(f"No usable events for: {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
