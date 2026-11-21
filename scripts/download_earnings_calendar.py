#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Standalone historical earnings-date downloader using Alpha Vantage's free
EARNINGS endpoint (https://www.alphavantage.co/documentation/#earnings),
which returns each ticker's FULL quarterly earnings history (reportedDate +
reportTime: "pre-market"/"post-market") in one call per symbol. Writes a
plain `date,ticker` CSV that `alpha_bot_engine.py`'s `--calendar-csv` argument
(both `backtest earnings` and `paper earnings run`) already knows how to read
via `_load_earnings_calendar_csv` -- see strategies/earnings_premium.py's
EarningsCalendarProvider docstring for why this project doesn't hardcode a
paid vendor.

NOT Finnhub: Finnhub's calendar/earnings endpoint was tried first and looked
promising from its docs (archives back to 2003), but live-verified
2026-07-27, its free tier returns real data for FUTURE date ranges and a
silently empty {"earningsCalendar": []} for any PAST range, with or without a
symbol filter and with a valid, working API key -- i.e. free-tier access is
upcoming-only, not a historical archive, contradicting what the docs (and
several third-party summaries of them) imply. Alpha Vantage's EARNINGS
function was verified instead: a per-symbol call against IBM returned 122
real historical quarters going back to the 1990s, each with a populated
reportTime field.

Rate limit (the real constraint here): Alpha Vantage's free tier is 25
requests/day, and one request = one ticker's ENTIRE history (not chunked by
date the way Finnhub or IBKR calls are) -- so with a large ticker list, this
script is designed to be RESUMABLE: it writes one raw JSON file per ticker to
--cache-dir as it goes, skips tickers already cached on a re-run, and stops
once it's made --max-requests calls in this invocation (default 25). Just
re-run the same command once a day (e.g. via Task Scheduler/cron, or by hand)
until every ticker has a cached file, then run --rebuild-csv to produce the
final calendar CSV from whatever's cached so far (safe to do at any point --
it just won't have every ticker yet).

Setup
------------------------------------------------------------------------------
1. Free key, no approval wait, at https://www.alphavantage.co/support/#api-key
2. Add it to your .env file (see .env.example): ALPHAVANTAGE_API_KEY=...
3. pip install requests python-dotenv pandas

Usage
------------------------------------------------------------------------------
    python scripts/download_earnings_calendar.py --tickers AAPL MSFT NVDA ...
    # ...re-run daily until all tickers are cached, then:
    python scripts/download_earnings_calendar.py --tickers AAPL MSFT NVDA ... --rebuild-csv

Date-alignment note (the part most likely to silently produce wrong entries):
strategies/earnings_premium.py's EarningsCalendarProvider.get_earnings_tonight
(as_of_date) means "confirmed earnings event between as_of_date's close and
the next trading day's open" -- i.e. the CSV's `date` column is the day the
strategy should ENTER, not necessarily reportedDate:
  - reportTime "post-market" on date D  -> entry date is D (enter at D's
    close, expecting the report that evening)
  - reportTime "pre-market" on date D   -> entry date is the prior trading
    day (enter at that day's close, expecting the report before D's open)
  - anything else (missing/"" reportTime) -- excluded: this strategy's
    enter-at-close/exit-at-next-open mechanism doesn't cleanly cover an
    unknown-timing report; spot-check a few known real earnings dates in the
    output CSV before trusting it for a backtest regardless.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path("output/earnings_raw")
DEFAULT_OUTPUT = Path("output/earnings_calendar.csv")
SECONDS_BETWEEN_REQUESTS = 15.0  # 5 req/min ceiling on the free tier -- stay well under it


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def _previous_trading_day(d: date) -> date:
    """Calendar-only approximation (Mon-Fri, no holiday calendar) -- fine for
    shifting a pre-market report back one session; a real US market holiday
    landing exactly on this boundary is rare enough to spot-check manually
    rather than pull in a full holiday calendar dependency for this one shift."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:  # Sat=5, Sun=6
        prev -= timedelta(days=1)
    return prev


class RateLimitedError(Exception):
    """Raised when AlphaVantage returns its daily-quota 'Information' response
    instead of real data -- see fetch_and_cache's docstring for why this must
    NOT be cached to disk like a real payload."""


def fetch_and_cache(ticker: str, cache_dir: Path, api_key: str) -> dict:
    """
    Live-verified 2026-08-06: AlphaVantage's free tier returns HTTP 200 (not
    an error status) for BOTH a real payload AND a "you've hit your daily
    quota" response (`{"Information": "...25 requests per day..."}`) -- and,
    separately, an `{"Error Message": "Invalid API call..."}` for some
    symbols even before quota is hit (live-verified: transient/symbol-
    specific, not reproducible on a direct re-check of the same ticker once
    off quota). The ORIGINAL version of this function wrote ANY JSON response
    straight to `{ticker}.json` unconditionally -- main()'s resumability
    logic (skip any ticker whose cache file already exists) then treated a
    rate-limited or errored response as if it were a successfully fetched,
    empty-history ticker FOREVER, silently blocking every future retry. This
    is exactly what happened to a real 28-ticker candidate batch on
    2026-08-06: every single one got poisoned with a rate-limit stub after
    the account's daily quota was already exhausted from an earlier same-day
    run, and none of them would have ever been retried without this fix.
    Only a payload containing `quarterlyEarnings` (even an empty list, which
    is a REAL "this ticker has no earnings history AlphaVantage knows about"
    answer) is now written to cache; anything else raises RateLimitedError
    (bare 'Information'/'Error Message' responses) so main() can stop the
    whole run immediately rather than burn through the rest of the ticker
    list minting more poisoned stubs.
    """
    import requests

    resp = requests.get(
        "https://www.alphavantage.co/query",
        params={"function": "EARNINGS", "symbol": ticker, "apikey": api_key},
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "quarterlyEarnings" not in payload:
        raise RateLimitedError(f"{ticker}: {payload}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{ticker}.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def rows_from_payload(ticker: str, payload: dict, start: date, end: date) -> list[tuple[date, str]]:
    out = []
    for q in payload.get("quarterlyEarnings", []):
        report_date_str = q.get("reportedDate")
        report_time = (q.get("reportTime") or "").lower()
        if not report_date_str:
            continue
        try:
            report_date = date.fromisoformat(report_date_str)
        except ValueError:
            continue
        if report_time == "post-market":
            entry_date = report_date
        elif report_time == "pre-market":
            entry_date = _previous_trading_day(report_date)
        else:
            continue  # unknown timing -- see module docstring
        if start <= entry_date <= end:
            out.append((entry_date, ticker))
    return out


def main(argv: list[str] | None = None) -> int:
    _load_env()
    import os

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 30))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-requests", type=int, default=25, help="Free-tier daily cap -- don't raise without a paid key")
    parser.add_argument("--rebuild-csv", action="store_true", help="Skip fetching; just rebuild the CSV from whatever's already cached")
    args = parser.parse_args(argv)

    api_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not args.rebuild_csv and not api_key:
        print("ALPHAVANTAGE_API_KEY not set -- get a free key at "
              "https://www.alphavantage.co/support/#api-key, then add "
              "ALPHAVANTAGE_API_KEY=... to your .env file (see .env.example).")
        return 1

    if not args.rebuild_csv:
        requests_made = 0
        for ticker in args.tickers:
            cache_path = args.cache_dir / f"{ticker}.json"
            if cache_path.exists():
                continue
            if requests_made >= args.max_requests:
                print(f"Hit --max-requests={args.max_requests} for today -- re-run this same command "
                      f"tomorrow to continue ({sum(1 for t in args.tickers if not (args.cache_dir / f'{t}.json').exists())} tickers left).")
                break
            print(f"Fetching {ticker}...")
            try:
                fetch_and_cache(ticker, args.cache_dir, api_key)
            except RateLimitedError as exc:
                # Stop the WHOLE run here rather than keep looping through the
                # rest of args.tickers -- once AlphaVantage starts returning
                # its daily-quota response, every subsequent call this run
                # will too (see fetch_and_cache's docstring for the real
                # incident this prevents: a previous version of this script
                # kept looping and cached every remaining ticker as a
                # poisoned rate-limit stub instead of stopping here).
                print(f"Rate-limited ({exc}) -- stopping for today. Re-run this same command tomorrow "
                      f"to continue ({sum(1 for t in args.tickers if not (args.cache_dir / f'{t}.json').exists())} tickers left).")
                break
            requests_made += 1
            time.sleep(SECONDS_BETWEEN_REQUESTS)

    all_rows: list[tuple[date, str]] = []
    missing = []
    for ticker in args.tickers:
        cache_path = args.cache_dir / f"{ticker}.json"
        if not cache_path.exists():
            missing.append(ticker)
            continue
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        all_rows.extend(rows_from_payload(ticker, payload, args.start, args.end))

    if missing:
        print(f"{len(missing)} of {len(args.tickers)} tickers not yet cached: {missing[:10]}"
              f"{'...' if len(missing) > 10 else ''}")

    if not all_rows:
        print("No usable earnings entries found in cached data -- nothing written.")
        return 1

    df = pd.DataFrame(sorted(set(all_rows)), columns=["date", "ticker"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Written {len(df)} rows ({len(args.tickers) - len(missing)}/{len(args.tickers)} tickers cached) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
