#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

FORWARD-looking earnings-date downloader for live paper trading -- the
counterpart to download_earnings_calendar.py/_quantquote.py, which are both
HISTORICAL-only (needed for scripts/analyze_earnings_ticker_quality.py's
backtest-side ticker rating, but useless for "what reports tonight").

Uses Finnhub's /calendar/earnings endpoint, live-verified 2026-07-27 (see
download_earnings_calendar.py's module docstring) to return real data for
FUTURE date ranges on the free tier -- the exact opposite of what that script
needed then, and exactly what this script needs now. One call with a --from/
--to range and no symbol filter returns every company reporting in that
window, so this does NOT loop per-ticker the way the Alpha Vantage script
must (Finnhub's free-tier rate limit is far more generous than Alpha
Vantage's 25 requests/day) -- one call covers the whole rated ticker list,
no matter how many tickers it grows to.

By default, filters the fetched calendar down to whatever tickers already
have a validated rating in scripts/analyze_earnings_ticker_quality.py's
--summary-csv output (config default: output/earnings_ticker_quality_summary.csv)
-- there is no reason for live paper trading to see a ticker
strategies.earnings_premium.EarningsPremiumStrategy has no track-record-based
win_prob for; an unrated ticker still trades (at config.KELLY_WIN_PROB_FLOOR,
the conservative default), but only tickers this project has already screened
belong in a live forward calendar at all. Pass --no-filter to disable this and
keep every ticker Finnhub returns.

Date-alignment convention (identical to the other two calendar scripts --
see their docstrings): strategies/earnings_premium.py's EarningsCalendarProvider.
get_earnings_tonight(as_of_date) means "confirmed earnings event between
as_of_date's close and the next trading day's open", so the CSV's `date`
column is the ENTRY date, not necessarily Finnhub's own report date:
  - hour "bmo" (before market open) on date D -> entry date is the prior trading day
  - hour "amc" (after market close) on date D -> entry date is D
  - hour "dmh" (during market hours) or missing/unknown -> excluded, same
    reasoning as the other two scripts: this strategy's enter-at-close/
    exit-at-next-open mechanism doesn't cleanly cover an unknown-timing report.

Schema confirmed live-verified 2026-07-29: `hour` really does come back as
""/"bmo"/"amc" (no "dmh" observed, but still treated as unknown-timing if it
ever appears).

IMPORTANT -- hard response cap, live-verified 2026-07-29 (do not raise
--days-ahead casually): this endpoint silently caps out at exactly 1500
entries in `earningsCalendar` per call, REGARDLESS of --from/--to width, with
no total-count or pagination field in the payload to signal truncation.
Worse, which dates survive isn't reliably anchored to `--from` (today) --
--days-ahead=3 correctly returned today's date; --days-ahead=10 hit the cap
and returned a window that had already rolled PAST today, silently dropping
every entry from today through several days out (including a real, confirmed
NVDA entry that --days-ahead=30 had returned moments earlier). A wider window
does not mean "more coverage"; past the cap it means "less reliable coverage
of the dates you actually care about." --days-ahead defaults to 5 here
specifically because it was live-verified clean (889 raw entries, today's
date present, nowhere near the 1500 cap) -- do not raise this default without
re-verifying against a fresh probe first (see the count printed on every run;
if it prints exactly 1500, treat the result as untrustworthy).

Since this script is meant to run once per trading day right before `paper
earnings run` (which itself only ever asks about *tonight's* earnings, not a
multi-week lookahead), a small --days-ahead is also simply the right
operational fit, not just a workaround for the cap.

Setup
------------------------------------------------------------------------------
1. Free key (instant, no approval wait) at https://finnhub.io/register
2. Add it to your .env file (see .env.example): FINNHUB_API_KEY=...
3. pip install requests python-dotenv pandas

Usage
------------------------------------------------------------------------------
    # Next 5 days (default), filtered to already-rated tickers:
    python scripts/download_earnings_calendar_forward.py

    # Explicit (small!) range, no rating filter:
    python scripts/download_earnings_calendar_forward.py --days-ahead 3 --no-filter

Re-run this periodically (e.g. daily, before each `paper earnings run`, via
Task Scheduler/cron) -- unlike the historical scripts, there's no resumable
caching here since one call refreshes the whole window; a company's own
confirmed report date/time can still shift as the real event approaches, so a
stale forward CSV can silently drift from reality if left unrefreshed.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

DEFAULT_OUTPUT = Path("output/earnings_calendar_live.csv")
DEFAULT_QUALITY_CSV = Path("output/earnings_ticker_quality_summary.csv")
BASE_URL = "https://finnhub.io/api/v1/calendar/earnings"
# Live-verified 2026-07-29: the endpoint always returns exactly this many
# entries once a query's true match count exceeds it, with no signal in the
# payload that truncation happened -- see module docstring. Any run that
# hits this exact count cannot be trusted to include today's real entries.
OBSERVED_RESPONSE_CAP = 1500


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def _previous_trading_day(d: date) -> date:
    """Calendar-only approximation (Mon-Fri, no holiday calendar) -- see the
    other two calendar scripts' identical helper for the same rationale."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:  # Sat=5, Sun=6
        prev -= timedelta(days=1)
    return prev


def _today_us_eastern() -> date:
    """
    Deliberately NOT date.today() (this process's OS-local calendar date) --
    identical rationale to alpha_bot_engine.py's _current_us_trading_date():
    live-verified 2026-08-10, this host's local clock (Taipei, UTC+8) sits
    12-13 hours ahead of US Eastern, so date.today() run during the US
    trading session (Taipei's late night / next calendar day) silently
    fetches from tomorrow's date instead of today's -- confirmed live: a run
    at Taipei 00:04 on "Aug 10" fetched a from=2026-08-10 window while
    alpha_bot_engine.py's own _current_us_trading_date() (the value `paper
    earnings run` actually checks get_earnings_tonight against) was still
    2026-08-09, silently dropping that day's entries from the very calendar
    this script exists to feed it.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("America/New_York")).date()


def fetch_forward_calendar(start: date, end: date, api_key: str, retries: int = 3, backoff_seconds: float = 5.0) -> list[dict]:
    """
    Retries transient failures (connection errors, timeouts, and 5xx --
    Finnhub returning a bare 503 has been observed live, 2026-08-31, several
    times in a row roughly 15 minutes apart, matching this project's own
    scheduled-poll cadence) with a short linear backoff before giving up. A
    4xx (bad API key, bad params) is NOT retried -- retrying an error that
    will never succeed just delays the same failure, and the caller's
    `api_key` check above already covers the most common 4xx cause.
    Live-verified 2026-08-31: this project's scheduled wrapper invokes this
    script every ~15 minutes regardless of outcome (see alpha_bot_engine.py's
    --run-time design), so a single unhandled exception here produced an
    identical traceback on every subsequent poll for as long as the upstream
    outage lasted -- pure log noise once the underlying cause is already
    understood, not new information each time.
    """
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                BASE_URL,
                params={"from": start.isoformat(), "to": end.isoformat(), "token": api_key},
                timeout=30,
            )
            if resp.status_code >= 500:
                resp.raise_for_status()  # retry-eligible below
            resp.raise_for_status()  # a 4xx here raises and is NOT caught -- see docstring
            return resp.json().get("earningsCalendar", [])
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status is not None and status < 500:
                raise  # not retry-eligible -- propagate immediately (e.g. bad API key)
            last_exc = exc
        except requests.exceptions.RequestException as exc:  # connection errors, timeouts
            last_exc = exc
        if attempt < retries:
            print(f"Finnhub fetch attempt {attempt}/{retries} failed ({last_exc}) -- retrying in {backoff_seconds:.0f}s...")
            time.sleep(backoff_seconds)
    raise last_exc  # exhausted retries -- let main() decide how to degrade (see its try/except)


def rows_from_calendar(raw_entries: list[dict]) -> list[tuple[date, str]]:
    out = []
    for entry in raw_entries:
        symbol = entry.get("symbol")
        date_str = entry.get("date")
        hour = (entry.get("hour") or "").lower()
        if not symbol or not date_str:
            continue
        try:
            report_date = date.fromisoformat(date_str[:10])
        except ValueError:
            continue
        if hour == "amc":
            entry_date = report_date
        elif hour == "bmo":
            entry_date = _previous_trading_day(report_date)
        else:
            continue  # "dmh" or unknown timing -- see module docstring
        out.append((entry_date, symbol))
    return out


def main(argv: list[str] | None = None) -> int:
    _load_env()
    import os

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--days-ahead", type=int, default=5,
        help="How many days forward to fetch (from today). Keep this SMALL -- see the module "
             "docstring's live-verified 1500-entry response cap, which a wide window can trip "
             "silently and drop near-term dates entirely, not just far-out ones.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--quality-csv", type=Path, default=DEFAULT_QUALITY_CSV,
        help="scripts/analyze_earnings_ticker_quality.py's --summary-csv output; used to filter "
             "the fetched calendar down to already-rated tickers (see --no-filter to disable)",
    )
    parser.add_argument("--no-filter", action="store_true", help="Keep every ticker Finnhub returns, unfiltered")
    args = parser.parse_args(argv)

    api_key = os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        print("FINNHUB_API_KEY not set -- get a free key at https://finnhub.io/register, "
              "then add FINNHUB_API_KEY=... to your .env file (see .env.example).")
        return 1

    start = _today_us_eastern()
    end = start + timedelta(days=args.days_ahead)
    print(f"Fetching Finnhub forward earnings calendar {start} to {end}...")
    try:
        raw = fetch_forward_calendar(start, end, api_key)
    except Exception as exc:
        # Graceful degradation, not a crash: an earnings-date calendar for a
        # ~1-week window doesn't change minute to minute, so whatever
        # --output already holds from the last successful fetch is still a
        # reasonable candidate list -- leave it untouched and exit cleanly
        # rather than let the wrapper's next scheduled poll (~15 min later,
        # see fetch_forward_calendar's docstring) find nothing usable at all.
        # A concise one-line warning here, not a full traceback, is the
        # right amount of noise for an already-diagnosed, retried, still-
        # transient upstream failure -- see that function's own retry logic.
        print(f"WARNING: Finnhub fetch failed after retries ({exc}) -- leaving {args.output} untouched "
              f"(existing calendar, if any, may be stale but is still usable for a ~1-week window).")
        return 0 if args.output.exists() else 1  # no prior calendar at all is a real problem -- surface it
    print(f"{len(raw)} raw entries fetched.")
    if len(raw) >= OBSERVED_RESPONSE_CAP:
        print(
            f"WARNING: response hit the observed {OBSERVED_RESPONSE_CAP}-entry cap -- this result is "
            f"UNTRUSTWORTHY (near-term dates, including today, may have been silently dropped -- see "
            f"module docstring). Re-run with a smaller --days-ahead (currently {args.days_ahead})."
        )

    rows = rows_from_calendar(raw)
    df = pd.DataFrame(sorted(set(rows)), columns=["date", "ticker"])

    if not args.no_filter:
        if not args.quality_csv.exists():
            print(f"--quality-csv {args.quality_csv} not found -- run scripts/analyze_earnings_ticker_quality.py "
                  f"first, or pass --no-filter to skip this filter.")
            return 1
        rated_tickers = set(pd.read_csv(args.quality_csv)["ticker"])
        before = len(df)
        df = df[df["ticker"].isin(rated_tickers)]
        print(f"Filtered to rated tickers ({args.quality_csv}): {before} -> {len(df)} rows.")

    if df.empty:
        print("No usable earnings entries found -- nothing written.")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Written {len(df)} rows ({df['ticker'].nunique()} tickers) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
