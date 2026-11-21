#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Pulls real historical EOD options chain data from the free, community-shared
DoltHub database `post-no-preference/options` (https://www.dolthub.com/
repositories/post-no-preference/options) via its public SQL-over-HTTP API, and
caches it in this project's own chain format (backtest/_cache/dolthub_chains/
{ticker}.csv). Live-verified 2026-08-27: real EOD chains (strikes, bid/ask,
IV, full Greeks) for a broad, evolving universe of US equities -- unlike this
project's other chain source (backtest/data_loader.py's MODELED chain), these
are REAL market quotes, not Black-Scholes synthetics with no smile.

Fetches EXACT-DATE queries only (`date = 'YYYY-MM-DD'`), one ticker+date per
request -- live-verified 2026-08-27: an equality match on a single date is
fast and reliable, but a `date >= X AND date <= Y` range query over even a
5-day window regularly timed out ("context deadline exceeded") on DoltHub's
public query endpoint, and a full-table aggregate (COUNT/GROUP BY across
symbols) always does. This script therefore takes an explicit list of dates
to fetch per ticker (by default: derived from an earnings-calendar CSV's
entry date + the next trading day's exit date, since that's the ONLY chain
data this project's earnings strategies actually need -- not a blind daily
pull) rather than a date range.

CAVEATS, confirmed by direct testing, not assumed from the project's docs/blog:
  - Coverage is per-ticker, not universal -- e.g. AROW and SCCO (two of this
    project's 87-ticker pool) came back EMPTY on one test date but WERE
    covered on another -- coverage/history depth varies by ticker and this
    must be checked per (ticker, date), not assumed from one sample. This
    script always writes a ticker's cache file (even if empty) so "checked,
    not covered on any requested date" is distinguishable from "never checked."
  - Schema has NO open_interest or volume columns -- only bid/ask/IV/Greeks.
    Anything reading this cache that gates on liquidity via open_interest/
    volume (see strategies/earnings_premium.py's build_entry_proposal, which
    treats a None open_interest on a non-MODELED source as an automatic
    rejection) needs an explicit decision about how to treat that absence
    before this data can drive real entries -- NOT silently patched here.

Usage:
    python scripts/download_dolthub_options.py --calendar-csv output/earnings_calendar_extended_v67.csv --tickers SBUX AROW SCCO
    python scripts/download_dolthub_options.py --calendar-csv output/earnings_calendar_extended_v67.csv --tickers-file pool_87.txt
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

API_BASE = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options"
CACHE_DIR = Path("backtest/_cache/dolthub_chains")
CHAIN_COLUMNS = ["code", "strike", "call_put", "bid", "ask", "mid", "last", "iv", "delta", "gamma", "theta", "vega", "open_interest", "volume", "dte", "source"]


def next_business_day(d: "datetime.date") -> "datetime.date":
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def dates_from_calendar(calendar_csv: str, tickers: set[str]) -> dict[str, list[str]]:
    """entry date + next business day (exit date) for each ticker's earnings events, deduped and sorted."""
    df = pd.read_csv(calendar_csv)
    df = df[df["ticker"].isin(tickers)]
    out: dict[str, set[str]] = {t: set() for t in tickers}
    for _, row in df.iterrows():
        entry = datetime.strptime(str(row["date"])[:10], "%Y-%m-%d").date()
        out[row["ticker"]].add(entry.isoformat())
        out[row["ticker"]].add(next_business_day(entry).isoformat())
    return {t: sorted(d) for t, d in out.items()}


def fetch_chain_for_ticker_date(ticker: str, date_str: str, timeout: int = 30, max_retries: int = 3) -> pd.DataFrame:
    """
    I/O: hits DoltHub's public SQL API with an EXACT date-equality filter --
    see this module's docstring for why (range/aggregate queries time out,
    exact-date lookups don't). Returns an empty DataFrame (not an exception)
    if this ticker+date combination has zero rows -- a legitimate "not
    covered on this date" answer, not a failure. Raises after exhausting
    retries on a genuine HTTP/query error (timeouts included).
    """
    query = f"SELECT * FROM option_chain WHERE act_symbol='{ticker}' AND date='{date_str}';"
    url = f"{API_BASE}?q={urllib.parse.quote(query)}"
    last_exc = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("query_execution_status") != "Success":
                raise RuntimeError(payload.get("query_execution_message"))
            return pd.DataFrame(payload.get("rows", []))
        except (requests.RequestException, RuntimeError) as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{ticker}@{date_str} failed after {max_retries} attempts: {last_exc}")


def to_project_chain_format(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Maps DoltHub's option_chain schema (date, act_symbol, expiration, strike,
    call_put, bid, ask, vol, delta, gamma, theta, vega, rho) onto this
    project's CHAIN_COLUMNS (gateway/chain_parser.py) as closely as the
    source data allows. `open_interest`/`volume` are NOT in DoltHub's schema
    -- left as None here, deliberately, rather than fabricated as 0 (0 would
    falsely imply "confirmed no interest" instead of "unknown"). `last` is
    similarly unavailable -- set to the mid price as the least-wrong proxy.
    `call_put` is uppercased to match this project's "CALL"/"PUT" convention
    (DoltHub uses "Call"/"Put").
    """
    if raw.empty:
        return pd.DataFrame(columns=["date"] + CHAIN_COLUMNS)
    df = raw.copy()
    for col in ("strike", "bid", "ask", "vol", "delta", "gamma", "theta", "vega"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["call_put"] = df["call_put"].str.upper()
    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    df["last"] = df["mid"]
    df["iv"] = df["vol"]
    df["open_interest"] = None
    df["volume"] = None
    df["dte"] = (pd.to_datetime(df["expiration"]) - pd.to_datetime(df["date"])).dt.days
    df["code"] = df["act_symbol"] + "-" + df["expiration"] + "-" + df["call_put"].str[0] + df["strike"].astype(str)
    df["source"] = "DOLTHUB_HISTORICAL"
    return df[["date"] + CHAIN_COLUMNS]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--calendar-csv", required=True, help="ticker,date CSV (this project's standard earnings-calendar format).")
    p.add_argument("--tickers", nargs="*", default=[])
    p.add_argument("--tickers-file", default=None, help="Path to a whitespace-separated ticker list file.")
    p.add_argument("--out-dir", default=str(CACHE_DIR))
    p.add_argument("--sleep-between-requests", type=float, default=0.3)
    args = p.parse_args()

    tickers = set(args.tickers)
    if args.tickers_file:
        tickers |= set(Path(args.tickers_file).read_text().split())
    if not tickers:
        print("No tickers given -- pass --tickers or --tickers-file.", file=sys.stderr)
        return 1

    ticker_dates = dates_from_calendar(args.calendar_csv, tickers)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    covered, empty, failed = [], [], []
    for i, ticker in enumerate(sorted(tickers), 1):
        dates = ticker_dates.get(ticker, [])
        if not dates:
            print(f"[{i}/{len(tickers)}] {ticker}: no calendar dates found -- skipping.")
            continue
        frames = []
        ticker_failed = False
        for date_str in dates:
            try:
                raw = fetch_chain_for_ticker_date(ticker, date_str)
                if not raw.empty:
                    frames.append(raw)
            except RuntimeError as exc:
                print(f"    {ticker}@{date_str}: FAILED -- {exc}", file=sys.stderr)
                ticker_failed = True
            time.sleep(args.sleep_between_requests)
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        formatted = to_project_chain_format(combined)
        formatted.to_csv(out_dir / f"{ticker}.csv", index=False)
        if ticker_failed:
            failed.append(ticker)
        if formatted.empty:
            print(f"[{i}/{len(tickers)}] {ticker}: 0 rows across {len(dates)} requested dates (not covered)")
            empty.append(ticker)
        else:
            n_dates = formatted["date"].nunique()
            print(f"[{i}/{len(tickers)}] {ticker}: {len(formatted)} rows, {n_dates}/{len(dates)} requested dates covered")
            covered.append(ticker)

    print(f"\nDone. Covered: {len(covered)}, empty/not-covered: {len(empty)}, had failures: {len(failed)}")
    if empty:
        print("Not covered:", " ".join(empty))
    if failed:
        print("Had failures (retry these):", " ".join(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
