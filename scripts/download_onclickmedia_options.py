#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Pulls real historical options data from onclickmedia.com's REST API and caches
it in this project's own chain format (backtest/_cache/onclickmedia_chains/
{ticker}.csv), mirroring scripts/download_dolthub_options.py's structure and
conventions exactly so the two caches are interchangeable inputs to the same
downstream loader.

Live-verified 2026-09-03: schema includes REAL open_interest/volume/bid_size/
ask_size (DoltHub's schema has none of these at all -- a structural gap, not a
coverage one). Cross-validated directly against DoltHub on 28 overlapping
strike/side quotes: 78.6% matched exactly on both bid and ask, 92.9% on ask
alone -- two independent real sources agreeing this closely is strong evidence
this is genuine market data, not synthetic. Paid ("Curated", $15/mo) tier
confirmed live: unlocks the full strike chain (no 16-strike free-tier cap) and
removes the burst rate-limit that blocked free-tier bulk pulls (20/20 rapid
requests succeeded with zero delay, vs. free tier blocking for 15-90 min after
~20-30 requests). Per onclickmedia's own pricing page, the Curated tier's
"limited to a curated list of tickers" restriction only applies to dates
BEFORE 2025-01-01 -- this project's entire canonical backtest window
(2025-01-28 to 2026-07-27) sits after that cutoff, so full-universe coverage
is expected for every trade tested here, not just curated names.

One EOD snapshot per (ticker, date) covers ALL strikes/expirations/sides in a
single request (confirmed: omitting `type` and `strike` params returns the
full two-sided chain) -- far more efficient than the one-request-per-side
pattern used during manual verification.

Requires an ONCLICKMEDIA_API_KEY environment variable (never hardcode a real
key in this file or any committed script).

Usage:
    export ONCLICKMEDIA_API_KEY=...   # (or set in the calling shell)
    python scripts/download_onclickmedia_options.py --manifest scratchpad/trade_manifest_732_postfix.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

API_BASE = "https://api.onclickmedia.com/options/"
CACHE_DIR = Path("backtest/_cache/onclickmedia_chains")
# Superset of this project's CHAIN_COLUMNS (gateway/chain_parser.py) plus the
# real size/depth fields DoltHub's schema structurally lacks -- kept as extra
# columns rather than dropped, since they're this source's main added value.
CHAIN_COLUMNS = [
    "code", "strike", "call_put", "bid", "ask", "mid", "last", "iv", "delta", "gamma",
    "theta", "vega", "open_interest", "volume", "dte", "source",
    "bid_size", "ask_size", "rho",
]


def fetch_chain_for_ticker_date(ticker: str, date_str: str, api_key: str, timeout: int = 45, max_retries: int = 3) -> list[dict]:
    """
    I/O: hits onclickmedia's REST API for a ticker+date snapshot covering ALL
    strikes/expirations/sides in one request. For a heavily-optionable name
    (AAPL: 2,330 contracts across 20 expirations on one date, live-verified
    2026-09-03) the response can run 1.8MB+ -- 45s default timeout gives
    headroom the 20s original default didn't (that shorter timeout caused a
    real, reproducible failure on AAPL specifically, not a fluke). Returns []
    (not an exception) for
    a genuine "no data" answer (an {"error": ...} response body, e.g. "date
    does not exist" or "expiration not found") -- distinguishing a real
    negative from a transient failure. Raises after exhausting retries on an
    actual HTTP/connection error.
    """
    params = {"ticker": ticker, "date": date_str, "data": "all", "output": "json-v1", "apikey": api_key}
    last_exc = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(API_BASE, params=params, timeout=timeout)
            resp.raise_for_status()
            # NOT resp.json() -- live-verified 2026-09-03: for a large gzip-
            # compressed response with no explicit charset in Content-Type
            # (this API never sends one), requests' encoding auto-detection
            # occasionally mis-decodes resp.content in a way that corrupts the
            # JSON at a specific byte offset ("Expecting value" errors),
            # reproducible on AAPL's 1.8MB/2,330-contract response. json.loads
            # on resp.text (which uses a more robust decode path) parsed the
            # identical response correctly every time in side-by-side testing.
            payload = json.loads(resp.text)
            if isinstance(payload, dict) and "error" in payload:
                return []  # a real, informative negative -- not a failure
            if isinstance(payload, list):
                return [r for r in payload if "strike" in r]  # drop the leading {"warning": ...} row if present
            return []
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{ticker}@{date_str} failed after {max_retries} attempts: {last_exc}")


def to_project_chain_format(records: list[dict], quote_date: str) -> pd.DataFrame:
    """Maps onclickmedia's per-contract dict shape onto this project's CHAIN_COLUMNS (+ extras)."""
    if not records:
        return pd.DataFrame(columns=["date"] + CHAIN_COLUMNS)
    rows = []
    for r in records:
        greeks = r.get("greeks", {}) or {}
        exp = r.get("expiration")
        try:
            dte = (datetime.strptime(exp, "%Y-%m-%d").date() - datetime.strptime(quote_date, "%Y-%m-%d").date()).days
        except Exception:
            dte = None
        call_put = str(r.get("type", "")).upper()
        strike = r.get("strike")
        rows.append({
            "date": quote_date,
            "code": r.get("contract_id"),
            "strike": strike,
            "call_put": call_put,
            "bid": r.get("bid"),
            "ask": r.get("ask"),
            "mid": r.get("mark"),
            "last": r.get("last"),
            "iv": greeks.get("implied_volatility"),
            "delta": greeks.get("delta"),
            "gamma": greeks.get("gamma"),
            "theta": greeks.get("theta"),
            "vega": greeks.get("vega"),
            "open_interest": r.get("open_interest"),
            "volume": r.get("volume"),
            "dte": dte,
            "source": "ONCLICKMEDIA_HISTORICAL",
            "bid_size": r.get("bid_size"),
            "ask_size": r.get("ask_size"),
            "rho": greeks.get("rho"),
        })
    return pd.DataFrame(rows, columns=["date"] + CHAIN_COLUMNS)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="scratchpad/trade_manifest_732_postfix.json")
    p.add_argument("--out-dir", default=str(CACHE_DIR))
    p.add_argument("--sleep-between-requests", type=float, default=0.15)
    p.add_argument("--progress-every", type=int, default=20)
    p.add_argument("--limit-tickers", type=int, default=None, help="Cap on distinct tickers (bounded test run).")
    args = p.parse_args()

    api_key = os.environ.get("ONCLICKMEDIA_API_KEY")
    if not api_key:
        print("ONCLICKMEDIA_API_KEY not set in the environment -- refusing to run without it.", file=sys.stderr)
        return 1

    manifest = json.load(open(args.manifest))
    ticker_dates: dict[str, set[str]] = {}
    for m in manifest:
        t = m.get("ticker")
        if not t or not isinstance(t, str):
            continue
        entry = m.get("earnings_date")
        exit_ = m.get("exit_ts")
        for d in (entry, str(exit_)[:10] if exit_ else None):
            if d and isinstance(d, str):
                ticker_dates.setdefault(t, set()).add(d[:10])

    tickers = sorted(ticker_dates.keys())
    if args.limit_tickers:
        tickers = tickers[: args.limit_tickers]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Targeting {len(tickers)} tickers, {sum(len(ticker_dates[t]) for t in tickers)} total (ticker,date) requests (pre-resume-filter).")

    total_requests = 0
    total_new_rows = 0
    covered, empty, failed = [], [], []

    for i, ticker in enumerate(tickers, 1):
        fp = out_dir / f"{ticker}.csv"
        existing = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=["date"] + CHAIN_COLUMNS)
        existing_dates = set(existing["date"].astype(str)) if not existing.empty else set()

        wanted_dates = sorted(ticker_dates[ticker])
        to_fetch = [d for d in wanted_dates if d not in existing_dates] if not existing.empty else wanted_dates

        new_frames = []
        ticker_failed = False
        for date_str in to_fetch:
            total_requests += 1
            try:
                records = fetch_chain_for_ticker_date(ticker, date_str, api_key)
                if records:
                    new_frames.append(to_project_chain_format(records, date_str))
            except RuntimeError as exc:
                print(f"    {ticker}@{date_str}: FAILED -- {exc}", file=sys.stderr)
                ticker_failed = True
            time.sleep(args.sleep_between_requests)

        if new_frames:
            new_formatted = pd.concat(new_frames, ignore_index=True)
            combined = pd.concat([existing, new_formatted], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "code"], keep="last")
            combined.to_csv(fp, index=False)
            total_new_rows += len(new_formatted)
            covered.append(ticker)
        elif not fp.exists():
            pd.DataFrame(columns=["date"] + CHAIN_COLUMNS).to_csv(fp, index=False)
            empty.append(ticker)
        if ticker_failed:
            failed.append(ticker)

        if i % args.progress_every == 0 or i == len(tickers):
            print(f"[{i}/{len(tickers)}] {ticker}: {total_requests} requests so far, "
                  f"{total_new_rows} new rows, {len(covered)} tickers gained real coverage")

    print(f"\nDone. Requests: {total_requests}  New rows: {total_new_rows}  "
          f"Tickers with new real coverage: {len(covered)}  Tickers 0-covered: {len(empty)}  Failures: {len(failed)}")
    if failed:
        print("Had failures (resumable, re-run to retry):", " ".join(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
