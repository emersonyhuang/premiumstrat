#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Pulls a REAL, free industry classification (SEC SIC code) for every ticker in
a calendar CSV, to replace the free-but-noisy return-correlation peer proxy
scripts/add_peer_spillover_features.py used first (see MEMORY earnings_
premium_cross_sectional_model_no_win.md's 2026-08-28 follow-up: that proxy's
weak/empty cold-start coverage was suspected to come from correlation picking
up market-beta/size co-movement rather than genuine industry membership).

Live-verified 2026-08-28:
  - https://www.sec.gov/files/company_tickers.json is a single free, no-auth
    bulk ticker->CIK file (10,391 entries) -- SEC's own bulk index, not a
    paid vendor.
  - https://data.sec.gov/submissions/CIK{10-digit}.json (also free, no auth)
    returns `sic`/`sicDescription` per company -- a real, if coarse (SIC, not
    GICS) and single-classification (a diversified conglomerate gets one
    code), industry code.
  - Coverage against this project's actual 2,380-ticker universe: 2,373/2,380
    (99.7%) found in the bulk ticker map. The 7 misses (EA, EQR, BRK.B, BF.B,
    FRBA, SKYT, TOWN) appear to be genuine absences from SEC's bulk file
    under that exact ticker string, not a rate-limit/parsing bug -- spot-
    checked directly, not assumed.

SEC's fair-access policy (https://www.sec.gov/os/webmaster-faq#developers)
asks for a descriptive User-Agent and a reasonable rate (they cite up to ~10
req/sec) -- this script sends both (--user-agent required, default sleep
0.11s/request keeps this well under that).

Usage:
    python scripts/download_sec_sic_mapping.py --calendar-csv output/earnings_calendar_extended_v67.csv \
        --user-agent "yourname yourname@example.com" --out-csv output/ticker_sic_mapping.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calendar-csv", default="output/earnings_calendar_extended_v67.csv")
    parser.add_argument("--out-csv", default="output/ticker_sic_mapping.csv")
    parser.add_argument("--user-agent", required=True, help='Descriptive contact string, e.g. "yourname you@example.com" -- SEC fair-access requirement.')
    parser.add_argument("--sleep-between-requests", type=float, default=0.11)
    args = parser.parse_args(argv)

    headers = {"User-Agent": args.user_agent}
    calendar = pd.read_csv(args.calendar_csv)
    tickers = sorted(calendar["ticker"].unique())
    print(f"{len(tickers)} tickers to look up.", flush=True)

    # A single pooled requests.Session() (not a bare requests.get per call) --
    # live-verified 2026-08-28: without connection reuse, ~2,400 sequential
    # calls each pay a fresh TCP+TLS handshake to data.sec.gov and the run
    # never finished in 20+ minutes with no visible progress (stdout was
    # also fully buffered when backgrounded, compounding the "is this even
    # working" problem -- flush=True everywhere below fixes that half).
    session = requests.Session()
    session.headers.update(headers)

    resp = session.get(TICKER_MAP_URL, timeout=30)
    resp.raise_for_status()
    bulk = resp.json()
    cik_by_ticker: dict[str, int] = {v["ticker"]: v["cik_str"] for v in bulk.values()}
    print(f"Bulk ticker->CIK map loaded: {len(cik_by_ticker)} entries.", flush=True)

    rows = []
    not_found, failed = [], []
    for i, ticker in enumerate(tickers, 1):
        cik = cik_by_ticker.get(ticker)
        if cik is None:
            not_found.append(ticker)
            continue
        try:
            r = session.get(SUBMISSIONS_URL.format(cik=cik), timeout=10)
            if r.status_code != 200:
                failed.append(ticker)
                continue
            payload = r.json()
            rows.append({
                "ticker": ticker,
                "cik": cik,
                "sic": payload.get("sic"),
                "sic_description": payload.get("sicDescription"),
            })
        except requests.RequestException:
            failed.append(ticker)
        time.sleep(args.sleep_between_requests)
        if i % 200 == 0:
            print(f"  [{i}/{len(tickers)}] ... {len(rows)} resolved so far", flush=True)

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(df)} rows -> {args.out_csv}")
    print(f"Not found in bulk ticker map: {len(not_found)} -- {not_found}")
    print(f"Found but submissions lookup failed: {len(failed)} -- {failed}")
    print(f"Distinct SIC codes: {df['sic'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
