# -*- coding: utf-8 -*-
"""
Targeted DoltHub pull against the ACTUAL 732-trade manifest's tickers and
entry/exit dates (not the old 87-ticker pool, not every earnings date these
tickers ever had) -- per the "Can the Edge Be Measured?" report's own stated
recommendation: the smallest credible dataset that improves real coverage of
the trades that actually need it.

Reuses scripts/download_dolthub_options.py's own fetch/format functions
unmodified (no new fetch logic) -- just supplies a different date source
(the manifest's real entry dates + next business day, instead of every
calendar row for these tickers) and MERGES with any existing cached rows
for a ticker instead of overwriting (the stock script always overwrites;
63 of our 486 tickers already have partial real coverage from the earlier
87-pool pull and that must not be lost).

Resumable: skips any (ticker, date) whose row(s) are already present in that
ticker's cache file, so a partial/interrupted run can simply be re-invoked.

Usage:
    python scratchpad/pull_dolthub_for_manifest.py [--limit N] [--sleep 0.3]
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from download_dolthub_options import (  # noqa: E402
    fetch_chain_for_ticker_date, to_project_chain_format, CHAIN_COLUMNS, CACHE_DIR,
)


def next_business_day(d):
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="scratchpad/trade_manifest_732.json")
    p.add_argument("--limit", type=int, default=None, help="Cap on distinct tickers processed this invocation (for a bounded test run).")
    p.add_argument("--sleep", type=float, default=0.3)
    p.add_argument("--progress-every", type=int, default=10)
    args = p.parse_args()

    manifest = json.load(open(args.manifest))
    ticker_dates: dict[str, set[str]] = {}
    for m in manifest:
        t = m.get("ticker")
        d = m.get("earnings_date")
        if not t or not isinstance(t, str) or not d or not isinstance(d, str):
            continue
        entry = datetime.strptime(d[:10], "%Y-%m-%d").date()
        ticker_dates.setdefault(t, set()).add(entry.isoformat())
        ticker_dates.setdefault(t, set()).add(next_business_day(entry).isoformat())

    tickers = sorted(ticker_dates.keys())
    if args.limit:
        tickers = tickers[: args.limit]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Targeting {len(tickers)} tickers, {sum(len(ticker_dates[t]) for t in tickers)} total (ticker,date) date-slots requested (pre-resume-filter).")

    total_new_rows = 0
    total_requests = 0
    total_skipped_cached = 0
    covered, empty, failed = [], [], []

    for i, ticker in enumerate(tickers, 1):
        fp = CACHE_DIR / f"{ticker}.csv"
        existing = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=["date"] + CHAIN_COLUMNS)
        existing_dates = set(existing["date"].astype(str)) if not existing.empty else set()

        wanted_dates = sorted(ticker_dates[ticker])
        # A date already covered means it was queried before and returned SOME
        # rows -- indistinguishable in the cache file alone from "queried, 0
        # rows" (an empty file) UNLESS we track that separately, so a ticker
        # whose file is entirely empty is treated as "not yet queried" and
        # retried here (cheap: DoltHub's own docstring says coverage differs
        # date to date, an empty file from the OLD 87-pool run used a
        # DIFFERENT date list than ours, so it's not safe to assume "empty
        # file == definitely nothing for our dates too").
        to_fetch = [d for d in wanted_dates if d not in existing_dates] if not existing.empty else wanted_dates

        new_frames = []
        ticker_failed = False
        for date_str in to_fetch:
            total_requests += 1
            try:
                raw = fetch_chain_for_ticker_date(ticker, date_str)
                if not raw.empty:
                    new_frames.append(raw)
            except RuntimeError as exc:
                print(f"    {ticker}@{date_str}: FAILED -- {exc}", file=sys.stderr)
                ticker_failed = True
            time.sleep(args.sleep)
        total_skipped_cached += len(wanted_dates) - len(to_fetch)

        if new_frames:
            new_formatted = to_project_chain_format(pd.concat(new_frames, ignore_index=True))
            combined = pd.concat([existing, new_formatted], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "code"], keep="last")
            combined.to_csv(fp, index=False)
            total_new_rows += len(new_formatted)
            covered.append(ticker)
        elif not fp.exists():
            # write an empty marker file so "checked, not covered" is distinguishable from "never checked"
            pd.DataFrame(columns=["date"] + CHAIN_COLUMNS).to_csv(fp, index=False)
            empty.append(ticker)
        if ticker_failed:
            failed.append(ticker)

        if i % args.progress_every == 0 or i == len(tickers):
            print(f"[{i}/{len(tickers)}] {ticker}: +{len(to_fetch)} dates queried this run "
                  f"({len(wanted_dates)-len(to_fetch)} already cached) -- running totals: "
                  f"{total_requests} requests, {total_new_rows} new rows, {len(covered)} tickers gained real rows")

    print(f"\nDone. Requests made: {total_requests}  Skipped (already cached): {total_skipped_cached}  "
          f"New rows written: {total_new_rows}  Tickers with new real coverage: {len(covered)}  "
          f"Tickers 0-covered: {len(empty)}  Tickers with failures: {len(failed)}")
    if failed:
        print("Had failures (safe to re-run this script to retry -- it's resumable):", " ".join(failed))


if __name__ == "__main__":
    main()
