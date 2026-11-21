# -*- coding: utf-8 -*-
"""
For the 216 tickers that came back with ZERO real rows on both requested
dates (entry + next business day) in the first targeted pull, try a wider
window (+/- up to WIDTH business days around each trade's own earnings date)
to determine whether DoltHub's coverage for that specific event is just
patchy nearby, or the ticker genuinely isn't in this dataset at all. Reuses
download_dolthub_options.py's fetch/format functions unmodified. Resumable,
merges with existing cache (all currently-empty for these tickers, so this
is purely additive).

Usage:
    python scratchpad/pull_dolthub_widen_empty_tickers.py [--width 3] [--sleep 0.3]
"""
from __future__ import annotations
import argparse, json, sys, time, os
from datetime import datetime, timedelta

import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from download_dolthub_options import fetch_chain_for_ticker_date, to_project_chain_format, CHAIN_COLUMNS, CACHE_DIR  # noqa: E402


def business_days_around(d, width):
    out = []
    cur = d
    n = 0
    while n < width:
        cur -= timedelta(days=1)
        if cur.weekday() < 5:
            out.append(cur)
            n += 1
    out.append(d)
    cur = d
    n = 0
    while n < width:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            out.append(cur)
            n += 1
    return sorted(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="scratchpad/trade_manifest_732_postfix.json")
    p.add_argument("--width", type=int, default=3, help="business days to try on each side of the trade's own earnings date")
    p.add_argument("--sleep", type=float, default=0.3)
    args = p.parse_args()

    manifest = json.load(open(args.manifest))

    # Identify tickers with zero rows anywhere in the current cache.
    empty_tickers = set()
    for m in manifest:
        t = m.get("ticker")
        if not t or not isinstance(t, str):
            continue
        fp = CACHE_DIR / f"{t}.csv"
        if fp.exists():
            existing = pd.read_csv(fp)
            if existing.empty:
                empty_tickers.add(t)
        # (tickers with no cache file at all shouldn't exist after the first pull, but guard anyway)
        elif not fp.exists():
            empty_tickers.add(t)

    ticker_dates: dict[str, set[str]] = {}
    for m in manifest:
        t = m.get("ticker")
        if t not in empty_tickers:
            continue
        d = m.get("earnings_date")
        if not d or not isinstance(d, str):
            continue
        entry = datetime.strptime(d[:10], "%Y-%m-%d").date()
        for probe_date in business_days_around(entry, args.width):
            ticker_dates.setdefault(t, set()).add(probe_date.isoformat())

    tickers = sorted(ticker_dates.keys())
    print(f"Widening probe for {len(tickers)} zero-coverage tickers, +/-{args.width} business days each "
          f"({sum(len(v) for v in ticker_dates.values())} total date requests).")

    total_requests = 0
    total_new_rows = 0
    now_covered = []
    still_empty = []
    failed = []

    for i, ticker in enumerate(tickers, 1):
        dates = sorted(ticker_dates[ticker])
        frames = []
        ticker_failed = False
        for date_str in dates:
            total_requests += 1
            try:
                raw = fetch_chain_for_ticker_date(ticker, date_str)
                if not raw.empty:
                    frames.append(raw)
            except RuntimeError as exc:
                print(f"    {ticker}@{date_str}: FAILED -- {exc}", file=sys.stderr)
                ticker_failed = True
            time.sleep(args.sleep)
        if ticker_failed:
            failed.append(ticker)
        if frames:
            new_formatted = to_project_chain_format(pd.concat(frames, ignore_index=True))
            fp = CACHE_DIR / f"{ticker}.csv"
            existing = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=["date"] + CHAIN_COLUMNS)
            combined = pd.concat([existing, new_formatted], ignore_index=True).drop_duplicates(subset=["date", "code"], keep="last")
            combined.to_csv(fp, index=False)
            total_new_rows += len(new_formatted)
            now_covered.append(ticker)
        else:
            still_empty.append(ticker)
        if i % 20 == 0 or i == len(tickers):
            print(f"[{i}/{len(tickers)}] running: {total_requests} requests, {total_new_rows} new rows, "
                  f"{len(now_covered)} tickers gained SOME real coverage, {len(still_empty)} still zero")

    print(f"\nDone. Requests: {total_requests}  New rows: {total_new_rows}  "
          f"Tickers newly covered (partially): {len(now_covered)}  Still genuinely zero: {len(still_empty)}  Failures: {len(failed)}")
    if now_covered:
        print("Newly covered (a real quote exists nearby, even if not our exact trade date):", " ".join(now_covered[:40]),
              "..." if len(now_covered) > 40 else "")
    if failed:
        print("Had failures (resumable, re-run to retry):", " ".join(failed))


if __name__ == "__main__":
    main()
