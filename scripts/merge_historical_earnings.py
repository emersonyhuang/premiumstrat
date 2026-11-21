#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Merges a user-supplied historical-earnings-date CSV (Ticker,Period,Earnings Date,
GAAP columns -- e.g. manually collected from a historical-earnings site, or any
source with the same shape) with QuantQuote's REAL before/after-market timing
data (output/quantquote_raw.json, from scripts/download_earnings_calendar_
quantquote.py's underlying API) to fill in before/after-market timing the
user-supplied file itself doesn't have.

Rationale: strategies/earnings_premium.py's entry-date alignment (see
download_earnings_calendar.py's module docstring) needs to know whether a
report was before-market-open or after-market-close, and most historical-
earnings sites (this one included) only publish a plain date. Rather than
guess, this script:
  1. Uses QuantQuote's REAL release_time directly for any (ticker, date) that
     falls within QuantQuote's own coverage window (2026-07-27 minus ~3 years).
  2. For dates OUTSIDE that window, uses each ticker's own MODAL release_time
     (learned from its QuantQuote-covered history) -- most companies report
     at a consistent time of day quarter to quarter (live-verified 2026-07-28:
     median consistency across 367 tickers was 92%), so this is a reasonable,
     ticker-specific inference, not a blind guess.
  3. Drops (rather than guesses for) any ticker whose own historical pattern
     is too inconsistent to trust (--min-consistency, default 0.80) or that
     has no QuantQuote reference at all -- silently mislabeling entry timing
     is worse than having no data point, since strategies/earnings_premium.py
     directly acts on the resulting date.

Usage
------------------------------------------------------------------------------
    python scripts/merge_historical_earnings.py \
        --historical-csv "C:\\Users\\BC-Tech\\Desktop\\all_historical_earnings.csv" \
        --quantquote-raw output/quantquote_raw.json \
        --output output/earnings_calendar_extended.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


def _previous_trading_day(d: date) -> date:
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= timedelta(days=1)
    return prev


def build_ticker_modal_release_time(qq_raw: list[dict], tickers: set[str]) -> tuple[pd.Series, pd.Series]:
    """Returns (modal_release_time, consistency) per ticker, restricted to
    QuantQuote entries with a real (non-null) release_time."""
    df = pd.DataFrame(qq_raw)
    df = df[df["ticker"].isin(tickers) & df["release_time"].isin(["before_open", "after_close"])]
    modal = df.groupby("ticker")["release_time"].agg(lambda s: s.mode().iloc[0])
    consistency = df.groupby("ticker")["release_time"].agg(lambda s: (s == s.mode().iloc[0]).mean())
    return modal, consistency


def merge(
    historical_csv: str,
    qq_raw_path: str,
    min_consistency: float = 0.80,
) -> pd.DataFrame:
    hist = pd.read_csv(historical_csv)
    hist["date"] = pd.to_datetime(hist["Earnings Date"], errors="coerce").dt.date
    hist = hist.dropna(subset=["date"])
    hist = hist.rename(columns={"Ticker": "ticker"})[["ticker", "date"]]

    with open(qq_raw_path) as f:
        qq_raw = json.load(f)
    qq_df = pd.DataFrame(qq_raw)
    qq_df["date"] = pd.to_datetime(qq_df["date"], errors="coerce").dt.date
    qq_real = qq_df[qq_df["release_time"].isin(["before_open", "after_close"])][["ticker", "date", "release_time"]]

    tickers = set(hist["ticker"].unique())
    modal, consistency = build_ticker_modal_release_time(qq_raw, tickers)

    hist = hist.merge(qq_real, on=["ticker", "date"], how="left")

    reliable_tickers = set(consistency[consistency >= min_consistency].index)
    hist["modal_release_time"] = hist["ticker"].map(modal)
    hist["ticker_reliable"] = hist["ticker"].isin(reliable_tickers)

    hist["release_time"] = hist["release_time"].fillna(
        hist["modal_release_time"].where(hist["ticker_reliable"])
    )
    dropped_no_reference = hist["release_time"].isna().sum()
    hist = hist.dropna(subset=["release_time"])

    print(f"{len(hist)} rows kept, {dropped_no_reference} dropped (no reliable timing reference)")
    print(f"{hist['ticker'].nunique()} tickers with usable data")

    rows = []
    for _, row in hist.iterrows():
        d = row["date"]
        if row["release_time"] == "after_close":
            entry_date = d
        else:
            entry_date = _previous_trading_day(d)
        rows.append((entry_date, row["ticker"]))

    return pd.DataFrame(sorted(set(rows)), columns=["date", "ticker"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--historical-csv", required=True)
    parser.add_argument("--quantquote-raw", default="output/quantquote_raw.json")
    parser.add_argument("--min-consistency", type=float, default=0.80)
    parser.add_argument("--output", default="output/earnings_calendar_extended.csv")
    args = parser.parse_args(argv)

    df = merge(args.historical_csv, args.quantquote_raw, args.min_consistency)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Written {len(df)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
