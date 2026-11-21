#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Downloads free daily VIX history (Yahoo Finance's ^VIX) and caches it to
output/vix_history.csv (date, close) -- the research design doc's Section 21
market-regime conditioning needs a broad-market volatility series, and unlike
the options-chain/fundamentals/flow gaps this project is otherwise blocked on,
VIX history is free and requires no new data-sourcing decision from the user.

risk/market_regime.py reads this CSV's cached output; re-run this script
periodically (e.g. alongside the other daily data-refresh scripts) to keep it
current -- it always re-fetches the full history rather than incrementally
appending, since VIX history is small (a few thousand rows) and Yahoo
occasionally revises recent closes.

Usage:
    python scripts/download_vix_history.py [--start 1990-01-01] [--out output/vix_history.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_START = "1990-01-01"
DEFAULT_OUT = "output/vix_history.csv"


def fetch_vix_history(start: str = DEFAULT_START) -> pd.DataFrame:
    """I/O: hits Yahoo Finance via yfinance. Raises on failure -- caller decides how to handle."""
    import yfinance as yf

    df = yf.Ticker("^VIX").history(start=start, auto_adjust=False)
    if df.empty:
        raise RuntimeError("yfinance returned an empty VIX history -- not caching an empty result.")
    out = df[["Close"]].reset_index()
    out.columns = ["date", "close"]
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.date
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    try:
        df = fetch_vix_history(args.start)
    except Exception as exc:
        print(f"VIX fetch failed: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows ({df['date'].min()} to {df['date'].max()}) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
