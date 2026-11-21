#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Adds the two predictor variables from the "Volatility Vibes" earnings-options
video (2026-08-28 session, transcript-verified) that are structurally
different from everything already in output/earnings_cross_sectional_dataset_v3.csv:
neither needs a ticker's own EARNINGS history to compute, unlike own_hist_*/
iv_richness_z -- both are candidates for the still-unsolved cold-start case
(see MEMORY earnings_premium_cross_sectional_model_no_win.md).

1. iv30_rv30_ratio: IB's own cached 30-day-composite IV (backtest/_cache/iv/
   {ticker}.csv -- confirmed via scripts/download_ibkr_data.py's docstring to
   already BE "IV30" in the video's sense, not this project's derived event-
   day implied_move_pct) divided by a matching 30-trading-day trailing
   realized vol computed from price history. Broad coverage -- works for any
   ticker with cached price+IV, ~2,380 tickers, no earnings history needed.

2. term_structure_slope: (front-expiration ATM IV - back-expiration ATM IV)
   / (back_dte - front_dte), computed from REAL multi-expiration option
   chains -- only available where scripts/download_dolthub_options.py
   actually pulled real chain data (36/87 of the original curated pool,
   live-verified 2026-08-28), because this project's broad IV cache is a
   SINGLE composite reading per ticker per day, not a real term structure.
   ATM per expiration = mean IV of rows with |delta| in [0.35, 0.65] (a band,
   not an exact 0.50 match, since real chain deltas rarely land exactly on
   0.50) within that expiration's rows on the event date. front = the
   nearest available expiration that date, back = the FARTHEST available
   (not necessarily exactly 45 DTE -- DoltHub's cached dates only have
   whatever expirations existed that day, usually 2-3, not a dense grid) --
   this is a real but coverage-limited feature: only computable for events
   where the ticker AND that specific date are in the DoltHub cache with
   >=2 distinct expirations.

Usage:
    python scripts/add_term_structure_and_ivrv_features.py \
        --dataset-csv output/earnings_cross_sectional_dataset_v3.csv \
        --out-csv output/earnings_cross_sectional_dataset_v4.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.data_loader import HistoricalDataSource  # noqa: E402


def realized_vol_nd(price_series: pd.Series, as_of_date, window_days: int) -> float | None:
    window = price_series[price_series.index < pd.Timestamp(as_of_date)]
    if len(window) < window_days + 1:
        return None
    tail = window.iloc[-(window_days + 1):]
    rets = np.log(tail.values[1:] / tail.values[:-1])
    return float(np.std(rets, ddof=1) * np.sqrt(252))


def iv_as_of(iv_series: pd.Series, as_of_date) -> float | None:
    window = iv_series[iv_series.index <= pd.Timestamp(as_of_date)]
    return float(window.iloc[-1]) if not window.empty else None


def term_structure_slope_for_event(dolthub_dir: Path, ticker: str, entry_date_str: str) -> float | None:
    path = dolthub_dir / f"{ticker}.csv"
    if not path.exists():
        return None
    chain = pd.read_csv(path)
    if chain.empty:
        return None
    day = chain[chain["date"] == entry_date_str]
    if day.empty:
        return None
    dtes = sorted(day["dte"].dropna().unique())
    if len(dtes) < 2:
        return None
    front_dte, back_dte = dtes[0], dtes[-1]

    def atm_iv(dte_val):
        rows = day[(day["dte"] == dte_val) & (day["delta"].abs().between(0.35, 0.65))]
        rows = rows[rows["iv"] > 0]
        return float(rows["iv"].mean()) if not rows.empty else None

    front_iv, back_iv = atm_iv(front_dte), atm_iv(back_dte)
    if front_iv is None or back_iv is None or back_dte == front_dte:
        return None
    return (front_iv - back_iv) / (back_dte - front_dte)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-csv", default="output/earnings_cross_sectional_dataset_v3.csv")
    parser.add_argument("--out-csv", default="output/earnings_cross_sectional_dataset_v4.csv")
    parser.add_argument("--dolthub-dir", default="backtest/_cache/dolthub_chains")
    parser.add_argument("--rv-window-days", type=int, default=30)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.dataset_csv, parse_dates=["entry_date"])
    ds = HistoricalDataSource()
    dolthub_dir = Path(args.dolthub_dir)

    iv30_rv30 = np.full(len(df), np.nan)
    slope = np.full(len(df), np.nan)

    tickers = df["ticker"].unique()
    iv_cache: dict[str, pd.Series] = {}
    price_cache: dict[str, pd.Series] = {}
    for t in tickers:
        try:
            iv_cache[t] = ds.get_iv_series(t)
        except Exception:
            iv_cache[t] = None
        try:
            price_cache[t] = ds.get_price_series(t)
        except Exception:
            price_cache[t] = None

    entry_dates = df["entry_date"].values
    tickers_col = df["ticker"].values
    for i in range(len(df)):
        ticker = tickers_col[i]
        edate = pd.Timestamp(entry_dates[i])
        iv_s, price_s = iv_cache.get(ticker), price_cache.get(ticker)
        if iv_s is not None and price_s is not None:
            iv_now = iv_as_of(iv_s, edate)
            rv_now = realized_vol_nd(price_s, edate, args.rv_window_days)
            if iv_now is not None and rv_now and rv_now > 0:
                iv30_rv30[i] = iv_now / rv_now
        slope[i] = term_structure_slope_for_event(dolthub_dir, ticker, edate.date().isoformat())
        if i % 10000 == 0:
            print(f"  [{i}/{len(df)}] processed", flush=True)

    df["iv30_rv30_ratio"] = iv30_rv30
    df["term_structure_slope"] = slope
    df.to_csv(args.out_csv, index=False)

    print(f"\nWrote {len(df)} rows -> {args.out_csv}")
    print(f"iv30_rv30_ratio available: {df['iv30_rv30_ratio'].notna().sum()} ({df['iv30_rv30_ratio'].notna().mean():.1%})")
    print(f"term_structure_slope available: {df['term_structure_slope'].notna().sum()} ({df['term_structure_slope'].notna().mean():.1%})")
    cold = df["own_hist_n"] == 0
    print(f"Cold-start events with iv30_rv30_ratio: {(cold & df['iv30_rv30_ratio'].notna()).sum()} / {cold.sum()}")
    print(f"Cold-start events with term_structure_slope: {(cold & df['term_structure_slope'].notna()).sum()} / {cold.sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
