#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Builds the labeled dataset for the user's actual question (2026-08-28): not
"does THIS specific ticker historically stay inside its implied move" (the
existing per-ticker screen in analyze_earnings_ticker_quality.py, which only
ever gets applied to whatever curated pool survived backtest selection --
see MEMORY earnings_premium_selection_bias.md) but "given a stock's own
recent behavior AND how the broader market/its own option pricing looks
RIGHT NOW, what's the statistical probability it stays inside its implied
move at its NEXT earnings event" -- a cross-sectional model that should work
on a ticker this project has never traded before, not just the 87-name pool.

Runs the SAME per-event extraction analyze_earnings_ticker_quality.py uses
(realized move vs. decompose_event_iv's implied move -> ratio/blowout label)
but across EVERY ticker in the calendar that has cached price+IV data --
live-verified 2026-08-28: that's ~2,600 tickers, not 87. The 87-ticker pool
is a backtest-selected SUBSET of this universe, not the universe itself.

For each event, engineers only features knowable strictly BEFORE that
event's entry date (same point-in-time discipline as every other rolling
feature in this project -- research design doc Section 17):
  - own_hist_mean_ratio / own_hist_blowout_rate / own_hist_n: this ticker's
    OWN walk-forward track record from its prior events only (0 for a
    ticker's first-ever event in the calendar -- deliberately left as a
    real missing value, not imputed here, so a fitted model's cold-start
    behavior can be evaluated honestly rather than hidden).
  - iv_richness_z: how rich/cheap this event's implied move is vs. this
    ticker's OWN trailing norm (mirrors load_ticker_iv_richness_baseline).
  - realized_vol_20d / realized_vol_60d / vol_ratio_20_60: trailing
    close-to-close realized vol and its short/long ratio -- a pure
    price-history feature needing NO earnings-specific history at all,
    so it's available even for a ticker's very first event.
  - mkt_relative_move_20d: this ticker's trailing 20-trading-day return
    minus SPY's over the same window -- a cheap beta-free "is this stock
    running hot relative to the market right now" signal.
  - vix_percentile / vix_regime: risk.market_regime's point-in-time VIX
    read (broad market conditions, independent of the ticker entirely).
  - sue_variance: strategies.earnings_premium_v2's trailing earnings-
    surprise variance, where Alpha Vantage history has been cached for
    this ticker (output/earnings_raw/*.json) -- sparse (a minority of the
    universe) by design, left as None elsewhere rather than dropped.

Label: `blowout` (bool, realized_move_pct > implied_move_pct) and `ratio`
(realized_move_pct / implied_move_pct) -- ratio < 1 is what the earnings-
premium campaign actually wants to sell premium into.

Usage:
    python scripts/build_cross_sectional_earnings_dataset.py \
        --calendar-csv output/earnings_calendar_extended_v67.csv \
        --out-csv output/earnings_cross_sectional_dataset.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.data_loader import HistoricalDataSource  # noqa: E402
from analyze_earnings_ticker_quality import analyze_ticker  # noqa: E402
from risk.market_regime import load_vix_history, compute_vix_regime  # noqa: E402
from strategies.earnings_premium_v2 import load_ticker_surprise_history, compute_sue_variance_asof  # noqa: E402


def trailing_realized_vol(price_series: pd.Series, as_of_date, window_days: int) -> float | None:
    """Annualized close-to-close realized vol over the `window_days` trading days strictly before `as_of_date`."""
    window = price_series[price_series.index < pd.Timestamp(as_of_date)]
    if len(window) < window_days + 1:
        return None
    tail = window.iloc[-(window_days + 1):]
    rets = np.log(tail.values[1:] / tail.values[:-1])
    return float(np.std(rets, ddof=1) * np.sqrt(252))


def mkt_relative_return(price_series: pd.Series, spy_series: pd.Series, as_of_date, window_days: int) -> float | None:
    """This ticker's trailing `window_days` return minus SPY's over the same window, both strictly before `as_of_date`."""
    def _ret(s: pd.Series) -> float | None:
        w = s[s.index < pd.Timestamp(as_of_date)]
        if len(w) < window_days + 1:
            return None
        tail = w.iloc[-(window_days + 1):]
        return float(tail.iloc[-1] / tail.iloc[0] - 1.0)

    t, m = _ret(price_series), _ret(spy_series)
    return None if (t is None or m is None) else t - m


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calendar-csv", default="output/earnings_calendar_extended_v67.csv")
    parser.add_argument("--out-csv", default="output/earnings_cross_sectional_dataset.csv")
    parser.add_argument("--tickers-limit", type=int, default=None, help="Debug: cap number of tickers processed.")
    args = parser.parse_args(argv)

    ds = HistoricalDataSource()
    calendar = pd.read_csv(args.calendar_csv, parse_dates=["date"])
    all_tickers = sorted(calendar["ticker"].unique())

    price_dir = ds.cache_dir / "prices"
    iv_dir = ds.cache_dir / "iv"
    have_cache = sorted(
        t for t in all_tickers
        if (price_dir / f"{t}.csv").exists() and (iv_dir / f"{t}.csv").exists()
    )
    print(f"{len(have_cache)}/{len(all_tickers)} calendar tickers have cached price+IV data.")
    if args.tickers_limit:
        have_cache = have_cache[: args.tickers_limit]

    vix_series = load_vix_history()
    surprise_history = load_ticker_surprise_history()
    print(f"surprise_history (SUE variance source) covers {len(surprise_history)} tickers.")
    spy_series = ds.get_price_series("SPY")

    by_ticker = calendar.groupby("ticker")["date"].apply(lambda s: sorted(d.date() for d in s)).to_dict()

    all_event_rows: list[dict] = []
    for i, ticker in enumerate(have_cache, 1):
        dates = by_ticker.get(ticker, [])
        rows = analyze_ticker(ds, ticker, dates)
        if not rows:
            continue
        rows.sort(key=lambda r: r["entry_date"])
        price_series = ds.get_price_series(ticker)
        t_surprise = surprise_history.get(ticker, [])

        for idx, row in enumerate(rows):
            prior = rows[:idx]
            entry_date = row["entry_date"]

            if prior:
                ratios = [p["ratio"] for p in prior if p["ratio"] == p["ratio"]]
                implieds = [p["implied_move_pct"] for p in prior]
                row["own_hist_n"] = len(prior)
                row["own_hist_mean_ratio"] = float(np.mean(ratios)) if ratios else None
                row["own_hist_blowout_rate"] = float(np.mean([p["blowout"] for p in prior]))
                row["own_hist_mean_implied"] = float(np.mean(implieds))
                row["own_hist_std_implied"] = float(np.std(implieds, ddof=1)) if len(implieds) > 1 else None
                row["days_since_last_event"] = (entry_date - prior[-1]["entry_date"]).days
            else:
                row["own_hist_n"] = 0
                row["own_hist_mean_ratio"] = None
                row["own_hist_blowout_rate"] = None
                row["own_hist_mean_implied"] = None
                row["own_hist_std_implied"] = None
                row["days_since_last_event"] = None

            row["iv_richness_z"] = (
                (row["implied_move_pct"] - row["own_hist_mean_implied"]) / row["own_hist_std_implied"]
                if row.get("own_hist_std_implied")
                else None
            )

            row["realized_vol_20d"] = trailing_realized_vol(price_series, entry_date, 20)
            row["realized_vol_60d"] = trailing_realized_vol(price_series, entry_date, 60)
            row["vol_ratio_20_60"] = (
                row["realized_vol_20d"] / row["realized_vol_60d"]
                if row["realized_vol_20d"] and row["realized_vol_60d"]
                else None
            )

            row["mkt_relative_move_20d"] = mkt_relative_return(price_series, spy_series, entry_date, 20)

            regime = compute_vix_regime(vix_series, entry_date)
            row["vix_percentile"] = regime["vix_percentile"] if regime else None
            row["vix_regime"] = regime["vix_regime"] if regime else None

            row["sue_variance"] = compute_sue_variance_asof(t_surprise, entry_date) if t_surprise else None

            all_event_rows.append(row)

        if i % 200 == 0 or i == len(have_cache):
            print(f"  [{i}/{len(have_cache)}] {ticker}: {len(rows)} events, {len(all_event_rows)} total rows so far")

    df = pd.DataFrame(all_event_rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print(f"\nWrote {len(df)} events across {df['ticker'].nunique()} tickers -> {args.out_csv}")
    print(f"Overall blowout rate: {df['blowout'].mean():.3f}")
    print(f"Cold-start events (own_hist_n == 0): {(df['own_hist_n'] == 0).sum()}")
    print(f"Events with sue_variance available: {df['sue_variance'].notna().sum()}")
    print(f"Events with mkt_relative_move_20d available: {df['mkt_relative_move_20d'].notna().sum()}")
    print(f"Entry date range: {df['entry_date'].min()} to {df['entry_date'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
