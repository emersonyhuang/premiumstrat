#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Adds a peer/sector earnings-spillover feature to
scripts/build_cross_sectional_earnings_dataset.py's per-event dataset, testing
the intra-industry information-transfer literature (earnings announcements
measurably move how the market reacts to peer firms' LATER earnings in the
same industry/sector -- see e.g. https://www.sciencedirect.com/science/article/
abs/pii/S1057521920301551) as a point-in-time-safe predictive feature. This is
the direct, well-grounded version of the user's "pairs trading" instinct
(2026-08-28 session) -- unlike the market-context features tested earlier
(VIX regime, momentum, realized-vol ratio; see MEMORY earnings_premium_cross_
sectional_model_no_win.md), this is specifically designed to help the COLD-
START case: a ticker with zero earnings history of its own still HAS sector
peers with history.

Peer grouping: this project has no GICS/SIC sector data cached (a real gap --
flagged, not silently worked around with a paid pull). As a free proxy,
peers are defined by trailing DAILY-RETURN CORRELATION -- computed ONCE from
a ~252-trading-day window ending at --split-date (default 2025-01-28, this
project's standing OOS split), so post-split correlation structure never
leaks into peer definitions used to evaluate the test period. This is a
simplification (real economic/sector similarity != return correlation) but a
defensible one for a first pass, and avoids yet another vendor-evaluation
detour for sector data that may not even be needed if this doesn't pan out.

Spillover feature, computed per event, point-in-time safe: among a ticker's
top-K correlated peers, all OTHER tickers' earnings events in the trailing
--spillover-lookback-days window (default 45, roughly one earnings season)
strictly BEFORE this event's entry_date -- their mean ratio/blowout rate is
this event's peer_spillover_mean_ratio/peer_spillover_blowout_rate.

Usage:
    python scripts/add_peer_spillover_features.py \
        --dataset-csv output/earnings_cross_sectional_dataset.csv \
        --out-csv output/earnings_cross_sectional_dataset_v2.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.data_loader import HistoricalDataSource  # noqa: E402


def build_peer_groups(
    ds: HistoricalDataSource,
    tickers: list[str],
    split_date: pd.Timestamp,
    window_trading_days: int = 252,
    top_k: int = 15,
    min_corr: float = 0.3,
    min_coverage: float = 0.85,
) -> dict[str, list[tuple[str, float]]]:
    """
    Trailing-return-correlation peer groups, computed ONCE from a window
    strictly before `split_date` (see module docstring for why). Returns
    {ticker: [(peer_ticker, corr), ...]} sorted by correlation descending,
    only for tickers with >= min_coverage fraction of the window's calendar
    populated (a ticker with a sparse/short history in this specific window
    is excluded from peer-group membership entirely -- not silently corrupted
    with fabricated correlations against mostly-NaN data).
    """
    calendar_ticker = "SPY" if "SPY" in tickers else tickers[0]
    ref_dates = ds.get_price_series(calendar_ticker)
    ref_dates = ref_dates[ref_dates.index < split_date].index[-window_trading_days:]
    if len(ref_dates) < window_trading_days // 2:
        raise ValueError(f"Not enough trailing calendar before {split_date.date()} to build peer correlations.")

    price_df = pd.DataFrame(index=ref_dates)
    for ticker in tickers:
        s = ds.get_price_series(ticker)
        price_df[ticker] = s.reindex(ref_dates)

    coverage = price_df.notna().mean()
    eligible = coverage[coverage >= min_coverage].index.tolist()
    price_df = price_df[eligible]
    print(f"  Peer-eligible tickers (>= {min_coverage:.0%} price coverage in trailing {window_trading_days}d window): {len(eligible)}/{len(tickers)}")

    log_rets = np.log(price_df / price_df.shift(1)).iloc[1:].fillna(0.0)
    X = log_rets.values.astype(float)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    corr = (X.T @ X) / (X.shape[0] - 1)

    peer_groups: dict[str, list[tuple[str, float]]] = {}
    for i, ticker in enumerate(eligible):
        row = corr[i].copy()
        row[i] = -np.inf
        top_idx = np.argsort(row)[::-1][:top_k]
        peers = [(eligible[j], float(row[j])) for j in top_idx if row[j] >= min_corr]
        peer_groups[ticker] = peers
    return peer_groups


def compute_spillover_features(df: pd.DataFrame, peer_groups: dict[str, list[tuple[str, float]]], lookback_days: int) -> pd.DataFrame:
    """
    Point-in-time-safe: for each event row, looks only at peer events with
    entry_date in [this_event_date - lookback_days, this_event_date).
    """
    df = df.sort_values("entry_date").reset_index(drop=True)
    by_ticker_dates = {}
    by_ticker_ratio = {}
    by_ticker_blowout = {}
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("entry_date")
        by_ticker_dates[ticker] = g["entry_date"].values.astype("datetime64[ns]")
        by_ticker_ratio[ticker] = g["ratio"].values.astype(float)
        by_ticker_blowout[ticker] = g["blowout"].values.astype(float)

    spill_mean_ratio = np.full(len(df), np.nan)
    spill_blowout_rate = np.full(len(df), np.nan)
    spill_n = np.zeros(len(df), dtype=int)
    peer_group_size = np.zeros(len(df), dtype=int)

    entry_dates = pd.to_datetime(df["entry_date"]).values.astype("datetime64[ns]")
    tickers = df["ticker"].values

    for i in range(len(df)):
        ticker = tickers[i]
        peers = peer_groups.get(ticker, [])
        peer_group_size[i] = len(peers)
        if not peers:
            continue
        window_end = entry_dates[i]
        window_start = window_end - np.timedelta64(lookback_days, "D")
        ratios, blowouts = [], []
        for peer_ticker, _corr in peers:
            if peer_ticker not in by_ticker_dates:
                continue
            pdates = by_ticker_dates[peer_ticker]
            lo = np.searchsorted(pdates, window_start, side="left")
            hi = np.searchsorted(pdates, window_end, side="left")
            if hi > lo:
                ratios.extend(by_ticker_ratio[peer_ticker][lo:hi])
                blowouts.extend(by_ticker_blowout[peer_ticker][lo:hi])
        if ratios:
            spill_mean_ratio[i] = float(np.nanmean(ratios))
            spill_blowout_rate[i] = float(np.mean(blowouts))
            spill_n[i] = len(ratios)

    df["peer_group_size"] = peer_group_size
    df["peer_spillover_n"] = spill_n
    df["peer_spillover_mean_ratio"] = spill_mean_ratio
    df["peer_spillover_blowout_rate"] = spill_blowout_rate
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-csv", default="output/earnings_cross_sectional_dataset.csv")
    parser.add_argument("--out-csv", default="output/earnings_cross_sectional_dataset_v2.csv")
    parser.add_argument("--split-date", default="2025-01-28")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--min-corr", type=float, default=0.3)
    parser.add_argument("--spillover-lookback-days", type=int, default=45)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.dataset_csv, parse_dates=["entry_date"])
    tickers = sorted(df["ticker"].unique())
    print(f"Building peer groups for {len(tickers)} tickers from trailing correlation before {args.split_date}...")

    ds = HistoricalDataSource()
    split_ts = pd.Timestamp(args.split_date)
    peer_groups = build_peer_groups(ds, tickers, split_ts, top_k=args.top_k, min_corr=args.min_corr)

    n_with_peers = sum(1 for v in peer_groups.values() if v)
    print(f"  {n_with_peers}/{len(peer_groups)} eligible tickers have >= 1 peer at corr >= {args.min_corr}")

    print(f"Computing point-in-time spillover features (lookback={args.spillover_lookback_days}d)...")
    df = compute_spillover_features(df, peer_groups, args.spillover_lookback_days)

    df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(df)} rows -> {args.out_csv}")
    print(f"Events with >=1 qualifying peer-spillover observation: {df['peer_spillover_n'].gt(0).sum()} ({df['peer_spillover_n'].gt(0).mean():.1%})")
    cold = df["own_hist_n"] == 0
    print(f"Cold-start events with peer spillover available: {(cold & df['peer_spillover_n'].gt(0)).sum()} / {cold.sum()} cold-start events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
