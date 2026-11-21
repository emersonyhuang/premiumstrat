#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Re-does scripts/add_peer_spillover_features.py's peer/sector earnings-
spillover feature, but with REAL industry classification (SEC SIC codes,
scripts/download_sec_sic_mapping.py) instead of the free return-correlation
proxy -- see MEMORY earnings_premium_cross_sectional_model_no_win.md's
2026-08-28 follow-up for why the correlation proxy was suspected to be the
bottleneck (picks up market-beta/size co-movement, not genuine industry
membership) rather than the underlying "peers' earnings reactions predict
this stock's reaction" idea itself.

Peer group, progressive-widening: exact 4-digit SIC code first (most
specific -- e.g. "2834 Pharmaceutical Preparations"); if fewer than
--min-peers tickers share it, widen to the 3-digit prefix, then 2-digit
(SIC "major group") if still too few. This keeps peer groups as tight as
possible while guaranteeing every ticker with a known SIC code has SOME
peer set to draw on -- unlike the correlation proxy, which silently
excluded ~150 tickers from peer-eligibility entirely for thin price history.

Spillover computation itself is UNCHANGED and reused directly from
add_peer_spillover_features.py (same point-in-time-safe trailing-lookback
logic) -- only how peer groups are defined changes.

Usage:
    python scripts/add_peer_spillover_features_sic.py \
        --dataset-csv output/earnings_cross_sectional_dataset.csv \
        --sic-csv output/ticker_sic_mapping.csv \
        --out-csv output/earnings_cross_sectional_dataset_v3.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_peer_spillover_features import compute_spillover_features  # noqa: E402


def build_sic_peer_groups(sic_df: pd.DataFrame, min_peers: int = 4) -> dict[str, list[tuple[str, float]]]:
    """
    {ticker: [(peer_ticker, 1.0), ...]} -- weight is a constant 1.0 (unlike
    the correlation proxy's real corr weight) since SIC membership is
    binary, not graded; compute_spillover_features only uses the peer
    tickers themselves, not the weight, so this is compatible as-is.
    """
    sic_df = sic_df.dropna(subset=["sic"]).copy()
    sic_df["sic4"] = sic_df["sic"].astype(int).astype(str).str.zfill(4)
    sic_df["sic3"] = sic_df["sic4"].str[:3]
    sic_df["sic2"] = sic_df["sic4"].str[:2]

    by_sic4 = sic_df.groupby("sic4")["ticker"].apply(list).to_dict()
    by_sic3 = sic_df.groupby("sic3")["ticker"].apply(list).to_dict()
    by_sic2 = sic_df.groupby("sic2")["ticker"].apply(list).to_dict()

    peer_groups: dict[str, list[tuple[str, float]]] = {}
    widened_to_3, widened_to_2, stayed_at_4 = 0, 0, 0
    for _, row in sic_df.iterrows():
        ticker = row["ticker"]
        group4 = [t for t in by_sic4.get(row["sic4"], []) if t != ticker]
        if len(group4) >= min_peers:
            peer_groups[ticker] = [(t, 1.0) for t in group4]
            stayed_at_4 += 1
            continue
        group3 = [t for t in by_sic3.get(row["sic3"], []) if t != ticker]
        if len(group3) >= min_peers:
            peer_groups[ticker] = [(t, 1.0) for t in group3]
            widened_to_3 += 1
            continue
        group2 = [t for t in by_sic2.get(row["sic2"], []) if t != ticker]
        peer_groups[ticker] = [(t, 1.0) for t in group2]
        widened_to_2 += 1

    print(f"  Peer-group granularity: {stayed_at_4} tickers at 4-digit SIC, {widened_to_3} widened to 3-digit, {widened_to_2} widened to 2-digit.")
    return peer_groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-csv", default="output/earnings_cross_sectional_dataset.csv")
    parser.add_argument("--sic-csv", default="output/ticker_sic_mapping.csv")
    parser.add_argument("--out-csv", default="output/earnings_cross_sectional_dataset_v3.csv")
    parser.add_argument("--min-peers", type=int, default=4)
    parser.add_argument("--spillover-lookback-days", type=int, default=45)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.dataset_csv, parse_dates=["entry_date"])
    sic_df = pd.read_csv(args.sic_csv)
    print(f"Building SIC-based peer groups (min_peers={args.min_peers})...")
    peer_groups = build_sic_peer_groups(sic_df, min_peers=args.min_peers)
    print(f"  {sum(1 for v in peer_groups.values() if v)}/{len(peer_groups)} tickers have >=1 peer.")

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
