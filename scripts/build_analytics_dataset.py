#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Builds the ONE master per-trade analytics dataset every other script in
output/analytics/ reuses -- joins the trade journal (actual booked trades,
realized P&L) against the decision log (the score/veto inputs that led to
that trade: win_prob, richness_z, tail_risk_score, liquidity_score,
cold_start_win_prob, iv30_rv30_ratio, sue_variance, vix_percentile/regime)
and the SEC SIC sector mapping. One row per closed trade.

Uses the CANONICAL full-universe backtest run (real exploratory-floor
config -- matches what's actually live, see MEMORY earnings_premium_v2_
iron_condor_never_sizes.md's correction -- NOT the disabled-floor
methodology used for earlier comparison-only backtests) as the source of
truth. Run scratchpad/run_pool_v2_full_universe_realfloor.py first if
output/analytics/canonical_decision_log.json is stale or the run_id below
doesn't match the latest journal entries.

Usage:
    python scripts/build_analytics_dataset.py --run-id <canonical run_id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from journal.trade_logger import TradeLogger  # noqa: E402


def _quarter_bucket(ts: pd.Timestamp) -> str:
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def _earnings_season(ts: pd.Timestamp) -> str:
    """Peak US earnings-reporting months (mid-Jan/Apr/Jul/Oct through the following ~6 weeks) vs. off-season."""
    return "peak" if ts.month in (1, 2, 4, 5, 7, 8, 10, 11) else "off"


def _bucket(series: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(series, bins=[-np.inf] + edges + [np.inf], labels=labels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="Canonical backtest run_id (from the full-universe realfloor run's V2 SUMMARY).")
    parser.add_argument("--decision-log", default="output/analytics/canonical_decision_log.json")
    parser.add_argument("--sic-csv", default="output/ticker_sic_mapping.csv")
    parser.add_argument("--journal-db", default="journal/trades.sqlite3")
    parser.add_argument("--out-csv", default="output/analytics/trades_master.csv")
    args = parser.parse_args(argv)

    with TradeLogger(db_path=args.journal_db) as logger:
        trades = logger.get_trades(run_id=args.run_id)
    closed = trades[trades["exit_ts"].notna()].copy()
    closed["realized_pnl"] = closed["realized_pnl"].astype(float)
    closed["entry_ts"] = pd.to_datetime(closed["entry_ts"])
    closed["exit_ts"] = pd.to_datetime(closed["exit_ts"])
    print(f"Loaded {len(closed)} closed trades for run_id={args.run_id}")

    decision_log = json.load(open(args.decision_log))
    dlog_df = pd.DataFrame([d for d in decision_log if d.get("outcome", "").startswith("traded_")])
    dlog_df["date"] = pd.to_datetime(dlog_df["date"])
    print(f"Decision log: {len(dlog_df)} 'traded_*' entries available to join")

    # Join on (ticker, entry_date) -- one decision_log row per (ticker,date)
    # traded outcome, matching the trade journal's (underlying, entry_ts).
    dlog_df = dlog_df.drop_duplicates(subset=["ticker", "date"], keep="last")
    merged = closed.merge(
        dlog_df, left_on=["underlying", "entry_ts"], right_on=["ticker", "date"], how="left", suffixes=("", "_dlog"),
    )
    unmatched = merged["ticker"].isna().sum()
    print(f"Unmatched (no decision_log row found): {unmatched} / {len(merged)}")

    if Path(args.sic_csv).exists():
        sic = pd.read_csv(args.sic_csv)[["ticker", "sic", "sic_description"]]
        merged = merged.merge(sic, left_on="underlying", right_on="ticker", how="left", suffixes=("", "_sic"))
    else:
        merged["sic"], merged["sic_description"] = None, None

    # -- derived fields -----------------------------------------------------------
    merged["is_win"] = merged["realized_pnl"] > 0
    merged["is_cold_start"] = merged["cold_start_win_prob"].notna()
    merged["quarter"] = merged["entry_ts"].apply(_quarter_bucket)
    merged["earnings_season"] = merged["entry_ts"].apply(_earnings_season)
    merged["return_on_bpr"] = merged["realized_pnl"] / merged["bpr"].replace(0, np.nan)

    merged["win_prob_bucket"] = _bucket(merged["quiet_win_prob"], [0.3, 0.4, 0.5, 0.6, 0.7], ["<0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", ">0.7"])
    merged["tail_risk_bucket"] = _bucket(merged["tail_risk_score"], [0.0, 0.25, 0.5, 0.75], ["0 (none)", "0-0.25", "0.25-0.5", "0.5-0.75", ">0.75"])
    merged["richness_bucket"] = _bucket(merged["richness_z"], [-1, 0, 1, 2], ["<-1", "-1-0", "0-1", "1-2", ">2"])
    merged["iv30_rv30_bucket"] = _bucket(merged["iv30_rv30_ratio"], [0.7, 1.0, 1.5, 2.5], ["<0.7", "0.7-1.0", "1.0-1.5", "1.5-2.5", ">2.5"])
    merged["vix_bucket"] = _bucket(merged["vix_level"], [15, 20, 25, 30], ["<15", "15-20", "20-25", "25-30", "30+"])
    merged["size_bucket"] = _bucket(merged["bpr"], merged["bpr"].quantile([0.25, 0.5, 0.75]).tolist(), ["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"])

    merged = merged.sort_values("entry_ts").reset_index(drop=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(merged)} rows -> {args.out_csv}")
    print(f"Columns: {list(merged.columns)}")
    print(f"Cold-start trades: {merged['is_cold_start'].sum()} / {len(merged)}")
    print(f"Structures: {merged['structure'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
