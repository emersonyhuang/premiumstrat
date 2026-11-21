#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

For each ticker in a --calendar-csv (see scripts/download_earnings_calendar.py),
compares the REAL realized one-day move around each historical earnings date
(from cached price history -- entirely real, no proxy) against the IMPLIED
one-day move backed out of the ticker's own cached IV history via
strategies/earnings_premium.decompose_event_iv (a proxy -- see that function's
docstring and config.EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS for why no real
historical short-dated option quote is obtainable for a past earnings date).

This operationalizes the "good ticker vs. bad ticker" screen described in
Predicting Alpha's earnings-options writeups: a ticker whose realized moves
consistently stay inside what its own pre-event IV elevation implied is one
the market prices well (safe to sell premium on); a ticker that frequently
blows through its implied move is one the market can't price, and should be
avoided or sized down regardless of how rich its VRP screen reading looks.

Rolling lookback window + recency weighting (added 2026-07-30, walk-forward-
style, in response to a real design question: a ticker can look "good" over
a stale, all-time average while its CURRENT behavior has drifted -- new
management, a changed product cycle, a structural shift in how the market
treats it. Rather than trusting an unbounded all-time flat average, this
script:
  1. Restricts every ticker's analyzed events to a TRAILING `--lookback-years`
     window ending at `--as-of` (default: 3 years) -- re-run this
     periodically with a rolling `--as-of` in production, the same "retrain
     on a rolling window, test on what comes next" principle real walk-
     forward validation uses. (A companion tool that actually measures
     whether this holds up out-of-sample across MULTIPLE rolling periods --
     not just the one static train/test split this project currently uses --
     is a natural next step, not yet built.)
  2. Reports `recent_events` (count within `--recent-years`, default 1)
     separately from the full lookback-window `events` count, so a stale-
     but-technically-in-window ticker can be told apart from a genuinely
     freshly-active one.
  3. Computes `weighted_blowout_rate`/`effective_n` via exponential-decay
     recency WEIGHTING (--decay-half-life-years, default 1.5), not just the
     recency-activity gate in (2) -- live-verified 2026-07-30: (2) alone is
     NOT enough. AAP had 4 recent events (clearing a recency-activity gate
     easily) but 2 of those 4 were blowouts -- a real 2023+ deterioration --
     yet still ranked as a top-15 "good" ticker under the flat, unweighted
     `blowout_rate`/`mean_ratio`, because 10 calm 2020-2022 events diluted
     the 2 recent bad ones to invisibility in a simple average. This single
     ticker accounted for $116,635 of a real backtest's losses before being
     caught. Recency weighting lets recent underperformance actually show up
     in the score, without discarding the older events' statistical power
     the way a hard, short lookback window alone would.
strategies/earnings_premium.py's load_ticker_quality_win_probs reads all of
these: `events` still gates EARNINGS_TICKER_QUALITY_MIN_EVENTS (enough total
evidence), `recent_events` gates EARNINGS_TICKER_QUALITY_MIN_RECENT_EVENTS
(enough evidence that hasn't gone stale), and `weighted_blowout_rate`/
`effective_n` (not the flat `blowout_rate`/`events`) feed the actual Wilson-
bound win_prob estimate. `worst_ratio` also drives a separate severity
haircut (see config.EARNINGS_SEVERITY_RATIO_LO/_HI's comment) independent of
the frequency-based Wilson estimate -- live-verified 2026-08-05: AAP's
blowout FREQUENCY isn't statistically unusual, but its worst-ever blowout
(3.72x implied) is, and that's what actually cost real money in backtest.

`mean_implied_move_pct`/`std_implied_move_pct` (added 2026-08-05) are this
ticker's own historical distribution of decompose_event_iv's implied ONE-DAY
move at past earnings events -- read by strategies/earnings_premium.py's
load_ticker_iv_richness_baseline and compared against TODAY's implied move at
entry time to detect when the market is currently pricing an unusually rich
(or unusually cheap) premium for this specific ticker relative to its own
norm, an orthogonal signal to the historical win/loss record above (a
mediocre-history ticker trading at unusually rich current IV is a
different, better-informed trade than the same ticker at its normal IV).

--as-of MUST stay at or before the OOS test split's start date (2025-01-28 in
this project's current earnings_calendar_train.csv/_test.csv convention) when
rebuilding the summary strategies/earnings_premium.py trades against in
backtest -- moving it later would leak test-period outcomes into the very
ratings being validated against that same period.

Usage
------------------------------------------------------------------------------
    python scripts/analyze_earnings_ticker_quality.py --calendar-csv output/earnings_calendar_extended.csv \
        --as-of 2025-01-27 --lookback-years 5 --summary-csv output/earnings_ticker_quality_summary.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest.data_loader import HistoricalDataSource
from strategies.earnings_premium import decompose_event_iv


def analyze_ticker(ds: HistoricalDataSource, ticker: str, entry_dates: list, gap_trading_days: int = 10, lookback_days: int = 20):
    try:
        price_series = ds.get_price_series(ticker)
        iv_series = ds.get_iv_series(ticker)
    except Exception as exc:
        print(f"  {ticker}: skipped -- no cached data ({exc})")
        return []

    rows = []
    for entry_date in sorted(entry_dates):
        entry_ts = pd.Timestamp(entry_date)
        price_window = price_series[price_series.index <= entry_ts]
        if price_window.empty:
            continue
        future = price_series[price_series.index > entry_ts]
        if future.empty:
            continue
        entry_close = float(price_window.iloc[-1])
        next_close = float(future.iloc[0])
        realized_move_pct = abs(next_close - entry_close) / entry_close

        iv_window = iv_series[iv_series.index <= entry_ts]
        if len(iv_window) <= gap_trading_days:
            continue
        event_iv = float(iv_window.iloc[-1])
        far_window = iv_window.iloc[: len(iv_window) - gap_trading_days]
        if far_window.empty:
            continue
        baseline_iv = float(far_window.iloc[-lookback_days:].mean())

        implied_move_pct = decompose_event_iv(baseline_iv, event_iv)
        if implied_move_pct != implied_move_pct:  # nan
            continue

        rows.append(
            {
                "ticker": ticker,
                "entry_date": entry_date,
                "realized_move_pct": realized_move_pct,
                "implied_move_pct": implied_move_pct,
                "ratio": realized_move_pct / implied_move_pct if implied_move_pct > 0 else float("nan"),
                "blowout": realized_move_pct > implied_move_pct,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calendar-csv", required=True)
    parser.add_argument(
        "--as-of", type=date.fromisoformat, required=True,
        help="Reference 'today' for the rolling lookback window -- events after this date are excluded "
             "entirely. MUST stay at/before the OOS test split's start date when rebuilding a summary "
             "used for backtest validation (see module docstring).",
    )
    parser.add_argument(
        "--lookback-years", type=float, default=3.0,
        help="Only events within this many years before --as-of are analyzed (default: 3.0). This is "
             "the walk-forward 'rolling training window' -- events older than this are dropped entirely, "
             "not just down-weighted, so a ticker's rating reflects recent behavior, not an all-time average.",
    )
    parser.add_argument(
        "--recent-years", type=float, default=1.0,
        help="Width of the 'recent_events' sub-window (default: 1.0 years before --as-of), reported "
             "separately from the full lookback-window --events-- count so a stale-but-technically-in-"
             "window ticker can be told apart from a genuinely freshly-active one.",
    )
    parser.add_argument(
        "--decay-half-life-years", type=float, default=1.5,
        help="Half-life (default: 1.5 years) for recency-WEIGHTING every event's contribution to "
             "weighted_blowout_rate/effective_n, on top of (not instead of) the hard --lookback-years "
             "cutoff. Live-verified 2026-07-30: a recency-activity gate alone (requiring N recent events "
             "to exist) is NOT enough -- AAP had 4 recent events and cleared that gate easily, but 2 of "
             "its last 4 events were blowouts (a real 2023+ structural deterioration, diluted to "
             "invisibility by 10 calm 2020-2022 events in a flat average) and it still ranked as a "
             "top-15 'good' ticker under an unweighted mean. Recency-weighting means a ticker whose "
             "recent events are worse than its older ones gets correctly penalized without having to "
             "throw away the older events' statistical power entirely.",
    )
    parser.add_argument("--csv", default=None, help="Optional path to write the per-event detail rows")
    parser.add_argument(
        "--summary-csv", default=None,
        help="Optional path to write the per-ticker summary (ticker,events,recent_events,mean_ratio,"
             "median_ratio,blowout_rate,worst_ratio) -- this is what strategies.earnings_premium.load_"
             "ticker_quality_win_probs reads to size real positions off each ticker's validated track record.",
    )
    args = parser.parse_args(argv)

    lookback_start = args.as_of - timedelta(days=round(args.lookback_years * 365.25))
    recent_start = args.as_of - timedelta(days=round(args.recent_years * 365.25))

    calendar = pd.read_csv(args.calendar_csv, parse_dates=["date"])
    calendar = calendar[(calendar["date"].dt.date > lookback_start) & (calendar["date"].dt.date <= args.as_of)]
    print(
        f"Analyzing events in ({lookback_start}, {args.as_of}] -- {len(calendar)} calendar rows after "
        f"the rolling {args.lookback_years}-year lookback filter."
    )
    by_ticker = calendar.groupby("ticker")["date"].apply(lambda s: [d.date() for d in s]).to_dict()

    ds = HistoricalDataSource()
    all_rows = []
    for ticker, dates in sorted(by_ticker.items()):
        rows = analyze_ticker(ds, ticker, dates)
        all_rows.extend(rows)

    if not all_rows:
        print("No usable events -- nothing to report.")
        return 1

    df = pd.DataFrame(all_rows)
    df["is_recent"] = df["entry_date"] > recent_start
    # Exponential-decay recency weight: an event exactly --decay-half-life-years
    # old counts half as much as a fresh one, a quarter as much at 2 half-lives,
    # etc. -- see this arg's help text for why an activity-only recency gate
    # (requiring N recent events to exist, without checking their OUTCOME) was
    # demonstrably insufficient (the AAP case).
    df["age_years"] = df["entry_date"].apply(lambda d: (args.as_of - d).days / 365.25)
    df["weight"] = 0.5 ** (df["age_years"] / args.decay_half_life_years)
    df["weighted_success"] = df["weight"] * (~df["blowout"])

    def _weighted_blowout_rate(group: pd.DataFrame) -> float:
        total_weight = group["weight"].sum()
        return 1.0 - (group["weighted_success"].sum() / total_weight) if total_weight > 0 else float("nan")

    def _recent_blowout_rate(group: pd.DataFrame) -> float:
        # Flat (unweighted) blowout rate within JUST the recent_events subset --
        # live-verified 2026-07-30: a single decay half-life can't cleanly tell
        # an isolated old blowup apart from genuine recent deterioration. AAP
        # (one blowout ~2yr before --as-of, one ~1yr before) still cleared 0.50
        # win_prob at multiple half-life settings (0.54 at 2.5yr) because its
        # OLDER calm events kept propping up the weighted average, even though
        # its most recent 4 events alone were already 25% blowouts. This is
        # reported separately so load_ticker_quality_win_probs can cap
        # confidence at what the recent window ALONE would support, not let
        # old strength paper over recent weakness.
        recent = group[group["is_recent"]]
        return float(recent["blowout"].mean()) if not recent.empty else float("nan")

    summary = (
        df.groupby("ticker")
        .agg(
            events=("ratio", "count"),
            recent_events=("is_recent", "sum"),
            effective_n=("weight", "sum"),
            mean_ratio=("ratio", "mean"),
            median_ratio=("ratio", "median"),
            blowout_rate=("blowout", "mean"),
            worst_ratio=("ratio", "max"),
            mean_implied_move_pct=("implied_move_pct", "mean"),
            std_implied_move_pct=("implied_move_pct", "std"),
        )
        .reset_index()
    )
    weighted_rates = df.groupby("ticker").apply(_weighted_blowout_rate, include_groups=False)
    summary["weighted_blowout_rate"] = summary["ticker"].map(weighted_rates)
    recent_rates = df.groupby("ticker").apply(_recent_blowout_rate, include_groups=False)
    summary["recent_blowout_rate"] = summary["ticker"].map(recent_rates)
    summary = summary.sort_values("weighted_blowout_rate").reset_index(drop=True)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    print("Ratio = realized_move / implied_move (proxy). <1 means the market's own recent IV run-up")
    print("adequately priced this event; >1 means the stock moved more than that implied. weighted_")
    print("blowout_rate/effective_n are recency-decayed (see --decay-half-life-years); blowout_rate/")
    print("events are the flat, unweighted figures for comparison. Sorted best (lowest recency-weighted")
    print("blowout rate) to worst below.\n")
    print(summary.to_string(index=False))

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nPer-event detail written to {args.csv}")
    if args.summary_csv:
        summary.to_csv(args.summary_csv, index=False)
        print(f"Per-ticker summary written to {args.summary_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
