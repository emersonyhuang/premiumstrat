#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Driver for backtest/earnings_kelly_sweep.py's three parameter sweeps
(EARNINGS_KELLY_FRACTION, EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE,
EARNINGS_MAX_TICKER_PROFIT_SHARE). Runs against the out-of-sample window
(output/earnings_calendar_test.csv, 2025-01-28 onward) and the ticker
ratings built from the earlier training window (output/earnings_ticker_
quality_summary.csv) -- see that sweep module's docstring for why the OOS
split matters here specifically.

Usage
------------------------------------------------------------------------------
    python scripts/run_earnings_risk_sweeps.py
    python scripts/run_earnings_risk_sweeps.py --start 2025-01-28 --end 2026-07-27 --out-dir output
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest.earnings_kelly_sweep import (
    format_sweep_markdown, run_earnings_concentration_cap_sweep, run_earnings_kelly_sweep,
    run_earnings_profit_cap_sweep,
)
from strategies.earnings_premium import load_ticker_quality_win_probs

DEFAULT_CALENDAR_CSV = "output/earnings_calendar_test.csv"
DEFAULT_TICKER_QUALITY_CSV = "output/earnings_ticker_quality_summary.csv"


def _load_calendar_csv(path: str) -> dict:
    calendar: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = datetime.strptime(row["date"][:10], "%Y-%m-%d").date()
            calendar.setdefault(d, []).append(row["ticker"])
    return calendar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calendar-csv", default=DEFAULT_CALENDAR_CSV)
    parser.add_argument("--ticker-quality-csv", default=DEFAULT_TICKER_QUALITY_CSV)
    parser.add_argument("--start", default="2025-01-28")
    parser.add_argument(
        "--end", default="2025-12-23",
        help="Cached price/IV history only extends to 2025-12-30 as of 2026-07-29 (live-verified: a "
             "run through the calendar's full 2026-07-27 end date raised DataNotFoundError on stale "
             "cached data) -- refresh the cache before raising this past that coverage.",
    )
    parser.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    parser.add_argument("--out-dir", default="output")
    args = parser.parse_args(argv)

    calendar = _load_calendar_csv(args.calendar_csv)
    ticker_quality = load_ticker_quality_win_probs(args.ticker_quality_csv)
    print(f"Loaded {sum(len(v) for v in calendar.values())} calendar rows, {len(ticker_quality)} rated tickers.")
    print(f"Sweeping over {args.start}..{args.end} (OOS window)\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("EARNINGS_KELLY_FRACTION sweep")
    print("=" * 100)
    df_kelly = run_earnings_kelly_sweep(
        args.start, args.end, calendar, ticker_quality, starting_net_liq=args.starting_net_liq,
    )
    print(format_sweep_markdown(df_kelly, "EARNINGS_KELLY_FRACTION"))
    df_kelly.to_csv(out_dir / "earnings_sweep_kelly_fraction.csv", index=False)
    print(f"\nWritten to {out_dir / 'earnings_sweep_kelly_fraction.csv'}\n")

    print("=" * 100)
    print("EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE sweep")
    print("=" * 100)
    df_bpr_cap = run_earnings_concentration_cap_sweep(
        args.start, args.end, calendar, ticker_quality, starting_net_liq=args.starting_net_liq,
    )
    print(format_sweep_markdown(df_bpr_cap, "EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE"))
    df_bpr_cap.to_csv(out_dir / "earnings_sweep_bpr_cap.csv", index=False)
    print(f"\nWritten to {out_dir / 'earnings_sweep_bpr_cap.csv'}\n")

    print("=" * 100)
    print("EARNINGS_MAX_TICKER_PROFIT_SHARE sweep")
    print("=" * 100)
    df_profit_cap = run_earnings_profit_cap_sweep(
        args.start, args.end, calendar, ticker_quality, starting_net_liq=args.starting_net_liq,
    )
    print(format_sweep_markdown(df_profit_cap, "EARNINGS_MAX_TICKER_PROFIT_SHARE"))
    df_profit_cap.to_csv(out_dir / "earnings_sweep_profit_cap.csv", index=False)
    print(f"\nWritten to {out_dir / 'earnings_sweep_profit_cap.csv'}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
