#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Realized-move/implied-move and IV-crush distributions, PLUS the Phase 4
exit-reason breakdown (frequency/avg P&L/contribution/expectancy/win rate
per exit_reason) -- both requested in the 2026-08-30 dashboard extension.

Why this is a REPLAY, not a CSV read: output/analytics/trades_master.csv
only persists ENTRY-side fields (baseline_iv, implied_move_pct,
entry_underlying_price) -- the trade journal never stores the underlying's
exit-day spot price or exit-day IV. To get "how far did the stock actually
move" and "how much did IV actually crush", this re-fetches each trade's
exit-day spot/chain from the SAME HistoricalDataSource the original backtest
used, and reuses strategies.earnings_premium.EarningsPremiumStrategy's own
_reprice_modeled_chain/_far_baseline_iv methods directly -- not a parallel
reimplementation -- so this can never silently drift from what
_manage_exits itself actually computes at exit time. Every number here is
real (re-derived from the same underlying price/IV cache the backtest read),
not synthetic.

Usage:
    python scripts/analytics_exit_mechanics.py --trades-csv output/analytics/trades_master.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from backtest.data_loader import HistoricalDataSource
from gateway.chain_parser import select_by_delta
from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider, _to_date


def _hist(values: pd.Series, bins: int = 30) -> dict:
    values = pd.Series(values).dropna()
    if values.empty:
        return {"counts": [], "bin_edges": [], "n": 0}
    counts, edges = np.histogram(values, bins=bins)
    return {
        "counts": counts.tolist(), "bin_edges": [round(float(e), 4) for e in edges], "n": int(len(values)),
        "mean": float(values.mean()), "median": float(values.median()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()), "max": float(values.max()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trades-csv", default="output/analytics/trades_master.csv")
    parser.add_argument("--out-json", default="output/analytics/exit_mechanics.json")
    parser.add_argument("--limit", type=int, default=None, help="cap the number of trades replayed (for a quick smoke test)")
    parser.add_argument("--out-per-trade-csv", default="output/analytics/exit_mechanics_per_trade.csv",
                         help="per-trade (trade_id, ticker, realized_over_implied) -- feeds Phase 3 ticker analysis")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.trades_csv, parse_dates=["entry_ts", "exit_ts"])
    if args.limit:
        df = df.head(args.limit)

    ds = HistoricalDataSource()
    strategy = EarningsPremiumStrategy(ds, StubEarningsCalendarProvider({}))

    realized_over_implied = []
    iv_crush_ratio = []  # current_iv / baseline_iv at exit -- 1.0 = no crush at all, <1.0 = crushed
    skipped_no_price_history = 0
    atm_selection_failed = 0
    atm_selection_succeeded = 0
    same_day_expiration_count = 0
    per_trade_rows = []  # feeds Phase 3 ticker analysis (--out-per-trade-csv)

    for _, row in df.iterrows():
        ticker = row["ticker"]
        exit_date = _to_date(row["exit_ts"])
        expiration = _to_date(row["expiration"]) if pd.notna(row["expiration"]) else None
        entry_spot = row["entry_underlying_price"]
        implied_move = row["implied_move_pct"]
        baseline_iv = row["baseline_iv"]
        if pd.isna(entry_spot) or pd.isna(implied_move) or entry_spot <= 0 or implied_move <= 0 or expiration is None:
            skipped_no_price_history += 1
            continue
        try:
            exit_spot = ds.get_spot(ticker, exit_date)
        except Exception:
            skipped_no_price_history += 1
            continue

        # realized-move/implied-move needs only entry/exit SPOT -- no chain at
        # all, so this is unaffected by the ATM-selection issue below.
        realized_move_pct = abs(exit_spot - entry_spot) / entry_spot
        realized_over_implied.append(realized_move_pct / implied_move)

        if expiration == exit_date:
            same_day_expiration_count += 1

        # current_iv (for the IV-crush ratio) DOES need a chain lookup -- and
        # this is where a real, previously-undocumented finding showed up
        # (see the module docstring update / dashboard note this script's
        # results fed): every earnings_premium exit happens ON the position's
        # own expiration date (1-DTE, checked the very next on_bar call) --
        # model_chain_snapshot's own dte=(expiration-quote_date).days is
        # therefore ALWAYS 0 at exit, and Black-Scholes at zero time-to-
        # expiry collapses delta to a step function (0 or 1, never near
        # 0.50) -- select_by_delta's ATM lookup structurally cannot succeed.
        # _manage_exits' own code silently falls back to `current_iv =
        # position.baseline_iv` whenever this happens (see its comment) --
        # this replay reproduces that exact fallback rather than hiding it,
        # so the iv_crush_ratio distribution honestly shows what the
        # backtest's OWN exit logic actually computes, degeneracy included.
        current_iv = baseline_iv
        if pd.notna(baseline_iv) and baseline_iv > 0:
            try:
                chain = ds.get_chain(ticker, expiration, exit_date)
                if not chain.empty and str(chain.iloc[0].get("source")) == "MODELED":
                    reprice = strategy._reprice_modeled_chain(ticker, exit_date, expiration, exit_spot, chain)
                    if reprice is not None and not reprice.empty:
                        chain = reprice
                atm_call = select_by_delta(chain, 0.50, "CALL", tolerance=0.15)
                atm_put = select_by_delta(chain, 0.50, "PUT", tolerance=0.15)
                if atm_call is not None and atm_put is not None:
                    current_iv = float((atm_call["iv"] + atm_put["iv"]) / 2)
                    atm_selection_succeeded += 1
                else:
                    atm_selection_failed += 1
            except Exception:
                atm_selection_failed += 1
            iv_crush_ratio.append(current_iv / baseline_iv)

        per_trade_rows.append({
            "trade_id": row.get("trade_id"), "ticker": ticker,
            "realized_over_implied": realized_move_pct / implied_move,
        })

    if per_trade_rows:
        pd.DataFrame(per_trade_rows).to_csv(args.out_per_trade_csv, index=False)

    report = {
        "n_replayed": len(realized_over_implied),
        "n_skipped_no_price_history": int(skipped_no_price_history),
        "same_day_expiration_count": int(same_day_expiration_count),
        "same_day_expiration_pct": float(same_day_expiration_count / max(len(realized_over_implied), 1)),
        "atm_selection_succeeded": int(atm_selection_succeeded),
        "atm_selection_failed": int(atm_selection_failed),
        "atm_selection_failure_rate": float(atm_selection_failed / max(atm_selection_succeeded + atm_selection_failed, 1)),
        "realized_over_implied_move": _hist(pd.Series(realized_over_implied).clip(0, 4), bins=40),
        "iv_crush_ratio": _hist(pd.Series(iv_crush_ratio).clip(0, 3), bins=40),
        "iv_crush_ratio_caveat": (
            "current_iv falls back to baseline_iv whenever ATM delta selection fails at exit "
            "(see atm_selection_failure_rate) -- when that rate is high, this distribution mostly "
            "reflects the fallback (ratio == 1.0 exactly), not genuinely measured IV crush."
        ),
    }

    # -- Phase 4: exit-reason breakdown (from the CSV directly, no replay needed) --
    exit_stats = {}
    for reason, sub in df.groupby("exit_reason"):
        pnl = sub["realized_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        exit_stats[reason] = {
            "count": int(len(sub)),
            "pct_of_trades": float(len(sub) / len(df)),
            "avg_pnl": float(pnl.mean()),
            "total_pnl": float(pnl.sum()),
            "pct_of_total_pnl": float(pnl.sum() / df["realized_pnl"].sum()) if df["realized_pnl"].sum() != 0 else None,
            "expectancy": float(pnl.mean()),
            "win_rate": float((pnl > 0).mean()),
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else None),
        }
    report["exit_reason_breakdown"] = exit_stats
    report["exit_reason_caveat"] = (
        "Only two exit_reason values ever appear in this project's backtest history: iv_crush_exit and "
        "breach_exit -- stop_loss_exit and time_stop have NEVER fired. This is not evidence they're "
        "unneeded: decide_exit checks iv_crush BEFORE time_stop, and (per this script's own replay "
        "finding above) the iv_crush check is trivially satisfied whenever ATM delta selection fails at "
        "exit, which happens for effectively 100% of MODELED-chain exits (they occur on the position's "
        "own 0-DTE expiration date). So 'iv_crush_exit' here functionally means 'did not breach', not "
        "'IV was measured to have genuinely crushed' -- the P&L booked for these trades is still exactly "
        "correct (it's computed from real exit-day intrinsic value, unaffected by this), but the LABEL "
        "does not distinguish a real crush from an untested code path. time_stop (EARNINGS_MAX_HOLD_MINUTES) "
        "is therefore completely unexercised by any backtest to date."
    )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, default=str)

    print(f"Replayed {report['n_replayed']} trades (skipped {report['n_skipped_no_price_history']} -- no price history)")
    print(f"\n*** FINDING: {report['same_day_expiration_pct']*100:.1f}% of exits happen ON the position's own expiration date "
          f"(1-DTE, checked the very next on_bar call) -- ATM delta selection failed at exit for "
          f"{report['atm_selection_failure_rate']*100:.1f}% of chain lookups attempted "
          f"({report['atm_selection_failed']}/{report['atm_selection_succeeded']+report['atm_selection_failed']}). ***")
    print("When ATM selection fails, _manage_exits' own code falls back to current_iv=baseline_iv, "
          "which trivially satisfies check_iv_crush_exit -- see iv_crush_ratio's caveat below and "
          "the exit_reason_breakdown's own note.")
    print("\nRealized/implied move ratio:", json.dumps({k: v for k, v in report["realized_over_implied_move"].items() if k != "counts" and k != "bin_edges"}, indent=2))
    print("\nIV crush ratio (current_iv / baseline_iv at exit):", json.dumps({k: v for k, v in report["iv_crush_ratio"].items() if k != "counts" and k != "bin_edges"}, indent=2))
    print("\n=== Exit reason breakdown ===")
    for reason, stats in sorted(exit_stats.items(), key=lambda kv: -kv[1]["total_pnl"]):
        pf = stats["profit_factor"]
        pf_str = f"{pf:.2f}" if pf is not None and np.isfinite(pf) else str(pf)
        print(f"  {reason:16s} n={stats['count']:4d} ({stats['pct_of_trades']*100:5.1f}%)  "
              f"total_pnl=${stats['total_pnl']:>11,.0f} ({stats['pct_of_total_pnl']*100 if stats['pct_of_total_pnl'] is not None else float('nan'):6.1f}% of total)  "
              f"win_rate={stats['win_rate']:.3f}  PF={pf_str:>6s}  expectancy=${stats['expectancy']:>9,.2f}")

    print(f"\nWrote -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
