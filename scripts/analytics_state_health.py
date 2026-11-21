#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

State Health report (2026-08-30 Phase 0 deliverable) -- a real, live snapshot
of everything in journal/trades.sqlite3's earnings_strategy_state table (see
execution/strategy_state.py and STATE_AUDIT.md for the persistence layer this
reports on), plus open-position and paper-cycle health signals that depend on
it. Feeds the dashboard's "State Health" section.

This queries the SAME database the real strategy reads/writes -- nothing
here is simulated. If no paper cycle has run since the cooldown-persistence
fix landed, "active cooldowns" will legitimately be empty; that's a correct,
not a broken, result.

Usage:
    python scripts/analytics_state_health.py --db journal/trades.sqlite3
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, ".")
from journal.trade_logger import TradeLogger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="journal/trades.sqlite3")
    parser.add_argument("--out-json", default="output/analytics/state_health.json")
    args = parser.parse_args(argv)

    if not Path(args.db).exists():
        report = {"error": f"no database found at {args.db}", "generated_at": datetime.now(timezone.utc).isoformat()}
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(json.dumps(report, indent=2))
        return 0

    logger = TradeLogger(db_path=args.db)
    try:
        now = datetime.now().date().isoformat()

        # -- active cooldowns --------------------------------------------------
        cooldown_df = logger.load_state("recent_breach_cooldown")
        active_cooldowns = []
        parse_errors = []
        for _, row in cooldown_df.iterrows():
            try:
                value = json.loads(row["state_value"])
                events_remaining = int(value["events_remaining"])
            except (TypeError, ValueError, KeyError) as exc:
                parse_errors.append({"ticker": row["ticker"], "state_type": row["state_type"], "error": str(exc)})
                continue
            active_cooldowns.append({
                "ticker": row["ticker"],
                "events_remaining": events_remaining,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "state_age_days": _age_days(row["updated_at"], now),
            })

        # -- orphaned records: a state row for a ticker with NO trade history at all --
        all_trades = logger.get_trades()
        known_tickers = set(all_trades["underlying"]) if not all_trades.empty else set()
        all_state = pd.read_sql_query("SELECT * FROM earnings_strategy_state", logger._conn)
        orphaned = [
            {"ticker": row["ticker"], "state_type": row["state_type"], "updated_at": row["updated_at"]}
            for _, row in all_state.iterrows()
            if row["ticker"] not in known_tickers
        ]

        # -- open positions (paper mode only -- what this state ultimately protects) --
        open_paper = logger.get_open_trades(mode="paper")
        open_earnings_paper = open_paper[open_paper["strategy"] == "earnings_premium"] if not open_paper.empty else open_paper

        # -- rebuild self-check: does StateManager.rebuild run clean against THIS db? --
        from execution.strategy_state import StateManager
        from strategies.earnings_premium import StubEarningsCalendarProvider
        from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy

        class _NoOpDataSource:
            pass

        state_manager = StateManager(logger)
        probe_strategy = EarningsPremiumV2Strategy(_NoOpDataSource(), StubEarningsCalendarProvider({}))
        rebuild_summary = state_manager.rebuild(probe_strategy, now_ts=now)
        rebuild_ok = len(rebuild_summary.state_errors) == 0

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "as_of_date": now,
            "active_cooldowns": sorted(active_cooldowns, key=lambda r: -r["events_remaining"]),
            "active_cooldown_count": len(active_cooldowns),
            "persistence_errors": parse_errors,
            "orphaned_state_records": orphaned,
            "orphaned_count": len(orphaned),
            "open_positions_paper_total": int(len(open_paper)),
            "open_positions_earnings_paper": int(len(open_earnings_paper)),
            "state_rebuild_ok": rebuild_ok,
            "state_rebuild_cooldowns_restored": rebuild_summary.cooldowns_restored,
            "state_rebuild_errors": rebuild_summary.state_errors,
        }
    finally:
        logger.close()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2))
    print(f"\nWrote -> {args.out_json}")
    return 0


def _age_days(iso_ts: str, now_iso_date: str) -> int | None:
    try:
        updated = datetime.fromisoformat(str(iso_ts)[:10])
        now = datetime.fromisoformat(now_iso_date)
        return (now - updated).days
    except ValueError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
