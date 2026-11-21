#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

CLI entrypoint / orchestrator for the ETF Premium and Earnings Premium strategies.

MODE only ever takes "backtest" or "paper" (config.py enforces this at import
time). There is no "live", "--live", or "--real" subcommand or flag anywhere in
this CLI, and no code path in this project constructs a trade context against
TrdEnv.REAL — every `paper` subcommand routes exclusively to Moomoo's
TrdEnv.SIMULATE paper-trading environment via a locally running OpenD gateway.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from journal.trade_logger import TradeLogger

_log = logging.getLogger(__name__)


def _current_us_trading_date():
    """
    The US trading-day date this cycle should evaluate -- deliberately NOT
    datetime.date.today() (this process's OS-local calendar date). Live-
    verified 2026-07-29: this host's local clock is Taipei time (UTC+8), a
    12-13 hour gap from US Eastern depending on DST -- date.today() run at
    Taipei's local afternoon is already the NEXT calendar day relative to
    the US trading session that just closed. strategies.earnings_premium's
    entire day-alignment (matching the forward calendar's entry-date column
    via get_earnings_tonight(as_of_date)) silently breaks under that offset:
    a scheduled run intending to catch "tonight's" earnings would ask the
    calendar about the WRONG calendar date and find nothing, or worse, catch
    the wrong night's events on a host whose local date only sometimes
    disagrees with US Eastern's (e.g. a US-based host, where this function
    is still correct but a no-op).
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("America/New_York")).date()


def _build_backtest_data_source():
    from backtest.data_loader import HistoricalDataSource

    return HistoricalDataSource()


def _build_notifier():
    """Single entry point every `paper` subcommand uses to build its (optional) email notifier."""
    from alerts.notifier import build_notifier_from_env

    return build_notifier_from_env()


def _build_paper_client_and_data_source():
    """
    Single entry point every `paper` subcommand uses to open its broker
    connection (config.BROKER picks Moomoo or IBKR). Closes any connection
    left dangling by a previous call in this process (e.g. a prior invocation
    that crashed before reaching its own close()) before opening a fresh one —
    both gateways only allow a limited number of concurrent connections, so
    leftover open ones can block a new login. Callers own the returned
    client's lifecycle and must close it themselves (see the try/finally in
    each cmd_paper_* function below, and paper_daemon.py for the long-running
    equivalent).
    """
    from gateway.live_data_source import LiveDataSource

    if config.BROKER == "ibkr":
        from gateway.ibkr_client import IBKRClient, close_dangling_connections

        closed = close_dangling_connections()
        if closed:
            print(f"Closed {closed} dangling IBKR connection(s) from a previous run before starting.")
        client = IBKRClient(mode="paper")
    else:
        from gateway.moomoo_client import MoomooClient, close_dangling_connections

        closed = close_dangling_connections()
        if closed:
            print(f"Closed {closed} dangling Moomoo connection(s) from a previous run before starting.")
        client = MoomooClient(mode="paper")

    return client, LiveDataSource(client)


def _print_table(df: pd.DataFrame) -> None:
    if df.empty:
        print("(no rows)")
        return
    print(df.to_string(index=False))


def _log_decisions(decision_log: list, path: str = "logs/earnings_decisions.jsonl") -> None:
    """
    Persists strategy.decision_log entries produced by ONE cmd_paper_earnings_
    run invocation -- added 2026-08-28, the same day EarningsPremiumV2Strategy
    went live. Before this, decision_log lived only in that single process's
    memory and was discarded on exit (every `paper earnings run` invocation
    is a fresh OS process -- see this command's own docstring), meaning the
    veto cascade, cold_start_win_prob, and cooldown_skipped outcomes this
    module's whole design is meant to make auditable were NEVER actually
    visible anywhere live, only in backtest's ad hoc JSON dumps. Appends one
    JSON line per decision (so a crash mid-cycle loses nothing already
    written, and `grep`/`jq` work directly against the file) and prints a
    concise one-line summary per entry to stdout, which the polling wrapper
    (scripts/run_earnings_paper_cycle.ps1) already redirects into that
    invocation's own logs/paper_earnings_*.log.
    """
    import json as _json

    if not decision_log:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for entry in decision_log:
            f.write(_json.dumps(entry, default=str) + "\n")
            summary = entry.get("outcome") or entry.get("failed_layer") or "unknown"
            if entry.get("failed_layer") and entry.get("outcome") != entry.get("failed_layer"):
                summary += f" (failed_layer={entry['failed_layer']})"
            if entry.get("cold_start_win_prob") is not None:
                summary += f" (cold_start_win_prob={entry['cold_start_win_prob']:.3f})"
            if "cooldown_events_remaining_after" in entry:
                summary += f" (cooldown_events_remaining_after={entry['cooldown_events_remaining_after']})"
            print(f"[decision] {entry.get('date')} {entry.get('ticker')}: {summary}")


def _print_report(report: dict) -> None:
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        elif isinstance(value, pd.DataFrame):
            print(f"{key}:")
            if value.empty:
                print("  (no rows)")
            else:
                for line in value.to_string(index=False).splitlines():
                    print(f"  {line}")
        elif isinstance(value, pd.Series):
            print(f"{key}: ({len(value)} points)")
        else:
            print(f"{key}: {value}")


# -- download-data (ingest scripts/download_ibkr_data.py's output into the local cache) --


def cmd_download_data(args) -> int:
    """
    Ingests scripts/download_ibkr_data.py's per-ticker output CSVs (default:
    ./output/) into the internal backtest/_cache/{prices,iv} format the engine
    reads. This is a pure file-reshaping step, no network access -- run
    scripts/download_ibkr_data.py first (it's what actually talks to IBKR).
    """
    from backtest.data_loader import ingest_ibkr_output

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — nothing to ingest.")
        return 1

    results = ingest_ibkr_output(args.ibkr_output_dir, config.ETF_BASKET)

    print("Ingestion complete.")
    for section, tickers in results.items():
        print(f"{section}:")
        for ticker, status in tickers.items():
            print(f"  {ticker}: {status}")

    missing = [t for t, status in results["prices"].items() if status == "missing"]
    if missing:
        print(
            f"\nNo IBKR output file found for: {', '.join(missing)} -- run "
            f"scripts/download_ibkr_data.py --tickers {' '.join(missing)} first "
            f"(expected at {args.ibkr_output_dir}/<TICKER>_daily_data_2021_2025.csv)."
        )
    return 0


# -- screen -----------------------------------------------------------------------


def cmd_screen(args) -> int:
    from strategies import vrp_screen

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    client = None
    if config.MODE == "backtest":
        ds = _build_backtest_data_source()
    else:
        client, ds = _build_paper_client_and_data_source()

    try:
        price_data = {t: ds.get_price_series(t) for t in config.ETF_BASKET}
        iv_data = {t: ds.get_iv_series(t) for t in config.ETF_BASKET}
        watchlist = vrp_screen.run_screen(price_data, iv_data, as_of_date=args.as_of)
        _print_table(watchlist)
    finally:
        if client is not None:
            client.close()
    return 0


def cmd_validate_universe(args) -> int:
    """
    Dry-run ingestion check ("--test-ingestion" style): for every ticker in
    config.ETF_BASKET, attempts to load one day's IV/RV and verifies it's
    present, positive, plausible, and on the same scale as its counterpart --
    without running a backtest or opening any position. Run this before a
    full backtest any time you add a ticker to ETF_BASKET.
    """
    from backtest.data_loader import validate_universe_ingestion

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    ds = _build_backtest_data_source()
    report = validate_universe_ingestion(ds, config.ETF_BASKET, as_of_date=args.as_of)
    _print_table(report)

    fail_count = int((report["status"] == "FAIL").sum())
    pass_count = int((report["status"] == "PASS").sum())
    skip_count = int((report["status"] == "SKIPPED").sum())
    print(f"\n{pass_count} passed, {fail_count} failed, {skip_count} skipped (not yet ingested -- see 'download-data')")
    return 1 if fail_count > 0 else 0


# -- backtest -----------------------------------------------------------------------


def cmd_backtest_etf(args) -> int:
    from backtest.engine import BacktestEngine
    from risk.friday_roll import EtfPremiumWithRoll
    from strategies.etf_premium import EtfPremiumStrategy

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    ds = _build_backtest_data_source()
    with TradeLogger() as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=args.starting_net_liq)
        strategy = EtfPremiumStrategy(ds)
        # A multi-day backtest must roll expiring positions itself each day (a
        # real deployment instead runs `paper roll-friday` on a schedule) — see
        # EtfPremiumWithRoll's docstring.
        runner = EtfPremiumWithRoll(strategy, mode="backtest")
        trading_days = list(pd.bdate_range(args.start, args.end))
        summary = engine.run(runner, trading_days)

    print("ETF Premium backtest complete.")
    _print_report(summary)
    return 0


def cmd_backtest_earnings(args) -> int:
    from backtest.engine import BacktestEngine
    from strategies.earnings_premium import (
        EarningsPremiumStrategy, StubEarningsCalendarProvider, load_ticker_iv_richness_baseline,
        load_ticker_quality_win_probs,
    )

    calendar = StubEarningsCalendarProvider(_load_earnings_calendar_csv(args.calendar_csv))
    if not calendar.calendar:
        print("No earnings calendar supplied (--calendar-csv) — nothing to scan. See "
              "strategies/earnings_premium.py:EarningsCalendarProvider to wire your own source.")

    ticker_quality = load_ticker_quality_win_probs(args.ticker_quality_csv) if args.ticker_quality_csv else None
    iv_richness_baseline = load_ticker_iv_richness_baseline(args.ticker_quality_csv) if args.ticker_quality_csv else None
    if args.ticker_quality_csv:
        print(f"Loaded win-prob sizing input for {len(ticker_quality)} tickers from {args.ticker_quality_csv}")
    else:
        print("No --ticker-quality-csv supplied -- every ticker sizes off config.KELLY_WIN_PROB_FLOOR "
              "(the most conservative assumption). See scripts/analyze_earnings_ticker_quality.py --summary-csv.")

    ds = _build_backtest_data_source()
    with TradeLogger() as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=args.starting_net_liq)
        strategy = EarningsPremiumStrategy(
            ds, calendar, ticker_quality=ticker_quality, iv_richness_baseline=iv_richness_baseline,
        )
        trading_days = list(pd.bdate_range(args.start, args.end))
        summary = engine.run(strategy, trading_days)

    print("Earnings Premium backtest complete.")
    _print_report(summary)
    return 0


def cmd_backtest_report(args) -> int:
    from backtest.report import generate_report

    with TradeLogger() as logger:
        if args.list_runs:
            _print_table(logger.get_run_ids(mode="backtest"))
            return 0
        report = generate_report(logger, mode="backtest", start=args.start, end=args.end, run_id=args.run_id)

    print(f"# {report['disclaimer']}")
    _print_report(report)

    if args.csv:
        from journal.performance import export_report_csv

        export_report_csv(report, args.csv)
        print(f"Written to {args.csv}")
    return 0


def cmd_sweep_kelly(args) -> int:
    """
    Re-runs the ETF Premium backtest once per KELLY_FRACTION candidate over
    [args.start, args.end] (default 0.10..0.60 step 0.05), each in a fully
    isolated in-memory journal, and prints total net PnL / max drawdown (% of
    NAV) / peak portfolio BPR for each -- so the utilization-vs-drawdown
    tradeoff is visible across the whole range, not just the current setting.
    Restores config.KELLY_FRACTION afterward regardless of outcome.
    """
    from backtest.kelly_sweep import format_sweep_markdown, run_kelly_sweep

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    fractions = [round(f, 2) for f in args.fractions] if args.fractions else None
    df = run_kelly_sweep(
        start=args.start, end=args.end, fractions=fractions, starting_net_liq=args.starting_net_liq,
    )
    print(format_sweep_markdown(df))
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Written to {args.csv}")
    return 0


def cmd_sweep_vrp_spread(args) -> int:
    """
    Re-runs the ETF Premium backtest once per VRP_SIZING_BASELINE_SPREAD candidate
    over [args.start, args.end] (default 0.02..0.12 step 0.01), each in a fully
    isolated in-memory journal, and prints total net PnL / max drawdown (% of
    NAV) / peak portfolio BPR / the size_multiplier==1.0 bucket's own PnL for
    each -- so it's visible whether raising the threshold actually filters out
    the loss-making thin-edge bucket instead of just guessing. Restores
    config.VRP_SIZING_BASELINE_SPREAD afterward regardless of outcome.
    """
    from backtest.vrp_spread_sweep import format_sweep_markdown, run_vrp_spread_sweep

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    spreads = [round(s, 2) for s in args.spreads] if args.spreads else None
    df = run_vrp_spread_sweep(
        start=args.start, end=args.end, spreads=spreads, starting_net_liq=args.starting_net_liq,
    )
    print(format_sweep_markdown(df))
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Written to {args.csv}")
    return 0


def cmd_screen_outliers(args) -> int:
    """
    Runs ONE continuous real backtest over [args.start, args.end] (default:
    current config.ETF_BASKET), computes per-ticker statistics (a one-sample,
    one-tailed t-test on realized PnL per closed trade), and recommends a
    keep/drop split -- a ticker is only recommended for dropping if it has
    enough closed trades (>= --min-trades) AND its mean PnL is statistically
    significantly negative (p < --p-threshold). This is a single backtest +
    statistical pass, NOT optimize-basket's multi-round convergence cycle --
    use this for routine, ongoing universe maintenance; reserve optimize-basket
    for occasional deeper, multi-window validation.
    """
    from backtest.ticker_outlier_screen import (
        compute_ticker_statistics, format_stats_markdown, recommend_outliers, run_single_backtest,
    )

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    trades_df = run_single_backtest(
        start=args.start, end=args.end, candidate_tickers=args.candidates, starting_net_liq=args.starting_net_liq,
    )
    stats_df = compute_ticker_statistics(trades_df, min_trades=args.min_trades)
    print(format_stats_markdown(stats_df))
    keep, drop = recommend_outliers(stats_df, p_threshold=args.p_threshold)
    print(f"\nRecommended KEEP ({len(keep)}): {keep}")
    print(f"Recommended DROP ({len(drop)}): {drop}")
    if args.csv:
        stats_df.to_csv(args.csv, index=False)
        print(f"Written to {args.csv}")
    return 0


def cmd_correlation_report(args) -> int:
    """
    Computes trailing return correlation across config.ETF_BASKET (or
    --candidates) as of --as-of (default: today), and flags ticker pairs whose
    |correlation| >= --threshold. Purely informational -- does not touch any
    entry/sizing gate; see backtest.report.compute_return_correlation_matrix's
    docstring for why this basket's real clusters (sector SPDRs, single-country
    EM funds, currency-hedged funds) aren't otherwise surfaced by this
    project's per-ticker/aggregate BPR caps.
    """
    from datetime import date as _date

    from backtest.data_loader import DataNotFoundError
    from backtest.report import compute_return_correlation_matrix, find_correlated_pairs

    tickers = args.candidates or config.ETF_BASKET
    if not tickers:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    ds = _build_backtest_data_source()
    as_of = args.as_of or _date.today().isoformat()
    price_data = {}
    for ticker in tickers:
        try:
            price_data[ticker] = ds.get_price_series(ticker)
        except DataNotFoundError:
            continue

    matrix = compute_return_correlation_matrix(price_data, lookback_days=args.lookback_days, as_of_date=as_of)
    if matrix.empty:
        print("Not enough price history to compute a correlation matrix.")
        return 1

    pairs = find_correlated_pairs(matrix, threshold=args.threshold)
    if pairs.empty:
        print(f"No ticker pairs at or above |correlation| >= {args.threshold or config.CORRELATION_FLAG_THRESHOLD}.")
    else:
        print(f"{len(pairs)} correlated pair(s) at or above the threshold")
        shown = pairs.head(args.top)
        if len(pairs) > args.top:
            print(f"(showing the {args.top} strongest by |correlation| -- pass --top or --csv for the rest)\n")
        else:
            print()
        print(shown.to_string(index=False))
    if args.csv:
        pairs.to_csv(args.csv, index=False)
        print(f"\nWritten {len(pairs)} pair(s) to {args.csv}")
    return 0


def cmd_optimize_basket(args) -> int:
    """
    Runs the ETF Premium backtest once per --windows entry over a candidate
    ticker universe (default: current config.ETF_BASKET), attributes total
    realized PnL per ticker across ALL windows combined, and recommends a
    keep/drop split -- a ticker is only recommended for dropping if it's net
    negative AND net-negative in a strict majority of the windows it actually
    traded in, never on the strength of a single bad window. Prints the
    recommendation; does NOT edit config.py itself.
    """
    from backtest.basket_optimizer import format_attribution_markdown, recommend_basket, run_multi_window_attribution

    windows = []
    for w in args.windows:
        try:
            start, end = w.split(":")
        except ValueError:
            print(f"--windows entry {w!r} must be START:END (e.g. 2022-01-01:2022-12-31)")
            return 1
        windows.append((start, end))

    df = run_multi_window_attribution(
        windows=windows, candidate_tickers=args.candidates, starting_net_liq=args.starting_net_liq,
    )
    print(format_attribution_markdown(df))
    keep, drop = recommend_basket(df, min_windows_tested=args.min_windows_tested)
    print(f"\nRecommended KEEP ({len(keep)}): {keep}")
    print(f"Recommended DROP ({len(drop)}): {drop}")
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Written to {args.csv}")
    return 0


def cmd_sweep_vrp_min_spread(args) -> int:
    """
    Re-runs the ETF Premium backtest once per VRP_SIZING_MIN_TRADEABLE_SPREAD
    candidate over [args.start, args.end] (default 0.000..0.040 step 0.005),
    each in a fully isolated in-memory journal, and prints total net PnL / max
    drawdown (% of NAV) / peak portfolio BPR for each -- this is the entry gate
    (compute_size_multiplier skips any trade at or below it), unlike
    VRP_SIZING_BASELINE_SPREAD which only controls when sizing scales past 1x.
    Restores config.VRP_SIZING_MIN_TRADEABLE_SPREAD afterward regardless of outcome.
    """
    from backtest.vrp_min_spread_sweep import format_sweep_markdown, run_vrp_min_spread_sweep

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    floors = [round(f, 3) for f in args.floors] if args.floors else None
    df = run_vrp_min_spread_sweep(
        start=args.start, end=args.end, floors=floors, starting_net_liq=args.starting_net_liq,
    )
    print(format_sweep_markdown(df))
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Written to {args.csv}")
    return 0


def _load_earnings_calendar_csv(path: str | None) -> dict:
    if not path:
        return {}
    import csv
    from datetime import datetime

    calendar: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = datetime.strptime(row["date"][:10], "%Y-%m-%d").date()
            calendar.setdefault(d, []).append(row["ticker"])
    return calendar


# -- paper (TrdEnv.SIMULATE only) ----------------------------------------------------


def cmd_paper_etf_run(args) -> int:
    from execution.order_router import PaperEngine
    from execution.state_recovery import rebuild_paper_state
    from risk.friday_roll import check_early_exits
    from strategies.etf_premium import EtfPremiumStrategy

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    client, ds = _build_paper_client_and_data_source()
    try:
        with TradeLogger() as logger:
            engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq, notifier=_build_notifier())
            strategy = EtfPremiumStrategy(ds)
            # Every invocation of this command is a separate OS process with no
            # memory of a prior one -- rebuild what's already open from the trade
            # journal before doing anything else, or this cycle would think the
            # portfolio is empty and could re-enter positions that already exist
            # (see execution/state_recovery.py's module docstring).
            rebuild_paper_state(engine, strategy, logger, starting_net_liq=args.starting_net_liq)
            today = _current_us_trading_date()
            # Mechanical stop-loss/profit-target check runs every day this command
            # is scheduled (unlike `paper roll-friday`, which only runs on
            # expiration day) -- see risk.friday_roll.check_early_exits.
            check_early_exits(engine, strategy, today, mode="paper")
            strategy.on_bar(engine, today)
    finally:
        client.close()
    print(f"Paper ETF Premium cycle complete (broker={config.BROKER}, paper/simulated only).")
    return 0


def cmd_paper_earnings_run(args) -> int:
    from execution.earnings_state_recovery import rebuild_paper_state_earnings
    from execution.order_router import PaperEngine
    from risk.market_regime import load_vix_history
    from strategies.earnings_premium import (
        StubEarningsCalendarProvider, load_ticker_iv_richness_baseline, load_ticker_quality_win_probs,
    )
    from strategies.earnings_premium_v2 import (
        EarningsPremiumV2Strategy, load_ticker_surprise_history, load_ticker_worst_ratios,
    )

    # Live/paper strategy switched from the legacy naked-strangle-only
    # EarningsPremiumStrategy to EarningsPremiumV2Strategy on 2026-08-28,
    # alongside expanding from the curated 87-ticker pool to the full ~2,014-
    # ticker rated universe (output/earnings_ticker_quality_summary.csv was
    # ALREADY loaded here unfiltered by any pool list -- live-verified while
    # making this change: there was never an actual pool restriction at this
    # CLI layer, only in the separate backtest-comparison scripts, so this
    # switch is really just the strategy CLASS, not a new ticker list).
    # Reverses an earlier, explicit decision (see strategies/earnings_
    # premium_v2.py's module docstring) to keep V2 backtest-only "until it
    # and the iron-condor variant clear out-of-sample validation" -- made
    # after: (1) a from-scratch cross-sectional model independently
    # confirmed V2's win_prob*richness_z architecture already captures the
    # real signal: MEMORY earnings_premium_cross_sectional_model_no_win.md;
    # (2) a full-universe V2 backtest without any hand-curation produced
    # HIGHER aggregate P&L than the curated 87-pool ($588,622 vs $434,678)
    # with peak portfolio BPR utilization essentially unchanged (11.43% vs
    # 11.40%); (3) the one new tail-risk pattern that surfaced (SHOO: three
    # breach_exits in one run, each worse than the last) was traced to a
    # specific, now-fixed gap (config.EARNINGS_V2_COOLDOWN_*) rather than
    # left unaddressed. worst_ratios/surprise_history/vix_series are new
    # here (V2 accepts them, legacy didn't) -- surprise_history/vix_series
    # feed diagnostic-only decision_log fields (never gate anything, see
    # earnings_premium_v2.py's module docstring point 5); worst_ratios feeds
    # the real Layer 2 tail-risk hard veto and structure choice.

    # --exits-only: deliberate, narrow exception to execution/scheduling.py's
    # documented "one consolidated cycle per day" design -- added 2026-08-28
    # after watching a real earnings-options backtest (72,500 events,
    # "Volatility Vibes" YouTube channel) whose single clearest finding was
    # that holding a short-vol earnings position until the NEXT day's close
    # was "a consistent loser" (post-earnings-announcement drift bleeding
    # back the IV-crush gain), while exiting ~15 minutes after the initial
    # post-earnings reaction was the profitable bucket. This project's normal
    # cycle runs once, at 16:15 ET (see scripts/run_earnings_paper_cycle.ps1)
    # -- for an overnight 1-DTE earnings position, that means the FIRST exit
    # check ever happens a full trading session after the reaction, landing
    # in the losing bucket by construction, not the winning one, regardless
    # of stock-selection quality. Cannot be backtest-validated (this project
    # has no intraday historical data -- scripts/download_ibkr_data.py only
    # ever pulls "1 day" bars) -- this is a live/paper-only change, justified
    # by the video's own real historical evidence plus the independently
    # well-established PEAD academic literature, not a validated backtest
    # number of our own.
    #
    # Implementation stays minimal on purpose: reuses this SAME command's
    # state recovery (rebuild_paper_state_earnings reads the one shared trade
    # journal, so an early exits-only run and the normal 16:15 run see
    # consistent state) and the SAME generic --run-time/--last-run-marker
    # self-gating primitives (execution/scheduling.py), just pointed at a
    # different time and a separate marker file so the two cycles' "have I
    # run today" bookkeeping doesn't collide. It skips strategy._scan_and_enter
    # entirely -- an early-morning check has no business opening NEW
    # positions, only closing ones already held overnight into today's print.
    if args.exits_only:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from execution.scheduling import parse_run_time, read_last_run_date, should_run_now, write_last_run_date

        if args.run_time:
            run_time = parse_run_time(args.run_time)
            now = datetime.now(ZoneInfo("America/New_York"))
            last_run_date = read_last_run_date(args.last_run_marker)
            if not should_run_now(now, run_time, last_run_date):
                print(
                    f"[exits-only] Not yet time to run (US Eastern now={now.isoformat()}, "
                    f"run_time={args.run_time}, last_run_date={last_run_date}) -- exiting without "
                    "connecting to the gateway."
                )
                return 0

        from execution.strategy_state import StateManager

        ticker_quality = load_ticker_quality_win_probs(args.ticker_quality_csv) if args.ticker_quality_csv else None
        iv_richness_baseline = load_ticker_iv_richness_baseline(args.ticker_quality_csv) if args.ticker_quality_csv else None
        worst_ratios = load_ticker_worst_ratios(args.ticker_quality_csv) if args.ticker_quality_csv else {}
        surprise_history = load_ticker_surprise_history()
        vix_series = load_vix_history() if Path("output/vix_history.csv").exists() else None
        calendar = StubEarningsCalendarProvider(_load_earnings_calendar_csv(args.calendar_csv))
        client, ds = _build_paper_client_and_data_source()
        try:
            with TradeLogger() as logger:
                engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq, notifier=_build_notifier())
                state_manager = StateManager(logger)
                strategy = EarningsPremiumV2Strategy(
                    ds, calendar, ticker_quality=ticker_quality, iv_richness_baseline=iv_richness_baseline,
                    worst_ratios=worst_ratios, surprise_history=surprise_history, vix_series=vix_series,
                    cooldown_sink=state_manager.make_cooldown_sink(),
                )
                summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=args.starting_net_liq)
                # Restores _cooldown_remaining from the earnings_strategy_state
                # table -- see execution/strategy_state.py's module docstring.
                # This is the fix for the cooldown-inert-across-restarts bug;
                # without this call, cooldown_sink above still WRITES state
                # correctly, but a freshly-constructed strategy would never
                # READ it back, making persistence a write-only no-op.
                state_summary = state_manager.rebuild(strategy, now_ts=_current_us_trading_date().isoformat())
                print(
                    f"[exits-only] Recovered state from journal: net_liq={summary.net_liq:.2f}, "
                    f"open_positions={summary.positions_recovered} ({summary.tickers_recovered}); "
                    f"cooldowns_restored={state_summary.cooldowns_restored}"
                )
                if state_summary.state_errors:
                    _log.warning("Skipped corrupted strategy state rows: %s", state_summary.state_errors)
                strategy._manage_exits(engine, _current_us_trading_date())
        finally:
            client.close()
        if args.run_time:
            write_last_run_date(args.last_run_marker, _current_us_trading_date())
        print(f"[exits-only] Early exit check complete (broker={config.BROKER}, paper/simulated only).")
        return 0

    # --run-time makes this command safe to invoke repeatedly (e.g. every 15
    # minutes via Task Scheduler/cron) instead of relying on the scheduler
    # itself to fire at exactly the right LOCAL clock time -- live-verified
    # 2026-07-29: this host's local clock is Taipei time, and a fixed local-
    # time trigger meant to approximate "after the US close" needs manual
    # correction twice a year across US DST transitions (Taipei has none).
    # Reusing execution.scheduling.should_run_now against a real US-Eastern-
    # aware `now` sidesteps that entirely -- it's correct on every invocation,
    # regardless of what timezone the host itself is in or what DST state the
    # US is currently in. --run-time is optional (default: run immediately,
    # unchanged one-shot behavior) for manual/ad-hoc invocations.
    if args.run_time:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from execution.scheduling import parse_run_time, read_last_run_date, should_run_now

        run_time = parse_run_time(args.run_time)
        now = datetime.now(ZoneInfo("America/New_York"))
        last_run_date = read_last_run_date(args.last_run_marker)
        if not should_run_now(now, run_time, last_run_date):
            print(
                f"Not yet time to run (US Eastern now={now.isoformat()}, run_time={args.run_time}, "
                f"last_run_date={last_run_date}) -- exiting without connecting to the gateway."
            )
            return 0

    from execution.strategy_state import StateManager

    calendar = StubEarningsCalendarProvider(_load_earnings_calendar_csv(args.calendar_csv))
    ticker_quality = load_ticker_quality_win_probs(args.ticker_quality_csv) if args.ticker_quality_csv else None
    iv_richness_baseline = load_ticker_iv_richness_baseline(args.ticker_quality_csv) if args.ticker_quality_csv else None
    worst_ratios = load_ticker_worst_ratios(args.ticker_quality_csv) if args.ticker_quality_csv else {}
    surprise_history = load_ticker_surprise_history()
    vix_series = load_vix_history() if Path("output/vix_history.csv").exists() else None
    client, ds = _build_paper_client_and_data_source()
    try:
        with TradeLogger() as logger:
            engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq, notifier=_build_notifier())
            state_manager = StateManager(logger)
            strategy = EarningsPremiumV2Strategy(
                ds, calendar, ticker_quality=ticker_quality, iv_richness_baseline=iv_richness_baseline,
                worst_ratios=worst_ratios, surprise_history=surprise_history, vix_series=vix_series,
                cooldown_sink=state_manager.make_cooldown_sink(),
            )
            # Every invocation of this command is a separate OS process with no
            # memory of a prior one -- rebuild what's already open (positions,
            # BPR, and the Kelly/concentration-cap cumulative trackers) from the
            # trade journal before doing anything else, or this cycle would think
            # the book is empty and could re-enter positions that already exist
            # (see execution/earnings_state_recovery.py's module docstring).
            summary = rebuild_paper_state_earnings(engine, strategy, logger, starting_net_liq=args.starting_net_liq)
            # Restores _cooldown_remaining from earnings_strategy_state -- see
            # execution/strategy_state.py's module docstring. Fixes the
            # cooldown-inert-across-restarts bug (2026-08-30 audit finding):
            # cooldown_sink above already WROTE state correctly on every prior
            # cycle; without this call, nothing would ever READ it back.
            state_summary = state_manager.rebuild(strategy, now_ts=_current_us_trading_date().isoformat())
            print(
                f"Recovered state from journal: net_liq={summary.net_liq:.2f}, "
                f"open_positions={summary.positions_recovered} ({summary.tickers_recovered}), "
                f"skipped_incomplete={summary.positions_skipped_incomplete}, "
                f"cumulative_trade_count={summary.cumulative_trade_count}, "
                f"cooldowns_restored={state_summary.cooldowns_restored}"
            )
            if state_summary.state_errors:
                _log.warning("Skipped corrupted strategy state rows: %s", state_summary.state_errors)
            strategy.on_bar(engine, _current_us_trading_date())
            _log_decisions(strategy.decision_log)
    finally:
        client.close()
    if args.run_time:
        # Only reached on a clean completion (an exception above propagates
        # past this, skipping the write) -- a crashed cycle should NOT be
        # marked as "already ran today", so the next poll a few minutes later
        # retries instead of silently skipping the rest of the trading day.
        from execution.scheduling import write_last_run_date

        write_last_run_date(args.last_run_marker, _current_us_trading_date())
    print(f"Paper Earnings Premium cycle complete (broker={config.BROKER}, paper/simulated only).")
    return 0


def cmd_paper_roll_friday(args) -> int:
    from execution.order_router import PaperEngine
    from execution.state_recovery import rebuild_paper_state
    from risk.friday_roll import run_friday_roll
    from strategies.etf_premium import EtfPremiumStrategy

    client, ds = _build_paper_client_and_data_source()
    try:
        with TradeLogger() as logger:
            engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq, notifier=_build_notifier())
            strategy = EtfPremiumStrategy(ds)
            rebuild_paper_state(engine, strategy, logger, starting_net_liq=args.starting_net_liq)
            results = run_friday_roll(engine, strategy, _current_us_trading_date(), mode="paper")
    finally:
        client.close()
    print(f"Friday roll complete: {results}")
    return 0


def cmd_paper_daemon(args) -> int:
    """
    Long-running counterpart to `paper etf run`/`paper roll-friday` -- keeps
    ONE PaperEngine/EtfPremiumStrategy pair alive in memory for as long as
    this process runs (see execution/scheduling.py and
    execution/state_recovery.py's module docstrings for why that matters),
    waking once per trading day at --run-time to run the same
    check_early_exits -> run_friday_roll -> strategy.on_bar cycle
    risk.friday_roll.EtfPremiumWithRoll already composes for backtesting.
    Writes a heartbeat file on every poll tick (not just after a cycle runs)
    so an external watchdog (see scripts/check_heartbeat.py, README.md) can
    detect the process itself dying, not just a failed cycle.
    """
    import time as time_module
    from datetime import datetime
    from pathlib import Path
    from zoneinfo import ZoneInfo

    from execution.order_router import PaperEngine, StopRequested
    from execution.scheduling import parse_run_time, should_run_now
    from execution.state_recovery import rebuild_paper_state
    from risk.friday_roll import EtfPremiumWithRoll
    from strategies.etf_premium import EtfPremiumStrategy

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    run_time = parse_run_time(args.run_time)
    heartbeat_path = Path(args.heartbeat_path)
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    notifier = _build_notifier()

    client, ds = _build_paper_client_and_data_source()
    logger = TradeLogger()
    try:
        engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq, notifier=notifier)
        strategy = EtfPremiumStrategy(ds)
        runner = EtfPremiumWithRoll(strategy, mode="paper")

        summary = rebuild_paper_state(engine, strategy, logger, starting_net_liq=args.starting_net_liq)
        print(
            f"Recovered state from journal: net_liq={summary.net_liq:.2f}, "
            f"positions_recovered={summary.positions_recovered}, "
            f"positions_skipped_no_legs={summary.positions_skipped_no_legs}, "
            f"tickers={summary.tickers_recovered}"
        )
        print(
            f"paper daemon started: broker={config.BROKER}, scheduled run time={args.run_time} US Eastern "
            f"(not this host's own local clock -- see _current_us_trading_date's docstring). Ctrl+C to stop."
        )

        last_run_date = None
        while True:
            now = datetime.now(ZoneInfo("America/New_York"))
            if args.once or should_run_now(now, run_time, last_run_date):
                print(f"[{now.isoformat()}] Running today's cycle...")
                try:
                    runner.on_bar(engine, now.date())
                    bpr_pct = (engine.portfolio_open_bpr / engine.net_liq) if engine.net_liq else 0.0
                    print(
                        f"[{datetime.now(ZoneInfo('America/New_York')).isoformat()}] Cycle complete. "
                        f"net_liq={engine.net_liq:.2f}, portfolio_open_bpr_pct_of_nav={bpr_pct:.4f}"
                    )
                except StopRequested:
                    print(
                        f"[{datetime.now(ZoneInfo('America/New_York')).isoformat()}] STOP sentinel active -- "
                        f"skipped remaining actions this cycle."
                    )
                except Exception as exc:  # noqa: BLE001 - top-level daemon guard: log, alert, keep the process alive
                    _log.exception("paper daemon cycle failed")
                    if notifier is not None:
                        try:
                            notifier.notify_crash("daily paper-trading cycle", exc)
                        except Exception:
                            _log.warning("notifier.notify_crash itself failed", exc_info=True)
                last_run_date = now.date()

            heartbeat_path.write_text(datetime.now().isoformat())
            if args.once:
                break
            time_module.sleep(args.poll_interval_seconds)
    finally:
        client.close()
        logger.close()
    return 0


# -- report -------------------------------------------------------------------------


def cmd_report(args) -> int:
    from journal.performance import export_report_csv, generate_performance_report

    market_price_series = None
    if args.benchmark:
        try:
            market_price_series = _build_backtest_data_source().get_price_series(args.benchmark)
        except Exception as exc:
            # strategy_market_correlation degrades to nan without a benchmark
            # series rather than failing the whole report -- surface why.
            print(f"Could not load benchmark price series for {args.benchmark!r} ({exc}); "
                  f"strategy_market_correlation will be nan. Pass --benchmark '' to silence this.")

    with TradeLogger() as logger:
        if args.list_runs:
            _print_table(logger.get_run_ids(mode=args.mode))
            return 0
        report = generate_performance_report(
            logger, mode=args.mode, market_price_series=market_price_series,
            start=args.start, end=args.end, run_id=args.run_id,
        )

    _print_report(report)
    if args.csv:
        export_report_csv(report, args.csv)
        print(f"Written to {args.csv}")
    return 0


# -- CLI wiring -----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alpha_bot_engine")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Root logging level for this run (default: INFO) -- e.g. strategies/etf_premium.py's "
             "'DEBUG SIZING' bar-by-bar VRP signal log is at DEBUG level (too high-volume for "
             "INFO), so pass DEBUG here to see it.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Also write this run's log output to the given file (in addition to stdout). "
             "Pass a directory-less name to drop it in ./logs/ (created if missing); pass a "
             "path containing a '/' to use it as-is.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser(
        "download-data",
        help="Ingest scripts/download_ibkr_data.py's output into the local backtest price/IV cache "
             "(run that script first -- this step never touches the network)",
    )
    p_download.add_argument(
        "--ibkr-output-dir", default="output",
        help="Directory containing scripts/download_ibkr_data.py's <TICKER>_daily_data_2021_2025.csv files (default: ./output)",
    )
    p_download.set_defaults(func=cmd_download_data)

    p_screen = sub.add_parser("screen", help="Run the VRP screen and print a ranked watchlist")
    p_screen.add_argument("--as-of", default=None)
    p_screen.set_defaults(func=cmd_screen)

    p_validate = sub.add_parser(
        "validate-universe",
        help="Dry-run ingestion check for ETF_BASKET: verifies each ticker's IV/RV load, are "
             "positive, plausible, and on the same scale -- no backtest run, no positions opened",
    )
    p_validate.add_argument("--as-of", default=None)
    p_validate.set_defaults(func=cmd_validate_universe)

    p_backtest = sub.add_parser("backtest", help="Run a historical simulation (the default way to evaluate any parameter change)")
    backtest_sub = p_backtest.add_subparsers(dest="backtest_command", required=True)

    p_bt_etf = backtest_sub.add_parser("etf")
    p_bt_etf.add_argument("--start", required=True)
    p_bt_etf.add_argument("--end", required=True)
    p_bt_etf.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_bt_etf.set_defaults(func=cmd_backtest_etf)

    p_bt_earnings = backtest_sub.add_parser("earnings")
    p_bt_earnings.add_argument("--start", required=True)
    p_bt_earnings.add_argument("--end", required=True)
    p_bt_earnings.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_bt_earnings.add_argument("--calendar-csv", default=None, help="CSV with date,ticker columns; see EarningsCalendarProvider")
    p_bt_earnings.add_argument(
        "--ticker-quality-csv", default=None,
        help="scripts/analyze_earnings_ticker_quality.py's --summary-csv output -- sizes each ticker's "
             "position off its own validated win-rate track record instead of the conservative "
             "KELLY_WIN_PROB_FLOOR default used when this is omitted",
    )
    p_bt_earnings.set_defaults(func=cmd_backtest_earnings)

    p_bt_report = backtest_sub.add_parser("report")
    p_bt_report.add_argument("--start", default=None)
    p_bt_report.add_argument("--end", default=None)
    p_bt_report.add_argument("--csv", default=None)
    p_bt_report.add_argument(
        "--run-id", default=None,
        help="Scope this report to one backtest evaluation (see --list-runs). Without this, "
             "the report aggregates every backtest run ever recorded in the journal, which is "
             "almost never what you want if you've re-run the same date window more than once.",
    )
    p_bt_report.add_argument(
        "--list-runs", action="store_true",
        help="Print every distinct run_id in the journal (with row counts and date range) and exit",
    )
    p_bt_report.set_defaults(func=cmd_backtest_report)

    p_sweep = sub.add_parser(
        "sweep-kelly",
        help="Re-run the ETF Premium backtest once per KELLY_FRACTION candidate (default 0.10-0.60 "
             "step 0.05) and report total PnL / max drawdown %% / peak portfolio BPR %% for each",
    )
    p_sweep.add_argument("--start", required=True)
    p_sweep.add_argument("--end", required=True)
    p_sweep.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_sweep.add_argument(
        "--fractions", type=float, nargs="+", default=None,
        help="Explicit list of KELLY_FRACTION values to test (default: 0.10, 0.15, ..., 0.60)",
    )
    p_sweep.add_argument("--csv", default=None)
    p_sweep.set_defaults(func=cmd_sweep_kelly)

    p_sweep_vrp = sub.add_parser(
        "sweep-vrp-spread",
        help="Re-run the ETF Premium backtest once per VRP_SIZING_BASELINE_SPREAD candidate (default "
             "0.02-0.12 step 0.01) and report total PnL / max drawdown %% / peak portfolio BPR %% / "
             "the size_multiplier==1.0 bucket's own PnL for each",
    )
    p_sweep_vrp.add_argument("--start", required=True)
    p_sweep_vrp.add_argument("--end", required=True)
    p_sweep_vrp.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_sweep_vrp.add_argument(
        "--spreads", type=float, nargs="+", default=None,
        help="Explicit list of VRP_SIZING_BASELINE_SPREAD values to test (default: 0.02, 0.03, ..., 0.12)",
    )
    p_sweep_vrp.add_argument("--csv", default=None)
    p_sweep_vrp.set_defaults(func=cmd_sweep_vrp_spread)

    p_sweep_min = sub.add_parser(
        "sweep-vrp-min-spread",
        help="Re-run the ETF Premium backtest once per VRP_SIZING_MIN_TRADEABLE_SPREAD candidate "
             "(default 0.000-0.040 step 0.005 -- the trade-entry gate, not the 1x-vs-scaled sizing "
             "threshold) and report total PnL / max drawdown %% / peak portfolio BPR %% for each",
    )
    p_sweep_min.add_argument("--start", required=True)
    p_sweep_min.add_argument("--end", required=True)
    p_sweep_min.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_sweep_min.add_argument(
        "--floors", type=float, nargs="+", default=None,
        help="Explicit list of VRP_SIZING_MIN_TRADEABLE_SPREAD values to test (default: 0.000, 0.005, ..., 0.040)",
    )
    p_sweep_min.add_argument("--csv", default=None)
    p_sweep_min.set_defaults(func=cmd_sweep_vrp_min_spread)

    p_optimize = sub.add_parser(
        "optimize-basket",
        help="Run the ETF Premium backtest across multiple historical windows, attribute PnL per "
             "ticker, and recommend a keep/drop split (a ticker is only dropped if net-negative in "
             "a strict majority of the windows it traded in, never from a single window)",
    )
    p_optimize.add_argument(
        "--windows", nargs="+", required=True,
        help="One or more START:END window pairs, e.g. --windows 2021-01-04:2021-12-31 2022-01-03:2022-12-30",
    )
    p_optimize.add_argument(
        "--candidates", nargs="+", default=None,
        help="Ticker universe to test (default: current config.ETF_BASKET)",
    )
    p_optimize.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_optimize.add_argument(
        "--min-windows-tested", type=int, default=2,
        help="Minimum number of windows a ticker must have traded in before it's eligible to be "
             "recommended for dropping (default: 2)",
    )
    p_optimize.add_argument("--csv", default=None)
    p_optimize.set_defaults(func=cmd_optimize_basket)

    p_screen_out = sub.add_parser(
        "screen-outliers",
        help="Run ONE continuous real backtest and statistically flag tickers whose per-trade PnL is "
             "significantly negative (one-sample t-test) -- a fast, single-pass alternative to "
             "optimize-basket's multi-round convergence cycle, for routine universe maintenance",
    )
    p_screen_out.add_argument("--start", required=True)
    p_screen_out.add_argument("--end", required=True)
    p_screen_out.add_argument(
        "--candidates", nargs="+", default=None,
        help="Ticker universe to test (default: current config.ETF_BASKET)",
    )
    p_screen_out.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_screen_out.add_argument(
        "--min-trades", type=int, default=15,
        help="Minimum closed trades before a ticker is eligible to be flagged for removal (default: 15)",
    )
    p_screen_out.add_argument(
        "--p-threshold", type=float, default=0.10,
        help="One-tailed significance threshold for 'mean PnL is negative' (default: 0.10)",
    )
    p_screen_out.add_argument("--csv", default=None)
    p_screen_out.set_defaults(func=cmd_screen_outliers)

    p_corr = sub.add_parser(
        "correlation-report",
        help="Flag ticker pairs in config.ETF_BASKET (or --candidates) whose trailing return "
             "correlation is high enough that they'd likely move together in a shared volatility "
             "event -- informational only, does not touch any entry/sizing gate",
    )
    p_corr.add_argument("--as-of", default=None, help="Date to compute correlation as of (default: today)")
    p_corr.add_argument(
        "--candidates", nargs="+", default=None,
        help="Ticker universe to check (default: current config.ETF_BASKET)",
    )
    p_corr.add_argument(
        "--lookback-days", type=int, default=None,
        help="Trailing return window (default: config.CORRELATION_LOOKBACK_DAYS)",
    )
    p_corr.add_argument(
        "--threshold", type=float, default=None,
        help="Minimum |correlation| to flag a pair (default: config.CORRELATION_FLAG_THRESHOLD)",
    )
    p_corr.add_argument(
        "--top", type=int, default=30,
        help="Max pairs to print to console, strongest |correlation| first (default: 30 -- use --csv for the full list)",
    )
    p_corr.add_argument("--csv", default=None)
    p_corr.set_defaults(func=cmd_correlation_report)

    p_paper = sub.add_parser(
        "paper",
        help="Run against a paper-trading gateway (config.BROKER: IBKR IB Gateway/TWS paper port, or "
             "Moomoo TrdEnv.SIMULATE via a local OpenD gateway) -- never a real-money account",
    )
    paper_sub = p_paper.add_subparsers(dest="paper_command", required=True)

    p_paper_etf = paper_sub.add_parser("etf")
    etf_sub = p_paper_etf.add_subparsers(dest="etf_command", required=True)
    p_paper_etf_run = etf_sub.add_parser("run", help="One-shot: run a single day's cycle and exit")
    p_paper_etf_run.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_etf_run.set_defaults(func=cmd_paper_etf_run)

    p_paper_earnings = paper_sub.add_parser("earnings")
    earnings_sub = p_paper_earnings.add_subparsers(dest="earnings_command", required=True)
    p_paper_earnings_run = earnings_sub.add_parser("run")
    p_paper_earnings_run.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_earnings_run.add_argument("--calendar-csv", default=None)
    p_paper_earnings_run.add_argument("--ticker-quality-csv", default=None)
    p_paper_earnings_run.add_argument(
        "--run-time", default=None,
        help="US Eastern HH:MM (24h) -- if set, this command self-gates via execution.scheduling."
             "should_run_now and --last-run-marker, exiting immediately (without connecting to the "
             "gateway) unless it's at/after this time on a trading day this process hasn't already run "
             "for. Meant to be invoked frequently (e.g. every 15 min) by an external scheduler instead "
             "of relying on the scheduler's own trigger to land at exactly the right moment -- see "
             "scripts/run_earnings_paper_cycle.ps1. Default: unset, runs immediately every invocation "
             "(the original one-shot behavior).",
    )
    p_paper_earnings_run.add_argument(
        "--last-run-marker", default="control/earnings_last_run_date.txt",
        help="Path to the persisted last-run-date file --run-time reads/writes (only used when "
             "--run-time is set).",
    )
    p_paper_earnings_run.add_argument(
        "--exits-only", action="store_true",
        help="Manage exits for already-open positions ONLY -- skip scanning for new entries entirely. "
             "For a second, EARLIER scheduled invocation (e.g. --run-time 09:45 with a separate "
             "--last-run-marker) that closes overnight 1-DTE earnings positions shortly after the post-"
             "earnings reaction, instead of only ever checking at the normal 16:15 cycle a full trading "
             "session later -- see this flag's handling in cmd_paper_earnings_run for why. Live/paper "
             "mode only; has no effect on backtest.",
    )
    p_paper_earnings_run.set_defaults(func=cmd_paper_earnings_run)

    p_paper_roll = paper_sub.add_parser("roll-friday")
    p_paper_roll.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_roll.set_defaults(func=cmd_paper_roll_friday)

    p_paper_daemon = paper_sub.add_parser(
        "daemon",
        help="Long-running: stays alive and runs one ETF Premium cycle per trading day at --run-time -- "
             "the intended way to run this continuously (see README.md). Requires leaving this process "
             "running (e.g. leave the machine on); nothing about it is a background OS service by itself.",
    )
    p_paper_daemon.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_daemon.add_argument(
        "--run-time", default="16:15",
        help="US Eastern HH:MM (24h, NOT this host's own local clock) to run each trading day's cycle -- "
             "default 16:15, after the 16:00 ET close so that day's final prices/IV are settled",
    )
    p_paper_daemon.add_argument("--poll-interval-seconds", type=int, default=60)
    p_paper_daemon.add_argument(
        "--heartbeat-path", default="control/heartbeat.txt",
        help="Written with the current timestamp on every poll tick -- see scripts/check_heartbeat.py",
    )
    p_paper_daemon.add_argument(
        "--once", action="store_true",
        help="Run a single cycle immediately (ignoring --run-time) and exit -- for manual verification, "
             "not for scheduled/unattended use",
    )
    p_paper_daemon.set_defaults(func=cmd_paper_daemon)

    p_report = sub.add_parser("report", help="Print a performance summary from the trade journal")
    p_report.add_argument("--mode", choices=["backtest", "paper"], default=None)
    p_report.add_argument("--start", default=None)
    p_report.add_argument("--end", default=None)
    p_report.add_argument("--csv", default=None)
    p_report.add_argument(
        "--benchmark", default="SPY",
        help="Ticker whose cached price series is used as the market benchmark for "
             "strategy_market_correlation (default: SPY; must have cached price data -- "
             "see 'download-data'). Pass an empty string to skip and leave it nan.",
    )
    p_report.add_argument(
        "--run-id", default=None,
        help="Scope this report to one backtest evaluation (see --list-runs). Paper trades "
             "always have run_id NULL (they accumulate continuously, see PaperEngine's docstring) "
             "and are unaffected by this filter.",
    )
    p_report.add_argument(
        "--list-runs", action="store_true",
        help="Print every distinct backtest run_id in the journal (with row counts and date "
             "range) and exit -- filtered by --mode if given",
    )
    p_report.set_defaults(func=cmd_report)

    return parser


def _resolve_log_path(args: argparse.Namespace) -> Path:
    """Every run gets a log file so output can be copy-pasted without a live terminal.

    --log-file overrides the destination; a bare name (no '/') still lands in
    ./logs/. Without --log-file, auto-names it from the command/subcommand and
    a timestamp so repeated runs never clobber each other.
    """
    if args.log_file:
        candidate = Path(args.log_file)
        return candidate if "/" in args.log_file or "\\" in args.log_file else Path("logs") / candidate

    parts = [args.command]
    for attr in ("backtest_command", "paper_command", "mode"):
        value = getattr(args, attr, None)
        if value:
            parts.append(str(value))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("logs") / f"{'_'.join(parts)}_{stamp}.log"


class _Tee:
    """Mirrors writes to a real stream (stdout/stderr) and a log file.

    Several commands (e.g. the paper daemon's cycle-start/cycle-complete
    lines) use plain print() rather than the logging module, so capturing
    "everything you'd see in the terminal" to a file means teeing the
    streams themselves rather than adding a logging.FileHandler.
    """

    def __init__(self, stream, fh):
        self._stream = stream
        self._fh = fh

    def write(self, data):
        self._stream.write(data)
        self._fh.write(data)
        self._fh.flush()

    def flush(self):
        self._stream.flush()
        self._fh.flush()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    log_path = _resolve_log_path(args)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, log_fh)
    sys.stderr = _Tee(sys.stderr, log_fh)
    print(f"Logging to {log_path}")

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
