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

import pandas as pd

import config
from journal.trade_logger import TradeLogger


def _build_backtest_data_source():
    from backtest.data_loader import HistoricalDataSource

    return HistoricalDataSource()


def _build_paper_client_and_data_source():
    """
    Single entry point every `paper` subcommand uses to open its Moomoo
    connection. Closes any connection left dangling by a previous call in this
    process (e.g. a prior invocation that crashed before reaching its own
    close()) before opening a fresh one — OpenD only allows a limited number of
    concurrent connections, so leftover open ones can block a new login.
    Callers own the returned client's lifecycle and must close it themselves
    (see the try/finally in each cmd_paper_* function below).
    """
    from gateway.live_data_source import LiveDataSource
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


# -- download-data (populate the local backtest cache) --------------------------


def cmd_download_data(args) -> int:
    from backtest.data_loader import download_backtest_data
    from gateway.moomoo_client import MoomooClient, close_dangling_connections

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — nothing to download.")
        return 1

    # Close out anything left open by a previous call in this process before
    # opening our own connection — this routine needs sole ownership of a
    # single, unified connection to OpenD's limited concurrent-connection pool.
    closed = close_dangling_connections()
    if closed:
        print(f"Closed {closed} dangling Moomoo connection(s) from a previous run before starting.")

    # Quote-only: request_history_kline/get_history_kl_quota have no mode gate,
    # and a trade context is never constructed here regardless of MODE. A
    # single MoomooClient/OpenQuoteContext is opened once and reused for every
    # ticker in the batch (see MoomooClient.connect_quote's memoization).
    client = MoomooClient(mode="backtest")
    try:
        results = download_backtest_data(client, config.ETF_BASKET, args.start, args.end)
    finally:
        client.close()

    print("Download complete.")
    for section, tickers in results.items():
        print(f"{section}:")
        for ticker, status in tickers.items():
            print(f"  {ticker}: {status}")

    skipped = [t for t, status in results["iv"].items() if status == "skipped"]
    if skipped:
        print(
            f"\nNo IV proxy configured for: {', '.join(skipped)} — see "
            "backtest/data_loader.py:IV_PROXY_SYMBOL_MAP. Supply IV history for "
            "these yourself before backtesting them."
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
    from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider

    calendar = StubEarningsCalendarProvider(_load_earnings_calendar_csv(args.calendar_csv))
    if not calendar.calendar:
        print("No earnings calendar supplied (--calendar-csv) — nothing to scan. See "
              "strategies/earnings_premium.py:EarningsCalendarProvider to wire your own source.")

    ds = _build_backtest_data_source()
    with TradeLogger() as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=args.starting_net_liq)
        strategy = EarningsPremiumStrategy(ds, calendar)
        trading_days = list(pd.bdate_range(args.start, args.end))
        summary = engine.run(strategy, trading_days)

    print("Earnings Premium backtest complete.")
    _print_report(summary)
    return 0


def cmd_backtest_report(args) -> int:
    from backtest.report import generate_report

    with TradeLogger() as logger:
        report = generate_report(logger, mode="backtest", start=args.start, end=args.end)

    print(f"# {report['disclaimer']}")
    _print_report(report)

    if args.csv:
        from journal.performance import export_report_csv

        export_report_csv(report, args.csv)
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
    from datetime import date

    from execution.order_router import PaperEngine
    from strategies.etf_premium import EtfPremiumStrategy

    if not config.ETF_BASKET:
        print("config.ETF_BASKET is empty — populate it with your own ETF universe first.")
        return 1

    client, ds = _build_paper_client_and_data_source()
    try:
        with TradeLogger() as logger:
            engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq)
            strategy = EtfPremiumStrategy(ds)
            strategy.on_bar(engine, date.today())
    finally:
        client.close()
    print("Paper ETF Premium cycle complete (routed to TrdEnv.SIMULATE).")
    return 0


def cmd_paper_earnings_run(args) -> int:
    from datetime import date

    from execution.order_router import PaperEngine
    from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider

    calendar = StubEarningsCalendarProvider(_load_earnings_calendar_csv(args.calendar_csv))
    client, ds = _build_paper_client_and_data_source()
    try:
        with TradeLogger() as logger:
            engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq)
            strategy = EarningsPremiumStrategy(ds, calendar)
            strategy.on_bar(engine, date.today())
    finally:
        client.close()
    print("Paper Earnings Premium cycle complete (routed to TrdEnv.SIMULATE).")
    return 0


def cmd_paper_roll_friday(args) -> int:
    from datetime import date

    from execution.order_router import PaperEngine
    from risk.friday_roll import run_friday_roll
    from strategies.etf_premium import EtfPremiumStrategy

    client, ds = _build_paper_client_and_data_source()
    try:
        with TradeLogger() as logger:
            engine = PaperEngine(client, logger, starting_net_liq=args.starting_net_liq)
            strategy = EtfPremiumStrategy(ds)
            results = run_friday_roll(engine, strategy, date.today(), mode="paper")
    finally:
        client.close()
    print(f"Friday roll complete: {results}")
    return 0


# -- report -------------------------------------------------------------------------


def cmd_report(args) -> int:
    from journal.performance import export_report_csv, generate_performance_report

    with TradeLogger() as logger:
        report = generate_performance_report(logger, mode=args.mode, start=args.start, end=args.end)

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
             "'DEBUG SIZING' bar-by-bar VRP signal log is at INFO, so it's visible by default; "
             "pass WARNING to quiet it.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser(
        "download-data", help="Populate the local backtest price/IV cache via the Moomoo gateway (quote-only)"
    )
    p_download.add_argument("--start", required=True)
    p_download.add_argument("--end", required=True)
    p_download.set_defaults(func=cmd_download_data)

    p_screen = sub.add_parser("screen", help="Run the VRP screen and print a ranked watchlist")
    p_screen.add_argument("--as-of", default=None)
    p_screen.set_defaults(func=cmd_screen)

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
    p_bt_earnings.set_defaults(func=cmd_backtest_earnings)

    p_bt_report = backtest_sub.add_parser("report")
    p_bt_report.add_argument("--start", default=None)
    p_bt_report.add_argument("--end", default=None)
    p_bt_report.add_argument("--csv", default=None)
    p_bt_report.set_defaults(func=cmd_backtest_report)

    p_paper = sub.add_parser("paper", help="Run against the Moomoo TrdEnv.SIMULATE paper account via a local OpenD gateway")
    paper_sub = p_paper.add_subparsers(dest="paper_command", required=True)

    p_paper_etf = paper_sub.add_parser("etf")
    etf_sub = p_paper_etf.add_subparsers(dest="etf_command", required=True)
    p_paper_etf_run = etf_sub.add_parser("run")
    p_paper_etf_run.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_etf_run.set_defaults(func=cmd_paper_etf_run)

    p_paper_earnings = paper_sub.add_parser("earnings")
    earnings_sub = p_paper_earnings.add_subparsers(dest="earnings_command", required=True)
    p_paper_earnings_run = earnings_sub.add_parser("run")
    p_paper_earnings_run.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_earnings_run.add_argument("--calendar-csv", default=None)
    p_paper_earnings_run.set_defaults(func=cmd_paper_earnings_run)

    p_paper_roll = paper_sub.add_parser("roll-friday")
    p_paper_roll.add_argument("--starting-net-liq", type=float, default=1_000_000.0)
    p_paper_roll.set_defaults(func=cmd_paper_roll_friday)

    p_report = sub.add_parser("report", help="Print a performance summary from the trade journal")
    p_report.add_argument("--mode", choices=["backtest", "paper"], default=None)
    p_report.add_argument("--start", default=None)
    p_report.add_argument("--end", default=None)
    p_report.add_argument("--csv", default=None)
    p_report.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
