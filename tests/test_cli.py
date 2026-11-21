"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import numpy as np
import pandas as pd
import pytest

import alpha_bot_engine
import config


# -- parser structure: no live/--live/--real path anywhere ------------------------


def test_build_parser_has_no_live_subcommand_or_flag():
    parser = alpha_bot_engine.build_parser()
    help_text = parser.format_help()
    for command in [c for action in parser._subparsers._group_actions for c in action.choices]:
        assert command != "live"
    assert "--live" not in help_text
    assert "--real" not in help_text


def test_parser_rejects_live_as_top_level_command():
    parser = alpha_bot_engine.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["live"])


def test_parser_rejects_unknown_live_flag_on_paper_etf_run():
    parser = alpha_bot_engine.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["paper", "etf", "run", "--live"])


def test_report_mode_choices_exclude_live():
    parser = alpha_bot_engine.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["report", "--mode", "live"])


def test_parser_dispatches_backtest_etf_to_correct_function():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["backtest", "etf", "--start", "2024-01-01", "--end", "2024-01-31"])
    assert args.func is alpha_bot_engine.cmd_backtest_etf
    assert args.start == "2024-01-01"


def test_parser_dispatches_sweep_kelly():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["sweep-kelly", "--start", "2024-07-01", "--end", "2024-10-30"])
    assert args.func is alpha_bot_engine.cmd_sweep_kelly
    assert args.fractions is None


def test_parser_sweep_kelly_accepts_explicit_fractions():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["sweep-kelly", "--start", "2024-07-01", "--end", "2024-10-30", "--fractions", "0.1", "0.3", "0.5"])
    assert args.fractions == [0.1, 0.3, 0.5]


def test_parser_dispatches_paper_roll_friday():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["paper", "roll-friday"])
    assert args.func is alpha_bot_engine.cmd_paper_roll_friday


def test_parser_dispatches_paper_daemon_with_defaults():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["paper", "daemon"])
    assert args.func is alpha_bot_engine.cmd_paper_daemon
    assert args.run_time == "16:15"
    assert args.once is False
    assert args.heartbeat_path == "control/heartbeat.txt"


def test_parser_dispatches_download_data():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["download-data"])
    assert args.func is alpha_bot_engine.cmd_download_data
    assert args.ibkr_output_dir == "output"


def test_parser_download_data_accepts_custom_ibkr_output_dir():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["download-data", "--ibkr-output-dir", "custom_dir"])
    assert args.ibkr_output_dir == "custom_dir"


# -- cmd_download_data (ingests scripts/download_ibkr_data.py's output) -----------


def test_cmd_download_data_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_download_data(argparse_ns(ibkr_output_dir="output"))
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


def test_cmd_download_data_ingests_ibkr_output_into_the_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY", "QQQ"])

    ibkr_dir = tmp_path / "output"
    ibkr_dir.mkdir()
    pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-03"], "Open": [478, 480], "High": [481, 483], "Low": [477, 479],
        "Close": [480.0, 482.0], "Volume": [1000, 1100], "IV": [0.14, 0.15],
    }).to_csv(ibkr_dir / "SPY_daily_data_2021_2025.csv", index=False)
    # no QQQ file at all -- exercises the "missing" status path

    result = alpha_bot_engine.cmd_download_data(argparse_ns(ibkr_output_dir=str(ibkr_dir)))
    assert result == 0

    out = capsys.readouterr().out
    assert "SPY: ok" in out
    assert "QQQ: missing" in out
    assert "No IBKR output file found for: QQQ" in out
    assert "scripts/download_ibkr_data.py" in out

    spy_prices = pd.read_csv(tmp_path / "backtest" / "_cache" / "prices" / "SPY.csv")
    assert list(spy_prices["close"]) == [480.0, 482.0]
    spy_iv = pd.read_csv(tmp_path / "backtest" / "_cache" / "iv" / "SPY.csv")
    assert list(spy_iv["iv"]) == [0.14, 0.15]
    assert not (tmp_path / "backtest" / "_cache" / "prices" / "QQQ.csv").exists()


# -- paper commands always close their connection ----------------------------------


def _patch_paper_quote_ctx(monkeypatch):
    import moomoo

    class FakeQuoteCtx:
        def __init__(self, host=None, port=None):
            pass

        def get_market_snapshot(self, codes):
            return moomoo.RET_OK, [{"code": c, "last_price": 100.0} for c in codes]

        def close(self):
            pass

    monkeypatch.setattr(moomoo, "OpenQuoteContext", FakeQuoteCtx)


def test_cmd_paper_etf_run_closes_client_even_when_strategy_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "BROKER", "moomoo")
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setenv("MOOMOO_UNLOCK_PWD_MD5", "unused")
    _patch_paper_quote_ctx(monkeypatch)

    from gateway import moomoo_client
    from strategies.etf_premium import EtfPremiumStrategy

    def boom(self, engine, as_of_date):
        engine.client.get_market_snapshot(["US.SPY"])  # actually opens a connection first
        raise RuntimeError("simulated strategy failure")

    monkeypatch.setattr(EtfPremiumStrategy, "on_bar", boom)

    with pytest.raises(RuntimeError):
        alpha_bot_engine.cmd_paper_etf_run(argparse_ns(starting_net_liq=1_000_000.0))

    assert len(moomoo_client._open_clients) == 0  # close() ran despite the exception


def test_cmd_paper_roll_friday_closes_client_even_when_it_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "BROKER", "moomoo")
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setenv("MOOMOO_UNLOCK_PWD_MD5", "unused")
    _patch_paper_quote_ctx(monkeypatch)

    from gateway import moomoo_client

    def boom(engine, strategy, as_of_date, mode=None):
        engine.client.get_market_snapshot(["US.SPY"])
        raise RuntimeError("simulated roll failure")

    # cmd_paper_roll_friday does `from risk.friday_roll import run_friday_roll`
    # inside the function body, so patching the module attribute is picked up
    # at call time.
    monkeypatch.setattr("risk.friday_roll.run_friday_roll", boom)

    with pytest.raises(RuntimeError):
        alpha_bot_engine.cmd_paper_roll_friday(argparse_ns(starting_net_liq=1_000_000.0))

    assert len(moomoo_client._open_clients) == 0


# -- broker selection (config.BROKER) ------------------------------------------------


class _FakeIB:
    def __init__(self):
        self.connected = False

    def connect(self, host, port, clientId, timeout, readonly):
        self.connected = True

    def reqMarketDataType(self, market_data_type):
        pass

    def disconnect(self):
        self.connected = False

    def isConnected(self):
        return self.connected

    def managedAccounts(self):
        return ["DU1234567"]


def test_build_paper_client_defaults_to_ibkr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import ib_async

    monkeypatch.setattr(ib_async, "IB", _FakeIB)
    from gateway.ibkr_client import IBKRClient

    client, ds = alpha_bot_engine._build_paper_client_and_data_source()
    try:
        assert isinstance(client, IBKRClient)
    finally:
        client.close()


def test_build_paper_client_uses_moomoo_when_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "BROKER", "moomoo")
    from gateway.moomoo_client import MoomooClient

    client, ds = alpha_bot_engine._build_paper_client_and_data_source()
    try:
        assert isinstance(client, MoomooClient)
    finally:
        client.close()


def test_cmd_paper_daemon_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_paper_daemon(
        argparse_ns(starting_net_liq=1_000_000.0, run_time="16:15", poll_interval_seconds=60,
                    heartbeat_path="control/heartbeat.txt", once=True)
    )
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


def test_cmd_paper_daemon_once_runs_a_single_cycle_and_writes_heartbeat(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])  # no cached price/IV data -- screen finds nothing, cycle no-ops cleanly
    import ib_async

    monkeypatch.setattr(ib_async, "IB", _FakeIB)

    heartbeat_path = tmp_path / "control" / "heartbeat.txt"
    result = alpha_bot_engine.cmd_paper_daemon(
        argparse_ns(
            starting_net_liq=1_000_000.0, run_time="16:15", poll_interval_seconds=60,
            heartbeat_path=str(heartbeat_path), once=True,
        )
    )

    assert result == 0
    assert heartbeat_path.exists()
    out = capsys.readouterr().out
    assert "Recovered state from journal" in out
    assert "Cycle complete" in out


def test_cmd_paper_etf_run_closes_ibkr_client_even_when_strategy_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    import ib_async

    monkeypatch.setattr(ib_async, "IB", _FakeIB)

    from gateway import ibkr_client
    from strategies.etf_premium import EtfPremiumStrategy

    def boom(self, engine, as_of_date):
        engine.client.connect_quote()  # actually opens a connection first
        raise RuntimeError("simulated strategy failure")

    monkeypatch.setattr(EtfPremiumStrategy, "on_bar", boom)

    with pytest.raises(RuntimeError):
        alpha_bot_engine.cmd_paper_etf_run(argparse_ns(starting_net_liq=1_000_000.0))

    assert len(ibkr_client._open_clients) == 0  # close() ran despite the exception


# -- cmd_screen guard rails -----------------------------------------------------------


def test_cmd_screen_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_screen(argparse_ns(as_of=None))
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


# -- cmd_validate_universe (ingestion dry-run) ---------------------------------------


def test_cmd_validate_universe_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_validate_universe(argparse_ns(as_of=None))
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


def test_cmd_validate_universe_passes_for_healthy_universe(tmp_path, monkeypatch, capsys):
    import numpy as np

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])

    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(1)
    closes = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0126, 60))))
    _write_price_csv(cache_dir, "SPY", dates, closes)
    _write_iv_csv(cache_dir, "SPY", dates, [0.20] * 60)

    result = alpha_bot_engine.cmd_validate_universe(argparse_ns(as_of=str(dates[-1].date())))
    assert result == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "1 passed, 0 failed" in out


def test_cmd_validate_universe_returns_nonzero_and_reports_failures(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    # IV file present but corrupt (missing the expected "iv" column) -> a
    # genuine FAIL, distinct from "nothing ingested yet" (SKIPPED, which is
    # what no file at all maps to)
    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR
    dates = pd.bdate_range("2024-01-02", periods=5)
    _write_price_csv(cache_dir, "SPY", dates, [100.0] * 5)
    iv_path = cache_dir / "iv"
    iv_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "wrong_column": [0.2] * 5}).to_csv(iv_path / "SPY.csv", index=False)

    result = alpha_bot_engine.cmd_validate_universe(argparse_ns(as_of=None))
    assert result == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "0 passed, 1 failed" in out


def test_cmd_validate_universe_reports_skipped_for_ticker_with_no_ingested_data(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["IWM"])  # no cache files written for IWM at all

    result = alpha_bot_engine.cmd_validate_universe(argparse_ns(as_of=None))
    assert result == 0  # SKIPPED is not a FAIL -- exit code stays clean
    out = capsys.readouterr().out
    assert "SKIPPED" in out
    assert "0 passed, 0 failed, 1 skipped" in out


def test_parser_dispatches_validate_universe():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["validate-universe"])
    assert args.func is alpha_bot_engine.cmd_validate_universe


# -- cmd_sweep_kelly (KELLY_FRACTION parameter sweep) --------------------------------


def test_cmd_sweep_kelly_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_sweep_kelly(
        argparse_ns(start="2024-01-01", end="2024-01-31", starting_net_liq=1_000_000.0, fractions=None, csv=None)
    )
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


def test_cmd_sweep_kelly_prints_markdown_table_and_writes_csv(tmp_path, monkeypatch, capsys):
    import numpy as np

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])

    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR
    dates = pd.bdate_range("2024-01-02", periods=90)
    rng = np.random.default_rng(3)
    closes = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, 90))))
    _write_price_csv(cache_dir, "SPY", dates, closes)
    _write_iv_csv(cache_dir, "SPY", dates, [0.25] * 90)

    csv_path = tmp_path / "sweep.csv"
    result = alpha_bot_engine.cmd_sweep_kelly(
        argparse_ns(
            start=str(dates[20].date()), end=str(dates[60].date()), starting_net_liq=1_000_000.0,
            fractions=[0.1, 0.3], csv=str(csv_path),
        )
    )
    assert result == 0
    out = capsys.readouterr().out
    assert "KELLY_FRACTION" in out
    assert "0.10" in out and "0.30" in out
    assert csv_path.exists()


class argparse_ns:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


# -- report command against an empty/populated journal -----------------------------


def _write_price_csv(cache_dir, ticker, dates, closes):
    path = cache_dir / "prices"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "close": closes}).to_csv(path / f"{ticker}.csv", index=False)


def _write_iv_csv(cache_dir, ticker, dates, ivs):
    path = cache_dir / "iv"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "iv": ivs}).to_csv(path / f"{ticker}.csv", index=False)


def test_cmd_report_runs_against_empty_journal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    result = alpha_bot_engine.cmd_report(argparse_ns(mode="backtest", start=None, end=None, csv=None, benchmark=None, run_id=None, list_runs=False))
    assert result == 0
    out = capsys.readouterr().out
    assert "trade_count: 0" in out


def test_cmd_report_warns_but_does_not_crash_when_benchmark_cache_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    result = alpha_bot_engine.cmd_report(argparse_ns(mode="backtest", start=None, end=None, csv=None, benchmark="SPY", run_id=None, list_runs=False))
    assert result == 0
    out = capsys.readouterr().out
    assert "Could not load benchmark price series for 'SPY'" in out
    assert "strategy_market_correlation: nan" in out


def test_cmd_backtest_report_prints_disclaimer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    result = alpha_bot_engine.cmd_backtest_report(argparse_ns(start=None, end=None, csv=None, run_id=None, list_runs=False))
    assert result == 0
    out = capsys.readouterr().out
    assert "hypothetical" in out


def test_cmd_backtest_report_prints_empty_pnl_by_size_multiplier_without_crashing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    result = alpha_bot_engine.cmd_backtest_report(argparse_ns(start=None, end=None, csv=None, run_id=None, list_runs=False))
    assert result == 0
    out = capsys.readouterr().out
    assert "pnl_by_size_multiplier:" in out
    assert "(no rows)" in out


def test_cmd_backtest_report_filters_by_run_id_and_lists_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from journal.trade_logger import TradeLogger

    with TradeLogger() as tl:
        tl.record_entry(
            trade_id="a1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
            entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
            entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="backtest", run_id="runA",
        )
        tl.record_exit(trade_id="a1", exit_ts="2025-01-08T00:00:00", exit_price=50.0, exit_reason="expired", realized_pnl=100.0)
        tl.record_entry(
            trade_id="b1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
            entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
            entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="backtest", run_id="runB",
        )
        tl.record_exit(trade_id="b1", exit_ts="2025-01-08T00:00:00", exit_price=50.0, exit_reason="expired", realized_pnl=999.0)

    # --list-runs exits early and never builds a report
    result = alpha_bot_engine.cmd_backtest_report(
        argparse_ns(start=None, end=None, csv=None, run_id=None, list_runs=True)
    )
    assert result == 0
    out = capsys.readouterr().out
    assert "runA" in out and "runB" in out

    # --run-id scopes the report to just that one run
    result = alpha_bot_engine.cmd_backtest_report(
        argparse_ns(start=None, end=None, csv=None, run_id="runA", list_runs=False)
    )
    assert result == 0
    out = capsys.readouterr().out
    assert "trade_count: 1" in out
    assert "runA" in out


def test_cmd_report_shows_size_multiplier_breakdown_for_populated_journal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from journal.trade_logger import TradeLogger

    with TradeLogger() as tl:
        tl.record_entry(
            trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
            entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
            entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="backtest", size_multiplier=1.0,
        )
        tl.record_exit(trade_id="t1", exit_ts="2025-01-08T00:00:00", exit_price=50.0, exit_reason="expired", realized_pnl=100.0)
        tl.record_entry(
            trade_id="t2", strategy="etf_premium", underlying="SPY", structure="iron_condor",
            entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520, 460, 540],
            entry_iv=0.2, entry_delta=0.2, credit_received=200.0, mode="backtest", size_multiplier=3.0,
        )
        tl.record_exit(trade_id="t2", exit_ts="2025-01-08T00:00:00", exit_price=10.0, exit_reason="expired", realized_pnl=150.0)

    result = alpha_bot_engine.cmd_report(argparse_ns(mode="backtest", start=None, end=None, csv=None, benchmark=None, run_id=None, list_runs=False))
    assert result == 0
    out = capsys.readouterr().out
    assert "pnl_by_size_multiplier:" in out
    assert "1.0" in out and "3.0" in out


def test_cmd_report_computes_real_market_correlation_when_benchmark_cache_present(tmp_path, monkeypatch, capsys):
    # regression test for the reported bug: strategy_market_correlation must
    # be a real number (not nan) once a benchmark price series is available --
    # the prior bug was that cmd_report never loaded/passed one at all
    monkeypatch.chdir(tmp_path)
    from journal.trade_logger import TradeLogger

    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR
    dates = pd.bdate_range("2025-01-02", "2025-01-07")  # Thu, Fri, Mon, Tue
    _write_price_csv(cache_dir, "SPY", dates, [100, 110, 110, 90])

    with TradeLogger() as tl:
        tl.record_entry(
            trade_id="t1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
            entry_ts="2025-01-02T00:00:00", expiration="2025-01-08", strikes=[480, 520],
            entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="backtest",
        )
        tl.record_exit(trade_id="t1", exit_ts="2025-01-03T00:00:00", exit_price=50.0, exit_reason="expired", realized_pnl=100.0)
        tl.record_entry(
            trade_id="t2", strategy="etf_premium", underlying="SPY", structure="short_strangle",
            entry_ts="2025-01-06T00:00:00", expiration="2025-01-15", strikes=[480, 520],
            entry_iv=0.2, entry_delta=0.2, credit_received=800.0, mode="backtest",
        )
        tl.record_exit(trade_id="t2", exit_ts="2025-01-07T00:00:00", exit_price=50.0, exit_reason="expired", realized_pnl=-100.0)

    result = alpha_bot_engine.cmd_report(argparse_ns(mode="backtest", start=None, end=None, csv=None, benchmark="SPY", run_id=None, list_runs=False))
    assert result == 0
    out = capsys.readouterr().out
    assert "strategy_market_correlation: nan" not in out
    assert "Could not load benchmark" not in out


# -- end-to-end backtest smoke test (drives the real engine + strategy + journal) ---


def test_cmd_backtest_etf_end_to_end_smoke(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])

    dates = pd.bdate_range("2023-01-02", periods=400)
    rng = np.random.default_rng(42)
    log_rets = rng.normal(0.0, 0.004, len(dates))
    closes = 500.0 * np.exp(np.cumsum(log_rets))
    ivs = np.full(len(dates), 0.18)
    ivs[250:] = 0.10  # lower current IV so it's not pinned at the historical max percentile

    cache_dir = tmp_path / "backtest" / "_cache"
    _write_price_csv(cache_dir, "SPY", dates, closes)
    _write_iv_csv(cache_dir, "SPY", dates, ivs)

    start = dates[300].date().isoformat()
    end = dates[320].date().isoformat()

    result = alpha_bot_engine.cmd_backtest_etf(
        argparse_ns(start=start, end=end, starting_net_liq=1_000_000.0)
    )

    assert result == 0
    out = capsys.readouterr().out
    assert "backtest complete" in out.lower()

    from journal.trade_logger import TradeLogger

    with TradeLogger() as logger:
        trades = logger.get_trades(mode="backtest")
    # not asserting a specific trade count (depends on the VRP screen passing),
    # but the run must complete without error and only ever write mode='backtest'
    assert set(trades["mode"].unique()).issubset({"backtest"})
