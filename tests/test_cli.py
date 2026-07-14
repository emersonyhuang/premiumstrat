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


def test_parser_dispatches_paper_roll_friday():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["paper", "roll-friday"])
    assert args.func is alpha_bot_engine.cmd_paper_roll_friday


def test_parser_dispatches_download_data():
    parser = alpha_bot_engine.build_parser()
    args = parser.parse_args(["download-data", "--start", "2024-01-01", "--end", "2024-12-31"])
    assert args.func is alpha_bot_engine.cmd_download_data
    assert args.start == "2024-01-01"
    assert args.end == "2024-12-31"


# -- cmd_download_data ------------------------------------------------------------


def test_cmd_download_data_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_download_data(argparse_ns(start="2024-01-01", end="2024-12-31"))
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


def test_cmd_download_data_end_to_end_against_mocked_gateway(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY", "XLE"])
    monkeypatch.setenv("MOOMOO_UNLOCK_PWD_MD5", "unused")

    import moomoo

    requested_codes = []
    requested_yf_symbols = []

    class FakeQuoteCtx:
        def __init__(self, host=None, port=None):
            pass

        def request_history_kline(self, code, start=None, end=None, ktype=None, autype=None, max_count=None, page_req_key=None):
            requested_codes.append(code)
            if code == "US.XLE":
                df = pd.DataFrame({"code": ["US.XLE"], "time_key": ["2024-01-02"], "close": [85.0]})
            else:
                df = pd.DataFrame({"code": [code, code], "time_key": ["2024-01-02", "2024-01-03"], "close": [480.0, 482.0]})
            return moomoo.RET_OK, df, None

        def get_history_kl_quota(self, get_detail=False):
            return moomoo.RET_OK, (3, 997, [])

        def close(self):
            pass

    monkeypatch.setattr(moomoo, "OpenQuoteContext", FakeQuoteCtx)

    def fake_yf_download(symbol, start=None, end=None, progress=None):
        requested_yf_symbols.append(symbol)
        yf_df = pd.DataFrame({"Close": [14.0]}, index=pd.to_datetime(["2024-01-02"]))
        yf_df.columns = pd.MultiIndex.from_product([["Close"], [symbol]], names=["Price", "Ticker"])
        return yf_df

    monkeypatch.setattr("yfinance.download", fake_yf_download)

    result = alpha_bot_engine.cmd_download_data(argparse_ns(start="2024-01-01", end="2024-01-05"))
    assert result == 0

    # prices always go through Moomoo with the "US."-qualified code...
    assert set(requested_codes) == {"US.SPY", "US.XLE"}
    # ...while the IV proxy (SPY only — XLE has no map entry) goes through yfinance
    assert requested_yf_symbols == ["^VIX"]

    out = capsys.readouterr().out
    assert "SPY: ok" in out
    assert "XLE: ok" in out  # price ok...
    assert "No IV proxy configured for: XLE" in out  # ...but no IV proxy for XLE

    # ...while cache files stay named after the bare ticker
    spy_prices = pd.read_csv(tmp_path / "backtest" / "_cache" / "prices" / "SPY.csv")
    assert list(spy_prices["close"]) == [480.0, 482.0]
    spy_iv = pd.read_csv(tmp_path / "backtest" / "_cache" / "iv" / "SPY.csv")
    assert spy_iv["iv"].iloc[0] == pytest.approx(0.14)
    assert not (tmp_path / "backtest" / "_cache" / "iv" / "XLE.csv").exists()
    assert not (tmp_path / "backtest" / "_cache" / "prices" / "US.SPY.csv").exists()


def test_cmd_download_data_closes_dangling_connection_from_a_previous_call_first(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    monkeypatch.setenv("MOOMOO_UNLOCK_PWD_MD5", "unused")

    import moomoo
    from gateway import moomoo_client
    from gateway.moomoo_client import MoomooClient

    class FakeQuoteCtx:
        def __init__(self, host=None, port=None):
            pass

        def get_market_snapshot(self, codes):
            return moomoo.RET_OK, [{"code": c, "last_price": 100.0} for c in codes]

        def request_history_kline(self, code, start=None, end=None, ktype=None, autype=None, max_count=None, page_req_key=None):
            df = pd.DataFrame({"code": [code], "time_key": ["2024-01-02"], "close": [470.0]})
            return moomoo.RET_OK, df, None

        def get_history_kl_quota(self, get_detail=False):
            return moomoo.RET_OK, (1, 999, [])

        def close(self):
            pass

    monkeypatch.setattr(moomoo, "OpenQuoteContext", FakeQuoteCtx)
    # SPY has a real IV_PROXY_SYMBOL_MAP entry now; keep this test focused on
    # connection lifecycle, not IV data, and avoid a real network call.
    monkeypatch.setattr("yfinance.download", lambda *a, **k: pd.DataFrame())

    # Simulate a prior call in this process that opened a connection and never
    # closed it (crash, bug, whatever) — it must be there before this command runs...
    leftover = MoomooClient(mode="backtest")
    leftover.get_market_snapshot(["US.SPY"])
    assert leftover in moomoo_client._open_clients

    result = alpha_bot_engine.cmd_download_data(argparse_ns(start="2024-01-01", end="2024-01-05"))

    assert result == 0
    assert "Closed 1 dangling Moomoo connection" in capsys.readouterr().out
    assert leftover not in moomoo_client._open_clients  # the leftover got closed, not just ignored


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


# -- cmd_screen guard rails -----------------------------------------------------------


def test_cmd_screen_returns_error_when_etf_basket_empty(monkeypatch, capsys):
    monkeypatch.setattr(config, "ETF_BASKET", [])
    result = alpha_bot_engine.cmd_screen(argparse_ns(as_of=None))
    assert result == 1
    assert "ETF_BASKET is empty" in capsys.readouterr().out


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
    result = alpha_bot_engine.cmd_report(argparse_ns(mode="backtest", start=None, end=None, csv=None))
    assert result == 0
    out = capsys.readouterr().out
    assert "trade_count: 0" in out


def test_cmd_backtest_report_prints_disclaimer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    result = alpha_bot_engine.cmd_backtest_report(argparse_ns(start=None, end=None, csv=None))
    assert result == 0
    out = capsys.readouterr().out
    assert "hypothetical" in out


def test_cmd_backtest_report_prints_empty_pnl_by_size_multiplier_without_crashing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    result = alpha_bot_engine.cmd_backtest_report(argparse_ns(start=None, end=None, csv=None))
    assert result == 0
    out = capsys.readouterr().out
    assert "pnl_by_size_multiplier:" in out
    assert "(no rows)" in out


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

    result = alpha_bot_engine.cmd_report(argparse_ns(mode="backtest", start=None, end=None, csv=None))
    assert result == 0
    out = capsys.readouterr().out
    assert "pnl_by_size_multiplier:" in out
    assert "1.0" in out and "3.0" in out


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
