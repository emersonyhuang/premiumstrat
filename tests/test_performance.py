"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import numpy as np
import pandas as pd
import pytest

from journal import performance
from journal.trade_logger import TradeLogger


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


def _add_closed_trade(
    logger, trade_id, entry_ts, exit_ts, realized_pnl, credit_received=800.0, underlying="SPY", mode="backtest",
    size_multiplier=1.0, run_id=None,
):
    logger.record_entry(
        trade_id=trade_id, strategy="etf_premium", underlying=underlying, structure="short_strangle",
        entry_ts=entry_ts, expiration="2025-01-08", strikes=[480, 520], entry_iv=0.20, entry_delta=0.20,
        credit_received=credit_received, mode=mode, size_multiplier=size_multiplier, run_id=run_id,
    )
    logger.record_exit(trade_id=trade_id, exit_ts=exit_ts, exit_price=50.0, exit_reason="expired", realized_pnl=realized_pnl)


def test_compute_avg_pnl_per_trade(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -20.0)
    trades = logger.get_trades(mode="backtest")
    assert performance.compute_avg_pnl_per_trade(trades) == pytest.approx(40.0)


def test_compute_strategy_market_correlation_none_without_price_series(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    trades = logger.get_trades(mode="backtest")
    assert np.isnan(performance.compute_strategy_market_correlation(trades, None))


def test_compute_strategy_market_correlation_positive_when_pnl_tracks_market_up(logger):
    _add_closed_trade(logger, "t1", "2025-01-02T00:00:00", "2025-01-03T00:00:00", 100.0)  # market up trade 1
    _add_closed_trade(logger, "t2", "2025-01-06T00:00:00", "2025-01-07T00:00:00", -100.0)  # market down trade 2
    trades = logger.get_trades(mode="backtest")

    dates = pd.bdate_range("2025-01-02", "2025-01-07")  # Thu, Fri, Mon, Tue (weekend skipped)
    # market rises Thu->Fri (trade1's window), falls Mon->Tue (trade2's window)
    prices = pd.Series([100, 110, 110, 90], index=dates)

    corr = performance.compute_strategy_market_correlation(trades, prices)
    assert corr > 0.9


def test_compute_strategy_market_correlation_nan_with_insufficient_overlap(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-02T00:00:00", 100.0)
    trades = logger.get_trades(mode="backtest")
    prices = pd.Series([100], index=[pd.Timestamp("2025-01-01")])  # single point, no return computable
    assert np.isnan(performance.compute_strategy_market_correlation(trades, prices))


# -- debug_market_correlation_alignment ---------------------------------------------


def test_debug_alignment_diagnoses_missing_market_series(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    trades = logger.get_trades(mode="backtest")

    diag = performance.debug_market_correlation_alignment(trades, None)
    assert diag["market_price_series_provided"] is False
    assert "never supplied" in diag["diagnosis"]


def test_debug_alignment_diagnoses_no_closed_trades(logger):
    logger.record_entry(
        trade_id="open1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520],
        entry_iv=0.20, entry_delta=0.20, credit_received=800.0, mode="backtest",
    )
    trades = logger.get_trades(mode="backtest")
    prices = pd.Series([100, 110], index=pd.bdate_range("2025-01-01", periods=2))

    diag = performance.debug_market_correlation_alignment(trades, prices)
    assert diag["closed_trade_count"] == 0
    assert "No closed trades" in diag["diagnosis"]


def test_debug_alignment_diagnoses_trades_outside_market_date_range(logger):
    _add_closed_trade(logger, "t1", "2025-06-01T00:00:00", "2025-06-08T00:00:00", 100.0)
    trades = logger.get_trades(mode="backtest")
    # benchmark series only covers January -- nowhere near the trade's June window
    prices = pd.Series([100, 110], index=pd.bdate_range("2025-01-01", periods=2))

    diag = performance.debug_market_correlation_alignment(trades, prices)
    assert diag["trades_outside_market_date_range"] == 1
    assert diag["usable_pairs"] == 0
    assert "date-index misalignment" in diag["diagnosis"]


def test_debug_alignment_diagnoses_insufficient_window(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-02T00:00:00", 100.0)
    trades = logger.get_trades(mode="backtest")
    prices = pd.Series([100], index=[pd.Timestamp("2025-01-01")])  # only one point in range

    diag = performance.debug_market_correlation_alignment(trades, prices)
    assert diag["trades_with_insufficient_window"] == 1
    assert diag["usable_pairs"] == 0
    assert "fewer than 2 benchmark price points" in diag["diagnosis"]


def test_debug_alignment_diagnoses_zero_variance_series(logger):
    _add_closed_trade(logger, "t1", "2025-01-02T00:00:00", "2025-01-03T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-06T00:00:00", "2025-01-07T00:00:00", 100.0)  # identical P&L both times
    trades = logger.get_trades(mode="backtest")
    dates = pd.bdate_range("2025-01-02", "2025-01-07")
    prices = pd.Series([100, 110, 110, 90], index=dates)  # market varies, strategy P&L does not

    diag = performance.debug_market_correlation_alignment(trades, prices)
    assert diag["usable_pairs"] == 2
    assert diag["strategy_returns_zero_variance"] is True
    assert diag["market_returns_zero_variance"] is False
    assert "strategy returns" in diag["diagnosis"]


def test_debug_alignment_finds_no_issue_when_correlation_is_computable(logger):
    _add_closed_trade(logger, "t1", "2025-01-02T00:00:00", "2025-01-03T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-06T00:00:00", "2025-01-07T00:00:00", -100.0)
    trades = logger.get_trades(mode="backtest")
    dates = pd.bdate_range("2025-01-02", "2025-01-07")
    prices = pd.Series([100, 110, 110, 90], index=dates)

    diag = performance.debug_market_correlation_alignment(trades, prices)
    assert diag["usable_pairs"] == 2
    assert diag["strategy_returns_zero_variance"] is False
    assert diag["market_returns_zero_variance"] is False
    assert "No nan-causing condition found" in diag["diagnosis"]
    # cross-check against the actual function it's diagnosing
    assert not np.isnan(performance.compute_strategy_market_correlation(trades, prices))


def test_compute_portfolio_greeks_exposure_nets_short_and_long():
    legs = [
        {"side": "SHORT", "qty": 1, "delta": 0.20, "gamma": 0.01, "theta": -0.03, "vega": 0.05},
        {"side": "SHORT", "qty": 1, "delta": -0.20, "gamma": 0.01, "theta": -0.02, "vega": 0.04},
        {"side": "LONG", "qty": 2, "delta": 0.50, "gamma": 0.02, "theta": -0.05, "vega": 0.10},
    ]
    totals = performance.compute_portfolio_greeks_exposure(legs)
    expected_delta = -0.20 + 0.20 + 2 * 0.50
    assert totals["delta"] == pytest.approx(expected_delta)


def test_compute_portfolio_greeks_exposure_empty_list():
    totals = performance.compute_portfolio_greeks_exposure([])
    assert totals == {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}


def test_generate_performance_report_basic_fields(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -50.0)

    report = performance.generate_performance_report(logger, mode="backtest")
    assert report["trade_count"] == 2
    assert report["closed_trade_count"] == 2
    assert report["win_rate"] == pytest.approx(0.5)
    assert report["avg_pnl_per_trade"] == pytest.approx(25.0)
    assert report["portfolio_greeks_exposure"] is None  # no leg_snapshots supplied


def test_generate_performance_report_filters_by_mode(logger):
    _add_closed_trade(logger, "bt1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, mode="backtest")
    _add_closed_trade(logger, "pp1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, mode="paper")

    bt = performance.generate_performance_report(logger, mode="backtest")
    pp = performance.generate_performance_report(logger, mode="paper")
    assert bt["trade_count"] == 1
    assert pp["trade_count"] == 1


def test_generate_performance_report_filters_by_date_range(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-06-01T00:00:00", "2025-06-08T00:00:00", 100.0)

    report = performance.generate_performance_report(logger, mode="backtest", start="2025-05-01", end="2025-12-31")
    assert report["trade_count"] == 1


def test_generate_performance_report_filters_by_run_id(logger):
    _add_closed_trade(logger, "a1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, run_id="runA")
    _add_closed_trade(logger, "a2", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 50.0, run_id="runA")
    _add_closed_trade(logger, "b1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 999.0, run_id="runB")

    result = performance.generate_performance_report(logger, mode="backtest", run_id="runA")
    assert result["trade_count"] == 2
    assert result["run_id"] == "runA"


def test_export_report_csv_flattens_nested_dicts(tmp_path, logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    report = performance.generate_performance_report(logger, mode="backtest")
    out_path = tmp_path / "report.csv"
    performance.export_report_csv(report, out_path)

    content = out_path.read_text()
    assert "pnl_distribution.mean" in content
    assert "win_rate" in content


def test_generate_performance_report_includes_pnl_by_size_multiplier(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, size_multiplier=1.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", 300.0, size_multiplier=3.0)

    report = performance.generate_performance_report(logger, mode="backtest")
    breakdown = report["pnl_by_size_multiplier"]
    assert set(breakdown["size_multiplier"]) == {1.0, 3.0}
    assert breakdown[breakdown["size_multiplier"] == 3.0].iloc[0]["total_pnl"] == pytest.approx(300.0)


def test_export_report_csv_flattens_pnl_by_size_multiplier_dataframe(tmp_path, logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, size_multiplier=1.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", 300.0, size_multiplier=3.0)

    report = performance.generate_performance_report(logger, mode="backtest")
    out_path = tmp_path / "report.csv"
    performance.export_report_csv(report, out_path)

    content = out_path.read_text()
    assert "pnl_by_size_multiplier[1.0].total_pnl" in content
    assert "pnl_by_size_multiplier[3.0].total_pnl" in content
