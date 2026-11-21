"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import numpy as np
import pandas as pd
import pytest

from backtest import report
from journal.trade_logger import TradeLogger


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


def _add_closed_trade(
    logger, trade_id, entry_ts, exit_ts, realized_pnl, underlying="SPY", entry_iv=0.20, mode="backtest",
    size_multiplier=1.0, run_id=None,
):
    logger.record_entry(
        trade_id=trade_id, strategy="etf_premium", underlying=underlying, structure="short_strangle",
        entry_ts=entry_ts, expiration="2025-01-08", strikes=[480, 520], entry_iv=entry_iv, entry_delta=0.20,
        credit_received=800.0, mode=mode, size_multiplier=size_multiplier, run_id=run_id,
    )
    logger.record_exit(trade_id=trade_id, exit_ts=exit_ts, exit_price=50.0, exit_reason="expired", realized_pnl=realized_pnl)


def test_compute_equity_curve_is_cumulative_and_ordered(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -50.0)
    _add_closed_trade(logger, "t3", "2025-01-15T00:00:00", "2025-01-22T00:00:00", 200.0)

    trades = logger.get_trades(mode="backtest")
    curve = report.compute_equity_curve(trades)

    assert list(curve.values) == [100.0, 50.0, 250.0]


def test_compute_equity_curve_empty_when_no_closed_trades(logger):
    logger.record_entry(
        trade_id="open1", strategy="etf_premium", underlying="SPY", structure="short_strangle",
        entry_ts="2025-01-01T00:00:00", expiration="2025-01-08", strikes=[480, 520], entry_iv=0.2,
        entry_delta=0.2, credit_received=800.0, mode="backtest",
    )
    trades = logger.get_trades(mode="backtest")
    curve = report.compute_equity_curve(trades)
    assert curve.empty


def test_compute_max_drawdown():
    curve = pd.Series([100.0, 250.0, 150.0, 400.0, 100.0], index=pd.RangeIndex(5))
    dd = report.compute_max_drawdown(curve)
    assert dd == pytest.approx(300.0)  # peak 400 -> trough 100


def test_compute_max_drawdown_empty_curve_is_zero():
    assert report.compute_max_drawdown(pd.Series(dtype=float)) == 0.0


def test_compute_max_drawdown_pct_relative_to_nav_not_cumulative_pnl():
    # equity_curve is cumulative PnL starting at 0 (per compute_equity_curve);
    # NAV curve = starting_net_liq + equity_curve. Peak NAV 1,040,000 (at
    # cumulative PnL +40,000), trough NAV 1,010,000 (at cumulative PnL
    # +10,000) -> drawdown = 30,000 / 1,040,000, NOT 30,000/40,000 (which is
    # what dividing by cumulative PnL directly, instead of NAV, would give)
    curve = pd.Series([40_000.0, 10_000.0], index=pd.RangeIndex(2))
    dd_pct = report.compute_max_drawdown_pct(curve, starting_net_liq=1_000_000.0)
    assert dd_pct == pytest.approx(30_000.0 / 1_040_000.0)


def test_compute_max_drawdown_pct_empty_curve_is_zero():
    assert report.compute_max_drawdown_pct(pd.Series(dtype=float), starting_net_liq=1_000_000.0) == 0.0


def test_compute_max_drawdown_pct_zero_starting_nav_is_zero():
    curve = pd.Series([100.0, -50.0], index=pd.RangeIndex(2))
    assert report.compute_max_drawdown_pct(curve, starting_net_liq=0.0) == 0.0


def test_compute_win_rate(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -50.0)
    _add_closed_trade(logger, "t3", "2025-01-15T00:00:00", "2025-01-22T00:00:00", 200.0)

    trades = logger.get_trades(mode="backtest")
    assert report.compute_win_rate(trades) == pytest.approx(2 / 3)


def test_compute_win_rate_nan_with_no_closed_trades(logger):
    trades = logger.get_trades(mode="backtest")
    assert np.isnan(report.compute_win_rate(trades))


def test_compute_pnl_distribution(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -50.0)

    trades = logger.get_trades(mode="backtest")
    dist = report.compute_pnl_distribution(trades)
    assert dist["count"] == 2
    assert dist["mean"] == pytest.approx(25.0)
    assert dist["min"] == -50.0
    assert dist["max"] == 100.0


def test_compute_chain_quality_fraction():
    assert report.compute_chain_quality_fraction({"MODELED": 3, "HISTORICAL": 1}) == pytest.approx(0.75)
    assert np.isnan(report.compute_chain_quality_fraction(None))
    assert np.isnan(report.compute_chain_quality_fraction({"MODELED": 0, "HISTORICAL": 0}))


def test_compute_avg_vrp_captured_without_price_data_is_nan(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    trades = logger.get_trades(mode="backtest")
    assert np.isnan(report.compute_avg_vrp_captured(trades, price_data=None))


def test_compute_avg_vrp_captured_with_flat_price_series_equals_entry_iv(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, entry_iv=0.20)
    trades = logger.get_trades(mode="backtest")

    dates = pd.bdate_range("2025-01-01", "2025-01-08")
    flat_prices = pd.Series(100.0, index=dates)  # zero realized vol

    vrp = report.compute_avg_vrp_captured(trades, price_data={"SPY": flat_prices})
    assert vrp == pytest.approx(0.20, abs=1e-6)


def test_compute_pnl_by_size_multiplier_groups_correctly(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, size_multiplier=1.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -50.0, size_multiplier=1.0)
    _add_closed_trade(logger, "t3", "2025-01-15T00:00:00", "2025-01-22T00:00:00", 300.0, size_multiplier=3.0)

    trades = logger.get_trades(mode="backtest")
    grouped = report.compute_pnl_by_size_multiplier(trades)

    assert list(grouped.columns) == ["size_multiplier", "count", "win_rate", "mean_pnl", "total_pnl"]
    assert len(grouped) == 2

    baseline_row = grouped[grouped["size_multiplier"] == 1.0].iloc[0]
    assert baseline_row["count"] == 2
    assert baseline_row["win_rate"] == pytest.approx(0.5)
    assert baseline_row["mean_pnl"] == pytest.approx(25.0)
    assert baseline_row["total_pnl"] == pytest.approx(50.0)

    scaled_row = grouped[grouped["size_multiplier"] == 3.0].iloc[0]
    assert scaled_row["count"] == 1
    assert scaled_row["win_rate"] == pytest.approx(1.0)
    assert scaled_row["total_pnl"] == pytest.approx(300.0)


def test_compute_pnl_by_size_multiplier_empty_when_no_closed_trades(logger):
    grouped = report.compute_pnl_by_size_multiplier(logger.get_trades(mode="backtest"))
    assert grouped.empty
    assert list(grouped.columns) == ["size_multiplier", "count", "win_rate", "mean_pnl", "total_pnl"]


def test_generate_report_includes_pnl_by_size_multiplier(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, size_multiplier=1.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", 200.0, size_multiplier=2.0)

    result = report.generate_report(logger, mode="backtest")
    breakdown = result["pnl_by_size_multiplier"]
    assert set(breakdown["size_multiplier"]) == {1.0, 2.0}


def test_generate_report_includes_disclaimer_and_stats(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-01-08T00:00:00", "2025-01-15T00:00:00", -50.0)

    result = report.generate_report(logger, mode="backtest", chain_source_counts={"MODELED": 5, "HISTORICAL": 5})

    assert result["disclaimer"] == report.DISCLAIMER
    assert result["trade_count"] == 2
    assert result["closed_trade_count"] == 2
    assert result["modeled_chain_fraction"] == pytest.approx(0.5)
    assert result["win_rate"] == pytest.approx(0.5)


def test_generate_report_filters_by_mode(logger):
    _add_closed_trade(logger, "bt1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, mode="backtest")
    _add_closed_trade(logger, "pp1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, mode="paper")

    bt_report = report.generate_report(logger, mode="backtest")
    pp_report = report.generate_report(logger, mode="paper")
    assert bt_report["trade_count"] == 1
    assert pp_report["trade_count"] == 1


def test_generate_report_filters_by_date_range(logger):
    _add_closed_trade(logger, "t1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0)
    _add_closed_trade(logger, "t2", "2025-06-01T00:00:00", "2025-06-08T00:00:00", 100.0)

    result = report.generate_report(logger, mode="backtest", start="2025-05-01", end="2025-12-31")
    assert result["trade_count"] == 1


def test_generate_report_filters_by_run_id(logger):
    # regression test: re-running the same backtest window (same entry_ts
    # values) without clearing the journal must not silently pollute a
    # report scoped to one specific run_id
    _add_closed_trade(logger, "a1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, run_id="runA")
    _add_closed_trade(logger, "a2", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 50.0, run_id="runA")
    _add_closed_trade(logger, "b1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 999.0, run_id="runB")

    result = report.generate_report(logger, mode="backtest", run_id="runA")
    assert result["trade_count"] == 2
    assert result["run_id"] == "runA"


def test_generate_report_run_id_defaults_to_all_runs(logger):
    _add_closed_trade(logger, "a1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 100.0, run_id="runA")
    _add_closed_trade(logger, "b1", "2025-01-01T00:00:00", "2025-01-08T00:00:00", 999.0, run_id="runB")

    result = report.generate_report(logger, mode="backtest")
    assert result["trade_count"] == 2
    assert "all runs" in result["run_id"]


# -- compute_return_correlation_matrix / find_correlated_pairs -------------------


def _price_series(n, start_price, log_rets, start="2024-01-02"):
    prices = start_price * np.exp(np.cumsum(log_rets))
    return pd.Series(prices, index=pd.bdate_range(start=start, periods=n))


def test_compute_return_correlation_matrix_perfectly_correlated_series():
    n = 100
    rng = np.random.default_rng(1)
    base_rets = rng.normal(0.0, 0.01, n)
    price_data = {
        "AAA": _price_series(n, 100.0, base_rets),
        "BBB": _price_series(n, 50.0, base_rets),  # identical returns, different scale
    }
    matrix = report.compute_return_correlation_matrix(price_data, lookback_days=60)
    assert matrix.loc["AAA", "BBB"] == pytest.approx(1.0, abs=1e-9)


def test_compute_return_correlation_matrix_uncorrelated_series_near_zero():
    n = 300
    rng = np.random.default_rng(2)
    price_data = {
        "AAA": _price_series(n, 100.0, rng.normal(0.0, 0.01, n)),
        "BBB": _price_series(n, 100.0, rng.normal(0.0, 0.01, n)),  # independent RNG draw
    }
    matrix = report.compute_return_correlation_matrix(price_data, lookback_days=250)
    assert abs(matrix.loc["AAA", "BBB"]) < 0.3


def test_compute_return_correlation_matrix_respects_as_of_date_no_lookahead():
    n = 100
    rng = np.random.default_rng(3)
    base_rets = rng.normal(0.0, 0.01, n)
    dates = pd.bdate_range(start="2024-01-02", periods=n)
    price_data = {
        "AAA": _price_series(n, 100.0, base_rets),
        "BBB": _price_series(n, 50.0, base_rets),
    }
    # trim as-of well before the series' actual end -- must not raise or use later data
    matrix = report.compute_return_correlation_matrix(price_data, lookback_days=30, as_of_date=dates[50])
    assert not matrix.empty


def test_compute_return_correlation_matrix_drops_tickers_with_too_little_history():
    n = 100
    rng = np.random.default_rng(4)
    price_data = {
        "AAA": _price_series(n, 100.0, rng.normal(0.0, 0.01, n)),
        "THIN": pd.Series([100.0], index=pd.bdate_range(start="2024-01-02", periods=1)),  # one price, no return
    }
    matrix = report.compute_return_correlation_matrix(price_data, lookback_days=60)
    assert "THIN" not in matrix.columns


def test_compute_return_correlation_matrix_empty_input_returns_empty():
    assert report.compute_return_correlation_matrix({}).empty


def test_find_correlated_pairs_flags_pairs_at_or_above_threshold():
    matrix = pd.DataFrame(
        {"AAA": [1.0, 0.8, 0.1], "BBB": [0.8, 1.0, 0.2], "CCC": [0.1, 0.2, 1.0]},
        index=["AAA", "BBB", "CCC"],
    )
    pairs = report.find_correlated_pairs(matrix, threshold=0.70)
    assert len(pairs) == 1
    assert set([pairs.iloc[0]["ticker_a"], pairs.iloc[0]["ticker_b"]]) == {"AAA", "BBB"}
    assert pairs.iloc[0]["correlation"] == pytest.approx(0.8)


def test_find_correlated_pairs_flags_strong_negative_correlation_too():
    matrix = pd.DataFrame(
        {"AAA": [1.0, -0.9], "BBB": [-0.9, 1.0]},
        index=["AAA", "BBB"],
    )
    pairs = report.find_correlated_pairs(matrix, threshold=0.70)
    assert len(pairs) == 1
    assert pairs.iloc[0]["correlation"] == pytest.approx(-0.9)


def test_find_correlated_pairs_none_below_threshold():
    matrix = pd.DataFrame(
        {"AAA": [1.0, 0.1], "BBB": [0.1, 1.0]},
        index=["AAA", "BBB"],
    )
    pairs = report.find_correlated_pairs(matrix, threshold=0.70)
    assert pairs.empty


def test_find_correlated_pairs_empty_matrix_returns_empty():
    assert report.find_correlated_pairs(pd.DataFrame()).empty


def test_find_correlated_pairs_default_threshold_is_config_value():
    import config

    matrix = pd.DataFrame(
        {"AAA": [1.0, config.CORRELATION_FLAG_THRESHOLD], "BBB": [config.CORRELATION_FLAG_THRESHOLD, 1.0]},
        index=["AAA", "BBB"],
    )
    pairs = report.find_correlated_pairs(matrix)
    assert len(pairs) == 1
