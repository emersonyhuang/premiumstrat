"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import numpy as np
import pandas as pd
import pytest

import config
from backtest import ticker_outlier_screen


def _trades_df(rows: list[dict]) -> pd.DataFrame:
    """rows: list of {underlying, exit_ts, realized_pnl} (exit_ts=None -> still open)."""
    defaults = {"underlying": None, "exit_ts": None, "realized_pnl": 0.0}
    return pd.DataFrame([{**defaults, **r} for r in rows])


def _write_price_csv(cache_dir, ticker, dates, closes):
    path = cache_dir / "prices"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "close": closes}).to_csv(path / f"{ticker}.csv", index=False)


def _write_iv_csv(cache_dir, ticker, dates, ivs):
    path = cache_dir / "iv"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "iv": ivs}).to_csv(path / f"{ticker}.csv", index=False)


# -- compute_ticker_statistics -------------------------------------------------


def test_compute_ticker_statistics_basic_stats():
    rng = np.random.default_rng(1)
    # 20 trades with a clearly negative mean and real variance
    pnls = list(rng.normal(loc=-100.0, scale=20.0, size=20))
    rows = [{"underlying": "AAA", "exit_ts": f"2024-01-{i+1:02d}", "realized_pnl": p} for i, p in enumerate(pnls)]
    df = _trades_df(rows)

    stats_df = ticker_outlier_screen.compute_ticker_statistics(df, min_trades=15)
    assert len(stats_df) == 1
    row = stats_df.iloc[0]
    assert row["ticker"] == "AAA"
    assert row["count"] == 20
    assert row["mean_pnl"] < 0
    assert bool(row["sufficient_sample"]) is True
    # a consistently negative ticker should have a small p_value_negative
    assert row["p_value_negative"] < 0.05


def test_compute_ticker_statistics_ignores_open_trades():
    df = _trades_df(
        [
            {"underlying": "AAA", "exit_ts": None, "realized_pnl": 0.0},  # still open, must be excluded
            {"underlying": "AAA", "exit_ts": "2024-01-01", "realized_pnl": 100.0},
        ]
    )
    stats_df = ticker_outlier_screen.compute_ticker_statistics(df, min_trades=1)
    assert stats_df.iloc[0]["count"] == 1


def test_compute_ticker_statistics_no_trades_returns_empty():
    df = _trades_df([])
    stats_df = ticker_outlier_screen.compute_ticker_statistics(df)
    assert stats_df.empty


def test_compute_ticker_statistics_single_trade_has_nan_stats():
    df = _trades_df([{"underlying": "AAA", "exit_ts": "2024-01-01", "realized_pnl": -500.0}])
    stats_df = ticker_outlier_screen.compute_ticker_statistics(df, min_trades=15)
    row = stats_df.iloc[0]
    assert row["count"] == 1
    assert pd.isna(row["t_stat"])
    assert pd.isna(row["p_value_negative"])
    assert bool(row["sufficient_sample"]) is False


def test_compute_ticker_statistics_zero_variance_has_nan_stats():
    # every trade identical -> zero variance -> t-test undefined
    df = _trades_df([{"underlying": "AAA", "exit_ts": f"2024-01-{i+1:02d}", "realized_pnl": -50.0} for i in range(20)])
    stats_df = ticker_outlier_screen.compute_ticker_statistics(df, min_trades=15)
    row = stats_df.iloc[0]
    assert pd.isna(row["t_stat"])
    assert pd.isna(row["p_value_negative"])


def test_compute_ticker_statistics_sufficient_sample_flag():
    rng = np.random.default_rng(2)
    few = [{"underlying": "SMALL", "exit_ts": f"2024-01-{i+1:02d}", "realized_pnl": p}
           for i, p in enumerate(rng.normal(-100.0, 20.0, 5))]
    many = [{"underlying": "BIG", "exit_ts": f"2024-02-{i+1:02d}", "realized_pnl": p}
            for i, p in enumerate(rng.normal(-100.0, 20.0, 20))]
    df = _trades_df(few + many)
    stats_df = ticker_outlier_screen.compute_ticker_statistics(df, min_trades=15)
    small_row = stats_df[stats_df["ticker"] == "SMALL"].iloc[0]
    big_row = stats_df[stats_df["ticker"] == "BIG"].iloc[0]
    assert bool(small_row["sufficient_sample"]) is False
    assert bool(big_row["sufficient_sample"]) is True


def test_compute_ticker_statistics_positive_ticker_has_large_p_value_negative():
    rng = np.random.default_rng(3)
    pnls = list(rng.normal(loc=100.0, scale=20.0, size=20))
    rows = [{"underlying": "WINNER", "exit_ts": f"2024-01-{i+1:02d}", "realized_pnl": p} for i, p in enumerate(pnls)]
    df = _trades_df(rows)
    stats_df = ticker_outlier_screen.compute_ticker_statistics(df, min_trades=15)
    row = stats_df.iloc[0]
    assert row["mean_pnl"] > 0
    assert row["p_value_negative"] > 0.5  # strong evidence AGAINST "this ticker is negative"


# -- recommend_outliers (pure logic) -------------------------------------------


def _row(ticker, count, mean_pnl, p_value_negative, sufficient_sample):
    return {
        "ticker": ticker, "count": count, "mean_pnl": mean_pnl, "std_pnl": 10.0,
        "t_stat": -1.0 if mean_pnl < 0 else 1.0, "p_value_negative": p_value_negative,
        "sufficient_sample": sufficient_sample,
    }


def test_recommend_outliers_drops_significantly_negative_sufficient_sample():
    df = pd.DataFrame([_row("BAD", 20, -100.0, 0.01, True)])
    keep, drop = ticker_outlier_screen.recommend_outliers(df, p_threshold=0.10)
    assert keep == []
    assert drop == ["BAD"]


def test_recommend_outliers_keeps_insufficient_sample_regardless_of_p_value():
    df = pd.DataFrame([_row("TOO_FEW", 3, -100.0, 0.01, False)])
    keep, drop = ticker_outlier_screen.recommend_outliers(df, p_threshold=0.10)
    assert keep == ["TOO_FEW"]
    assert drop == []


def test_recommend_outliers_keeps_negative_but_not_significant():
    df = pd.DataFrame([_row("NOISY", 20, -50.0, 0.40, True)])
    keep, drop = ticker_outlier_screen.recommend_outliers(df, p_threshold=0.10)
    assert keep == ["NOISY"]
    assert drop == []


def test_recommend_outliers_keeps_positive_mean_even_if_p_value_small():
    # shouldn't happen given how p_value_negative is computed, but the keep
    # logic itself must not drop a positive-mean ticker regardless
    df = pd.DataFrame([_row("GOOD", 20, 100.0, 0.01, True)])
    keep, drop = ticker_outlier_screen.recommend_outliers(df, p_threshold=0.10)
    assert keep == ["GOOD"]
    assert drop == []


def test_recommend_outliers_nan_p_value_is_kept():
    df = pd.DataFrame([_row("SINGLE_TRADE", 1, -100.0, float("nan"), False)])
    keep, drop = ticker_outlier_screen.recommend_outliers(df)
    assert keep == ["SINGLE_TRADE"]
    assert drop == []


# -- format_stats_markdown ----------------------------------------------------


def test_format_stats_markdown_empty():
    assert ticker_outlier_screen.format_stats_markdown(pd.DataFrame()) == "(no results)"


def test_format_stats_markdown_renders_a_row():
    df = pd.DataFrame([_row("AAA", 20, -100.0, 0.02, True)])
    md = ticker_outlier_screen.format_stats_markdown(df)
    assert "AAA" in md
    assert "0.0200" in md


# -- run_single_backtest (integration, real engine) ---------------------------


@pytest.fixture
def sweepable_cache(tmp_path, monkeypatch):
    """Same fixture pattern as test_basket_optimizer.py -- step-down IV so the
    VRP screen actually passes (a flat IV always sits at its own 100th
    percentile and fails MAX_IV_PERCENTILE<80)."""
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR

    dates = pd.bdate_range("2024-01-02", periods=200)
    rng = np.random.default_rng(3)
    closes = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, 200))))
    ivs = [0.35] * 30 + [0.25] * 170
    _write_price_csv(cache_dir, "SPY", dates, closes)
    _write_iv_csv(cache_dir, "SPY", dates, ivs)

    return dates


def test_run_single_backtest_restores_config_afterward(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_BASKET", ["ORIGINAL_BASKET_MARKER"])
    dates = sweepable_cache
    ticker_outlier_screen.run_single_backtest(
        start=str(dates[20].date()), end=str(dates[110].date()), candidate_tickers=["SPY"],
    )
    assert config.ETF_BASKET == ["ORIGINAL_BASKET_MARKER"]


def test_run_single_backtest_produces_real_trades(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    dates = sweepable_cache
    trades_df = ticker_outlier_screen.run_single_backtest(
        start=str(dates[20].date()), end=str(dates[110].date()), candidate_tickers=["SPY"],
    )
    assert len(trades_df) > 0
    assert "SPY" in set(trades_df["underlying"])
