"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pandas as pd
import pytest

import config
from backtest import kelly_sweep


def _write_price_csv(cache_dir, ticker, dates, closes):
    path = cache_dir / "prices"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "close": closes}).to_csv(path / f"{ticker}.csv", index=False)


def _write_iv_csv(cache_dir, ticker, dates, ivs):
    path = cache_dir / "iv"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates, "iv": ivs}).to_csv(path / f"{ticker}.csv", index=False)


@pytest.fixture
def sweepable_cache(tmp_path, monkeypatch):
    """A small, fast SPY-only universe with an elevated, steady VRP_Spread --
    enough trading activity for a real (not degenerate) sweep in well under a
    second, without needing 4 months / 11 tickers of real cached data."""
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])  # only SPY has cache files written below -> only SPY trades

    import numpy as np

    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR

    dates = pd.bdate_range("2024-01-02", periods=90)
    rng = np.random.default_rng(3)
    closes = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, 90))))  # quiet realized vol
    _write_price_csv(cache_dir, "SPY", dates, closes)
    _write_iv_csv(cache_dir, "SPY", dates, [0.25] * 90)  # elevated IV vs. quiet RV -> a real VRP_Spread signal

    return dates


def test_run_kelly_sweep_returns_one_row_per_fraction(sweepable_cache):
    dates = sweepable_cache
    df = kelly_sweep.run_kelly_sweep(
        start=str(dates[20].date()), end=str(dates[60].date()), fractions=[0.10, 0.30, 0.50],
    )
    assert list(df["kelly_fraction"]) == [0.10, 0.30, 0.50]
    assert set(df.columns) == {"kelly_fraction", "total_net_pnl", "max_drawdown_pct", "peak_bpr_pct_of_nav", "closed_trades"}


def test_run_kelly_sweep_restores_config_afterward(sweepable_cache, monkeypatch):
    dates = sweepable_cache
    monkeypatch.setattr(config, "KELLY_FRACTION", 0.777)
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)

    kelly_sweep.run_kelly_sweep(start=str(dates[20].date()), end=str(dates[40].date()), fractions=[0.10, 0.20])

    assert config.KELLY_FRACTION == 0.777
    assert config.ETF_DYNAMIC_SIZING_ENABLED is False


def test_run_kelly_sweep_restores_config_even_if_a_run_raises(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "KELLY_FRACTION", 0.777)
    dates = sweepable_cache

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated failure mid-sweep")

    monkeypatch.setattr(kelly_sweep, "_run_one_backtest", _boom)
    with pytest.raises(RuntimeError):
        kelly_sweep.run_kelly_sweep(start=str(dates[20].date()), end=str(dates[40].date()), fractions=[0.10, 0.20])

    assert config.KELLY_FRACTION == 0.777


def test_run_kelly_sweep_higher_fraction_never_reduces_peak_bpr(sweepable_cache):
    # a larger KELLY_FRACTION scales every Kelly-sized position up (or leaves
    # it unchanged if caps/edge already bind) -- it should never result in a
    # *lower* peak BPR than a smaller fraction on the identical window
    dates = sweepable_cache
    df = kelly_sweep.run_kelly_sweep(
        start=str(dates[20].date()), end=str(dates[70].date()), fractions=[0.10, 0.60],
    )
    low = df[df["kelly_fraction"] == 0.10].iloc[0]
    high = df[df["kelly_fraction"] == 0.60].iloc[0]
    assert high["peak_bpr_pct_of_nav"] >= low["peak_bpr_pct_of_nav"]


def test_run_kelly_sweep_default_fractions_span_010_to_060(sweepable_cache):
    # a single trading day means (effectively) no trades -- this exercises
    # the default-fractions branch cheaply, without needing a real window
    df = kelly_sweep.run_kelly_sweep(start="2024-01-02", end="2024-01-02")
    assert df["kelly_fraction"].min() == pytest.approx(0.10)
    assert df["kelly_fraction"].max() == pytest.approx(0.60)
    assert len(df) == 11


def test_format_sweep_markdown_produces_a_table_with_header_and_rows():
    df = pd.DataFrame([
        {"kelly_fraction": 0.10, "total_net_pnl": 1000.0, "max_drawdown_pct": 0.02, "peak_bpr_pct_of_nav": 0.05, "closed_trades": 3},
        {"kelly_fraction": 0.20, "total_net_pnl": 1500.0, "max_drawdown_pct": 0.03, "peak_bpr_pct_of_nav": 0.09, "closed_trades": 3},
    ])
    md = kelly_sweep.format_sweep_markdown(df)
    lines = md.splitlines()
    assert lines[0].startswith("|") and "KELLY_FRACTION" in lines[0]
    assert lines[1].startswith("|---")
    assert "0.10" in lines[2] and "$1,000.00" in lines[2] and "2.00%" in lines[2] and "5.00%" in lines[2]
    assert "0.20" in lines[3]


def test_format_sweep_markdown_empty_dataframe():
    assert kelly_sweep.format_sweep_markdown(pd.DataFrame()) == "(no results)"
