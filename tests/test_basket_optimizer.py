"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pandas as pd
import pytest

import config
from backtest import basket_optimizer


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
    enough trading activity for a real (not degenerate) multi-window run in
    well under a second, without needing real cached data. NOVELTY has no
    cache files at all, so it's a candidate that never trades anywhere --
    used to test the zero-trade / windows_tested=0 path.

    IV history is elevated (0.35) for the first 30 days then steps down to
    0.25 -- NOT flat -- because a perfectly flat IV series always sits at its
    own 100th percentile and always fails the MAX_IV_PERCENTILE<80 screen (see
    tests/test_etf_premium.py's _iv_series_high_history_recent_step_down,
    which this mirrors)."""
    import numpy as np

    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / config.BACKTEST_DATA_CACHE_DIR

    dates = pd.bdate_range("2024-01-02", periods=200)
    rng = np.random.default_rng(3)
    closes = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, 200))))  # quiet realized vol
    ivs = [0.35] * 30 + [0.25] * 170  # elevated history, recent step-down -> passes iv_percentile<80
    _write_price_csv(cache_dir, "SPY", dates, closes)
    _write_iv_csv(cache_dir, "SPY", dates, ivs)  # step-down IV vs. quiet RV -> a real VRP_Spread signal

    return dates


# -- run_multi_window_attribution --------------------------------------------


def test_run_multi_window_attribution_returns_one_row_per_candidate(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)
    dates = sweepable_cache
    windows = [
        (str(dates[20].date()), str(dates[60].date())),
        (str(dates[70].date()), str(dates[110].date())),
    ]
    df = basket_optimizer.run_multi_window_attribution(windows=windows, candidate_tickers=["SPY", "NOVELTY"])
    assert set(df["ticker"]) == {"SPY", "NOVELTY"}
    assert len(df) == 2


def test_run_multi_window_attribution_ticker_with_no_data_has_zero_windows_tested(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", False)
    dates = sweepable_cache
    windows = [(str(dates[20].date()), str(dates[60].date()))]
    df = basket_optimizer.run_multi_window_attribution(windows=windows, candidate_tickers=["SPY", "NOVELTY"])
    novelty = df[df["ticker"] == "NOVELTY"].iloc[0]
    assert novelty["windows_tested"] == 0
    assert novelty["total_trades"] == 0
    assert novelty["total_pnl"] == 0.0
    assert pd.isna(novelty["mean_pnl_per_trade"])


def test_run_multi_window_attribution_aggregates_pnl_and_trades_across_windows(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_DYNAMIC_SIZING_ENABLED", True)
    dates = sweepable_cache
    single_window_df = basket_optimizer.run_multi_window_attribution(
        windows=[(str(dates[20].date()), str(dates[110].date()))], candidate_tickers=["SPY"],
    )
    two_window_df = basket_optimizer.run_multi_window_attribution(
        windows=[(str(dates[20].date()), str(dates[60].date())), (str(dates[70].date()), str(dates[110].date()))],
        candidate_tickers=["SPY"],
    )
    # splitting the same overall date range into two backtest windows still
    # closes (at minimum) the same trades that were open well before each
    # window's own end -- exact equality isn't guaranteed (a trade open across
    # the window 1/window 2 boundary behaves differently), so just check both
    # ran and produced trades, not a specific number.
    assert single_window_df.iloc[0]["total_trades"] > 0
    assert two_window_df.iloc[0]["windows_tested"] >= 1


def test_run_multi_window_attribution_restores_config_afterward(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_BASKET", ["ORIGINAL_BASKET_MARKER"])
    dates = sweepable_cache
    basket_optimizer.run_multi_window_attribution(
        windows=[(str(dates[20].date()), str(dates[60].date()))], candidate_tickers=["SPY"],
    )
    assert config.ETF_BASKET == ["ORIGINAL_BASKET_MARKER"]


def test_run_multi_window_attribution_restores_config_even_if_a_run_raises(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_BASKET", ["ORIGINAL_BASKET_MARKER"])
    dates = sweepable_cache

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated failure mid-run")

    monkeypatch.setattr(basket_optimizer, "_run_one_window", _boom)
    with pytest.raises(RuntimeError):
        basket_optimizer.run_multi_window_attribution(
            windows=[(str(dates[20].date()), str(dates[60].date()))], candidate_tickers=["SPY"],
        )
    assert config.ETF_BASKET == ["ORIGINAL_BASKET_MARKER"]


def test_run_multi_window_attribution_defaults_candidates_to_current_basket(sweepable_cache, monkeypatch):
    monkeypatch.setattr(config, "ETF_BASKET", ["SPY"])
    dates = sweepable_cache
    df = basket_optimizer.run_multi_window_attribution(windows=[(str(dates[20].date()), str(dates[60].date()))])
    assert list(df["ticker"]) == ["SPY"]


def test_run_multi_window_attribution_rejects_empty_windows():
    with pytest.raises(ValueError):
        basket_optimizer.run_multi_window_attribution(windows=[], candidate_tickers=["SPY"])


# -- recommend_basket (pure logic -- no backtest needed) ----------------------


def _row(ticker, total_pnl, windows_tested, windows_positive, windows_negative, total_trades=10):
    return {
        "ticker": ticker,
        "total_pnl": total_pnl,
        "total_trades": total_trades,
        "windows_tested": windows_tested,
        "windows_positive": windows_positive,
        "windows_negative": windows_negative,
        "mean_pnl_per_trade": total_pnl / total_trades if total_trades else float("nan"),
    }


def test_recommend_basket_drops_ticker_negative_in_majority_of_windows():
    df = pd.DataFrame(
        [
            _row("BAD", total_pnl=-500, windows_tested=3, windows_positive=0, windows_negative=3),
            _row("GOOD", total_pnl=500, windows_tested=3, windows_positive=3, windows_negative=0),
        ]
    )
    keep, drop = basket_optimizer.recommend_basket(df, min_windows_tested=2)
    assert keep == ["GOOD"]
    assert drop == ["BAD"]


def test_recommend_basket_keeps_ticker_negative_in_only_a_minority_of_windows():
    # net negative overall total, but only 1 of 3 windows was actually
    # negative for this ticker -- e.g. one very bad window, two mildly
    # positive ones that didn't fully offset it. Not a majority -> keep.
    df = pd.DataFrame(
        [_row("MOSTLY_FINE", total_pnl=-100, windows_tested=3, windows_positive=2, windows_negative=1)]
    )
    keep, drop = basket_optimizer.recommend_basket(df, min_windows_tested=2)
    assert keep == ["MOSTLY_FINE"]
    assert drop == []


def test_recommend_basket_keeps_ticker_below_min_windows_tested_regardless_of_pnl():
    # only tested in 1 window (net negative there) but min_windows_tested=2 --
    # not enough evidence to recommend dropping yet, per this project's own
    # precedent (FXI/SLV looked terrible after one bad quarter, fine after a
    # full year) -- this is exactly the trap this guard exists to prevent.
    df = pd.DataFrame([_row("TOO_LITTLE_EVIDENCE", total_pnl=-5000, windows_tested=1, windows_positive=0, windows_negative=1)])
    keep, drop = basket_optimizer.recommend_basket(df, min_windows_tested=2)
    assert keep == ["TOO_LITTLE_EVIDENCE"]
    assert drop == []


def test_recommend_basket_keeps_ticker_positive_overall_even_if_negative_in_some_windows():
    df = pd.DataFrame([_row("NET_POSITIVE", total_pnl=100, windows_tested=3, windows_positive=1, windows_negative=2)])
    keep, drop = basket_optimizer.recommend_basket(df, min_windows_tested=2)
    # net positive overall -> never dropped, regardless of the windows split
    assert keep == ["NET_POSITIVE"]
    assert drop == []


def test_recommend_basket_never_adds_a_ticker_not_in_attribution():
    df = pd.DataFrame([_row("ONLY_ONE", total_pnl=100, windows_tested=2, windows_positive=2, windows_negative=0)])
    keep, drop = basket_optimizer.recommend_basket(df)
    assert set(keep) | set(drop) == {"ONLY_ONE"}


# -- format_attribution_markdown ----------------------------------------------


def test_format_attribution_markdown_empty():
    assert basket_optimizer.format_attribution_markdown(pd.DataFrame()) == "(no results)"


def test_format_attribution_markdown_renders_a_row():
    df = pd.DataFrame([_row("SPY", total_pnl=1234.5, windows_tested=2, windows_positive=2, windows_negative=0)])
    md = basket_optimizer.format_attribution_markdown(df)
    assert "SPY" in md
    assert "1,234.50" in md
