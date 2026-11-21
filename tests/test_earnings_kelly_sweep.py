"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pandas as pd
import pytest

from backtest.earnings_kelly_sweep import _top_n_pnl_share


def _trades_df(rows):
    """rows: list of (underlying, exit_ts, realized_pnl)."""
    return pd.DataFrame(rows, columns=["underlying", "exit_ts", "realized_pnl"])


def test_top_n_pnl_share_is_nan_for_empty_trades():
    assert _top_n_pnl_share(_trades_df([])) != _top_n_pnl_share(_trades_df([]))  # NaN != NaN


def test_top_n_pnl_share_is_nan_when_no_trades_are_closed():
    df = _trades_df([("AAPL", None, 100.0), ("MSFT", None, 200.0)])
    result = _top_n_pnl_share(df)
    assert result != result  # NaN


def test_top_n_pnl_share_is_nan_when_total_pnl_is_zero():
    df = _trades_df([("AAPL", "2025-01-08", 500.0), ("MSFT", "2025-01-08", -500.0)])
    result = _top_n_pnl_share(df)
    assert result != result  # NaN, not 0.0 -- share is undefined, not "no concentration"


def test_top_n_pnl_share_full_concentration_when_one_ticker_has_all_profit():
    df = _trades_df([
        ("AAPL", "2025-01-08", 1000.0),
        ("MSFT", "2025-01-08", 0.0),
        ("NVDA", "2025-01-08", 0.0),
    ])
    assert _top_n_pnl_share(df, n=6) == pytest.approx(1.0)


def test_top_n_pnl_share_aggregates_multiple_trades_per_ticker_before_ranking():
    df = _trades_df([
        ("AAPL", "2025-01-08", 300.0),
        ("AAPL", "2025-02-08", 300.0),  # AAPL's TWO trades sum to 600, more than any single MSFT trade
        ("MSFT", "2025-01-08", 500.0),
    ])
    # total = 1100; top-1 ticker by summed pnl is AAPL (600) not MSFT (500 alone)
    assert _top_n_pnl_share(df, n=1) == pytest.approx(600.0 / 1100.0)


def test_top_n_pnl_share_respects_n_smaller_than_ticker_count():
    df = _trades_df([
        ("AAPL", "2025-01-08", 600.0),
        ("MSFT", "2025-01-08", 300.0),
        ("NVDA", "2025-01-08", 100.0),
    ])
    # top-2 of (AAPL=600, MSFT=300, NVDA=100), total=1000 -> (600+300)/1000
    assert _top_n_pnl_share(df, n=2) == pytest.approx(0.9)


def test_top_n_pnl_share_default_n_is_six():
    rows = [(f"T{i}", "2025-01-08", 100.0 * (i + 1)) for i in range(8)]  # 8 tickers, pnl 100..800
    df = _trades_df(rows)
    total = sum(100.0 * (i + 1) for i in range(8))
    top6 = sum(sorted((100.0 * (i + 1) for i in range(8)), reverse=True)[:6])
    assert _top_n_pnl_share(df) == pytest.approx(top6 / total)
