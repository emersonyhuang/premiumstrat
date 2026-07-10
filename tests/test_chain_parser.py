"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
from datetime import date

import pandas as pd
import pytest

from gateway import chain_parser


def _chain_records():
    return [
        {"code": "US.SPY250718C500000", "strike_price": 500.0, "option_type": "CALL", "strike_time": "2025-07-18"},
        {"code": "US.SPY250718P480000", "strike_price": 480.0, "option_type": "PUT", "strike_time": "2025-07-18"},
        {"code": "US.SPY250718P470000", "strike_price": 470.0, "option_type": "PUT", "strike_time": "2025-07-18"},
        {"code": "US.SPY250718C520000", "strike_price": 520.0, "option_type": "CALL", "strike_time": "2025-07-18"},
    ]


def _snapshot_records():
    return [
        {
            "code": "US.SPY250718C500000",
            "bid_price": 2.00,
            "ask_price": 2.10,
            "last_price": 2.05,
            "option_implied_volatility": 0.18,
            "option_delta": 0.20,
            "option_gamma": 0.01,
            "option_theta": -0.03,
            "option_vega": 0.05,
            "option_open_interest": 500,
            "volume": 120,
        },
        {
            "code": "US.SPY250718P480000",
            "bid_price": 1.50,
            "ask_price": 1.60,
            "last_price": 1.55,
            "option_implied_volatility": 0.19,
            "option_delta": -0.20,
            "option_gamma": 0.01,
            "option_theta": -0.02,
            "option_vega": 0.04,
            "option_open_interest": 400,
            "volume": 90,
        },
        {
            # illiquid: bid <= 0
            "code": "US.SPY250718P470000",
            "bid_price": 0.0,
            "ask_price": 0.30,
            "last_price": 0.10,
            "option_implied_volatility": 0.25,
            "option_delta": -0.08,
            "option_gamma": 0.005,
            "option_theta": -0.01,
            "option_vega": 0.02,
            "option_open_interest": 30,
            "volume": 2,
        },
        {
            # illiquid: wide spread relative to mid
            "code": "US.SPY250718C520000",
            "bid_price": 0.50,
            "ask_price": 0.90,
            "last_price": 0.60,
            "option_implied_volatility": 0.30,
            "option_delta": 0.05,
            "option_gamma": 0.002,
            "option_theta": -0.01,
            "option_vega": 0.01,
            "option_open_interest": 20,
            "volume": 1,
        },
    ]


def test_parse_chain_records_normalizes_fields():
    df = chain_parser.parse_chain_records(_chain_records())
    assert list(df.columns) == ["code", "strike", "call_put", "expiration"]
    assert df.loc[df["code"] == "US.SPY250718C500000", "strike"].iloc[0] == 500.0
    assert df.loc[df["code"] == "US.SPY250718C500000", "call_put"].iloc[0] == "CALL"
    assert df.loc[df["code"] == "US.SPY250718C500000", "expiration"].iloc[0] == date(2025, 7, 18)


def test_parse_chain_records_empty():
    df = chain_parser.parse_chain_records([])
    assert df.empty


def test_build_normalized_chain_computes_mid_and_dte():
    chain_df = chain_parser.parse_chain_records(_chain_records())
    snap_df = chain_parser.parse_snapshot_records(_snapshot_records())
    out = chain_parser.build_normalized_chain(chain_df, snap_df, quote_date="2025-07-11")

    row = out[out["code"] == "US.SPY250718C500000"].iloc[0]
    assert row["mid"] == pytest.approx(2.05)
    assert row["dte"] == 7


def test_build_normalized_chain_rejects_illiquid_strikes():
    chain_df = chain_parser.parse_chain_records(_chain_records())
    snap_df = chain_parser.parse_snapshot_records(_snapshot_records())
    out = chain_parser.build_normalized_chain(chain_df, snap_df, quote_date="2025-07-11")

    codes = set(out["code"])
    assert "US.SPY250718P470000" not in codes  # bid <= 0
    assert "US.SPY250718C520000" not in codes  # spread/mid > 0.15
    assert "US.SPY250718C500000" in codes
    assert "US.SPY250718P480000" in codes


def test_select_by_delta_finds_closest_within_tolerance():
    chain_df = chain_parser.parse_chain_records(_chain_records())
    snap_df = chain_parser.parse_snapshot_records(_snapshot_records())
    out = chain_parser.build_normalized_chain(chain_df, snap_df, quote_date="2025-07-11")

    call = chain_parser.select_by_delta(out, target_delta=0.20, side="CALL")
    assert call is not None
    assert call["code"] == "US.SPY250718C500000"

    put = chain_parser.select_by_delta(out, target_delta=0.20, side="PUT")
    assert put is not None
    assert put["code"] == "US.SPY250718P480000"


def test_select_by_delta_returns_none_outside_tolerance():
    chain_df = chain_parser.parse_chain_records(_chain_records())
    snap_df = chain_parser.parse_snapshot_records(_snapshot_records())
    out = chain_parser.build_normalized_chain(chain_df, snap_df, quote_date="2025-07-11")

    result = chain_parser.select_by_delta(out, target_delta=0.45, side="CALL", tolerance=0.03)
    assert result is None


def test_iv_percentile_and_rank():
    series = pd.Series([0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25])
    pct = chain_parser.iv_percentile(series, current_iv=0.20)
    rnk = chain_parser.iv_rank(series, current_iv=0.20)
    assert 0 <= pct <= 100
    assert 0 <= rnk <= 100
    # 0.20 is the 5th of 7 values (0-indexed 4), so 4/7 values <= it
    assert pct == pytest.approx(100 * 5 / 7)
    assert rnk == pytest.approx((0.20 - 0.10) / (0.25 - 0.10) * 100)


def test_iv_percentile_empty_series_returns_nan():
    result = chain_parser.iv_percentile(pd.Series([], dtype=float), current_iv=0.2)
    assert pd.isna(result)
