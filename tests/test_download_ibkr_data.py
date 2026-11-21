"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Exercises the pure/testable parts of scripts/download_ibkr_data.py against a
fake `ib` object -- nothing here makes a real IB Gateway/TWS connection.
"""
from datetime import date

import pandas as pd
import pytest

from scripts import download_ibkr_data as dl


class FakeContract:
    symbol = "SPY"


class FakeIB:
    def qualifyContracts(self, contract):
        return [FakeContract()]


def _price_iv_df(dates, start_price=100.0):
    df = pd.DataFrame(
        {
            "Open": start_price, "High": start_price + 1, "Low": start_price - 1,
            "Close": start_price, "Volume": 1000, "IV": 0.2,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )
    return df


def test_default_port_is_the_paper_gateway_port_not_live():
    assert dl.DEFAULT_PORT == 4002


def test_update_ticker_incremental_full_fetch_when_no_existing_file(tmp_path, monkeypatch):
    new_dates = pd.bdate_range("2025-01-02", periods=3)
    monkeypatch.setattr(dl, "fetch_daily_series", lambda ib, contract, start, end, what: pd.DataFrame({"close": [1, 2, 3]}, index=new_dates))
    monkeypatch.setattr(dl, "merge_price_iv", lambda price_df, iv_df: _price_iv_df(new_dates))

    ok = dl.update_ticker_incremental(FakeIB(), "SPY", tmp_path, as_of=date(2025, 1, 6))

    assert ok is True
    out_path = tmp_path / "SPY_daily_data_2021_2025.csv"
    assert out_path.exists()
    written = pd.read_csv(out_path)
    assert len(written) == 3


def test_update_ticker_incremental_fetches_only_from_day_after_last_existing_row(tmp_path, monkeypatch):
    existing_dates = pd.bdate_range("2025-01-02", periods=3)
    out_path = tmp_path / "SPY_daily_data_2021_2025.csv"
    _price_iv_df(existing_dates).to_csv(out_path)

    captured_start = {}

    def fake_fetch_daily_series(ib, contract, start, end, what):
        captured_start["start"] = start
        return pd.DataFrame({"close": [9]}, index=[pd.Timestamp("2025-01-07")])

    new_dates = [pd.Timestamp("2025-01-07")]
    monkeypatch.setattr(dl, "fetch_daily_series", fake_fetch_daily_series)
    monkeypatch.setattr(dl, "merge_price_iv", lambda price_df, iv_df: _price_iv_df(new_dates, start_price=200.0))

    ok = dl.update_ticker_incremental(FakeIB(), "SPY", tmp_path, as_of=date(2025, 1, 7))

    assert ok is True
    assert captured_start["start"] == existing_dates.max().date() + pd.Timedelta(days=1)

    combined = pd.read_csv(out_path, index_col="Date", parse_dates=True)
    assert len(combined) == 4  # 3 existing + 1 new
    assert combined.loc["2025-01-07", "Close"] == 200.0


def test_update_ticker_incremental_is_a_noop_when_already_up_to_date(tmp_path, monkeypatch):
    existing_dates = pd.bdate_range("2025-01-02", periods=3)
    out_path = tmp_path / "SPY_daily_data_2021_2025.csv"
    _price_iv_df(existing_dates).to_csv(out_path)

    called = {"n": 0}
    monkeypatch.setattr(dl, "fetch_daily_series", lambda *a, **kw: called.update(n=called["n"] + 1))

    ok = dl.update_ticker_incremental(FakeIB(), "SPY", tmp_path, as_of=existing_dates.max().date())

    assert ok is True
    assert called["n"] == 0  # never even tried to fetch -- already current


def test_update_ticker_incremental_handles_empty_new_rows_without_crashing(tmp_path, monkeypatch):
    existing_dates = pd.bdate_range("2025-01-02", periods=3)
    out_path = tmp_path / "SPY_daily_data_2021_2025.csv"
    _price_iv_df(existing_dates).to_csv(out_path)

    monkeypatch.setattr(dl, "fetch_daily_series", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(dl, "merge_price_iv", lambda price_df, iv_df: pd.DataFrame())

    ok = dl.update_ticker_incremental(FakeIB(), "SPY", tmp_path, as_of=date(2025, 1, 7))

    assert ok is True  # not an error -- just nothing new to add
    combined = pd.read_csv(out_path)
    assert len(combined) == 3  # unchanged


def test_update_ticker_incremental_returns_false_when_contract_does_not_qualify(tmp_path, monkeypatch):
    class UnqualifiableIB:
        def qualifyContracts(self, contract):
            return []

    ok = dl.update_ticker_incremental(UnqualifiableIB(), "BADTICKER", tmp_path, as_of=date(2025, 1, 7))
    assert ok is False
