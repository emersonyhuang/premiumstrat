"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Exercises the pure/testable parts of scripts/download_earnings_calendar_yfinance.py
-- nothing here makes a real network call to Yahoo Finance.
"""
from datetime import date

import pandas as pd
import pytest

from scripts import download_earnings_calendar_yfinance as dl


def _earnings_dates_df(rows: list[tuple[str, int]]) -> pd.DataFrame:
    """
    Builds a DataFrame shaped like yfinance's Ticker.get_earnings_dates()
    output: `rows` is a list of (date_str, hour) tuples -- e.g. ("2025-01-29", 16)
    for an after-market report, ("2025-02-10", 6) for a before-market one.
    """
    index = pd.DatetimeIndex(
        [pd.Timestamp(f"{d} {h:02d}:00:00", tz="America/New_York") for d, h in rows]
    )
    return pd.DataFrame({"EPS Estimate": [1.0] * len(rows), "Reported EPS": [1.0] * len(rows)}, index=index)


def test_rows_from_earnings_dates_df_after_market_enters_same_day():
    # AFTER_MARKET_HOUR_CUTOFF (16:00 ET) -- an event at exactly 4 PM ET is a
    # genuine after-market report (live-verified 2026-08-07 against MSFT's
    # real yfinance data, consistently 16:00 ET) -- entry_date is the report
    # date itself.
    df = _earnings_dates_df([("2025-07-29", 16)])
    rows = dl.rows_from_earnings_dates_df("MSFT", df, date(2020, 1, 1), date(2026, 12, 31))
    assert rows == [(date(2025, 7, 29), "MSFT")]


def test_rows_from_earnings_dates_df_before_market_enters_prior_trading_day():
    # BEFORE_MARKET_HOUR_CUTOFF (9:00 ET) -- an event at 6 AM ET is a genuine
    # before-market report (live-verified 2026-08-07 against KO/JNJ/PG's real
    # yfinance data, consistently 6-8 AM ET) -- entry_date is the PRIOR
    # trading day, not the report date itself.
    df = _earnings_dates_df([("2025-07-22", 6)])
    rows = dl.rows_from_earnings_dates_df("KO", df, date(2020, 1, 1), date(2026, 12, 31))
    assert rows == [(date(2025, 7, 21), "KO")]  # 2025-07-22 is a Tuesday -> prior trading day is Monday 07-21


def test_rows_from_earnings_dates_df_before_market_skips_weekend_correctly():
    # A Monday BMO report's prior trading day must be the preceding Friday, not Sunday.
    df = _earnings_dates_df([("2025-07-21", 7)])  # a Monday
    rows = dl.rows_from_earnings_dates_df("JNJ", df, date(2020, 1, 1), date(2026, 12, 31))
    assert rows == [(date(2025, 7, 18), "JNJ")]  # preceding Friday


def test_rows_from_earnings_dates_df_during_market_hours_is_dropped_not_guessed():
    # A timestamp landing DURING the trading session (9 AM-4 PM ET) is
    # ambiguous -- must be dropped, not silently assigned to either bucket.
    df = _earnings_dates_df([("2025-07-29", 12)])
    rows = dl.rows_from_earnings_dates_df("XYZ", df, date(2020, 1, 1), date(2026, 12, 31))
    assert rows == []


def test_rows_from_earnings_dates_df_filters_to_date_range():
    df = _earnings_dates_df([("2019-01-01", 16), ("2025-07-29", 16), ("2027-01-01", 16)])
    rows = dl.rows_from_earnings_dates_df("MSFT", df, date(2020, 1, 1), date(2026, 12, 31))
    assert rows == [(date(2025, 7, 29), "MSFT")]


def test_rows_from_earnings_dates_df_empty_or_none_returns_empty_list():
    assert dl.rows_from_earnings_dates_df("MSFT", None, date(2020, 1, 1), date(2026, 12, 31)) == []
    assert dl.rows_from_earnings_dates_df("MSFT", pd.DataFrame(), date(2020, 1, 1), date(2026, 12, 31)) == []


def test_rows_from_earnings_dates_df_multiple_events_mixed_timing():
    df = _earnings_dates_df([("2025-01-29", 16), ("2025-04-30", 6), ("2025-07-30", 12)])
    rows = dl.rows_from_earnings_dates_df("MIX", df, date(2020, 1, 1), date(2026, 12, 31))
    assert rows == [
        (date(2025, 1, 29), "MIX"),   # AMC -> same day
        (date(2025, 4, 29), "MIX"),   # BMO -> prior trading day (04-30 is a Wednesday -> 04-29)
    ]  # the 12:00 (during-hours) event is dropped


def test_previous_trading_day_matches_alpha_vantage_scripts_convention():
    # Kept IDENTICAL to scripts/download_earnings_calendar.py's helper of the
    # same name -- both scripts feed the same downstream pipeline and must
    # agree on this for a ticker that happens to have data in both sources.
    from scripts import download_earnings_calendar as av_dl

    for d in [date(2025, 7, 22), date(2025, 7, 21), date(2025, 1, 1)]:
        assert dl._previous_trading_day(d) == av_dl._previous_trading_day(d)


def test_load_cached_round_trip_preserves_hour_across_mixed_dst_offsets(tmp_path):
    # Live-verified 2026-08-07: naive pd.read_csv(parse_dates=[0]) silently
    # returns the index as plain strings (not Timestamps) once a cached
    # file's rows span a DST boundary (different UTC offsets across a year of
    # quarterly reports) -- to_datetime raises "Mixed timezones detected"
    # unless utc=True is passed first, and leaving it in UTC afterward would
    # shift every hour by 4-5, breaking the BMO/AMC classification. This
    # locks in that _load_cached does both steps correctly.
    df = _earnings_dates_df([("2025-01-29", 16), ("2025-07-30", 16)])  # spans EST (-05) and EDT (-04)
    cache_path = tmp_path / "MSFT.csv"
    df.to_csv(cache_path)
    reloaded = dl._load_cached(cache_path)
    assert [ts.hour for ts in reloaded.index] == [16, 16]


def test_fetch_and_cache_does_not_write_stub_on_empty_result(tmp_path, monkeypatch):
    # Same lesson as download_earnings_calendar.py's fetch_and_cache fix
    # (live-verified 2026-08-06): an empty/failed fetch must not be cached as
    # if it were a real "no history" answer, or it would silently block every
    # future retry for that ticker.
    monkeypatch.setattr(dl, "fetch_earnings_dates", lambda ticker, limit=dl.DEFAULT_LIMIT: pd.DataFrame())
    result = dl.fetch_and_cache("NODATA", tmp_path)
    assert result is None
    assert not (tmp_path / "NODATA.csv").exists()


def test_fetch_and_cache_does_not_write_stub_on_exception(tmp_path, monkeypatch):
    def _raise(ticker, limit=dl.DEFAULT_LIMIT):
        raise RuntimeError("network error")

    monkeypatch.setattr(dl, "fetch_earnings_dates", _raise)
    result = dl.fetch_and_cache("BROKEN", tmp_path)
    assert result is None
    assert not (tmp_path / "BROKEN.csv").exists()


def test_fetch_and_cache_writes_real_result(tmp_path, monkeypatch):
    df = _earnings_dates_df([("2025-07-29", 16)])
    monkeypatch.setattr(dl, "fetch_earnings_dates", lambda ticker, limit=dl.DEFAULT_LIMIT: df)
    result = dl.fetch_and_cache("MSFT", tmp_path)
    assert result is not None
    assert (tmp_path / "MSFT.csv").exists()
