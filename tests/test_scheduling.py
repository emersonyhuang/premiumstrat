"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
from datetime import date, datetime, time

from execution.scheduling import (
    is_trading_day, parse_run_time, read_last_run_date, should_run_now, write_last_run_date,
)


def test_is_trading_day_true_for_an_ordinary_weekday():
    assert is_trading_day(date(2025, 1, 8)) is True  # Wednesday


def test_is_trading_day_false_for_saturday():
    assert is_trading_day(date(2025, 1, 11)) is False


def test_is_trading_day_false_for_sunday():
    assert is_trading_day(date(2025, 1, 12)) is False


def test_is_trading_day_false_for_us_federal_holiday():
    assert is_trading_day(date(2025, 1, 1)) is False  # New Year's Day


def test_is_trading_day_false_for_thanksgiving():
    assert is_trading_day(date(2025, 11, 27)) is False


def test_should_run_now_true_at_or_after_run_time_on_a_fresh_trading_day():
    now = datetime(2025, 1, 8, 16, 15)
    assert should_run_now(now, run_time=time(16, 15), last_run_date=None) is True


def test_should_run_now_false_before_run_time():
    now = datetime(2025, 1, 8, 15, 59)
    assert should_run_now(now, run_time=time(16, 15), last_run_date=None) is False


def test_should_run_now_false_if_already_ran_today():
    now = datetime(2025, 1, 8, 17, 0)
    assert should_run_now(now, run_time=time(16, 15), last_run_date=date(2025, 1, 8)) is False


def test_should_run_now_true_again_the_next_trading_day():
    now = datetime(2025, 1, 9, 16, 15)
    assert should_run_now(now, run_time=time(16, 15), last_run_date=date(2025, 1, 8)) is True


def test_should_run_now_false_on_a_weekend_even_after_run_time():
    now = datetime(2025, 1, 11, 20, 0)  # Saturday
    assert should_run_now(now, run_time=time(16, 15), last_run_date=None) is False


def test_parse_run_time():
    assert parse_run_time("16:15") == time(16, 15)
    assert parse_run_time("09:05") == time(9, 5)


def test_read_last_run_date_returns_none_when_file_missing(tmp_path):
    assert read_last_run_date(tmp_path / "does_not_exist.txt") is None


def test_write_then_read_last_run_date_round_trips(tmp_path):
    marker = tmp_path / "control" / "earnings_last_run_date.txt"
    write_last_run_date(marker, date(2025, 1, 8))
    assert read_last_run_date(marker) == date(2025, 1, 8)


def test_write_last_run_date_creates_parent_directories(tmp_path):
    marker = tmp_path / "nested" / "control" / "marker.txt"
    write_last_run_date(marker, date(2025, 1, 8))
    assert marker.exists()


def test_read_last_run_date_returns_none_for_empty_file(tmp_path):
    marker = tmp_path / "marker.txt"
    marker.write_text("")
    assert read_last_run_date(marker) is None


def test_read_last_run_date_returns_none_for_unparseable_content(tmp_path):
    marker = tmp_path / "marker.txt"
    marker.write_text("not-a-date")
    assert read_last_run_date(marker) is None
