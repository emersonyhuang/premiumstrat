"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Pure scheduling primitives for alpha_bot_engine.py's `paper daemon` command.
Kept separate from the daemon's actual infinite loop so the decision logic
("is it time to run today's cycle yet?") is unit-testable without mocking
time.sleep or running a real loop.

This project's strategies are day-bar strategies throughout (every chain
fetch, VRP measurement, and exit check is keyed by an as_of_date, not an
intraday timestamp -- see strategies/etf_premium.py, risk/friday_roll.py) --
so the daemon runs ONE consolidated cycle per trading day (check_early_exits
-> run_friday_roll -> strategy.on_bar, the same composition
risk.friday_roll.EtfPremiumWithRoll already uses for backtesting), not
several intraday passes that the underlying strategy logic has no way to act
on differently anyway.
"""
from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path


def is_trading_day(d: date) -> bool:
    """
    Weekday and not a US federal holiday -- an approximation of the NYSE
    calendar (a few NYSE-specific closures, e.g. Good Friday, aren't US
    federal holidays and vice versa) rather than a bundled exchange-calendar
    dependency. A false positive here (running on a real NYSE holiday) is
    harmless -- the chain/price data source simply won't have a fresh bar for
    that date and the cycle's screen finds nothing new to do.
    """
    if d.weekday() >= 5:  # Saturday/Sunday
        return False
    from pandas.tseries.holiday import USFederalHolidayCalendar

    holidays = USFederalHolidayCalendar().holidays(start=date(d.year, 1, 1), end=date(d.year, 12, 31))
    return date(d.year, d.month, d.day) not in {ts.date() for ts in holidays}


def should_run_now(now: datetime, run_time: time, last_run_date: date | None) -> bool:
    """
    True exactly once per trading day, at or after `run_time` local time --
    `last_run_date` (the caller's own memory of when it last actually ran a
    cycle) is what prevents re-running every poll tick for the rest of that day.
    """
    if last_run_date == now.date():
        return False
    if not is_trading_day(now.date()):
        return False
    return now.time() >= run_time


def parse_run_time(value: str) -> time:
    """Parses "HH:MM" (24h, local time) into a datetime.time."""
    hour, minute = value.split(":")
    return time(int(hour), int(minute))


def read_last_run_date(path: str | Path) -> date | None:
    """
    Persisted counterpart to `paper daemon`'s in-memory `last_run_date`, for
    callers that are a fresh OS process on every invocation instead of one
    long-running loop (e.g. `paper earnings run`, invoked repeatedly by an
    external scheduler -- see that command's --run-time/--last-run-marker).
    Returns None (never raises) for a missing or unreadable/empty file, which
    should_run_now already treats identically to "never run before".
    """
    p = Path(path)
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def write_last_run_date(path: str | Path, d: date) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(d.isoformat(), encoding="utf-8")
