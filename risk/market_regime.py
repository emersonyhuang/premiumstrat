"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Broad-market volatility-regime conditioning (research design doc Section 21):
a simple, free, quantile-based classification off VIX history
(scripts/download_vix_history.py's cached output), computed point-in-time --
every percentile/regime label here uses ONLY VIX closes strictly before the
requested `as_of_date`, never the full-sample distribution, so a backtest
never learns "this was a crisis regime" using information only visible in
hindsight (the same leakage discipline the doc's Section 17 requires of every
other rolling/historical feature in this project).

Deliberately NOT wired into any strategy's veto/scoring/sizing logic yet --
like strategies/earnings_premium_v2.py's skew and SUE-variance features, this
is a new, unvalidated signal. It is exposed as a diagnostic field for the
decision log / dashboard (see EarningsPremiumV2Strategy's regime fields) so it
can be examined before anyone decides it should gate or scale anything.
"""
from __future__ import annotations

from datetime import date, datetime

import pandas as pd

DEFAULT_LOOKBACK_DAYS = 504  # ~2 trading years, matches this project's other rolling-window conventions
CALM_PERCENTILE_HI = 0.33
ELEVATED_PERCENTILE_HI = 0.75


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def load_vix_history(path: str = "output/vix_history.csv") -> pd.Series:
    """Reads scripts/download_vix_history.py's cached CSV into a date-indexed, ascending-sorted Series of closes."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    series = df.set_index("date")["close"].sort_index()
    return series


def compute_vix_regime(
    vix_series: pd.Series,
    as_of_date,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    calm_hi: float = CALM_PERCENTILE_HI,
    elevated_hi: float = ELEVATED_PERCENTILE_HI,
) -> dict | None:
    """
    Point-in-time VIX level + percentile-within-trailing-window + a 3-bucket
    regime label ("calm" / "elevated" / "crisis"), using only closes strictly
    before `as_of_date` -- both for the CURRENT level (yesterday's close, not
    today's, since today's close isn't known at the moment a pre-market/
    pre-earnings entry decision is made) and for the trailing window the
    percentile is computed against.

    Returns None if there's no VIX history strictly before `as_of_date` (e.g.
    a backtest date earlier than 1990) or the trailing window is empty.
    """
    as_of = _to_date(as_of_date)
    window = vix_series[vix_series.index < pd.Timestamp(as_of)]
    if window.empty:
        return None
    current_level = float(window.iloc[-1])
    trailing = window.iloc[-lookback_days:]
    if len(trailing) < 20:  # too little history for a meaningful percentile
        return None
    percentile = float((trailing <= current_level).mean())
    if percentile <= calm_hi:
        regime = "calm"
    elif percentile <= elevated_hi:
        regime = "elevated"
    else:
        regime = "crisis"
    return {"vix_level": current_level, "vix_percentile": percentile, "vix_regime": regime}
