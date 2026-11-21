"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pandas as pd
import pytest

from risk.market_regime import compute_vix_regime, load_vix_history


def _series(dates, values):
    return pd.Series(values, index=pd.to_datetime(dates))


def test_compute_vix_regime_none_when_no_prior_history():
    s = _series(["2025-01-05"], [15.0])
    assert compute_vix_regime(s, "2025-01-01") is None


def test_compute_vix_regime_none_when_window_too_thin():
    s = _series(["2025-01-01", "2025-01-02"], [15.0, 16.0])
    assert compute_vix_regime(s, "2025-01-05") is None


def test_compute_vix_regime_uses_only_strictly_prior_data():
    # Today's (as_of_date's own) close must NOT be visible -- point-in-time discipline.
    dates = pd.bdate_range("2024-01-01", periods=30)
    values = [15.0] * 29 + [999.0]  # a huge spike ON as_of_date itself
    s = _series(dates, values)
    result = compute_vix_regime(s, dates[-1])
    assert result is not None
    assert result["vix_level"] == pytest.approx(15.0)  # NOT 999.0


def test_compute_vix_regime_calm_vs_crisis_labels():
    dates = pd.bdate_range("2024-01-01", periods=100)
    values = list(range(1, 100)) + [1000]  # trailing window mostly low, current (last prior) is near the top
    s = _series(dates, values)
    # as_of_date is one day AFTER the last date in `dates` so the whole series is "prior"
    as_of = dates[-1] + pd.Timedelta(days=1)
    result = compute_vix_regime(s, as_of)
    assert result is not None
    assert result["vix_regime"] == "crisis"
    assert result["vix_percentile"] > 0.9


def test_compute_vix_regime_calm_label_for_low_percentile():
    dates = pd.bdate_range("2024-01-01", periods=100)
    values = [50.0] * 99 + [1.0]  # current value near the bottom of its own trailing window
    s = _series(dates, values)
    as_of = dates[-1] + pd.Timedelta(days=1)
    result = compute_vix_regime(s, as_of)
    assert result is not None
    assert result["vix_regime"] == "calm"


def test_load_vix_history_roundtrip(tmp_path):
    path = tmp_path / "vix.csv"
    pd.DataFrame({"date": ["2024-01-02", "2024-01-01"], "close": [15.5, 14.2]}).to_csv(path, index=False)
    s = load_vix_history(str(path))
    assert list(s.index) == sorted(s.index)  # ascending
    assert s.iloc[0] == pytest.approx(14.2)
    assert s.iloc[-1] == pytest.approx(15.5)
