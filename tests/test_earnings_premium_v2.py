"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
import strategies.earnings_premium_v2 as earnings_premium_v2_module
from gateway.chain_parser import CHAIN_COLUMNS
from strategies.earnings_premium import StubEarningsCalendarProvider
from strategies.earnings_premium_v2 import (
    EarningsPremiumV2Strategy,
    VetoResult,
    choose_structure,
    compute_cold_start_win_prob,
    compute_iv30_rv30_ratio,
    compute_liquidity_score,
    compute_richness_z,
    compute_skew_features,
    compute_sue_variance_asof,
    compute_tail_risk_score,
    composite_score,
    load_ticker_surprise_history,
    load_ticker_worst_ratios,
    veto_cascade,
    veto_cascade_from_ticker_row,
)


def _row(**kwargs) -> pd.Series:
    base = {c: None for c in CHAIN_COLUMNS}
    base["source"] = "HISTORICAL"
    base.update(kwargs)
    return pd.Series(base)


# -- compute_tail_risk_score -------------------------------------------------------


def test_tail_risk_score_none_is_zero():
    assert compute_tail_risk_score(None) == 0.0


def test_tail_risk_score_nan_is_zero():
    assert compute_tail_risk_score(float("nan")) == 0.0


def test_tail_risk_score_below_lo_is_zero():
    assert compute_tail_risk_score(config.EARNINGS_SEVERITY_RATIO_LO - 0.1) == 0.0


def test_tail_risk_score_at_hi_saturates_to_one():
    assert compute_tail_risk_score(config.EARNINGS_SEVERITY_RATIO_HI) == pytest.approx(1.0)


def test_tail_risk_score_above_hi_still_clips_to_one():
    assert compute_tail_risk_score(config.EARNINGS_SEVERITY_RATIO_HI + 10.0) == pytest.approx(1.0)


def test_tail_risk_score_midpoint():
    mid = (config.EARNINGS_SEVERITY_RATIO_LO + config.EARNINGS_SEVERITY_RATIO_HI) / 2
    assert compute_tail_risk_score(mid) == pytest.approx(0.5)


# -- compute_liquidity_score --------------------------------------------------------


def test_liquidity_score_modeled_chain_is_perfect():
    call = _row(open_interest=0, volume=0, source="MODELED")
    put = _row(open_interest=0, volume=0, source="MODELED")
    assert compute_liquidity_score(call, put, "MODELED") == 1.0


def test_liquidity_score_real_chain_well_above_minimums():
    call = _row(open_interest=config.EARNINGS_MIN_OPEN_INTEREST * 10, volume=config.EARNINGS_MIN_VOLUME * 10)
    put = _row(open_interest=config.EARNINGS_MIN_OPEN_INTEREST * 10, volume=config.EARNINGS_MIN_VOLUME * 10)
    assert compute_liquidity_score(call, put, "HISTORICAL") == pytest.approx(1.0)


def test_liquidity_score_real_chain_thin_leg_drags_score_down():
    call = _row(open_interest=config.EARNINGS_MIN_OPEN_INTEREST * 10, volume=config.EARNINGS_MIN_VOLUME * 10)
    put = _row(open_interest=config.EARNINGS_MIN_OPEN_INTEREST // 2, volume=config.EARNINGS_MIN_VOLUME * 10)
    score = compute_liquidity_score(call, put, "HISTORICAL")
    assert score == pytest.approx(0.5)


# -- compute_richness_z --------------------------------------------------------------


def test_richness_z_no_baseline_is_none():
    assert compute_richness_z(0.05, None, None) is None


def test_richness_z_zero_std_is_none():
    assert compute_richness_z(0.05, 0.04, 0.0) is None


def test_richness_z_basic():
    assert compute_richness_z(today_implied_move_pct=0.06, mean_implied_move_pct=0.04, std_implied_move_pct=0.01) == pytest.approx(2.0)


# -- compute_skew_features -----------------------------------------------------------


def test_skew_features_none_for_empty_chain():
    assert compute_skew_features(pd.DataFrame(columns=CHAIN_COLUMNS), spot=100.0) is None


def test_skew_features_none_for_too_few_rows():
    rows = [dict(call_put="CALL", strike=100.0, iv=0.3, mid=1.0, bid=0.9, ask=1.1, source="MODELED")]
    chain = pd.DataFrame(rows)
    assert compute_skew_features(chain, spot=100.0, min_rows=6) is None


def test_skew_features_flat_iv_modeled_chain_has_zero_slope_and_curvature():
    # Mirrors backtest/data_loader.py's MODELED chain: every strike priced off
    # ONE flat IV -- see this module's docstring on why skew is diagnostic-only.
    strikes = np.linspace(80, 120, 15)
    rows = [dict(call_put="CALL" if i % 2 == 0 else "PUT", strike=k, iv=0.35, mid=1.0, bid=0.95, ask=1.05, source="MODELED") for i, k in enumerate(strikes)]
    chain = pd.DataFrame(rows)
    feats = compute_skew_features(chain, spot=100.0)
    assert feats is not None
    assert feats["skew_slope"] == pytest.approx(0.0, abs=1e-9)
    assert feats["skew_curvature"] == pytest.approx(0.0, abs=1e-9)


def test_skew_features_detects_negative_skew():
    # Classic equity skew: OTM puts (low strike, negative log-moneyness) richer
    # than OTM calls -- IV should DECREASE as log-moneyness increases -> a1 < 0.
    strikes = np.linspace(70, 130, 25)
    rows = []
    for k in strikes:
        m = math.log(k / 100.0)
        iv = 0.30 - 0.15 * m + 0.05 * m**2
        rows.append(dict(call_put="PUT" if k < 100 else "CALL", strike=k, iv=iv, mid=1.0, bid=0.98, ask=1.02, source="HISTORICAL"))
    chain = pd.DataFrame(rows)
    feats = compute_skew_features(chain, spot=100.0)
    assert feats is not None
    assert feats["skew_slope"] < 0
    assert feats["skew_curvature"] > 0


# -- veto_cascade / veto_cascade_from_ticker_row ------------------------------------


def test_veto_cascade_passes_clean_candidate():
    result = veto_cascade(liquidity_score=1.0, tail_risk_score=0.1, richness_z=1.0, quiet_win_prob=0.8)
    assert result.passed
    assert result.failed_layer is None


def test_veto_cascade_fails_liquidity_first():
    # Both liquidity AND tail risk are bad -- liquidity (Layer 1) should win, being cheapest/first.
    result = veto_cascade(liquidity_score=0.1, tail_risk_score=1.0, richness_z=1.0, quiet_win_prob=0.8)
    assert not result.passed
    assert result.failed_layer == "1_tradability"


def test_veto_cascade_fails_tail_risk_after_liquidity_clears():
    result = veto_cascade(liquidity_score=1.0, tail_risk_score=1.0, richness_z=1.0, quiet_win_prob=0.8)
    assert not result.passed
    assert result.failed_layer == "2_event_risk_exclusion"


def test_veto_cascade_fails_vrp_requirement():
    result = veto_cascade(liquidity_score=1.0, tail_risk_score=0.1, richness_z=config.EARNINGS_V2_MIN_RICHNESS_Z - 0.5, quiet_win_prob=0.8)
    assert not result.passed
    assert result.failed_layer == "3_vrp_requirement"


def test_veto_cascade_unrated_richness_does_not_fail_vrp_layer():
    # None (no historical IV baseline) is "no information", not "bad information" -- must not veto Layer 3.
    result = veto_cascade(liquidity_score=1.0, tail_risk_score=0.1, richness_z=None, quiet_win_prob=0.8)
    assert result.passed


def test_veto_cascade_does_not_hard_veto_on_low_quiet_win_prob():
    # Deliberate deviation from the research doc's Section 19 table -- see
    # veto_cascade's docstring: a hard win_prob cutoff contradicts an already-
    # settled user decision (config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR) that risk
    # should scale continuously, never hard-cut to zero. A very low win_prob
    # still passes the cascade -- it's the Kelly/BPR sizing step that shrinks it.
    result = veto_cascade(liquidity_score=1.0, tail_risk_score=0.1, richness_z=1.0, quiet_win_prob=0.01)
    assert result.passed
    assert result.layers["quiet_win_prob"] == pytest.approx(0.01)


def test_veto_cascade_from_ticker_row_hard_vetoes_extreme_worst_ratio():
    result = veto_cascade_from_ticker_row(
        liquidity_score=1.0, worst_ratio=config.EARNINGS_V2_HARD_VETO_WORST_RATIO, richness_z=1.0, quiet_win_prob=0.9,
    )
    assert not result.passed
    assert result.failed_layer == "2_event_risk_exclusion"


def test_veto_cascade_from_ticker_row_passes_below_hard_veto_even_with_high_tail_score():
    # worst_ratio at EARNINGS_SEVERITY_RATIO_HI saturates tail_risk_score to 1.0,
    # but that alone must NOT hard-veto -- only EARNINGS_V2_HARD_VETO_WORST_RATIO does.
    result = veto_cascade_from_ticker_row(
        liquidity_score=1.0, worst_ratio=config.EARNINGS_SEVERITY_RATIO_HI, richness_z=1.0, quiet_win_prob=0.9,
    )
    assert result.passed
    assert result.layers["tail_risk_score"] == pytest.approx(1.0)


def test_veto_cascade_from_ticker_row_no_history_does_not_hard_veto():
    result = veto_cascade_from_ticker_row(liquidity_score=1.0, worst_ratio=None, richness_z=1.0, quiet_win_prob=0.9)
    assert result.passed


# -- composite_score -----------------------------------------------------------------


def test_composite_score_worse_tail_risk_lowers_score():
    kwargs = dict(quiet_win_prob=0.8, richness_z=1.0, liquidity_score=1.0)
    good = composite_score(tail_risk_score=0.0, **kwargs)
    bad = composite_score(tail_risk_score=0.9, **kwargs)
    assert bad < good


def test_composite_score_missing_richness_is_neutral_not_zero():
    score_none = composite_score(quiet_win_prob=0.8, richness_z=None, tail_risk_score=0.1, liquidity_score=1.0)
    score_zero_z = composite_score(quiet_win_prob=0.8, richness_z=-config.EARNINGS_IV_RICHNESS_Z_HI, tail_risk_score=0.1, liquidity_score=1.0)
    assert score_none > score_zero_z
    assert score_none > 0


def test_composite_score_zero_liquidity_zeroes_score():
    assert composite_score(quiet_win_prob=0.9, richness_z=2.0, tail_risk_score=0.0, liquidity_score=0.0) == 0.0


# -- choose_structure -----------------------------------------------------------------


def test_choose_structure_low_tail_risk_is_strangle():
    assert choose_structure(config.EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO - 0.1) == "strangle"


def test_choose_structure_material_tail_risk_is_iron_condor():
    assert choose_structure(config.EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO) == "iron_condor"
    assert choose_structure(0.99) == "iron_condor"


# -- load_ticker_worst_ratios ----------------------------------------------------------


def test_load_ticker_worst_ratios(tmp_path):
    path = tmp_path / "quality.csv"
    pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "worst_ratio": [1.2, float("nan"), 3.5]}).to_csv(path, index=False)
    result = load_ticker_worst_ratios(str(path))
    assert result == {"AAA": 1.2, "CCC": 3.5}


def test_load_ticker_worst_ratios_missing_column(tmp_path):
    path = tmp_path / "quality.csv"
    pd.DataFrame({"ticker": ["AAA"]}).to_csv(path, index=False)
    assert load_ticker_worst_ratios(str(path)) == {}


# -- load_ticker_surprise_history / compute_sue_variance_asof -----------------------


def _write_raw_earnings(raw_dir, ticker, quarters):
    """quarters: list of (reportedDate_str, surprisePercentage_str_or_None)."""
    payload = {
        "symbol": ticker,
        "quarterlyEarnings": [
            {"reportedDate": d, "surprisePercentage": p, "reportedEPS": "1.0", "estimatedEPS": "0.9"}
            for d, p in quarters
        ],
    }
    (raw_dir / f"{ticker}.json").write_text(json.dumps(payload))


def test_load_ticker_surprise_history_missing_dir_returns_empty(tmp_path):
    assert load_ticker_surprise_history(str(tmp_path / "nope")) == {}


def test_load_ticker_surprise_history_parses_and_sorts(tmp_path):
    _write_raw_earnings(tmp_path, "AAPL", [("2025-01-30", "2.5"), ("2024-10-31", "1.1"), ("2025-04-30", "-0.5")])
    result = load_ticker_surprise_history(str(tmp_path))
    assert result["AAPL"] == [(date(2024, 10, 31), 1.1), (date(2025, 1, 30), 2.5), (date(2025, 4, 30), -0.5)]


def test_load_ticker_surprise_history_skips_unparseable_surprise(tmp_path):
    _write_raw_earnings(tmp_path, "OLD", [("2000-01-01", "None"), ("2000-04-01", "3.3")])
    result = load_ticker_surprise_history(str(tmp_path))
    assert result["OLD"] == [(date(2000, 4, 1), 3.3)]


def test_load_ticker_surprise_history_skips_malformed_json(tmp_path):
    (tmp_path / "BROKEN.json").write_text("{not valid json")
    _write_raw_earnings(tmp_path, "GOOD", [("2020-01-01", "1.0")] * 4)
    result = load_ticker_surprise_history(str(tmp_path))
    assert "BROKEN" not in result
    assert "GOOD" in result


def test_compute_sue_variance_asof_none_below_min_events():
    history = [(date(2024, 1, 1), 1.0), (date(2024, 4, 1), 2.0)]
    assert compute_sue_variance_asof(history, "2024-07-01", min_events=4) is None


def test_compute_sue_variance_asof_excludes_events_on_or_after_as_of_date():
    # Point-in-time discipline: an event dated exactly as_of_date, or later, must not leak in.
    history = [(date(2024, 1, 1), 1.0), (date(2024, 4, 1), 1.0), (date(2024, 7, 1), 1.0), (date(2024, 10, 1), 1.0)]
    future_event = [(date(2025, 1, 1), 999.0)]
    variance_without_future = compute_sue_variance_asof(history, date(2025, 1, 1), min_events=4)
    variance_with_future = compute_sue_variance_asof(history + future_event, date(2025, 1, 1), min_events=4)
    assert variance_without_future == variance_with_future  # future_event must be excluded either way


def test_compute_sue_variance_asof_computes_real_variance():
    history = [(date(2024, 1, 1), 0.0), (date(2024, 4, 1), 10.0), (date(2024, 7, 1), 0.0), (date(2024, 10, 1), 10.0)]
    result = compute_sue_variance_asof(history, date(2025, 1, 1), min_events=4)
    assert result == pytest.approx(np.var([0.0, 10.0, 0.0, 10.0], ddof=1))
    assert result > 0


# -- compute_cold_start_win_prob ---------------------------------------------------


def test_compute_cold_start_win_prob_none_ratio_is_none():
    assert compute_cold_start_win_prob(None) is None


def test_compute_cold_start_win_prob_disabled_via_config_is_none(monkeypatch):
    monkeypatch.setattr(config, "EARNINGS_V2_COLD_START_IVRV_ENABLED", False)
    assert compute_cold_start_win_prob(1.35) is None


def test_compute_cold_start_win_prob_richer_ratio_scores_higher():
    # Monotonicity, not an exact number tied to the fitted constants -- richer
    # IV vs. realized vol (higher ratio) must score a HIGHER win_prob (lower
    # blowout risk), matching the fitted formula's negative slope and the
    # source research's own finding.
    cheap = compute_cold_start_win_prob(0.5)
    rich = compute_cold_start_win_prob(3.0)
    assert cheap < rich


def test_compute_cold_start_win_prob_can_go_below_neutral_default():
    # The whole point of this estimate is to replace the flat, neutral 0.50
    # "no information" default with a real read that CAN indicate a
    # genuinely bad-looking cold-start candidate -- clamping to 0.50 would
    # silently discard that entire downside half (see this function's
    # docstring for why it uses EARNINGS_WIN_PROB_ABSOLUTE_FLOOR, not
    # KELLY_WIN_PROB_FLOOR, as its lower bound).
    result = compute_cold_start_win_prob(config.EARNINGS_V2_COLD_START_IVRV_CLIP_LO)
    assert result < config.KELLY_WIN_PROB_FLOOR


def test_compute_cold_start_win_prob_clamped_to_absolute_floor_and_ceil():
    extreme_low = compute_cold_start_win_prob(-999.0)  # clipped to CLIP_LO internally
    extreme_high = compute_cold_start_win_prob(999.0)  # clipped to CLIP_HI internally
    assert extreme_low >= config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR
    assert extreme_high <= config.KELLY_WIN_PROB_CEIL


def test_compute_cold_start_win_prob_input_ratio_is_clipped_not_extrapolated():
    # A ratio far beyond CLIP_HI must score IDENTICALLY to CLIP_HI itself --
    # the clip is a genuine input clamp, not just a cosmetic bound on the
    # (already-bounded-by-the-sigmoid) output.
    at_clip = compute_cold_start_win_prob(config.EARNINGS_V2_COLD_START_IVRV_CLIP_HI)
    far_beyond = compute_cold_start_win_prob(config.EARNINGS_V2_COLD_START_IVRV_CLIP_HI * 100)
    assert at_clip == pytest.approx(far_beyond)


# -- compute_iv30_rv30_ratio --------------------------------------------------------


class _StubDataSource:
    """Minimal get_iv_series/get_price_series stand-in -- same shape HistoricalDataSource/LiveDataSource expose."""

    def __init__(self, iv_series: pd.Series | None = None, price_series: pd.Series | None = None, raise_on_access: bool = False):
        self._iv_series = iv_series
        self._price_series = price_series
        self._raise = raise_on_access

    def get_iv_series(self, ticker):
        if self._raise:
            raise RuntimeError("no cached data")
        return self._iv_series

    def get_price_series(self, ticker):
        if self._raise:
            raise RuntimeError("no cached data")
        return self._price_series


def _series(dates: list[str], values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.to_datetime(dates))


def test_compute_iv30_rv30_ratio_no_cached_data_is_none():
    ds = _StubDataSource(raise_on_access=True)
    assert compute_iv30_rv30_ratio(ds, "NOPE", "2025-01-30") is None


def test_compute_iv30_rv30_ratio_too_little_price_history_is_none():
    iv = _series(["2025-01-29"], [0.30])
    prices = _series(["2025-01-28", "2025-01-29"], [100.0, 101.0])  # only 1 return, needs rv_window_days+1 rows
    ds = _StubDataSource(iv_series=iv, price_series=prices)
    assert compute_iv30_rv30_ratio(ds, "TICK", "2025-01-30", rv_window_days=5) is None


def test_compute_iv30_rv30_ratio_no_iv_on_or_before_as_of_date_is_none():
    iv = _series(["2025-02-05"], [0.30])  # only AFTER as_of_date
    prices = _series([f"2025-01-{d:02d}" for d in range(20, 27)], [100, 101, 99, 102, 98, 103, 100])
    ds = _StubDataSource(iv_series=iv, price_series=prices)
    assert compute_iv30_rv30_ratio(ds, "TICK", "2025-01-30", rv_window_days=5) is None


def test_compute_iv30_rv30_ratio_computes_real_ratio_and_is_point_in_time_safe():
    dates = [f"2025-01-{d:02d}" for d in range(20, 28)]  # 20..27 inclusive, 8 rows
    # Last row (dated exactly as_of_date, 2025-01-27) is a deliberately wild
    # outlier value -- if the realized-vol window incorrectly included it,
    # the computed ratio would NOT match this test's expected value, which
    # is computed excluding it. This is the point-in-time-safety check.
    price_values = [100.0, 102.0, 98.0, 103.0, 99.0, 101.0, 97.0, 50.0]
    prices = _series(dates, price_values)
    # IV series has a value ON as_of_date (2025-01-27) and a stale earlier one --
    # must use the ON-or-before value (0.35), not the stale one (0.20).
    iv = _series(["2025-01-20", "2025-01-27"], [0.20, 0.35])
    ds = _StubDataSource(iv_series=iv, price_series=prices)

    result = compute_iv30_rv30_ratio(ds, "TICK", "2025-01-27", rv_window_days=5)

    strictly_before = np.array(price_values[:-1])  # excludes the 2025-01-27 outlier
    tail = strictly_before[-6:]  # last rv_window_days+1 = 6 rows
    rets = np.log(tail[1:] / tail[:-1])
    expected_rv = float(np.std(rets, ddof=1) * np.sqrt(252))
    assert result == pytest.approx(0.35 / expected_rv)


# -- recent-breach cooldown ---------------------------------------------------------


class _ExplodingDataSource:
    """Raises if ANY method is actually called -- proves the cooldown short-circuits before touching data."""

    def __getattr__(self, name):
        def _boom(*args, **kwargs):
            raise AssertionError(f"cooldown should have skipped before calling data_source.{name}")
        return _boom


def _make_v2_strategy(**kwargs) -> EarningsPremiumV2Strategy:
    return EarningsPremiumV2Strategy(_ExplodingDataSource(), StubEarningsCalendarProvider({}), **kwargs)


def test_on_position_closed_breach_exit_arms_cooldown():
    strategy = _make_v2_strategy()
    strategy._on_position_closed("XYZ", "breach_exit", -5000.0)
    assert strategy._cooldown_remaining["XYZ"] == config.EARNINGS_V2_COOLDOWN_EVENTS


def test_on_position_closed_non_breach_exit_does_not_arm_cooldown():
    strategy = _make_v2_strategy()
    for reason in ("iv_crush_exit", "time_stop", "stop_loss_exit"):
        strategy._on_position_closed("XYZ", reason, -1.0)
        assert "XYZ" not in strategy._cooldown_remaining


def test_on_position_closed_disabled_via_config_does_not_arm_cooldown(monkeypatch):
    monkeypatch.setattr(config, "EARNINGS_V2_COOLDOWN_ENABLED", False)
    strategy = _make_v2_strategy()
    strategy._on_position_closed("XYZ", "breach_exit", -5000.0)
    assert "XYZ" not in strategy._cooldown_remaining


def test_on_position_closed_second_breach_rearms_full_window_not_stacked():
    strategy = _make_v2_strategy()
    strategy._cooldown_remaining["XYZ"] = 1
    strategy._on_position_closed("XYZ", "breach_exit", -5000.0)
    assert strategy._cooldown_remaining["XYZ"] == config.EARNINGS_V2_COOLDOWN_EVENTS  # reset, not 1 + EVENTS


def test_build_entry_proposal_skips_ticker_in_cooldown_without_touching_data_source():
    strategy = _make_v2_strategy()
    strategy._cooldown_remaining["XYZ"] = 2
    result = strategy.build_entry_proposal("XYZ", date(2025, 1, 30), date(2025, 1, 31))
    assert result is None
    assert strategy._cooldown_remaining["XYZ"] == 1  # decremented
    assert strategy.decision_log[-1]["outcome"] == "cooldown_skipped"
    assert strategy.decision_log[-1]["failed_layer"] == "0_recent_breach_cooldown"
    assert strategy.decision_log[-1]["passed"] is False


def test_build_entry_proposal_cooldown_expires_after_configured_events(monkeypatch):
    monkeypatch.setattr(config, "EARNINGS_V2_COOLDOWN_EVENTS", 1)
    strategy = _make_v2_strategy()
    strategy._cooldown_remaining["XYZ"] = 1

    result = strategy.build_entry_proposal("XYZ", date(2025, 1, 30), date(2025, 1, 31))
    assert result is None
    # Popped, not left at 0 (2026-08-30: matches "absent == not in cooldown"
    # everywhere else, and avoids growing this dict unboundedly over a long
    # live/paper session) -- see build_entry_proposal's cooldown-decrement branch.
    assert "XYZ" not in strategy._cooldown_remaining

    # The NEXT call for this ticker must fall through to real evaluation
    # (which will hit the exploding data source) -- proves the skip doesn't
    # persist past its configured window.
    with pytest.raises(AssertionError, match="cooldown should have skipped"):
        strategy.build_entry_proposal("XYZ", date(2025, 4, 30), date(2025, 5, 1))


def test_build_entry_proposal_no_cooldown_falls_through_to_real_evaluation():
    strategy = _make_v2_strategy()
    with pytest.raises(AssertionError, match="cooldown should have skipped"):
        strategy.build_entry_proposal("NEVER_TRADED", date(2025, 1, 30), date(2025, 1, 31))


# -- enter_position: stale _last_structure_choice regression (2026-08-30) ----------


def test_enter_position_does_not_misattribute_a_stale_structure_choice():
    """
    Real bug, found via decision-log audit of a full backtest run: ALL 166
    "iron_condor_could_not_size_skipped" entries in that run were false
    positives -- self._last_structure_choice wasn't cleared after being
    read, so a ticker's iron_condor choice from an EARLIER quarter stayed in
    the dict and misfired this check on a LATER, unrelated call where
    trade_id was None for a completely different reason (here: the ticker
    is in cooldown, never even reaching build_entry_proposal's structure
    choice on THIS call). Fixed via .pop() instead of .get() -- the flag
    must be consumed (or cleared) the moment it's read, so it can never
    leak into a future, unrelated evaluation of the same ticker.
    """
    strategy = _make_v2_strategy()
    # Simulate a stale flag left over from an earlier, unrelated quarter's
    # successful iron_condor evaluation.
    strategy._last_structure_choice["XYZ"] = "iron_condor"
    # This call fails for a REASON THAT HAS NOTHING TO DO WITH SIZING --
    # cooldown active, short-circuits before ever touching the data source.
    strategy._cooldown_remaining["XYZ"] = 1

    trade_id = strategy.enter_position(engine=None, ticker="XYZ", as_of_date=date(2025, 6, 2), expiration=date(2025, 6, 3), mode="paper")

    assert trade_id is None
    assert strategy.decision_log[-1]["outcome"] == "cooldown_skipped"  # NOT iron_condor_could_not_size_skipped
    assert not any(d.get("outcome") == "iron_condor_could_not_size_skipped" for d in strategy.decision_log)
    assert "XYZ" not in strategy._last_structure_choice  # the stale flag must be consumed, not left for next time


# -- cold-start exclusion zone (2026-08-30) -----------------------------------------
#
# Unlike the cooldown tests above, this check runs AFTER the base strangle
# proposal is already built (super().build_entry_proposal needs a real
# chain/spot first) -- so these use a real FakeDataSource (reused from
# tests/test_earnings_premium.py) instead of _ExplodingDataSource.


def _v2_chain_row(strike, call_put, delta, mid=5.0):
    spread = mid * 0.02
    return {
        "code": f"FAKE.{call_put}.{strike}", "strike": strike, "call_put": call_put,
        "bid": round(mid - spread, 2), "ask": round(mid + spread, 2), "mid": mid, "last": mid,
        "iv": 0.40, "delta": delta, "gamma": 0.02, "theta": -0.05, "vega": 0.1,
        "open_interest": 200, "volume": 50, "dte": 1,
    }


def _v2_atm_straddle_chain():
    """ATM (0.50-delta) legs to measure implied move, plus OTM (0.30-delta) legs for the default strangle structure."""
    rows = [
        _v2_chain_row(100.0, "CALL", 0.50),
        _v2_chain_row(100.0, "PUT", -0.50),
        _v2_chain_row(110.0, "CALL", 0.30, mid=2.0),
        _v2_chain_row(90.0, "PUT", -0.30, mid=2.0),
    ]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


class _V2FakeDataSource:
    """Minimal real (non-exploding) data source -- enough for build_entry_proposal's strangle path to actually succeed."""

    def __init__(self, spot_by_date, chain):
        self.spot_by_date = spot_by_date
        self.chain = chain

    def get_spot(self, ticker, quote_date):
        return self.spot_by_date[quote_date]

    def get_chain(self, ticker, expiration, quote_date, strikes=None):
        return self.chain


def _make_v2_strategy_with_chain(as_of: date, **kwargs) -> EarningsPremiumV2Strategy:
    ds = _V2FakeDataSource({as_of: 100.0}, _v2_atm_straddle_chain())
    return EarningsPremiumV2Strategy(ds, StubEarningsCalendarProvider({}), **kwargs)


def test_build_entry_proposal_excludes_cold_start_iv30_rv30_in_hole_zone(monkeypatch):
    monkeypatch.setattr(earnings_premium_v2_module, "compute_iv30_rv30_ratio", lambda ds, ticker, as_of: 1.2)
    as_of = date(2025, 1, 30)
    strategy = _make_v2_strategy_with_chain(as_of)  # "NEVER_TRADED" has no rating -> cold-start path

    result = strategy.build_entry_proposal("NEVER_TRADED", as_of, date(2025, 1, 31))

    assert result is None
    assert strategy.decision_log[-1]["outcome"] == "cold_start_excluded"
    assert strategy.decision_log[-1]["failed_layer"] == "cold_start_exclusion_zone"
    assert strategy.decision_log[-1]["iv30_rv30_ratio"] == 1.2
    assert strategy.decision_log[-1]["passed"] is False


@pytest.mark.parametrize("ratio", [0.5, 0.9, 1.5, 2.0, 6.0])
def test_build_entry_proposal_does_not_exclude_outside_the_hole_zone(monkeypatch, ratio):
    monkeypatch.setattr(earnings_premium_v2_module, "compute_iv30_rv30_ratio", lambda ds, ticker, as_of: ratio)
    as_of = date(2025, 1, 30)
    strategy = _make_v2_strategy_with_chain(as_of)

    strategy.build_entry_proposal("NEVER_TRADED", as_of, date(2025, 1, 31))

    # Falls through to real evaluation -- whatever it decides, it must NOT
    # be the cold-start exclusion, for any ratio OUTSIDE [LO, HI).
    assert strategy.decision_log[-1]["outcome"] != "cold_start_excluded"
    assert strategy.decision_log[-1]["iv30_rv30_ratio"] == ratio


def test_build_entry_proposal_exclusion_zone_boundaries_are_lo_inclusive_hi_exclusive(monkeypatch):
    as_of = date(2025, 1, 30)
    # LO (1.0) itself IS excluded (inclusive lower bound).
    monkeypatch.setattr(earnings_premium_v2_module, "compute_iv30_rv30_ratio", lambda ds, ticker, a: config.EARNINGS_V2_COLD_START_EXCLUDE_ZONE_LO)
    strategy = _make_v2_strategy_with_chain(as_of)
    assert strategy.build_entry_proposal("NEVER_TRADED", as_of, date(2025, 1, 31)) is None
    assert strategy.decision_log[-1]["outcome"] == "cold_start_excluded"

    # HI (1.5) itself is NOT excluded (exclusive upper bound) -- falls through.
    monkeypatch.setattr(earnings_premium_v2_module, "compute_iv30_rv30_ratio", lambda ds, ticker, a: config.EARNINGS_V2_COLD_START_EXCLUDE_ZONE_HI)
    strategy2 = _make_v2_strategy_with_chain(as_of)
    strategy2.build_entry_proposal("NEVER_TRADED", as_of, date(2025, 1, 31))
    assert strategy2.decision_log[-1]["outcome"] != "cold_start_excluded"


def test_build_entry_proposal_exclusion_zone_disabled_via_config(monkeypatch):
    monkeypatch.setattr(config, "EARNINGS_V2_COLD_START_EXCLUDE_ZONE_ENABLED", False)
    monkeypatch.setattr(earnings_premium_v2_module, "compute_iv30_rv30_ratio", lambda ds, ticker, as_of: 1.2)
    as_of = date(2025, 1, 30)
    strategy = _make_v2_strategy_with_chain(as_of)

    strategy.build_entry_proposal("NEVER_TRADED", as_of, date(2025, 1, 31))

    assert strategy.decision_log[-1]["outcome"] != "cold_start_excluded"


def test_build_entry_proposal_exclusion_zone_none_ratio_does_not_exclude(monkeypatch):
    # No cached price/IV data at all -> compute_iv30_rv30_ratio returns None
    # -- must fall through to the flat KELLY_WIN_PROB_FLOOR path, not be
    # mistaken for "inside the exclusion zone".
    monkeypatch.setattr(earnings_premium_v2_module, "compute_iv30_rv30_ratio", lambda ds, ticker, as_of: None)
    as_of = date(2025, 1, 30)
    strategy = _make_v2_strategy_with_chain(as_of)

    strategy.build_entry_proposal("NEVER_TRADED", as_of, date(2025, 1, 31))

    assert strategy.decision_log[-1]["outcome"] != "cold_start_excluded"


# -- _scan_and_enter: composite_score-driven selection (2026-08-30) ----------------
#
# Real finding, from a decision-log audit while building the analytics
# dashboard: the PARENT's _scan_and_enter (inherited unchanged by V2 until
# now) truncates a night's candidates to EARNINGS_MAX_NAMES_PER_NIGHT by
# static, pre-fetch ticker_quality win_prob BEFORE build_entry_proposal (and
# therefore composite_score, which needs that night's real chain/richness/
# liquidity) is ever computed -- so composite_score never actually influenced
# which trades got taken. Live-verified this bound on 56% of backtest nights.
# See MEMORY earnings_premium_v2_composite_score_no_gating.md for the full
# finding, and build_entry_proposal's `dry_run` docstring for the fix's
# double-evaluation-safety argument these tests verify directly.


class _FakeEngineMinimal:
    """Only what _scan_and_enter's OWN body reads -- enter_position itself
    is monkeypatched to a recorder in these tests, so its much deeper engine
    interface (fill_leg, portfolio_open_bpr, bpr_by_ticker, ...) is never
    exercised here. See test_..._does_not_double_log_a_selected_candidate
    below for the one test that DOES exercise a real (dry_run=False)
    build_entry_proposal call end to end, without needing a full engine."""

    def __init__(self, net_liq=1_000_000.0):
        self.net_liq = net_liq
        self.open_positions = {}


def _make_v2_scan_strategy(calendar: dict[date, list[str]], **kwargs) -> EarningsPremiumV2Strategy:
    as_of = next(iter(calendar))
    ds = _V2FakeDataSource({as_of: 100.0}, _v2_atm_straddle_chain())
    return EarningsPremiumV2Strategy(ds, StubEarningsCalendarProvider(calendar), **kwargs)


def test_scan_and_enter_selects_by_composite_score_not_raw_win_prob(monkeypatch):
    """
    The core fix, isolated: TICKA has the HIGHER raw win_prob (would win
    under the parent's old pre-fetch sort) but a monkeypatched composite_score
    that inverts win_prob, so TICKB -- lower win_prob, higher composite_score
    -- must be the one actually entered once capacity is cut to 1.
    """
    as_of = date(2025, 1, 30)
    monkeypatch.setattr(config, "EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED", True)  # this whole method is opt-in, default off -- see its docstring
    monkeypatch.setattr(config, "EARNINGS_MAX_NAMES_PER_NIGHT", 1)
    monkeypatch.setattr(earnings_premium_v2_module, "composite_score", lambda *, quiet_win_prob, **_: 1.0 - quiet_win_prob)
    strategy = _make_v2_scan_strategy(
        {as_of: ["TICKA", "TICKB"]},
        ticker_quality={"TICKA": 0.90, "TICKB": 0.10},
    )
    entered = []
    monkeypatch.setattr(strategy, "enter_position", lambda engine, ticker, *a, **k: entered.append(ticker) or None)

    strategy._scan_and_enter(_FakeEngineMinimal(), as_of)

    assert entered == ["TICKB"]


def test_scan_and_enter_logs_capacity_cut_for_a_passed_but_unselected_candidate(monkeypatch):
    as_of = date(2025, 1, 30)
    monkeypatch.setattr(config, "EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED", True)  # this whole method is opt-in, default off -- see its docstring
    monkeypatch.setattr(config, "EARNINGS_MAX_NAMES_PER_NIGHT", 1)
    monkeypatch.setattr(earnings_premium_v2_module, "composite_score", lambda *, quiet_win_prob, **_: 1.0 - quiet_win_prob)
    strategy = _make_v2_scan_strategy(
        {as_of: ["TICKA", "TICKB"]},
        ticker_quality={"TICKA": 0.90, "TICKB": 0.10},
    )
    monkeypatch.setattr(strategy, "enter_position", lambda engine, ticker, *a, **k: None)

    strategy._scan_and_enter(_FakeEngineMinimal(), as_of)

    tick_a_entries = [d for d in strategy.decision_log if d.get("ticker") == "TICKA"]
    assert len(tick_a_entries) == 1  # not zero (silently dropped), not two (double-logged)
    assert tick_a_entries[0]["outcome"] == "passed_veto_capacity_cut"
    assert tick_a_entries[0]["passed"] is True
    # This candidate's probe-stashed entry must not linger for a future call.
    assert "TICKA" not in strategy._last_probe_log_entry


def test_scan_and_enter_cooldown_ticker_never_reaches_ranking_or_enter_position(monkeypatch):
    as_of = date(2025, 1, 30)
    monkeypatch.setattr(config, "EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED", True)  # this whole method is opt-in, default off -- see its docstring
    strategy = _make_v2_scan_strategy({as_of: ["TICKA", "TICKB"]})
    strategy._cooldown_remaining["TICKA"] = 1
    entered = []
    monkeypatch.setattr(strategy, "enter_position", lambda engine, ticker, *a, **k: entered.append(ticker) or None)

    strategy._scan_and_enter(_FakeEngineMinimal(), as_of)

    assert "TICKA" not in entered
    tick_a_entries = [d for d in strategy.decision_log if d.get("ticker") == "TICKA"]
    assert len(tick_a_entries) == 1
    assert tick_a_entries[0]["outcome"] == "cooldown_skipped"


def test_scan_and_enter_defaults_to_the_parent_win_prob_pre_filter(monkeypatch):
    """
    CORRECTNESS REGRESSION (2026-08-30): config.EARNINGS_V2_COMPOSITE_SCORE_
    GATING_ENABLED must default to False, and with it False, _scan_and_enter
    must be a pure pass-through to the PARENT's original static-win_prob
    pre-filter -- NOT the composite-score-ranked logic above. This is the
    exact bug found and fixed same-day: the composite-score override had
    been left unconditionally active for several hours after being tested
    and found to underperform, silently changing what "current live config"
    actually meant. Verifies by proving TICKA (the HIGHER raw win_prob
    ticker, which composite_score-gating would have REJECTED in this exact
    setup -- see the sibling test above) is the one that gets entered when
    the flag is at its real default.
    """
    assert config.EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED is False, "must default OFF"
    as_of = date(2025, 1, 30)
    monkeypatch.setattr(config, "EARNINGS_MAX_NAMES_PER_NIGHT", 1)
    monkeypatch.setattr(earnings_premium_v2_module, "composite_score", lambda *, quiet_win_prob, **_: 1.0 - quiet_win_prob)
    strategy = _make_v2_scan_strategy(
        {as_of: ["TICKA", "TICKB"]},
        ticker_quality={"TICKA": 0.90, "TICKB": 0.10},
    )
    entered = []
    monkeypatch.setattr(strategy, "enter_position", lambda engine, ticker, *a, **k: entered.append(ticker) or None)

    strategy._scan_and_enter(_FakeEngineMinimal(), as_of)

    assert entered == ["TICKA"]  # the parent's win_prob pre-filter picks the higher win_prob ticker, ignoring composite_score entirely


def test_build_entry_proposal_probe_then_commit_does_not_double_log_or_double_decrement():
    """
    Directly exercises what _scan_and_enter + enter_position actually do to
    a SELECTED candidate: one dry_run=True probe call, followed by one real
    (dry_run=False) call for the same ticker/date -- exactly what happens
    when a candidate wins one of tonight's slots. Must produce exactly ONE
    decision-log entry with the trade outcome, and must not touch cooldown
    state twice (irrelevant here since remaining=0, but asserted for
    documentation of the invariant build_entry_proposal's dry_run docstring
    claims).
    """
    as_of = date(2025, 1, 30)
    expiration = date(2025, 1, 31)
    strategy = _make_v2_strategy_with_chain(as_of)  # "NEVER_TRADED" -- cold-start, no rating

    probe_result = strategy.build_entry_proposal("NEVER_TRADED", as_of, expiration, dry_run=True)
    assert probe_result is not None
    assert "NEVER_TRADED" in strategy._last_probe_log_entry
    assert not any(d.get("ticker") == "NEVER_TRADED" for d in strategy.decision_log)  # nothing appended yet

    real_result = strategy.build_entry_proposal("NEVER_TRADED", as_of, expiration, dry_run=False)
    assert real_result is not None

    traded_entries = [d for d in strategy.decision_log if d.get("ticker") == "NEVER_TRADED" and str(d.get("outcome", "")).startswith("traded_")]
    assert len(traded_entries) == 1
    assert "NEVER_TRADED" not in strategy._cooldown_remaining  # never touched (remaining was 0 throughout)
