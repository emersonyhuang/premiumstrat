"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import json
from datetime import date, timedelta

import pandas as pd
import pytest

import config
from backtest.engine import BacktestEngine
from gateway.chain_parser import CHAIN_COLUMNS
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import (
    EarningsPremiumStrategy,
    StubEarningsCalendarProvider,
    _nearest_strike_mid,
    _wilson_lower_bound,
    check_iv_crush_exit,
    check_time_stop,
    compute_iv_richness_boost,
    decide_exit,
    decompose_event_iv,
    implied_move_pct,
    is_breach,
    load_ticker_iv_richness_baseline,
    load_ticker_quality_win_probs,
    sanity_check_implied_move,
    should_hold_for_crush,
)


@pytest.fixture
def logger(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "trades.sqlite3")
    yield tl
    tl.close()


# -- pure decision functions ------------------------------------------------------


def test_implied_move_pct_basic():
    assert implied_move_pct(straddle_mid=10.0, underlying_price=100.0) == pytest.approx(0.10)


def test_implied_move_pct_zero_price_is_nan():
    import math

    assert math.isnan(implied_move_pct(10.0, 0.0))


def test_sanity_check_implied_move_passes_without_history():
    assert sanity_check_implied_move(0.02, []) is True


def test_sanity_check_implied_move_rejects_collapsed_implied_move():
    # implied move is far below the historical average -> looks stale/mispriced
    assert sanity_check_implied_move(0.01, [0.08, 0.09, 0.07], min_ratio=0.5) is False


def test_sanity_check_implied_move_passes_reasonable_implied_move():
    assert sanity_check_implied_move(0.07, [0.08, 0.09, 0.07], min_ratio=0.5) is True


def test_is_breach_true_when_realized_exceeds_implied():
    assert is_breach(realized_move_pct=0.12, implied_move_pct_=0.08, breach_multiplier=1.0) is True


def test_is_breach_false_when_realized_within_implied():
    assert is_breach(realized_move_pct=0.05, implied_move_pct_=0.08, breach_multiplier=1.0) is False


def test_should_hold_for_crush_true_within_threshold():
    assert should_hold_for_crush(realized_move_pct=0.08, implied_move_pct_=0.08, crush_wait_threshold=1.1) is True


def test_should_hold_for_crush_false_beyond_threshold():
    assert should_hold_for_crush(realized_move_pct=0.10, implied_move_pct_=0.08, crush_wait_threshold=1.1) is False


def test_check_iv_crush_exit_true_when_crushed_to_baseline():
    assert check_iv_crush_exit(current_iv=0.32, baseline_iv=0.30, pct=0.10) is True


def test_check_iv_crush_exit_false_when_still_elevated():
    assert check_iv_crush_exit(current_iv=0.50, baseline_iv=0.30, pct=0.10) is False


def test_decompose_event_iv_no_elevation_returns_baseline_daily_move():
    # event_iv == baseline_iv -- no detected elevation, should floor at baseline's own daily move
    result = decompose_event_iv(baseline_iv=0.30, event_iv=0.30, composite_window_trading_days=21)
    assert result == pytest.approx((0.30**2 / 252.0) ** 0.5)


def test_decompose_event_iv_elevated_event_returns_larger_move_than_baseline():
    baseline_only = decompose_event_iv(baseline_iv=0.30, event_iv=0.30, composite_window_trading_days=21)
    elevated = decompose_event_iv(baseline_iv=0.30, event_iv=0.40, composite_window_trading_days=21)
    assert elevated > baseline_only


def test_decompose_event_iv_lower_event_than_baseline_floors_at_baseline():
    result = decompose_event_iv(baseline_iv=0.30, event_iv=0.20, composite_window_trading_days=21)
    assert result == pytest.approx((0.30**2 / 252.0) ** 0.5)


def test_decompose_event_iv_invalid_inputs_return_nan():
    assert decompose_event_iv(baseline_iv=0.0, event_iv=0.30) != decompose_event_iv(baseline_iv=0.0, event_iv=0.30)  # nan != nan
    assert decompose_event_iv(baseline_iv=0.30, event_iv=0.0) != decompose_event_iv(baseline_iv=0.30, event_iv=0.0)


def test_wilson_lower_bound_single_event_perfect_record_is_heavily_discounted():
    # n=1, 0 blowouts: a naive 1.0 - 0.0 = 1.0 "100% win rate" is not
    # trustworthy from a single observation -- must land well below 1.0
    bound = _wilson_lower_bound(successes=1, n=1)
    assert bound < 0.5


def test_wilson_lower_bound_increases_with_more_confirming_evidence():
    small_n = _wilson_lower_bound(successes=6, n=6)
    large_n = _wilson_lower_bound(successes=50, n=50)
    assert large_n > small_n
    assert large_n > 0.85  # a genuinely large perfect sample should approach confidence


def test_wilson_lower_bound_zero_events_returns_zero():
    assert _wilson_lower_bound(successes=0, n=0) == 0.0


def test_load_ticker_quality_win_probs_shrinks_small_sample_perfect_record(tmp_path):
    # This is the exact scenario that produced a +$42M/18mo runaway backtest
    # before the Wilson-bound fix (live-verified 2026-07-28): a 1-event,
    # 0-blowout ticker must NOT get clipped straight to KELLY_WIN_PROB_CEIL.
    # min_events=1 explicitly disables the (separate, newer) min-events gate
    # below, so this test isolates Wilson-bound shrinkage specifically.
    # Post-2026-07-29 redesign: the lower clip is now EARNINGS_WIN_PROB_
    # ABSOLUTE_FLOOR (0.05, a numerical safety rail), not KELLY_WIN_PROB_FLOOR
    # (0.50, which used to disguise "thin but real" as "no data at all") --
    # so STM's raw Wilson bound (~0.21) passes through un-clipped.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nSTM,1,0.75,0.5,0.0,0.5\n")
    result = load_ticker_quality_win_probs(str(csv_path), min_events=1)
    assert result["STM"] < config.KELLY_WIN_PROB_FLOOR
    assert result["STM"] == pytest.approx(_wilson_lower_bound(1, 1))


def test_load_ticker_quality_win_probs_bad_record_is_not_clipped_to_unrated_floor(tmp_path):
    # The core of the 2026-07-29 redesign: a RATED ticker with a genuinely
    # poor record must size differently (lower) than a genuinely UNRATED
    # ticker (which defaults to KELLY_WIN_PROB_FLOOR=0.50 in enter_position)
    # -- "bad information" and "no information" are different situations.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nBAD,10,2.0,2.0,0.8,3.0\n")
    result = load_ticker_quality_win_probs(str(csv_path))
    assert result["BAD"] < config.KELLY_WIN_PROB_FLOOR


def test_load_ticker_quality_win_probs_absolute_floor_prevents_pathological_values(tmp_path):
    # Even a catastrophic record (100% blowout rate) must not compute a
    # literal 0 or negative win_prob -- EARNINGS_WIN_PROB_ABSOLUTE_FLOOR is a
    # numerical safety rail on the low end, independent of the "no clipping
    # up to 0.50" behavior above.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nWORST,10,5.0,5.0,1.0,8.0\n")
    result = load_ticker_quality_win_probs(str(csv_path))
    assert result["WORST"] == pytest.approx(config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR)


def test_load_ticker_quality_win_probs_larger_sample_gets_higher_confidence(tmp_path):
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nBIG,50,0.75,0.5,0.0,0.5\n")
    result = load_ticker_quality_win_probs(str(csv_path))
    assert result["BIG"] > config.KELLY_WIN_PROB_FLOOR


def test_load_ticker_quality_win_probs_excludes_tickers_below_min_events_default(tmp_path):
    # Live-verified 2026-07-29: TLRY (6 events, 0 blowouts) and DOW (5
    # events, 0 blowouts) -- both still Wilson-discounted, not raw 100% --
    # were confident enough to size aggressively and then both blew out
    # out-of-sample, accounting for the ENTIRE net loss of a real OOS
    # backtest. Below config.EARNINGS_TICKER_QUALITY_MIN_EVENTS, a ticker is
    # dropped entirely rather than trusted at its Wilson-bound win_prob,
    # regardless of how clean its small-sample record looks. Default raised
    # 6 -> 10 on 2026-07-30 once the rolling-lookback rebuild made more
    # events/ticker available for free -- see that config constant's comment.
    # recent_events set >= EARNINGS_TICKER_QUALITY_MIN_RECENT_EVENTS (2) on
    # both rows here so this test isolates the min_events boundary alone.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,mean_ratio,median_ratio,blowout_rate,worst_ratio\n"
        "THIN,9,3,0.75,0.5,0.0,0.5\n"
        "ENOUGH,10,3,0.75,0.5,0.0,0.5\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    assert "THIN" not in result
    assert "ENOUGH" in result


def test_load_ticker_quality_win_probs_excludes_tickers_below_min_recent_events(tmp_path):
    # The companion gate to min_events -- a ticker can clear the total-events
    # bar entirely off stale history with nothing recent; that must still be
    # excluded, not treated the same as a genuinely freshly-active ticker.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,mean_ratio,median_ratio,blowout_rate,worst_ratio\n"
        "STALE,15,1,0.75,0.5,0.0,0.5\n"
        "FRESH,15,2,0.75,0.5,0.0,0.5\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    assert "STALE" not in result
    assert "FRESH" in result


def test_load_ticker_quality_win_probs_skips_recency_check_for_old_csv_format(tmp_path):
    # Older summary CSVs (pre-2026-07-30) have no recent_events column at
    # all -- that must not be silently treated as "zero recent events".
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nOLD,15,0.5,0.5,0.0,0.5\n")
    result = load_ticker_quality_win_probs(str(csv_path))
    assert "OLD" in result


def test_load_ticker_quality_win_probs_uses_weighted_columns_when_present(tmp_path):
    # The AAP case (live-verified 2026-07-30): flat blowout_rate says "great"
    # (5%), but weighted_blowout_rate (recent events weighted heavier)
    # correctly says "much worse" (40%) -- the weighted column must be what
    # actually drives win_prob, not the flat one, whenever both are present.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,effective_n,mean_ratio,median_ratio,blowout_rate,weighted_blowout_rate,worst_ratio\n"
        "AAPLIKE,18,4,8.0,0.75,0.5,0.05,0.40,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    flat_win_prob = _wilson_lower_bound(int(round((1 - 0.05) * 18)), 18)
    weighted_win_prob = _wilson_lower_bound((1 - 0.40) * 8.0, 8.0)
    assert result["AAPLIKE"] == pytest.approx(weighted_win_prob)
    assert result["AAPLIKE"] < flat_win_prob  # the whole point -- weighted correctly rates it worse


def test_load_ticker_quality_win_probs_falls_back_to_flat_columns_without_weighted_ones(tmp_path):
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,mean_ratio,median_ratio,blowout_rate,worst_ratio\n"
        "NOWEIGHT,18,4,0.75,0.5,0.05,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    expected = _wilson_lower_bound((1 - 0.05) * 18, 18)
    assert result["NOWEIGHT"] == pytest.approx(expected)


def test_load_ticker_quality_win_probs_recent_window_fully_discounts_when_severely_worse(tmp_path):
    # Replaces the old flat min()-cap test (2026-07-30) with the graded
    # z-score blend (2026-08-05) -- see config.EARNINGS_DETERIORATION_Z_LO/
    # _HI's docstring for the full live-verified investigation. A recent
    # window that is SEVERELY and confidently worse than the full-lookback
    # estimate (z well above EARNINGS_DETERIORATION_Z_HI) should still fully
    # discount to the recent-window-only estimate, same end behavior as the
    # old hard cap for a genuinely bad case (mirrors TER/BKNG/ADBE, which
    # live-verified 2026-08-05 at z=1.6-2.0 on the real summary CSV).
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,effective_n,mean_ratio,median_ratio,blowout_rate,"
        "weighted_blowout_rate,recent_blowout_rate,worst_ratio\n"
        "TERLIKE,18,4,10.0,0.75,0.5,0.111,0.10,1.0,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    full_estimate = _wilson_lower_bound((1 - 0.10) * 10.0, 10.0)
    recent_estimate = _wilson_lower_bound(0.0, 4)
    assert recent_estimate < full_estimate  # sanity check on the fixture itself
    # clipped up to config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR (0.05), same as load_ticker_quality_win_probs' final step
    assert result["TERLIKE"] == pytest.approx(max(recent_estimate, 0.05), abs=1e-6)


def test_load_ticker_quality_win_probs_recent_window_ignores_mild_gap_below_noise_floor(tmp_path):
    # The direct fix for the bug the old hard min() had: a MILD recent/long-
    # run gap (z below EARNINGS_DETERIORATION_Z_LO) is statistically
    # indistinguishable from noise given the sample sizes involved, and must
    # NOT discount the ticker at all -- live-verified 2026-08-05, this
    # fixture's numbers mirror AAP's real z~0.44 on the production summary
    # CSV, which the old flat min() capped down hard despite there being no
    # statistically real evidence of deterioration at that sample size.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,effective_n,mean_ratio,median_ratio,blowout_rate,"
        "weighted_blowout_rate,recent_blowout_rate,worst_ratio\n"
        "AAPLIKE,18,4,10.0,0.75,0.5,0.111,0.15,0.25,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    full_estimate = _wilson_lower_bound((1 - 0.15) * 10.0, 10.0)
    recent_estimate = _wilson_lower_bound((1 - 0.25) * 4, 4)
    assert recent_estimate < full_estimate  # sanity check: recent DOES look worse in raw terms...
    assert result["AAPLIKE"] == pytest.approx(full_estimate)  # ...but not confidently enough to matter


def test_load_ticker_quality_win_probs_recent_window_partially_discounts_between_thresholds(tmp_path):
    # A z strictly between EARNINGS_DETERIORATION_Z_LO and _HI should blend
    # proportionally, not snap to either endpoint -- the whole point of
    # replacing a hard cliff with a graded discount.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,effective_n,mean_ratio,median_ratio,blowout_rate,"
        "weighted_blowout_rate,recent_blowout_rate,worst_ratio\n"
        "MIDLIKE,20,5,12.0,0.75,0.5,0.111,0.15,0.40,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    full_estimate = _wilson_lower_bound((1 - 0.15) * 12.0, 12.0)
    recent_estimate = _wilson_lower_bound((1 - 0.40) * 5, 5)
    import math as _math
    p_pool = (0.40 * 5 + 0.15 * 12.0) / (5 + 12.0)
    se = _math.sqrt(p_pool * (1 - p_pool) * (1 / 5 + 1 / 12.0))
    z = (0.40 - 0.15) / se
    z_lo, z_hi = 0.5, 1.75
    blend = min(max((z - z_lo) / (z_hi - z_lo), 0.0), 1.0)
    expected = full_estimate - blend * (full_estimate - recent_estimate)
    assert 0.0 < blend < 1.0  # sanity check on the fixture: lands strictly between thresholds
    assert result["MIDLIKE"] == pytest.approx(expected, abs=1e-6)


def test_load_ticker_quality_win_probs_recent_window_cap_does_not_bind_when_better(tmp_path):
    # The cap is a MIN, not an override -- a ticker whose recent window looks
    # BETTER than its full-lookback estimate should keep the (lower) full
    # estimate, not get an unearned boost from a small, lucky recent sample.
    # A larger recent_events (12, perfect record) against a meaningfully
    # worse full-lookback (30% weighted blowout rate) so the recent estimate
    # is confidently the higher of the two -- Wilson's own small-sample
    # shrinkage means a tiny "perfect" recent sample can't be assumed to
    # beat a larger, moderately-good full-lookback one (see the sibling test
    # above, which hit exactly that trap with recent_events=4).
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,recent_events,effective_n,mean_ratio,median_ratio,blowout_rate,"
        "weighted_blowout_rate,recent_blowout_rate,worst_ratio\n"
        "GOODLIKE,25,12,15.0,0.75,0.5,0.111,0.30,0.0,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    full_estimate = _wilson_lower_bound((1 - 0.30) * 15.0, 15.0)
    recent_estimate = _wilson_lower_bound(12, 12)
    assert full_estimate < recent_estimate  # sanity check on the fixture itself
    assert result["GOODLIKE"] == pytest.approx(full_estimate)


def test_load_ticker_quality_win_probs_severity_haircut_ignores_mild_worst_ratio(tmp_path):
    # config.EARNINGS_SEVERITY_RATIO_LO/_HI (added 2026-08-05): the frequency
    # z-score alone let AAP back into a real strict-pool backtest (its
    # blowout FREQUENCY isn't statistically unusual), and AAP then produced
    # -$29,443 over 6 trades -- its real risk was severity (worst_ratio 3.72),
    # not frequency. A ticker whose worst-ever blowout stayed mild (below
    # EARNINGS_SEVERITY_RATIO_LO) must NOT be haircut at all -- mirrors the
    # rest of that same real pool (FUBO/AGNC/SBUX/CHWY/KO/B/CCL, worst_ratio
    # 1.5-2.6), which were net-neutral-to-positive and must stay untouched.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nMILD,18,0.75,0.5,0.05,1.5\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    expected = _wilson_lower_bound((1 - 0.05) * 18, 18)  # no severity haircut applied
    assert result["MILD"] == pytest.approx(expected)


def test_load_ticker_quality_win_probs_severity_haircut_applies_at_extreme_worst_ratio(tmp_path):
    # A worst_ratio at/above EARNINGS_SEVERITY_RATIO_HI gets the FULL
    # haircut (EARNINGS_SEVERITY_MAX_HAIRCUT) -- mirrors AAP's real 3.72x
    # worst historical blowout, the standout outlier in the real pool above.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nSEVERE,18,0.75,0.5,0.05,5.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    unhaircut = _wilson_lower_bound((1 - 0.05) * 18, 18)
    expected = unhaircut * (1.0 - config.EARNINGS_SEVERITY_MAX_HAIRCUT)
    assert result["SEVERE"] == pytest.approx(expected)
    assert result["SEVERE"] < unhaircut


def test_load_ticker_quality_win_probs_severity_haircut_blends_between_thresholds(tmp_path):
    # worst_ratio strictly between LO and HI should partially haircut, not
    # snap to either endpoint -- same "no hard cliffs" design as the
    # frequency z-score blend.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nMIDSEV,18,0.75,0.5,0.05,3.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    unhaircut = _wilson_lower_bound((1 - 0.05) * 18, 18)
    lo, hi = config.EARNINGS_SEVERITY_RATIO_LO, config.EARNINGS_SEVERITY_RATIO_HI
    severity_blend = (3.0 - lo) / (hi - lo)
    assert 0.0 < severity_blend < 1.0  # sanity check on the fixture
    expected = unhaircut * (1.0 - config.EARNINGS_SEVERITY_MAX_HAIRCUT * severity_blend)
    assert result["MIDSEV"] == pytest.approx(expected)


def test_load_ticker_quality_win_probs_edge_boost_no_boost_at_or_above_threshold(tmp_path):
    # config.EARNINGS_EDGE_RATIO_LO/_HI/_MAX_BOOST (added 2026-08-06, in
    # response to a user-proposed quant screener spec's mean_ratio<=0.75
    # entry rule): a ticker whose average edge is AT the "no boost" reference
    # point (mean_ratio==0.75) or weaker must get no boost at all.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nWEAKEDGE,18,0.75,0.5,0.05,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    expected = _wilson_lower_bound((1 - 0.05) * 18, 18)  # no edge boost, no severity haircut (worst_ratio below LO)
    assert result["WEAKEDGE"] == pytest.approx(expected)


def test_load_ticker_quality_win_probs_edge_boost_full_boost_at_or_below_threshold(tmp_path):
    # A ticker whose average edge is AT/BELOW EARNINGS_EDGE_RATIO_HI (a
    # strong, reliable average edge -- mirrors SBUX's real mean_ratio~0.27,
    # this strategy's best performer) gets the full additive boost.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nSTRONGEDGE,18,0.20,0.5,0.05,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    unboosted = _wilson_lower_bound((1 - 0.05) * 18, 18)
    expected = unboosted + config.EARNINGS_EDGE_MAX_BOOST
    assert result["STRONGEDGE"] == pytest.approx(expected)
    assert result["STRONGEDGE"] > unboosted


def test_load_ticker_quality_win_probs_edge_boost_blends_between_thresholds(tmp_path):
    # mean_ratio strictly between HI and LO should partially boost, not snap
    # to either endpoint -- same "no hard cliffs" design as the severity
    # haircut and frequency z-score blend.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nMIDEDGE,18,0.50,0.5,0.05,1.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    unboosted = _wilson_lower_bound((1 - 0.05) * 18, 18)
    lo, hi = config.EARNINGS_EDGE_RATIO_LO, config.EARNINGS_EDGE_RATIO_HI
    edge_blend = (lo - 0.50) / (lo - hi)
    assert 0.0 < edge_blend < 1.0  # sanity check on the fixture
    expected = unboosted + config.EARNINGS_EDGE_MAX_BOOST * edge_blend
    assert result["MIDEDGE"] == pytest.approx(expected)


def test_load_ticker_quality_win_probs_edge_boost_and_severity_haircut_are_independent(tmp_path):
    # A ticker can have a strong average edge (deserves the edge boost) AND
    # a severe worst-case blowout (deserves the severity haircut) at the same
    # time -- both signals must apply together, neither overriding the other.
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nMIXED,18,0.20,0.5,0.05,5.0\n"
    )
    result = load_ticker_quality_win_probs(str(csv_path))
    base = _wilson_lower_bound((1 - 0.05) * 18, 18)
    after_severity = base * (1.0 - config.EARNINGS_SEVERITY_MAX_HAIRCUT)  # worst_ratio=5.0 >= HI -> full haircut
    expected = after_severity + config.EARNINGS_EDGE_MAX_BOOST  # mean_ratio=0.20 <= HI -> full boost, applied AFTER severity
    assert result["MIXED"] == pytest.approx(expected)


def test_load_ticker_quality_win_probs_min_events_is_overridable(tmp_path):
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nTHIN,5,0.75,0.5,0.0,0.5\n")
    result = load_ticker_quality_win_probs(str(csv_path), min_events=3)
    assert "THIN" in result


def test_load_ticker_iv_richness_baseline_reads_mean_and_std(tmp_path):
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio,mean_implied_move_pct,std_implied_move_pct\n"
        "XYZ,18,0.5,0.5,0.05,1.0,0.04,0.01\n"
    )
    result = load_ticker_iv_richness_baseline(str(csv_path))
    assert result["XYZ"] == pytest.approx((0.04, 0.01))


def test_load_ticker_iv_richness_baseline_skips_undefined_std(tmp_path):
    # A ticker with only 0-1 historical events has NaN/undefined std (pandas'
    # sample std needs >=2 points) -- must be excluded, not treated as 0
    # variance (which would make ANY deviation from the mean look infinitely
    # significant).
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text(
        "ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio,mean_implied_move_pct,std_implied_move_pct\n"
        "ONEEVENT,1,0.5,0.5,0.0,0.5,0.04,\n"
        "ZEROSTD,18,0.5,0.5,0.0,0.5,0.04,0.0\n"
    )
    result = load_ticker_iv_richness_baseline(str(csv_path))
    assert "ONEEVENT" not in result
    assert "ZEROSTD" not in result


def test_load_ticker_iv_richness_baseline_empty_for_old_csv_format(tmp_path):
    csv_path = tmp_path / "summary.csv"
    csv_path.write_text("ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio\nOLD,15,0.5,0.5,0.0,0.5\n")
    assert load_ticker_iv_richness_baseline(str(csv_path)) == {}


def test_compute_iv_richness_boost_no_boost_below_noise_floor():
    # Today's implied move only mildly above this ticker's own historical
    # mean (z < EARNINGS_IV_RICHNESS_Z_LO) -- not confidently "unusually
    # rich," no boost.
    assert compute_iv_richness_boost(today_implied_move_pct=0.045, mean_implied_move_pct=0.04, std_implied_move_pct=0.01) == 0.0


def test_compute_iv_richness_boost_full_boost_when_severely_rich():
    boost = compute_iv_richness_boost(today_implied_move_pct=0.10, mean_implied_move_pct=0.04, std_implied_move_pct=0.01)
    assert boost == pytest.approx(config.EARNINGS_IV_RICHNESS_MAX_BOOST)


def test_compute_iv_richness_boost_partial_boost_between_thresholds():
    # z = (0.055 - 0.04) / 0.01 = 1.5, strictly between Z_LO (0.5) and Z_HI (2.0)
    boost = compute_iv_richness_boost(today_implied_move_pct=0.055, mean_implied_move_pct=0.04, std_implied_move_pct=0.01)
    z_lo, z_hi = config.EARNINGS_IV_RICHNESS_Z_LO, config.EARNINGS_IV_RICHNESS_Z_HI
    expected_blend = (1.5 - z_lo) / (z_hi - z_lo)
    assert boost == pytest.approx(config.EARNINGS_IV_RICHNESS_MAX_BOOST * expected_blend)


def test_compute_iv_richness_boost_never_penalizes_cheap_iv():
    # Today's implied move well BELOW the historical mean -- not evidence of
    # anything wrong, must never produce a negative boost.
    boost = compute_iv_richness_boost(today_implied_move_pct=0.01, mean_implied_move_pct=0.04, std_implied_move_pct=0.01)
    assert boost == 0.0


def test_compute_iv_richness_boost_zero_std_is_safe_no_op():
    assert compute_iv_richness_boost(0.10, 0.04, 0.0) == 0.0


def test_check_time_stop():
    assert check_time_stop(elapsed_minutes=90, max_hold_minutes=90) is True
    assert check_time_stop(elapsed_minutes=89, max_hold_minutes=90) is False


def _strikes_chain(strikes_and_mids, call_put="CALL"):
    rows = [_chain_row(strike, call_put, 0.30, mid=mid) for strike, mid in strikes_and_mids]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


def test_nearest_strike_mid_finds_exact_match():
    chain = _strikes_chain([(95.0, 1.0), (100.0, 2.0), (105.0, 3.0)])
    assert _nearest_strike_mid(chain, "CALL", 100.0, spot=100.0) == pytest.approx(2.0)


def test_nearest_strike_mid_finds_closest_when_no_exact_match():
    # Regression case: backtest's MODELED chain regenerates a brand new strike
    # grid every day, so a prior day's exact strike essentially never
    # reappears verbatim -- live-verified 2026-07-30, this silently made the
    # premium stop-loss a no-op across an entire 1,534-trade backtest before
    # nearest-match replaced exact-match here.
    chain = _strikes_chain([(94.8, 1.0), (99.7, 2.0), (104.9, 3.0)])
    assert _nearest_strike_mid(chain, "CALL", 100.0, spot=100.0) == pytest.approx(2.0)  # 99.7 is nearest to 100.0


def test_nearest_strike_mid_returns_none_beyond_max_distance():
    chain = _strikes_chain([(50.0, 1.0)])
    assert _nearest_strike_mid(chain, "CALL", 100.0, spot=100.0, max_distance_pct=0.02) is None


def test_nearest_strike_mid_returns_none_for_empty_chain():
    empty = pd.DataFrame(columns=CHAIN_COLUMNS)
    assert _nearest_strike_mid(empty, "CALL", 100.0, spot=100.0) is None


def test_nearest_strike_mid_only_matches_requested_call_put_side():
    chain = pd.concat([_strikes_chain([(100.0, 2.0)], "CALL"), _strikes_chain([(100.0, 9.0)], "PUT")])
    assert _nearest_strike_mid(chain, "PUT", 100.0, spot=100.0) == pytest.approx(9.0)


# -- decide_exit branching (the four documented outcomes) -------------------------


def test_decide_exit_breach_takes_priority_over_everything():
    reason = decide_exit(
        realized_move_pct=0.15, implied_move_pct_=0.08, current_iv=0.10, baseline_iv=0.30, elapsed_minutes=5
    )
    assert reason == "breach_exit"


def test_decide_exit_iv_crush_when_holding_and_crushed():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.31, baseline_iv=0.30, elapsed_minutes=30
    )
    assert reason == "iv_crush_exit"


def test_decide_exit_time_stop_when_holding_and_not_crushed_but_time_elapsed():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=95
    )
    assert reason == "time_stop"


def test_decide_exit_none_when_still_within_hold_window_and_not_crushed():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=10
    )
    assert reason is None


def test_decide_exit_breach_still_beats_premium_stop():
    reason = decide_exit(
        realized_move_pct=0.15, implied_move_pct_=0.08, current_iv=0.10, baseline_iv=0.30, elapsed_minutes=5,
        premium_stop_triggered=True,
    )
    assert reason == "breach_exit"


def test_decide_exit_premium_stop_fires_without_a_breach():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=10,
        premium_stop_triggered=True,
    )
    assert reason == "stop_loss_exit"


def test_decide_exit_premium_stop_beats_time_stop():
    # The whole reason this needs explicit priority over time_stop, not a
    # fallback checked only when decide_exit would otherwise return None --
    # live-verified 2026-07-30: at once-per-day on_bar cadence, elapsed_minutes
    # already exceeds EARNINGS_MAX_HOLD_MINUTES (90) by day 1's very first
    # post-entry check (1440 vs 90), so time_stop is essentially ALWAYS true
    # whenever this function actually runs -- a stop-loss checked behind it
    # would never get a turn. elapsed_minutes=95 here mirrors the existing
    # time_stop test's own value, specifically to prove premium_stop_triggered
    # wins the race against it, not just against decide_exit returning None.
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=95,
        premium_stop_triggered=True,
    )
    assert reason == "stop_loss_exit"


def test_decide_exit_premium_stop_false_falls_through_to_time_stop_as_before():
    reason = decide_exit(
        realized_move_pct=0.05, implied_move_pct_=0.08, current_iv=0.60, baseline_iv=0.30, elapsed_minutes=95,
        premium_stop_triggered=False,
    )
    assert reason == "time_stop"


# -- strategy integration (on_bar entry + exit) -----------------------------------


def _chain_row(strike, call_put, delta, mid=5.0, oi=200, vol=50, dte=1):
    spread = mid * 0.02
    return {
        "code": f"FAKE.{call_put}.{strike}", "strike": strike, "call_put": call_put,
        "bid": round(mid - spread, 2), "ask": round(mid + spread, 2), "mid": mid, "last": mid,
        "iv": 0.40, "delta": delta, "gamma": 0.02, "theta": -0.05, "vega": 0.1,
        "open_interest": oi, "volume": vol, "dte": dte,
    }


def _atm_straddle_chain():
    """
    ATM (0.50-delta) legs for measuring the market's implied move, PLUS OTM
    (0.30-delta) legs for the default EARNINGS_STRUCTURE="strangle" to
    actually trade -- see config.EARNINGS_STRUCTURE's comment (added
    2026-07-30). Kept this fixture's name (many call sites) even though it's
    no longer straddle-only rows.
    """
    rows = [
        _chain_row(100.0, "CALL", 0.50),
        _chain_row(100.0, "PUT", -0.50),
        _chain_row(110.0, "CALL", 0.30, mid=2.0),
        _chain_row(90.0, "PUT", -0.30, mid=2.0),
    ]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


class FakeDataSource:
    def __init__(self, spot_by_date, chain, historical_iv_level=None, chain_by_date=None):
        self.spot_by_date = spot_by_date
        self.chain = chain
        self.historical_iv_level = historical_iv_level
        self.chain_by_date = chain_by_date or {}  # optional per-date override, e.g. an IV spike on exit day

    def get_spot(self, ticker, quote_date):
        return self.spot_by_date[quote_date]

    def get_chain(self, ticker, expiration, quote_date, strikes=None):
        return self.chain_by_date.get(quote_date, self.chain)

    def get_iv_series(self, ticker):
        if self.historical_iv_level is None:
            raise LookupError("no historical IV configured for this fake data source")
        dates = pd.bdate_range(end=min(self.spot_by_date) - timedelta(days=1), periods=10)
        return pd.Series(self.historical_iv_level, index=dates)


def test_scan_and_enter_opens_position_for_tonights_candidate(logger):
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    # win_prob must exceed 0.50 for this fixture's symmetric credit/loss to
    # clear size_earnings_entry's positive-EV gate -- see risk/position_sizing.py.
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)

    assert "XYZ" in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    assert len(trades) == 1
    # config.EARNINGS_STRUCTURE defaults to "strangle" (2026-07-30, matching
    # Predicting Alpha's own stated preference for OTM strangles) -- see the
    # companion straddle-mode test below for the other branch.
    assert trades.iloc[0]["structure"] == "short_strangle"
    strikes = json.loads(trades.iloc[0]["strikes"])
    assert strikes[0] != strikes[1]  # OTM legs, not ATM


def test_scan_and_enter_straddle_mode_still_available(monkeypatch, logger):
    monkeypatch.setattr(config, "EARNINGS_STRUCTURE", "straddle")
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)

    assert "XYZ" in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["structure"] == "short_straddle"
    strikes = json.loads(trades.iloc[0]["strikes"])
    assert strikes[0] == strikes[1] == 100.0


def test_scan_and_enter_respects_max_names_per_night(monkeypatch, logger):
    monkeypatch.setattr(config, "EARNINGS_MAX_NAMES_PER_NIGHT", 1)
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["AAA", "BBB"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"AAA": 0.65, "BBB": 0.65})

    strategy.on_bar(engine, day1)

    assert len(strategy.open_positions) == 1


def test_scan_and_enter_prioritizes_higher_win_prob_when_names_exceed_cap(monkeypatch, logger):
    # Live-verified 2026-08-07: StubEarningsCalendarProvider.get_earnings_tonight
    # returns candidates in whatever order the underlying calendar dict was built
    # in -- in practice ALPHABETICAL, since every calendar-building script in this
    # project sorts by (date, ticker) before writing the CSV. A flat list[:N]
    # truncation on that order meant a real 23-ticker pool's single BEST-rated
    # ticker (WEC, win_prob 0.83) got silently crowded out on a shared report
    # night by alphabetically-earlier, lower-confidence names -- nothing to do
    # with WEC being a worse trade. "ZZZ" (deliberately alphabetically LAST, but
    # the higher win_prob) must still be entered over "AAA" once the cap forces a
    # choice between them. win_prob=0.65 (not something more extreme) matches
    # the other passing tests in this file -- live-verified 2026-08-07 a much
    # higher win_prob (0.85) sizes aggressively enough on this fixture's BPR to
    # trip an unrelated portfolio-level risk cap, which would have made this
    # test fail for a reason having nothing to do with the ordering fix itself.
    monkeypatch.setattr(config, "EARNINGS_MAX_NAMES_PER_NIGHT", 1)
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["AAA", "ZZZ"]})  # AAA listed first, alphabetically earlier
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"AAA": 0.55, "ZZZ": 0.65})

    strategy.on_bar(engine, day1)

    assert "ZZZ" in strategy.open_positions  # the higher-confidence ticker wins the single slot
    assert "AAA" not in strategy.open_positions


def test_manage_exits_breach_closes_position_immediately(logger):
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    # big overnight move -> breach vs the straddle's implied move
    ds = FakeDataSource({day1: 100.0, day2: 130.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)
    assert "XYZ" in strategy.open_positions

    strategy.on_bar(engine, day2)

    assert "XYZ" not in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    closed = trades[trades["exit_ts"].notna()]
    assert closed.iloc[0]["exit_reason"] == "breach_exit"


def test_manage_exits_realized_pnl_scales_with_qty_on_a_breach(logger):
    """
    Regression test for a real, confirmed bug (live-verified 2026-07-29):
    _manage_exits computed realized_pnl as `credit_received - close_price *
    contract_multiplier`, never multiplying by qty -- so any position with
    qty > 1 (the normal case; Kelly sizing routinely produces qty > 1) had
    its exit cost understated by a factor of qty, making real losses look
    like gains. A real backtest run showed a 100% win rate across 48 trades
    including 21 breach exits before this was caught. The prior breach test
    above never asserted realized_pnl's VALUE (only exit_reason), which is
    exactly why this shipped undetected -- this test exists specifically to
    close that gap.
    """
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    # A big, unambiguous breach (100 -> 160, a real single-day move far past
    # any plausible implied move for a mid=5.0/strike=100 straddle) should be
    # a clear economic LOSS once real qty (>1) is priced correctly.
    ds = FakeDataSource({day1: 100.0, day2: 160.0}, _atm_straddle_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)
    position = strategy.open_positions["XYZ"]
    qty = position.proposal.legs[0].qty
    assert qty > 1, "fixture must size more than 1 contract for this regression test to mean anything"
    credit_received = position.proposal.credit_received
    contract_multiplier = position.proposal.contract_multiplier

    strategy.on_bar(engine, day2)

    trades = logger.get_trades(mode="backtest")
    closed = trades[trades["exit_ts"].notna()].iloc[0]
    assert closed["exit_reason"] == "breach_exit"

    # Don't hardcode the exact fill (engine.fill_leg applies slippage on top
    # of raw intrinsic) -- instead check realized_pnl is INTERNALLY
    # consistent with the journaled exit_price once qty is correctly
    # factored in, and that it's NOT consistent with the old buggy (qty-less)
    # formula, which understates the loss by a factor of qty.
    exit_price = closed["exit_price"]
    correct_pnl = credit_received - exit_price * contract_multiplier * qty
    buggy_pnl = credit_received - exit_price * contract_multiplier  # the old, wrong formula (no qty)
    assert correct_pnl < 0, "a 60% breach against a handful of dollars of credit must be a real loss"
    assert closed["realized_pnl"] == pytest.approx(correct_pnl)
    assert closed["realized_pnl"] != pytest.approx(buggy_pnl)


def test_manage_exits_holds_position_when_within_move_and_not_crushed(monkeypatch, logger):
    # The spec's IV-crush/time-stop rules are written for intraday polling
    # (default max hold: 90 minutes); on_bar only advances once per calendar
    # day, so one day already exceeds that under default config. Widen the
    # time-stop for this test so the "still holding" branch is reachable at
    # daily granularity — see the module docstring's documented limitation.
    monkeypatch.setattr(config, "EARNINGS_MAX_HOLD_MINUTES", 4 * 24 * 60)
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    # tiny move, and historical (pre-event) IV well below the chain's current
    # event-elevated IV -> not yet crushed back down -> should keep holding
    ds = FakeDataSource({day1: 100.0, day2: 100.5}, _atm_straddle_chain(), historical_iv_level=0.25)
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)
    strategy.on_bar(engine, day2)

    assert "XYZ" in strategy.open_positions


def test_manage_exits_premium_stop_loss_fires_without_a_breach(logger):
    """
    The new mark-to-market premium stop (added 2026-07-30, alongside OTM
    strangle support): a pure IV/vega spike on the TRADED (OTM) strikes can
    balloon cost-to-close well past EARNINGS_STOP_LOSS_MULTIPLE_OF_CREDIT even
    when the underlying's move stays small enough that is_breach never fires
    and IV crush never triggers either -- exactly the gap a strangle's
    move-based-only exit logic used to have no way to see.

    Deliberately does NOT widen EARNINGS_MAX_HOLD_MINUTES (unlike the "holds"
    test above) -- at the real default (90 minutes), a full day elapsed
    (1440 minutes) would make check_time_stop true regardless. This proves
    premium_stop_triggered's priority ahead of time_stop in decide_exit
    actually holds under realistic settings, not just a contrived one.
    """
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    entry_chain = _atm_straddle_chain()  # OTM legs (110/90) priced at mid=2.0 each
    spiked_chain = pd.DataFrame(
        [
            _chain_row(100.0, "CALL", 0.50),  # ATM iv/mid unchanged -> no false iv_crush_exit
            _chain_row(100.0, "PUT", -0.50),
            _chain_row(110.0, "CALL", 0.30, mid=5.0),  # OTM legs' premium spiked (vega, not move)
            _chain_row(90.0, "PUT", -0.30, mid=5.0),
        ],
        columns=CHAIN_COLUMNS,
    )
    ds = FakeDataSource(
        {day1: 100.0, day2: 102.0},  # tiny move -- well inside the ATM-implied-move breach threshold
        entry_chain,
        historical_iv_level=0.25,  # below entry/current iv=0.40 -- not "crushed", same as the holds-test above
        chain_by_date={day2: spiked_chain},
    )
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)
    strategy.on_bar(engine, day2)

    assert "XYZ" not in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    closed = trades[trades["exit_ts"].notna()]
    assert closed.iloc[0]["exit_reason"] == "stop_loss_exit"
    assert closed.iloc[0]["realized_pnl"] < 0


# -- iron_condor structure (added: defined-risk variant, mirrors etf_premium.py) --


def _iron_condor_chain():
    """
    _atm_straddle_chain()'s rows PLUS 0.05-delta protective wing strikes
    (120C/80P) an iron_condor entry needs on top of the 0.30-delta short
    strangle (110C/90P) -- see config.VRP_SIZING_WING_DELTA.
    """
    rows = [
        _chain_row(100.0, "CALL", 0.50),
        _chain_row(100.0, "PUT", -0.50),
        _chain_row(110.0, "CALL", 0.30, mid=2.0),
        _chain_row(90.0, "PUT", -0.30, mid=2.0),
        _chain_row(120.0, "CALL", 0.05, mid=0.5),
        _chain_row(80.0, "PUT", -0.05, mid=0.5),
    ]
    return pd.DataFrame(rows, columns=CHAIN_COLUMNS)


def test_scan_and_enter_iron_condor_mode_appends_wing_legs(monkeypatch, logger):
    monkeypatch.setattr(config, "EARNINGS_STRUCTURE", "iron_condor")
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _iron_condor_chain())
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)

    assert "XYZ" in strategy.open_positions
    position = strategy.open_positions["XYZ"]
    assert position.proposal.structure == "iron_condor"
    legs = position.proposal.legs
    assert len(legs) == 4
    short_call = next(leg for leg in legs if leg.call_put == "CALL" and leg.side == "SHORT")
    short_put = next(leg for leg in legs if leg.call_put == "PUT" and leg.side == "SHORT")
    long_call = next(leg for leg in legs if leg.call_put == "CALL" and leg.side == "LONG")
    long_put = next(leg for leg in legs if leg.call_put == "PUT" and leg.side == "LONG")
    assert (short_call.strike, short_put.strike) == (110.0, 90.0)
    assert (long_call.strike, long_put.strike) == (120.0, 80.0)
    # Net credit (short premium minus wing debit) must be strictly less than
    # what the equivalent naked strangle would have collected -- the wings
    # cost real premium, they aren't free protection.
    trades = logger.get_trades(mode="backtest")
    assert trades.iloc[0]["credit_received"] < (2.0 + 2.0) * 100 * legs[0].qty
    assert position.proposal.max_theoretical_loss is not None
    assert position.proposal.bpr == pytest.approx(position.proposal.max_theoretical_loss)


def test_scan_and_enter_iron_condor_skips_when_no_wing_strikes_found(monkeypatch, logger):
    """
    build_iron_condor_wings must never fabricate a strike -- if the chain has
    no 0.05-delta rows at all (e.g. _atm_straddle_chain(), which lacks the
    120C/80P wing rows), the entry should be skipped entirely rather than
    silently falling back to an unprotected naked position.
    """
    monkeypatch.setattr(config, "EARNINGS_STRUCTURE", "iron_condor")
    day1 = date(2025, 1, 6)
    ds = FakeDataSource({day1: 100.0}, _atm_straddle_chain())  # no wing rows
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)

    assert "XYZ" not in strategy.open_positions
    assert logger.get_trades(mode="backtest").empty


def test_manage_exits_iron_condor_breach_loss_is_capped_by_wing_width(monkeypatch, logger):
    """
    The whole point of the structure: a naked short strangle's loss on a huge
    gap is unbounded (see test_manage_exits_realized_pnl_scales_with_qty_on_a_
    breach's 100->160 move), but an iron_condor's is contractually capped at
    the wing width net of credit -- verify a comparably huge move against the
    SAME short strikes (110/90) produces a loss no worse than
    max_theoretical_loss, not a naked-strangle-sized one.
    """
    monkeypatch.setattr(config, "EARNINGS_STRUCTURE", "iron_condor")
    day1 = date(2025, 1, 6)
    day2 = day1 + timedelta(days=1)
    spot2 = 300.0
    # A realistic day2 chain, reprised for the new spot -- required since the
    # exit-pricing fix (2026-09-01) now reads the SHORT legs' mark-to-market
    # mid from the chain instead of computing bare intrinsic directly, same
    # as a real MODELED chain would be (it regenerates its whole strike grid
    # fresh every day around the current spot; this fixture, unlike that,
    # doesn't auto-reprise, so it must be supplied explicitly here -- same
    # pattern test_manage_exits_premium_stop_loss_fires_without_a_breach
    # already uses). Mid is set to bare intrinsic (no extrinsic) so this
    # test's arithmetic below is unchanged from before the fix.
    day2_chain = pd.DataFrame(
        [
            _chain_row(300.0, "CALL", 0.50),
            _chain_row(300.0, "PUT", -0.50),
            _chain_row(110.0, "CALL", 0.99, mid=max(spot2 - 110.0, 0.0)),
            _chain_row(90.0, "PUT", -0.01, mid=max(90.0 - spot2, 0.0)),
            _chain_row(120.0, "CALL", 0.97, mid=max(spot2 - 120.0, 0.0)),
            _chain_row(80.0, "PUT", -0.01, mid=max(80.0 - spot2, 0.0)),
        ],
        columns=CHAIN_COLUMNS,
    )
    ds = FakeDataSource(
        {day1: 100.0, day2: spot2}, _iron_condor_chain(), chain_by_date={day2: day2_chain},
    )  # huge move, way past the 120 long wing
    engine = BacktestEngine(ds, logger, starting_net_liq=1_000_000.0)
    calendar = StubEarningsCalendarProvider({day1: ["XYZ"]})
    strategy = EarningsPremiumStrategy(ds, calendar, ticker_quality={"XYZ": 0.65})

    strategy.on_bar(engine, day1)
    position = strategy.open_positions["XYZ"]
    max_theoretical_loss = position.proposal.max_theoretical_loss
    credit_received = position.proposal.credit_received

    strategy.on_bar(engine, day2)

    assert "XYZ" not in strategy.open_positions
    trades = logger.get_trades(mode="backtest")
    closed = trades[trades["exit_ts"].notna()].iloc[0]
    assert closed["exit_reason"] == "breach_exit"
    realized_loss = -closed["realized_pnl"]
    assert realized_loss > 0, "a 200% move against 110/90 short strikes must be a real loss"

    # Exact expected value, reconstructed from the same asymmetric-slippage
    # convention risk/friday_roll.py's close_expiring_position already
    # established for an ETF iron condor: the breached SHORT leg pays real
    # buy-back slippage, but the LONG wing settles at exact intrinsic value
    # with no offsetting slippage benefit (see compute_iron_condor_max_loss's
    # docstring) -- this is WHY realized_loss can legitimately run well past
    # max_theoretical_loss's frictionless bound on a big enough move (here,
    # the short call's 190-wide intrinsic alone carries $380 of one-sided
    # slippage against only a $1,000-wide theoretical spread), not a bug.
    slip = config.BACKTEST_SLIPPAGE_PCT
    short_call_intrinsic = max(spot2 - 110.0, 0.0)
    short_put_intrinsic = max(90.0 - spot2, 0.0)
    wing_call_intrinsic = max(spot2 - 120.0, 0.0)
    wing_put_intrinsic = max(80.0 - spot2, 0.0)
    expected_close_price = (
        round(short_call_intrinsic * (1 + slip), 2)
        + round(short_put_intrinsic * (1 + slip), 2)
        - wing_call_intrinsic
        - wing_put_intrinsic
    )
    expected_pnl = credit_received - expected_close_price * 100 * 1
    assert closed["realized_pnl"] == pytest.approx(expected_pnl)

    # The qualitative property that actually matters: dramatically smaller
    # than the equivalent NAKED strangle would have lost on the same move
    # (short call intrinsic alone, with no wing to offset it, would be
    # ~$19,380 of loss against ~$400 of naked credit here -- an order of
    # magnitude worse than this structure's ~$1,090).
    naked_equivalent_loss = round(short_call_intrinsic * (1 + slip), 2) * 100 - 400.0
    assert realized_loss < naked_equivalent_loss / 10
    assert credit_received > 0
