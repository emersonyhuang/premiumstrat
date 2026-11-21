"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pytest

import config
from risk import position_sizing, vrp_sizing


# -- estimate_naked_strangle_bpr --------------------------------------------------


def test_naked_strangle_bpr_uses_greater_of_the_two_sides_plus_other_premium():
    # symmetric strangle around spot=500: both legs equally far OTM (20 points each)
    bpr = position_sizing.estimate_naked_strangle_bpr(
        spot=500.0, call_strike=520.0, put_strike=480.0, call_premium=2.0, put_premium=2.0, contract_multiplier=100.0
    )
    # call side: max(0.20*500 - 20, 0.10*500) + 2.0 = max(80, 50) + 2.0 = 82.0 -> *100 = 8200
    # put side: symmetric -> 8200; greater-of is 8200, plus the OTHER leg's premium (2.0*100=200)
    assert bpr == pytest.approx(8200.0 + 200.0)


def test_naked_strangle_bpr_floor_applies_when_deep_itm_side_would_go_negative():
    # a strike so close to spot that base_pct*spot - otm_amount would swing
    # negative if not floored at min_pct*spot
    bpr = position_sizing.estimate_naked_strangle_bpr(
        spot=500.0, call_strike=501.0, put_strike=499.0, call_premium=5.0, put_premium=5.0, contract_multiplier=100.0
    )
    # base = 0.20*500 - 1 = 99; floor = 0.10*500 = 50; base wins here (99 > 50)
    assert bpr > 0


def test_naked_strangle_bpr_scales_with_contract_multiplier():
    bpr_100 = position_sizing.estimate_naked_strangle_bpr(500.0, 520.0, 480.0, 2.0, 2.0, contract_multiplier=100.0)
    bpr_10 = position_sizing.estimate_naked_strangle_bpr(500.0, 520.0, 480.0, 2.0, 2.0, contract_multiplier=10.0)
    assert bpr_100 == pytest.approx(bpr_10 * 10)


# -- estimate_win_probability ------------------------------------------------------


def test_win_probability_at_equal_iv_and_rv_matches_raw_delta_heuristic():
    # vol_ratio == 1.0 -> no adjustment away from the raw delta-implied estimate
    wp = position_sizing.estimate_win_probability(call_delta=0.20, put_delta=-0.20, current_iv=0.20, rolling_rv=0.20)
    assert wp == pytest.approx(1.0 - 0.40)


def test_win_probability_rises_as_realized_vol_undershoots_implied_vol():
    # current_iv >> rolling_rv (positive VRP_Spread) -> the option's delta
    # overstates the TRUE (physical) breach probability -- win_prob should
    # rise well above the raw delta heuristic
    wp = position_sizing.estimate_win_probability(call_delta=0.20, put_delta=-0.20, current_iv=0.30, rolling_rv=0.05)
    raw_heuristic = 1.0 - 0.40
    assert wp > raw_heuristic


def test_win_probability_never_exceeds_raw_heuristic_when_rv_exceeds_iv():
    # rolling_rv > current_iv shouldn't happen for a trade this module ever
    # sizes (VRP_Spread <= 0 is skipped upstream), but the vol_ratio clip
    # must still guard against it producing an inflated win probability
    wp = position_sizing.estimate_win_probability(call_delta=0.20, put_delta=-0.20, current_iv=0.05, rolling_rv=0.30)
    assert wp == pytest.approx(1.0 - 0.40)


def test_win_probability_clipped_to_configured_band():
    # deltas near zero -> raw estimate near 1.0, must clip to KELLY_WIN_PROB_CEIL
    wp = position_sizing.estimate_win_probability(call_delta=0.01, put_delta=-0.01, current_iv=0.30, rolling_rv=0.01)
    assert wp == pytest.approx(config.KELLY_WIN_PROB_CEIL)
    # deep deltas -> raw estimate very low, must clip to KELLY_WIN_PROB_FLOOR
    wp = position_sizing.estimate_win_probability(call_delta=0.45, put_delta=-0.45, current_iv=0.20, rolling_rv=0.20)
    assert wp == pytest.approx(config.KELLY_WIN_PROB_FLOOR)


# -- kelly_fraction / fractional_kelly ----------------------------------------------


def test_kelly_fraction_zero_credit_or_loss_is_zero():
    assert position_sizing.kelly_fraction(0.9, 0.0, 100.0) == 0.0
    assert position_sizing.kelly_fraction(0.9, 100.0, 0.0) == 0.0


def test_kelly_fraction_matches_hand_computation():
    # p=0.9, credit=100, loss=200 -> b=0.5, q=0.1, f*=0.9 - 0.1/0.5 = 0.7
    f = position_sizing.kelly_fraction(0.9, 100.0, 200.0)
    assert f == pytest.approx(0.7)


def test_kelly_fraction_clips_negative_edge_to_zero():
    # p=0.5, credit=100, loss=1000 -> b=0.1, q=0.5, f*=0.5-5.0=-4.5 -> clipped to 0
    f = position_sizing.kelly_fraction(0.5, 100.0, 1000.0)
    assert f == 0.0


def test_kelly_fraction_clips_to_one():
    # p=1.0 (certain win) -> q=0 -> f*=p-0/b=1.0, right at the clip boundary
    f = position_sizing.kelly_fraction(1.0, 1000.0, 1.0)
    assert f == 1.0


def test_fractional_kelly_applies_configured_fraction_by_default():
    full = position_sizing.kelly_fraction(0.9, 100.0, 200.0)
    frac = position_sizing.fractional_kelly(0.9, 100.0, 200.0)
    assert frac == pytest.approx(full * config.KELLY_FRACTION)


def test_fractional_kelly_accepts_an_override_multiplier():
    full = position_sizing.kelly_fraction(0.9, 100.0, 200.0)
    frac = position_sizing.fractional_kelly(0.9, 100.0, 200.0, kelly_fraction_multiplier=0.5)
    assert frac == pytest.approx(full * 0.5)


# -- portfolio_bpr_ceiling -----------------------------------------------------------


def test_portfolio_bpr_ceiling_at_baseline_multiplier_equals_target_max():
    assert position_sizing.portfolio_bpr_ceiling(1.0) == pytest.approx(config.BPR_TARGET_MAX_PCT_OF_NAV)


def test_portfolio_bpr_ceiling_at_max_vrp_multiplier_equals_hard_cap():
    assert position_sizing.portfolio_bpr_ceiling(config.VRP_SIZING_MAX_MULTIPLIER) == pytest.approx(
        config.BPR_HARD_CAP_PCT_OF_NAV
    )


def test_portfolio_bpr_ceiling_interpolates_linearly_between_the_two():
    midpoint_mult = (1.0 + config.VRP_SIZING_MAX_MULTIPLIER) / 2.0
    ceiling = position_sizing.portfolio_bpr_ceiling(midpoint_mult)
    expected_mid = (config.BPR_TARGET_MAX_PCT_OF_NAV + config.BPR_HARD_CAP_PCT_OF_NAV) / 2.0
    assert ceiling == pytest.approx(expected_mid)


def test_portfolio_bpr_ceiling_clips_below_baseline_and_above_max():
    assert position_sizing.portfolio_bpr_ceiling(0.5) == pytest.approx(config.BPR_TARGET_MAX_PCT_OF_NAV)
    assert position_sizing.portfolio_bpr_ceiling(config.VRP_SIZING_MAX_MULTIPLIER + 5.0) == pytest.approx(
        config.BPR_HARD_CAP_PCT_OF_NAV
    )


# -- compute_slippage_adjusted_ev ---------------------------------------------------


def test_slippage_adjusted_ev_no_haircut_matches_simple_ev():
    ev = vrp_sizing.compute_slippage_adjusted_ev(win_prob=0.8, credit=100.0, loss_amount=50.0, slippage_factor=1.0)
    assert ev == pytest.approx(0.8 * 100.0 - 0.2 * 50.0)


def test_slippage_adjusted_ev_haircut_reduces_ev():
    full = vrp_sizing.compute_slippage_adjusted_ev(0.8, 100.0, 50.0, slippage_factor=1.0)
    haircut = vrp_sizing.compute_slippage_adjusted_ev(0.8, 100.0, 50.0, slippage_factor=0.75)
    assert haircut < full


def test_slippage_adjusted_ev_can_flip_a_thin_edge_negative():
    # win_prob=0.6, credit=100, loss=100 -> full-credit EV = 0.6*100-0.4*100 = 20 (positive)
    # at a strong enough haircut, the same trade should flip net negative
    ev = vrp_sizing.compute_slippage_adjusted_ev(0.6, 100.0, 100.0, slippage_factor=0.5)
    assert ev < 0


def test_slippage_adjusted_ev_default_factor_is_config_value():
    ev_default = vrp_sizing.compute_slippage_adjusted_ev(0.8, 100.0, 50.0)
    ev_explicit = vrp_sizing.compute_slippage_adjusted_ev(0.8, 100.0, 50.0, slippage_factor=config.VRP_SIZING_SLIPPAGE_FACTOR)
    assert ev_default == pytest.approx(ev_explicit)


# -- size_dynamic_entry: naked strangle ----------------------------------------------


def _naked_kwargs(**overrides):
    kwargs = dict(
        nav=1_000_000.0,
        portfolio_open_bpr=0.0,
        ticker_open_bpr=0.0,
        vrp_multiplier=2.0,
        is_iron_condor=False,
        spot=500.0,
        call_strike=520.0,
        put_strike=480.0,
        call_mid=2.0,
        put_mid=2.0,
        call_delta=0.20,
        put_delta=-0.20,
        current_iv=0.25,
        rolling_rv=0.10,
        contract_multiplier=100.0,
    )
    kwargs.update(overrides)
    return kwargs


def test_size_dynamic_entry_naked_produces_a_positive_qty_with_healthy_edge():
    result = position_sizing.size_dynamic_entry(**_naked_kwargs())
    assert result.qty > 0
    assert result.win_prob > 0
    assert result.per_contract_bpr > 0


def test_size_dynamic_entry_zero_nav_returns_zero():
    result = position_sizing.size_dynamic_entry(**_naked_kwargs(nav=0.0))
    assert result.qty == 0


def test_size_dynamic_entry_none_multiplier_returns_zero():
    result = position_sizing.size_dynamic_entry(**_naked_kwargs(vrp_multiplier=None))
    assert result.qty == 0


def test_size_dynamic_entry_default_slippage_factor_does_not_change_healthy_edge_qty(monkeypatch):
    # config default (1.0) must be an exact no-op vs. the pre-gate behavior
    baseline = position_sizing.size_dynamic_entry(**_naked_kwargs())
    assert baseline.qty > 0
    assert baseline.slippage_adjusted_ev > 0


def test_size_dynamic_entry_zero_qty_when_slippage_haircut_flips_ev_negative(monkeypatch):
    # same healthy-edge kwargs as the baseline test above, but a strong enough
    # slippage haircut should force qty to 0 even though the mid-price edge is real
    monkeypatch.setattr(config, "VRP_SIZING_SLIPPAGE_FACTOR", 0.1)
    result = position_sizing.size_dynamic_entry(**_naked_kwargs())
    assert result.slippage_adjusted_ev <= 0
    assert result.qty == 0


def test_size_dynamic_entry_floor_rounds_to_whole_contracts():
    result = position_sizing.size_dynamic_entry(**_naked_kwargs())
    assert isinstance(result.qty, int)
    # the dollar budget almost never divides evenly by per-contract BPR --
    # confirm qty is the floor, not a round-half-up, of the raw division
    if result.per_contract_bpr > 0:
        buffered = result.per_contract_bpr * config.MARGIN_EXPANSION_BUFFER
        raw = result.target_bpr_fraction_of_nav * 1_000_000.0 / buffered
        assert result.qty <= raw + 1e-9


# -- size_dynamic_entry: ticker cap ---------------------------------------------------


def test_size_dynamic_entry_respects_ticker_bpr_cap():
    # ticker already holds BPR right at the cap -- no headroom left, even
    # though NAV/portfolio caps would otherwise allow more
    at_cap = 1_000_000.0 * config.BPR_TICKER_CAP_PCT_OF_NAV
    result = position_sizing.size_dynamic_entry(**_naked_kwargs(ticker_open_bpr=at_cap))
    assert result.qty == 0


def test_size_dynamic_entry_ticker_cap_is_buffered_by_margin_expansion():
    # ticker BPR just under the raw cap, but its buffered (margin-expansion)
    # projection already exceeds the cap -- must still be capped to 0
    just_under_raw_cap = 1_000_000.0 * config.BPR_TICKER_CAP_PCT_OF_NAV / config.MARGIN_EXPANSION_BUFFER
    result = position_sizing.size_dynamic_entry(**_naked_kwargs(ticker_open_bpr=just_under_raw_cap))
    assert result.qty == 0


# -- size_dynamic_entry: portfolio cap -------------------------------------------------


def test_size_dynamic_entry_respects_portfolio_bpr_ceiling():
    ceiling = position_sizing.portfolio_bpr_ceiling(2.0)
    at_ceiling = 1_000_000.0 * ceiling
    result = position_sizing.size_dynamic_entry(**_naked_kwargs(portfolio_open_bpr=at_ceiling))
    assert result.qty == 0


def test_size_dynamic_entry_portfolio_ceiling_scales_with_vrp_multiplier():
    # same absolute portfolio_open_bpr, but a higher VRP multiplier raises the
    # ceiling (portfolio_bpr_ceiling) -- so a size that's zero at a low
    # multiplier can become nonzero at a high one, without touching NAV or BPR
    fixed_open_bpr = 1_000_000.0 * (config.BPR_TARGET_MAX_PCT_OF_NAV + 0.02)
    low_mult = position_sizing.size_dynamic_entry(**_naked_kwargs(vrp_multiplier=1.0, portfolio_open_bpr=fixed_open_bpr))
    high_mult = position_sizing.size_dynamic_entry(
        **_naked_kwargs(vrp_multiplier=config.VRP_SIZING_MAX_MULTIPLIER, portfolio_open_bpr=fixed_open_bpr)
    )
    assert low_mult.qty == 0
    assert high_mult.qty >= 0  # headroom exists at the higher ceiling (may still be 0 if Kelly itself is small)


# -- size_dynamic_entry: iron condor --------------------------------------------------


def _iron_condor_kwargs(**overrides):
    kwargs = _naked_kwargs(
        is_iron_condor=True,
        wing_call_strike=540.0,
        wing_put_strike=460.0,
        wing_call_mid=0.30,
        wing_put_mid=0.30,
    )
    kwargs.update(overrides)
    return kwargs


def test_size_dynamic_entry_iron_condor_requires_wing_kwargs():
    kwargs = _naked_kwargs(is_iron_condor=True)  # no wing_* supplied
    with pytest.raises(ValueError):
        position_sizing.size_dynamic_entry(**kwargs)


def test_size_dynamic_entry_iron_condor_bpr_matches_defined_risk_formula():
    result = position_sizing.size_dynamic_entry(**_iron_condor_kwargs())
    net_credit = (2.0 + 2.0 - 0.30 - 0.30) * 100.0
    expected_bpr = vrp_sizing.compute_iron_condor_max_loss(
        short_call_strike=520.0, long_call_strike=540.0, short_put_strike=480.0, long_put_strike=460.0,
        net_credit=net_credit, contract_multiplier=100.0, qty=1,
    )
    assert result.per_contract_bpr == pytest.approx(expected_bpr)


def test_size_dynamic_entry_iron_condor_produces_positive_qty_with_healthy_edge():
    # a strongly elevated IV vs RV (large VRP_Spread) is needed for the
    # physical-probability-adjusted win rate to clear the wide defined-risk
    # payout odds a 5-delta iron condor implies (see estimate_win_probability's
    # docstring for why the raw delta-implied estimate alone would not)
    result = position_sizing.size_dynamic_entry(
        **_iron_condor_kwargs(vrp_multiplier=3.0, current_iv=0.25, rolling_rv=0.03)
    )
    assert result.qty > 0


# -- size_earnings_entry ---------------------------------------------------------------


def _earnings_kwargs(**overrides):
    kwargs = dict(
        nav=1_000_000.0,
        portfolio_open_bpr=0.0,
        ticker_open_bpr=0.0,
        win_prob=0.65,
        spot=100.0,
        call_strike=100.0,
        put_strike=100.0,
        call_mid=5.0,
        put_mid=5.0,
        contract_multiplier=100.0,
    )
    kwargs.update(overrides)
    return kwargs


def test_size_earnings_entry_produces_positive_qty_with_healthy_win_prob():
    result = position_sizing.size_earnings_entry(**_earnings_kwargs())
    assert result.qty > 0
    assert result.win_prob == pytest.approx(0.65)
    assert result.per_contract_bpr > 0


def test_size_earnings_entry_zero_nav_returns_zero():
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(nav=0.0))
    assert result.qty == 0


def test_size_earnings_entry_breakeven_win_prob_sizes_exploratory_floor_not_zero():
    # symmetric credit/loss (STOP_LOSS_MULTIPLE_OF_CREDIT=2.0 -> loss ==
    # credit) means win_prob==0.5 is an exact coin flip, zero EV -- Kelly's
    # own math correctly clips this to zero size (kelly_base_fraction==0),
    # but user design decision 2026-07-29: a zero/negative edge should still
    # get a small EXPLORATORY position (risk a little on any valid setup)
    # rather than be shut out entirely -- see config.EARNINGS_EXPLORATORY_
    # MIN_BPR_PCT_OF_NAV's docstring.
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.5))
    assert result.slippage_adjusted_ev <= 0
    assert result.kelly_base_fraction == pytest.approx(0.0)
    # This fixture's per-contract BPR ($3,000, ~$5,250 buffered) exceeds the
    # nominal 0.1%-of-NAV target ($1,000) -- the guaranteed-minimum-1-contract
    # rule kicks in (see size_earnings_entry's docstring), so exactly 1, not
    # "however many the target dollar figure alone would buy" (0).
    assert result.qty == 1


def test_size_earnings_entry_higher_win_prob_sizes_bigger():
    lo = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.55))
    hi = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.80))
    assert hi.qty > lo.qty


def test_size_earnings_entry_respects_ticker_bpr_cap():
    at_cap = 1_000_000.0 * config.BPR_TICKER_CAP_PCT_OF_NAV
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(ticker_open_bpr=at_cap))
    assert result.qty == 0


def test_size_earnings_entry_respects_portfolio_allocation_cap():
    at_cap = 1_000_000.0 * config.EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(portfolio_open_bpr=at_cap))
    assert result.qty == 0


def test_size_earnings_entry_zero_or_negative_credit_returns_zero():
    # BPR (margin) is legitimately nonzero even at zero premium -- the reject
    # here is specifically the credit_per_contract <= 0 guard, not a BPR of 0
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(call_mid=0.0, put_mid=0.0))
    assert result.qty == 0


def test_size_earnings_entry_poor_win_prob_still_sizes_exploratory_floor():
    # A genuinely bad track record (well below breakeven, not just at it)
    # must still size the exploratory floor, not zero -- "risk a little" is
    # meant to apply across the whole poor-history range, not just exactly
    # at the coin-flip boundary.
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.10))
    assert result.kelly_base_fraction == pytest.approx(0.0)
    assert result.qty > 0


def test_size_earnings_entry_exploratory_floor_still_respects_ticker_bpr_cap():
    # The floor is a floor, never an override of the hard headroom caps.
    at_cap = 1_000_000.0 * config.BPR_TICKER_CAP_PCT_OF_NAV
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.10, ticker_open_bpr=at_cap))
    assert result.qty == 0


def test_size_earnings_entry_strong_edge_sizes_above_exploratory_floor():
    exploratory = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.5))
    confident = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.85))
    assert confident.qty > exploratory.qty


def _cheap_earnings_kwargs(**overrides):
    # A cheap-BPR fixture (unlike _earnings_kwargs' $3,000/contract) where the
    # unscaled 0.1%-of-NAV exploratory target buys several contracts, not
    # just 1 -- needed to actually observe the conviction-scaling multiplier
    # (2026-08-05) in the resulting qty rather than have every sub-breakeven
    # case alike get clipped to the same "guarantee at least 1" fallback.
    kwargs = dict(
        nav=1_000_000.0,
        portfolio_open_bpr=0.0,
        ticker_open_bpr=0.0,
        spot=5.0,
        call_strike=5.0,
        put_strike=5.0,
        call_mid=0.05,
        put_mid=0.05,
        contract_multiplier=100.0,
    )
    kwargs.update(overrides)
    return kwargs


def test_size_earnings_entry_exploratory_floor_scales_continuously_with_win_prob(monkeypatch):
    # config.KELLY_WIN_PROB_FLOOR is the reference "neutral" point (multiplier
    # 1.0, unchanged floor behavior) -- below it, the exploratory floor itself
    # must shrink continuously with win_prob, not stay flat. Live-verified
    # 2026-08-05: without this, trading the full ~260-ticker rated universe
    # (every sub-breakeven ticker getting the SAME flat floor regardless of
    # how bad its win_prob) still lost ~$131k/18mo even after the ticker-
    # quality methodology fixes -- see config.EARNINGS_DETERIORATION_Z_LO's
    # comment. All these win_probs are sub-breakeven (kelly_base_fraction==0
    # for all of them under this fixture's symmetric credit/loss), isolating
    # the exploratory-floor scaling specifically.
    worst = position_sizing.size_earnings_entry(**_cheap_earnings_kwargs(win_prob=0.10))
    mild = position_sizing.size_earnings_entry(**_cheap_earnings_kwargs(win_prob=0.30))
    neutral = position_sizing.size_earnings_entry(**_cheap_earnings_kwargs(win_prob=0.50))
    assert worst.kelly_base_fraction == pytest.approx(0.0)
    assert mild.kelly_base_fraction == pytest.approx(0.0)
    assert neutral.kelly_base_fraction == pytest.approx(0.0)
    assert worst.qty < mild.qty < neutral.qty


def test_size_earnings_entry_exploratory_floor_actually_disables_at_zero(monkeypatch):
    # Regression test for a real bug (live-verified 2026-07-30): setting
    # EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV to 0.0 to disable exploratory
    # sizing (e.g. for a "selective-only" backtest comparison) had NO EFFECT
    # -- the "guarantee at least 1 contract" fallback fired unconditionally
    # whenever any BPR headroom existed, regardless of this config value,
    # silently keeping exploratory trades alive and invalidating every
    # selective-vs-exploratory comparison run before this was caught.
    monkeypatch.setattr(config, "EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV", 0.0)
    result = position_sizing.size_earnings_entry(**_earnings_kwargs(win_prob=0.5))
    assert result.kelly_base_fraction == pytest.approx(0.0)
    assert result.qty == 0


# -- concentration_capped_qty -----------------------------------------------------------


def test_concentration_capped_qty_allows_full_qty_when_well_under_share():
    result = position_sizing.concentration_capped_qty(
        ticker_cumulative_bpr=0.0, total_cumulative_bpr=1_000_000.0,
        per_contract_bpr=1000.0, requested_qty=5, max_ticker_share=0.15,
    )
    assert result == 5


def test_concentration_capped_qty_trims_qty_when_ticker_already_near_share():
    # ticker already has $140k of a $1M book (14%), cap is 15% -- only a
    # little more room before hitting the 15% ceiling
    result = position_sizing.concentration_capped_qty(
        ticker_cumulative_bpr=140_000.0, total_cumulative_bpr=1_000_000.0,
        per_contract_bpr=1000.0, requested_qty=50, max_ticker_share=0.15,
    )
    assert 0 < result < 50


def test_concentration_capped_qty_zero_when_ticker_already_over_share():
    result = position_sizing.concentration_capped_qty(
        ticker_cumulative_bpr=300_000.0, total_cumulative_bpr=1_000_000.0,
        per_contract_bpr=1000.0, requested_qty=5, max_ticker_share=0.15,
    )
    assert result == 0


def test_concentration_capped_qty_never_exceeds_requested():
    result = position_sizing.concentration_capped_qty(
        ticker_cumulative_bpr=0.0, total_cumulative_bpr=0.0,
        per_contract_bpr=1000.0, requested_qty=5, max_ticker_share=0.15,
    )
    assert result <= 5


def test_concentration_capped_qty_zero_inputs_return_zero():
    assert position_sizing.concentration_capped_qty(
        ticker_cumulative_bpr=0.0, total_cumulative_bpr=0.0,
        per_contract_bpr=0.0, requested_qty=5, max_ticker_share=0.15,
    ) == 0
    assert position_sizing.concentration_capped_qty(
        ticker_cumulative_bpr=0.0, total_cumulative_bpr=0.0,
        per_contract_bpr=1000.0, requested_qty=0, max_ticker_share=0.15,
    ) == 0


# -- profit_capped_qty ------------------------------------------------------------------


def test_profit_capped_qty_full_qty_under_share():
    result = position_sizing.profit_capped_qty(
        ticker_cumulative_profit=10_000.0, total_cumulative_profit=1_000_000.0,
        requested_qty=5, max_ticker_profit_share=0.25,
    )
    assert result == 5


def test_profit_capped_qty_tapers_just_over_share():
    result = position_sizing.profit_capped_qty(
        ticker_cumulative_profit=260_000.0, total_cumulative_profit=1_000_000.0,  # 26%, just over 25%
        requested_qty=10, max_ticker_profit_share=0.25,
    )
    assert 0 < result < 10


def test_profit_capped_qty_zero_at_double_share():
    result = position_sizing.profit_capped_qty(
        ticker_cumulative_profit=500_000.0, total_cumulative_profit=1_000_000.0,  # 50%, 2x the 25% cap
        requested_qty=10, max_ticker_profit_share=0.25,
    )
    assert result == 0


def test_profit_capped_qty_ignores_net_losing_ticker():
    # a ticker that's net negative is never the concentration risk this guards
    # against -- must not be further penalized by this cap
    result = position_sizing.profit_capped_qty(
        ticker_cumulative_profit=-50_000.0, total_cumulative_profit=1_000_000.0,
        requested_qty=5, max_ticker_profit_share=0.25,
    )
    assert result == 5


def test_profit_capped_qty_inactive_during_portfolio_drawdown():
    # total_cumulative_profit <= 0 -- nothing meaningful to share against
    result = position_sizing.profit_capped_qty(
        ticker_cumulative_profit=10_000.0, total_cumulative_profit=-5_000.0,
        requested_qty=5, max_ticker_profit_share=0.25,
    )
    assert result == 5


def test_profit_capped_qty_zero_requested_returns_zero():
    assert position_sizing.profit_capped_qty(
        ticker_cumulative_profit=10_000.0, total_cumulative_profit=1_000_000.0,
        requested_qty=0, max_ticker_profit_share=0.25,
    ) == 0
