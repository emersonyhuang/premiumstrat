"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import math

import pandas as pd
import pytest

import config
from backtest.data_loader import model_chain_snapshot
from risk import vrp_sizing


# -- compute_vrp_spread / compute_size_multiplier --------------------------------


def test_compute_vrp_spread_basic():
    assert vrp_sizing.compute_vrp_spread(current_iv=0.20, rolling_rv=0.12) == pytest.approx(0.08)


def test_compute_size_multiplier_skips_when_spread_non_positive():
    assert vrp_sizing.compute_size_multiplier(0.0) is None
    assert vrp_sizing.compute_size_multiplier(-0.05) is None


def test_compute_size_multiplier_baseline_1x_up_to_threshold():
    # min_tradeable_spread=0.0 isolates the baseline/1x range from the entry
    # gate default (config.VRP_SIZING_MIN_TRADEABLE_SPREAD), which this test
    # isn't exercising.
    assert vrp_sizing.compute_size_multiplier(0.01, min_tradeable_spread=0.0) == pytest.approx(1.0)
    assert vrp_sizing.compute_size_multiplier(0.05, min_tradeable_spread=0.0) == pytest.approx(1.0)


def test_compute_size_multiplier_linear_scale_midpoint():
    # halfway between baseline (0.05 -> 1x) and max (0.15 -> 3x) is 2x
    assert vrp_sizing.compute_size_multiplier(0.10) == pytest.approx(2.0)


def test_compute_size_multiplier_capped_at_max():
    assert vrp_sizing.compute_size_multiplier(0.15) == pytest.approx(3.0)
    assert vrp_sizing.compute_size_multiplier(0.50) == pytest.approx(3.0)  # never exceeds the cap


def test_compute_size_multiplier_respects_custom_thresholds():
    result = vrp_sizing.compute_size_multiplier(0.20, baseline_spread=0.10, max_spread=0.30, max_multiplier=2.0)
    assert result == pytest.approx(1.5)  # halfway between 0.10->1x and 0.30->2x


def test_compute_size_multiplier_respects_custom_min_tradeable_spread():
    # a spread that would normally be tradeable (1.0x) is skipped once it falls
    # at/below a raised min_tradeable_spread floor
    assert vrp_sizing.compute_size_multiplier(0.02, min_tradeable_spread=0.03) is None
    assert vrp_sizing.compute_size_multiplier(0.03, min_tradeable_spread=0.03) is None
    assert vrp_sizing.compute_size_multiplier(0.031, min_tradeable_spread=0.03) == pytest.approx(1.0)


def test_compute_size_multiplier_default_min_tradeable_spread_is_config_value():
    import config

    floor = config.VRP_SIZING_MIN_TRADEABLE_SPREAD
    assert vrp_sizing.compute_size_multiplier(floor) is None
    assert vrp_sizing.compute_size_multiplier(floor + 0.001) == pytest.approx(1.0)


# -- compute_spread_percentile -----------------------------------------------------


def test_compute_spread_percentile_top_of_history_is_100():
    series = _spread_series([0.01 * i for i in range(1, 101)])  # 0.01, 0.02, ..., 1.00
    assert vrp_sizing.compute_spread_percentile(series, current_spread=1.00, lookback_days=100) == pytest.approx(100.0)


def test_compute_spread_percentile_bottom_of_history_is_low():
    series = _spread_series([0.01 * i for i in range(1, 101)])
    pctile = vrp_sizing.compute_spread_percentile(series, current_spread=0.01, lookback_days=100)
    assert pctile == pytest.approx(1.0)


def test_compute_spread_percentile_only_looks_at_trailing_window():
    # first 50 days are all low, last 50 are all high -- a 50-day lookback
    # should only see the high tail, so even a middling current_spread ranks high
    series = _spread_series([0.01] * 50 + [0.20] * 50)
    pctile = vrp_sizing.compute_spread_percentile(series, current_spread=0.20, lookback_days=50)
    assert pctile == pytest.approx(100.0)


def test_compute_spread_percentile_empty_series_is_nan():
    assert math.isnan(vrp_sizing.compute_spread_percentile(pd.Series(dtype=float), current_spread=0.10))


def test_compute_spread_percentile_default_lookback_is_config_value():
    series = _spread_series([0.01 * i for i in range(1, 301)])
    default = vrp_sizing.compute_spread_percentile(series, current_spread=0.10)
    explicit = vrp_sizing.compute_spread_percentile(series, current_spread=0.10, lookback_days=config.ADAPTIVE_DELTA_LOOKBACK_DAYS)
    assert default == pytest.approx(explicit)


# -- compute_spread_persistence / compute_persistence_multiplier ------------------


def _spread_series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-02", periods=len(values)))


def test_compute_spread_persistence_all_tradeable_is_one():
    series = _spread_series([0.10] * 30)
    assert vrp_sizing.compute_spread_persistence(series, min_tradeable_spread=0.04) == pytest.approx(1.0)


def test_compute_spread_persistence_none_tradeable_is_zero():
    series = _spread_series([0.01] * 30)
    assert vrp_sizing.compute_spread_persistence(series, min_tradeable_spread=0.04) == pytest.approx(0.0)


def test_compute_spread_persistence_mixed():
    # 6 tradeable out of 10 -> 0.6
    series = _spread_series([0.10] * 6 + [0.01] * 4)
    assert vrp_sizing.compute_spread_persistence(series, min_tradeable_spread=0.04, lookback_days=10) == pytest.approx(0.6)


def test_compute_spread_persistence_only_looks_at_trailing_window():
    # first 20 days are all bad, last 10 are all good -- a 10-day lookback should
    # only see the good tail
    series = _spread_series([0.01] * 20 + [0.10] * 10)
    assert vrp_sizing.compute_spread_persistence(series, min_tradeable_spread=0.04, lookback_days=10) == pytest.approx(1.0)


def test_compute_spread_persistence_empty_series_is_nan():
    assert math.isnan(vrp_sizing.compute_spread_persistence(pd.Series(dtype=float)))


def test_compute_persistence_multiplier_nan_means_no_throttle():
    assert vrp_sizing.compute_persistence_multiplier(float("nan")) == pytest.approx(1.0)


def test_compute_persistence_multiplier_at_or_above_high_threshold_is_1x():
    assert vrp_sizing.compute_persistence_multiplier(0.7) == pytest.approx(1.0)
    assert vrp_sizing.compute_persistence_multiplier(1.0) == pytest.approx(1.0)


def test_compute_persistence_multiplier_at_or_below_low_threshold_is_floor():
    assert vrp_sizing.compute_persistence_multiplier(0.3) == pytest.approx(0.7)
    assert vrp_sizing.compute_persistence_multiplier(0.0) == pytest.approx(0.7)


def test_compute_persistence_multiplier_linear_between_thresholds():
    # halfway between 0.3 (->0.7) and 0.7 (->1.0) is 0.5 -> 0.85
    assert vrp_sizing.compute_persistence_multiplier(0.5) == pytest.approx(0.85)


def test_compute_persistence_multiplier_respects_custom_thresholds():
    result = vrp_sizing.compute_persistence_multiplier(
        0.5, low_threshold=0.0, high_threshold=1.0, low_multiplier=0.5
    )
    assert result == pytest.approx(0.75)  # halfway between 0.5 and 1.0


# -- requires_iron_condor ----------------------------------------------------------


def test_requires_iron_condor_false_at_threshold():
    assert vrp_sizing.requires_iron_condor(1.5) is False  # strictly greater-than per the spec


def test_requires_iron_condor_true_above_threshold():
    assert vrp_sizing.requires_iron_condor(1.51) is True
    assert vrp_sizing.requires_iron_condor(3.0) is True


def test_requires_iron_condor_false_below_threshold():
    assert vrp_sizing.requires_iron_condor(1.2) is False


# -- multiplier_to_qty --------------------------------------------------------------


def test_multiplier_to_qty_rounds_to_nearest_contract():
    assert vrp_sizing.multiplier_to_qty(1.0) == 1
    assert vrp_sizing.multiplier_to_qty(1.3) == 1
    assert vrp_sizing.multiplier_to_qty(1.7) == 2
    assert vrp_sizing.multiplier_to_qty(3.0) == 3


def test_multiplier_to_qty_never_below_one():
    assert vrp_sizing.multiplier_to_qty(0.2) == 1  # multiplier_to_qty is never called with <1x by design, but must not floor to 0


# -- tranche_quantities -------------------------------------------------------------


def test_tranche_quantities_small_total_skips_early_tranches():
    result = vrp_sizing.tranche_quantities(1, weights=[0.34, 0.33, 0.33])
    assert result == [0, 1, 0]
    assert sum(result) == 1


def test_tranche_quantities_full_size_splits_evenly():
    result = vrp_sizing.tranche_quantities(3, weights=[0.34, 0.33, 0.33])
    assert result == [1, 1, 1]
    assert sum(result) == 3


def test_tranche_quantities_two_contracts():
    result = vrp_sizing.tranche_quantities(2, weights=[0.34, 0.33, 0.33])
    assert sum(result) == 2
    assert len(result) == 3


@pytest.mark.parametrize("total", range(0, 11))
def test_tranche_quantities_always_sums_exactly(total):
    result = vrp_sizing.tranche_quantities(total, weights=[0.34, 0.33, 0.33])
    assert sum(result) == total
    assert len(result) == 3
    assert all(q >= 0 for q in result)


def test_tranche_quantities_uses_config_default_weights():
    result = vrp_sizing.tranche_quantities(3)
    assert sum(result) == 3
    assert len(result) == 3


# -- iron condor wing selection / max loss -----------------------------------------


def test_build_iron_condor_wings_finds_real_5_delta_strikes():
    chain = model_chain_snapshot("SPY", quote_date="2024-05-06", expiration="2024-05-13", spot=500.0, iv=0.18)
    wings = vrp_sizing.build_iron_condor_wings(chain)
    assert wings is not None
    call_wing, put_wing = wings
    assert call_wing["call_put"] == "CALL"
    assert put_wing["call_put"] == "PUT"
    assert abs(call_wing["delta"] - 0.05) <= config_tolerance()
    assert abs(abs(put_wing["delta"]) - 0.05) <= config_tolerance()


def config_tolerance():
    import config

    return config.DELTA_SELECTION_TOLERANCE


def test_build_iron_condor_wings_returns_none_when_chain_lacks_far_strikes():
    import pandas as pd

    from gateway.chain_parser import CHAIN_COLUMNS

    # only near-the-money strikes available -- nothing near 5-delta
    rows = [
        {
            "code": "FAKE.CALL.500", "strike": 500.0, "call_put": "CALL", "bid": 1.98, "ask": 2.02, "mid": 2.0,
            "last": 2.0, "iv": 0.18, "delta": 0.50, "gamma": 0.02, "theta": -0.03, "vega": 0.1,
            "open_interest": 500, "volume": 100, "dte": 7,
        },
        {
            "code": "FAKE.PUT.500", "strike": 500.0, "call_put": "PUT", "bid": 1.98, "ask": 2.02, "mid": 2.0,
            "last": 2.0, "iv": 0.18, "delta": -0.50, "gamma": 0.02, "theta": -0.03, "vega": 0.1,
            "open_interest": 500, "volume": 100, "dte": 7,
        },
    ]
    chain = pd.DataFrame(rows, columns=CHAIN_COLUMNS)
    assert vrp_sizing.build_iron_condor_wings(chain) is None


def test_compute_iron_condor_max_loss_symmetric_wings():
    # short 480/520 strangle, long 470/530 wings -> $10 wide each side
    max_loss = vrp_sizing.compute_iron_condor_max_loss(
        short_call_strike=520.0, long_call_strike=530.0, short_put_strike=480.0, long_put_strike=470.0,
        net_credit=300.0, contract_multiplier=100.0, qty=1,
    )
    assert max_loss == pytest.approx(10.0 * 100 - 300.0)  # 1000 - 300 = 700


def test_compute_iron_condor_max_loss_uses_wider_side():
    # asymmetric wings: call side $10 wide, put side $20 wide -> max loss driven by the wider (put) side
    max_loss = vrp_sizing.compute_iron_condor_max_loss(
        short_call_strike=520.0, long_call_strike=530.0, short_put_strike=480.0, long_put_strike=460.0,
        net_credit=300.0, contract_multiplier=100.0, qty=1,
    )
    assert max_loss == pytest.approx(20.0 * 100 - 300.0)  # 2000 - 300 = 1700


def test_compute_iron_condor_max_loss_scales_with_qty():
    max_loss = vrp_sizing.compute_iron_condor_max_loss(
        short_call_strike=520.0, long_call_strike=530.0, short_put_strike=480.0, long_put_strike=470.0,
        net_credit=900.0, contract_multiplier=100.0, qty=3,
    )
    assert max_loss == pytest.approx(10.0 * 100 * 3 - 900.0)  # 3000 - 900 = 2100


def test_compute_iron_condor_max_loss_floors_at_zero():
    max_loss = vrp_sizing.compute_iron_condor_max_loss(
        short_call_strike=520.0, long_call_strike=530.0, short_put_strike=480.0, long_put_strike=470.0,
        net_credit=5000.0, contract_multiplier=100.0, qty=1,  # implausibly large credit, just testing the floor
    )
    assert max_loss == 0.0
