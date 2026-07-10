"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.
"""
import pytest

import config
from execution import order_builder


def test_build_midpoint_limit_price():
    assert order_builder.build_midpoint_limit_price(bid=1.90, ask=2.10) == pytest.approx(2.00)


def test_build_reprice_ladder_buy_steps_up():
    ladder = order_builder.build_reprice_ladder(10.00, side="BUY", ticks=1, max_attempts=3, tick_size=0.05)
    assert ladder == [10.05, 10.10, 10.15]


def test_build_reprice_ladder_sell_steps_down():
    ladder = order_builder.build_reprice_ladder(10.00, side="SELL", ticks=1, max_attempts=3, tick_size=0.05)
    assert ladder == [9.95, 9.90, 9.85]


def test_build_reprice_ladder_length_matches_max_attempts():
    ladder = order_builder.build_reprice_ladder(10.00, side="BUY", max_attempts=config.MAX_REPRICE_ATTEMPTS)
    assert len(ladder) == config.MAX_REPRICE_ATTEMPTS


def test_build_reprice_ladder_never_goes_negative():
    ladder = order_builder.build_reprice_ladder(0.02, side="SELL", ticks=5, max_attempts=5, tick_size=0.01)
    assert all(p >= 0.0 for p in ladder)


def test_build_limit_order_plan_end_to_end():
    plan = order_builder.build_limit_order_plan(bid=1.90, ask=2.10, side="SELL")
    assert plan.side == "SELL"
    assert plan.initial_price == pytest.approx(2.00)
    assert len(plan.reprice_ladder) == config.MAX_REPRICE_ATTEMPTS
    assert plan.reprice_ladder[0] < plan.initial_price  # SELL reprices step down toward the market


def test_check_leg_sequencing_slippage_within_tolerance():
    assert order_builder.check_leg_sequencing_slippage(quoted_mid=2.00, current_mid=2.05, max_slippage_pct=0.10) is False


def test_check_leg_sequencing_slippage_exceeds_tolerance():
    assert order_builder.check_leg_sequencing_slippage(quoted_mid=2.00, current_mid=2.40, max_slippage_pct=0.10) is True


def test_check_leg_sequencing_slippage_zero_quoted_mid_is_false():
    assert order_builder.check_leg_sequencing_slippage(quoted_mid=0.0, current_mid=1.0) is False
