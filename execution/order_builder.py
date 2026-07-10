"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Mid-point limit order construction and price-improvement/reprice logic. Every
order starts at the live NBBO mid-point. If unfilled after ORDER_TIMEOUT_SECONDS,
the price steps in by LIMIT_PRICE_IMPROVEMENT_TICKS (toward the market) up to
MAX_REPRICE_ATTEMPTS times, after which the order is cancelled and logged as
unfilled — it is never chased all the way to a market order.

moomoo-api's OpenSecTradeContext exposes only single-leg order placement (no
native multi-leg/combo order call), so multi-leg positions (strangles, straddles)
are always sequenced leg-by-leg here, with a max-slippage guard between legs: if
the second leg's mid has moved against us by more than MAX_LEG_SEQUENCING_SLIPPAGE_PCT
since the first leg was priced, the sequence aborts rather than chasing the price.
"""
from __future__ import annotations

from dataclasses import dataclass

import config

TICK_SIZE = 0.01  # standard US equity-option minimum price increment


@dataclass
class LimitOrderPlan:
    side: str  # "BUY" | "SELL"
    initial_price: float
    reprice_ladder: list[float]  # prices to try, in order, after each ORDER_TIMEOUT_SECONDS


def build_midpoint_limit_price(bid: float, ask: float) -> float:
    return round((bid + ask) / 2, 2)


def build_reprice_ladder(
    mid_price: float,
    side: str,
    ticks: int | None = None,
    max_attempts: int | None = None,
    tick_size: float = TICK_SIZE,
) -> list[float]:
    """
    Sequence of limit prices to try after each timeout, stepping `ticks` *
    tick_size toward the market (up for BUY, down for SELL) on each of up to
    `max_attempts` reprices. Bounded and mechanical — never reaches a market order.
    """
    ticks = config.LIMIT_PRICE_IMPROVEMENT_TICKS if ticks is None else ticks
    max_attempts = config.MAX_REPRICE_ATTEMPTS if max_attempts is None else max_attempts
    side = side.upper()
    direction = 1 if side == "BUY" else -1

    ladder = []
    price = mid_price
    for _ in range(max_attempts):
        price = round(price + direction * ticks * tick_size, 2)
        ladder.append(max(price, 0.0))
    return ladder


def build_limit_order_plan(bid: float, ask: float, side: str) -> LimitOrderPlan:
    mid = build_midpoint_limit_price(bid, ask)
    ladder = build_reprice_ladder(mid, side)
    return LimitOrderPlan(side=side.upper(), initial_price=mid, reprice_ladder=ladder)


def check_leg_sequencing_slippage(
    quoted_mid: float, current_mid: float, max_slippage_pct: float | None = None
) -> bool:
    """
    True if *this same leg's* mid has drifted by more than the configured
    tolerance between `quoted_mid` (captured when the multi-leg trade was
    decided) and `current_mid` (re-checked immediately before this leg is
    executed, after any prior legs in the sequence have already filled) — the
    signal to abort the remaining sequence rather than chase a moving price.
    """
    pct = config.MAX_LEG_SEQUENCING_SLIPPAGE_PCT if max_slippage_pct is None else max_slippage_pct
    if quoted_mid <= 0:
        return False
    drift = abs(current_mid - quoted_mid) / quoted_mid
    return drift > pct
