"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Simulated fill model for the backtest engine. Never assumes a perfect fill at
theoretical fair value: every fill is the chain's mid price adjusted by a
configurable slippage amount, and expiration settlement (assignment/exercise) is
modeled explicitly as an intrinsic-value cash settlement rather than assumed away.
"""
from __future__ import annotations

import config


def simulate_fill(mid_price: float, side: str, slippage_pct: float | None = None) -> float:
    """
    Simulates adverse slippage off the chain mid. `side` is from the strategy's
    perspective: "BUY" pays up from mid, "SELL" receives down from mid.
    """
    pct = config.BACKTEST_SLIPPAGE_PCT if slippage_pct is None else slippage_pct
    side = side.upper()
    if side == "BUY":
        return round(mid_price * (1 + pct), 2)
    if side == "SELL":
        return round(max(mid_price * (1 - pct), 0.0), 2)
    raise ValueError(f"Unknown side {side!r}, expected 'BUY' or 'SELL'")


def simulate_expiration_settlement(
    strike: float,
    call_put: str,
    side: str,
    underlying_price_at_expiration: float,
    contract_multiplier: float = 100.0,
    qty: int = 1,
) -> float:
    """
    Cash PnL impact, from the position holder's perspective, of letting a leg
    settle at expiration by intrinsic value (assignment/exercise). Positive =
    cash gained by the position.
    """
    call_put = call_put.upper()
    side = side.upper()
    intrinsic = (
        max(underlying_price_at_expiration - strike, 0.0)
        if call_put == "CALL"
        else max(strike - underlying_price_at_expiration, 0.0)
    )
    leg_value = intrinsic * contract_multiplier * qty
    return -leg_value if side == "SHORT" else leg_value
