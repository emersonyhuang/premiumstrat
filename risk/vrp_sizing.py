"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Dynamic VRP-driven position sizing (opt-in — see config.ETF_DYNAMIC_SIZING_ENABLED;
when disabled, strategies/etf_premium.py never calls into this module and every
position stays at the flat 1-contract baseline). Pure, mode-independent functions:

  - compute_vrp_spread / compute_size_multiplier: turn "how much has IV
    overstated the asset's own recent realized vol" into a sizing multiplier,
    with a hard skip below zero spread and a capped linear ramp above it.
  - tranche_quantities: splits a total contract quantity across several
    trading-day tranches so the sum is always exact, even at small integer
    totals where a naive per-tranche rounding would drop contracts.
  - build_iron_condor_wings / compute_iron_condor_max_loss: converts a naked
    strangle into a defined-risk iron condor once sizing gets aggressive
    enough (VRP_SIZING_IRON_CONDOR_THRESHOLD) by buying deep, ~5-delta
    protective wings — this caps max loss at the wing width regardless of
    size, which is the whole point of adding the wings as size scales up.
"""
from __future__ import annotations

import pandas as pd

import config
from gateway.chain_parser import select_by_delta


def compute_vrp_spread(current_iv: float, rolling_rv: float) -> float:
    """VRP_Spread = Current_IV - Rolling_RV (see config.VRP_SIZING_RV_WINDOW_DAYS)."""
    return current_iv - rolling_rv


def compute_size_multiplier(
    vrp_spread: float,
    baseline_spread: float | None = None,
    max_spread: float | None = None,
    max_multiplier: float | None = None,
) -> float | None:
    """
    Returns None if vrp_spread <= 0 — the trade should be skipped entirely
    this cycle. Otherwise 1.0x up to `baseline_spread`, then linearly scaled
    to `max_multiplier` at `max_spread`, capped there.
    """
    baseline = config.VRP_SIZING_BASELINE_SPREAD if baseline_spread is None else baseline_spread
    max_sp = config.VRP_SIZING_MAX_SPREAD if max_spread is None else max_spread
    max_mult = config.VRP_SIZING_MAX_MULTIPLIER if max_multiplier is None else max_multiplier

    if vrp_spread <= 0:
        return None
    if vrp_spread <= baseline:
        return 1.0
    if vrp_spread >= max_sp:
        return max_mult
    frac = (vrp_spread - baseline) / (max_sp - baseline)
    return 1.0 + frac * (max_mult - 1.0)


def requires_iron_condor(multiplier: float, threshold: float | None = None) -> bool:
    t = config.VRP_SIZING_IRON_CONDOR_THRESHOLD if threshold is None else threshold
    return multiplier > t


def multiplier_to_qty(multiplier: float, base_qty: int = 1) -> int:
    """Rounds to the nearest whole contract; a trade that's being entered is always at least 1 contract."""
    return max(int(round(multiplier * base_qty)), 1)


def tranche_quantities(total_qty: int, weights: list[float] | None = None) -> list[int]:
    """
    Splits `total_qty` whole contracts across tranches by `weights` using
    cumulative rounding, so the returned list always sums to exactly
    `total_qty` regardless of how small it is relative to len(weights) — at
    total_qty=1 with 3 roughly-equal weights, that means two tranches end up
    at 0 contracts (the caller should treat a 0-quantity tranche as "nothing
    to enter that day," not an error).
    """
    w = config.ETF_TRANCHE_WEIGHTS if weights is None else weights
    cumulative_target = 0.0
    allocated_so_far = 0
    quantities = []
    for weight in w:
        cumulative_target += total_qty * weight
        this_tranche = round(cumulative_target) - allocated_so_far
        quantities.append(int(this_tranche))
        allocated_so_far += this_tranche
    return quantities


def build_iron_condor_wings(
    chain_df: pd.DataFrame, wing_delta: float | None = None, tolerance: float | None = None
) -> tuple[pd.Series, pd.Series] | None:
    """
    Selects the long call/put protective wings at ~VRP_SIZING_WING_DELTA for
    converting a short strangle into an iron condor. Returns None (never
    fabricates a strike) if no strike within tolerance exists on either side
    — callers should fall back to not entering the trade rather than entering
    an unprotected position when the sizing rule called for protection.
    """
    delta = config.VRP_SIZING_WING_DELTA if wing_delta is None else wing_delta
    tol = config.DELTA_SELECTION_TOLERANCE if tolerance is None else tolerance
    call_wing = select_by_delta(chain_df, delta, "CALL", tolerance=tol)
    put_wing = select_by_delta(chain_df, delta, "PUT", tolerance=tol)
    if call_wing is None or put_wing is None:
        return None
    return call_wing, put_wing


def compute_iron_condor_max_loss(
    short_call_strike: float,
    long_call_strike: float,
    short_put_strike: float,
    long_put_strike: float,
    net_credit: float,
    contract_multiplier: float = 100.0,
    qty: int = 1,
) -> float:
    """
    Standard defined-risk formula: max loss is bounded by whichever wing is
    wider (only one side can be breached at expiration), scaled by size, net
    of the credit actually collected. Never negative.
    """
    call_side_width = max(long_call_strike - short_call_strike, 0.0)
    put_side_width = max(short_put_strike - long_put_strike, 0.0)
    max_width = max(call_side_width, put_side_width)
    return max(max_width * contract_multiplier * qty - net_credit, 0.0)
