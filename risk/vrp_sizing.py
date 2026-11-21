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

import math

import pandas as pd

import config
from gateway.chain_parser import select_by_delta


def compute_vrp_spread(current_iv: float, rolling_rv: float) -> float:
    """VRP_Spread = Current_IV - Rolling_RV (see config.VRP_SIZING_RV_WINDOW_DAYS)."""
    return current_iv - rolling_rv


def compute_spread_persistence(
    spread_series: pd.Series,
    min_tradeable_spread: float | None = None,
    lookback_days: int | None = None,
) -> float:
    """
    Fraction (0.0-1.0) of the trailing `lookback_days` days where VRP_Spread
    stayed above `min_tradeable_spread` -- i.e. how reliably tradeable this
    ticker's spread has actually been recently, not just whether today's
    single reading clears the bar. Returns NaN if `spread_series` has no data
    in the lookback window (caller should treat NaN as "not enough history",
    the same "no evidence, no action" handling used throughout this project --
    see compute_persistence_multiplier).
    """
    min_tradeable = config.VRP_SIZING_MIN_TRADEABLE_SPREAD if min_tradeable_spread is None else min_tradeable_spread
    lookback = config.VRP_SIZING_PERSISTENCE_LOOKBACK_DAYS if lookback_days is None else lookback_days
    window = spread_series.dropna().iloc[-lookback:]
    if window.empty:
        return float("nan")
    return float((window > min_tradeable).mean())


def compute_slippage_adjusted_ev(
    win_prob: float,
    credit: float,
    loss_amount: float,
    slippage_factor: float | None = None,
) -> float:
    """
    Per-contract expected P&L assuming only a `slippage_factor` fraction of
    the quoted mid-to-mid credit is actually realized on entry -- a real fill
    for a premium seller typically lands somewhere between the bid and mid,
    not exactly at mid, and this project's backtest otherwise assumes a
    frictionless mid-price fill everywhere. `loss_amount` (the position's
    stop-loss- or max-loss-derived worst case) is NOT haircut -- that's a
    contractual feature of the position (the stop multiple, or the iron
    condor's wing width), not a slippage assumption, so haircutting it too
    would just cancel back out against the credit haircut in Kelly's payout
    ratio and make this check a no-op (verified: for the naked-strangle case,
    loss_amount is itself a fixed multiple of credit, so scaling both
    proportionally leaves win_prob*credit/loss_amount unchanged).

    config.VRP_SIZING_SLIPPAGE_FACTOR defaults to 1.0 (no haircut), which
    makes this check exactly equivalent to "does this trade have positive
    edge at the quoted mid price" -- i.e. a no-op preserving prior behavior
    until a real backtest sweep validates a stricter factor. Inspired by
    github.com/pavanknayak/vrp-options-screener's slippage-adjusted EV gate.
    """
    factor = config.VRP_SIZING_SLIPPAGE_FACTOR if slippage_factor is None else slippage_factor
    haircut_credit = credit * factor
    return win_prob * haircut_credit - (1.0 - win_prob) * loss_amount


def compute_spread_percentile(
    spread_series: pd.Series,
    current_spread: float,
    lookback_days: int | None = None,
) -> float:
    """
    Percentile rank (0-100) of `current_spread` within the trailing
    `lookback_days` window of `spread_series` -- mirrors
    gateway.chain_parser.iv_percentile's exact pattern, applied to the VRP
    spread itself rather than to raw IV. Returns NaN if `spread_series` has no
    data in the lookback window (not enough history to rank against).
    """
    lookback = config.ADAPTIVE_DELTA_LOOKBACK_DAYS if lookback_days is None else lookback_days
    window = spread_series.dropna().iloc[-lookback:]
    if window.empty:
        return float("nan")
    return float((window <= current_spread).mean() * 100)


def compute_persistence_multiplier(
    persistence: float,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
    low_multiplier: float | None = None,
) -> float:
    """
    Converts a persistence fraction (see compute_spread_persistence) into a
    throttle on the spread-magnitude size multiplier: 1.0x (no throttle) at/
    above `high_threshold`, ramping down to `low_multiplier` at/below
    `low_threshold`. This ONLY ever scales size down -- it is a confidence
    throttle on a spread reading that hasn't reliably held up recently for
    this ticker, not an independent source of extra size. NaN persistence
    (not enough history yet) returns 1.0 -- no throttle, don't penalize a
    ticker for lacking history.
    """
    low = config.VRP_SIZING_PERSISTENCE_LOW_THRESHOLD if low_threshold is None else low_threshold
    high = config.VRP_SIZING_PERSISTENCE_HIGH_THRESHOLD if high_threshold is None else high_threshold
    low_mult = config.VRP_SIZING_PERSISTENCE_LOW_MULTIPLIER if low_multiplier is None else low_multiplier

    if math.isnan(persistence):
        return 1.0
    if persistence <= low:
        return low_mult
    if persistence >= high:
        return 1.0
    frac = (persistence - low) / (high - low)
    return low_mult + frac * (1.0 - low_mult)


def compute_size_multiplier(
    vrp_spread: float,
    baseline_spread: float | None = None,
    max_spread: float | None = None,
    max_multiplier: float | None = None,
    min_tradeable_spread: float | None = None,
) -> float | None:
    """
    Returns None if vrp_spread <= min_tradeable_spread (default:
    config.VRP_SIZING_MIN_TRADEABLE_SPREAD, 0.0 unless changed) — the trade
    should be skipped entirely this cycle. Otherwise 1.0x up to
    `baseline_spread`, then linearly scaled to `max_multiplier` at
    `max_spread`, capped there.
    """
    baseline = config.VRP_SIZING_BASELINE_SPREAD if baseline_spread is None else baseline_spread
    max_sp = config.VRP_SIZING_MAX_SPREAD if max_spread is None else max_spread
    max_mult = config.VRP_SIZING_MAX_MULTIPLIER if max_multiplier is None else max_multiplier
    min_tradeable = (
        config.VRP_SIZING_MIN_TRADEABLE_SPREAD if min_tradeable_spread is None else min_tradeable_spread
    )

    if vrp_spread <= min_tradeable:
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

    This is a FRICTIONLESS theoretical bound -- it assumes the breached short
    leg and its protective long wing both settle at exact intrinsic value. A
    real (or realistically simulated, see backtest/fills.py's
    BACKTEST_SLIPPAGE_PCT) unwind pays a few percent of slippage to buy back
    the breached short leg while the long wing still settles at exact
    intrinsic value (no offsetting slippage benefit) -- confirmed via a real
    backtest trade (DBC, 2022-03-11, the week Russia invaded Ukraine and
    commodity ETFs gapped hard): realized loss came in $1,380 (4.3%) over this
    function's max_theoretical_loss on that trade. This is expected, not a
    bug -- it's exactly why config.MARGIN_EXPANSION_BUFFER (headroom sizing,
    risk/position_sizing.py) exists, and its 75% margin comfortably covers a
    gap this size. Treat this function's output as "the defined-risk
    structure's contractual worst case," not a literal hard ceiling on what a
    real, friction-inclusive close can cost.
    """
    call_side_width = max(long_call_strike - short_call_strike, 0.0)
    put_side_width = max(short_put_strike - long_put_strike, 0.0)
    max_width = max(call_side_width, put_side_width)
    return max(max_width * contract_multiplier * qty - net_credit, 0.0)
