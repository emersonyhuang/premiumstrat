"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Position sizing and risk gating. Every sizing decision, stop-loss trigger, and
profit-target trigger is written to the trade journal with the numeric inputs that
drove it (auditability over cleverness). Trades that would breach MAX_RISK_PER_TRADE_PCT
or MAX_PORTFOLIO_ALLOCATION_PCT are rejected outright and logged — this module never
silently downsizes a trade to fit within caps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import config
from journal.trade_logger import TradeLogger, new_id


@dataclass
class Leg:
    call_put: str  # "CALL" | "PUT"
    side: str  # "SHORT" | "LONG"
    strike: float
    qty: int  # contracts, always positive


@dataclass
class TradeProposal:
    trade_id: str
    strategy: str
    underlying: str
    structure: str  # 'short_strangle' | 'short_straddle' | ...
    underlying_price: float
    legs: list[Leg]
    credit_received: float  # net credit for the whole position (0 for pure debit structures)
    stdev_move: float = 0.0  # dollar value of one stdev underlying move, for stress scenarios
    contract_multiplier: float = 100.0
    max_theoretical_loss: float | None = None  # set directly for defined-risk structures;
    # if None, risk is computed via the stress scenario in stress_loss()
    size_multiplier: float = 1.0  # VRP-driven sizing multiplier that produced this proposal's qty (see risk/vrp_sizing.py); 1.0 for flat-sizing (dynamic sizing disabled)
    bpr: float = 0.0  # total Buying-Power-Reduction this proposal consumes (see risk/position_sizing.py); 0.0 for flat-sizing (dynamic sizing disabled), where the older stress-based bankroll.position_risk gate is the only capital gate in effect


@dataclass
class RiskDecision:
    approved: bool
    risk: float
    risk_pct: float
    portfolio_pct: float
    reason: str | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stress_loss(
    legs: list[Leg],
    underlying_price: float,
    stdev_move: float,
    contract_multiplier: float = 100.0,
    n_stdev: float | None = None,
) -> float:
    """
    Worst-case intrinsic-value loss across a +/- n_stdev underlying stress move,
    evaluated at expiration (a deliberately conservative proxy for undefined-risk
    positions, not a mark-to-market model). Ignores premium received; callers net
    that out separately via `position_risk`.
    """
    n = config.STRESS_STDEV_MOVE if n_stdev is None else n_stdev
    scenarios = [underlying_price + n * stdev_move, underlying_price - n * stdev_move]

    worst_pnl = 0.0
    for stress_price in scenarios:
        pnl = 0.0
        for leg in legs:
            intrinsic = max(stress_price - leg.strike, 0.0) if leg.call_put == "CALL" else max(leg.strike - stress_price, 0.0)
            leg_value = intrinsic * contract_multiplier * leg.qty
            pnl += -leg_value if leg.side == "SHORT" else leg_value
        worst_pnl = min(worst_pnl, pnl)
    return -worst_pnl  # positive magnitude


def position_risk(proposal: TradeProposal) -> float:
    """Max theoretical loss for defined-risk structures, or a stress-scenario
    margin-at-risk proxy (net of credit received) for undefined-risk structures."""
    if proposal.max_theoretical_loss is not None:
        return proposal.max_theoretical_loss
    stress = stress_loss(
        proposal.legs, proposal.underlying_price, proposal.stdev_move, proposal.contract_multiplier
    )
    return max(stress - proposal.credit_received, 0.0)


def max_contracts_within_risk(single_contract_risk: float, net_liq: float, max_risk_pct: float | None = None) -> int:
    """Largest integer contract quantity whose total risk stays within MAX_RISK_PER_TRADE_PCT of net_liq."""
    if single_contract_risk <= 0:
        return 0
    max_pct = config.MAX_RISK_PER_TRADE_PCT if max_risk_pct is None else max_risk_pct
    budget = net_liq * max_pct
    return int(budget // single_contract_risk)


def check_trade_risk(
    proposal: TradeProposal,
    net_liq: float,
    portfolio_open_risk: float,
    logger: TradeLogger | None = None,
    mode: str | None = None,
) -> RiskDecision:
    """
    Gates a proposed trade against both the per-trade and portfolio-wide risk caps.
    Always approves or rejects outright — never silently downsizes. Every call is
    logged to the journal (if a logger is provided) as a 'size' decision.
    """
    mode = mode or config.MODE
    risk = position_risk(proposal)
    risk_pct = risk / net_liq if net_liq else float("inf")
    projected_portfolio_risk = portfolio_open_risk + risk
    portfolio_pct = projected_portfolio_risk / net_liq if net_liq else float("inf")

    reason = None
    approved = True
    if risk_pct > config.MAX_RISK_PER_TRADE_PCT:
        approved = False
        reason = f"max_risk_per_trade_pct exceeded: {risk_pct:.4f} > {config.MAX_RISK_PER_TRADE_PCT:.4f}"
    elif portfolio_pct > config.MAX_PORTFOLIO_ALLOCATION_PCT:
        approved = False
        reason = f"max_portfolio_allocation_pct exceeded: {portfolio_pct:.4f} > {config.MAX_PORTFOLIO_ALLOCATION_PCT:.4f}"

    decision = RiskDecision(approved=approved, risk=risk, risk_pct=risk_pct, portfolio_pct=portfolio_pct, reason=reason)

    if logger is not None:
        logger.record_decision(
            decision_type="size",
            inputs={
                "risk": risk,
                "risk_pct": risk_pct,
                "net_liq": net_liq,
                "portfolio_open_risk": portfolio_open_risk,
                "portfolio_pct": portfolio_pct,
                "max_risk_per_trade_pct": config.MAX_RISK_PER_TRADE_PCT,
                "max_portfolio_allocation_pct": config.MAX_PORTFOLIO_ALLOCATION_PCT,
            },
            outcome="approved" if approved else f"rejected: {reason}",
            mode=mode,
            ts=_now_iso(),
            trade_id=proposal.trade_id,
        )
    return decision


# -- stop-loss / profit-target rules (mechanical, no discretion) ---------------


def check_credit_stop_loss(credit_received: float, cost_to_close: float, multiple: float | None = None) -> bool:
    """Credit-received structures: stop out once cost-to-close reaches `multiple`x the credit received."""
    m = config.STOP_LOSS_MULTIPLE_OF_CREDIT if multiple is None else multiple
    return cost_to_close >= m * credit_received


def check_spread_stop_loss(entry_debit: float, current_value: float, pct: float | None = None) -> bool:
    """Debit/spread structures: stop out once position value has decayed by `pct` from entry debit."""
    p = config.SPREAD_STOP_LOSS_PCT if pct is None else pct
    if entry_debit <= 0:
        return False
    decay = (entry_debit - current_value) / entry_debit
    return decay >= p


def check_profit_target(credit_received: float, cost_to_close: float, pct_of_max_credit: float | None = None) -> bool:
    """Credit-received structures: take profit once captured credit reaches `pct_of_max_credit`."""
    pct = config.PROFIT_TARGET_PCT_OF_MAX_CREDIT if pct_of_max_credit is None else pct_of_max_credit
    if credit_received <= 0:
        return False
    captured_pct = (credit_received - cost_to_close) / credit_received
    return captured_pct >= pct


def evaluate_exit(
    trade_id: str,
    structure: str,
    credit_received: float,
    cost_to_close: float,
    entry_debit: float | None = None,
    logger: TradeLogger | None = None,
    mode: str | None = None,
) -> str | None:
    """
    Runs the mechanical stop-loss / profit-target rules for a position's current
    cost-to-close and returns the triggered exit_reason ('stop_loss' |
    'profit_target'), or None if no rule has fired. Any trigger is logged with the
    numeric inputs that drove it.
    """
    mode = mode or config.MODE
    # "iron_condor" is still a net-credit structure (a short strangle plus long
    # protective wings) -- the wings only cap max loss, they don't change how the
    # stop-loss/profit-target percentage rules apply to credit_received/cost_to_close.
    is_credit_structure = structure in ("short_strangle", "short_straddle", "iron_condor")

    reason = None
    if is_credit_structure:
        if check_credit_stop_loss(credit_received, cost_to_close):
            reason = "stop_loss"
        elif check_profit_target(credit_received, cost_to_close):
            reason = "profit_target"
    else:
        if entry_debit is None:
            raise ValueError("entry_debit is required to evaluate stop-loss on a debit/spread structure")
        if check_spread_stop_loss(entry_debit, cost_to_close):
            reason = "stop_loss"

    if reason is not None and logger is not None:
        logger.record_decision(
            decision_type=reason,
            inputs={
                "structure": structure,
                "credit_received": credit_received,
                "cost_to_close": cost_to_close,
                "entry_debit": entry_debit,
            },
            outcome=f"triggered:{reason}",
            mode=mode,
            ts=_now_iso(),
            trade_id=trade_id,
        )
    return reason
