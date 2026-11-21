"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Two related but distinct position-management jobs for ETF Premium Strategy
positions, both living here since both are about closing an already-open
position (as opposed to strategies/etf_premium.py, which only ever opens new
ones):

  - run_friday_roll: for each open strangle expiring TODAY, let it expire
    worthless (or close it for a de minimis debit) if the underlying is
    comfortably outside both short strikes, otherwise close the at-risk leg(s)
    to avoid assignment — then open the next weekly strangle via the exact
    same entry rules in strategies/etf_premium.py.

  - check_early_exits: for every OTHER open position (not expiring today),
    re-prices it against today's chain and applies risk.bankroll.evaluate_exit's
    mechanical stop-loss / profit-target rules. Should run every trading day,
    not just Fridays — see its own docstring.

Roll parameters are always the same static config values regardless of whether the
prior week was a winner or a loser — this module never auto-escalates size or delta
target to "make up for" a rolled loss.
"""
from __future__ import annotations

from datetime import date, datetime

import config
from backtest import fills
from journal.trade_logger import TradeLogger
from risk import bankroll
from risk.bankroll import position_risk
from strategies.etf_premium import EtfPremiumState, EtfPremiumStrategy


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def evaluate_expiring_strangle(
    spot: float, call_strike: float, put_strike: float, buffer_pct: float | None = None
) -> str:
    """
    Returns one of "expire" | "close_call" | "close_put" | "close_both" depending
    on whether `spot` is within ASSIGNMENT_BUFFER_PCT of either short strike.
    """
    buffer_pct = config.ASSIGNMENT_BUFFER_PCT if buffer_pct is None else buffer_pct
    call_at_risk = spot >= call_strike * (1 - buffer_pct)
    put_at_risk = spot <= put_strike * (1 + buffer_pct)
    if call_at_risk and put_at_risk:
        return "close_both"
    if call_at_risk:
        return "close_call"
    if put_at_risk:
        return "close_put"
    return "expire"


def close_expiring_position(engine, trade_id: str, proposal, decision: str, spot: float, as_of_date) -> float:
    """
    Books the exit for one expiring position (a trade_id + its TradeProposal —
    one tranche, if dynamic sizing produced several) per `decision` (as
    returned by evaluate_expiring_strangle against that position's own SHORT
    strikes). "expire" settles the short legs at intrinsic value (worthless,
    by construction of this branch) unless CLOSE_FOR_DUST requests a
    for-value close instead. LONG legs (an iron condor's protective wings, if
    any) carry no assignment risk and always just settle at intrinsic value.
    Returns realized PnL.
    """
    as_of_date = _to_date(as_of_date)
    short_legs = [leg for leg in proposal.legs if leg.side == "SHORT"]
    long_legs = [leg for leg in proposal.legs if leg.side == "LONG"]

    settlement_pnl = 0.0
    for leg in short_legs:
        should_close = (
            (leg.call_put == "CALL" and decision in ("close_call", "close_both"))
            or (leg.call_put == "PUT" and decision in ("close_put", "close_both"))
            or (decision == "expire" and config.CLOSE_FOR_DUST)
        )
        if should_close:
            # close for value: buy back at (simulated) mid, no assumption of a free exit
            intrinsic = max(spot - leg.strike, 0.0) if leg.call_put == "CALL" else max(leg.strike - spot, 0.0)
            close_price = engine.fill_leg(intrinsic, "BUY")
            settlement_pnl += -close_price * proposal.contract_multiplier * leg.qty
        else:
            # let it expire worthless / settle by intrinsic value
            settlement_pnl += fills.simulate_expiration_settlement(
                strike=leg.strike,
                call_put=leg.call_put,
                side=leg.side,
                underlying_price_at_expiration=spot,
                contract_multiplier=proposal.contract_multiplier,
                qty=leg.qty,
            )

    for leg in long_legs:
        settlement_pnl += fills.simulate_expiration_settlement(
            strike=leg.strike,
            call_put=leg.call_put,
            side=leg.side,
            underlying_price_at_expiration=spot,
            contract_multiplier=proposal.contract_multiplier,
            qty=leg.qty,
        )

    realized_pnl = proposal.credit_received + settlement_pnl
    exit_reason = "expired" if decision == "expire" and not config.CLOSE_FOR_DUST else "rolled"
    engine.exit_trade(
        trade_id=trade_id,
        exit_ts=as_of_date.isoformat(),
        exit_price=-settlement_pnl,
        exit_reason=exit_reason,
        realized_pnl=realized_pnl,
    )
    return realized_pnl


def estimate_cost_to_close(engine, proposal, chain_df) -> float | None:
    """
    Current cost to close this proposal's entire position TODAY, simulating a
    real fill (via engine.fill_leg — the same slippage model
    close_expiring_position uses for an at-risk buyback) for each leg: buying
    back each SHORT leg (a real cost) net of selling each LONG leg (a real
    proceed — an iron condor's protective wings get unwound too when closing
    the whole position early, not left on by themselves). Returns None — not
    0.0 — if any leg's exact strike/call_put isn't found on `chain_df` (this
    project's real chain data can thin out through a position's own holding
    period); callers should treat None as "can't honestly price a close
    today," not silently skip the stop-loss check by treating it as free.
    """
    total = 0.0
    for leg in proposal.legs:
        row = chain_df[(chain_df["call_put"] == leg.call_put) & (chain_df["strike"] == leg.strike)]
        if row.empty:
            return None
        mid = float(row.iloc[0]["mid"])
        if leg.side == "SHORT":
            total += engine.fill_leg(mid, "BUY") * leg.qty
        else:
            total -= engine.fill_leg(mid, "SELL") * leg.qty
    return total * proposal.contract_multiplier


def check_early_exits(engine, strategy: EtfPremiumStrategy, as_of_date, mode: str | None = None) -> list[dict]:
    """
    For every ticker with an open ETF-premium position NOT expiring today
    (today's scheduled expirations are run_friday_roll's job, above), re-prices
    each open tranche against today's chain and runs risk.bankroll.evaluate_exit
    (mechanical stop-loss / profit-target rules) against it. This project's
    STOP_LOSS_MULTIPLE_OF_CREDIT / PROFIT_TARGET_PCT_OF_MAX_CREDIT config values
    (risk/bankroll.py) existed from the start but, before this function, nothing
    in the ETF Premium strategy's daily loop ever actually called
    bankroll.evaluate_exit — a position rode to its scheduled Friday expiration
    regardless of how far it moved against (or in favor of) you in between.

    A ticker whose chain can't be priced today (None from estimate_cost_to_close,
    or an empty chain) is left alone this bar rather than forced to exit or
    silently assumed fine — same "don't decide without real data" principle used
    throughout this project. A ticker that exits ALL of its open tranches this way
    has its state reset (EtfPremiumState(rotation_count=...)) so it's immediately
    eligible for a fresh entry next bar via the normal VRP screen, preserving its
    existing rotation_count (this isn't a rotation-cycle completion, so the
    rotation budget itself is untouched).
    """
    mode = mode or config.MODE
    as_of_date = _to_date(as_of_date)
    results = []

    for ticker, state in list(strategy.state.items()):
        if not state.open_trade_ids or state.expiration == as_of_date:
            continue  # no open position, or today IS its scheduled roll -- run_friday_roll handles that

        chain = strategy.data_source.get_chain(ticker, state.expiration, as_of_date)
        if chain.empty:
            continue

        keep_ids, keep_proposals = [], []
        for trade_id, proposal in zip(state.open_trade_ids, state.proposals):
            cost_to_close = estimate_cost_to_close(engine, proposal, chain)
            if cost_to_close is None:
                keep_ids.append(trade_id)
                keep_proposals.append(proposal)
                continue

            reason = bankroll.evaluate_exit(
                trade_id=trade_id,
                structure=proposal.structure,
                credit_received=proposal.credit_received,
                cost_to_close=cost_to_close,
                logger=engine.logger,
                mode=mode,
            )
            if reason is None:
                keep_ids.append(trade_id)
                keep_proposals.append(proposal)
                continue

            realized_pnl = proposal.credit_received - cost_to_close
            engine.exit_trade(
                trade_id=trade_id,
                exit_ts=as_of_date.isoformat(),
                exit_price=cost_to_close,
                exit_reason=reason,
                realized_pnl=realized_pnl,
            )
            results.append({"ticker": ticker, "trade_id": trade_id, "realized_pnl": realized_pnl, "reason": reason})

        if len(keep_ids) == len(state.open_trade_ids):
            continue  # nothing exited this bar for this ticker

        if keep_ids:
            state.open_trade_ids = keep_ids
            state.proposals = keep_proposals
        else:
            strategy.state[ticker] = EtfPremiumState(rotation_count=state.rotation_count)

    return results


def log_margin_sequencing(logger: TradeLogger, engine, ticker: str, new_position_risk: float, as_of_date, mode: str) -> None:
    """
    Logs whether closing the expiring leg before opening the new one was needed
    to stay within the portfolio risk cap — i.e., whether the transient
    margin-doubling window would otherwise have breached MAX_PORTFOLIO_ALLOCATION_PCT.
    The close always happens first regardless (see run_friday_roll), so this is a
    record of *why* the sequencing mattered, not a decision that changes behavior.
    """
    projected_pct = (
        (engine.portfolio_open_risk + new_position_risk) / engine.net_liq if engine.net_liq else float("inf")
    )
    binding = projected_pct > config.MAX_PORTFOLIO_ALLOCATION_PCT
    logger.record_decision(
        decision_type="margin_sequencing",
        inputs={
            "ticker": ticker,
            "portfolio_open_risk_before_new_entry": engine.portfolio_open_risk,
            "new_position_risk": new_position_risk,
            "net_liq": engine.net_liq,
            "projected_portfolio_pct": projected_pct,
            "max_portfolio_allocation_pct": config.MAX_PORTFOLIO_ALLOCATION_PCT,
        },
        outcome="closed_expiring_leg_first:margin_binding" if binding else "closed_expiring_leg_first:not_binding",
        mode=mode,
        ts=as_of_date.isoformat() if isinstance(as_of_date, date) else str(as_of_date),
    )


def run_friday_roll(engine, strategy: EtfPremiumStrategy, as_of_date, mode: str | None = None) -> list[dict]:
    """
    For every ticker with ETF-premium position(s) expiring on `as_of_date`:
    evaluate assignment risk and close/expire every open tranche for that
    ticker, then immediately attempt to open the next weekly position via
    strategy.enter_position() (or a fresh dynamic-sizing tranche plan, if
    config.ETF_DYNAMIC_SIZING_ENABLED) — closing first always frees any margin
    the new position needs before it's requested.
    """
    mode = mode or config.MODE
    as_of_date = _to_date(as_of_date)
    results = []

    for ticker, state in list(strategy.state.items()):
        if not state.open_trade_ids or state.expiration != as_of_date:
            continue

        spot = strategy.data_source.get_spot(ticker, as_of_date)

        total_realized_pnl = 0.0
        first_decision = None
        for trade_id, proposal in zip(state.open_trade_ids, state.proposals):
            short_call = next(leg for leg in proposal.legs if leg.call_put == "CALL" and leg.side == "SHORT")
            short_put = next(leg for leg in proposal.legs if leg.call_put == "PUT" and leg.side == "SHORT")
            decision = evaluate_expiring_strangle(spot, short_call.strike, short_put.strike)
            if first_decision is None:
                first_decision = decision
            total_realized_pnl += close_expiring_position(engine, trade_id, proposal, decision, spot, as_of_date)

        rotation_count = state.rotation_count + 1
        requires_requalification = rotation_count >= config.ETF_ROTATION_WEEKS

        qualifies = True
        if requires_requalification:
            # Rotation budget spent: rotate out unless a fresh VRP screen still
            # qualifies this ticker (per etf_premium.py §7 rotation rule).
            screen = strategy.screen_universe(as_of_date)
            passed = set(screen.loc[screen["passed"], "ticker"]) if not screen.empty else set()
            qualifies = ticker in passed
            if qualifies:
                rotation_count = 0

        strategy.state[ticker] = EtfPremiumState(rotation_count=rotation_count)

        # Try to reopen immediately (margin now freed by the close above). Roll
        # parameters are always the same static config values — never escalated
        # to "make up for" a losing week.
        new_trade_id = None
        if qualifies:
            if config.ETF_DYNAMIC_SIZING_ENABLED:
                strategy._start_dynamic_entry(engine, ticker, as_of_date)
                reopened_ids = strategy.state[ticker].open_trade_ids
                new_trade_id = reopened_ids[-1] if reopened_ids else None
            else:
                built = strategy.build_entry_proposal(ticker, as_of_date)
                if built is not None:
                    proposal, _meta = built
                    new_risk = position_risk(proposal)
                    log_margin_sequencing(engine.logger, engine, ticker, new_risk, as_of_date, mode)
                    new_trade_id = strategy.enter_position(engine, ticker, as_of_date)

        results.append(
            {
                "ticker": ticker,
                "decision": first_decision,
                "realized_pnl": total_realized_pnl,
                "reentered_trade_id": new_trade_id,
            }
        )

    return results


class EtfPremiumWithRoll:
    """
    Composes EtfPremiumStrategy's entry logic with the Friday roll/assignment-
    avoidance cycle into a single on_bar hook. etf_premium.py only ever opens a
    *new* position for a ticker with no open position; without this composition,
    a multi-day backtest run would enter one strangle per ticker and then never
    trade that ticker again, since nothing else would ever close the expiring
    position. Real scheduled deployments call these two pieces separately (see
    `paper etf run` vs `paper roll-friday` in alpha_bot_engine.py) since a
    scheduler — not a day-stepping loop — decides when Friday close happens;
    this wrapper exists for callers (chiefly backtest/engine.py) that step
    through many trading days in one run and need both handled automatically,
    every day, in the correct order (roll first, to free margin/rotation slots
    before that day's fresh entry scan).
    """

    def __init__(self, strategy: EtfPremiumStrategy, mode: str | None = None):
        self.strategy = strategy
        self.mode = mode

    def on_bar(self, engine, as_of_date) -> None:
        check_early_exits(engine, self.strategy, as_of_date, mode=self.mode or config.MODE)
        run_friday_roll(engine, self.strategy, as_of_date, mode=self.mode or config.MODE)
        self.strategy.on_bar(engine, as_of_date)
