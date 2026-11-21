"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Rebuilds execution.order_router.PaperEngine and strategies.etf_premium.EtfPremiumStrategy
in-memory state from the trade journal after a process (re)start.

Why this exists: PaperEngine/EtfPremiumStrategy hold every bit of "what's
currently open" bookkeeping in plain Python attributes (open_positions,
portfolio_open_bpr, bpr_by_ticker, strategy.state[ticker].open_trade_ids/
proposals/expiration) -- nothing about it is durable across a process restart
except what's already written to the trade journal (journal/trade_logger.py).
`alpha_bot_engine.py paper daemon` keeps one process alive for as long as the
host stays up specifically so this never has to run mid-week in the common
case -- but if the daemon itself crashes or the host reboots, the next start
must not begin from an empty slate: an empty portfolio_open_bpr would let the
BPR headroom cap (risk/position_sizing.py) approve new entries as if nothing
were already open, and an empty strategy.state would try to open a *second*
position for every ticker that already has one live.

What this can and can't reconstruct faithfully:
  - portfolio_open_bpr / bpr_by_ticker / net_liq: exact -- bpr and
    realized_pnl are both persisted precisely.
  - Each open position's legs (call_put/side/strike/qty): exact, IF the
    row has legs_json (added alongside this module; older rows, or any
    written before this feature existed, only have the lossy bare-`strikes`
    column and are skipped -- see _load_open_positions below).
  - portfolio_open_risk (the softer MAX_RISK_PER_TRADE_PCT/
    MAX_PORTFOLIO_ALLOCATION_PCT gate, not the hard BPR cap): approximated
    using the same per-structure convention risk/position_sizing.py's
    size_dynamic_entry already uses (bpr itself for iron condors, since bpr
    IS max_theoretical_loss there; credit_received * (STOP_LOSS_MULTIPLE_OF_CREDIT
    - 1) for naked strangles) rather than risk.bankroll.position_risk's exact
    stress-scenario formula, which needs underlying_price/stdev_move at entry
    time -- neither is persisted. Close enough for a risk gate that's already
    a secondary check behind the BPR cap; not bit-for-bit identical.
  - EtfPremiumState.rotation_count: NOT reconstructed (not persisted) --
    resets to 0 for every recovered ticker. A ticker may get a few "extra"
    Friday rolls before ETF_ROTATION_WEEKS forces requalification post-restart.
    Low-severity, documented rather than solved with more schema.
  - A TranchePlan already in progress (some tranches booked, more scheduled
    for later days) is NOT resumed -- the tranches already entered are
    recovered normally (they're already booked trades in the journal), but
    any remaining, not-yet-entered tranches of that plan are abandoned. The
    ticker is simply eligible for a fresh VRP-driven entry once its current
    position closes.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime

import config
from journal.trade_logger import TradeLogger
from risk.bankroll import Leg, TradeProposal

logger = logging.getLogger(__name__)


@dataclass
class RecoverySummary:
    net_liq: float
    positions_recovered: int
    positions_skipped_no_legs: int
    tickers_recovered: list[str]


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def _position_risk_proxy(structure: str, credit_received: float, bpr: float) -> float:
    """Mirrors risk/position_sizing.py::size_dynamic_entry's own risk-unit convention -- see module docstring."""
    if structure == "iron_condor":
        return bpr
    return max(credit_received * (config.STOP_LOSS_MULTIPLE_OF_CREDIT - 1.0), 0.0)


def rebuild_paper_state(engine, strategy, logger_: TradeLogger, starting_net_liq: float) -> RecoverySummary:
    """
    Call once, immediately after constructing a fresh PaperEngine/
    EtfPremiumStrategy pair, before the first on_bar/check_early_exits/
    run_friday_roll call of a (re)started process. Mutates `engine` and
    `strategy` in place; safe to call against a brand-new journal with no
    paper trades at all (returns net_liq=starting_net_liq, 0 positions).
    """
    all_trades = logger_.get_trades(mode="paper")
    closed = all_trades[all_trades["exit_ts"].notna()] if not all_trades.empty else all_trades
    realized_total = float(closed["realized_pnl"].fillna(0.0).sum()) if not closed.empty else 0.0
    engine.net_liq = starting_net_liq + realized_total

    open_trades = logger_.get_open_trades(mode="paper")
    recovered = 0
    skipped = 0
    tickers: list[str] = []

    for _, row in open_trades.iterrows():
        legs_json = row.get("legs_json")
        if not legs_json or (isinstance(legs_json, float) and legs_json != legs_json):  # NaN-safe (pandas reads NULL as NaN)
            logger.warning(
                "Skipping recovery of trade_id=%s (%s): no legs_json on this row -- "
                "written before state recovery existed, or by a caller that didn't pass legs.",
                row["trade_id"], row["underlying"],
            )
            skipped += 1
            continue

        leg_dicts = json.loads(legs_json)
        legs = [Leg(call_put=d["call_put"], side=d["side"], strike=d["strike"], qty=d["qty"]) for d in leg_dicts]
        credit_received = float(row.get("credit_received") or 0.0)
        bpr = float(row.get("bpr") or 0.0)
        structure = row["structure"]

        proposal = TradeProposal(
            trade_id=row["trade_id"],
            strategy=row["strategy"],
            underlying=row["underlying"],
            structure=structure,
            underlying_price=0.0,  # not persisted -- unused by check_early_exits/run_friday_roll, see module docstring
            legs=legs,
            credit_received=credit_received,
            size_multiplier=float(row.get("size_multiplier") or 1.0),
            bpr=bpr,
        )
        risk = _position_risk_proxy(structure, credit_received, bpr)
        engine.adopt_open_position(proposal, risk=risk, entry_ts=row["entry_ts"], strategy_name=row["strategy"])

        ticker = row["underlying"]
        if ticker not in strategy.state:
            # A recovered trade for a ticker no longer in config.ETF_BASKET
            # (e.g. dropped by screen-outliers since this position was opened)
            # -- still track it so it gets closed out normally, just not
            # re-entered.
            from strategies.etf_premium import EtfPremiumState

            strategy.state[ticker] = EtfPremiumState()
        state = strategy.state[ticker]
        state.open_trade_ids.append(row["trade_id"])
        state.proposals.append(proposal)
        if row.get("expiration"):
            state.expiration = _to_date(row["expiration"])
        state.entry_date = _to_date(row["entry_ts"])

        recovered += 1
        if ticker not in tickers:
            tickers.append(ticker)

    return RecoverySummary(
        net_liq=engine.net_liq,
        positions_recovered=recovered,
        positions_skipped_no_legs=skipped,
        tickers_recovered=tickers,
    )
