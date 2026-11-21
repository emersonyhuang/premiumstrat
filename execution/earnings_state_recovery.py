"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Rebuilds execution.order_router.PaperEngine and strategies.earnings_premium.
EarningsPremiumStrategy in-memory state from the trade journal after a process
(re)start -- the earnings-strategy counterpart to execution/state_recovery.py,
which is hardcoded to strategies.etf_premium.EtfPremiumStrategy's different
internal state shape and does not work for EarningsPremiumStrategy at all
(live-verified 2026-07-29: confirmed while wiring up paper trading for the
first time -- every invocation of `paper earnings run` was silently starting
from an empty strategy.open_positions every single time).

Why this exists: EarningsPremiumStrategy holds every bit of "what's currently
open" bookkeeping in plain Python attributes (open_positions,
cumulative_bpr_by_ticker/cumulative_bpr_total/cumulative_trade_count,
cumulative_realized_pnl_by_ticker/cumulative_realized_pnl_total) -- nothing
about it is durable across a process restart except what's already written to
the trade journal. Unlike the ETF strategy, this project has no long-running
`paper daemon` equivalent for earnings premium -- every invocation of
`paper earnings run` is a fresh, separate process, so recovery isn't an edge
case here, it's the NORMAL path every single run must go through correctly.

Without this:
  - An already-open earnings straddle would be completely invisible to the
    next run's _manage_exits -- never checked for a breach/IV-crush/time-stop
    exit, just sitting open in the real paper account forever, with the bot
    having no memory it exists.
  - engine.portfolio_open_bpr/bpr_by_ticker would start at zero, letting the
    BPR headroom cap (risk/position_sizing.py) approve new entries as though
    nothing were already open.
  - strategy.cumulative_bpr_total/cumulative_trade_count/cumulative_realized_
    pnl_total would all reset to zero every run, permanently disabling
    risk.position_sizing.concentration_capped_qty/profit_capped_qty -- see
    config.EARNINGS_CONCENTRATION_CAP_MIN_TRADES's bootstrap gate, which would
    never be satisfied within a single one-shot invocation.

What this can and can't reconstruct faithfully:
  - portfolio_open_bpr / bpr_by_ticker / net_liq: exact, same convention as
    execution/state_recovery.py's ETF version -- bpr and realized_pnl are
    both persisted precisely. Computed across ALL paper trades regardless of
    strategy (net_liq/BPR are portfolio-wide, shared-bankroll concepts), not
    just earnings_premium ones, in case both strategies ever share one
    account/journal.
  - Each open earnings position's legs, baseline_iv, implied_move_pct,
    entry_underlying_price: exact, IF the row has legs_json AND all three of
    the newer columns (added alongside this module -- see journal/trade_
    logger.py's _migrate_add_earnings_state_columns). A row missing any of
    these (written before this migration, or by any caller that didn't pass
    them) is skipped, not guessed at -- same discipline execution/
    state_recovery.py already established for legs_json.
  - cumulative_bpr_by_ticker/cumulative_bpr_total/cumulative_trade_count: exact,
    summed from every earnings_premium trade (open + closed) with a bpr value
    -- these don't need legs_json, so they recover even for older/incomplete rows.
  - cumulative_realized_pnl_by_ticker/cumulative_realized_pnl_total: exact,
    summed from every CLOSED earnings_premium trade's realized_pnl.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from json import loads as _json_loads

import pandas as pd

import config
from journal.trade_logger import TradeLogger
from risk.bankroll import Leg, TradeProposal

logger = logging.getLogger(__name__)


@dataclass
class EarningsRecoverySummary:
    net_liq: float
    positions_recovered: int
    positions_skipped_incomplete: int
    tickers_recovered: list[str]
    cumulative_trade_count: int


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def _position_risk_proxy(structure: str, credit_received: float, bpr: float) -> float:
    """
    Identical to execution/state_recovery.py's helper of the same name --
    duplicated rather than imported since that module's function is private
    by convention (leading underscore) and this journal can, in principle,
    hold both strategies' trades side by side (get_open_trades isn't
    strategy-scoped -- see this module's docstring). Earnings positions can
    fall into either branch now that EARNINGS_STRUCTURE="iron_condor" is
    supported (see strategies/earnings_premium.py's enter_position, which
    sets `bpr` to the real max_theoretical_loss for that structure the same
    way strategies/etf_premium.py already does) -- the naked/credit-based
    branch below still applies to "strangle"/"straddle" earnings positions.
    """
    if structure == "iron_condor":
        return bpr
    return max(credit_received * (config.STOP_LOSS_MULTIPLE_OF_CREDIT - 1.0), 0.0)


def rebuild_paper_state_earnings(engine, strategy, logger_: TradeLogger, starting_net_liq: float) -> EarningsRecoverySummary:
    """
    Call once, immediately after constructing a fresh PaperEngine/
    EarningsPremiumStrategy pair, before the first on_bar call of a (re)started
    process. Mutates `engine` and `strategy` in place; safe to call against a
    brand-new journal with no paper trades at all (returns net_liq=
    starting_net_liq, 0 positions).
    """
    from strategies.earnings_premium import EarningsPosition

    all_trades = logger_.get_trades(mode="paper")
    closed = all_trades[all_trades["exit_ts"].notna()] if not all_trades.empty else all_trades
    realized_total = float(closed["realized_pnl"].fillna(0.0).sum()) if not closed.empty else 0.0
    engine.net_liq = starting_net_liq + realized_total

    earnings_trades = all_trades[all_trades["strategy"] == "earnings_premium"] if not all_trades.empty else all_trades
    for _, row in earnings_trades.iterrows():
        bpr = float(row.get("bpr") or 0.0)
        ticker = row["underlying"]
        strategy.cumulative_bpr_by_ticker[ticker] = strategy.cumulative_bpr_by_ticker.get(ticker, 0.0) + bpr
        strategy.cumulative_bpr_total += bpr
        strategy.cumulative_trade_count += 1
        if pd.notna(row.get("exit_ts")):
            realized_pnl = float(row.get("realized_pnl") or 0.0)
            strategy.cumulative_realized_pnl_by_ticker[ticker] = (
                strategy.cumulative_realized_pnl_by_ticker.get(ticker, 0.0) + realized_pnl
            )
            strategy.cumulative_realized_pnl_total += realized_pnl

    open_trades = logger_.get_open_trades(mode="paper")
    recovered = 0
    skipped = 0
    tickers: list[str] = []

    for _, row in open_trades.iterrows():
        legs_json = row.get("legs_json")
        has_legs = bool(legs_json) and not (isinstance(legs_json, float) and pd.isna(legs_json))

        proposal = None
        if has_legs:
            leg_dicts = _json_loads(legs_json)
            legs = [Leg(call_put=d["call_put"], side=d["side"], strike=d["strike"], qty=d["qty"]) for d in leg_dicts]
            credit_received = float(row.get("credit_received") or 0.0)
            bpr = float(row.get("bpr") or 0.0)
            proposal = TradeProposal(
                trade_id=row["trade_id"],
                strategy=row["strategy"],
                underlying=row["underlying"],
                structure=row["structure"],
                underlying_price=float(row["entry_underlying_price"]) if pd.notna(row.get("entry_underlying_price")) else 0.0,
                legs=legs,
                credit_received=credit_received,
                size_multiplier=float(row.get("size_multiplier") or 1.0),
                bpr=bpr,
            )
            risk = _position_risk_proxy(row["structure"], credit_received, bpr)
            engine.adopt_open_position(proposal, risk=risk, entry_ts=row["entry_ts"], strategy_name=row["strategy"])

        if row["strategy"] != "earnings_premium":
            continue

        missing_fields = not has_legs or any(
            pd.isna(row.get(col)) for col in ("baseline_iv", "implied_move_pct", "entry_underlying_price", "expiration")
        )
        if missing_fields:
            logger.warning(
                "Skipping recovery of earnings trade_id=%s (%s): missing legs_json or baseline_iv/"
                "implied_move_pct/entry_underlying_price/expiration -- written before state recovery "
                "existed, or by a caller that didn't pass them.",
                row["trade_id"], row["underlying"],
            )
            skipped += 1
            continue

        ticker = row["underlying"]
        strategy.open_positions[ticker] = EarningsPosition(
            trade_id=row["trade_id"],
            ticker=ticker,
            entry_date=_to_date(row["entry_ts"]),
            expiration=_to_date(row["expiration"]),
            proposal=proposal,
            baseline_iv=float(row["baseline_iv"]),
            implied_move_pct=float(row["implied_move_pct"]),
            entry_underlying_price=float(row["entry_underlying_price"]),
        )
        recovered += 1
        tickers.append(ticker)

    return EarningsRecoverySummary(
        net_liq=engine.net_liq,
        positions_recovered=recovered,
        positions_skipped_incomplete=skipped,
        tickers_recovered=tickers,
        cumulative_trade_count=strategy.cumulative_trade_count,
    )
