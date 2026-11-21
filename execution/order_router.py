"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Central choke point for every paper-mode order. Every submission passes through
this gate in order: STOP sentinel -> mode check (only 'paper' orders reach this
module at all — backtest orders are simulated entirely inside backtest/engine.py
and never call order_router) -> bankroll approval -> submit. There is no code
path here, or anywhere else in this project, that constructs a trade context
against a real-money environment; every order placed here is tagged 'paper' in
the journal and is routed to whichever paper-trading gateway `client` wraps
(gateway/moomoo_client.py's TrdEnv.SIMULATE, or gateway/ibkr_client.py's IB
Gateway/TWS paper port) — this module itself never imports a broker SDK
directly, only calling client.place_order(..., side="BUY"|"SELL") and reading
back client.order_list_query()'s broker-agnostic order_status/order_id shape,
so it works unmodified against either client.

`PaperEngine` implements the same fill_leg / enter_trade / exit_trade surface as
backtest.engine.BacktestEngine, so strategy modules (strategies/etf_premium.py,
strategies/earnings_premium.py) run unmodified against either engine.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from execution.order_builder import build_limit_order_plan
from gateway.moomoo_client import GatewayError, UsageError
from journal.trade_logger import TradeLogger
from risk import bankroll
from risk.bankroll import TradeProposal

logger = logging.getLogger(__name__)

_FILLED_STATUS = "FILLED_ALL"


class StopRequested(Exception):
    """Raised when the STOP sentinel is present at the moment an order would be submitted."""


@dataclass
class OpenPaperPosition:
    proposal: TradeProposal
    risk: float
    entry_ts: str
    strategy_name: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _find_order(order_list: list[dict], order_id: str) -> dict | None:
    for order in order_list:
        if order.get("order_id") == order_id:
            return order
    return None


def _is_filled(order_list: list[dict], order_id: str) -> bool:
    order = _find_order(order_list, order_id)
    return order is not None and order.get("order_status") == _FILLED_STATUS


class PaperEngine:
    # Deliberately never passes run_id to logger.record_entry (see enter_trade
    # below) -- unlike backtest.engine.BacktestEngine, where one run_id scopes
    # one isolated CLI evaluation, paper trading is meant to accumulate
    # continuously across many separate invocations over time, so there's no
    # single "run" to tag it with; those rows keep run_id NULL in the journal.
    def __init__(
        self,
        client: Any,
        logger: TradeLogger,
        starting_net_liq: float,
        sleep_fn=time.sleep,
        notifier: Any | None = None,
    ):
        """
        `client` is any broker client exposing the shared paper-trading surface
        (unlock_trade/is_unlocked, place_order/order_list_query/cancel_order,
        get_market_snapshot/get_option_chain) -- gateway/moomoo_client.MoomooClient
        or gateway/ibkr_client.IBKRClient, both constructed with mode='paper'.
        This module deliberately doesn't import either concretely, so it never
        has to change when a new broker client is added.

        `notifier`, if given, gets a per-trade email via its notify_entry/
        notify_exit methods (see alerts/notifier.py) -- optional and silent by
        default (None) so every existing caller/test that doesn't pass one is
        unaffected.
        """
        if client.mode != "paper":
            raise ValueError("PaperEngine requires a broker client constructed with mode='paper'")
        self.client = client
        self.logger = logger
        self.notifier = notifier
        self.net_liq = starting_net_liq
        self.portfolio_open_risk = 0.0
        self.portfolio_open_bpr = 0.0  # mirrors backtest.engine.BacktestEngine -- see risk/position_sizing.py
        self.peak_portfolio_bpr_pct_of_nav = 0.0  # peak of (portfolio_open_bpr / net_liq) at the moment of each
        # entry -- see backtest/engine.py's BacktestEngine for why this must be tracked as a ratio at entry time,
        # not a peak dollar amount divided by starting NAV after the fact.
        self.bpr_by_ticker: dict[str, float] = {}
        self.open_positions: dict[str, OpenPaperPosition] = {}
        self._sleep = sleep_fn

    # -- state recovery (see execution/state_recovery.py) ----------------------

    def adopt_open_position(self, proposal: TradeProposal, risk: float, entry_ts: str, strategy_name: str) -> None:
        """
        Registers an already-open position (reconstructed from the trade
        journal, not a fresh proposal) into this engine's running bookkeeping
        -- unlike enter_trade, this never re-runs bankroll.check_trade_risk
        (the position was already approved and booked in a prior process) and
        never calls logger.record_entry (it's already in the journal). Used
        exclusively by execution/state_recovery.py to rebuild
        portfolio_open_bpr/bpr_by_ticker/open_positions after a restart so the
        BPR headroom cap (risk/position_sizing.py) sees the true picture on
        the very first entry decision it makes post-restart, not an empty slate.
        """
        self.portfolio_open_risk += risk
        self.portfolio_open_bpr += proposal.bpr
        current_bpr_pct_of_nav = (self.portfolio_open_bpr / self.net_liq) if self.net_liq > 0 else 0.0
        self.peak_portfolio_bpr_pct_of_nav = max(self.peak_portfolio_bpr_pct_of_nav, current_bpr_pct_of_nav)
        self.bpr_by_ticker[proposal.underlying] = self.bpr_by_ticker.get(proposal.underlying, 0.0) + proposal.bpr
        self.open_positions[proposal.trade_id] = OpenPaperPosition(
            proposal=proposal, risk=risk, entry_ts=entry_ts, strategy_name=strategy_name
        )

    # -- kill switch ----------------------------------------------------------

    def _stop_requested(self) -> bool:
        return Path(config.STOP_SENTINEL_PATH).exists()

    # -- execution --------------------------------------------------------------

    def fill_leg(self, mid_price: float, side: str, code: str | None = None, qty: int = 1) -> float:
        """
        Places a mid-point limit order for `code` and, if unfilled after
        ORDER_TIMEOUT_SECONDS, reprices per the bounded ladder in
        execution/order_builder.py up to MAX_REPRICE_ATTEMPTS times. Cancels and
        logs as unfilled (raising GatewayError) rather than chasing to a market
        order. When `code` is omitted, no real order is placed — this returns
        the mid-point price only, for pricing-preview/dry-run call sites.
        """
        if self._stop_requested():
            raise StopRequested("STOP sentinel present; no new orders will be placed")

        plan = build_limit_order_plan(mid_price, mid_price, side)
        if code is None:
            return plan.initial_price

        if not self.client.is_unlocked:
            self.client.unlock_trade()

        prices_to_try = [plan.initial_price] + plan.reprice_ladder

        for price in prices_to_try:
            order_id = self.client.place_order(price=price, qty=qty, code=code, side=side.upper())
            self._sleep(config.ORDER_TIMEOUT_SECONDS)
            orders = self.client.order_list_query(code=code)
            if _is_filled(orders, order_id):
                return price
            try:
                self.client.cancel_order(order_id=order_id, qty=qty, price=price)
            except GatewayError:
                pass  # order already reached a terminal state; nothing to cancel

        self.logger.record_decision(
            decision_type="order_unfilled",
            inputs={"code": code, "side": side, "attempts": len(prices_to_try), "final_price": prices_to_try[-1]},
            outcome="cancelled:unfilled",
            mode="paper",
            ts=_now_iso(),
        )
        raise GatewayError(f"Order for {code!r} unfilled after {len(prices_to_try)} attempts; never chased to market")

    # -- trade lifecycle (mirrors backtest.engine.BacktestEngine) --------------

    def enter_trade(
        self,
        proposal: TradeProposal,
        entry_ts: str,
        strategy_name: str,
        expiration: str | None = None,
        entry_iv: float | None = None,
        entry_delta: float | None = None,
        baseline_iv: float | None = None,
        implied_move_pct: float | None = None,
        entry_underlying_price: float | None = None,
    ) -> str | None:
        if self._stop_requested():
            return None

        decision = bankroll.check_trade_risk(
            proposal, self.net_liq, self.portfolio_open_risk, logger=self.logger, mode="paper"
        )
        if not decision.approved:
            return None

        self.portfolio_open_risk += decision.risk
        self.portfolio_open_bpr += proposal.bpr
        current_bpr_pct_of_nav = (self.portfolio_open_bpr / self.net_liq) if self.net_liq > 0 else 0.0
        self.peak_portfolio_bpr_pct_of_nav = max(self.peak_portfolio_bpr_pct_of_nav, current_bpr_pct_of_nav)
        self.bpr_by_ticker[proposal.underlying] = self.bpr_by_ticker.get(proposal.underlying, 0.0) + proposal.bpr
        self.open_positions[proposal.trade_id] = OpenPaperPosition(
            proposal=proposal, risk=decision.risk, entry_ts=entry_ts, strategy_name=strategy_name
        )
        self.logger.record_entry(
            trade_id=proposal.trade_id,
            strategy=strategy_name,
            underlying=proposal.underlying,
            structure=proposal.structure,
            entry_ts=entry_ts,
            expiration=expiration,
            strikes=[leg.strike for leg in proposal.legs],
            entry_iv=entry_iv,
            entry_delta=entry_delta,
            credit_received=proposal.credit_received,
            size_multiplier=proposal.size_multiplier,
            bpr=proposal.bpr,
            mode="paper",
            legs=[
                {"call_put": leg.call_put, "side": leg.side, "strike": leg.strike, "qty": leg.qty}
                for leg in proposal.legs
            ],
            baseline_iv=baseline_iv,
            implied_move_pct=implied_move_pct,
            entry_underlying_price=entry_underlying_price,
        )
        if self.notifier is not None:
            try:
                self.notifier.notify_entry(proposal, entry_ts=entry_ts)
            except Exception:  # noqa: BLE001 - an alert failure must never abort a real trade
                logger.warning("notifier.notify_entry failed for trade_id=%s", proposal.trade_id, exc_info=True)
        return proposal.trade_id

    def exit_trade(self, trade_id: str, exit_ts: str, exit_price: float, exit_reason: str, realized_pnl: float) -> None:
        position = self.open_positions.pop(trade_id, None)
        if position is not None:
            self.portfolio_open_risk = max(self.portfolio_open_risk - position.risk, 0.0)
            bpr = position.proposal.bpr
            self.portfolio_open_bpr = max(self.portfolio_open_bpr - bpr, 0.0)
            ticker = position.proposal.underlying
            self.bpr_by_ticker[ticker] = max(self.bpr_by_ticker.get(ticker, 0.0) - bpr, 0.0)
        self.logger.record_exit(
            trade_id=trade_id, exit_ts=exit_ts, exit_price=exit_price, exit_reason=exit_reason, realized_pnl=realized_pnl
        )
        self.net_liq += realized_pnl
        if self.notifier is not None:
            try:
                self.notifier.notify_exit(
                    trade_id=trade_id,
                    underlying=position.proposal.underlying if position is not None else None,
                    exit_reason=exit_reason,
                    realized_pnl=realized_pnl,
                )
            except Exception:  # noqa: BLE001 - an alert failure must never abort a real trade
                logger.warning("notifier.notify_exit failed for trade_id=%s", trade_id, exc_info=True)
