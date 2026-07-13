"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Central choke point for every paper-mode order. Every submission passes through
this gate in order: STOP sentinel -> mode check (only 'paper' orders reach this
module at all — backtest orders are simulated entirely inside backtest/engine.py
and never call order_router) -> bankroll approval -> submit. There is no code
path here, or anywhere else in this project, that constructs a trade context
against TrdEnv.REAL; every order placed here is tagged 'paper' in the journal and
is routed to Moomoo's TrdEnv.SIMULATE paper-trading environment (see
gateway/moomoo_client.py).

`PaperEngine` implements the same fill_leg / enter_trade / exit_trade surface as
backtest.engine.BacktestEngine, so strategy modules (strategies/etf_premium.py,
strategies/earnings_premium.py) run unmodified against either engine.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import config
from execution.order_builder import build_limit_order_plan
from gateway.moomoo_client import GatewayError, MoomooClient, UsageError
from journal.trade_logger import TradeLogger
from risk import bankroll
from risk.bankroll import TradeProposal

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
    def __init__(
        self,
        client: MoomooClient,
        logger: TradeLogger,
        starting_net_liq: float,
        sleep_fn=time.sleep,
    ):
        if client.mode != "paper":
            raise ValueError("PaperEngine requires a MoomooClient constructed with mode='paper'")
        self.client = client
        self.logger = logger
        self.net_liq = starting_net_liq
        self.portfolio_open_risk = 0.0
        self.open_positions: dict[str, OpenPaperPosition] = {}
        self._sleep = sleep_fn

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

        from moomoo import TrdSide

        trd_side = TrdSide.SELL if side.upper() == "SELL" else TrdSide.BUY
        prices_to_try = [plan.initial_price] + plan.reprice_ladder

        for price in prices_to_try:
            order_id = self.client.place_order(price=price, qty=qty, code=code, trd_side=trd_side)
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
    ) -> str | None:
        if self._stop_requested():
            return None

        decision = bankroll.check_trade_risk(
            proposal, self.net_liq, self.portfolio_open_risk, logger=self.logger, mode="paper"
        )
        if not decision.approved:
            return None

        self.portfolio_open_risk += decision.risk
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
            mode="paper",
        )
        return proposal.trade_id

    def exit_trade(self, trade_id: str, exit_ts: str, exit_price: float, exit_reason: str, realized_pnl: float) -> None:
        position = self.open_positions.pop(trade_id, None)
        if position is not None:
            self.portfolio_open_risk = max(self.portfolio_open_risk - position.risk, 0.0)
        self.logger.record_exit(
            trade_id=trade_id, exit_ts=exit_ts, exit_price=exit_price, exit_reason=exit_reason, realized_pnl=realized_pnl
        )
        self.net_liq += realized_pnl
