"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Event-driven backtest loop. Steps through a list of trading dates, calling the
injected strategy's `on_bar(engine, as_of_date)` once per date. The strategy is the
same code that runs against the live gateway in paper mode — only the injected
`data_source` differs (backtest/data_loader.HistoricalDataSource vs. a live-quote
wrapper) — so strategy logic never has to know which mode it's running under.

The engine never routes through execution/order_router.py: all fills here are
simulated via backtest/fills.py and booked directly to the trade journal with
mode='backtest'. It shares the exact same risk gate (risk/bankroll.py) that paper
mode uses, so a strategy's sizing/rejection behavior is validated identically in
both modes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import config
from backtest import fills
from journal.trade_logger import TradeLogger
from risk import bankroll
from risk.bankroll import TradeProposal


@dataclass
class OpenPosition:
    proposal: TradeProposal
    risk: float
    entry_ts: str
    strategy_name: str


class BacktestEngine:
    def __init__(self, data_source, logger: TradeLogger, starting_net_liq: float):
        self.data_source = data_source
        self.logger = logger
        self.net_liq = starting_net_liq
        self.starting_net_liq = starting_net_liq
        self.portfolio_open_risk = 0.0
        self.open_positions: dict[str, OpenPosition] = {}
        self.realized_pnl_history: list[tuple[str, float]] = []  # (exit_ts, realized_pnl)
        self.stopped_early = False

    # -- kill switch ----------------------------------------------------------

    def _stop_requested(self) -> bool:
        return Path(config.STOP_SENTINEL_PATH).exists()

    # -- main loop --------------------------------------------------------------

    def run(self, strategy, trading_days: list) -> dict:
        """
        Runs `strategy.on_bar(self, as_of_date)` for each date in `trading_days`,
        in order. Stops cleanly (no new bars processed) if the STOP sentinel
        appears mid-run, matching the same kill-switch contract order_router.py
        honors in paper mode.
        """
        for as_of_date in trading_days:
            if self._stop_requested():
                self.stopped_early = True
                break
            strategy.on_bar(self, as_of_date)
        return self.summary()

    # -- execution, shared with strategy modules --------------------------------

    def fill_leg(self, mid_price: float, side: str) -> float:
        """
        Strategy-facing fill primitive. In backtest mode this is a simulated fill
        (backtest/fills.py); the paper-mode engine (execution/order_router.py)
        implements the same method signature against the live gateway, so
        strategy code calls `engine.fill_leg(...)` without knowing which mode
        it's running under.
        """
        return fills.simulate_fill(mid_price, side)

    # -- trade lifecycle, shared with strategy modules -------------------------

    def enter_trade(
        self,
        proposal: TradeProposal,
        entry_ts: str,
        strategy_name: str,
        expiration: str | None = None,
        entry_iv: float | None = None,
        entry_delta: float | None = None,
    ) -> str | None:
        """
        Runs the trade through the same bankroll gate paper mode uses. Returns the
        trade_id if approved and booked, or None if rejected (already logged by
        bankroll.check_trade_risk).
        """
        decision = bankroll.check_trade_risk(
            proposal, self.net_liq, self.portfolio_open_risk, logger=self.logger, mode="backtest"
        )
        if not decision.approved:
            return None

        self.portfolio_open_risk += decision.risk
        self.open_positions[proposal.trade_id] = OpenPosition(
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
            mode="backtest",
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
        self.realized_pnl_history.append((exit_ts, realized_pnl))

    # -- reporting --------------------------------------------------------------

    def summary(self) -> dict:
        chain_source_counts = getattr(self.data_source, "chain_source_counts", None)
        return {
            "starting_net_liq": self.starting_net_liq,
            "ending_net_liq": self.net_liq,
            "realized_pnl_total": self.net_liq - self.starting_net_liq,
            "open_positions": len(self.open_positions),
            "closed_trades": len(self.realized_pnl_history),
            "stopped_early": self.stopped_early,
            "chain_source_counts": dict(chain_source_counts) if chain_source_counts else None,
        }
