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

import uuid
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
        # One run_id per BacktestEngine instantiation -- i.e. one per `backtest
        # etf`/`backtest earnings` CLI invocation -- stamped on every trade this
        # engine books (see enter_trade). Lets journal/trade_logger.get_trades
        # (and TradeLogger.get_run_ids) distinguish this evaluation from any
        # other backtest run that happens to share the same trading-day window,
        # since the journal file persists across CLI invocations and otherwise
        # accumulates every run's trades indistinguishably. Paper trading
        # (execution/order_router.PaperEngine) deliberately never sets this --
        # paper trades are meant to accumulate continuously across many
        # separate invocations, not be scoped to one isolated evaluation.
        self.run_id = uuid.uuid4().hex[:12]
        self.net_liq = starting_net_liq
        self.starting_net_liq = starting_net_liq
        self.portfolio_open_risk = 0.0
        self.portfolio_open_bpr = 0.0  # aggregate BPR across open positions (risk/position_sizing.py); 0.0 unless dynamic sizing is enabled
        self.peak_portfolio_bpr_pct_of_nav = 0.0  # peak of (portfolio_open_bpr / net_liq), tracked AT THE MOMENT each
        # entry happens (see enter_trade) -- NOT a peak dollar amount divided by starting_net_liq at the end. That
        # older approach silently overstated this metric by NAV growth: if net_liq had grown 3-4x by the time the
        # real peak BPR dollar amount occurred, dividing by the ORIGINAL starting NAV instead of the NAV at that
        # moment could report e.g. 150-180% utilization for a position that was actually ~40-50% of contemporaneous
        # NAV -- the actual entry-time sizing checks (risk/position_sizing.py) always use current net_liq, so this
        # was a reporting bug, not evidence the sizing caps were being violated in real time.
        self.bpr_by_ticker: dict[str, float] = {}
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
        baseline_iv: float | None = None,
        implied_move_pct: float | None = None,
        entry_underlying_price: float | None = None,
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
        self.portfolio_open_bpr += proposal.bpr
        current_bpr_pct_of_nav = (self.portfolio_open_bpr / self.net_liq) if self.net_liq > 0 else 0.0
        self.peak_portfolio_bpr_pct_of_nav = max(self.peak_portfolio_bpr_pct_of_nav, current_bpr_pct_of_nav)
        self.bpr_by_ticker[proposal.underlying] = self.bpr_by_ticker.get(proposal.underlying, 0.0) + proposal.bpr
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
            bpr=proposal.bpr,
            run_id=self.run_id,
            mode="backtest",
            baseline_iv=baseline_iv,
            implied_move_pct=implied_move_pct,
            entry_underlying_price=entry_underlying_price,
        )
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
        self.realized_pnl_history.append((exit_ts, realized_pnl))

    # -- reporting --------------------------------------------------------------

    def summary(self) -> dict:
        chain_source_counts = getattr(self.data_source, "chain_source_counts", None)
        return {
            "run_id": self.run_id,
            "starting_net_liq": self.starting_net_liq,
            "ending_net_liq": self.net_liq,
            "realized_pnl_total": self.net_liq - self.starting_net_liq,
            "open_positions": len(self.open_positions),
            "closed_trades": len(self.realized_pnl_history),
            "stopped_early": self.stopped_early,
            "chain_source_counts": dict(chain_source_counts) if chain_source_counts else None,
            "ending_portfolio_bpr_pct_of_nav": (self.portfolio_open_bpr / self.net_liq) if self.net_liq else 0.0,
            "peak_portfolio_bpr_pct_of_nav": self.peak_portfolio_bpr_pct_of_nav,
        }
