"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

ETF Premium Strategy: VRP harvesting via weekly delta-20 strangles on a
user-configured ETF basket (config.ETF_BASKET — no ticker list is bundled or
recommended by this project). This module contains only entry logic; closing an
expiring position and opening the next weekly strangle is risk/friday_roll.py's
job, which calls back into `EtfPremiumStrategy.enter_position` to do so with
identical entry rules.

This strategy is shared, unmodified, between backtest and paper mode: it is handed
an `engine` (BacktestEngine or the paper execution engine) and a `data_source`
(HistoricalDataSource or LiveDataSource) that expose the same method shapes, and
never branches on which one it was given.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import config
from backtest.data_loader import IV_PROXY_SYMBOL_MAP
from gateway.chain_parser import select_by_delta
from strategies import vrp_screen
from risk.bankroll import Leg, TradeProposal

logger = logging.getLogger(__name__)


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def next_weekly_expiration(as_of_date, target_dte: int | None = None, tolerance_days: int | None = None) -> date:
    """
    Finds the Friday expiration closest to `target_dte` calendar days out from
    `as_of_date`, constrained to +/- `tolerance_days`. Falls back to the nearest
    Friday on/after the target date if none falls within tolerance.
    """
    as_of_date = _to_date(as_of_date)
    target_dte = config.ETF_TARGET_DTE if target_dte is None else target_dte
    tolerance = config.ETF_DTE_TOLERANCE_DAYS if tolerance_days is None else tolerance_days

    candidate_dte = target_dte
    best, best_diff = None, None
    for offset in range(-tolerance, tolerance + 1):
        d = as_of_date + timedelta(days=candidate_dte + offset)
        if d.weekday() == 4:  # Friday
            diff = abs(offset)
            if best is None or diff < best_diff:
                best, best_diff = d, diff
    if best is not None:
        return best

    fallback = as_of_date + timedelta(days=target_dte)
    offset_to_friday = (4 - fallback.weekday()) % 7
    return fallback + timedelta(days=offset_to_friday)


@dataclass
class EtfPremiumState:
    open_trade_id: str | None = None
    entry_date: date | None = None
    expiration: date | None = None
    proposal: TradeProposal | None = None
    rotation_count: int = 0


class EtfPremiumStrategy:
    def __init__(self, data_source, contract_multiplier: float = 100.0):
        self.data_source = data_source
        self.contract_multiplier = contract_multiplier
        self.state: dict[str, EtfPremiumState] = {t: EtfPremiumState() for t in config.ETF_BASKET}

    # -- screening ------------------------------------------------------------

    def screen_universe(self, as_of_date):
        price_data, iv_data = {}, {}
        for ticker in config.ETF_BASKET:
            if ticker not in IV_PROXY_SYMBOL_MAP:
                # Tickers with no configured IV proxy (see IV_PROXY_SYMBOL_MAP)
                # have no IV cache file to load — get_iv_series would raise
                # DataNotFoundError. Skip them here rather than crash the whole
                # universe screen over one unconfigured ticker.
                logger.debug(
                    "Skipping ticker from universe screen due to missing IV configuration: %s", ticker
                )
                continue
            price_data[ticker] = self.data_source.get_price_series(ticker)
            iv_data[ticker] = self.data_source.get_iv_series(ticker)
        return vrp_screen.run_screen(price_data, iv_data, as_of_date=as_of_date)

    # -- entry construction -----------------------------------------------------

    def build_entry_proposal(self, ticker: str, as_of_date) -> tuple[TradeProposal, dict] | None:
        as_of_date = _to_date(as_of_date)
        expiration = next_weekly_expiration(as_of_date)
        spot = self.data_source.get_spot(ticker, as_of_date)
        chain = self.data_source.get_chain(ticker, expiration, as_of_date)
        if chain.empty:
            return None

        call_row = select_by_delta(chain, config.ETF_TARGET_DELTA, "CALL")
        put_row = select_by_delta(chain, config.ETF_TARGET_DELTA, "PUT")
        if call_row is None or put_row is None:
            return None

        # Liquidity is only checked against real (HISTORICAL/live) quotes. A
        # Black-Scholes MODELED chain has no open interest/volume to report — it's
        # None by construction (see backtest/data_loader.py) — so there's nothing
        # honest to gate on; enforcing a real-world liquidity minimum against a
        # purely theoretical price would just make every backtest without a real
        # chain vendor untradeable.
        if str(call_row.get("source")) != "MODELED":
            for row in (call_row, put_row):
                oi = row.get("open_interest")
                vol = row.get("volume")
                if oi is None or oi < config.ETF_MIN_OPEN_INTEREST:
                    return None
                if vol is None or vol < config.ETF_MIN_VOLUME:
                    return None

        legs = [
            Leg(call_put="CALL", side="SHORT", strike=float(call_row["strike"]), qty=1),
            Leg(call_put="PUT", side="SHORT", strike=float(put_row["strike"]), qty=1),
        ]

        dte = max((expiration - as_of_date).days, 1)
        realized_vol_series = vrp_screen.realized_vol(
            self.data_source.get_price_series(ticker), window=config.REALIZED_VOL_WINDOW_DAYS
        )
        as_of_ts = None
        trimmed = realized_vol_series[realized_vol_series.index <= _pd_timestamp(as_of_date)]
        ann_vol = float(trimmed.dropna().iloc[-1]) if not trimmed.dropna().empty else 0.0
        stdev_move = spot * ann_vol * (dte / 252.0) ** 0.5

        proposal = TradeProposal(
            trade_id=f"etf_premium-{ticker}-{expiration.isoformat()}",
            strategy="etf_premium",
            underlying=ticker,
            structure="short_strangle",
            underlying_price=spot,
            legs=legs,
            credit_received=0.0,  # filled in by enter_position() once fills are simulated/executed
            stdev_move=stdev_move,
            contract_multiplier=self.contract_multiplier,
        )
        meta = {
            "expiration": expiration,
            "call_row": call_row,
            "put_row": put_row,
            "entry_delta": config.ETF_TARGET_DELTA,
        }
        return proposal, meta

    def enter_position(self, engine, ticker: str, as_of_date) -> str | None:
        as_of_date = _to_date(as_of_date)
        built = self.build_entry_proposal(ticker, as_of_date)
        if built is None:
            return None
        proposal, meta = built

        call_credit = engine.fill_leg(float(meta["call_row"]["mid"]), "SELL")
        put_credit = engine.fill_leg(float(meta["put_row"]["mid"]), "SELL")
        proposal.credit_received = (call_credit + put_credit) * self.contract_multiplier

        entry_iv = float((meta["call_row"]["iv"] + meta["put_row"]["iv"]) / 2)
        trade_id = engine.enter_trade(
            proposal,
            entry_ts=as_of_date.isoformat(),
            strategy_name="etf_premium",
            expiration=meta["expiration"].isoformat(),
            entry_iv=entry_iv,
            entry_delta=meta["entry_delta"],
        )
        if trade_id is None:
            return None

        state = self.state.setdefault(ticker, EtfPremiumState())
        state.open_trade_id = trade_id
        state.entry_date = as_of_date
        state.expiration = meta["expiration"]
        state.proposal = proposal
        return trade_id

    # -- daily loop hook ----------------------------------------------------------

    def on_bar(self, engine, as_of_date) -> None:
        as_of_date = _to_date(as_of_date)
        screen = self.screen_universe(as_of_date)
        passed = set(screen.loc[screen["passed"], "ticker"]) if not screen.empty else set()

        for ticker in config.ETF_BASKET:
            state = self.state.setdefault(ticker, EtfPremiumState())
            if state.open_trade_id is not None:
                continue  # position management/rolling is risk/friday_roll.py's job
            if ticker not in passed:
                continue
            if state.rotation_count >= config.ETF_ROTATION_WEEKS:
                # re-qualified via this bar's fresh screen (ticker is in `passed`)
                state.rotation_count = 0
            self.enter_position(engine, ticker, as_of_date)


def _pd_timestamp(d: date):
    import pandas as pd

    return pd.Timestamp(d)
