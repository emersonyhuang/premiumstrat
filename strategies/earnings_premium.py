"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Earnings Premium Strategy: event-window delta-neutral short straddles/strangles
capturing IV crush around confirmed earnings announcements. Diversified across many
uncorrelated names in a given earnings window, sized small per name.

The exit-rule branching (hold-for-crush vs. immediate breach-exit vs. IV-crush exit
vs. hard time-stop) is implemented as pure, mode-independent decision functions so
it can be exercised precisely in tests. The daily on_bar loop below drives those
functions with end-of-day data, which is a coarse proxy for the spec's intraday
polling cadence (final-N-minutes entry, sub-hour IV crush checks) — a real paper or
live deployment should drive `decide_exit` from intraday snapshots instead of
`on_bar`'s once-a-day granularity.

`EarningsCalendarProvider` is deliberately left as a stub: this project does not
assume any specific paid earnings-calendar vendor. Wire `get_earnings_tonight` to
your own data source.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

import config
from gateway.chain_parser import select_by_delta
from risk.bankroll import Leg, TradeProposal


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


# -- earnings calendar interface (user-supplied) --------------------------------


class EarningsCalendarProvider(ABC):
    @abstractmethod
    def get_earnings_tonight(self, as_of_date) -> list[str]:
        """Tickers with a confirmed earnings event between today's close and tomorrow's open."""


class StubEarningsCalendarProvider(EarningsCalendarProvider):
    """No-op provider; wire a real one via a calendar dict or your own data source."""

    def __init__(self, calendar: dict[date, list[str]] | None = None):
        self.calendar = calendar or {}

    def get_earnings_tonight(self, as_of_date) -> list[str]:
        return list(self.calendar.get(_to_date(as_of_date), []))


# -- pure decision functions (unit-tested independently of on_bar) --------------


def implied_move_pct(straddle_mid: float, underlying_price: float) -> float:
    if underlying_price <= 0:
        return float("nan")
    return straddle_mid / underlying_price


def sanity_check_implied_move(implied_move: float, historical_realized_moves: list[float], min_ratio: float = 0.5) -> bool:
    """
    Rejects candidates whose implied move looks stale/collapsed relative to this
    name's typical historical earnings-day realized move (a sign of a mispriced
    or illiquid chain). Passes by default when no history is available to compare.
    """
    if not historical_realized_moves:
        return True
    avg_hist = sum(historical_realized_moves) / len(historical_realized_moves)
    if avg_hist <= 0:
        return True
    return (implied_move / avg_hist) >= min_ratio


def is_breach(realized_move_pct: float, implied_move_pct_: float, breach_multiplier: float | None = None) -> bool:
    multiplier = config.EARNINGS_BREACH_MULTIPLIER if breach_multiplier is None else breach_multiplier
    return realized_move_pct > implied_move_pct_ * multiplier


def should_hold_for_crush(realized_move_pct: float, implied_move_pct_: float, crush_wait_threshold: float | None = None) -> bool:
    threshold = config.EARNINGS_CRUSH_WAIT_THRESHOLD if crush_wait_threshold is None else crush_wait_threshold
    return realized_move_pct <= implied_move_pct_ * threshold


def check_iv_crush_exit(current_iv: float, baseline_iv: float, pct: float | None = None) -> bool:
    """True once current_iv has crushed to within `pct` of the pre-event baseline (non-event) IV."""
    p = config.EARNINGS_IV_CRUSH_EXIT_PCT if pct is None else pct
    if baseline_iv <= 0:
        return False
    return current_iv <= baseline_iv * (1 + p)


def check_time_stop(elapsed_minutes: float, max_hold_minutes: float | None = None) -> bool:
    m = config.EARNINGS_MAX_HOLD_MINUTES if max_hold_minutes is None else max_hold_minutes
    return elapsed_minutes >= m


def decide_exit(
    realized_move_pct: float,
    implied_move_pct_: float,
    current_iv: float,
    baseline_iv: float,
    elapsed_minutes: float,
) -> str | None:
    """
    Mechanical, non-discretionary exit-rule branching:
      1. Any breach of the implied move -> immediate 'breach_exit'.
      2. Otherwise hold-and-poll: exit 'iv_crush_exit' once IV has crushed back
         toward baseline, or 'time_stop' once the hard hold-time limit is hit.
      3. Otherwise keep holding (returns None).
    """
    if is_breach(realized_move_pct, implied_move_pct_):
        return "breach_exit"
    if should_hold_for_crush(realized_move_pct, implied_move_pct_):
        if check_iv_crush_exit(current_iv, baseline_iv):
            return "iv_crush_exit"
        if check_time_stop(elapsed_minutes):
            return "time_stop"
    return None


# -- strategy state / entry construction -----------------------------------------


@dataclass
class EarningsPosition:
    trade_id: str
    ticker: str
    entry_date: date
    expiration: date
    proposal: TradeProposal
    baseline_iv: float
    implied_move_pct: float
    entry_underlying_price: float


class EarningsPremiumStrategy:
    def __init__(self, data_source, calendar_provider: EarningsCalendarProvider, contract_multiplier: float = 100.0):
        self.data_source = data_source
        self.calendar_provider = calendar_provider
        self.contract_multiplier = contract_multiplier
        self.open_positions: dict[str, EarningsPosition] = {}  # ticker -> position

    def build_entry_proposal(self, ticker: str, as_of_date, expiration) -> tuple[TradeProposal, dict] | None:
        as_of_date = _to_date(as_of_date)
        expiration = _to_date(expiration)
        spot = self.data_source.get_spot(ticker, as_of_date)
        chain = self.data_source.get_chain(ticker, expiration, as_of_date)
        if chain.empty:
            return None

        # delta-neutral straddle: ATM call and put (target delta ~0.50 each side)
        call_row = select_by_delta(chain, 0.50, "CALL", tolerance=0.15)
        put_row = select_by_delta(chain, 0.50, "PUT", tolerance=0.15)
        if call_row is None or put_row is None:
            return None

        # See strategies/etf_premium.py's identical guard: a Black-Scholes MODELED
        # chain has no real open interest/volume to gate on, so the liquidity
        # filter only applies to real (HISTORICAL/live) quotes.
        if str(call_row.get("source")) != "MODELED":
            for row in (call_row, put_row):
                oi = row.get("open_interest")
                vol = row.get("volume")
                if oi is None or oi < config.EARNINGS_MIN_OPEN_INTEREST:
                    return None
                if vol is None or vol < config.EARNINGS_MIN_VOLUME:
                    return None

        legs = [
            Leg(call_put="CALL", side="SHORT", strike=float(call_row["strike"]), qty=1),
            Leg(call_put="PUT", side="SHORT", strike=float(put_row["strike"]), qty=1),
        ]
        straddle_mid = float(call_row["mid"] + put_row["mid"])
        move_pct = implied_move_pct(straddle_mid, spot)
        entry_iv = float((call_row["iv"] + put_row["iv"]) / 2)
        # The IV-crush exit target is the *non-event* IV floor, not the
        # event-inflated IV we're selling into — pull it from recent history
        # (pre-event) rather than reusing entry_iv, which would make
        # check_iv_crush_exit trivially true the moment IV stops rising.
        baseline_iv = self._pre_event_baseline_iv(ticker, as_of_date)
        if baseline_iv is None:
            baseline_iv = entry_iv

        proposal = TradeProposal(
            trade_id=f"earnings_premium-{ticker}-{as_of_date.isoformat()}",
            strategy="earnings_premium",
            underlying=ticker,
            structure="short_straddle",
            underlying_price=spot,
            legs=legs,
            credit_received=0.0,
            stdev_move=spot * move_pct,  # implied move as a stress-scenario proxy
            contract_multiplier=self.contract_multiplier,
        )
        meta = {
            "expiration": expiration,
            "call_row": call_row,
            "put_row": put_row,
            "implied_move_pct": move_pct,
            "entry_iv": entry_iv,
            "baseline_iv": baseline_iv,
            "spot": spot,
        }
        return proposal, meta

    def _pre_event_baseline_iv(self, ticker: str, as_of_date, lookback_days: int = 5) -> float | None:
        """Mean IV over the `lookback_days` trading days strictly before `as_of_date`, if history is available."""
        get_iv_series = getattr(self.data_source, "get_iv_series", None)
        if get_iv_series is None:
            return None
        try:
            iv_series = get_iv_series(ticker)
        except Exception:
            return None
        cutoff = pd.Timestamp(_to_date(as_of_date)) - pd.Timedelta(days=1)
        window = iv_series[iv_series.index <= cutoff]
        if window.empty:
            return None
        return float(window.iloc[-lookback_days:].mean())

    def enter_position(self, engine, ticker: str, as_of_date, expiration, mode: str) -> str | None:
        built = self.build_entry_proposal(ticker, as_of_date, expiration)
        if built is None:
            return None
        proposal, meta = built

        call_credit = engine.fill_leg(float(meta["call_row"]["mid"]), "SELL")
        put_credit = engine.fill_leg(float(meta["put_row"]["mid"]), "SELL")
        proposal.credit_received = (call_credit + put_credit) * self.contract_multiplier

        trade_id = engine.enter_trade(
            proposal,
            entry_ts=_to_date(as_of_date).isoformat(),
            strategy_name="earnings_premium",
            expiration=meta["expiration"].isoformat(),
            entry_iv=meta["entry_iv"],
            entry_delta=0.50,
        )
        if trade_id is None:
            return None

        self.open_positions[ticker] = EarningsPosition(
            trade_id=trade_id,
            ticker=ticker,
            entry_date=_to_date(as_of_date),
            expiration=meta["expiration"],
            proposal=proposal,
            baseline_iv=meta["baseline_iv"],
            implied_move_pct=meta["implied_move_pct"],
            entry_underlying_price=meta["spot"],
        )
        return trade_id

    # -- daily loop hook (see module docstring re: intraday granularity) ---------

    def on_bar(self, engine, as_of_date) -> None:
        as_of_date = _to_date(as_of_date)
        self._manage_exits(engine, as_of_date)
        self._scan_and_enter(engine, as_of_date)

    def _scan_and_enter(self, engine, as_of_date) -> None:
        candidates = self.calendar_provider.get_earnings_tonight(as_of_date)
        candidates = [t for t in candidates if t not in self.open_positions]
        candidates = candidates[: config.EARNINGS_MAX_NAMES_PER_NIGHT]

        earnings_budget = engine.net_liq * config.EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT
        earnings_risk_used = sum(
            engine.open_positions[p.trade_id].risk
            for p in self.open_positions.values()
            if p.trade_id in engine.open_positions
        )

        for ticker in candidates:
            if earnings_risk_used >= earnings_budget:
                break
            # nearest expiration to the event: for a daily-bar backtest this is
            # simply the next trading day (0-1 DTE straddle over the event window)
            expiration = as_of_date
            trade_id = self.enter_position(engine, ticker, as_of_date, expiration, mode=config.MODE)
            if trade_id is not None:
                earnings_risk_used += engine.open_positions[trade_id].risk

    def _manage_exits(self, engine, as_of_date) -> None:
        for ticker, position in list(self.open_positions.items()):
            spot = self.data_source.get_spot(ticker, as_of_date)
            realized_move = abs(spot - position.entry_underlying_price) / position.entry_underlying_price

            chain = self.data_source.get_chain(ticker, position.expiration, as_of_date)
            current_iv = position.baseline_iv
            if not chain.empty:
                call_row = select_by_delta(chain, 0.50, "CALL", tolerance=0.15)
                put_row = select_by_delta(chain, 0.50, "PUT", tolerance=0.15)
                if call_row is not None and put_row is not None:
                    current_iv = float((call_row["iv"] + put_row["iv"]) / 2)

            elapsed_minutes = max((as_of_date - position.entry_date).days, 0) * 24 * 60
            reason = decide_exit(
                realized_move, position.implied_move_pct, current_iv, position.baseline_iv, elapsed_minutes
            )
            if reason is None:
                continue

            call_leg = next(leg for leg in position.proposal.legs if leg.call_put == "CALL")
            put_leg = next(leg for leg in position.proposal.legs if leg.call_put == "PUT")
            close_price = 0.0
            for leg in (call_leg, put_leg):
                intrinsic = max(spot - leg.strike, 0.0) if leg.call_put == "CALL" else max(leg.strike - spot, 0.0)
                close_price += engine.fill_leg(intrinsic, "BUY")

            realized_pnl = position.proposal.credit_received - close_price * position.proposal.contract_multiplier
            engine.exit_trade(
                trade_id=position.trade_id,
                exit_ts=as_of_date.isoformat(),
                exit_price=close_price,
                exit_reason=reason,
                realized_pnl=realized_pnl,
            )
            del self.open_positions[ticker]
