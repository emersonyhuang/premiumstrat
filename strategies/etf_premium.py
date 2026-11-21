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

Dynamic VRP-driven position sizing (config.ETF_DYNAMIC_SIZING_ENABLED, default
False) is layered on top of the same entry logic: when enabled, a qualifying
signal computes a size multiplier from VRP_Spread = current IV - rolling realized
vol (risk/vrp_sizing.py), splits the resulting quantity into staggered tranches
entered over consecutive trading days (re-validating each day that the screen
still passes and VRP_Spread is still positive before adding the next tranche),
and — once the multiplier is aggressive enough — converts the naked strangle into
a defined-risk iron condor by buying deep out-of-the-money protective wings. With
the flag off, every position is a single flat 1-contract naked strangle entered in
one shot, exactly as before — that's the "baseline" a scaled backtest compares against.
"""
from __future__ import annotations

import logging
import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

import config
from backtest.data_loader import DataNotFoundError
from gateway.chain_parser import select_by_delta
from strategies import vrp_screen
from risk import position_sizing, vrp_sizing
from risk.bankroll import Leg, TradeProposal

logger = logging.getLogger(__name__)


# -- macro-event (e.g. FOMC) avoidance calendar (user-supplied) ------------------
#
# Unlike single-name earnings (which this ETF-basket strategy never needs to avoid
# -- any one constituent's earnings surprise is diversified away in a broad ETF),
# a scheduled Fed rate decision can move an entire basket's realized vol at once,
# independent of any ticker's own VRP signal. Mirrors EarningsCalendarProvider's
# exact pattern (strategies/earnings_premium.py): this project does not assume or
# bundle any specific macro-calendar vendor -- wire get_event_dates() to your own
# verified source (e.g. the Federal Reserve's own published FOMC schedule at
# federalreserve.gov). The stub below is empty by default, so this gate is a
# complete no-op until a real calendar is wired in.


class MacroCalendarProvider(ABC):
    @abstractmethod
    def get_event_dates(self) -> set[date]:
        """Real, known macro-event dates (e.g. FOMC decision days) new entries should avoid."""


class StubMacroCalendarProvider(MacroCalendarProvider):
    """No-op provider (empty calendar) -- entries are never blocked by this gate
    unless you wire a real one via `dates` or your own data source."""

    def __init__(self, dates: set | None = None):
        self.dates = set(dates) if dates else set()

    def get_event_dates(self) -> set[date]:
        return set(self.dates)


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


# Distinct from None: a `measured` result of None is a legitimate outcome of
# _measure_vrp (missing data / an implausible value flagged as a units bug),
# not the same thing as "not measured yet, please compute it." Using None as
# a "not yet computed" default would make those two cases indistinguishable
# and cause a ticker with no valid VRP reading to be silently re-measured (and
# re-printed) a second time by the entry/tranche-continuation call sites.
_UNMEASURED = object()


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
class TranchePlan:
    """
    In-progress staggered entry for one ticker: `tranche_qtys` (length
    config.ETF_TRANCHE_COUNT, summing to `total_qty`) is computed once, up
    front, from the VRP sizing multiplier that triggered this plan; each
    on_bar call attempts to enter the next tranche, re-validating conditions
    first. `expiration` is pinned at plan creation so every tranche targets
    the same weekly expiration regardless of which day within the week it's
    actually filled on.
    """

    total_qty: int
    tranche_qtys: list[int]
    expiration: date
    multiplier: float = 1.0
    is_iron_condor: bool = False
    tranches_done: int = 0
    last_tranche_date: date | None = None  # guards against entering more than one tranche per calendar day
    target_delta: float | None = None  # set explicitly at plan creation (_plan_dynamic_entry) so every
    # tranche of one plan uses the SAME delta the preview/sizing math was originally computed against;
    # None (e.g. a plan built directly in a test) falls back to config.ETF_TARGET_DELTA via
    # enter_position/build_entry_proposal's own None-handling, same as not passing target_delta at all

    @property
    def is_complete(self) -> bool:
        return self.tranches_done >= len(self.tranche_qtys)


@dataclass
class EtfPremiumState:
    open_trade_ids: list[str] = field(default_factory=list)
    proposals: list[TradeProposal] = field(default_factory=list)
    entry_date: date | None = None
    expiration: date | None = None
    rotation_count: int = 0
    tranche_plan: TranchePlan | None = None  # only ever set when ETF_DYNAMIC_SIZING_ENABLED

    @property
    def has_open_position(self) -> bool:
        return bool(self.open_trade_ids) or self.tranche_plan is not None


class EtfPremiumStrategy:
    def __init__(self, data_source, contract_multiplier: float = 100.0, calendar_provider: MacroCalendarProvider | None = None):
        self.data_source = data_source
        self.contract_multiplier = contract_multiplier
        self.calendar_provider = calendar_provider or StubMacroCalendarProvider()
        self.state: dict[str, EtfPremiumState] = {t: EtfPremiumState() for t in config.ETF_BASKET}

    def _in_macro_avoidance_window(self, as_of_date) -> bool:
        """
        True if as_of_date falls within config.FOMC_AVOIDANCE_WINDOW_DAYS of any
        date in self.calendar_provider's macro-event calendar. See
        MacroCalendarProvider's module-level docstring -- this is a no-op (always
        False) with the default StubMacroCalendarProvider's empty calendar.
        """
        as_of = _to_date(as_of_date)
        window = config.FOMC_AVOIDANCE_WINDOW_DAYS
        return any(abs((as_of - event_date).days) <= window for event_date in self.calendar_provider.get_event_dates())

    # -- screening ------------------------------------------------------------

    def screen_universe(self, as_of_date):
        price_data, iv_data = {}, {}
        for ticker in config.ETF_BASKET:
            try:
                # Both fetched before either dict is updated -- a ticker with
                # price but no IV (or vice versa) must never appear in only
                # one of the two dicts, which vrp_screen.run_screen isn't
                # built to handle.
                price_series = self.data_source.get_price_series(ticker)
                iv_series = self.data_source.get_iv_series(ticker)
            except DataNotFoundError:
                # No ingested price/IV data for this ticker yet (see
                # backtest.data_loader.ingest_ibkr_output) -- skip it here
                # rather than crash the whole universe screen over one
                # not-yet-populated ticker.
                logger.debug("Skipping ticker from universe screen: no ingested price/IV data for %s", ticker)
                continue
            price_data[ticker] = price_series
            iv_data[ticker] = iv_series
        return vrp_screen.run_screen(price_data, iv_data, as_of_date=as_of_date)

    # -- entry construction -----------------------------------------------------

    def build_entry_proposal(
        self,
        ticker: str,
        as_of_date,
        qty: int = 1,
        iron_condor: bool = False,
        expiration=None,
        target_delta: float | None = None,
    ) -> tuple[TradeProposal, dict] | None:
        """
        `target_delta` defaults to config.ETF_TARGET_DELTA when not given --
        the flat/baseline entry path (enter_position called directly, without
        going through _plan_dynamic_entry) always uses this default, so its
        behavior is unchanged. The dynamic-sizing path
        (_plan_dynamic_entry) may pass a tighter delta when
        config.ADAPTIVE_DELTA_ENABLED -- see _spread_percentile.
        """
        target_delta = config.ETF_TARGET_DELTA if target_delta is None else target_delta
        as_of_date = _to_date(as_of_date)
        expiration = next_weekly_expiration(as_of_date) if expiration is None else _to_date(expiration)
        spot = self.data_source.get_spot(ticker, as_of_date)
        chain = self.data_source.get_chain(ticker, expiration, as_of_date)
        if chain.empty:
            logger.debug("Skipping %s entry on %s: chain is empty after liquidity/spread filtering", ticker, as_of_date)
            return None

        call_row = select_by_delta(chain, target_delta, "CALL")
        put_row = select_by_delta(chain, target_delta, "PUT")
        if call_row is None or put_row is None:
            logger.debug(
                "Skipping %s entry on %s: no strike within %.2f delta of target %.2f (call_row=%s, put_row=%s)",
                ticker, as_of_date, config.DELTA_SELECTION_TOLERANCE, target_delta,
                "found" if call_row is not None else "none", "found" if put_row is not None else "none",
            )
            return None

        # Liquidity is only checked against real (HISTORICAL/live) quotes. A
        # Black-Scholes MODELED chain has no open interest/volume to report — it's
        # None by construction (see backtest/data_loader.py) — so there's nothing
        # honest to gate on; enforcing a real-world liquidity minimum against a
        # purely theoretical price would just make every backtest without a real
        # chain vendor untradeable.
        if str(call_row.get("source")) != "MODELED":
            for leg_name, row in (("call", call_row), ("put", put_row)):
                oi = row.get("open_interest")
                vol = row.get("volume")
                # oi/vol are NaN (a pandas float), not None, whenever the gateway
                # couldn't report a real value -- NaN < threshold is always False,
                # so treat NaN the same as missing/None here (fail closed) rather
                # than silently letting an unreported value through unchecked.
                if oi is None or oi != oi or oi < config.ETF_MIN_OPEN_INTEREST:
                    logger.debug(
                        "Skipping %s entry on %s: %s leg (strike %s) open_interest=%s below ETF_MIN_OPEN_INTEREST %s",
                        ticker, as_of_date, leg_name, row.get("strike"), oi, config.ETF_MIN_OPEN_INTEREST,
                    )
                    return None
                if vol is None or vol != vol or vol < config.ETF_MIN_VOLUME:
                    logger.debug(
                        "Skipping %s entry on %s: %s leg (strike %s) volume=%s below ETF_MIN_VOLUME %s",
                        ticker, as_of_date, leg_name, row.get("strike"), vol, config.ETF_MIN_VOLUME,
                    )
                    return None

        legs = [
            Leg(call_put="CALL", side="SHORT", strike=float(call_row["strike"]), qty=qty),
            Leg(call_put="PUT", side="SHORT", strike=float(put_row["strike"]), qty=qty),
        ]
        structure = "short_strangle"
        wing_call_row = wing_put_row = None

        if iron_condor:
            wings = vrp_sizing.build_iron_condor_wings(chain)
            if wings is None:
                # The sizing rule called for tail-risk protection but no strike
                # near the target wing delta exists on this chain — don't
                # silently fall back to an unprotected naked position at an
                # oversized quantity; skip the entry entirely.
                logger.debug(
                    "Skipping oversized entry for %s: no %.2f-delta wing strikes found for iron condor protection",
                    ticker, config.VRP_SIZING_WING_DELTA,
                )
                return None
            wing_call_row, wing_put_row = wings
            legs.append(Leg(call_put="CALL", side="LONG", strike=float(wing_call_row["strike"]), qty=qty))
            legs.append(Leg(call_put="PUT", side="LONG", strike=float(wing_put_row["strike"]), qty=qty))
            structure = "iron_condor"

        dte = max((expiration - as_of_date).days, 1)
        realized_vol_series = vrp_screen.realized_vol_from_source(
            self.data_source, ticker, window=config.REALIZED_VOL_WINDOW_DAYS
        )
        trimmed = realized_vol_series[realized_vol_series.index <= _pd_timestamp(as_of_date)]
        ann_vol = float(trimmed.dropna().iloc[-1]) if not trimmed.dropna().empty else 0.0
        stdev_move = spot * ann_vol * (dte / 252.0) ** 0.5

        # A short random suffix guards against a trade_id collision (the
        # SQLite trades table's primary key) if more than one entry for the
        # same ticker/expiration ever lands on the same as_of_date — normal
        # flat-sizing entries are naturally one-per-day, but dynamic-sizing
        # tranches are an extra source of same-day entries this needs to be
        # robust to regardless of the on_bar-level same-day guard already in place.
        proposal = TradeProposal(
            trade_id=f"etf_premium-{ticker}-{expiration.isoformat()}-{as_of_date.isoformat()}-{uuid.uuid4().hex[:8]}",
            strategy="etf_premium",
            underlying=ticker,
            structure=structure,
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
            "wing_call_row": wing_call_row,
            "wing_put_row": wing_put_row,
            "entry_delta": target_delta,
        }
        return proposal, meta

    def enter_position(
        self,
        engine,
        ticker: str,
        as_of_date,
        qty: int = 1,
        iron_condor: bool = False,
        size_multiplier: float = 1.0,
        expiration=None,
        target_delta: float | None = None,
    ) -> str | None:
        as_of_date = _to_date(as_of_date)
        built = self.build_entry_proposal(
            ticker, as_of_date, qty=qty, iron_condor=iron_condor, expiration=expiration, target_delta=target_delta
        )
        if built is None:
            return None
        proposal, meta = built

        call_credit = engine.fill_leg(float(meta["call_row"]["mid"]), "SELL")
        put_credit = engine.fill_leg(float(meta["put_row"]["mid"]), "SELL")

        if iron_condor:
            wing_call_debit = engine.fill_leg(float(meta["wing_call_row"]["mid"]), "BUY")
            wing_put_debit = engine.fill_leg(float(meta["wing_put_row"]["mid"]), "BUY")
            per_contract_net_credit = (call_credit + put_credit - wing_call_debit - wing_put_debit) * self.contract_multiplier
            per_contract_bpr = vrp_sizing.compute_iron_condor_max_loss(
                short_call_strike=float(meta["call_row"]["strike"]),
                long_call_strike=float(meta["wing_call_row"]["strike"]),
                short_put_strike=float(meta["put_row"]["strike"]),
                long_put_strike=float(meta["wing_put_row"]["strike"]),
                net_credit=per_contract_net_credit,
                contract_multiplier=self.contract_multiplier,
                qty=1,
            )
        else:
            per_contract_net_credit = (call_credit + put_credit) * self.contract_multiplier
            per_contract_bpr = position_sizing.estimate_naked_strangle_bpr(
                spot=proposal.underlying_price,
                call_strike=float(meta["call_row"]["strike"]),
                put_strike=float(meta["put_row"]["strike"]),
                call_premium=float(meta["call_row"]["mid"]),
                put_premium=float(meta["put_row"]["mid"]),
                contract_multiplier=self.contract_multiplier,
            )

        if config.ETF_DYNAMIC_SIZING_ENABLED:
            # Re-validate ticker-/portfolio-level BPR headroom against CURRENT
            # engine state before booking -- closes the gap where a multi-day
            # tranche plan's qty was only ever checked against portfolio_open_bpr
            # as it stood at PLAN CREATION time (see
            # position_sizing.headroom_capped_qty's docstring for the real
            # backtest finding that motivated this: many tickers' concurrently
            # in-flight tranche plans collectively pushed aggregate BPR to 84.5%
            # of NAV, well past the intended 50% hard cap, with no single plan's
            # own sizing check ever seeing that cumulative effect coming).
            qty = position_sizing.headroom_capped_qty(
                nav=engine.net_liq,
                portfolio_open_bpr=engine.portfolio_open_bpr,
                ticker_open_bpr=engine.bpr_by_ticker.get(ticker, 0.0),
                vrp_multiplier=size_multiplier,
                per_contract_bpr=per_contract_bpr,
                requested_qty=qty,
            )
            if qty <= 0:
                logger.info(
                    "Skipping %s entry for %s on %s -- no BPR headroom left against current portfolio/ticker state",
                    proposal.structure, ticker, as_of_date,
                )
                return None
            for leg in proposal.legs:
                leg.qty = qty

        if iron_condor:
            net_credit = per_contract_net_credit * qty
            proposal.credit_received = net_credit
            proposal.max_theoretical_loss = vrp_sizing.compute_iron_condor_max_loss(
                short_call_strike=float(meta["call_row"]["strike"]),
                long_call_strike=float(meta["wing_call_row"]["strike"]),
                short_put_strike=float(meta["put_row"]["strike"]),
                long_put_strike=float(meta["wing_put_row"]["strike"]),
                net_credit=net_credit,
                contract_multiplier=self.contract_multiplier,
                qty=qty,
            )
            # For a defined-risk credit spread, the max theoretical loss IS the
            # margin requirement -- not an approximation, unlike the naked case below.
            proposal.bpr = proposal.max_theoretical_loss
        else:
            proposal.credit_received = per_contract_net_credit * qty
            proposal.bpr = per_contract_bpr * qty

        proposal.size_multiplier = size_multiplier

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
        state.open_trade_ids.append(trade_id)
        state.proposals.append(proposal)
        if state.entry_date is None:
            state.entry_date = as_of_date
        state.expiration = meta["expiration"]
        return trade_id

    # -- dynamic VRP sizing / tranching (config.ETF_DYNAMIC_SIZING_ENABLED) -----

    def _current_iv(self, ticker: str, as_of_date) -> float | None:
        try:
            iv_series = self.data_source.get_iv_series(ticker)
        except DataNotFoundError:
            # No ingested IV data for this ticker yet (see
            # backtest.data_loader.ingest_ibkr_output) -- treated the same as
            # any other missing-data case below, no special-casing needed.
            logger.debug("No ingested IV data for %s yet -- skipping VRP sizing measurement", ticker)
            return None
        trimmed = iv_series[iv_series.index <= _pd_timestamp(as_of_date)]
        if trimmed.empty:
            return None
        value = float(trimmed.iloc[-1])
        if value > config.VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL:
            logger.warning(
                "Current IV for %s on %s is %.4f -- implausible as a decimal annualized vol "
                "(expected e.g. 0.185 for 18.5%%). This almost always means the IV cache was "
                "populated with raw percentage-point values (e.g. a VIX reading of 18.5 that was "
                "never divided by 100). Treating as missing data rather than sizing off a units bug.",
                ticker, as_of_date, value,
            )
            return None
        if value > config.VRP_SIZING_ABSOLUTE_IV_CAP:
            # Distinct from the units-bug guard above: this value may be
            # perfectly real (see config.VRP_SIZING_ABSOLUTE_IV_CAP's
            # docstring), but it's still treated as missing data rather than
            # sizing a position off an IV this elevated.
            logger.warning(
                "Current IV for %s on %s is %.4f -- above the configured absolute safety cap "
                "(VRP_SIZING_ABSOLUTE_IV_CAP=%.4f). Treating as missing data and skipping sizing "
                "for this ticker/bar, even though this value may be a real (not units-bugged) reading.",
                ticker, as_of_date, value, config.VRP_SIZING_ABSOLUTE_IV_CAP,
            )
            return None
        return value

    def _rolling_rv(self, ticker: str, as_of_date) -> float | None:
        try:
            rv_series = vrp_screen.realized_vol_from_source(
                self.data_source, ticker, window=config.VRP_SIZING_RV_WINDOW_DAYS
            )
        except DataNotFoundError:
            return None
        trimmed = rv_series[rv_series.index <= _pd_timestamp(as_of_date)].dropna()
        if trimmed.empty:
            return None
        value = float(trimmed.iloc[-1])
        if value > config.VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL:
            logger.warning(
                "Rolling %d-day realized vol for %s on %s is %.4f -- implausible as a decimal "
                "annualized vol. This usually means the price history feeding it has a scale bug "
                "(e.g. an unadjusted stock split). Treating as missing data rather than sizing off it.",
                config.VRP_SIZING_RV_WINDOW_DAYS, ticker, as_of_date, value,
            )
            return None
        return value

    def _trailing_spread_series(self, ticker: str, as_of_date):
        """
        Trailing VRP_Spread(t) = current_iv(t) - rolling_rv(t) for every day up
        to and including as_of_date, trimmed to avoid look-ahead -- the shared
        history both _spread_persistence and _spread_percentile are built on.
        Returns an empty Series (not None/NaN) if this ticker has no ingested
        price/IV data at all.
        """
        try:
            iv_series = self.data_source.get_iv_series(ticker)
            rv_series = vrp_screen.realized_vol_from_source(
                self.data_source, ticker, window=config.VRP_SIZING_RV_WINDOW_DAYS
            )
        except DataNotFoundError:
            return pd.Series(dtype=float)
        cutoff = _pd_timestamp(as_of_date)
        iv_trimmed = iv_series[iv_series.index <= cutoff]
        rv_trimmed = rv_series[rv_series.index <= cutoff]
        common_idx = iv_trimmed.index.intersection(rv_trimmed.index)
        return (iv_trimmed.reindex(common_idx) - rv_trimmed.reindex(common_idx)).dropna()

    def _spread_persistence(self, ticker: str, as_of_date) -> float:
        """
        Fraction (0-1) of the trailing config.VRP_SIZING_PERSISTENCE_LOOKBACK_DAYS
        where this ticker's VRP_Spread stayed above VRP_SIZING_MIN_TRADEABLE_SPREAD
        -- see vrp_sizing.compute_spread_persistence/compute_persistence_multiplier.
        Returns NaN (not enough history/data) rather than raising -- callers treat
        NaN as "don't throttle," the same missing-data handling as elsewhere here.
        """
        return vrp_sizing.compute_spread_persistence(self._trailing_spread_series(ticker, as_of_date))

    def _spread_percentile(self, ticker: str, as_of_date, current_spread: float) -> float:
        """
        Percentile rank (0-100) of `current_spread` within this ticker's own
        trailing config.ADAPTIVE_DELTA_LOOKBACK_DAYS VRP_Spread history -- see
        vrp_sizing.compute_spread_percentile. Returns NaN (not enough history)
        rather than raising; callers treat NaN as "don't adapt."
        """
        return vrp_sizing.compute_spread_percentile(
            self._trailing_spread_series(ticker, as_of_date), current_spread
        )

    def _jump_fraction(self, ticker: str, as_of_date) -> float:
        """
        Fraction (0-1) of this ticker's trailing realized variance attributable
        to jumps rather than diffusion -- see vrp_screen.compute_jump_fraction.
        Returns NaN (not enough history/data) rather than raising; callers treat
        NaN as "don't gate," the same missing-data handling as elsewhere here.
        """
        try:
            price_series = self.data_source.get_price_series(ticker)
        except DataNotFoundError:
            return float("nan")
        jump_series = vrp_screen.compute_jump_fraction(price_series, window=config.REALIZED_VOL_WINDOW_DAYS)
        trimmed = jump_series[jump_series.index <= _pd_timestamp(as_of_date)].dropna()
        if trimmed.empty:
            return float("nan")
        return float(trimmed.iloc[-1])

    def _measure_vrp(self, ticker: str, as_of_date) -> tuple[float, float, float, float | None] | None:
        """
        Fetches current_iv/rolling_rv, computes VRP_Spread and the resulting
        size multiplier, and logs ticker/IV/RV/Spread at INFO level via this
        module's logger (logging.getLogger("strategies.etf_premium")) — enable
        it (e.g. logging.basicConfig(level=logging.INFO)) to watch the signal
        bar-by-bar during a run; it's silent by default like any other
        unconfigured Python logger. Returns None if either input is
        unavailable (missing data, or an implausible value flagged by
        _current_iv/_rolling_rv as a likely units bug).
        """
        current_iv = self._current_iv(ticker, as_of_date)
        rolling_rv = self._rolling_rv(ticker, as_of_date)
        if current_iv is None or rolling_rv is None:
            return None
        vrp_spread = vrp_sizing.compute_vrp_spread(current_iv, rolling_rv)
        multiplier = vrp_sizing.compute_size_multiplier(vrp_spread)
        if multiplier is not None and config.VRP_SIZING_PERSISTENCE_ENABLED:
            persistence = self._spread_persistence(ticker, as_of_date)
            multiplier *= vrp_sizing.compute_persistence_multiplier(persistence)

        # Uses this module's own logger (module-level `logger`, initialized
        # below via logging.getLogger(__name__)) rather than print(), so
        # output is timestamped/leveled and testable via caplog like every
        # other diagnostic message in this file. DEBUG level (not INFO) --
        # this fires once per ticker per bar, so at INFO with the CLI's
        # default log level it floods the console on any real backtest
        # (millions of lines over a multi-year, full-basket run). Run with
        # --log-level DEBUG to see it.
        # multiplier is None whenever vrp_spread <= 0 (the trade is skipped
        # entirely, not sized at 1x) -- %.2f can't format None, so that case
        # logs 0.0 rather than raising.
        logger.debug(
            "DEBUG SIZING | Ticker: %s | IV: %.4f | RV: %.4f | Spread: %.4f | Multiplier: %.2f",
            ticker, current_iv, rolling_rv, vrp_spread, multiplier if multiplier is not None else 0.0,
        )
        return current_iv, rolling_rv, vrp_spread, multiplier

    def _plan_dynamic_entry(self, engine, ticker: str, as_of_date, measured=_UNMEASURED) -> TranchePlan | None:
        """
        Computes VRP_Spread and builds a TranchePlan, or None if the trade
        should be skipped this cycle. `measured` lets a caller that already
        called _measure_vrp this bar (e.g. on_bar's unconditional per-ticker
        pass) pass that result straight through instead of measuring twice.

        total_qty is sized against NAV via risk/position_sizing.py (fractional
        Kelly x this VRP multiplier, capped by ticker/portfolio BPR budgets) --
        NOT vrp_sizing.multiplier_to_qty's old flat "1-3 contracts" scale.
        Pulls a qty=1 preview chain (build_entry_proposal) purely to read this
        ticker's actual strikes/mid prices/deltas for the sizing math; the
        real position is built fresh, from live fills, once tranche entry
        actually happens (see _enter_next_tranche -> enter_position).
        """
        if measured is _UNMEASURED:
            measured = self._measure_vrp(ticker, as_of_date)
        if measured is None:
            return None
        current_iv, rolling_rv, vrp_spread, multiplier = measured
        if multiplier is None:
            return None
        if self._in_macro_avoidance_window(as_of_date):
            logger.info(
                "Skipping new entry for %s on %s -- within FOMC/macro-event avoidance window", ticker, as_of_date
            )
            return None
        jump_fraction = self._jump_fraction(ticker, as_of_date)
        if not math.isnan(jump_fraction) and jump_fraction > config.MAX_JUMP_FRACTION:
            logger.info(
                "Skipping new entry for %s on %s -- jump_fraction %.2f exceeds MAX_JUMP_FRACTION %.2f "
                "(recent realized vol looks jump-driven, not diffusive)",
                ticker, as_of_date, jump_fraction, config.MAX_JUMP_FRACTION,
            )
            return None

        target_delta = config.ETF_TARGET_DELTA
        if config.ADAPTIVE_DELTA_ENABLED:
            spread_percentile = self._spread_percentile(ticker, as_of_date, vrp_spread)
            if not math.isnan(spread_percentile) and spread_percentile >= config.ADAPTIVE_DELTA_PERCENTILE_THRESHOLD:
                target_delta = config.ADAPTIVE_DELTA_TIGHTENED
                logger.info(
                    "Tightening target delta for %s on %s to %.2f -- VRP_Spread at the %.0fth percentile "
                    "of its own trailing history (>= ADAPTIVE_DELTA_PERCENTILE_THRESHOLD %.0f)",
                    ticker, as_of_date, target_delta, spread_percentile, config.ADAPTIVE_DELTA_PERCENTILE_THRESHOLD,
                )

        as_of_date = _to_date(as_of_date)
        is_iron_condor = vrp_sizing.requires_iron_condor(multiplier)
        expiration = next_weekly_expiration(as_of_date)
        built = self.build_entry_proposal(
            ticker, as_of_date, qty=1, iron_condor=is_iron_condor, expiration=expiration, target_delta=target_delta
        )
        if built is None:
            return None
        preview_proposal, meta = built

        wing_kwargs = {}
        if is_iron_condor:
            wing_kwargs = dict(
                wing_call_strike=float(meta["wing_call_row"]["strike"]),
                wing_put_strike=float(meta["wing_put_row"]["strike"]),
                wing_call_mid=float(meta["wing_call_row"]["mid"]),
                wing_put_mid=float(meta["wing_put_row"]["mid"]),
            )

        sized = position_sizing.size_dynamic_entry(
            nav=engine.net_liq,
            portfolio_open_bpr=engine.portfolio_open_bpr,
            ticker_open_bpr=engine.bpr_by_ticker.get(ticker, 0.0),
            vrp_multiplier=multiplier,
            is_iron_condor=is_iron_condor,
            spot=preview_proposal.underlying_price,
            call_strike=float(meta["call_row"]["strike"]),
            put_strike=float(meta["put_row"]["strike"]),
            call_mid=float(meta["call_row"]["mid"]),
            put_mid=float(meta["put_row"]["mid"]),
            call_delta=float(meta["call_row"]["delta"]),
            put_delta=float(meta["put_row"]["delta"]),
            current_iv=current_iv,
            rolling_rv=rolling_rv,
            contract_multiplier=self.contract_multiplier,
            **wing_kwargs,
        )
        total_qty = sized.qty
        if total_qty <= 0:
            # NAV/BPR headroom (or the Kelly edge itself) doesn't support even
            # 1 contract this cycle -- unlike the old flat scale, this is NOT
            # forced up to a minimum of 1; the ticker/portfolio caps are hard.
            return None

        return TranchePlan(
            total_qty=total_qty,
            tranche_qtys=vrp_sizing.tranche_quantities(total_qty),
            expiration=expiration,
            multiplier=multiplier,
            is_iron_condor=is_iron_condor,
            target_delta=target_delta,
        )

    def _enter_next_tranche(self, engine, ticker: str, as_of_date, plan: TranchePlan) -> None:
        idx = plan.tranches_done
        qty = plan.tranche_qtys[idx]
        plan.tranches_done += 1
        plan.last_tranche_date = _to_date(as_of_date)
        if qty > 0:
            self.enter_position(
                engine, ticker, as_of_date, qty=qty, iron_condor=plan.is_iron_condor,
                size_multiplier=plan.multiplier, expiration=plan.expiration, target_delta=plan.target_delta,
            )
        if plan.is_complete:
            self.state[ticker].tranche_plan = None

    def _start_dynamic_entry(self, engine, ticker: str, as_of_date, measured=_UNMEASURED) -> None:
        plan = self._plan_dynamic_entry(engine, ticker, as_of_date, measured=measured)
        if plan is None:
            return
        state = self.state.setdefault(ticker, EtfPremiumState())
        state.tranche_plan = plan
        self._enter_next_tranche(engine, ticker, as_of_date, plan)

    def _continue_tranche_plan(self, engine, ticker: str, as_of_date, passed: set, measured=_UNMEASURED) -> None:
        state = self.state[ticker]
        plan = state.tranche_plan
        if ticker not in passed:
            logger.debug("Abandoning remaining tranches for %s: no longer passes the universe screen", ticker)
            state.tranche_plan = None
            return
        if measured is _UNMEASURED:
            measured = self._measure_vrp(ticker, as_of_date)
        if measured is None or measured[2] <= 0:  # measured[2] is vrp_spread
            logger.debug("Abandoning remaining tranches for %s: VRP_Spread is no longer positive", ticker)
            state.tranche_plan = None
            return
        self._enter_next_tranche(engine, ticker, as_of_date, plan)

    # -- daily loop hook ----------------------------------------------------------

    def on_bar(self, engine, as_of_date) -> None:
        as_of_date = _to_date(as_of_date)
        screen = self.screen_universe(as_of_date)
        passed = set(screen.loc[screen["passed"], "ticker"]) if not screen.empty else set()

        measured_by_ticker: dict[str, tuple | None] = {}
        if config.ETF_DYNAMIC_SIZING_ENABLED:
            # Measure (and print/log, via _measure_vrp) the VRP sizing signal
            # for every basket ticker, once, unconditionally — BEFORE any of
            # the trading-decision gates below. Those gates (has_open_position,
            # ticker not in passed, rotation_count) decide whether we *act* on
            # the signal; they must not decide whether we *see* it, or a
            # ticker that's blocked from trading this bar would never print
            # at all, which is exactly the bug being fixed here. The result is
            # cached per ticker and threaded into _continue_tranche_plan /
            # _start_dynamic_entry below so each ticker is only measured (and
            # printed) once per bar, not twice.
            # _measure_vrp (via _current_iv/_rolling_rv) already returns None
            # for a ticker with no ingested price/IV data yet -- no separate
            # pre-check needed here, unlike the old IV_PROXY_SYMBOL_MAP gate.
            for ticker in config.ETF_BASKET:
                measured_by_ticker[ticker] = self._measure_vrp(ticker, as_of_date)

            # Advance any in-progress tranche plans next, so a ticker with a
            # plan that just completed is correctly seen as "no longer open
            # for new entries this bar" below, not double-entered. A plan
            # whose most recent tranche was already entered *today* (e.g. by
            # run_friday_roll's reentry earlier in the same bar, via
            # EtfPremiumWithRoll) is skipped here — tranches are meant to be
            # staggered across separate days, never two in the same bar.
            for ticker in config.ETF_BASKET:
                state = self.state.setdefault(ticker, EtfPremiumState())
                plan = state.tranche_plan
                if plan is not None and not plan.is_complete and plan.last_tranche_date != as_of_date:
                    self._continue_tranche_plan(
                        engine, ticker, as_of_date, passed, measured=measured_by_ticker.get(ticker, _UNMEASURED)
                    )

        for ticker in config.ETF_BASKET:
            state = self.state.setdefault(ticker, EtfPremiumState())
            if state.has_open_position:
                continue  # position management/rolling is risk/friday_roll.py's job
            if ticker not in passed:
                continue
            if state.rotation_count >= config.ETF_ROTATION_WEEKS:
                # re-qualified via this bar's fresh screen (ticker is in `passed`)
                state.rotation_count = 0

            if config.ETF_DYNAMIC_SIZING_ENABLED:
                self._start_dynamic_entry(
                    engine, ticker, as_of_date, measured=measured_by_ticker.get(ticker, _UNMEASURED)
                )
            else:
                self.enter_position(engine, ticker, as_of_date)


def _pd_timestamp(d: date):
    import pandas as pd

    return pd.Timestamp(d)
