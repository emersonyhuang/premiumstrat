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
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import config
from backtest.data_loader import IV_PROXY_SYMBOL_MAP
from gateway.chain_parser import select_by_delta
from strategies import vrp_screen
from risk import vrp_sizing
from risk.bankroll import Leg, TradeProposal

logger = logging.getLogger(__name__)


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

    def build_entry_proposal(
        self,
        ticker: str,
        as_of_date,
        qty: int = 1,
        iron_condor: bool = False,
        expiration=None,
    ) -> tuple[TradeProposal, dict] | None:
        as_of_date = _to_date(as_of_date)
        expiration = next_weekly_expiration(as_of_date) if expiration is None else _to_date(expiration)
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
        realized_vol_series = vrp_screen.realized_vol(
            self.data_source.get_price_series(ticker), window=config.REALIZED_VOL_WINDOW_DAYS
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
            "entry_delta": config.ETF_TARGET_DELTA,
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
    ) -> str | None:
        as_of_date = _to_date(as_of_date)
        built = self.build_entry_proposal(ticker, as_of_date, qty=qty, iron_condor=iron_condor, expiration=expiration)
        if built is None:
            return None
        proposal, meta = built

        call_credit = engine.fill_leg(float(meta["call_row"]["mid"]), "SELL")
        put_credit = engine.fill_leg(float(meta["put_row"]["mid"]), "SELL")

        if iron_condor:
            wing_call_debit = engine.fill_leg(float(meta["wing_call_row"]["mid"]), "BUY")
            wing_put_debit = engine.fill_leg(float(meta["wing_put_row"]["mid"]), "BUY")
            net_credit = (call_credit + put_credit - wing_call_debit - wing_put_debit) * self.contract_multiplier * qty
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
        else:
            proposal.credit_received = (call_credit + put_credit) * self.contract_multiplier * qty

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
        iv_series = self.data_source.get_iv_series(ticker)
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
        return value

    def _rolling_rv(self, ticker: str, as_of_date) -> float | None:
        price_series = self.data_source.get_price_series(ticker)
        rv_series = vrp_screen.realized_vol(price_series, window=config.VRP_SIZING_RV_WINDOW_DAYS)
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

        # Uses this module's own logger (module-level `logger`, initialized
        # below via logging.getLogger(__name__)) rather than print(), so
        # output is timestamped/leveled and testable via caplog like every
        # other diagnostic message in this file. NOTE: unlike print(), this
        # is NOT visible by default — Python's root logger is WARNING-level
        # with no handler until something calls logging.basicConfig() (this
        # project doesn't, anywhere). Run with, e.g.:
        #   import logging; logging.basicConfig(level=logging.INFO)
        # before invoking the backtest to see this on the console.
        # multiplier is None whenever vrp_spread <= 0 (the trade is skipped
        # entirely, not sized at 1x) -- %.2f can't format None, so that case
        # logs 0.0 rather than raising.
        logger.info(
            "DEBUG SIZING | Ticker: %s | IV: %.4f | RV: %.4f | Spread: %.4f | Multiplier: %.2f",
            ticker, current_iv, rolling_rv, vrp_spread, multiplier if multiplier is not None else 0.0,
        )
        return current_iv, rolling_rv, vrp_spread, multiplier

    def _plan_dynamic_entry(self, ticker: str, as_of_date, measured=_UNMEASURED) -> TranchePlan | None:
        """
        Computes VRP_Spread and builds a TranchePlan, or None if the trade
        should be skipped this cycle. `measured` lets a caller that already
        called _measure_vrp this bar (e.g. on_bar's unconditional per-ticker
        pass) pass that result straight through instead of measuring twice.
        """
        if measured is _UNMEASURED:
            measured = self._measure_vrp(ticker, as_of_date)
        if measured is None:
            return None
        _current_iv, _rolling_rv, _vrp_spread, multiplier = measured
        if multiplier is None:
            return None

        total_qty = vrp_sizing.multiplier_to_qty(multiplier)
        return TranchePlan(
            total_qty=total_qty,
            tranche_qtys=vrp_sizing.tranche_quantities(total_qty),
            expiration=next_weekly_expiration(_to_date(as_of_date)),
            multiplier=multiplier,
            is_iron_condor=vrp_sizing.requires_iron_condor(multiplier),
        )

    def _enter_next_tranche(self, engine, ticker: str, as_of_date, plan: TranchePlan) -> None:
        idx = plan.tranches_done
        qty = plan.tranche_qtys[idx]
        plan.tranches_done += 1
        plan.last_tranche_date = _to_date(as_of_date)
        if qty > 0:
            self.enter_position(
                engine, ticker, as_of_date, qty=qty, iron_condor=plan.is_iron_condor,
                size_multiplier=plan.multiplier, expiration=plan.expiration,
            )
        if plan.is_complete:
            self.state[ticker].tranche_plan = None

    def _start_dynamic_entry(self, engine, ticker: str, as_of_date, measured=_UNMEASURED) -> None:
        plan = self._plan_dynamic_entry(ticker, as_of_date, measured=measured)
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
            for ticker in config.ETF_BASKET:
                if ticker not in IV_PROXY_SYMBOL_MAP:
                    # Same reasoning as screen_universe(): no configured IV
                    # proxy means no IV cache file to load at all —
                    # get_iv_series would raise DataNotFoundError.
                    logger.debug(
                        "Skipping VRP sizing measurement for %s: no IV proxy configured (see IV_PROXY_SYMBOL_MAP)",
                        ticker,
                    )
                    continue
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
