"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Earnings Premium Strategy: event-window delta-neutral short straddles/strangles
capturing IV crush around confirmed earnings announcements. Diversified across many
uncorrelated names in a given earnings window, sized via risk.position_sizing.
size_earnings_entry (Kelly/BPR-aware, scaled to account NAV and each ticker's
validated win-rate track record -- see scripts/analyze_earnings_ticker_quality.py),
not a flat per-name contract count.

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

import logging
import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

import config
from gateway.chain_parser import select_by_delta
from risk import bankroll, position_sizing, vrp_sizing
from risk.bankroll import Leg, TradeProposal

logger = logging.getLogger(__name__)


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


def _wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
    """
    Lower bound of the Wilson score confidence interval for a binomial
    proportion -- the standard fix for exactly the failure mode a raw
    empirical rate hits at small n: a ticker with 1 event and 0 blowouts has
    a "100% win rate" that is not remotely trustworthy, but 1.0 - 0.0 = 1.0
    would say otherwise. This shrinks toward 0.5 in proportion to how little
    evidence there is (n=1, 0 blowouts -> ~0.21; n=6, 0 blowouts -> ~0.61;
    n=50, 0 blowouts -> ~0.93), rather than taking a tiny sample at face
    value. z=1.96 is the 95% interval (the conventional default).
    """
    if n <= 0:
        return 0.0
    phat = successes / n
    denom = 1 + z**2 / n
    center = phat + z**2 / (2 * n)
    margin = z * ((phat * (1 - phat) + z**2 / (4 * n)) / n) ** 0.5
    return (center - margin) / denom


def load_ticker_quality_win_probs(
    path: str,
    win_prob_floor: float | None = None,
    win_prob_ceil: float | None = None,
    min_events: int | None = None,
    min_recent_events: int | None = None,
) -> dict[str, float]:
    """
    Reads scripts/analyze_earnings_ticker_quality.py's --summary-csv output
    (ticker,events,mean_ratio,median_ratio,blowout_rate,worst_ratio) into a
    {ticker: win_prob} dict for EarningsPremiumStrategy's ticker_quality
    constructor arg. blowout_rate is the fraction of a ticker's own
    historical earnings events where the REAL realized move exceeded the
    IV-decomposed implied move (see decompose_event_iv) -- i.e. a direct,
    ticker-specific empirical estimate of how often this exact trade would
    have lost, not a delta-implied guess.

    win_prob is NOT simply 1 - blowout_rate: live-verified 2026-07-28, that
    naive approach let a handful of tickers with 1-6 historical events and
    zero blowouts (e.g. STM: 1 event, 0 blowouts) get clipped straight to
    KELLY_WIN_PROB_CEIL (0.97), and Kelly-sizing every trade that
    overconfident compounded a backtest to +$42M/18mo on a $1M book -- an
    unambiguous small-sample-overconfidence bug, not a real result. Uses
    _wilson_lower_bound instead, which properly discounts a small sample's
    empirical rate rather than trusting it outright.

    `min_events` (default: config.EARNINGS_TICKER_QUALITY_MIN_EVENTS) is a
    SECOND, harder line of defense against that exact same failure mode,
    which the Wilson bound alone did not fully close: live-verified
    2026-07-29, TLRY (6 events, 0 blowouts) and DOW (5 events, 0 blowouts)
    -- both still Wilson-discounted, not raw 100% -- were confident enough
    to size aggressively, then both blew out in the very next out-of-sample
    period, accounting for the ENTIRE net loss of a real OOS backtest. A
    ticker with fewer than `min_events` historical events is dropped from
    the returned dict entirely (falls back to KELLY_WIN_PROB_FLOOR in
    EarningsPremiumStrategy.enter_position, same treatment as a genuinely
    unrated ticker) rather than trusted at whatever win_prob its thin sample
    implies -- see config.EARNINGS_TICKER_QUALITY_MIN_EVENTS's comment for
    why 6 is the practical default right now.

    `win_prob_floor` (default: config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR, a low
    0.05 numerical safety rail, NOT config.KELLY_WIN_PROB_FLOOR) deliberately
    does NOT clip a poor-but-rated ticker's win_prob up to the "no data"
    default anymore. User design decision 2026-07-29: a ticker that clears
    `min_events` but has a genuinely bad historical record should size small
    (risk.position_sizing.size_earnings_entry's exploratory-minimum floor
    handles the "still trade it, just small" half of that), not be treated
    as indistinguishable from an unrated ticker with a neutral 0.50 prior --
    those are different situations ("bad information" vs "no information")
    and should size differently.

    `min_recent_events` (default: config.EARNINGS_TICKER_QUALITY_MIN_RECENT_
    EVENTS) is a THIRD, independent gate, added 2026-07-30 directly answering
    a real design question: a ticker can clear `min_events` entirely off
    events from years ago, with nothing recent, and look identical to a
    genuinely freshly-active one under `events` alone -- exactly the "good in
    backtest, bad now" risk a stale rating carries. Reads the `recent_events`
    column scripts/analyze_earnings_ticker_quality.py's --recent-years window
    produces; gracefully skips this check (does not exclude the ticker) for
    older summary CSVs that don't have that column at all, rather than
    treating "column absent" the same as "zero recent events".

    The Wilson-bound win_prob ITSELF is computed from `weighted_blowout_rate`/
    `effective_n` when present (recency-DECAY-weighted, not just recency-
    gated -- see that script's --decay-half-life-years), falling back to the
    flat `blowout_rate`/`events` for older summary CSVs without those
    columns. Live-verified 2026-07-30: a recency-activity gate alone (2)
    was NOT sufficient -- AAP cleared `min_recent_events` easily (4 recent
    events) but 2 of those 4 were blowouts, a real 2023+ deterioration that a
    flat 5-year average diluted into a top-15 "good" ranking; that one
    mis-rated ticker accounted for $116,635 of a real backtest's losses.
    Weighting means recent underperformance actually moves the score, instead
    of only gating on whether recent events merely EXIST.

    Final win_prob is graded down toward a SEPARATE Wilson bound computed
    from `recent_blowout_rate`/`recent_events` alone, when that column is
    present -- but ONLY in proportion to a two-proportion z-test on whether
    `recent_blowout_rate` is statistically higher than `weighted_blowout_
    rate`, not via a flat min() of the two estimates. Live-verified
    2026-08-05: the earlier flat min() (a) was punishing tickers with a
    genuinely CLEAN recent window (SBUX, KO, PCG, B, XOM, MPT, CCL, FUBO,
    SOUN, AGNC all had recent_blowout_rate == 0.0, i.e. recent behavior
    BETTER than their own long-run rate) purely because a small-n Wilson
    bound is mechanically more conservative than a larger-n one -- a
    sampling artifact, not evidence -- while (b) under-penalizing genuinely
    severe cases the same scan surfaced (TER/BKNG/ADBE/TSLA: 75-100% recent
    blowout rates backed by real severity, e.g. TSLA's worst recent ratio
    5.2x implied). See config.EARNINGS_DETERIORATION_Z_LO/_HI's comment for
    the full investigation. `z` below is 0 (no discount) when recent_n or
    wilson_n is degenerate.

    A SEPARATE severity haircut is then applied off `worst_ratio` (present
    in every summary CSV format, old and new) -- see config.EARNINGS_
    SEVERITY_RATIO_LO/_HI/_MAX_HAIRCUT's comment. Live-verified 2026-08-05:
    the z-score fix above correctly let AAP back into a real strict-pool
    backtest (its blowout FREQUENCY isn't statistically unusual), but AAP
    then produced -$29,443 over just 6 trades in that same run -- its real
    risk was never frequency, it was that its worst historical blowout
    (3.72x implied) is a genuine outlier vs. the rest of that pool
    (next-highest 2.79x). Frequency and severity are independent risks; a
    ticker can pass the frequency check cleanly and still need this.

    Finally, a small ADDITIVE boost off `mean_ratio` -- see config.EARNINGS_
    EDGE_RATIO_LO/_HI/_MAX_BOOST's comment. Neither the frequency nor
    severity signals above look at how STRONG a ticker's average edge is;
    this rewards a ticker whose realized moves average well below its
    implied moves (a comfortably overpriced options market on this name)
    on top of whatever the frequency/severity signals already say.
    """
    floor = config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR if win_prob_floor is None else win_prob_floor
    ceil = config.KELLY_WIN_PROB_CEIL if win_prob_ceil is None else win_prob_ceil
    min_n = config.EARNINGS_TICKER_QUALITY_MIN_EVENTS if min_events is None else min_events
    min_recent_n = config.EARNINGS_TICKER_QUALITY_MIN_RECENT_EVENTS if min_recent_events is None else min_recent_events
    df = pd.read_csv(path)
    has_recent_col = "recent_events" in df.columns
    has_weighted_cols = "weighted_blowout_rate" in df.columns and "effective_n" in df.columns
    has_recent_rate_col = "recent_blowout_rate" in df.columns
    result = {}
    for _, row in df.iterrows():
        n = int(row["events"])
        if n < min_n:
            continue
        if has_recent_col and int(row["recent_events"]) < min_recent_n:
            continue
        if has_weighted_cols:
            wilson_n = float(row["effective_n"])
            wilson_blowout_rate = float(row["weighted_blowout_rate"])
        else:
            wilson_n = n
            wilson_blowout_rate = float(row["blowout_rate"])
        successes = (1.0 - wilson_blowout_rate) * wilson_n
        win_prob = _wilson_lower_bound(successes, wilson_n)

        if has_recent_rate_col and has_recent_col and pd.notna(row["recent_blowout_rate"]):
            recent_n = float(row["recent_events"])
            recent_blowout_rate = float(row["recent_blowout_rate"])
            recent_successes = (1.0 - recent_blowout_rate) * recent_n
            recent_win_prob = _wilson_lower_bound(recent_successes, recent_n)
            if recent_win_prob < win_prob and recent_n > 0 and wilson_n > 0:
                p_pool = (recent_blowout_rate * recent_n + wilson_blowout_rate * wilson_n) / (recent_n + wilson_n)
                se = math.sqrt(max(p_pool * (1.0 - p_pool), 1e-9) * (1.0 / recent_n + 1.0 / wilson_n))
                z = (recent_blowout_rate - wilson_blowout_rate) / se if se > 0 else 0.0
                z_lo, z_hi = config.EARNINGS_DETERIORATION_Z_LO, config.EARNINGS_DETERIORATION_Z_HI
                blend = min(max((z - z_lo) / (z_hi - z_lo), 0.0), 1.0)
                win_prob = win_prob - blend * (win_prob - recent_win_prob)

        if "worst_ratio" in df.columns and pd.notna(row["worst_ratio"]):
            sev_lo, sev_hi = config.EARNINGS_SEVERITY_RATIO_LO, config.EARNINGS_SEVERITY_RATIO_HI
            severity_blend = min(max((float(row["worst_ratio"]) - sev_lo) / (sev_hi - sev_lo), 0.0), 1.0)
            win_prob = win_prob * (1.0 - config.EARNINGS_SEVERITY_MAX_HAIRCUT * severity_blend)

        if "mean_ratio" in df.columns and pd.notna(row["mean_ratio"]):
            edge_lo, edge_hi = config.EARNINGS_EDGE_RATIO_LO, config.EARNINGS_EDGE_RATIO_HI
            edge_blend = min(max((edge_lo - float(row["mean_ratio"])) / (edge_lo - edge_hi), 0.0), 1.0)
            win_prob = win_prob + config.EARNINGS_EDGE_MAX_BOOST * edge_blend

        result[row["ticker"]] = min(max(win_prob, floor), ceil)
    return result


def load_ticker_iv_richness_baseline(path: str) -> dict[str, tuple[float, float]]:
    """
    Reads scripts/analyze_earnings_ticker_quality.py's --summary-csv output's
    `mean_implied_move_pct`/`std_implied_move_pct` columns (added 2026-08-05)
    into a {ticker: (mean, std)} dict -- each ticker's own historical
    distribution of decompose_event_iv's implied one-day move, for
    compute_iv_richness_boost to compare TODAY's implied move against. See
    config.EARNINGS_IV_RICHNESS_Z_LO/_HI's comment for why this is a
    deliberately separate signal from load_ticker_quality_win_probs above.
    Returns an empty dict (graceful no-op) for older summary CSVs that don't
    have these columns, or for any ticker with too little history (std
    undefined/zero/NaN with only 0-1 events) to compute a meaningful z-score.
    """
    df = pd.read_csv(path)
    if "mean_implied_move_pct" not in df.columns or "std_implied_move_pct" not in df.columns:
        return {}
    result = {}
    for _, row in df.iterrows():
        mean = row["mean_implied_move_pct"]
        std = row["std_implied_move_pct"]
        if pd.isna(mean) or pd.isna(std) or std <= 0:
            continue
        result[row["ticker"]] = (float(mean), float(std))
    return result


def compute_iv_richness_boost(today_implied_move_pct: float, mean_implied_move_pct: float, std_implied_move_pct: float) -> float:
    """
    Pure function: how much to ADD to a ticker's win_prob because today's
    implied move is unusually rich relative to this ticker's own historical
    implied-move distribution -- see config.EARNINGS_IV_RICHNESS_Z_LO/_HI/
    _MAX_BOOST's comment. Only ever boosts (never penalizes) -- a below-
    average implied move isn't evidence of anything wrong with the ticker,
    just a less attractive premium today, which sizing already reflects via
    the credit itself; this only rewards the unusually-rich-premium case.
    """
    if std_implied_move_pct <= 0:
        return 0.0
    z = (today_implied_move_pct - mean_implied_move_pct) / std_implied_move_pct
    z_lo, z_hi = config.EARNINGS_IV_RICHNESS_Z_LO, config.EARNINGS_IV_RICHNESS_Z_HI
    blend = min(max((z - z_lo) / (z_hi - z_lo), 0.0), 1.0)
    return config.EARNINGS_IV_RICHNESS_MAX_BOOST * blend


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


def decompose_event_iv(baseline_iv: float, event_iv: float, composite_window_trading_days: int | None = None) -> float:
    """
    Backs out an implied ONE-DAY move (as a fraction of spot, same units as
    implied_move_pct's straddle-derived figure) from `event_iv` (a 30-day-
    composite IV reading measured on/near an earnings date) and `baseline_iv`
    (a same-ticker reading from a period with no event in its window) -- see
    config.EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS's comment for why this
    proxy exists (no real historical short-dated option quote is obtainable
    for a past earnings date). Treats the composite window as N-1 "normal"
    days plus exactly one "event" day, and solves for that one day's implied
    stdev of return. Floors at the baseline daily move so event_iv <= baseline_iv
    (no detectable elevation) never produces a nonsensical negative variance.
    """
    n = config.EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS if composite_window_trading_days is None else composite_window_trading_days
    if baseline_iv <= 0 or event_iv <= 0 or n <= 1:
        return float("nan")
    baseline_daily_var = (baseline_iv**2) / 252.0
    event_day_var = n * (event_iv**2) / 252.0 - (n - 1) * baseline_daily_var
    return max(event_day_var, baseline_daily_var) ** 0.5


def decide_exit(
    realized_move_pct: float,
    implied_move_pct_: float,
    current_iv: float,
    baseline_iv: float,
    elapsed_minutes: float,
    premium_stop_triggered: bool = False,
) -> str | None:
    """
    Mechanical, non-discretionary exit-rule branching:
      1. Any breach of the implied move -> immediate 'breach_exit'.
      2. A mark-to-market premium stop (see _manage_exits's call site;
         `premium_stop_triggered` is a caller-computed bool, not raw dollar
         figures, so this function stays move/IV-only otherwise) -> 'stop_loss_exit'.
      3. Otherwise hold-and-poll: exit 'iv_crush_exit' once IV has crushed back
         toward baseline, or 'time_stop' once the hard hold-time limit is hit.
      4. Otherwise keep holding (returns None).

    premium_stop_triggered is checked BEFORE time_stop deliberately, not just
    appended after decide_exit as an afterthought fallback -- live-verified
    2026-07-30: at this project's once-per-day on_bar cadence, elapsed_minutes
    already exceeds EARNINGS_MAX_HOLD_MINUTES (90) by a full calendar day's
    worth of margin (1440 vs 90) on literally the FIRST post-entry check, so
    check_time_stop is already true essentially every time this function is
    ever called at all. A stop-loss check placed to run only "when nothing
    else already fired" would be checked behind time_stop and would never
    actually get a turn -- exactly what happened when this was first wired in
    as a post-hoc fallback in _manage_exits: silently dead across an entire
    1,534-trade backtest, 0 stop_loss_exit occurrences.
    """
    if is_breach(realized_move_pct, implied_move_pct_):
        return "breach_exit"
    if premium_stop_triggered:
        return "stop_loss_exit"
    if should_hold_for_crush(realized_move_pct, implied_move_pct_):
        if check_iv_crush_exit(current_iv, baseline_iv):
            return "iv_crush_exit"
        if check_time_stop(elapsed_minutes):
            return "time_stop"
    return None


def _nearest_strike_mid(chain: pd.DataFrame, call_put: str, target_strike: float, spot: float, max_distance_pct: float = 0.02) -> float | None:
    """
    Mid price of whichever row on `call_put`'s side has strike closest to
    `target_strike`, within `max_distance_pct` of spot -- NOT an exact-strike
    match. See _manage_exits's premium-stop-loss call site for why: backtest's
    MODELED chain regenerates its whole strike grid fresh every day, so an
    exact match against a prior day's strike essentially never hits. Returns
    None if the chain is empty or nothing is close enough to trust as a proxy
    for the actual traded strike's current value.
    """
    candidates = chain[chain["call_put"] == call_put]
    if candidates.empty or spot <= 0:
        return None
    distances = (candidates["strike"] - target_strike).abs()
    nearest_idx = distances.idxmin()
    if distances.loc[nearest_idx] > spot * max_distance_pct:
        return None
    return float(candidates.loc[nearest_idx, "mid"])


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
    def __init__(
        self,
        data_source,
        calendar_provider: EarningsCalendarProvider,
        contract_multiplier: float = 100.0,
        ticker_quality: dict[str, float] | None = None,
        iv_richness_baseline: dict[str, tuple[float, float]] | None = None,
    ):
        """
        `ticker_quality` (optional): ticker -> win_prob, e.g. loaded from
        scripts/analyze_earnings_ticker_quality.py's --summary-csv output via
        load_ticker_quality_win_probs below. Without it, every ticker sizes
        off config.KELLY_WIN_PROB_FLOOR (the most conservative, smallest-size
        assumption) rather than silently defaulting to some arbitrary neutral
        guess -- an ungraded ticker should never size as confidently as one
        with a validated track record.

        `iv_richness_baseline` (optional): ticker -> (mean_implied_move_pct,
        std_implied_move_pct), e.g. loaded via load_ticker_iv_richness_
        baseline below -- a SEPARATE, orthogonal "is today's premium unusually
        rich for this specific ticker" signal (see config.EARNINGS_IV_
        RICHNESS_Z_LO/_HI's comment), applied as a small win_prob boost on top
        of ticker_quality's historical-record score. Without it, sizing is
        unaffected -- purely additive, never required.
        """
        self.data_source = data_source
        self.calendar_provider = calendar_provider
        self.contract_multiplier = contract_multiplier
        self.ticker_quality = ticker_quality or {}
        self.iv_richness_baseline = iv_richness_baseline or {}
        self.open_positions: dict[str, EarningsPosition] = {}  # ticker -> position
        # Cumulative (never decremented on exit) capital-deployed tracking for
        # position_sizing.concentration_capped_qty -- see config.EARNINGS_MAX_
        # TICKER_CUMULATIVE_BPR_SHARE's comment for why this exists alongside
        # (not instead of) per-trade Kelly/BPR sizing.
        self.cumulative_bpr_by_ticker: dict[str, float] = {}
        self.cumulative_bpr_total: float = 0.0
        self.cumulative_trade_count: int = 0
        # Cumulative REALIZED PROFIT tracking (updated on exit, not entry) for
        # position_sizing.profit_capped_qty -- a different risk than the BPR
        # tracking above, see config.EARNINGS_MAX_TICKER_PROFIT_SHARE's comment.
        self.cumulative_realized_pnl_by_ticker: dict[str, float] = {}
        self.cumulative_realized_pnl_total: float = 0.0

    def build_entry_proposal(
        self, ticker: str, as_of_date, expiration, qty: int = 1, max_expiration_probe_days: int = 5
    ) -> tuple[TradeProposal, dict] | None:
        as_of_date = _to_date(as_of_date)
        target_expiration = _to_date(expiration)
        spot = self.data_source.get_spot(ticker, as_of_date)

        # Real single-name option chains only list SPECIFIC expiration dates
        # (typically weekly Fridays, sometimes also Mon/Wed for very liquid
        # names) -- unlike backtest/data_loader.py's MODELED chains, which
        # happily synthesize a chain for whatever date is requested. Live-
        # verified 2026-07-29: _scan_and_enter's target (as_of_date + BDay(1),
        # the literal next business day) returned a genuinely EMPTY chain for
        # every single candidate on a Wednesday -- Thursday isn't a listed
        # expiration for these names (confirmed directly against IBKR: 0
        # contract records for the Thursday date, 68 for the following
        # Friday) -- and build_entry_proposal had no logging on this path, so
        # every candidate failed with zero trades and zero visible reason.
        # Probe forward day-by-day (skipping weekends outright) for the
        # nearest date that actually returns a non-empty chain, rather than
        # assuming the target date is always tradable. offset=0 is tried
        # first, so backtest mode (whose MODELED chain is never empty) always
        # resolves on the very first try -- this is a no-op there.
        chain = pd.DataFrame()
        expiration = target_expiration
        for offset in range(max_expiration_probe_days + 1):
            candidate = (pd.Timestamp(target_expiration) + pd.Timedelta(days=offset)).date()
            if candidate.weekday() >= 5:  # Sat=5, Sun=6
                continue
            chain = self.data_source.get_chain(ticker, candidate, as_of_date)
            if not chain.empty:
                expiration = candidate
                break
        if chain.empty:
            logger.debug(
                "No listed option expiration found for %s within %d days of %s -- skipping entry.",
                ticker, max_expiration_probe_days, target_expiration,
            )
            return None

        if str(chain.iloc[0].get("source")) == "MODELED":
            chain = self._reprice_modeled_chain(ticker, as_of_date, expiration, spot, chain)
            if chain is None or chain.empty:
                logger.debug("%s on %s: modeled chain reprice returned empty/None -- skipping entry.", ticker, as_of_date)
                return None

        # The market's implied ONE-DAY MOVE is always measured from the TRUE
        # ATM (0.50-delta) legs, regardless of EARNINGS_STRUCTURE -- this is a
        # "what does the market expect" question, independent of "which
        # strikes do we actually sell." Conflating the two would make
        # is_breach's move threshold silently drift with whatever strikes a
        # strangle happens to select. See config.EARNINGS_STRUCTURE's comment.
        atm_call_row = select_by_delta(chain, 0.50, "CALL", tolerance=0.15)
        atm_put_row = select_by_delta(chain, 0.50, "PUT", tolerance=0.15)
        if atm_call_row is None or atm_put_row is None:
            logger.debug(
                "%s on %s: no ATM CALL/PUT within 0.50+/-0.15 delta found in the %s expiration chain "
                "(%d rows) -- skipping entry.",
                ticker, as_of_date, expiration, len(chain),
            )
            return None
        atm_straddle_mid = float(atm_call_row["mid"] + atm_put_row["mid"])
        move_pct = implied_move_pct(atm_straddle_mid, spot)

        if config.EARNINGS_STRUCTURE in ("strangle", "iron_condor"):
            # iron_condor's SHORT legs are selected identically to a plain
            # strangle's -- it's the same short strangle with protective long
            # wings added below; only the wing-selection step distinguishes
            # the two, so both share this branch rather than duplicating it.
            target_delta = config.EARNINGS_STRANGLE_TARGET_DELTA
            tolerance = config.EARNINGS_STRANGLE_DELTA_TOLERANCE
            call_row = select_by_delta(chain, target_delta, "CALL", tolerance=tolerance)
            put_row = select_by_delta(chain, target_delta, "PUT", tolerance=tolerance)
            structure = "short_strangle"
        else:
            call_row, put_row = atm_call_row, atm_put_row
            structure = "short_straddle"
        if call_row is None or put_row is None:
            logger.debug(
                "%s on %s: no %s CALL/PUT found in the %s expiration chain (%d rows) -- skipping entry.",
                ticker, as_of_date, config.EARNINGS_STRUCTURE, expiration, len(chain),
            )
            return None

        # See strategies/etf_premium.py's identical guard: a Black-Scholes MODELED
        # chain has no real open interest/volume to gate on, so the liquidity
        # filter only applies to real (HISTORICAL/live) quotes.
        if str(call_row.get("source")) != "MODELED":
            for row in (call_row, put_row):
                oi = row.get("open_interest")
                vol = row.get("volume")
                if oi is None or oi < config.EARNINGS_MIN_OPEN_INTEREST:
                    logger.debug(
                        "%s on %s: %s %s leg open_interest=%s below EARNINGS_MIN_OPEN_INTEREST=%s -- skipping entry.",
                        ticker, as_of_date, row.get("call_put"), expiration, oi, config.EARNINGS_MIN_OPEN_INTEREST,
                    )
                    return None
                if vol is None or vol < config.EARNINGS_MIN_VOLUME:
                    logger.debug(
                        "%s on %s: %s %s leg volume=%s below EARNINGS_MIN_VOLUME=%s -- skipping entry.",
                        ticker, as_of_date, row.get("call_put"), expiration, vol, config.EARNINGS_MIN_VOLUME,
                    )
                    return None

        legs = [
            Leg(call_put="CALL", side="SHORT", strike=float(call_row["strike"]), qty=qty),
            Leg(call_put="PUT", side="SHORT", strike=float(put_row["strike"]), qty=qty),
        ]
        wing_call_row = wing_put_row = None
        if config.EARNINGS_STRUCTURE == "iron_condor":
            wings = vrp_sizing.build_iron_condor_wings(chain)
            if wings is None:
                # Never fabricate a strike or silently fall back to an
                # unprotected naked strangle at a defined-risk-sized qty --
                # see risk/vrp_sizing.py::build_iron_condor_wings' docstring
                # and strategies/etf_premium.py's identical guard.
                logger.debug(
                    "%s on %s: no %.2f-delta wing strikes found in the %s expiration chain "
                    "(%d rows) for iron condor protection -- skipping entry.",
                    ticker, as_of_date, config.VRP_SIZING_WING_DELTA, expiration, len(chain),
                )
                return None
            wing_call_row, wing_put_row = wings
            legs.append(Leg(call_put="CALL", side="LONG", strike=float(wing_call_row["strike"]), qty=qty))
            legs.append(Leg(call_put="PUT", side="LONG", strike=float(wing_put_row["strike"]), qty=qty))
            structure = "iron_condor"
        entry_iv = float((call_row["iv"] + put_row["iv"]) / 2)  # IV of the legs actually traded, not necessarily ATM
        # The IV-crush exit target is the *non-event* IV floor, not the
        # event-inflated IV we're selling into — pull it from recent history
        # (pre-event) rather than reusing entry_iv, which would make
        # check_iv_crush_exit trivially true the moment IV stops rising.
        baseline_iv = self._pre_event_baseline_iv(ticker, as_of_date)
        if baseline_iv is None:
            baseline_iv = entry_iv

        proposal = TradeProposal(
            # uuid suffix matches strategies/etf_premium.py's identical pattern --
            # without it, re-running a backtest over the same date range collides
            # on trades.trade_id's UNIQUE constraint (ticker+date alone repeats).
            trade_id=f"earnings_premium-{ticker}-{as_of_date.isoformat()}-{uuid.uuid4().hex[:8]}",
            strategy="earnings_premium",
            underlying=ticker,
            structure=structure,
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
            "wing_call_row": wing_call_row,
            "wing_put_row": wing_put_row,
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

    def _far_baseline_iv(self, ticker: str, as_of_date, lookback_days: int = 20, gap_trading_days: int = 10) -> float | None:
        """
        Mean IV over `lookback_days` trading days, ending `gap_trading_days`
        trading days before `as_of_date` -- a properly gapped "no nearby
        event" baseline for decompose_event_iv. Deliberately separate from
        _pre_event_baseline_iv (which uses the days right up against the
        event, for the IV-crush EXIT check's different question -- "has IV
        fallen back to non-event levels" -- not "what was IV before this
        event started influencing it at all", which is what a variance
        decomposition needs a genuinely uncontaminated reading for).
        """
        get_iv_series = getattr(self.data_source, "get_iv_series", None)
        if get_iv_series is None:
            return None
        try:
            iv_series = get_iv_series(ticker)
        except Exception:
            return None
        cutoff = pd.Timestamp(_to_date(as_of_date)) - pd.Timedelta(days=1)
        window = iv_series[iv_series.index <= cutoff]
        if len(window) <= gap_trading_days:
            return None
        far_window = window.iloc[: len(window) - gap_trading_days]
        if far_window.empty:
            return None
        return float(far_window.iloc[-lookback_days:].mean())

    def _reprice_modeled_chain(self, ticker: str, as_of_date: date, expiration: date, spot: float, raw_chain: pd.DataFrame):
        """
        Re-models `raw_chain` (which data_source.get_chain priced off the
        ticker's raw daily composite IV) using decompose_event_iv's implied
        one-day move instead -- live-verified 2026-07-24: pricing a 1-day
        event straddle directly off the raw composite IV badly underprices
        it (a 24-ticker backtest lost -$360,077/5yr, every single ticker
        net-negative, 22% win rate -- systematic underpricing, not noise).
        See config.EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS's comment for why
        this proxy exists instead of a real historical short-dated quote (not
        obtainable -- IBKR has no queryable history for expired contracts).
        Falls back to `raw_chain` unchanged if a baseline IV isn't available.
        """
        from backtest.data_loader import model_chain_snapshot

        event_iv = float(raw_chain.iloc[0]["iv"])
        baseline_iv = self._far_baseline_iv(ticker, as_of_date)
        if baseline_iv is None:
            return raw_chain
        decomposed_daily_move = decompose_event_iv(baseline_iv, event_iv)
        if math.isnan(decomposed_daily_move):
            return raw_chain
        t_years = max((expiration - as_of_date).days, 1) / 365.0
        effective_annual_iv = decomposed_daily_move / (t_years**0.5)
        return model_chain_snapshot(ticker, as_of_date, expiration, spot, effective_annual_iv)

    def enter_position(self, engine, ticker: str, as_of_date, expiration, mode: str) -> str | None:
        # qty=1 preview: strike selection and mid prices don't depend on qty,
        # only used here to price/size the trade before knowing the real qty
        # -- same two-step pattern strategies/etf_premium.py's enter_position
        # uses (see position_sizing.size_dynamic_entry's docstring).
        built = self.build_entry_proposal(ticker, as_of_date, expiration, qty=1)
        if built is None:
            return None
        proposal, meta = built

        win_prob = self.ticker_quality.get(ticker, config.KELLY_WIN_PROB_FLOOR)
        iv_baseline = self.iv_richness_baseline.get(ticker)
        if iv_baseline is not None:
            baseline_mean, baseline_std = iv_baseline
            boost = compute_iv_richness_boost(meta["implied_move_pct"], baseline_mean, baseline_std)
            win_prob = min(win_prob + boost, config.KELLY_WIN_PROB_CEIL)
        is_iron_condor = proposal.structure == "iron_condor"
        sized = position_sizing.size_earnings_entry(
            nav=engine.net_liq,
            portfolio_open_bpr=engine.portfolio_open_bpr,
            ticker_open_bpr=engine.bpr_by_ticker.get(ticker, 0.0),
            win_prob=win_prob,
            spot=proposal.underlying_price,
            call_strike=float(meta["call_row"]["strike"]),
            put_strike=float(meta["put_row"]["strike"]),
            call_mid=float(meta["call_row"]["mid"]),
            put_mid=float(meta["put_row"]["mid"]),
            contract_multiplier=self.contract_multiplier,
            is_iron_condor=is_iron_condor,
            wing_call_strike=float(meta["wing_call_row"]["strike"]) if is_iron_condor else None,
            wing_put_strike=float(meta["wing_put_row"]["strike"]) if is_iron_condor else None,
            wing_call_mid=float(meta["wing_call_row"]["mid"]) if is_iron_condor else None,
            wing_put_mid=float(meta["wing_put_row"]["mid"]) if is_iron_condor else None,
        )
        if sized.qty <= 0:
            logger.debug(
                "Skipping %s entry for %s on %s -- no BPR headroom or no positive Kelly-sized edge "
                "(win_prob=%.3f, per_contract_bpr=%.2f)",
                proposal.structure, ticker, as_of_date, win_prob, sized.per_contract_bpr,
            )
            return None

        if self.cumulative_trade_count >= config.EARNINGS_CONCENTRATION_CAP_MIN_TRADES:
            capped_qty = position_sizing.concentration_capped_qty(
                ticker_cumulative_bpr=self.cumulative_bpr_by_ticker.get(ticker, 0.0),
                total_cumulative_bpr=self.cumulative_bpr_total,
                per_contract_bpr=sized.per_contract_bpr,
                requested_qty=sized.qty,
                max_ticker_share=config.EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE,
            )
            if capped_qty < sized.qty:
                logger.debug(
                    "Concentration cap trimmed %s qty %d -> %d for %s on %s -- this ticker's cumulative "
                    "capital deployed is approaching %.0f%% of the book's total",
                    proposal.structure, sized.qty, capped_qty, ticker, as_of_date,
                    config.EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE * 100,
                )
            sized.qty = capped_qty
            if sized.qty <= 0:
                return None

            profit_capped = position_sizing.profit_capped_qty(
                ticker_cumulative_profit=self.cumulative_realized_pnl_by_ticker.get(ticker, 0.0),
                total_cumulative_profit=self.cumulative_realized_pnl_total,
                requested_qty=sized.qty,
                max_ticker_profit_share=config.EARNINGS_MAX_TICKER_PROFIT_SHARE,
            )
            if profit_capped < sized.qty:
                logger.debug(
                    "Profit-concentration cap trimmed %s qty %d -> %d for %s on %s -- this ticker's "
                    "cumulative realized profit is approaching %.0f%% of the book's total",
                    proposal.structure, sized.qty, profit_capped, ticker, as_of_date,
                    config.EARNINGS_MAX_TICKER_PROFIT_SHARE * 100,
                )
            sized.qty = profit_capped
            if sized.qty <= 0:
                return None

        for leg in proposal.legs:
            leg.qty = sized.qty

        call_credit = engine.fill_leg(float(meta["call_row"]["mid"]), "SELL")
        put_credit = engine.fill_leg(float(meta["put_row"]["mid"]), "SELL")

        if is_iron_condor:
            wing_call_debit = engine.fill_leg(float(meta["wing_call_row"]["mid"]), "BUY")
            wing_put_debit = engine.fill_leg(float(meta["wing_put_row"]["mid"]), "BUY")
            net_credit = (call_credit + put_credit - wing_call_debit - wing_put_debit) * self.contract_multiplier * sized.qty
            proposal.credit_received = net_credit
            proposal.max_theoretical_loss = vrp_sizing.compute_iron_condor_max_loss(
                short_call_strike=float(meta["call_row"]["strike"]),
                long_call_strike=float(meta["wing_call_row"]["strike"]),
                short_put_strike=float(meta["put_row"]["strike"]),
                long_put_strike=float(meta["wing_put_row"]["strike"]),
                net_credit=net_credit,
                contract_multiplier=self.contract_multiplier,
                qty=sized.qty,
            )
            # For a defined-risk credit spread, the max theoretical loss IS
            # the margin requirement -- not an approximation, unlike the
            # naked case below. Matches strategies/etf_premium.py's identical
            # convention.
            proposal.bpr = proposal.max_theoretical_loss
        else:
            proposal.credit_received = (call_credit + put_credit) * self.contract_multiplier * sized.qty
            proposal.bpr = sized.per_contract_bpr * sized.qty

        trade_id = engine.enter_trade(
            proposal,
            entry_ts=_to_date(as_of_date).isoformat(),
            strategy_name="earnings_premium",
            expiration=meta["expiration"].isoformat(),
            entry_iv=meta["entry_iv"],
            entry_delta=0.50,
            baseline_iv=meta["baseline_iv"],
            implied_move_pct=meta["implied_move_pct"],
            entry_underlying_price=meta["spot"],
        )
        if trade_id is None:
            return None

        # Only counts toward cumulative concentration tracking once the trade
        # is actually confirmed booked -- engine.enter_trade can still reject
        # above (e.g. bankroll.check_trade_risk's own portfolio caps), and
        # crediting a phantom trade here would corrupt the concentration math.
        actual_bpr = sized.per_contract_bpr * sized.qty
        self.cumulative_bpr_by_ticker[ticker] = self.cumulative_bpr_by_ticker.get(ticker, 0.0) + actual_bpr
        self.cumulative_bpr_total += actual_bpr
        self.cumulative_trade_count += 1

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
        # Sorted by win_prob (best first) before truncating to EARNINGS_MAX_NAMES_
        # PER_NIGHT -- live-verified 2026-08-07: EarningsCalendarProvider.get_
        # earnings_tonight's return order is whatever the caller's underlying
        # calendar happens to store candidates in (e.g. StubEarningsCalendarProvider
        # just returns dict-insertion order, which in practice ends up ALPHABETICAL
        # when the calendar CSV is built via a date-then-ticker sort, as every
        # calendar-building script in this project does). A flat list[:10] truncation
        # on that order means alphabetically-early tickers (AEM, AGNC) silently win a
        # crowded night's 10 slots over alphabetically-late ones (SBUX, WEC, XOM) --
        # NOTHING to do with which is the better trade. Caught expanding the ticker
        # pool to 23 names: SBUX (win_prob 0.71, this strategy's best performer) and
        # WEC (0.83, the single highest-confidence ticker in the whole pool) both
        # went from real, positive-PnL trades in a smaller pool to ZERO trades once
        # more alphabetically-early names joined and crowded them out on shared
        # report nights -- an artifact of list order, not evidence either ticker got
        # worse. Sorting by confidence first means a capacity-constrained night
        # spends its limited slots on the tickers actually worth the most, an
        # unrelated, pre-existing (not this-refactor's) unrated-ticker default of
        # KELLY_WIN_PROB_FLOOR (0.50) breaks ties the same way enter_position's own
        # win_prob lookup already does.
        candidates = sorted(candidates, key=lambda t: self.ticker_quality.get(t, config.KELLY_WIN_PROB_FLOOR), reverse=True)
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
            # Nearest expiration to the event: the next trading day (1-DTE straddle
            # held overnight through the event window). NOT as_of_date itself (0
            # DTE) -- Black-Scholes at zero time-to-expiry degenerates to a step
            # function (delta is only ever 0 or 1, never near 0.50), so
            # select_by_delta's ATM straddle search in build_entry_proposal could
            # never match any modeled strike and every entry would silently fail.
            expiration = (pd.Timestamp(as_of_date) + pd.tseries.offsets.BDay(1)).date()
            trade_id = self.enter_position(engine, ticker, as_of_date, expiration, mode=config.MODE)
            if trade_id is not None:
                earnings_risk_used += engine.open_positions[trade_id].risk

    def _manage_exits(self, engine, as_of_date) -> None:
        for ticker, position in list(self.open_positions.items()):
            spot = self.data_source.get_spot(ticker, as_of_date)
            realized_move = abs(spot - position.entry_underlying_price) / position.entry_underlying_price

            # Explicit side filter (not just call_put) -- an iron_condor
            # position has TWO CALL legs (the short and the long wing), so a
            # call_put-only match would be order-dependent on proposal.legs'
            # construction order rather than robustly picking the short leg.
            call_leg = next(leg for leg in position.proposal.legs if leg.call_put == "CALL" and leg.side == "SHORT")
            put_leg = next(leg for leg in position.proposal.legs if leg.call_put == "PUT" and leg.side == "SHORT")
            is_iron_condor = position.proposal.structure == "iron_condor"
            wing_call_leg = wing_put_leg = None
            if is_iron_condor:
                wing_call_leg = next(leg for leg in position.proposal.legs if leg.call_put == "CALL" and leg.side == "LONG")
                wing_put_leg = next(leg for leg in position.proposal.legs if leg.call_put == "PUT" and leg.side == "LONG")

            chain = self.data_source.get_chain(ticker, position.expiration, as_of_date)
            if not chain.empty and str(chain.iloc[0].get("source")) == "MODELED":
                # Reprice through the SAME decompose_event_iv pipeline
                # build_entry_proposal uses at entry -- live-verified
                # 2026-07-30: without this, entry premium reflects the
                # corrected (properly event-elevated) IV while exit-day
                # mark-to-market reflected the raw, uncorrected composite IV
                # reading, which this project already established badly
                # UNDERPRICES a 1-day event option (see _reprice_modeled_
                # chain's own docstring: a 24-ticker backtest lost -$360,077/5yr
                # from exactly this mismatch, before that fix). That
                # inconsistency made the new premium-based stop-loss below
                # nearly impossible to trigger in backtest mode: an entry
                # priced "correctly" (higher) against an exit priced
                # "incorrectly" (lower, uncorrected) almost never shows
                # cost-to-close growing past credit_received. Repricing
                # exit-day too keeps both sides of the comparison consistent
                # -- and correctly reflects that a POST-event day's raw
                # composite IV, once genuinely crushed, decomposes back down
                # toward baseline anyway (decompose_event_iv floors there),
                # not still elevated as if the event hadn't happened yet.
                reprice_result = self._reprice_modeled_chain(ticker, as_of_date, position.expiration, spot, chain)
                if reprice_result is not None and not reprice_result.empty:
                    chain = reprice_result
            current_iv = position.baseline_iv
            mtm_call_mid = mtm_put_mid = None  # today's raw mids for the TRADED strikes, if available
            mtm_wing_call_mid = mtm_wing_put_mid = None  # same, for the long wing legs (iron_condor only)
            if not chain.empty:
                atm_call_row = select_by_delta(chain, 0.50, "CALL", tolerance=0.15)
                atm_put_row = select_by_delta(chain, 0.50, "PUT", tolerance=0.15)
                if atm_call_row is not None and atm_put_row is not None:
                    current_iv = float((atm_call_row["iv"] + atm_put_row["iv"]) / 2)
                # Mark-to-market at the ACTUAL traded strikes (not re-selected by
                # delta, which drifts once the underlying has moved) for the new
                # premium-based stop-loss below -- NEAREST strike, not an exact
                # match. Live-verified 2026-07-30: an exact-match lookup left the
                # stop-loss silently dead across an entire 1,534-trade backtest --
                # backtest/data_loader.py's MODELED chain regenerates a brand new
                # strike grid (different spacing, different offset) around the
                # CURRENT spot every single day, so entry day's exact strike
                # essentially never reappears verbatim in a later day's chain. Real
                # listed option strikes don't do this (a live/paper chain's strikes
                # are fixed, so nearest-match and exact-match agree there) -- this
                # is purely a backtest-modeling artifact, but a real one that would
                # have made this whole feature a no-op in every backtest.
                mtm_call_mid = _nearest_strike_mid(chain, "CALL", call_leg.strike, spot)
                mtm_put_mid = _nearest_strike_mid(chain, "PUT", put_leg.strike, spot)
                if is_iron_condor:
                    mtm_wing_call_mid = _nearest_strike_mid(chain, "CALL", wing_call_leg.strike, spot)
                    mtm_wing_put_mid = _nearest_strike_mid(chain, "PUT", wing_put_leg.strike, spot)

            # Genuine mark-to-market premium stop, evaluated BEFORE decide_exit
            # (not as a fallback checked only when it returns None) -- reuses
            # risk.bankroll's already-tested credit-stop primitive rather than
            # reimplementing it. Matters most for strangles: an OTM strangle's
            # cost-to-close can balloon from a pure IV/vega spike well before
            # the underlying's move is large enough to trip is_breach's
            # move-based threshold at all -- see config.EARNINGS_STOP_LOSS_
            # MULTIPLE_OF_CREDIT's and decide_exit's docstrings for why this
            # MUST be checked ahead of time_stop, not behind it.
            premium_stop_triggered = False
            wings_priced = not is_iron_condor or (mtm_wing_call_mid is not None and mtm_wing_put_mid is not None)
            if mtm_call_mid is not None and mtm_put_mid is not None and wings_priced:
                qty_preview = call_leg.qty
                mtm_cost_to_close = mtm_call_mid + mtm_put_mid
                if is_iron_condor:
                    # Net of what closing the long wings would recover -- the
                    # same net-of-wings convention entry uses (enter_position's
                    # net_credit), so this stays comparable to credit_received.
                    mtm_cost_to_close -= mtm_wing_call_mid + mtm_wing_put_mid
                total_cost_to_close = mtm_cost_to_close * position.proposal.contract_multiplier * qty_preview
                premium_stop_triggered = bankroll.check_credit_stop_loss(
                    position.proposal.credit_received, total_cost_to_close,
                    multiple=config.EARNINGS_STOP_LOSS_MULTIPLE_OF_CREDIT,
                )

            elapsed_minutes = max((as_of_date - position.entry_date).days, 0) * 24 * 60
            reason = decide_exit(
                realized_move, position.implied_move_pct, current_iv, position.baseline_iv, elapsed_minutes,
                premium_stop_triggered=premium_stop_triggered,
            )
            if reason is None:
                continue
            # close_price is kept as the per-CONTRACT combined intrinsic (unscaled by
            # qty) -- that's its established meaning elsewhere (e.g. what gets stored
            # as the journal's exit_price) -- but realized_pnl must scale by qty, the
            # same convention risk/friday_roll.py's equivalent ETF exit code already
            # uses (`close_price * proposal.contract_multiplier * leg.qty`). Missing
            # that scaling here was a real, confirmed bug: live-verified 2026-07-29,
            # a backtest run showed a 100% win rate across 48 trades -- including
            # every one of 21 "breach" exits, which by construction should often be
            # losses -- because the exit cost was being priced as if only ONE
            # contract were being bought back, no matter how many qty Kelly sizing
            # had actually opened (routinely >1). Confirmed against a real trade
            # (PPG, entry 2025-01-30): a real ~6% move against a 1.2% implied move
            # (a 5x breach) still reported a $270 GAIN under the buggy formula.
            if reason == "stop_loss_exit":
                # Bare intrinsic would be self-contradictory here: the whole
                # trigger is "the option's current MARKET PRICE (not just
                # intrinsic) has grown too expensive" -- live-verified
                # 2026-07-30 while writing this exit path's own test: an OTM
                # strangle whose premium spiked purely from IV/vega (strikes
                # never actually touched) still has ZERO intrinsic value, so
                # booking the exit at intrinsic produced a nonsensical WIN
                # immediately after a "stop LOSS" fired. Use the same mark-
                # to-market mids that triggered the stop, each still going
                # through fill_leg for the same slippage treatment every
                # other exit reason's close_price gets.
                close_price = engine.fill_leg(mtm_call_mid, "BUY") + engine.fill_leg(mtm_put_mid, "BUY")
                if is_iron_condor:
                    # Selling the long wings back partially offsets the cost
                    # of buying back the shorts -- same net-of-wings
                    # convention as entry and the premium-stop check above.
                    close_price -= engine.fill_leg(mtm_wing_call_mid, "SELL") + engine.fill_leg(mtm_wing_put_mid, "SELL")
            else:
                # CORRECTED 2026-09-01 (was: bare intrinsic for every non-
                # stop_loss_exit close, i.e. every breach_exit/iv_crush_exit/
                # time_stop -- the overwhelming majority of this project's
                # exits). Intrinsic-only pricing treats the close as an
                # assignment/settlement event, but that's not what's actually
                # happening: _manage_exits runs the day AFTER entry and closes
                # via an active BUY order against a still-live market, not at
                # literal expiration. Real-data forensics (dolthub, 325 exit-
                # covered trades from the "Can the Edge Be Measured?" research
                # pass) found this priced the exit at exactly $0.00 for an OTM
                # leg in a large share of cases, while the real market's ask
                # on that same date/strike ran $122-$740/contract -- see
                # MEMORY earnings_premium_edge_measurement_correction_2026_09_01.
                # Use the SAME mark-to-market mids already computed above for
                # the premium-stop check (mtm_call_mid/mtm_put_mid) -- real
                # quotes when the chain source is HISTORICAL, or the reprised
                # MODELED mid otherwise -- through fill_leg for the same
                # slippage treatment stop_loss_exit's close_price already
                # gets. Falls back to the old intrinsic-only behavior only
                # when no mid is obtainable at all (should be rare: get_chain
                # always returns a MODELED chain in backtest; a genuinely
                # missing live/paper quote is the real trigger for this path).
                if mtm_call_mid is not None and mtm_put_mid is not None:
                    close_price = engine.fill_leg(mtm_call_mid, "BUY") + engine.fill_leg(mtm_put_mid, "BUY")
                else:
                    close_price = 0.0
                    for leg in (call_leg, put_leg):
                        intrinsic = max(spot - leg.strike, 0.0) if leg.call_put == "CALL" else max(leg.strike - spot, 0.0)
                        close_price += engine.fill_leg(intrinsic, "BUY")
                if is_iron_condor:
                    # LONG legs carry no assignment risk and settle at exact
                    # intrinsic value, no slippage -- same convention
                    # risk/friday_roll.py's close_expiring_position already
                    # establishes for an ETF iron condor's wings (it settles
                    # them via fills.simulate_expiration_settlement, never
                    # engine.fill_leg). Only the breached SHORT leg above pays
                    # a real buy-back slippage cost -- see compute_iron_condor_
                    # max_loss's docstring for why that asymmetry is expected,
                    # not a bug. NOTE: this is inconsistent with the
                    # stop_loss_exit branch above, which prices wings at real
                    # mtm mid instead -- left as-is here (not in this fix's
                    # scope, which targets the SHORT-leg $0.00 finding
                    # specifically) but flagged for a future decision.
                    for leg in (wing_call_leg, wing_put_leg):
                        intrinsic = max(spot - leg.strike, 0.0) if leg.call_put == "CALL" else max(leg.strike - spot, 0.0)
                        close_price -= intrinsic
            qty = call_leg.qty  # both legs share the same qty -- see enter_position's `for leg in proposal.legs: leg.qty = sized.qty`

            realized_pnl = position.proposal.credit_received - close_price * position.proposal.contract_multiplier * qty
            engine.exit_trade(
                trade_id=position.trade_id,
                exit_ts=as_of_date.isoformat(),
                exit_price=close_price,
                exit_reason=reason,
                realized_pnl=realized_pnl,
            )
            # See risk.position_sizing.profit_capped_qty's docstring -- tracked
            # here (on exit) rather than at entry since realized profit is only
            # known once a position closes.
            self.cumulative_realized_pnl_by_ticker[ticker] = (
                self.cumulative_realized_pnl_by_ticker.get(ticker, 0.0) + realized_pnl
            )
            self.cumulative_realized_pnl_total += realized_pnl
            del self.open_positions[ticker]
            self._on_position_closed(ticker, reason, realized_pnl)

    def _on_position_closed(self, ticker: str, exit_reason: str, realized_pnl: float) -> None:
        """
        No-op template-method hook, called once per position close from
        _manage_exits above, right after the trade is fully booked (journal
        write + cumulative-P&L tracking done). Exists purely so a subclass
        (see EarningsPremiumV2Strategy's recent-breach cooldown, added
        2026-08-28) can react to an exit's OUTCOME without overriding all of
        _manage_exits' ~170 lines of chain-repricing/mark-to-market/exit-
        mechanics logic. Deliberately does nothing here -- this base class's
        behavior is completely unchanged by this hook's existence.
        """
        pass
