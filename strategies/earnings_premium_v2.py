"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Earnings Premium V2: a research-informed variant of strategies/earnings_premium.py
(the LIVE, still-actively-maintained naked-strangle strategy -- unaffected by this
file), built by subclassing it rather than copy-pasting its ~650 lines of chain
probing / exit mechanics / position tracking, which this module reuses unchanged.

Origin and honest scope. This module operationalizes a subset of the ideas in a
user-supplied research design document (`earnings_vrp_research_design.md`, a
30-section institutional-grade quant research spec for earnings VRP harvesting).
That document's full architecture requires data this project mostly does not
have: full point-in-time accruals/earnings-quality data (Section 4), tick-level
signed options-flow and dealer positioning data (GEX/directional-flow scoring,
Sections 7-9), and enough real historical options-chain density to calibrate a
Merton jump-diffusion model per name (Section 10). None of that is faked here.
One partial exception, added 2026-08-27: scripts/download_earnings_calendar.py's
Alpha Vantage pull (already run for this project's calendar-building, cached in
output/earnings_raw/{ticker}.json) already includes each historical quarter's
reportedEPS/estimatedEPS/surprisePercentage -- most of what Section 3.1's SUE
needs, just never previously extracted as a feature. It's missing analyst
forecast DISPERSION (Alpha Vantage gives the consensus mean, not the spread of
individual estimates), so `compute_sue_variance` below is a genuine but partial
stand-in for the doc's normalized SUE, not the real thing. What else IS already
present in this project, independently built up over many prior sessions and
reused as-is:

  - A persistent, name-level "how well does the options market price this
    ticker's earnings" track record (scripts/analyze_earnings_ticker_quality.py's
    mean_ratio/worst_ratio/weighted_blowout_rate, read via
    earnings_premium.load_ticker_quality_win_probs) -- this IS the research
    doc's Section 2 "historical RM/EM" concept, just built independently and
    earlier, under different names, and already Wilson-bound/recency-weighted
    per that script's own docstring.
  - A per-ticker "is today's implied move unusually rich vs. this ticker's own
    norm" z-score (earnings_premium.compute_iv_richness_boost /
    load_ticker_iv_richness_baseline) -- this IS the research doc's Section 12
    NVRP concept (event variance richness vs. a ticker-specific physical-measure
    baseline), again pre-existing.
  - A single-event-day variance decomposition (earnings_premium.decompose_event_iv)
    -- a simplified, single-parameter version of the research doc's Section 1.2
    term-structure differencing (splits a composite IV reading into an ordinary
    daily component plus one event-day component; the real V_E extraction uses
    two listed expirations instead of a fixed day-count assumption, which this
    project's data doesn't support for backtest MODELED chains).

What THIS module adds that is genuinely new here:

  1. `compute_skew_features` -- Section 5.2's quadratic IV(log-moneyness) fit
     (skew slope/curvature), computed from whatever strikes exist in the chain
     at entry time. IMPORTANT CAVEAT, stated once here and not repeated at every
     call site: backtest/data_loader.py's MODELED chain (this project's dominant
     backtest chain source -- 100% of trades in every pool backtest run so far)
     prices every strike off ONE flat IV with no smile by construction, so this
     feature is trivially ~0 for MODELED chains and only meaningful for real
     (HISTORICAL/live) chains. It is therefore wired as a DIAGNOSTIC/LOGGED
     field only, never a gate or scoring input -- there is no backtest data in
     this project that could validate a skew-based threshold (research design
     doc Section 26's discipline: no feature earns a gating role without
     demonstrated incremental out-of-sample contribution, and that
     demonstration is impossible here until real-chain history is accumulated).
  2. An explicit, named hierarchical veto cascade (`veto_cascade`, Section 19)
     replacing the blended, single win_prob number legacy's
     load_ticker_quality_win_probs produces -- every candidate can be traced to
     exactly which layer passed or failed it, which is what makes
     scratchpad's dashboard's veto-funnel view possible at all. Three hard
     layers, not the doc's four: liquidity, tail-risk (extreme worst_ratio),
     and VRP-richness. Section 19's fourth layer (a hard cutoff on historical
     quiet-probability) is deliberately NOT implemented as a categorical veto
     -- see veto_cascade's own docstring for why (a first-pass version of it
     rejected 82% of candidates and gutted backtest P&L by contradicting an
     already-settled user design decision against hard win_prob cutoffs).
     quiet_win_prob still drives ranking (composite_score) and sizing.
  3. A multiplicative composite score (`composite_score`, Section 28) used to
     RANK candidates that already passed every veto layer, instead of legacy's
     single win_prob (which already has severity/richness baked in additively).
  4. Per-EVENT structure selection (`choose_structure`, Section 22) -- iron
     condor once a ticker's tail-risk score is material-but-not-veto-level,
     plain strangle otherwise -- replacing this session's earlier ad hoc,
     hand-picked "risky_tickers.txt" static list with a continuous, principled
     rule driven by the same worst_ratio severity data load_ticker_quality_
     win_probs already reads. TWICE CORRECTED, see MEMORY earnings_premium_
     v2_iron_condor_never_sizes.md for the full account -- summary: (1)
     2026-08-29, an earlier "essentially never clears" (0 of 22+) claim was
     an artifact of backtest comparison scripts disabling config.EARNINGS_
     EXPLORATORY_MIN_BPR_PCT_OF_NAV (never disabled live); (2) 2026-08-30,
     the "corrected" 264/430 (61%) figure was ALSO wrong -- every logged
     "iron_condor_could_not_size_skipped" turned out to be a false positive
     from `_last_structure_choice` never being cleared after read (fixed
     below, in `enter_position`), misfiring on a LATER unrelated veto/
     cooldown rejection. A direct audit found ZERO confirmed genuine same-
     call sizing failures in a real backtest run. Re-verify the current
     real number against MEMORY before citing a specific figure here.
  5. Two new diagnostic (not gating -- see point 1's caveat, same discipline
     applies) signals, logged per candidate for the dashboard/score-explorer
     but not yet feeding any veto/score/sizing decision, since neither has been
     validated: `compute_sue_variance` (Section 3.1's SUEVar, off the
     Alpha-Vantage surprisePercentage history described above) and
     `risk.market_regime.compute_vix_regime` (Section 21's VIX-percentile
     regime classification, free via scripts/download_vix_history.py). Per
     Section 3.1's own explicit warning, SUEVar's effect on Z=RM/EM is
     ambiguous and direction-dependent on its interaction with NVRP -- it
     should never be used as a standalone gate, which is exactly why it isn't
     one here yet.
  6. `compute_cold_start_win_prob`/`compute_iv30_rv30_ratio` (2026-08-28) --
     UNLIKE point 5's diagnostics, this ONE new signal DOES feed quiet_win_
     prob directly, replacing the flat KELLY_WIN_PROB_FLOOR (0.50) default
     build_entry_proposal used to fall back to for any ticker with no rated
     track record. Justified by real out-of-sample validation specifically
     on the cold-start case (own_hist_n==0 -- exactly what an unrated ticker
     is), not just a plausible-sounding idea: cold-start test AUC 0.586
     standalone / 0.622-0.653 in the full model, vs. ~0.50 (coin flip) for
     every other cold-start feature this project tried (own-ticker-history-
     adjacent features, correlation-based peer groups, real SIC-based peer
     groups -- see MEMORY earnings_premium_cross_sectional_model_no_win.md).
     It earns the exception to point 1/5's "diagnostic only until validated"
     rule specifically because it WAS validated, on the exact population
     (never-rated tickers) it now scores. See config.EARNINGS_V2_COLD_START_
     IVRV_*'s comment for the fitted formula's full provenance.
  7. Recent-breach cooldown (`_on_position_closed`, 2026-08-28) -- a NEW
     Layer 0 categorical skip, checked before even Layer 1 (tradability),
     for a ticker that breached its implied move in one of its
     config.EARNINGS_V2_COOLDOWN_EVENTS most recent earnings events THIS
     RUN. Motivated by a real incident expanding to the full ~2,014-ticker
     rated universe: SHOO breached three separate times in one backtest run
     (each worse than the last -- -$3,410, -$7,326, -$14,076) because
     quiet_win_prob/richness_z are static, computed once from a summary CSV,
     and never update from the strategy's own recent experience with a
     ticker mid-run. This is the one place in this module where a
     categorical skip is used for something OTHER than liquidity/extreme-
     historical-tail-risk -- justified the same way Layers 1-2 are: this is
     a materially stronger, more specific signal ("we just watched this
     happen") than an uncertain historical rating, not "quality is merely
     uncertain" (which is exactly the case quiet_win_prob/richness_z's
     continuous scaling already handles correctly).
  8. Cold-start exclusion zone (2026-08-30) -- a SECOND categorical skip,
     specific to the cold-start (unrated) path only: a dedicated analytics
     pass found the ENTIRE cold-start net loss concentrated in one iv30_
     rv30_ratio band ([1.0, 1.5)), with every other band net positive --
     not a simple "lower is worse" pattern a higher floor could fix. See
     config.EARNINGS_V2_COLD_START_EXCLUDE_ZONE_*'s comment for the exact
     numbers and the same categorical-vs-continuous justification point 7
     uses. Caveat inherited from that same comment: single-backtest-path
     evidence, and a "hole in the middle" shape is exactly the kind of
     pattern most likely to be a split-specific artifact -- re-validate
     against a genuinely different window if one becomes available.

LIVE as of 2026-08-28 (alpha_bot_engine.py's cmd_paper_earnings_run) --
replaces legacy EarningsPremiumStrategy as the actual paper-trading strategy,
alongside expanding from the curated 87-ticker pool to the full ~2,014-
ticker rated universe (output/earnings_ticker_quality_summary.csv, loaded
here exactly as before -- there was never an actual pool restriction at the
CLI layer, only in separate backtest-comparison scripts). This reverses the
prior explicit decision (kept below for history) to hold V2 back until it
and the iron-condor variant cleared out-of-sample validation -- see MEMORY
earnings_premium_cross_sectional_model_no_win.md and this module's points
6-7 (cold-start win_prob, recent-breach cooldown) for what changed. The
iron-condor variant itself is UNCHANGED and still does not provide real
tail-risk protection on this pool (point 4's caution still applies in full)
-- that was not a blocker for THIS switch, since choose_structure already
degrades gracefully to "traded_strangle_fallback_no_wings" rather than
either crashing or trading unprotected silently.

Original (2026-08, now superseded) decision, kept for the record: "Deliberately
NOT wired into live paper trading (config does not select this module
anywhere) -- matches the user's explicit 2026-08 decision to keep the naked
strangle the only live strategy until it and the iron-condor variant clear
out-of-sample validation. This is backtest-only until that changes."
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

import config
from risk import market_regime
from strategies.earnings_premium import (
    EarningsPremiumStrategy,
    _to_date,
    compute_iv_richness_boost,
)

logger = logging.getLogger(__name__)


# -- new pure functions (unit-tested independently, same pattern as the parent module) --


def compute_skew_features(chain: pd.DataFrame, spot: float, min_rows: int = 6) -> dict | None:
    """
    Research design doc Section 5.2: fits IV(m) = a0 + a1*m + a2*m^2 across the
    chain's available strikes, m = ln(strike/spot) (log-moneyness). Weighted by
    inverse relative bid/ask spread where available (tight, liquid quotes count
    more), falling back to unweighted if bid/ask are missing or degenerate (e.g.
    a MODELED chain's synthetic spread is still present, so this rarely triggers
    in practice, but a defensive fallback matters when it's not).

    Returns {"skew_slope": a1, "skew_curvature": a2, "n_points": n} or None if
    fewer than `min_rows` usable rows exist (a thin ATM-only chain can't support
    a degree-2 fit). See this module's docstring for why the result is
    diagnostic-only for MODELED chains (trivially ~0, flat vol by construction).
    """
    if chain is None or chain.empty or spot <= 0:
        return None
    rows = chain.dropna(subset=["strike", "iv"]).copy()
    rows = rows[rows["iv"] > 0]
    if len(rows) < min_rows:
        return None
    m = np.log(rows["strike"].astype(float) / spot)
    iv = rows["iv"].astype(float)
    weights = None
    if "bid" in rows.columns and "ask" in rows.columns and "mid" in rows.columns:
        mid = rows["mid"].astype(float)
        spread = (rows["ask"].astype(float) - rows["bid"].astype(float)).clip(lower=0.0)
        rel_spread = (spread / mid.replace(0, np.nan)).clip(lower=1e-4)
        if rel_spread.notna().any():
            weights = (1.0 / rel_spread).fillna(0.0).to_numpy()
            if not np.isfinite(weights).any() or weights.sum() <= 0:
                weights = None
    try:
        if weights is not None:
            coeffs = np.polyfit(m.to_numpy(), iv.to_numpy(), deg=2, w=weights)
        else:
            coeffs = np.polyfit(m.to_numpy(), iv.to_numpy(), deg=2)
    except (np.linalg.LinAlgError, ValueError):
        return None
    a2, a1, _a0 = coeffs  # numpy returns highest-degree coefficient first
    return {"skew_slope": float(a1), "skew_curvature": float(a2), "n_points": int(len(rows))}


def compute_liquidity_score(call_row: pd.Series, put_row: pd.Series, chain_source: str | None) -> float:
    """
    Research design doc Section 19 Layer 1 (tradability), continuous in [0,1]
    rather than the parent module's hard pass/fail EARNINGS_MIN_OPEN_INTEREST/
    EARNINGS_MIN_VOLUME gate -- both are kept: this score feeds veto_cascade's
    OWN Layer 1 threshold (EARNINGS_V2_MIN_LIQUIDITY_SCORE), the parent's hard
    gate still runs first inside build_entry_proposal and short-circuits before
    this is ever computed. MODELED chains carry no real open interest/volume
    (see backtest/data_loader.py's model_chain_snapshot) -- scored 1.0 (same
    "don't penalize what isn't measurable" convention build_entry_proposal's
    own OI/volume gate already uses for MODELED chains).
    """
    if chain_source is not None and str(chain_source) == "MODELED":
        return 1.0
    ratios = []
    for row in (call_row, put_row):
        oi = row.get("open_interest")
        vol = row.get("volume")
        if oi is not None and not pd.isna(oi):
            ratios.append(min(float(oi) / max(config.EARNINGS_MIN_OPEN_INTEREST, 1e-9), 1.0))
        if vol is not None and not pd.isna(vol):
            ratios.append(min(float(vol) / max(config.EARNINGS_MIN_VOLUME, 1e-9), 1.0))
    if not ratios:
        return 1.0
    return max(min(ratios), 0.0)


def compute_tail_risk_score(worst_ratio: float | None) -> float:
    """
    Continuous [0,1] tail-risk proxy off the SAME worst_ratio column (this
    ticker's worst-ever real-realized-move-vs-implied-move ratio) that
    earnings_premium.load_ticker_quality_win_probs already uses for its
    severity haircut -- reusing EARNINGS_SEVERITY_RATIO_LO/_HI as the 0/1
    band rather than inventing a second, redundant pair of thresholds. This
    is this project's practical, realized-history-based stand-in for the
    research doc's risk-NEUTRAL JumpShare_Q/Kurt_Q (Sections 6, 10) -- those
    need a real options-implied-moment extraction this project's chain data
    doesn't support; worst_ratio measures the same underlying concern (how
    bad has this ticker's tail actually been) from the physical/realized side
    instead of the risk-neutral side. No history (None/NaN) scores 0.0 (not
    penalized) -- consistent with load_ticker_quality_win_probs' own
    "absence of data is a different situation than bad data" convention.
    """
    if worst_ratio is None or (isinstance(worst_ratio, float) and math.isnan(worst_ratio)):
        return 0.0
    lo, hi = config.EARNINGS_SEVERITY_RATIO_LO, config.EARNINGS_SEVERITY_RATIO_HI
    return min(max((float(worst_ratio) - lo) / (hi - lo), 0.0), 1.0)


def compute_richness_z(today_implied_move_pct: float, mean_implied_move_pct: float | None, std_implied_move_pct: float | None) -> float | None:
    """Raw z-score (not clipped to [0,1] -- see compute_iv_richness_boost for the clipped/boost version this reuses for scoring). None if no baseline."""
    if mean_implied_move_pct is None or std_implied_move_pct is None or std_implied_move_pct <= 0:
        return None
    return (today_implied_move_pct - mean_implied_move_pct) / std_implied_move_pct


def compute_iv30_rv30_ratio(data_source, ticker: str, as_of_date, rv_window_days: int | None = None) -> float | None:
    """
    Current ~30-day composite IV (backtest/data_loader.HistoricalDataSource.
    get_iv_series / gateway.live_data_source.LiveDataSource.get_iv_series --
    the SAME cached series scripts/download_ibkr_data.py's docstring confirms
    is IB's own 30-day composite implied vol, not this module's derived
    event-day implied_move_pct) divided by trailing `rv_window_days`-day
    realized volatility from price history. Point-in-time safe: the IV
    reading uses the last value ON OR BEFORE as_of_date, and realized vol
    uses only closes STRICTLY BEFORE it -- neither can see as_of_date's own
    bar. Needs no earnings-specific history at all (see compute_cold_start_
    win_prob's docstring for why that matters), so returns None only when
    this ticker has no cached price/IV data whatsoever, or too little
    trailing price history to compute a realized-vol estimate -- both
    legitimate "no signal available" cases, not errors.
    """
    window_days = config.EARNINGS_V2_COLD_START_IVRV_RV_WINDOW_DAYS if rv_window_days is None else rv_window_days
    try:
        iv_series = data_source.get_iv_series(ticker)
        price_series = data_source.get_price_series(ticker)
    except Exception:
        return None
    as_of_ts = pd.Timestamp(_to_date(as_of_date))
    iv_window = iv_series[iv_series.index <= as_of_ts]
    if iv_window.empty:
        return None
    iv_now = float(iv_window.iloc[-1])

    price_window = price_series[price_series.index < as_of_ts]
    if len(price_window) < window_days + 1:
        return None
    tail = price_window.iloc[-(window_days + 1):]
    rets = np.log(tail.values[1:] / tail.values[:-1])
    rv = float(np.std(rets, ddof=1) * np.sqrt(252))
    if rv <= 0:
        return None
    return iv_now / rv


def compute_cold_start_win_prob(iv30_rv30_ratio: float | None) -> float | None:
    """
    Replaces the flat, uninformative config.KELLY_WIN_PROB_FLOOR (0.50)
    default that build_entry_proposal would otherwise use for a ticker with
    no (or too little) earnings-specific history -- see config.EARNINGS_V2_
    COLD_START_IVRV_*'s comment for the full provenance and out-of-sample
    validation (cold-start test AUC 0.586 standalone, 0.622-0.653 folded
    into the full model, vs. ~0.50 coin-flip for every OTHER cold-start
    signal this project tried). Returns None (not a number) when
    `iv30_rv30_ratio` itself is None or the feature is disabled via config
    -- callers must fall back to the existing flat default in that case,
    exactly like an unrated ticker with no iv30_rv30 data at all.

    Applies the fitted 2-parameter logistic (config.EARNINGS_V2_COLD_START_
    IVRV_INTERCEPT/_SLOPE) to a CLIPPED ratio (config.EARNINGS_V2_COLD_START_
    IVRV_CLIP_LO/_HI -- a numerical safety rail against one degenerate near-
    zero-realized-vol reading, not a second scoring mechanism), then clamps
    the resulting win_prob to [EARNINGS_WIN_PROB_ABSOLUTE_FLOOR, KELLY_WIN_
    PROB_CEIL] -- the SAME band a RATED ticker's Wilson-bound win_prob uses
    (load_ticker_quality_win_probs), NOT KELLY_WIN_PROB_FLOOR (0.50). This
    estimate is meant to replace the flat "no information" 0.50 default with
    a real, data-driven read that CAN and should go below 0.50 for a
    genuinely bad-looking cold-start candidate -- clamping to 0.50 would
    silently discard the entire downside half of what this feature is for.
    """
    if not config.EARNINGS_V2_COLD_START_IVRV_ENABLED or iv30_rv30_ratio is None:
        return None
    ratio = min(max(iv30_rv30_ratio, config.EARNINGS_V2_COLD_START_IVRV_CLIP_LO), config.EARNINGS_V2_COLD_START_IVRV_CLIP_HI)
    z = config.EARNINGS_V2_COLD_START_IVRV_INTERCEPT + config.EARNINGS_V2_COLD_START_IVRV_SLOPE * ratio
    z = min(max(z, -30.0), 30.0)  # keep math.exp finite for a pathological config override
    p_blowout = 1.0 / (1.0 + math.exp(-z))
    win_prob = 1.0 - p_blowout
    return min(max(win_prob, config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR), config.KELLY_WIN_PROB_CEIL)


@dataclass
class VetoResult:
    passed: bool
    failed_layer: str | None
    layers: dict = field(default_factory=dict)


def veto_cascade(
    *,
    liquidity_score: float,
    tail_risk_score: float,
    richness_z: float | None,
    quiet_win_prob: float,
) -> VetoResult:
    """
    Research design doc Section 19: named-layer hierarchical filter, cheapest
    and most categorical vetoes first. Unlike legacy's single blended win_prob,
    a candidate that fails here can be attributed to ONE specific, auditable
    layer -- see this module's docstring point (2) and the dashboard's
    veto-funnel view, which reads this exact structure.

    DEVIATION FROM THE RESEARCH DOC, DELIBERATE: Section 19's table specifies a
    Layer 4 hard threshold on the historical quiet-probability (p_quiet > p0).
    This project does NOT implement that as a categorical veto -- live-verified
    2026-08-XX (this session): a first-pass p0=0.55 hard cutoff rejected 2,149
    of 2,613 candidates (82%) and cut backtest realized P&L from legacy's
    $915,222 to $327,184 over the identical pool/period, almost entirely by
    zeroing out marginal-win_prob tickers Kelly sizing would otherwise have
    traded SMALL and profitably. That is exactly the failure mode
    config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR's docstring already documents as a
    settled, explicit user design decision from an earlier session: "risk
    should scale continuously with how good a ticker's history is, never
    hard-cut to zero." A Section-19-style hard veto on win_prob directly
    contradicts that decision, so quiet_win_prob is carried in `layers` (for
    composite_score's ranking and the dashboard) and continues to drive Kelly/
    BPR sizing exactly as it already does in the parent class -- it is
    intentionally NOT one of the categorical gates below. Only genuinely
    categorical concerns (can't execute; a real, extreme tail-loss history; no
    priced premium worth harvesting at all) get a hard veto here.

    `richness_z is None` (no historical IV baseline for this ticker) does NOT
    fail Layer 3 -- an unrated ticker is "no information," not "bad
    information" (same distinction earnings_premium.py's own docstrings draw
    elsewhere for win_prob).
    """
    layers = {
        "liquidity_score": liquidity_score,
        "tail_risk_score": tail_risk_score,
        "richness_z": richness_z,
        "quiet_win_prob": quiet_win_prob,
    }
    if liquidity_score < config.EARNINGS_V2_MIN_LIQUIDITY_SCORE:
        return VetoResult(False, "1_tradability", layers)
    if tail_risk_score >= 1.0:
        # tail_risk_score saturates at 1.0 exactly at EARNINGS_SEVERITY_RATIO_HI
        # (4.0), which is NOT itself the hard-veto point -- EARNINGS_V2_HARD_
        # VETO_WORST_RATIO (5.0) is deliberately higher. This branch only
        # matters when veto_cascade is called directly with a synthetic score
        # (e.g. in unit tests) rather than through the raw-worst_ratio path;
        # production code should call veto_cascade_from_ticker_row below,
        # which checks the true hard-veto constant against the raw ratio
        # instead of relying on this saturated proxy.
        return VetoResult(False, "2_event_risk_exclusion", layers)
    if richness_z is not None and richness_z < config.EARNINGS_V2_MIN_RICHNESS_Z:
        return VetoResult(False, "3_vrp_requirement", layers)
    return VetoResult(True, None, layers)


def veto_cascade_from_ticker_row(
    *,
    liquidity_score: float,
    worst_ratio: float | None,
    richness_z: float | None,
    quiet_win_prob: float,
) -> VetoResult:
    """
    The actual production entry point (used by EarningsPremiumV2Strategy):
    checks the RAW worst_ratio against EARNINGS_V2_HARD_VETO_WORST_RATIO
    directly (Layer 2's true hard-veto condition) rather than going through
    the saturated [0,1] tail_risk_score proxy veto_cascade uses. tail_risk_
    score itself is still computed and carried through `layers` for scoring/
    display purposes (composite_score, choose_structure, the dashboard).
    """
    tail_risk_score = compute_tail_risk_score(worst_ratio)
    layers = {
        "liquidity_score": liquidity_score,
        "worst_ratio": worst_ratio,
        "tail_risk_score": tail_risk_score,
        "richness_z": richness_z,
        "quiet_win_prob": quiet_win_prob,
    }
    if liquidity_score < config.EARNINGS_V2_MIN_LIQUIDITY_SCORE:
        return VetoResult(False, "1_tradability", layers)
    if worst_ratio is not None and not (isinstance(worst_ratio, float) and math.isnan(worst_ratio)):
        if float(worst_ratio) >= config.EARNINGS_V2_HARD_VETO_WORST_RATIO:
            return VetoResult(False, "2_event_risk_exclusion", layers)
    if richness_z is not None and richness_z < config.EARNINGS_V2_MIN_RICHNESS_Z:
        return VetoResult(False, "3_vrp_requirement", layers)
    # No Layer 4 hard veto on quiet_win_prob -- see veto_cascade's docstring
    # "DEVIATION FROM THE RESEARCH DOC" section above for why.
    return VetoResult(True, None, layers)


def composite_score(*, quiet_win_prob: float, richness_z: float | None, tail_risk_score: float, liquidity_score: float) -> float:
    """
    Research design doc Section 28.1's multiplicative composite score: any
    single near-worst factor collapses the whole score toward zero (a soft
    veto among already-passed candidates), rather than an additive form that
    would let a high quiet_win_prob fully offset a dangerously high tail_risk_
    score. richness_z is rescaled to [0,1] via the SAME EARNINGS_IV_RICHNESS_
    Z_LO/_HI band compute_iv_richness_boost already uses (reused for
    consistency, not reinvented); a missing baseline (richness_z is None)
    scores a neutral 0.5 rather than 0 -- an unrated ticker's richness is
    unknown, not confirmed poor, and scoring it 0 would multiplicatively zero
    out an otherwise-good candidate purely for lacking history, the same
    "no information != bad information" principle applied throughout.
    """
    if richness_z is None:
        richness_norm = 0.5
    else:
        z_lo, z_hi = config.EARNINGS_IV_RICHNESS_Z_LO, config.EARNINGS_IV_RICHNESS_Z_HI
        richness_norm = min(max((richness_z - (-z_hi)) / (z_hi - (-z_hi)), 0.0), 1.0)
    return quiet_win_prob * richness_norm * liquidity_score * (1.0 - tail_risk_score)


def choose_structure(tail_risk_score: float) -> str:
    """
    Research design doc Section 22.2's structure-selection table: iron_condor
    once tail_risk_score enters the "material but not veto-level" band
    (EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO .. just below the hard-veto point),
    plain strangle below that band. A candidate that reached this point has
    already cleared veto_cascade_from_ticker_row entirely (including the
    Layer 2 hard veto), so tail_risk_score here is always in a tradable range
    -- this only decides HOW to trade it, not WHETHER to.
    """
    return "iron_condor" if tail_risk_score >= config.EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO else "strangle"


def load_ticker_worst_ratios(path: str) -> dict[str, float]:
    """Reads the --summary-csv's `worst_ratio` column into a {ticker: worst_ratio} dict, for veto_cascade_from_ticker_row's Layer 2 input."""
    df = pd.read_csv(path)
    if "worst_ratio" not in df.columns:
        return {}
    return {row["ticker"]: float(row["worst_ratio"]) for _, row in df.iterrows() if pd.notna(row["worst_ratio"])}


def load_ticker_surprise_history(raw_dir: str = "output/earnings_raw") -> dict[str, list[tuple[date, float]]]:
    """
    Reads scripts/download_earnings_calendar.py's cached Alpha Vantage
    --tickers pull (output/earnings_raw/{ticker}.json, one file per ticker,
    each with a `quarterlyEarnings` list of {reportedDate, surprisePercentage,
    ...} dicts) into {ticker: [(reported_date, surprise_pct), ...]}, sorted
    ascending by date. Skips quarters with a missing/unparseable
    surprisePercentage (Alpha Vantage returns the literal string "None" for
    some early-history quarters) rather than raising or silently zeroing them.
    Returns an empty dict if `raw_dir` doesn't exist (this pull is optional --
    every caller must handle "no surprise history for this ticker" gracefully,
    same convention as load_ticker_iv_richness_baseline elsewhere).
    """
    if not os.path.isdir(raw_dir):
        return {}
    result: dict[str, list[tuple[date, float]]] = {}
    for fname in os.listdir(raw_dir):
        if not fname.endswith(".json"):
            continue
        ticker = fname[: -len(".json")]
        try:
            with open(os.path.join(raw_dir, fname)) as f:
                payload = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        events = []
        for q in payload.get("quarterlyEarnings", []):
            try:
                d = _to_date(q["reportedDate"])
                pct = float(q["surprisePercentage"])
            except (KeyError, ValueError, TypeError):
                continue
            events.append((d, pct))
        if events:
            result[ticker] = sorted(events, key=lambda e: e[0])
    return result


def compute_sue_variance_asof(
    history: list[tuple[date, float]], as_of_date, lookback_events: int = 8, min_events: int = 4
) -> float | None:
    """
    Research design doc Section 3.1's SUEVar_i, off Alpha Vantage's
    surprisePercentage (a partial stand-in for true normalized SUE -- see this
    module's docstring for why: it's the consensus-relative surprise, not
    divided by analyst forecast dispersion, which this project doesn't have).
    Point-in-time safe: uses only events strictly BEFORE `as_of_date` (same
    leakage discipline as every other rolling/historical feature in this
    project, research design doc Section 17), over the trailing
    `lookback_events` (default 8, matching the doc's Section 2.3 recommended
    window). Returns None if fewer than `min_events` qualifying prior events
    exist -- an unreliable variance estimate from too few points should look
    like "no signal," not a spuriously confident number.
    """
    as_of = _to_date(as_of_date)
    prior = [pct for d, pct in history if d < as_of]
    if len(prior) < min_events:
        return None
    trailing = prior[-lookback_events:]
    return float(np.var(trailing, ddof=1)) if len(trailing) > 1 else None


# -- strategy ---------------------------------------------------------------------


class EarningsPremiumV2Strategy(EarningsPremiumStrategy):
    def __init__(
        self,
        *args,
        worst_ratios: dict[str, float] | None = None,
        surprise_history: dict[str, list[tuple[date, float]]] | None = None,
        vix_series: pd.Series | None = None,
        cooldown_sink=None,
        **kwargs,
    ):
        """
        Same constructor as the parent (data_source, calendar_provider,
        contract_multiplier, ticker_quality, iv_richness_baseline), plus:
          - `worst_ratios` (e.g. load_ticker_worst_ratios(quality_csv_path))
            for the Layer 2 hard-veto / tail-risk-score / structure-choice inputs.
          - `surprise_history` (e.g. load_ticker_surprise_history()), optional
            -- feeds compute_sue_variance_asof's DIAGNOSTIC-only sue_variance
            field logged per candidate (see module docstring point (5); never
            gates or scores anything). Without it, sue_variance is always None.
          - `vix_series` (e.g. risk.market_regime.load_vix_history()), optional
            -- feeds compute_vix_regime's DIAGNOSTIC-only vix_level/
            vix_percentile/vix_regime fields, same treatment. Without it, those
            fields are always None.
          - `cooldown_sink` (2026-08-30, fixes the live/paper cooldown-
            persistence bug -- see execution/strategy_state.py's module
            docstring for the full finding): an optional
            `(ticker, events_remaining, as_of_iso) -> None` callable, called
            every time `_cooldown_remaining` changes (armed on a breach, or
            decremented on a skip). None (the default) means "don't persist
            anything" -- exactly today's original in-memory-only behavior,
            which is CORRECT and sufficient in backtest mode (see that
            module's docstring on why). Pass
            `execution.strategy_state.StateManager(logger).make_cooldown_sink()`
            in paper/live mode so cooldown state survives a process restart.
            The strategy never imports journal.trade_logger or StateManager
            directly -- it only ever calls this plain callback.
        `decision_log` records every build_entry_proposal call's veto
        outcome, whether it resulted in a trade or not -- this is what
        scratchpad's dashboard-generating scripts read to build the
        veto-funnel and score-explorer views (research doc Section 19's
        "auditable in production" design goal, made concrete).
        """
        super().__init__(*args, **kwargs)
        self.worst_ratios = worst_ratios or {}
        self.surprise_history = surprise_history or {}
        self.vix_series = vix_series
        self.cooldown_sink = cooldown_sink
        self.decision_log: list[dict] = []
        # Tracks the structure build_entry_proposal most recently chose for
        # each ticker, so enter_position (below) can tell whether a failed
        # entry was an iron_condor whose sizing didn't clear -- see
        # enter_position's docstring.
        self._last_structure_choice: dict[str, str] = {}
        # {ticker: N remaining earnings events to skip} -- see config.
        # EARNINGS_V2_COOLDOWN_*'s comment and _on_position_closed below.
        # Rebuilt from persisted state at process start via
        # execution.strategy_state.StateManager.rebuild (paper/live mode) --
        # see that module for why this dict alone is not durable.
        self._cooldown_remaining: dict[str, int] = {}
        # Set by _manage_exits (below) on every call, purely so
        # _on_position_closed can stamp a persisted cooldown row with the
        # SAME as_of_date the exit itself is booked under, without changing
        # the base class's fixed _on_position_closed(ticker, exit_reason,
        # realized_pnl) signature (which several existing tests call
        # directly with exactly those 3 args). None until the first
        # _manage_exits call -- _on_position_closed guards against that.
        self._last_as_of_date = None
        # {ticker: the log_entry dict build_entry_proposal(dry_run=True) would
        # have appended} -- see _scan_and_enter and build_entry_proposal's
        # `dry_run` parameter docstring. Only ever holds entries for the
        # MOST RECENT probe call per ticker; popped by _scan_and_enter once
        # that ticker's selection outcome (traded vs. capacity-cut) is known,
        # so this never grows unbounded across a long-running live/paper
        # session.
        self._last_probe_log_entry: dict[str, dict] = {}

    def _on_position_closed(self, ticker: str, exit_reason: str, realized_pnl: float) -> None:
        """
        Overrides the parent's no-op hook: a breach_exit (realized move
        exceeded the implied move -- this project's established "blowout"
        definition, same as analyze_earnings_ticker_quality.py's `blowout`
        column) arms a temporary, categorical skip for this ticker's next
        config.EARNINGS_V2_COOLDOWN_EVENTS earnings events, regardless of
        what its static win_prob/richness_z say. See config.EARNINGS_V2_
        COOLDOWN_*'s comment for why this is a deliberate, bounded exception
        to "never hard-cut win_prob," not a contradiction of it -- and for
        the real incident (SHOO, three breaches in one backtest run) that
        motivated it. Overwrites (does not accumulate) an existing cooldown
        -- a second consecutive breach re-arms the full window rather than
        stacking, which is the conservative choice either way.

        Also calls `self.cooldown_sink` (if one was provided at construction
        -- see __init__'s docstring), so this newly-armed cooldown survives a
        paper/live process restart, not just this run's in-memory dict. The
        sink is a no-op absence in backtest mode (None), which is correct
        there -- see execution/strategy_state.py's module docstring.
        """
        if config.EARNINGS_V2_COOLDOWN_ENABLED and exit_reason == "breach_exit":
            self._cooldown_remaining[ticker] = config.EARNINGS_V2_COOLDOWN_EVENTS
            if self.cooldown_sink is not None and self._last_as_of_date is not None:
                self.cooldown_sink(ticker, config.EARNINGS_V2_COOLDOWN_EVENTS, self._last_as_of_date.isoformat())

    def _manage_exits(self, engine, as_of_date) -> None:
        """
        Thin wrapper around the parent's _manage_exits: records `as_of_date`
        (see __init__'s `_last_as_of_date` comment) so _on_position_closed,
        called synchronously from within the parent's implementation, can
        stamp a persisted cooldown row with the date the exit actually
        happened on -- without changing _on_position_closed's own fixed
        3-argument signature, which existing tests call directly.
        """
        self._last_as_of_date = _to_date(as_of_date)
        super()._manage_exits(engine, as_of_date)

    def build_entry_proposal(self, ticker: str, as_of_date, expiration, qty: int = 1, max_expiration_probe_days: int = 5, dry_run: bool = False):
        """
        `dry_run` (2026-08-30, the composite-score-gating fix): when True,
        every REJECTION-path decision_log entry (cooldown, cold-start
        exclusion, no chain, vetoed) still appends exactly as normal -- a
        rejected candidate is never evaluated a second time, so that's its
        one-and-only real log entry regardless of dry_run. What's suppressed
        is only the two SUCCESS-path appends ("traded_strangle_fallback_no_
        wings" / "traded_{structure}"): those are instead stashed on
        `self._last_probe_log_entry[ticker]` and left for the caller
        (_scan_and_enter) to resolve once it knows whether this candidate
        actually won one of tonight's EARNINGS_MAX_NAMES_PER_NIGHT slots --
        see _scan_and_enter's docstring for why a SECOND, real (dry_run=
        False) call always follows for whichever candidates get selected
        (via enter_position -> the parent's enter_position -> this method
        again), which is what actually appends the authoritative log entry.

        Two side effects are DELIBERATELY left unconditional (not gated on
        dry_run) after checking they cannot double-fire for a selected
        candidate: the cooldown-remaining decrement only occurs on a
        REJECTION path (which never gets a second call), and
        `_last_structure_choice[ticker]` is popped at the top of every call
        anyway, so a stale dry_run-set value can never survive to be
        misread -- see that line's own comment. Do not add new mid-function
        state mutations here without re-checking both of those invariants;
        this is the exact class of bug the two prior corrections in this
        module's docstring came from.
        """
        as_of_date_d = _to_date(as_of_date)

        # Invalidate any structure choice recorded for this ticker BEFORE
        # doing anything else on this call -- see enter_position's docstring
        # ("SECOND CORRECTION") for the real bug this fixes: without this,
        # a value set here on one call survives untouched until some LATER,
        # completely unrelated call for the same ticker (a cooldown skip, a
        # veto, anything) reads it via enter_position's stale-looking check.
        # Every path through this method either sets a FRESH value below
        # (only reached if a real iron_condor/strangle proposal is actually
        # built) or leaves it absent -- there is no path where an old value
        # should still apply.
        self._last_structure_choice.pop(ticker, None)

        # Layer 0 (cheapest possible check -- before even fetching a chain):
        # a ticker currently serving a recent-breach cooldown is skipped
        # outright. See _on_position_closed/config.EARNINGS_V2_COOLDOWN_*.
        cooldown_remaining = self._cooldown_remaining.get(ticker, 0)
        if cooldown_remaining > 0:
            new_remaining = cooldown_remaining - 1
            if new_remaining > 0:
                self._cooldown_remaining[ticker] = new_remaining
            else:
                self._cooldown_remaining.pop(ticker, None)  # matches "absent == not in cooldown" everywhere else
            # Persist the decrement too, not just the initial arm in
            # _on_position_closed -- otherwise a paper/live restart between
            # events would resume from the ORIGINAL count instead of wherever
            # the window had actually counted down to. cooldown_sink itself
            # deletes the row once new_remaining hits 0 (see make_cooldown_sink).
            if self.cooldown_sink is not None:
                self.cooldown_sink(ticker, new_remaining, as_of_date_d.isoformat())
            self.decision_log.append({
                "ticker": ticker, "date": as_of_date_d.isoformat(), "passed": False,
                "failed_layer": "0_recent_breach_cooldown", "outcome": "cooldown_skipped",
                "cooldown_events_remaining_after": new_remaining,
            })
            return None

        original_structure = config.EARNINGS_STRUCTURE
        try:
            # First pass always as a strangle: cheapest structure to price,
            # and gives us call_row/put_row/implied_move_pct/entry_iv to
            # compute every score below before deciding whether wings are
            # even needed (see module docstring point (4)).
            config.EARNINGS_STRUCTURE = "strangle"
            built = super().build_entry_proposal(ticker, as_of_date, expiration, qty=qty, max_expiration_probe_days=max_expiration_probe_days)
        finally:
            config.EARNINGS_STRUCTURE = original_structure

        if built is None:
            self.decision_log.append({"ticker": ticker, "date": as_of_date_d.isoformat(), "outcome": "no_chain_or_legs"})
            return None
        proposal, meta = built

        liquidity_score = compute_liquidity_score(meta["call_row"], meta["put_row"], meta["call_row"].get("source"))
        worst_ratio = self.worst_ratios.get(ticker)
        iv_baseline = self.iv_richness_baseline.get(ticker)
        richness_z = None
        if iv_baseline is not None:
            richness_z = compute_richness_z(meta["implied_move_pct"], iv_baseline[0], iv_baseline[1])
        rated_win_prob = self.ticker_quality.get(ticker)
        iv30_rv30_ratio = None
        if rated_win_prob is not None:
            quiet_win_prob = rated_win_prob
            cold_start_win_prob = None
        else:
            # No rated track record (never seen, or below EARNINGS_TICKER_
            # QUALITY_MIN_EVENTS) -- see compute_cold_start_win_prob's
            # docstring: replace the flat, uninformative KELLY_WIN_PROB_FLOOR
            # (0.50) default with a real iv30_rv30-driven estimate wherever
            # one is available, falling back to the flat default only when
            # this ticker has no cached price/IV data at all either.
            iv30_rv30_ratio = compute_iv30_rv30_ratio(self.data_source, ticker, as_of_date_d)

            # Categorical exclusion zone (2026-08-30) -- see config.EARNINGS_
            # V2_COLD_START_EXCLUDE_ZONE_*'s comment: direct evidence from a
            # dedicated analytics pass that cold-start candidates in this
            # specific iv30_rv30 band are net losers while every OTHER
            # cold-start band is net positive. Checked before computing
            # cold_start_win_prob (cheapest useful place -- iv30_rv30_ratio
            # is already computed either way) and logged the same way the
            # recent-breach cooldown is, for the same auditability reason.
            if (
                config.EARNINGS_V2_COLD_START_EXCLUDE_ZONE_ENABLED
                and iv30_rv30_ratio is not None
                and config.EARNINGS_V2_COLD_START_EXCLUDE_ZONE_LO <= iv30_rv30_ratio < config.EARNINGS_V2_COLD_START_EXCLUDE_ZONE_HI
            ):
                self.decision_log.append({
                    "ticker": ticker, "date": as_of_date_d.isoformat(), "passed": False,
                    "failed_layer": "cold_start_exclusion_zone", "outcome": "cold_start_excluded",
                    "iv30_rv30_ratio": iv30_rv30_ratio,
                })
                return None

            cold_start_win_prob = compute_cold_start_win_prob(iv30_rv30_ratio)
            quiet_win_prob = cold_start_win_prob if cold_start_win_prob is not None else config.KELLY_WIN_PROB_FLOOR

        veto = veto_cascade_from_ticker_row(
            liquidity_score=liquidity_score, worst_ratio=worst_ratio, richness_z=richness_z, quiet_win_prob=quiet_win_prob,
        )
        score = composite_score(
            quiet_win_prob=quiet_win_prob, richness_z=richness_z,
            tail_risk_score=veto.layers["tail_risk_score"], liquidity_score=liquidity_score,
        )
        skew = compute_skew_features(self.data_source.get_chain(ticker, meta["expiration"], as_of_date_d), meta["spot"])

        # Diagnostic-only (see module docstring point (5)) -- neither feeds
        # veto_cascade_from_ticker_row nor composite_score above.
        sue_variance = compute_sue_variance_asof(self.surprise_history.get(ticker, []), as_of_date_d)
        regime = market_regime.compute_vix_regime(self.vix_series, as_of_date_d) if self.vix_series is not None else None

        log_entry = {
            "ticker": ticker, "date": as_of_date_d.isoformat(), "passed": veto.passed,
            "failed_layer": veto.failed_layer, "composite_score": score, "skew_features": skew,
            "sue_variance": sue_variance, **(regime or {}),
            "iv30_rv30_ratio": iv30_rv30_ratio, "cold_start_win_prob": cold_start_win_prob,
            **{k: v for k, v in veto.layers.items()},
        }

        if not veto.passed:
            log_entry["outcome"] = "vetoed"
            self.decision_log.append(log_entry)
            logger.debug("%s on %s: rejected at veto layer %s (%s)", ticker, as_of_date_d, veto.failed_layer, veto.layers)
            return None

        structure = choose_structure(veto.layers["tail_risk_score"])
        if structure == "iron_condor":
            try:
                config.EARNINGS_STRUCTURE = "iron_condor"
                rebuilt = super().build_entry_proposal(ticker, as_of_date, expiration, qty=qty, max_expiration_probe_days=max_expiration_probe_days)
            finally:
                config.EARNINGS_STRUCTURE = original_structure
            if rebuilt is None:
                # Wings unavailable (e.g. build_iron_condor_wings found no strike
                # within tolerance) -- fall back to the already-built strangle
                # rather than losing an otherwise-valid, veto-cleared trade over
                # a structure preference alone.
                log_entry["outcome"] = "traded_strangle_fallback_no_wings"
                self._last_probe_log_entry[ticker] = log_entry
                if not dry_run:
                    self.decision_log.append(log_entry)
                self._last_structure_choice[ticker] = "strangle"
                return proposal, meta
            proposal, meta = rebuilt

        self._last_structure_choice[ticker] = structure
        log_entry["outcome"] = f"traded_{structure}"
        self._last_probe_log_entry[ticker] = log_entry
        if not dry_run:
            self.decision_log.append(log_entry)
        return proposal, meta

    def enter_position(self, engine, ticker: str, as_of_date, expiration, mode: str) -> str | None:
        """
        Same as the parent, plus one thing: if build_entry_proposal chose
        iron_condor for this candidate but it fails to size/enter (no positive
        Kelly-sized edge against the defined-risk max loss, a BPR/
        concentration/profit cap, or a downstream bankroll rejection), this
        records that outcome explicitly in decision_log instead of letting it
        disappear into an unexplained None.

        DELIBERATELY DOES NOT retry the candidate as a plain strangle. An
        earlier version of this method did exactly that -- and made things
        worse, not better: live-verified 2026-08-26, retrying-as-strangle
        recovered lost trade volume (P&L $434,678->$504,880 on the backtest
        pool) but did so by trading names FLAGGED AS HIGH TAIL RISK completely
        UNPROTECTED whenever their defined-risk economics couldn't clear
        Kelly's bar -- directly defeating the entire point of choosing
        iron_condor for that name in the first place. The worst single trade
        got dramatically WORSE under that fallback (-$14,820 FUBO vs. the
        no-fallback version's -$3,906 OKE), which is exactly backwards for a
        mechanism whose stated purpose is capping tail risk. This conclusion
        holds regardless of iron_condor's actual funding rate (see below) --
        trading a name flagged as highest-tail-risk completely naked is a bad
        idea on its own terms, independent of how often the defined-risk
        version succeeds. Skipping a candidate you can't safely protect is
        the more conservative, more defensible choice than trading it
        unprotected instead -- matches the research design doc's own risk
        philosophy (Section 22-23: tail control over raw P&L).

        CORRECTED 2026-08-29 (was wrong): this docstring used to claim iron_
        condor sizing "essentially never clears on this pool at all" (0 of
        22+ attempts). That number came from backtest comparison scripts
        that all explicitly disable config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_
        OF_NAV (0.0 vs. its real 0.001 default) -- a setting never touched in
        the actual live/paper path. With the real default in place, iron_
        condor funded 264/430 "attempts" -- SECOND CORRECTION, 2026-08-30:
        that 430 figure was itself wrong. `self._last_structure_choice` was
        never cleared after being read, so a ticker's structure choice from
        ONE quarter's successful iron_condor trade stayed in the dict and
        misfired this exact check on a LATER, unrelated call where `trade_id
        is None` for a completely different reason (a veto or cooldown skip
        that had nothing to do with sizing). Direct audit of a real
        backtest run: ALL 166 "iron_condor_could_not_size_skipped" entries
        were this false positive (122 stale-flag-plus-veto, 44 stale-flag-
        plus-cooldown) -- ZERO corresponded to an actual same-call sizing
        failure. Fixed by popping the flag on read (below) so it can only
        ever apply to the immediately-preceding build_entry_proposal call,
        never a stale one. This bug was purely a decision_log/observability
        issue -- `_last_structure_choice` was never read anywhere else, so
        no real trade was ever mis-sized or wrongly skipped by it. See
        MEMORY earnings_premium_v2_iron_condor_never_sizes.md for the full,
        twice-corrected account.
        """
        trade_id = super().enter_position(engine, ticker, as_of_date, expiration, mode)
        # .pop(), not .get() -- see the docstring's "SECOND CORRECTION" above.
        # This value is only ever meaningful for the enter_position call that
        # immediately follows the build_entry_proposal call that set it;
        # popping it here guarantees it can never leak into a later,
        # unrelated evaluation of the same ticker.
        last_choice = self._last_structure_choice.pop(ticker, None)
        if trade_id is None and last_choice == "iron_condor" and ticker not in self.open_positions:
            self.decision_log.append({
                "ticker": ticker, "date": _to_date(as_of_date).isoformat(),
                "outcome": "iron_condor_could_not_size_skipped",
            })
        return trade_id

    def _scan_and_enter(self, engine, as_of_date) -> None:
        """
        Overrides the parent's _scan_and_enter (2026-08-30, the composite-
        score-gating fix -- see MEMORY earnings_premium_v2_composite_score_
        no_gating.md for the full finding this addresses). The parent
        truncates a night's candidates to EARNINGS_MAX_NAMES_PER_NIGHT by
        static, pre-fetch ticker_quality win_prob BEFORE build_entry_proposal
        (hence composite_score) is ever computed -- meaning composite_score,
        the thing this whole analysis was built around, never actually
        influenced which trades got taken. Live-verified this bound on 56%
        of backtest nights (192/343 nights hit the cap exactly).

        Fix: evaluate EVERY one of tonight's candidates via a dry_run probe
        (computing composite_score, which needs this night's actual chain/
        richness/liquidity data -- not available pre-fetch), THEN rank by
        composite_score and truncate to EARNINGS_MAX_NAMES_PER_NIGHT, THEN
        enter in that ranked order. This costs extra chain evaluations for
        candidates that don't make the cut (a real, accepted trade-off,
        typically a handful of extra names on a crowded night, not
        thousands) and evaluates the top-N a SECOND time for real (via
        enter_position, which calls build_entry_proposal again with
        dry_run=False) -- see build_entry_proposal's `dry_run` docstring for
        why that double evaluation is safe (no double-decrement, no stale
        flags, no duplicate decision-log entries).

        New decision-log outcome this introduces: "passed_veto_capacity_cut"
        -- a candidate that cleared every veto layer but lost out on
        tonight's slot budget to higher-scored names. This literally could
        not happen under the parent's design (such a candidate would never
        have been evaluated at all), so its presence in the funnel going
        forward is a genuine improvement in observability, not new failure
        -- treat it as informational, not a synonym for "vetoed".

        GATED behind config.EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED
        (default False) -- see that constant's comment for why: this logic
        is real and tested, but measured to underperform the parent's
        original design on every risk-adjusted metric. When disabled (the
        default), this method is a pure pass-through to the parent's
        original _scan_and_enter, i.e. current live behavior is completely
        unaffected by this method's existence.
        """
        if not config.EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED:
            super()._scan_and_enter(engine, as_of_date)
            return

        as_of_date_d = _to_date(as_of_date)
        candidates = self.calendar_provider.get_earnings_tonight(as_of_date)
        candidates = [t for t in candidates if t not in self.open_positions]
        expiration = (pd.Timestamp(as_of_date) + pd.tseries.offsets.BDay(1)).date()

        scored: list[tuple[float, str]] = []
        for ticker in candidates:
            built = self.build_entry_proposal(ticker, as_of_date, expiration, qty=1, dry_run=True)
            if built is None:
                continue  # rejection path already logged unconditionally inside build_entry_proposal
            entry = self._last_probe_log_entry.get(ticker)
            score = entry.get("composite_score") if entry else None
            scored.append((score if score is not None else float("-inf"), ticker))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        cutoff = config.EARNINGS_MAX_NAMES_PER_NIGHT
        ranked_selected = [ticker for _, ticker in scored[:cutoff]]
        selected_set = set(ranked_selected)

        for _, ticker in scored:
            entry = self._last_probe_log_entry.pop(ticker, None)
            if entry is not None and ticker not in selected_set:
                entry = dict(entry)
                entry["outcome"] = "passed_veto_capacity_cut"
                self.decision_log.append(entry)

        earnings_budget = engine.net_liq * config.EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT
        earnings_risk_used = sum(
            engine.open_positions[p.trade_id].risk
            for p in self.open_positions.values()
            if p.trade_id in engine.open_positions
        )

        for ticker in ranked_selected:
            if earnings_risk_used >= earnings_budget:
                break
            trade_id = self.enter_position(engine, ticker, as_of_date_d, expiration, mode=config.MODE)
            if trade_id is not None:
                earnings_risk_used += engine.open_positions[trade_id].risk
