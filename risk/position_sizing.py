"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Dynamic, NAV-aware position sizing for premium-selling strategies. Converts
the VRP_Spread signal (risk/vrp_sizing.py) into an actual contract count sized
against account NAV and a Buying-Power-Reduction (BPR) budget, instead of a
flat multiplier on a fixed 1-contract baseline.

Two things are estimated here, both necessarily approximate:

  - BPR per contract (estimate_naked_strangle_bpr): a Reg-T-style uncovered-
    equity-option margin formula. Real broker BPR varies by broker and
    account/margin type (Reg-T vs. portfolio margin) -- this is a sizing
    proxy, not a substitute for a broker's actual margin call. For a defined-
    risk iron condor, BPR is exactly the structure's own max theoretical loss
    (risk/vrp_sizing.compute_iron_condor_max_loss) -- that IS the margin
    requirement for a defined-risk credit spread, not an approximation.

  - Win probability (estimate_win_probability): the standard options-selling
    heuristic that an option's |delta| approximates its probability of
    finishing in-the-money, applied to both short legs of a strangle.
    Deliberately NOT fit to this project's own backtest win rate -- sizing a
    backtest off a win rate only knowable from having already run that same
    backtest would be circular, look-ahead-biased sizing. It comes from the
    position's own entry deltas instead, which are known prospectively.

These feed a fractional-Kelly criterion (kelly_fraction / fractional_kelly)
for the *base* allocation, which the existing VRP_Spread multiplier then
scales further (more edge -> lean harder into the Kelly-sized base) --
scaling ONLY ever moves the target up from the fractional-Kelly base, and is
clamped at every step by the ticker- and portfolio-level BPR caps below. A
negative or zero VRP_Spread already means "no position" upstream (see
strategies/etf_premium.py's _measure_vrp / vrp_sizing.compute_size_multiplier
returning None), so it never reaches this module at all.

Three independent caps are enforced on every sizing decision, all expressed
against a MARGIN_EXPANSION_BUFFER-inflated projection of BPR (config.
MARGIN_EXPANSION_BUFFER) so a real margin spike of that magnitude during a
volatility event would still land under each cap, not breach it:
  - per-ticker BPR <= config.BPR_TICKER_CAP_PCT_OF_NAV of NAV
  - aggregate portfolio BPR <= a ceiling that itself scales with the VRP
    multiplier, from config.BPR_TARGET_MAX_PCT_OF_NAV (at baseline 1.0x) up
    to config.BPR_HARD_CAP_PCT_OF_NAV (at VRP_SIZING_MAX_MULTIPLIER) -- see
    portfolio_bpr_ceiling.
  - config.BPR_TARGET_MIN_PCT_OF_NAV is a lower band marker only: it
    describes what a healthy, fully-engaged run should typically look like in
    aggregate. Nothing in this module manufactures trades to reach it --
    doing so would mean sizing a position with no real edge behind it, which
    contradicts the VRP_Spread <= 0 hard-skip rule everywhere else in this
    project.
"""
from __future__ import annotations

from dataclasses import dataclass

import config
from risk import vrp_sizing


def _uncovered_leg_margin(spot: float, strike: float, premium: float, call_put: str, contract_multiplier: float) -> float:
    otm_amount = max(strike - spot, 0.0) if call_put == "CALL" else max(spot - strike, 0.0)
    base = config.NAKED_MARGIN_BASE_PCT_OF_UNDERLYING * spot - otm_amount
    floor = config.NAKED_MARGIN_MIN_PCT_OF_UNDERLYING * spot
    return (max(base, floor) + premium) * contract_multiplier


def estimate_naked_strangle_bpr(
    spot: float,
    call_strike: float,
    put_strike: float,
    call_premium: float,
    put_premium: float,
    contract_multiplier: float = 100.0,
) -> float:
    """
    Per-contract BPR for an uncovered short strangle: the greater of the two
    legs' individual uncovered-option margin (only one side can be breached
    at expiration -- price can't be above the call strike and below the put
    strike at once) plus the OTHER short leg's premium (both legs are live
    simultaneously, so both premiums are owed). This is the standard combined
    short-strangle margin formula most US retail brokers use under Reg-T; a
    portfolio-margin account's actual BPR will typically be lower.
    """
    call_margin = _uncovered_leg_margin(spot, call_strike, call_premium, "CALL", contract_multiplier)
    put_margin = _uncovered_leg_margin(spot, put_strike, put_premium, "PUT", contract_multiplier)
    return max(call_margin, put_margin) + min(call_premium, put_premium) * contract_multiplier


def estimate_win_probability(call_delta: float, put_delta: float, current_iv: float, rolling_rv: float) -> float:
    """
    P(both legs of the strangle finish OTM), starting from the chain's
    IMPLIED (risk-neutral) breach probability -- |call_delta| + |put_delta|,
    the standard "delta approximates P(touch)" heuristic -- then adjusted
    down to a PHYSICAL probability by the same rolling_rv / current_iv ratio
    that drives VRP_Spread sizing everywhere else in this project.

    This adjustment is the load-bearing reason VRP harvesting has positive
    expected value at all. An option's delta is derived from its (elevated)
    IMPLIED vol -- what the market is charging for -- and risk-neutral
    pricing means every option is a zero-edge bet under its OWN implied
    probability, by construction. Using the raw delta-implied probability
    here would make Kelly evaluate every trade at exactly breakeven odds,
    silently erasing the entire VRP edge this strategy exists to capture. If
    realized vol actually comes in below implied vol (VRP_Spread > 0), the
    TRUE probability of breaching either strike is lower than delta implies,
    roughly in proportion to how much lower realized vol is -- both delta
    and breach probability are, to first order, increasing in volatility.
    Clipped to [config.KELLY_WIN_PROB_FLOOR, config.KELLY_WIN_PROB_CEIL] so a
    chain quote with an unusual delta, or an extreme vol ratio, can't produce
    a degenerate Kelly input.
    """
    raw_breach_prob = abs(call_delta) + abs(put_delta)
    vol_ratio = min(rolling_rv / current_iv, 1.0) if current_iv > 0 else 1.0
    adjusted_breach_prob = raw_breach_prob * vol_ratio
    return min(max(1.0 - adjusted_breach_prob, config.KELLY_WIN_PROB_FLOOR), config.KELLY_WIN_PROB_CEIL)


def kelly_fraction(win_prob: float, credit: float, loss_amount: float) -> float:
    """
    Full Kelly f* = p - q/b, where b = credit / loss_amount is this trade's
    payout odds (the credit collected on a win vs. the bounded loss taken on
    a loss). Clipped to [0, 1]: a negative f* means no edge (already
    separately enforced upstream by the VRP_Spread <= 0 hard skip; clipping
    here is an independent second backstop, e.g. against a badly-priced
    chain producing a tiny/negative credit).
    """
    if credit <= 0 or loss_amount <= 0:
        return 0.0
    b = credit / loss_amount
    q = 1.0 - win_prob
    f = win_prob - q / b
    return min(max(f, 0.0), 1.0)


def fractional_kelly(win_prob: float, credit: float, loss_amount: float, kelly_fraction_multiplier: float | None = None) -> float:
    """Quarter-Kelly by default (config.KELLY_FRACTION) -- full Kelly is too aggressive
    for a model-uncertain edge estimate like VRP_Spread, especially given the
    asymmetric tail risk of an uncovered short strangle."""
    k = config.KELLY_FRACTION if kelly_fraction_multiplier is None else kelly_fraction_multiplier
    return kelly_fraction(win_prob, credit, loss_amount) * k


def portfolio_bpr_ceiling(vrp_multiplier: float) -> float:
    """
    The aggregate-portfolio BPR ceiling (as a fraction of NAV) for a sizing
    decision made at this VRP multiplier: linearly interpolated between the
    "normal conditions" target (config.BPR_TARGET_MAX_PCT_OF_NAV, at baseline
    1.0x VRP scaling) and the hard safety cap (config.BPR_HARD_CAP_PCT_OF_NAV,
    at config.VRP_SIZING_MAX_MULTIPLIER) -- so the portfolio only leans toward
    the hard cap when the VRP edge signal itself justifies it, never as a
    baseline resting state.
    """
    lo_mult, hi_mult = 1.0, config.VRP_SIZING_MAX_MULTIPLIER
    m = min(max(vrp_multiplier, lo_mult), hi_mult)
    frac = (m - lo_mult) / (hi_mult - lo_mult) if hi_mult > lo_mult else 0.0
    return config.BPR_TARGET_MAX_PCT_OF_NAV + frac * (config.BPR_HARD_CAP_PCT_OF_NAV - config.BPR_TARGET_MAX_PCT_OF_NAV)


def headroom_capped_qty(
    *,
    nav: float,
    portfolio_open_bpr: float,
    ticker_open_bpr: float,
    vrp_multiplier: float,
    per_contract_bpr: float,
    requested_qty: int,
) -> int:
    """
    Caps `requested_qty` down to whatever actually fits within CURRENT ticker-/
    portfolio-level BPR headroom (the same two caps size_dynamic_entry enforces
    when a plan is first sized) -- used to re-validate a multi-day tranche
    plan's remaining quantity against engine state as it stands on the day it
    actually enters, not just against the snapshot taken when the whole plan
    was first created days earlier.

    Without this second check, several tickers' concurrently in-flight tranche
    plans -- each individually valid at ITS OWN plan-creation moment -- can
    collectively push aggregate portfolio BPR well past BPR_HARD_CAP_PCT_OF_NAV
    by the time all of them finish entering their remaining tranches: plan
    creation only ever checks the portfolio_open_bpr that existed THEN, with no
    visibility into how much OTHER tickers' not-yet-entered future tranches
    will add later. Confirmed via a real 5-year backtest: aggregate BPR peaked
    at 84.5% of NAV on 2021-01-19 (vs. the intended <=50% hard cap) during the
    very first weeks, when many tickers simultaneously qualified and each
    started an independent 3-day tranche plan at once.
    """
    if requested_qty <= 0 or per_contract_bpr <= 0 or nav <= 0:
        return 0
    buffered_per_contract_bpr = per_contract_bpr * config.MARGIN_EXPANSION_BUFFER
    ceiling_fraction = portfolio_bpr_ceiling(vrp_multiplier)
    ticker_headroom = max(nav * config.BPR_TICKER_CAP_PCT_OF_NAV - ticker_open_bpr * config.MARGIN_EXPANSION_BUFFER, 0.0)
    portfolio_headroom = max(nav * ceiling_fraction - portfolio_open_bpr * config.MARGIN_EXPANSION_BUFFER, 0.0)
    max_dollars = min(ticker_headroom, portfolio_headroom)
    max_qty = int(max_dollars // buffered_per_contract_bpr) if buffered_per_contract_bpr > 0 else 0
    return min(requested_qty, max(max_qty, 0))


def concentration_capped_qty(
    *,
    ticker_cumulative_bpr: float,
    total_cumulative_bpr: float,
    per_contract_bpr: float,
    requested_qty: int,
    max_ticker_share: float,
) -> int:
    """
    Caps `requested_qty` down to whatever keeps this ticker's CUMULATIVE
    capital deployed (summed across every trade since strategy inception,
    never decremented on exit -- distinct from headroom_capped_qty's
    currently-OPEN BPR check, which resets as positions close) under
    `max_ticker_share` of total cumulative capital deployed across the whole
    strategy.

    Per-trade Kelly/BPR sizing has no memory of how many times a ticker has
    ALREADY won -- a name with a strong historical win_prob keeps sizing
    confidently forever, which is exactly how a strategy ends up structurally
    dependent on a handful of names' historical pattern continuing to hold.
    Live-verified 2026-07-28: 65.9% of one real earnings-premium backtest's
    total PnL came from just 6 of ~310 traded tickers. This is a portfolio-
    level diversification floor, independent of and in addition to per-
    position Kelly sizing -- it doesn't ask "is this trade good," it asks
    "have we already bet too much of the book on this one name."

    Callers should NOT apply this from trade 1: with near-zero cumulative
    history, any single trade is nominally ~100% of the total, which would
    wrongly zero out early trades before the book has had a chance to
    diversify. Gate calls behind a minimum cumulative-trade-count bootstrap
    (see strategies/earnings_premium.py's EARNINGS_CONCENTRATION_CAP_MIN_TRADES
    usage) rather than relying on this function to know when "early" ends.
    """
    if requested_qty <= 0 or per_contract_bpr <= 0:
        return 0
    projected_total = total_cumulative_bpr + requested_qty * per_contract_bpr
    max_ticker_dollars = max(max_ticker_share * projected_total - ticker_cumulative_bpr, 0.0)
    max_qty = int(max_ticker_dollars // per_contract_bpr)
    return min(requested_qty, max(max_qty, 0))


def profit_capped_qty(
    *,
    ticker_cumulative_profit: float,
    total_cumulative_profit: float,
    requested_qty: int,
    max_ticker_profit_share: float,
) -> int:
    """
    Caps `requested_qty` down when this ticker's cumulative REALIZED profit
    already exceeds `max_ticker_profit_share` of total cumulative realized
    profit across the whole strategy -- a different, complementary check to
    concentration_capped_qty's capital-allocation cap (see that function's
    docstring). Capital can be perfectly diversified while PROFIT still
    concentrates in a handful of names that simply won more -- live-verified
    2026-07-28: no ticker exceeded 12.7% of cumulative capital deployed in a
    real backtest, yet 65.9% of total PnL came from 6 tickers. Capital share
    doesn't capture that; profit share does, and profit share is what
    actually determines how dependent total returns are on any one name's
    historical pattern continuing to hold.

    Only engages when total_cumulative_profit > 0 (nothing to protect against
    early on or during a portfolio-wide drawdown) and ticker_cumulative_profit
    > 0 (a net-losing ticker is never the concentration risk this guards
    against -- other checks decide whether it should trade at all). Tapers
    LINEARLY from full size at the cap to zero at 2x the cap, rather than a
    hard cliff exactly at the cap -- a discontinuous cutoff would mean the
    trade immediately after crossing the threshold flips from full size to
    zero, which is worse behavior than a graceful reduction.
    """
    if requested_qty <= 0:
        return 0
    if total_cumulative_profit <= 0 or ticker_cumulative_profit <= 0:
        return requested_qty
    share = ticker_cumulative_profit / total_cumulative_profit
    if share <= max_ticker_profit_share:
        return requested_qty
    taper = max(1.0 - (share - max_ticker_profit_share) / max_ticker_profit_share, 0.0)
    return int(requested_qty * taper)


def size_earnings_entry(
    *,
    nav: float,
    portfolio_open_bpr: float,
    ticker_open_bpr: float,
    win_prob: float,
    spot: float,
    call_strike: float,
    put_strike: float,
    call_mid: float,
    put_mid: float,
    contract_multiplier: float = 100.0,
    is_iron_condor: bool = False,
    wing_call_strike: float | None = None,
    wing_put_strike: float | None = None,
    wing_call_mid: float | None = None,
    wing_put_mid: float | None = None,
) -> "SizingResult":
    """
    Kelly/BPR-aware sizing for strategies.earnings_premium's short ATM
    straddle -- mirrors size_dynamic_entry's design (see its docstring) but
    adapted for a single overnight binary-event trade instead of a
    VRP_Spread-scaled weekly position:

      - `win_prob` is the CALLER's responsibility, not derived from delta/IV
        here the way estimate_win_probability does for a weekly OTM strangle.
        For earnings, an ATM straddle's delta is always ~0.50/-0.50 by
        construction (uninformative), while scripts/analyze_earnings_ticker_
        quality.py's per-ticker blowout_rate (validated genuinely out-of-
        sample -- ranked on one period, backtested on a separate later one --
        see that script and its 2026-07-27 validation results) is a direct,
        ticker-specific empirical win-rate estimate for THIS exact event type.
      - loss_per_contract is bounded by config.STOP_LOSS_MULTIPLE_OF_CREDIT,
        the same finite-loss convention size_dynamic_entry uses for a naked
        strangle -- an ATM straddle's theoretical loss is likewise unbounded,
        and Kelly needs a finite loss unit to define payout odds.
      - the portfolio ceiling is the flat config.EARNINGS_MAX_PORTFOLIO_
        ALLOCATION_PCT, not portfolio_bpr_ceiling's VRP-multiplier-scaled
        version -- there's no equivalent per-event "how rich is this signal"
        dial here beyond win_prob itself, which already feeds Kelly directly.
      - the ticker ceiling reuses config.BPR_TICKER_CAP_PCT_OF_NAV, same as
        the ETF strategy, so one underlying's earnings bet can never dominate
        the book.
      - EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV (user design decision
        2026-07-29): fractional_kelly's own math is CORRECT to clip a
        non-positive edge to exactly zero size -- that's what Kelly betting
        means -- but this project deliberately does NOT want risk to be
        all-or-nothing by ticker quality. A poor-history ticker (or a
        negative slippage-adjusted EV) still gets a small, fixed floor
        position on any otherwise-valid setup instead of being shut out
        entirely; a strong-history ticker still sizes larger via Kelly on
        top of that floor, same as before. See config.py's comment next to
        that constant for the full rationale and the concrete failure mode
        (bad-history tickers being indistinguishable from "don't trade at
        all") this replaces.
      - `is_iron_condor=True` (the four `wing_*` args are then required):
        mirrors size_dynamic_entry's identical branch -- credit and max loss
        are both computed net of the wings via
        risk.vrp_sizing.compute_iron_condor_max_loss, so the two numbers
        driving Kelly's payout odds stay consistent with each other, and
        `loss_per_contract` is the real, contractually-defined max loss
        instead of STOP_LOSS_MULTIPLE_OF_CREDIT's synthetic stop (which only
        approximates an unbounded naked position's finite Kelly loss unit;
        an iron condor doesn't need that approximation since it already has
        a genuine cap).
    """
    if nav <= 0:
        return SizingResult(qty=0)

    short_credit_per_contract = (call_mid + put_mid) * contract_multiplier

    if is_iron_condor:
        if None in (wing_call_strike, wing_put_strike, wing_call_mid, wing_put_mid):
            raise ValueError(
                "wing_call_strike/wing_put_strike/wing_call_mid/wing_put_mid are required when is_iron_condor=True"
            )
        wing_debit_per_contract = (wing_call_mid + wing_put_mid) * contract_multiplier
        credit_per_contract = short_credit_per_contract - wing_debit_per_contract
        per_contract_bpr = vrp_sizing.compute_iron_condor_max_loss(
            short_call_strike=call_strike,
            long_call_strike=wing_call_strike,
            short_put_strike=put_strike,
            long_put_strike=wing_put_strike,
            net_credit=credit_per_contract,
            contract_multiplier=contract_multiplier,
            qty=1,
        )
        loss_per_contract = per_contract_bpr
    else:
        credit_per_contract = short_credit_per_contract
        per_contract_bpr = estimate_naked_strangle_bpr(spot, call_strike, put_strike, call_mid, put_mid, contract_multiplier)
        loss_per_contract = credit_per_contract * (config.STOP_LOSS_MULTIPLE_OF_CREDIT - 1.0)

    if per_contract_bpr <= 0 or credit_per_contract <= 0:
        return SizingResult(qty=0, per_contract_bpr=per_contract_bpr)

    slippage_ev = vrp_sizing.compute_slippage_adjusted_ev(win_prob, credit_per_contract, loss_per_contract)
    base_fraction = fractional_kelly(win_prob, credit_per_contract, loss_per_contract, config.EARNINGS_KELLY_FRACTION)

    buffered_per_contract_bpr = per_contract_bpr * config.MARGIN_EXPANSION_BUFFER
    ticker_headroom = max(nav * config.BPR_TICKER_CAP_PCT_OF_NAV - ticker_open_bpr * config.MARGIN_EXPANSION_BUFFER, 0.0)
    portfolio_headroom = max(
        nav * config.EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT - portfolio_open_bpr * config.MARGIN_EXPANSION_BUFFER, 0.0
    )
    # A defined-risk structure's per_contract_bpr IS its literal per-contract
    # max loss (unlike a naked position's, which is a margin ESTIMATE well
    # below true stress-scenario risk) -- so it's also directly comparable to
    # config.MAX_RISK_PER_TRADE_PCT, the separate, stricter per-trade cap
    # risk.bankroll.check_trade_risk enforces downstream against
    # position_risk() (== max_theoretical_loss for this structure, read
    # verbatim -- see position_risk's docstring). Without this cap here,
    # Kelly routinely sizes past that ceiling (live-verified: WEC alone sized
    # to 244 contracts / $61,000 = 6.1% of a $1M NAV against a 3% cap) and
    # bankroll rejects the WHOLE trade outright (it "never silently
    # downsizes") instead of it being gracefully sized down here first --
    # silently zeroing out most iron_condor entries for no edge-related
    # reason. Naked strangles don't need this: their BPR already undershoots
    # true stress-scenario risk enough that this ceiling essentially never
    # binds there, and this is deliberately scoped to is_iron_condor only so
    # the already-validated naked-strangle sizing behavior is untouched.
    per_trade_risk_headroom = nav * config.MAX_RISK_PER_TRADE_PCT if is_iron_condor else float("inf")

    kelly_dollars = base_fraction * nav  # 0 whenever slippage_ev/Kelly's own edge estimate is non-positive
    target_dollars = min(kelly_dollars, ticker_headroom, portfolio_headroom, per_trade_risk_headroom)
    kelly_qty = int(target_dollars // buffered_per_contract_bpr) if buffered_per_contract_bpr > 0 else 0
    kelly_qty = max(kelly_qty, 0)

    # Scales the exploratory floor itself by win_prob (2026-08-05) instead of
    # a flat 0.1%-of-NAV target for every sub-breakeven ticker regardless of
    # how far below breakeven it sits -- live-verified: even after the
    # ticker-quality methodology fixes (see config.EARNINGS_DETERIORATION_Z_LO
    # /EARNINGS_SEVERITY_RATIO_LO's comments), trading the FULL unfiltered
    # ~260-ticker universe at a flat floor still lost ~$131k/18mo, because a
    # win_prob=0.10 ticker and a win_prob=0.45 ticker got the identical fixed
    # "risk a little" position -- this is the "tiered capital allocation"
    # half of the user's 2026-07-29 design mandate ("risk a little" was never
    # meant to mean "risk the SAME little regardless of how bad the history
    # is"). Reuses KELLY_WIN_PROB_FLOOR (0.50, the neutral "no information"
    # prior) as the reference point -- at win_prob==0.50 the multiplier is
    # 1.0 (unchanged from before this fix); it falls off linearly below that,
    # naturally bottoming out at EARNINGS_WIN_PROB_ABSOLUTE_FLOOR/KELLY_
    # WIN_PROB_FLOOR (0.05/0.50 = 0.10x) since win_prob can never go lower
    # than that floor. Never scales UP past 1.0 for win_prob > 0.50 -- Kelly
    # already handles sizing up genuine edge; this only governs the
    # no-Kelly-edge floor case.
    exploratory_conviction_multiplier = min(win_prob / config.KELLY_WIN_PROB_FLOOR, 1.0)
    exploratory_dollars = min(
        nav * config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV * exploratory_conviction_multiplier,
        ticker_headroom, portfolio_headroom, per_trade_risk_headroom,
    )
    exploratory_qty = int(exploratory_dollars // buffered_per_contract_bpr) if buffered_per_contract_bpr > 0 else 0
    if (
        config.EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV > 0  # the mechanism must actually be enabled --
        # live-verified 2026-07-30: without this check, setting the config value to 0.0 to disable
        # exploratory sizing (e.g. for an A/B backtest comparison) had NO EFFECT -- this "guarantee at
        # least 1 contract" fallback fired unconditionally whenever ANY headroom existed, silently
        # keeping exploratory trades alive regardless of the config setting. This undermined every
        # "selective vs. exploratory" comparison run before this fix was caught.
        and exploratory_qty == 0 and buffered_per_contract_bpr > 0
        and buffered_per_contract_bpr <= min(ticker_headroom, portfolio_headroom)
    ):
        # EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV (0.1% of NAV) rounds down to
        # zero contracts for plenty of real names -- one contract's buffered
        # BPR alone can exceed that whole budget (live-verified 2026-07-29: a
        # $100 stock at typical margin needed ~$5,250 buffered vs. a $1,000
        # target on a $1M book). If real BPR headroom exists for at least one
        # contract, take it -- "risk a little" is meant to guarantee the trade
        # actually happens, not silently round away to nothing because the
        # target itself was too small for this ticker's margin requirement.
        exploratory_qty = 1
    exploratory_qty = max(exploratory_qty, 0)

    qty = max(kelly_qty, exploratory_qty)

    if is_iron_condor:
        # See config.MAX_NOTIONAL_PCT_OF_NAV_PER_TRADE's comment -- the
        # max-theoretical-loss cap above doesn't bound gross notional, so a
        # cheap underlying's legitimately-sized wing can still pass it while
        # requiring a contract count real market liquidity couldn't fill.
        notional_per_contract = spot * contract_multiplier
        if notional_per_contract > 0:
            max_notional_qty = int((nav * config.MAX_NOTIONAL_PCT_OF_NAV_PER_TRADE) // notional_per_contract)
            qty = min(qty, max(max_notional_qty, 0))

    return SizingResult(
        qty=qty,
        win_prob=win_prob,
        kelly_base_fraction=base_fraction,
        per_contract_bpr=per_contract_bpr,
        projected_bpr_dollars=qty * per_contract_bpr,
        slippage_adjusted_ev=slippage_ev,
    )


@dataclass
class SizingResult:
    qty: int
    win_prob: float = 0.0
    kelly_base_fraction: float = 0.0  # fractional-Kelly fraction of NAV, before VRP-multiplier scaling
    target_bpr_fraction_of_nav: float = 0.0  # after VRP-multiplier scaling, before cap clipping
    per_contract_bpr: float = 0.0
    projected_bpr_dollars: float = 0.0  # qty * per_contract_bpr (unbuffered -- the actual BPR this trade will book)
    slippage_adjusted_ev: float = 0.0  # see vrp_sizing.compute_slippage_adjusted_ev; qty forced to 0 when <= 0


def size_dynamic_entry(
    *,
    nav: float,
    portfolio_open_bpr: float,
    ticker_open_bpr: float,
    vrp_multiplier: float,
    is_iron_condor: bool,
    spot: float,
    call_strike: float,
    put_strike: float,
    call_mid: float,
    put_mid: float,
    call_delta: float,
    put_delta: float,
    current_iv: float,
    rolling_rv: float,
    contract_multiplier: float = 100.0,
    wing_call_strike: float | None = None,
    wing_put_strike: float | None = None,
    wing_call_mid: float | None = None,
    wing_put_mid: float | None = None,
) -> SizingResult:
    """
    Master sizing function: NAV + fractional-Kelly + VRP multiplier ->
    ticker-/portfolio-BPR-capped, margin-expansion-buffered, floor-rounded
    contract count. See this module's docstring for the full design.

    The four wing_* args are required when is_iron_condor=True. Credit and
    max loss are both computed net of the wings here (via
    risk.vrp_sizing.compute_iron_condor_max_loss), so the two numbers driving
    Kelly's payout odds stay consistent with each other -- crediting the
    short legs' full premium while pricing the loss at the wings' full,
    un-netted width would understate the edge and silently zero out sizing.
    For a naked strangle (no wings), the loss unit fed to Kelly is instead
    bounded by this strategy's own mechanical stop-loss
    (config.STOP_LOSS_MULTIPLE_OF_CREDIT), since Kelly requires a finite loss
    amount and an uncovered strangle's theoretical loss is unbounded.
    """
    if nav <= 0 or vrp_multiplier is None:
        return SizingResult(qty=0)

    short_credit_per_contract = (call_mid + put_mid) * contract_multiplier

    if is_iron_condor:
        if None in (wing_call_strike, wing_put_strike, wing_call_mid, wing_put_mid):
            raise ValueError("wing_call_strike/wing_put_strike/wing_call_mid/wing_put_mid are required when is_iron_condor=True")
        wing_debit_per_contract = (wing_call_mid + wing_put_mid) * contract_multiplier
        credit_per_contract = short_credit_per_contract - wing_debit_per_contract
        per_contract_bpr = vrp_sizing.compute_iron_condor_max_loss(
            short_call_strike=call_strike,
            long_call_strike=wing_call_strike,
            short_put_strike=put_strike,
            long_put_strike=wing_put_strike,
            net_credit=credit_per_contract,
            contract_multiplier=contract_multiplier,
            qty=1,
        )
        loss_per_contract = per_contract_bpr
    else:
        credit_per_contract = short_credit_per_contract
        per_contract_bpr = estimate_naked_strangle_bpr(
            spot, call_strike, put_strike, call_mid, put_mid, contract_multiplier
        )
        # Bounded by this strategy's own mechanical stop (cost_to_close ==
        # STOP_LOSS_MULTIPLE_OF_CREDIT * credit -> realized loss == credit *
        # (multiple - 1)), not the position's theoretical unbounded tail --
        # Kelly needs a finite loss unit to define its payout odds.
        loss_per_contract = credit_per_contract * (config.STOP_LOSS_MULTIPLE_OF_CREDIT - 1.0)

    if per_contract_bpr <= 0:
        return SizingResult(qty=0, per_contract_bpr=per_contract_bpr)

    win_prob = estimate_win_probability(call_delta, put_delta, current_iv, rolling_rv)

    slippage_ev = vrp_sizing.compute_slippage_adjusted_ev(win_prob, credit_per_contract, loss_per_contract)
    if slippage_ev <= 0:
        # Positive edge at the quoted mid price isn't enough on its own once a
        # realistic (config.VRP_SIZING_SLIPPAGE_FACTOR) haircut on the credit
        # actually realized would flip this trade to a net loser -- skip
        # entirely rather than size a position whose true edge may not survive
        # real fills.
        return SizingResult(qty=0, win_prob=win_prob, per_contract_bpr=per_contract_bpr, slippage_adjusted_ev=slippage_ev)

    base_fraction = fractional_kelly(win_prob, credit_per_contract, loss_per_contract)
    target_fraction = base_fraction * vrp_multiplier

    ceiling_fraction = portfolio_bpr_ceiling(vrp_multiplier)
    buffered_per_contract_bpr = per_contract_bpr * config.MARGIN_EXPANSION_BUFFER

    ticker_headroom = max(nav * config.BPR_TICKER_CAP_PCT_OF_NAV - ticker_open_bpr * config.MARGIN_EXPANSION_BUFFER, 0.0)
    portfolio_headroom = max(nav * ceiling_fraction - portfolio_open_bpr * config.MARGIN_EXPANSION_BUFFER, 0.0)

    target_dollars = min(target_fraction * nav, ticker_headroom, portfolio_headroom)
    qty = int(target_dollars // buffered_per_contract_bpr) if buffered_per_contract_bpr > 0 else 0
    qty = max(qty, 0)

    if is_iron_condor:
        # See config.MAX_NOTIONAL_PCT_OF_NAV_PER_TRADE's comment (risk/
        # position_sizing.py::size_earnings_entry has the identical guard) --
        # the max-theoretical-loss cap doesn't bound gross notional.
        notional_per_contract = spot * contract_multiplier
        if notional_per_contract > 0:
            max_notional_qty = int((nav * config.MAX_NOTIONAL_PCT_OF_NAV_PER_TRADE) // notional_per_contract)
            qty = min(qty, max(max_notional_qty, 0))

    return SizingResult(
        qty=qty,
        win_prob=win_prob,
        kelly_base_fraction=base_fraction,
        target_bpr_fraction_of_nav=target_fraction,
        per_contract_bpr=per_contract_bpr,
        projected_bpr_dollars=qty * per_contract_bpr,
        slippage_adjusted_ev=slippage_ev,
    )
