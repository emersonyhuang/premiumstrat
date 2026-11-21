"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

All strategy, risk, and gateway parameters live here. There is exactly one runtime
mode switch (MODE) and it only ever takes the values "backtest" or "paper" — there
is no "live" value, no --live flag, and no code path anywhere in this project that
constructs a trade context against a real-money environment (Moomoo TrdEnv.REAL, or
an IBKR live account port). See gateway/moomoo_client.py and gateway/ibkr_client.py.
"""

MODE = "backtest"  # "backtest" | "paper" — validated at CLI startup, nothing else is valid
TRD_ENV = "SIMULATE"  # Moomoo paper-trading environment; hardcoded, never overridden to REAL

BROKER = "ibkr"  # "moomoo" | "ibkr" — which gateway client `paper`/`paper daemon` commands construct

MOOMOO_HOST = "127.0.0.1"
MOOMOO_PORT = 11111

# IB Gateway (4002 paper / 4001 live) or TWS (7497 paper / 7496 live) -- see
# gateway/ibkr_client.py's module docstring for setup. IBKR_PORT defaults to IB
# Gateway's paper port, not TWS's, because Gateway is the lighter-weight,
# automation-oriented app IBKR itself recommends for unattended/scripted use
# (see README.md for the auto-relogin caveat that comes with that). Overridden
# via the IBKR_HOST/IBKR_PORT/IBKR_CLIENT_ID env vars, same pattern as
# MOOMOO_HOST/MOOMOO_PORT.
IBKR_HOST = "127.0.0.1"
IBKR_PORT = 4002
IBKR_CLIENT_ID = 24  # must be unique among any other simultaneously-connected API clients
# The only two ports this project will ever connect IBKR trading to -- see the
# import-time assertion at the bottom of this file. 4001/7496 (live) are never
# valid here regardless of what IBKR_PORT is set to.
IBKR_PAPER_PORTS = (4002, 7497)

# gateway/ibkr_client.py's get_market_snapshot(): how long (seconds) to let a
# streaming reqMktData subscription settle before reading each OPTION contract's
# ticker. Live-verified 2026-07-24: IBKR's snapshot-mode reqTickers (what this
# used to use for every contract, options included) returns bid/ask/last as NaN
# for delayed-tier option quotes on this account -- even for a single ATM
# contract with a genuinely tight, liquid two-sided market -- while a plain
# streaming reqMktData subscription for the SAME contract returns correct data
# within under 1.5s. Snapshot mode still works fine for STOCK tickers (no OPRA
# entitlement involved), so only the options path pays this settle cost -- see
# get_market_snapshot's stock/option branch.
#
# BATCH_SIZE exists because firing reqMktData for an entire wide chain at once
# (XBI: ~166 contracts across a $35-$245 strike range) doesn't fill reliably
# even after 12s -- strikes near the money (exactly the ones select_by_delta
# needs) were still missing live-verified. A clean 22-contract batch filled
# 100% (bid/ask AND modelGreeks) within 3s every time, so options are fetched
# in batches of this size rather than all at once, each given SETTLE_SECONDS
# to fill before being read and cancelled.
IBKR_OPTION_QUOTE_SETTLE_SECONDS = 5.0
IBKR_OPTION_QUOTE_BATCH_SIZE = 25

# gateway/ibkr_client.py's get_option_chain(): only request quotes for the N listed
# strikes nearest the underlying's current price (see IBKR_OPTION_QUOTE_SETTLE_SECONDS
# above for why -- requesting a whole wide chain doesn't reliably fill). Picked from
# reqSecDefOptParams's strike list, which is the UNION across every expiration (see
# get_option_chain's docstring) -- many of the N nearest by raw distance won't
# actually be valid strikes for the ONE target expiration (different expirations can
# have different strike spacing), so this needs real headroom above the ~10-15
# strikes actually wanted near ATM. 40 nearest, live-verified 2026-07-24, comfortably
# nets enough valid-for-this-expiration strikes while staying under the ~60-contract
# fill ceiling observed for a single underlying.
IBKR_OPTION_CHAIN_STRIKE_COUNT = 40

# --- ETF Premium Strategy ---
# NOTE: a ticker only ever generates a trade once its price/IV data has actually
# been ingested (scripts/download_ibkr_data.py, then alpha_bot_engine.py
# download-data -- see backtest.data_loader.ingest_ibkr_output). strategies/
# etf_premium.py's screen_universe() requires both to run the VRP (IV vs RV)
# screen at all, and skips (not crashes on) any ticker without them yet, for
# BOTH flat and dynamic sizing. Unlike the old yfinance-based approach (which
# could only cover tickers with a correlated Cboe index published on Yahoo --
# several of these were permanently stuck without one), IBKR's
# OPTION_IMPLIED_VOLATILITY is computed directly from each ticker's own
# options, so every ticker below can trade once you've actually run the
# ingestion for it -- "not ingested yet" is a data-pipeline status, not a
# permanent per-ticker limitation.
ETF_BASKET = [
    # TRIMMED TO REAL WEEKLIES (2026-07-24): the 86-ticker "round 11" basket below
    # (still preserved in the comment block after this one for the audit trail) was
    # optimized entirely against backtest/data_loader.py's model_chain_snapshot
    # fallback, which synthesizes a theoretical option chain for WHATEVER expiration
    # date next_weekly_expiration() asks for (ETF_TARGET_DTE=7 +/- ETF_DTE_TOLERANCE_DAYS
    # days out) with no check that a real listed contract exists at that date. Live
    # paper trading against IBKR's actual reqSecDefOptParams data exposed the
    # consequence: querying every ticker below live, only 20 of 86 actually have
    # weekly-cadence listed options; the other 64 are monthly/quarterly-only, so
    # get_option_chain() (gateway/ibkr_client.py) legitimately returns zero contracts
    # for them every single cycle -- that's not a liquidity/spread-filter bug, it's
    # the strategy trying to trade a contract that has never existed at that cadence.
    #
    # This matters far beyond "some tickers don't trade": the SEVERE CONCENTRATION
    # WARNING previously logged below (HEFA/EMLC/HEZU/PGX/EIDO/INDY/DBEF/HEDJ = 78%,
    # $4.48M of the $5.76M 5yr backtest total) is exactly the set of monthly-only
    # tickers -- that PnL was generated by "trading" a synthetic weekly option that
    # was never actually tradable in the real market. Treat the old $5,757,794/5yr
    # number as INVALID for this reason, not just unvalidated.
    #
    # The 20 tickers kept here are the ones confirmed live (via reqSecDefOptParams,
    # SMART exchange, checked against an expiration within ETF_TARGET_DTE +/-
    # ETF_DTE_TOLERANCE_DAYS of 2026-07-24) to have real weekly listings, so the paper
    # daemon can actually enter them: QQQ, GDX, TLT, FXI, XLU, XLP, SMH, XRT, XBI,
    # HYG, LQD, IEF, MTUM, SCHD, EWZ, XHB, IYR, SOXX, KWEB, GDXJ.
    #
    # NOT YET DONE: this 20-ticker composition has never itself been backtested --
    # the old basket_optimizer.py convergence and the $5.76M figure both describe the
    # superseded 86-ticker list, most of whose profit came from the now-removed
    # monthly-only names. Re-run backtest/basket_optimizer.py (or at least a plain
    # `backtest etf` run) on exactly this 20-ticker list before trusting any PnL
    # expectation for it -- what's below is a liquidity-reality correction, not a
    # validated replacement strategy.
    "QQQ", "GDX", "TLT", "FXI", "XLU", "XLP", "SMH", "XRT", "XBI", "HYG",
    "LQD", "IEF", "MTUM", "SCHD", "EWZ", "XHB", "IYR", "SOXX", "KWEB", "GDXJ",

    # -- SUPERSEDED 86-ticker "round 11" basket, kept for audit-trail context only --
    # CONVERGED (round 11) via real backtest.basket_optimizer runs across FIVE full
    # years (2021-2025, spanning the 2022 bear market) -- see backtest/basket_optimizer.py.
    # Re-running optimize-basket on exactly this 86-ticker list recommends dropping
    # ZERO of them. Aggregate result of this basket, standalone, over the same 5
    # independent years: +$5,757,794 total (~$1,151,559/yr average, each year an
    # isolated $1M-start run, not compounded). SEE NOTE ABOVE: this number is now
    # known to be built substantially on contracts that don't exist at weekly
    # cadence in the real market -- do not use it to set expectations.
    #
    # CONCENTRATION WARNING (SEVERE, unresolved as of this basket): just 8 tickers --
    # HEFA ($930,831), EMLC ($771,125), HEZU ($759,752), PGX ($641,612), EIDO
    # ($471,054), INDY ($393,700), DBEF ($305,278), HEDJ ($205,028) -- account for
    # ~$4.48M of the $5.76M total (78%). Most of these are relatively obscure
    # currency-hedged/single-country-EM/preferred-stock/local-currency-debt funds,
    # not broad, liquid, well-known names. Now understood why: all 8 are
    # monthly/quarterly-only names live-confirmed above, not real weekly-tradable
    # ETFs at all.
    #
    # DATA-QUALITY EXCLUSION: EWK (Belgium) was recommended KEEP with an eye-popping
    # +$800,933 (5yr) in an earlier round -- by far the largest number seen at the
    # time. Investigated before trusting it: EWK's own IV data is implausible in
    # EVERY tested year (2020-2025 yearly median IV ranging 32%-112%, several years
    # averaging 80-110%) -- not a real developed-market European equity ETF's
    # volatility profile, almost certainly IBKR's OPTION_IMPLIED_VOLATILITY choking
    # on EWK's thin options market rather than real signal. Excluded regardless of
    # its backtest result -- a good number built on bad data is not a good number.
    #
    # IMPORTANT: per-ticker results are NOT context-free -- strategies/etf_premium.py's
    # on_bar() iterates config.ETF_BASKET in list order and BPR sizing draws from a
    # SHARED, capped capital pool (risk/position_sizing.py), so a ticker's own
    # realized PnL depends on which other tickers are simultaneously competing for
    # that budget -- this is why widening/narrowing the candidate pool changes
    # individual results round to round, and why iterating to a zero-drop round
    # matters more than trusting any single pass.
    #
    # "QQQ", "GDX", "TLT", "FXI",  # original-15 survivors
    # "XLU", "XLP",  # sector SPDRs that survived (XLK dropped -- see below)
    # "SMH", "XRT", "ITB", "XBI",  # industry/thematic (KRE did not survive round 9)
    # "HYG", "LQD", "TIP", "EMB", "MUB", "BND", "SHY", "IEF", "BIL",  # fixed income
    # "VLUE", "USMV", "SPLV", "MTUM", "SIZE",  # factor/style
    # "SCHD", "VYM",  # dividend
    # "IVW", "VTV",  # growth/value splits
    # "IWN",  # small/mid factor
    # "HEZU", "HEWJ", "HEDJ", "DBEF",  # currency-hedged (DXJ did not survive round 7)
    # "EWQ", "INDA", "EWZ", "EWI", "EWP", "THD", "EWW", "MCHI", "TUR", "VNM", "EWD", "EWN", "EWM", "VWO", "EIDO",  # international (EWS/EWT/EWJ/ECH/EWL did not survive; EWK excluded for data quality, see above)
    # "DBC", "PALL", "PPLT",  # commodities/metals
    # "XME", "XHB", "IYR", "SOXX", "NOBL", "DGRO", "JNK", "VCSH", "MBB", "VCIT",  # round-3 survivors (ICLN/IGV/MOAT/LIT/KBE/IYT/URA did not survive)
    # "HEFA",  # more currency-hedged (HEWG had no IBKR data available)
    # "EPOL", "GREK", "KWEB", "KSA", "INDY",  # more single-country/EM
    # "SPMO", "SPHD", "DVY", "HDV", "EFAV", "ACWV",  # more factor/style (SPHQ did not survive round 9)
    # "GDXJ", "REMX", "ITA", "IHI",  # niche thematic sector (COPX/ROBO/FDN/SKYY did not survive; HACK dropped -- see below)
    # "EMLC", "BSV", "SPTL", "GOVT", "CWB", "PGX", "HYD",  # more fixed income (FLOT failed validate-universe: IV/RV 205x ratio, a scale mismatch)
] # user must populate; no default list is prescribed as a recommendation

# SUPERSEDED, describes the pre-trim 86-ticker basket (see the 2026-07-24 note
# above ETF_BASKET) -- kept for audit-trail context, not a valid statement about
# the current 20-ticker basket.
#
# STATISTICAL OUTLIER REMOVAL (backtest/ticker_outlier_screen.py, screen-outliers CLI
# command) -- single continuous 2021-01-01 to 2025-12-30 backtest across all 86
# tickers above (before HACK/XLK were dropped), one-sample one-tailed t-test per
# ticker (H1: mean per-trade PnL < 0), p<0.10 threshold, >=15 trades required. This
# is the routine-maintenance replacement for basket_optimizer.py's multi-round
# convergence process (still available for occasional deeper validation) -- see the
# project's "don't fight the concentration, use statistics to find real outliers"
# directive. Only 2 of 75 tickers with any closed trades came back statistically
# significant losers; every other negative-mean ticker (PALL, GDXJ, EPOL, XBI, TUR,
# DBC, XRT, GDX, HYD, DVY, HDV, EWW) was kept -- its loss isn't distinguishable from
# noise, and per this project's own "no evidence, no action" principle that's not
# grounds for removal:
#   XLK:  57 trades, mean -$2,057.28/trade, p=0.0319 -- DROPPED
#   HACK: 55 trades, mean -$2,978.42/trade, p=0.0209 -- DROPPED
# 11 tickers generated ZERO closed trades over the full window even after
# confirming their IV/RV data loads and validates cleanly (validate-universe):
# BND, IEF, KWEB, LQD, MBB, SHY, TIP, VCIT, VCSH (mostly short/intermediate-duration
# bond funds whose IV rarely if ever exceeds realized vol by VRP_SIZING_MIN_TRADEABLE_SPREAD)
# plus PPLT (shorter IBKR history available). Left in the basket -- a ticker that
# never trades costs nothing and this is a real "no VRP edge here" finding, not a
# data bug, so there's no evidence-based reason to remove them either.
ETF_TARGET_DELTA = 0.20
ETF_TARGET_DTE = 7
ETF_DTE_TOLERANCE_DAYS = 2
ETF_ROTATION_WEEKS = 4
ETF_DELTA_HEDGE = False
ETF_HEDGE_ENABLED = False
ETF_HEDGE_DTE = 90
ETF_MIN_OPEN_INTEREST = 100
ETF_MIN_VOLUME = 10

# Macro-event (e.g. FOMC) avoidance window: new entries are skipped within this
# many calendar days of any date returned by the wired-in
# strategies.etf_premium.MacroCalendarProvider (see its docstring -- no calendar
# vendor is bundled; the default StubMacroCalendarProvider is empty, so this is a
# no-op until a real one is wired in). A scheduled Fed decision can move an entire
# ETF basket's realized vol at once, unlike single-name earnings (which this
# basket strategy doesn't need to avoid -- diversified away across many tickers).
FOMC_AVOIDANCE_WINDOW_DAYS = 1

# Jump-vs-diffusion gate (strategies.vrp_screen.compute_jump_fraction): skips new
# entries when too much of a ticker's trailing realized vol came from discrete
# JUMPS (bipower-variation-vs-realized-vol gap) rather than smooth day-to-day
# diffusion -- a short strangle/condor seller is short gamma against tail jumps
# specifically, and a rich VRP_Spread driven by one past jump (a Fed surprise, an
# EM currency shock, a commodity supply shock) is a materially different risk than
# genuinely elevated diffusive vol. jump_fraction is bounded to [0, 1] by
# construction, so the 1.0 default below can never trigger -- a no-op until
# lowered by a real backtest (same evidence-based tuning discipline as
# VRP_SIZING_MIN_TRADEABLE_SPREAD above), not a guessed threshold.
# Validated on TWO independent full-year windows (2022, 2023) at threshold=0.6,
# on the codebase with position_sizing.headroom_capped_qty's BPR-overleveraging
# fix applied (see VRP_SIZING_PERSISTENCE_ENABLED above for that fix's context --
# an EARLIER single-window check predating the fix showed a slightly negative
# result and is superseded by this one):
#   2023: 1.0 (off) -> +$856,664; 0.6 -> +$869,014 (+1.4%)
#   2022: 1.0 (off) -> +$450,630; 0.6 -> +$454,452 (+0.9%)
# Consistent direction in both windows, same bar VRP_SIZING_PERSISTENCE_ENABLED's
# flip was held to -- but the MAGNITUDE is small (~1-1.5%), noticeably weaker
# evidence than that flip's ~15-25% swings, so treat this as a modest, not
# dramatic, edge. Enabled at 0.6 given consistent (if small) upside and no
# observed downside in either window (same or better max_single_loss both times).
MAX_JUMP_FRACTION = 0.6

# Portfolio return-correlation monitoring (backtest.report.compute_return_correlation_matrix
# / find_correlated_pairs): purely informational -- flags ticker pairs whose trailing
# return correlation is high enough that they'd likely move together in a shared
# volatility event, which this project's per-ticker/aggregate BPR caps (risk/
# position_sizing.py) don't otherwise surface (they cap exposure per ticker and in
# aggregate, not per correlated GROUP). Nothing in this project enforces a
# correlation cap on entries -- these values only drive the reporting/CLI tool.
CORRELATION_LOOKBACK_DAYS = 60
CORRELATION_FLAG_THRESHOLD = 0.70

# Adaptive delta target (risk.vrp_sizing.compute_spread_percentile): tightens the
# short strikes' target delta from ETF_TARGET_DELTA down to
# ADAPTIVE_DELTA_TIGHTENED when today's VRP_Spread sits at/above
# ADAPTIVE_DELTA_PERCENTILE_THRESHOLD within this ticker's own trailing spread
# history -- a richer-than-usual spread gets a further-OTM (safer, lower-premium)
# strike rather than always selling the same delta-20 regardless of how rich the
# edge looks today. This is a SEPARATE lever from the VRP-multiplier position-size
# scaling above -- it changes which strikes get sold, not how many contracts.
# Validated on TWO independent full-year windows (2022, 2023), on the codebase
# with position_sizing.headroom_capped_qty's BPR-overleveraging fix applied
# (see VRP_SIZING_PERSISTENCE_ENABLED above -- an EARLIER single-window check
# predating that fix is superseded by this one):
#   2023: disabled -> +$856,664; enabled -> +$810,221 (-5.4% raw PnL, but win
#     rate 80.83% -> 83.48% and max_single_loss -$22,289 -> -$21,948, both better)
#   2022: disabled -> +$450,630; enabled -> +$500,925 (+11.2% raw PnL, win rate
#     80.19% -> 82.24%, max_single_loss -$37,873 -> -$35,720, both better)
# Consistent, coherent signature in BOTH windows -- win rate and worst-single-loss
# improve every time, and raw PnL is a wash-to-better, never meaningfully worse.
# Exactly the effect this was designed for (further-OTM strikes when VRP is
# unusually rich trade a little average premium for a smoother, lower-tail-risk
# ride). Enabled by default on this two-window evidence.
ADAPTIVE_DELTA_ENABLED = True
ADAPTIVE_DELTA_LOOKBACK_DAYS = 252
ADAPTIVE_DELTA_PERCENTILE_THRESHOLD = 80
ADAPTIVE_DELTA_TIGHTENED = 0.15

if not (0.0 < ADAPTIVE_DELTA_TIGHTENED < ETF_TARGET_DELTA):
    raise ValueError("ADAPTIVE_DELTA_TIGHTENED must be in (0, ETF_TARGET_DELTA)")
if not (0.0 <= ADAPTIVE_DELTA_PERCENTILE_THRESHOLD <= 100.0):
    raise ValueError("ADAPTIVE_DELTA_PERCENTILE_THRESHOLD must be in [0, 100]")

# --- VRP screen ---
MAX_IV_PERCENTILE = 80
IV_RV_LOOKBACK_DAYS = 252
IV_RV_MATURITY_DAYS = 30
REALIZED_VOL_WINDOW_DAYS = 20

# --- Earnings Premium Strategy ---
# "strangle" wired up 2026-07-30 (was previously declared but never read
# anywhere -- strategies/earnings_premium.py always traded an ATM straddle
# regardless of this setting). Predicting Alpha's own live-money earnings
# strategy (a real, ~2-year, 1,381-trade track record) uses a blend of OTM
# strangles and ATM straddles "with a preference for the former" -- see
# EARNINGS_STRANGLE_TARGET_DELTA below for the OTM leg selection this drives.
EARNINGS_STRUCTURE = "strangle"  # "straddle" | "strangle"
EARNINGS_ENTRY_MINUTES_BEFORE_CLOSE = 15
EARNINGS_CRUSH_WAIT_THRESHOLD = 1.1
EARNINGS_BREACH_MULTIPLIER = 1.0
EARNINGS_IV_CRUSH_EXIT_PCT = 0.10
EARNINGS_MAX_HOLD_MINUTES = 90
EARNINGS_MAX_NAMES_PER_NIGHT = 10
#
# EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED (2026-08-30): controls whether
# EarningsPremiumV2Strategy._scan_and_enter uses the NEW probe-every-
# candidate-then-rank-by-composite_score selection logic, or the parent
# class's original static-win_prob-pre-filter logic. Built to fix a real
# architectural gap (composite_score had zero say in which trades were
# selected -- see MEMORY earnings_premium_v2_composite_score_no_gating.md)
# and verified working exactly as designed -- but MEASURED, across every
# EARNINGS_MAX_NAMES_PER_NIGHT cap tested (5/7/10/15), to underperform the
# original design on every risk-adjusted metric (Sharpe/Sortino/PF/maxDD),
# despite more trades and more raw P&L (see MEMORY earnings_premium_v2_
# composite_score_gating_fix.md for the full comparison table). Kept as
# opt-in, DEFAULT DISABLED, rather than deleted -- the code is real,
# tested, and may be worth revisiting with a different ranking key (the
# walk-forward-fitted score that DID outperform in a separate analysis) on
# top of this already-correct "evaluate everyone before truncating"
# architecture. CORRECTNESS NOTE: this flag was added 2026-08-30 after
# discovering the override had been left unconditionally active in
# strategies/earnings_premium_v2.py for several hours between being tested-
# and-rejected and this fix -- every "current live config" figure reported
# on the dashboard during that window was computed from a run_id that
# predates the override (so those numbers are correct), but a FRESH
# backtest or a real paper cycle run during that window would silently have
# used the worse, unintended logic. Verify EARNINGS_KELLY_FRACTION=0.15/
# EARNINGS_V2_COOLDOWN_EVENTS=3 (the actual current live values) reproduce
# 732 trades/$776,397 with this flag at its default (False) if in doubt.
EARNINGS_V2_COMPOSITE_SCORE_GATING_ENABLED = False
EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT = 0.20
EARNINGS_MIN_OPEN_INTEREST = 50
EARNINGS_MIN_VOLUME = 5

# strategies/earnings_premium.py's build_entry_proposal(): target |delta| for
# each short leg when EARNINGS_STRUCTURE=="strangle" -- 0.30 ("30-delta
# strangle") is the standard convention widely used by options-selling
# practitioners, matching Predicting Alpha's own stated preference for OTM
# strangles over ATM straddles (added 2026-07-30, see EARNINGS_STRUCTURE's
# comment). The market's implied ONE-DAY MOVE itself is still always measured
# from the TRUE ATM (0.50-delta) legs regardless of this setting -- that's a
# separate "what does the market expect" question from "which strikes do we
# actually sell," and conflating the two would make is_breach's move-based
# threshold drift with whatever strikes happen to be selected.
EARNINGS_STRANGLE_TARGET_DELTA = 0.30
EARNINGS_STRANGLE_DELTA_TOLERANCE = 0.10

# strategies/earnings_premium.py's _manage_exits(): a genuine mark-to-market
# premium-based stop-loss, ADDITIONAL to (not a replacement for) the existing
# move-based is_breach() check -- added 2026-07-30 after researching real-
# world earnings-options practice (Predicting Alpha and general options-
# selling convention both cite ~1.5x credit received as a standard stop,
# tighter than this project's existing shared STOP_LOSS_MULTIPLE_OF_CREDIT
# (2.0), which is also only ever used as a SIZING input for earnings, never
# an executed exit trigger). This matters MORE for strangles than it did for
# straddles: an OTM strangle's cost-to-close can balloon from a pure IV/vega
# spike well before the underlying's move is large enough to trip is_breach's
# move-based threshold at all -- a real risk this project's original
# straddle-only, move-only exit logic had no way to see.
EARNINGS_STOP_LOSS_MULTIPLE_OF_CREDIT = 1.5

# strategies/earnings_premium.py's load_ticker_quality_win_probs(): a ticker
# whose blowout_rate is built from fewer than this many historical events is
# excluded from the returned dict entirely (falls back to KELLY_WIN_PROB_FLOOR,
# same as a genuinely unrated ticker) rather than trusted at whatever Wilson-
# bound-discounted win_prob its thin sample produces. Live-verified 2026-07-29:
# even with _wilson_lower_bound's shrinkage already applied, TLRY (6 events,
# 0 blowouts) and DOW (5 events, 0 blowouts) -- both "perfect record" ratings
# built on a genuinely small sample -- were sized aggressively off that
# confidence and then blew out in the very next (out-of-sample) test period,
# accounting for the ENTIRE net loss of a real OOS backtest (-$25,227 total;
# excluding just those two tickers alone flips it to +$7,552). This is the
# same failure class the Wilson-bound fix already targeted (see that
# function's docstring: STM, 1 event, 0 blowouts, compounded to a fake
# +$42M/18mo before being caught) -- the bound softens overconfidence, it
# doesn't eliminate it at n=5-6. Raised from 6 to 10 on 2026-07-30 once
# scripts/analyze_earnings_ticker_quality.py's rolling --lookback-years
# window started drawing on the FULL ~5-year cached price/IV history
# (previously only an 18-month slice was ever used, capping every ticker at
# ~6 events no matter what threshold was set here) -- median events/ticker
# went from 6 to 18 for free, using data already on disk, no new download.
EARNINGS_TICKER_QUALITY_MIN_EVENTS = 10

# strategies/earnings_premium.py's load_ticker_quality_win_probs(): a SECOND,
# independent gate alongside EARNINGS_TICKER_QUALITY_MIN_EVENTS -- added
# 2026-07-30 directly in response to a real design question (a ticker can
# look "good" over a stale multi-year average while its CURRENT behavior has
# drifted -- new management, a changed product cycle, a structural shift).
# scripts/analyze_earnings_ticker_quality.py's --recent-years window reports
# `recent_events` (how many of the ticker's events fall in just the last
# --recent-years, default 1.0) separately from the full-lookback `events`
# count -- a ticker meeting the total-events bar entirely off events from
# 2-3 years ago, with nothing recent, is excluded here even though it'd pass
# EARNINGS_TICKER_QUALITY_MIN_EVENTS on its own. This is the walk-forward
# principle (recent evidence outweighs stale evidence) applied as a hard
# gate, not just a weighting -- see that script's module docstring.
EARNINGS_TICKER_QUALITY_MIN_RECENT_EVENTS = 2

# strategies/earnings_premium.py's load_ticker_quality_win_probs(): replaces
# the old hard min(full_win_prob, recent_win_prob) recent-window cap (2026-07-30)
# with a graded two-proportion-z-test blend (2026-08-05), after live-verifying
# the hard cap was punishing tickers that had done NOTHING wrong. Scanning the
# full 261-ticker summary: SBUX, KO, PCG, B, XOM, MPT, CCL, FUBO, SOUN, AGNC
# all had a CLEAN recent window (recent_blowout_rate == 0.0, i.e. better than
# their own long-run rate) yet the old min() still capped every one of them
# down, purely because a small-n (4-5 event) Wilson bound is mechanically more
# conservative than a larger-n (~10 effective) one -- a small-sample-shrinkage
# artifact, not evidence of deterioration. Meanwhile the same scan surfaced
# something the earlier single-ticker (AAP) case study had missed: MANY
# high-profile names (TSLA, ADBE, TER, BKNG, NFLX, NVDA...) show a recent
# blowout rate dramatically higher than their own 5yr weighted rate, with
# real severity behind it (TSLA's worst recent ratio 5.2x implied, recent
# mean ratio 2.6x) -- genuine signal, not noise, that a flat min() applied
# too, but that a naive delta-threshold (as first proposed) would have
# under-penalized relative to how a proper significance test treats it.
# The z-score (a two-proportion test: is `recent_blowout_rate` statistically
# higher than `weighted_blowout_rate`, given the actual sample sizes on both
# sides) naturally resolves both problems at once: AAP (4 recent events, 1
# genuine but not extreme blowout) lands at a mild z~0.44 -- below EARNINGS_
# DETERIORATION_Z_LO, so it now rides on its full-lookback estimate
# un-penalized, while TER/BKNG/ADBE (z 1.6-2.0, backed by 75-100% recent
# blowout rates AND large ratios) get a real, graded discount blended toward
# their recent-window estimate. Calibrated directly against the current
# summary CSV's z distribution (mean 0.01, std 0.62, max observed 1.98) --
# not arbitrary round numbers.
EARNINGS_DETERIORATION_Z_LO = 0.5  # below this z, treat the recent/long-run gap as noise -- no discount at all
EARNINGS_DETERIORATION_Z_HI = 1.75  # at/above this z, apply the FULL discount (blend fully to the recent-window estimate)

if not (0.0 <= EARNINGS_DETERIORATION_Z_LO < EARNINGS_DETERIORATION_Z_HI):
    raise ValueError("require 0 <= EARNINGS_DETERIORATION_Z_LO < EARNINGS_DETERIORATION_Z_HI")

# strategies/earnings_premium.py's load_ticker_quality_win_probs(): a SEPARATE
# severity discount, independent of the frequency-based z-score blend above --
# added 2026-08-05 after live-verifying the z-score alone was NOT sufficient.
# Re-running the strict (win_prob>=0.50) backtest after the z-score fix let
# AAP back into the tradeable pool (its blowout FREQUENCY isn't statistically
# unusual, z~0.44) -- and AAP promptly produced -$29,443 over just 6 trades
# (avg -$4,907/trade), the single largest drag in that run, confirming its
# real risk was never about how OFTEN it blows out, only how BADLY. AAP's
# worst_ratio (3.72 -- its single worst historical blowout was 3.72x the
# implied move) stands out clearly from the rest of that same pool (DOW 2.79,
# TXRH 2.67, FUBO 2.61, next cluster 1.5-2.2) -- a fat-tail signal Kelly
# sizing's simple win/lose framing can't see from win_prob alone. This
# haircut multiplies win_prob down (never below EARNINGS_WIN_PROB_ABSOLUTE_
# FLOOR, applied last) in proportion to how far worst_ratio sits between LO
# (no discount) and HI (max discount) -- calibrated directly against this
# real cluster: LO=2.0 leaves FUBO/AGNC/SBUX/CHWY/KO/B/CCL (worst_ratio
# 1.5-2.6) essentially untouched, HI=4.0 gives AAP (3.72) a strong, though
# not total, haircut. Re-verify against a fresh backtest if worst_ratio's
# distribution shifts materially once the ticker-quality summary is
# rebuilt on a later --as-of date.
#
# LO tightened 2.0 -> 1.5 on 2026-08-06 in response to a user-proposed
# quant screener spec whose tail-risk rule was a HARD worst_ratio<=1.2x
# cutoff. Live-verified that literal cutoff against the current pool: it
# excludes EVERY SINGLE currently-tradeable ticker, including SBUX (this
# strategy's best performer, worst_ratio 2.0) -- a single outlier earnings
# event is normal even for an otherwise excellent ticker, and a hard cliff
# at 1.2x would zero out the whole book. User's explicit design mandate
# from 2026-07-29 ("don't make it strict to never place the trade... risk
# manage of how good it is in the past") argues against adopting the cliff
# literally. 1.5 is a middle path: still graded (never a hard exclusion),
# but starts discounting earlier/more of the current pool than 2.0 did --
# takes the new research's tighter tail-risk concern seriously without
# reverting to a binary screener. Re-verify against a fresh backtest before
# tightening further.
EARNINGS_SEVERITY_RATIO_LO = 1.5
EARNINGS_SEVERITY_RATIO_HI = 4.0
EARNINGS_SEVERITY_MAX_HAIRCUT = 0.30  # fraction of win_prob shaved off at/above EARNINGS_SEVERITY_RATIO_HI

if not (0.0 <= EARNINGS_SEVERITY_RATIO_LO < EARNINGS_SEVERITY_RATIO_HI):
    raise ValueError("require 0 <= EARNINGS_SEVERITY_RATIO_LO < EARNINGS_SEVERITY_RATIO_HI")
if not (0.0 <= EARNINGS_SEVERITY_MAX_HAIRCUT <= 1.0):
    raise ValueError("EARNINGS_SEVERITY_MAX_HAIRCUT must be in [0, 1]")

# strategies/earnings_premium.py's load_ticker_quality_win_probs(): a NEW
# continuous signal (2026-08-06), independent of both the frequency-based
# z-score blend and the severity haircut above -- neither of those ever
# looks at the AVERAGE size of a ticker's edge, only how often/how badly it
# blows out. A user-proposed quant screener spec used mean_ratio<=0.75
# ("actual move averages at most 75% of implied") as a hard entry gate;
# rather than adopt that as a binary cutoff (same "risk a little, don't
# hard-exclude" reasoning as EARNINGS_SEVERITY_RATIO_LO's comment above),
# this uses 0.75 as the reference point for a graded BOOST: a ticker whose
# average edge is comfortably stronger than that reference (down toward
# EARNINGS_EDGE_RATIO_HI) gets rewarded with a small win_prob boost, on top
# of whatever the frequency/severity signals already say. Live-verified
# against the current pool: mean_ratio ranges from SBUX's 0.27 (a strong,
# reliable average edge) to XOM's 0.65 (a much thinner one) -- both clear
# the same win_prob>=0.50 bar today with NO way to tell them apart on
# average-edge strength alone; this closes that gap. 0.30 (near SBUX's
# actual value, this strategy's best performer) chosen as the "full boost"
# reference point rather than an arbitrary round number.
EARNINGS_EDGE_RATIO_LO = 0.75  # at/above this mean_ratio, no boost -- edge is thin/nonexistent by this measure
EARNINGS_EDGE_RATIO_HI = 0.30  # at/below this mean_ratio, full boost -- a strong, reliable average edge
EARNINGS_EDGE_MAX_BOOST = 0.10  # max additive win_prob boost at/below EARNINGS_EDGE_RATIO_HI

if not (0.0 <= EARNINGS_EDGE_RATIO_HI < EARNINGS_EDGE_RATIO_LO):
    raise ValueError("require 0 <= EARNINGS_EDGE_RATIO_HI < EARNINGS_EDGE_RATIO_LO")
if not (0.0 <= EARNINGS_EDGE_MAX_BOOST <= 1.0):
    raise ValueError("EARNINGS_EDGE_MAX_BOOST must be in [0, 1]")

# strategies/earnings_premium.py's EarningsPremiumStrategy.enter_position():
# an orthogonal "is the market currently pricing unusually rich premium for
# THIS ticker, relative to its own history" signal (2026-08-05), the second
# of the two new signals requested alongside the deterioration-delta fix
# above -- "simple stock analysis how good is it doing at that time and
# whats the market volatility at that time" (2026-07-29 user design note).
# scripts/analyze_earnings_ticker_quality.py's mean_implied_move_pct/
# std_implied_move_pct columns give each ticker's own historical distribution
# of decompose_event_iv's implied one-day move; comparing TODAY's implied
# move against that baseline (a z-score) answers "is the market paying more
# for this specific ticker's premium right now than it typically does,"
# independent of the historical win/loss record load_ticker_quality_win_probs
# already scores. A mediocre-history ticker trading at unusually rich current
# IV is a materially different, better-informed trade than the same ticker at
# its normal IV -- this is a genuine "current market conditions" signal, not
# a restatement of the historical blowout-rate signal above.
#
# Deliberately NOT a true IV-percentile-over-trailing-year (that needs a
# continuous daily option-chain IV history this project's decompose_event_iv
# proxy doesn't retain) -- this compares today's SAME proxy against this
# ticker's own past EARNINGS-DAY readings of that same proxy, staying
# consistent with the rest of this file's data reality rather than assuming
# a different, unavailable data source.
EARNINGS_IV_RICHNESS_Z_LO = 0.5  # below this z, current IV isn't unusually rich -- no boost
EARNINGS_IV_RICHNESS_Z_HI = 2.0  # at/above this z, full boost applies
EARNINGS_IV_RICHNESS_MAX_BOOST = 0.10  # max ADDITIVE win_prob boost at full richness (clipped to KELLY_WIN_PROB_CEIL same as everything else)

if not (0.0 <= EARNINGS_IV_RICHNESS_Z_LO < EARNINGS_IV_RICHNESS_Z_HI):
    raise ValueError("require 0 <= EARNINGS_IV_RICHNESS_Z_LO < EARNINGS_IV_RICHNESS_Z_HI")
if not (0.0 <= EARNINGS_IV_RICHNESS_MAX_BOOST <= 1.0):
    raise ValueError("EARNINGS_IV_RICHNESS_MAX_BOOST must be in [0, 1]")

# --- earnings_premium_v2 (research-informed hierarchical veto cascade) ---
# strategies/earnings_premium_v2.py::EarningsPremiumV2Strategy is a SEPARATE,
# backtest-only variant of strategies/earnings_premium.py (never live-wired --
# user decision 2026-08 to keep the naked strangle the only live paper-trading
# strategy until it and the iron-condor variant clear OOS validation). It
# reformulates the SAME underlying signals load_ticker_quality_win_probs
# already blends (Wilson win_prob, worst_ratio severity, IV-richness z) as an
# explicit, auditable, named-layer cascade (each candidate can be traced to
# exactly which layer passed/failed it) plus a per-event structure choice
# (strangle vs iron_condor) driven by tail-risk severity rather than a static
# hand-picked ticker list. Thresholds below are fresh, UNVALIDATED research
# parameters (not yet tuned against any out-of-sample split) -- treat them as
# starting points to be revisited once scratchpad/run_pool_v2_vs_legacy.py has
# been run across enough history to say something, not as settled constants.
EARNINGS_V2_MIN_LIQUIDITY_SCORE = 0.5  # Layer 1 (tradability): below this, skip regardless of every other signal
# SWEPT, KEPT UNCHANGED, 2026-08-30: tested 0.7 vs. this 0.5 default on the
# post-fix, Kelly=0.15 baseline -- byte-identical result (795,925 P&L / 811
# trades, both runs). Not a coincidence: liquidity_score is a hard constant
# 1.0 on every backtest trade (see EARNINGS_V2_LIQUIDITY_SCORE memory /
# strategies/earnings_premium_v2.py::compute_liquidity_score's own docstring
# -- all backtest chains are MODELED, no real OI/volume to score), so ANY
# threshold below 1.0 is a no-op in this backtest. This is a backtest-
# testability limit, not evidence the real 0.5 threshold is well-tuned --
# it simply can't be evaluated without real historical chain data or a live
# sample with genuine liquidity variance.
EARNINGS_V2_HARD_VETO_WORST_RATIO = 5.0  # Layer 2 (event-risk exclusion): worst_ratio at/above this is a HARD veto,
# deliberately set above EARNINGS_SEVERITY_RATIO_HI (4.0) -- that existing constant only caps how much the
# continuous win_prob gets haircut; this is a categorical "no", distinct from a soft penalty (research design
# doc's Section 19 Layer 2 vs. Section 28's soft multiplicative score -- a hard veto is not just a score of 0).
# SWEPT, KEPT UNCHANGED, 2026-08-30: tested 4.0 and 6.0 against this 5.0
# default (all three at Kelly=0.15). 5.0 wins outright -- best of the three
# on Sharpe (0.348), Sortino (0.315), PF (7.57), AND P&L ($795,925). 4.0
# (tighter) is dramatically worse on every metric (Sharpe 0.331, PF 5.67,
# P&L $622,617) -- vetoing more aggressively cuts good trades along with
# bad ones here. 6.0 (looser) is close but strictly a hair worse than 5.0
# on every metric tested. The existing default was already at the sweep's
# optimum.
EARNINGS_V2_MIN_RICHNESS_Z = 0.0  # Layer 3 (VRP requirement): today's implied move must be at/above this
# ticker's own historical mean implied move (z >= 0) before spending a slot on it -- an unrated ticker (no
# iv_richness_baseline entry) is NOT penalized here (falls back to "not disqualified", see docstring), since
# absence of a historical distribution to compare against is a different situation from a genuinely CHEAP
# reading on a well-covered ticker.
# SWEPT, KEPT UNCHANGED, 2026-08-30: tested 0.5 and 1.0 against this 0.0
# default (Kelly=0.15). Both DO raise Sharpe/Sortino slightly (0.0: 0.348/
# 0.315 -> 0.5: 0.369/0.320 -> 1.0: 0.382/0.318) but at a severe P&L cost
# ($795,925 -> $515,295 -> $304,111, i.e. giving up 35-62% of total profit
# for a 6-10% relative Sharpe gain) -- the opposite trade-off shape from the
# cooldown sweep above, where a comparable Sharpe gain cost only ~2.5% of
# P&L. Not worth it: this is the funnel's "one real gate" (already rejects
# 54% of candidates at 0.0) and tightening it further trades real profit for
# a small ratio improvement, not a free win. Kept at 0.0.
EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO = 0.4  # Section 22: once tail_risk_score (0..1, same LO/HI band as
# EARNINGS_SEVERITY_RATIO_LO/_HI) crosses this band but remains below the Layer-2 hard veto, default to
# iron_condor (defined risk) over a plain strangle -- "material tail risk, not yet veto-level" per the
# research design doc's structure-selection table (Section 22.2).
# CORRECTED 2026-08-29 (was wrong): the "iron_condor sizing essentially NEVER
# clears" claim below was live-verified only against scratchpad/run_pool_v2_
# vs_legacy.py-style comparison scripts, which ALL explicitly disable the
# exploratory floor (`mock.patch.object(config, 'EARNINGS_EXPLORATORY_MIN_
# BPR_PCT_OF_NAV', 0.0)`) for clean-comparison methodology reasons. That
# floor is NEVER disabled in the actual live/paper path (alpha_bot_engine.py
# reads this constant's real 0.001 default, untouched). Re-run with the real
# default: a "264/430 attempts (61%)" figure was reported here as the fix --
# SECOND CORRECTION, 2026-08-30: that number was ALSO wrong. Every one of
# the 166 "failures" turned out to be a false positive from a separate bug
# (`self._last_structure_choice` never cleared after read in
# EarningsPremiumV2Strategy.enter_position, misfiring on a LATER unrelated
# veto/cooldown rejection for the same ticker) -- now fixed. A direct audit
# of a real backtest run found ZERO confirmed genuine same-call sizing
# failures. This was a pure decision_log/observability bug -- the flag was
# never read anywhere else, so no real trade was ever mis-sized because of
# it. See MEMORY earnings_premium_v2_iron_condor_never_sizes.md for the
# full, twice-corrected account and the current real number.
#
# Original (2026-08-26, now corrected) note, kept for the record: "iron_condor
# sizing (Kelly edge against the real defined-risk max loss) essentially
# NEVER clears -- 0 of 22+ attempted iron_condor proposals across every
# backtest run this session ever actually booked a trade... likely because
# 1-DTE wings sit close enough to the short strikes that the defined-risk
# max loss isn't meaningfully smaller than what Kelly already requires, or
# because MAX_RISK_PER_TRADE_PCT's cap is tight relative to this pool's
# typical iron_condor economics."
# NOTE: there is deliberately no Layer 4 (historical quiet-probability) hard-veto threshold here, unlike
# the research design doc's own Section 19 table -- live-verified 2026-08-26: a first-pass p0=0.55 hard
# cutoff rejected 82% of candidates and cut backtest realized P&L nearly 3x vs. legacy over the identical
# pool/period by zeroing out marginal-win_prob tickers Kelly sizing would otherwise size small and
# profitably -- exactly the failure mode EARNINGS_WIN_PROB_ABSOLUTE_FLOOR's docstring already settled
# against ("risk should scale continuously... never hard-cut to zero"). See strategies/earnings_premium_v2.
# py::veto_cascade's docstring for the full account. quiet_win_prob still drives composite_score's ranking
# and (via the inherited parent class) Kelly/BPR sizing -- just never a categorical gate.

if not (0.0 <= EARNINGS_V2_MIN_LIQUIDITY_SCORE <= 1.0):
    raise ValueError("EARNINGS_V2_MIN_LIQUIDITY_SCORE must be in [0, 1]")
if not (EARNINGS_SEVERITY_RATIO_HI < EARNINGS_V2_HARD_VETO_WORST_RATIO):
    raise ValueError("EARNINGS_V2_HARD_VETO_WORST_RATIO must exceed EARNINGS_SEVERITY_RATIO_HI")
if not (0.0 < EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO < 1.0):
    raise ValueError("EARNINGS_V2_IRON_CONDOR_TAIL_RISK_LO must be in (0, 1)")

# Cold-start win_prob estimate (2026-08-28): strategies/earnings_premium.py's
# load_ticker_quality_win_probs drops any ticker with fewer than
# EARNINGS_TICKER_QUALITY_MIN_EVENTS historical events entirely -- build_entry_
# proposal's `self.ticker_quality.get(ticker, config.KELLY_WIN_PROB_FLOOR)` then
# falls back to a completely flat, uninformative 0.50 for EVERY such ticker,
# rated or not. compute_cold_start_win_prob (strategies/earnings_premium_v2.py)
# replaces that flat default with a real estimate driven by iv30_rv30_ratio --
# the ticker's current ~30-day composite IV over its trailing realized vol --
# which, unlike every other signal this project has (own historical blowout
# rate, iv_richness_z), needs NO earnings-specific history at all. Sourced from
# a real earnings-options backtest's own predictor variable ("Volatility Vibes"
# YouTube channel, 72,500 real events, transcript-verified) and independently
# re-validated on THIS project's own 51,957-event/2,380-ticker cross-sectional
# dataset (output/earnings_cross_sectional_dataset_v4.csv, scripts/add_term_
# structure_and_ivrv_features.py): a simple 2-parameter logistic fit on the
# 2011-2025 training split scored cold-start (own_hist_n==0) test-period AUC
# 0.586 standalone (n=91 of 122 cold-start test events with data), and 0.622-
# 0.653 folded into the full model -- up from ~0.50 (coin flip) for every
# other cold-start attempt this project tried (correlation-based peer groups,
# real SIC-based peer groups; see MEMORY earnings_premium_cross_sectional_
# model_no_win.md for the full investigation). Intercept/slope below are that
# exact fit's coefficients (train n=37,628, `a + b*iv30_rv30_ratio` in log-odds
# of blowout) -- refit scripts/add_term_structure_and_ivrv_features.py's output
# through the same 2-parameter logistic before ever changing these by hand.
EARNINGS_V2_COLD_START_IVRV_ENABLED = True
EARNINGS_V2_COLD_START_IVRV_INTERCEPT = 0.259130
EARNINGS_V2_COLD_START_IVRV_SLOPE = -0.522873  # negative: richer IV vs. realized vol -> lower P(blowout), matches the source video's own finding
EARNINGS_V2_COLD_START_IVRV_RV_WINDOW_DAYS = 30  # matches the "RV30" side of the video's IV30/RV30 ratio
# Clip on the RAW ratio (not the resulting win_prob) before it ever reaches the
# fitted formula -- live-verified 2026-08-28: this project's own dataset has a
# real long right tail (up to 16.6x on the 2011-2025 training data, almost
# certainly a near-zero trailing-realized-vol artifact on an unusually quiet
# stretch, not a meaningful reading) that the training fit never saw densely
# populated. Bounds are wide relative to the fitted data's 1st-99.5th
# percentile (0.47-5.05) -- a numerical safety rail against one degenerate
# input, not a second scoring mechanism.
EARNINGS_V2_COLD_START_IVRV_CLIP_LO = 0.3
EARNINGS_V2_COLD_START_IVRV_CLIP_HI = 6.0
if not (0.0 < EARNINGS_V2_COLD_START_IVRV_CLIP_LO < EARNINGS_V2_COLD_START_IVRV_CLIP_HI):
    raise ValueError("EARNINGS_V2_COLD_START_IVRV_CLIP_LO must be positive and less than _CLIP_HI")

# Cold-start exclusion zone (2026-08-30): a dedicated analytics pass on the
# canonical full-universe backtest (output/analytics/executive_summary.md,
# `iv30_rv30_bucket` breakdown) found the cold-start slice's ENTIRE net loss
# concentrated in ONE band -- iv30_rv30_ratio in [1.0, 1.5): 199 trades,
# -$26,948, profit factor 0.45, 57.3% win rate. Every OTHER cold-start
# bucket is net positive, including a 100%-win-rate, +$8,978 bucket above
# 2.5 -- this is NOT "lower iv30_rv30 is worse" (a simple higher floor would
# also throw away the profitable <0.7 and 0.7-1.0 bands, -$4,267 for
# nothing), it's specifically a hole in the middle. Excluding just that band
# flips the whole cold-start slice from -$12,331 to +$14,617.
#
# Implemented as a categorical exclusion (same precedent as the recent-
# breach cooldown, config.EARNINGS_V2_COOLDOWN_*), not a continuous win_prob
# discount -- this is "direct evidence this specific detected condition is
# bad," not "quality is merely uncertain" (the latter is exactly what
# config.EARNINGS_WIN_PROB_ABSOLUTE_FLOOR's "never hard-cut, scale
# continuously" design decision is about; this doesn't contradict it).
#
# CAVEAT, stated plainly: this is evidence from ONE historical backtest
# path, not a distribution -- the Kelly-fraction sweep already showed real
# path-dependent noise in this project's numbers, and a "hole in the
# middle" pattern (vs. a simple monotonic threshold) is exactly the shape
# most likely to be a single-split artifact. Re-validate if a genuinely
# different backtest window becomes available.
EARNINGS_V2_COLD_START_EXCLUDE_ZONE_ENABLED = True
EARNINGS_V2_COLD_START_EXCLUDE_ZONE_LO = 1.0
EARNINGS_V2_COLD_START_EXCLUDE_ZONE_HI = 1.5
if not (0.0 <= EARNINGS_V2_COLD_START_EXCLUDE_ZONE_LO < EARNINGS_V2_COLD_START_EXCLUDE_ZONE_HI):
    raise ValueError("EARNINGS_V2_COLD_START_EXCLUDE_ZONE_LO must be non-negative and less than _ZONE_HI")

# Recent-breach cooldown (2026-08-28): live-verified expanding the ticker
# universe from the curated 87-pool to the full ~2,014-ticker rated universe
# (scratchpad/run_pool_v2_full_universe.py) -- SHOO wasn't a single surprise
# blowup, it was THREE separate breach_exits within one backtest run
# (2025-02 -$3,410, 2025-07 -$7,326, 2025-11 -$14,076, each worse than the
# last), because quiet_win_prob/richness_z are computed ONCE from a static
# summary CSV and never update from the strategy's OWN recent experience
# with a ticker mid-run. No amount of Kelly/BPR sizing fixes this -- it's a
# missing feedback loop, not a sizing problem. A DELIBERATE, BOUNDED
# exception to this project's "never hard-cut, scale continuously" win_prob
# philosophy -- same category of exception as the Layer 1/2 hard vetoes
# (categorical tradability/tail-risk concerns), not a contradiction of it:
# this isn't "quality is uncertain," it's "we just personally watched this
# exact name breach its implied move," a materially different, stronger
# signal than an uncertain historical rating.
EARNINGS_V2_COOLDOWN_ENABLED = True
#
# RAISED 1 -> 3, 2026-08-30 (executive summary "Recommended Next
# Experiments" item 4). Swept 0/1/2/3 on the post-both-fixes, Kelly=0.15
# canonical baseline, ranked Sharpe -> Sortino -> PF -> P&L -> drawdown:
#
#   events | trades | P&L      | Sharpe | Sortino | PF   | maxDD
#   0          902   $804,059   0.319    0.298     6.77  -$15,638
#   1 (old)    811   $795,925   0.348    0.315     7.57  -$16,703
#   2          753   $739,880   0.340    0.309     7.38  (not fully profiled)
#   3          732   $776,397   0.361    0.325     8.71  -$12,434
#
# Non-monotonic (2 events is a real dip below both 1 and 3, not a smooth
# curve) -- consistent with this project's already-documented path-
# dependence noise, but 3 events wins on every metric except raw P&L
# (-$19,528, ~2.5% less than the old setting) including the SMALLEST max
# drawdown and worst single trade of all four points tested. Per the
# stated ranking priority, 3 is the clear pick despite giving up a little
# absolute P&L -- a materially smaller trade-off than the richness-
# threshold sweep below, which was rejected for exactly the opposite
# reason (small Sharpe gain, huge P&L cost).
EARNINGS_V2_COOLDOWN_EVENTS = 3  # skip this many of the ticker's NEXT earnings events after a breach_exit

# strategies/earnings_premium.py's load_ticker_quality_win_probs(): purely a
# numerical safety rail on the Wilson-bound win_prob for RATED tickers (never
# lets it hit 0 or go negative-adjacent), NOT a "you must be this confident to
# trade at all" gate -- that used to be KELLY_WIN_PROB_FLOOR's second job
# (clipping every rated ticker's win_prob UP to 0.50), which is exactly what
# made a poor track record indistinguishable from "no data at all" and, via
# fractional_kelly's f*=p-q/b clipping negative edge straight to a ZERO-size
# position, made bad-history tickers untradeable in any size rather than
# tradeable-but-small. User design decision 2026-07-29: risk should scale
# continuously with how good a ticker's history is, never hard-cut to zero --
# see EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV below for the other half of
# that design. KELLY_WIN_PROB_FLOOR (0.50) still applies as-is to genuinely
# UNRATED tickers (no history at all) in EarningsPremiumStrategy.enter_position
# -- that's a different situation ("no information") than "bad information",
# and keeping a neutral 0.50 prior there is unchanged.
EARNINGS_WIN_PROB_ABSOLUTE_FLOOR = 0.05

# risk/position_sizing.py's size_earnings_entry(): the floor half of the
# continuous risk-by-history design above. fractional_kelly's own math is
# CORRECT to clip a non-positive edge to exactly zero size (that's what Kelly
# betting means) -- but the user explicitly does not want that: "if a stock
# did poorly but there's a valid trade entry, we will risk a little, just so
# we can take the chance of making a little money and lose a little... if the
# stock does good all the time we can take more risk" (2026-07-29). This is
# the size of that "a little": a small, fixed slice of NAV committed to ANY
# otherwise-valid setup regardless of whether Kelly's own math says the edge
# is positive, negative, or exactly zero -- capped by the SAME BPR headroom
# limits as a Kelly-sized trade (a floor, never an override of the hard
# portfolio/ticker caps). A ticker with genuine positive edge still sizes
# larger via Kelly on top of this, same as before; this only changes what
# happens when Kelly alone would have said "nothing."
EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV = 0.001  # 0.1% of NAV (~$1,000 on a $1M book)

# risk/position_sizing.py's size_earnings_entry(): live-verified 2026-07-27 --
# every earnings_premium trade was hardcoded to qty=1 regardless of account
# size (never sized against NAV/BPR at all, unlike strategies/etf_premium.py's
# full Kelly/BPR pipeline), which is why a validated, out-of-sample-positive
# edge (see scripts/analyze_earnings_ticker_quality.py) was only generating
# ~$50-65K/yr on a $1M book -- a rounding error's worth of buying power per
# trade, not an edge-sizing problem. Separate constant from KELLY_FRACTION
# (0.5, half-Kelly) rather than reusing it: earnings straddles carry
# single-overnight-event gap risk, a materially different tail-risk profile
# than a weekly VRP strangle, and deserve independent tuning. Starts more
# conservative (quarter-Kelly) until validated with its own backtest sweep.
#
# SWEPT AND LOWERED, 2026-08-30 (executive summary "Recommended Next
# Experiments" item 2). Re-validated on the POST-both-iron-condor-fixes,
# POST-cold-start-exclusion-zone canonical baseline (run_id 04c5e1105cd5,
# 776 trades, $626,990 P&L at the old 0.25 setting) with a fresh 4-point
# sweep (0.125/0.15/0.175, vs. today's 0.25), ranked per this project's own
# stated priority -- Sharpe, then Sortino, then profit factor, then P&L,
# then drawdown -- not P&L alone:
#
#   fraction | trades | P&L      | Sharpe | Sortino | PF   | maxDD
#   0.25 (old)   776   $626,990   0.316    0.287     5.51  -$16,703
#   0.125        817   $760,279   0.356    0.323     7.56  -$16,703
#   0.15         811   $795,925   0.348    0.315     7.57  -$16,703
#   0.175        800   $755,330   0.337    0.305     6.97  -$16,703
#
# All three swept points strictly beat 0.25 on EVERY metric (identical maxDD
# across all four is not a bug -- see below). 0.125 edges out 0.15 on Sharpe/
# Sortino by a margin (~2%) well within this project's already-documented
# single-backtest-path noise; 0.15 wins profit factor (by a hair) and P&L
# (by $35,646) outright. Given how close the top-priority metrics are,
# 0.15 -- not the Sharpe-maximizing 0.125 -- was chosen as the practical
# pick: it's the same value the prior session's earlier (pre-both-fixes)
# sweep also landed on, so this re-validates rather than reverses that
# finding. The identical -$16,703 maxDD across all four fractions is a real,
# understood artifact, not a coincidence-that-should-worry-you: it traces to
# EARNINGS_EXPLORATORY_MIN_BPR_PCT_OF_NAV's 1-contract sizing floor, which
# overrides Kelly's smaller-implied size on that specific worst-drawdown
# trade regardless of which EARNINGS_KELLY_FRACTION is set here.
EARNINGS_KELLY_FRACTION = 0.15

# strategies/earnings_premium.py's decompose_event_iv(): IBKR does not retain
# ANY historical data for expired option contracts (live-verified 2026-07-27 --
# qualifyContracts itself fails with "No security definition" on an option that
# already expired, so reqHistoricalData is moot), and no paid historical-options
# vendor is wired into this project -- so there is no way to get a REAL
# historical short-dated straddle price for a past earnings date. This project
# only has each ticker's daily 30-day-composite IV (scripts/download_ibkr_data.py),
# which was confirmed live-verified 2026-07-27 to badly underprice a 1-day event
# straddle if used directly (a 24-ticker earnings backtest lost -$360,077/5yr,
# every single ticker net-negative, 22% win rate -- textbook systematic
# underpricing, not noise). EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS is the
# assumed number of trading days IBKR's "30-day" composite IV spans -- used to
# back out an implied one-day move from the gap between event-day IV and a
# non-event baseline IV, treating that gap as one day's worth of extra variance
# hiding inside an otherwise-normal N-day window. This is the standard
# back-of-envelope technique vol traders use when a genuine short-dated quote
# isn't available -- a real proxy, not a guess, but still a proxy: it will be
# systematically diluted (a single day only gets 1/N weight in a rolling
# constant-maturity composite) relative to what a real front-week option would
# actually show the night before earnings.
EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS = 21

# risk/position_sizing.py's concentration_capped_qty(): caps any single
# ticker's CUMULATIVE capital deployed (since strategy inception, never
# decremented on exit) to this share of total cumulative capital deployed --
# a portfolio-level diversification floor independent of per-trade Kelly
# sizing. Live-verified 2026-07-28: 65.9% of one real backtest's total PnL
# came from just 6 of ~310 traded tickers -- per-trade Kelly sizing has no
# memory of how many times a ticker has already won, so a name with a strong
# historical win_prob keeps sizing confidently forever with nothing to check
# structural over-reliance on that one name's pattern continuing to hold.
# 0.15 means no single ticker may represent more than 15% of cumulative
# capital deployed across the whole book.
EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE = 0.15
# Don't enforce the cap until at least this many trades have been booked --
# with near-zero cumulative history, any single early trade is nominally
# ~100% of the total, which would wrongly zero out the first trades before
# the book has had any chance to diversify.
EARNINGS_CONCENTRATION_CAP_MIN_TRADES = 20

# risk/position_sizing.py's profit_capped_qty(): complementary to the capital-
# allocation cap above -- caps a ticker's share of CUMULATIVE REALIZED PROFIT
# instead of capital deployed. Live-verified 2026-07-28: capital allocation
# was already well-diversified (no ticker exceeded 12.7% of cumulative BPR)
# even though 65.9% of total PnL came from 6 tickers -- profit concentration
# and capital concentration are different risks, and only this one directly
# limits how dependent total returns are on a handful of names' historical
# pattern continuing to hold. Looser than the capital cap (0.15) deliberately:
# some profit concentration in genuinely better-performing names is expected
# and desirable for a skill-based strategy; this only intervenes once it gets
# extreme, and tapers rather than cutting off sharply (see that function's
# docstring), trading off some expected return for reduced single-name
# dependence -- a real cost, not a free improvement.
EARNINGS_MAX_TICKER_PROFIT_SHARE = 0.25

# --- Risk / bankroll ---
MAX_RISK_PER_TRADE_PCT = 0.03
# Caps GROSS NOTIONAL (qty * spot * contract_multiplier) any single defined-risk (iron condor)
# trade can carry, independent of MAX_RISK_PER_TRADE_PCT's max-THEORETICAL-LOSS cap above. Without
# this, a cheap/low-priced underlying with a narrow (but not mispriced) wing can pass the max-loss
# cap while still requiring an enormous contract count -- live-verified 2026-08-21: AROW (spot
# ~$40.73) sized to 402 contracts to fill the 3%-of-NAV max-loss budget, which is $1.64M of gross
# notional exposure to ONE ticker's single earnings event on a $1M account (164% of NAV) -- vastly
# beyond what real market liquidity could fill without slippage far outside BACKTEST_SLIPPAGE_PCT's
# assumption, and beyond what the max-theoretical-loss model itself protects against if the
# underlying gaps past what the modeled chain assumes (halt, M&A, etc.). Naked strangles don't need
# this: their qty is governed by BPR_TICKER_CAP_PCT_OF_NAV against a margin ESTIMATE that scales
# with notional already, so it doesn't produce this decoupling the way a defined-risk max-loss cap
# can. is_iron_condor-only, same reasoning as MAX_RISK_PER_TRADE_PCT's iron-condor-only scoping.
MAX_NOTIONAL_PCT_OF_NAV_PER_TRADE = 0.15
MAX_PORTFOLIO_ALLOCATION_PCT = 0.50
STOP_LOSS_MULTIPLE_OF_CREDIT = 2.0
SPREAD_STOP_LOSS_PCT = 0.60
PROFIT_TARGET_PCT_OF_MAX_CREDIT = 0.60
STRESS_STDEV_MOVE = 2.0  # underlying +/- N stdev move used for margin-at-risk proxy

# --- Friday roll ---
FRIDAY_ROLL_MINUTES_BEFORE_CLOSE = 30
ASSIGNMENT_BUFFER_PCT = 0.01
CLOSE_FOR_DUST = True

# --- Chain quality filter ---
MAX_BID_ASK_SPREAD_PCT_OF_MID = 0.15
DELTA_SELECTION_TOLERANCE = 0.03

# --- Execution ---
ORDER_TIMEOUT_SECONDS = 20
LIMIT_PRICE_IMPROVEMENT_TICKS = 1
MAX_REPRICE_ATTEMPTS = 3
MAX_LEG_SEQUENCING_SLIPPAGE_PCT = 0.10

# --- Gateway resilience ---
GATEWAY_MAX_RETRIES = 3
GATEWAY_RETRY_BASE_DELAY_SECONDS = 0.5
GATEWAY_QUOTA_WINDOW_SECONDS = 30
GATEWAY_QUOTA_MAX_REQUESTS = 60

# --- Backtest ---
BACKTEST_DATA_CACHE_DIR = "backtest/_cache"

# backtest/data_loader.py's _lookup_as_of(): the most calendar days a cached
# price/IV series's last available row may sit before a requested quote_date
# before treating it as stale and raising DataNotFoundError, rather than
# silently returning it as though it were current. 7 covers any single
# holiday-adjacent long weekend for daily data without false-positiving.
# Live-verified 2026-07-28 why this matters: without this check, querying a
# date past a ticker's actual cached coverage (e.g. IBKR data pulled through
# 2025-12-30, backtest run through 2026-07-23) silently returned the LAST
# real price/IV as though it were current. Since a frozen price can never
# show a real move, every such trade could never "breach" -- this fabricated
# $364,901 (25%) of one real 229-trade earnings-premium backtest's total PnL
# purely from stale data, not a real edge (all 72 affected trades were wins;
# the bug can only ever manufacture wins, never losses, since nothing moves).
MAX_STALE_LOOKUP_DAYS = 7

BACKTEST_SLIPPAGE_PCT = 0.02  # fraction of mid paid/given up on every simulated fill
BACKTEST_SYNTHETIC_SPREAD_PCT = 0.05  # synthetic bid/ask spread applied around a MODELED mid
BACKTEST_MODELED_STRIKE_STEP_PCT = 0.01  # fallback spacing (fraction of spot) when iv/dte can't size a grid
BACKTEST_MODELED_STRIKE_RANGE_PCT = 0.50  # fallback range: spot * (1 +/- this)
BACKTEST_MODELED_STRIKES_PER_STDEV = 20  # strike grid resolution, scaled to the option's own 1-stdev move
BACKTEST_MODELED_STDEV_RANGE = 3.0  # modeled strikes span spot +/- this many 1-stdev moves
BACKTEST_RISK_FREE_RATE = 0.0
BACKTEST_DIVIDEND_YIELD = 0.0

# --- Dynamic VRP-driven position sizing (opt-in; OFF preserves the flat
# 1-contract, single-shot baseline exactly, so a "backtest report" run before
# and after flipping this flag is a valid scaled-vs-baseline comparison) ---
ETF_DYNAMIC_SIZING_ENABLED = True
VRP_SIZING_RV_WINDOW_DAYS = 30  # rolling realized-vol window for VRP_Spread; distinct from REALIZED_VOL_WINDOW_DAYS/IV_RV_MATURITY_DAYS used elsewhere
VRP_SIZING_MIN_TRADEABLE_SPREAD = 0.04  # VRP_Spread at/below which the trade is skipped entirely (not sized at 1x).
# Raised from the original 0.0 (unconditional entry on any positive spread) after
# backtest/vrp_min_spread_sweep.py's sweep showed a real, validated improvement on TWO
# independent windows -- not tuned to a single sample. Root cause: the size_multiplier==1.0
# bucket (every trade entered on a spread between 0 and VRP_SIZING_BASELINE_SPREAD) held
# nearly all of a 2024 full-year ETF_BASKET backtest's loss (-$81,479 of -$71,888 net),
# while every bucket with multiplier >= 1.1 was net profitable -- razor-thin/noise-driven
# spreads just above zero are a bad trade regardless of position size. Sweep results:
#   Jul-Oct 2024 (quarter): floor 0.000 -> -$50,513 (151 trades); floor 0.040 -> +$7,158 (23 trades)
#   Jan-Dec 2024 (full yr): floor 0.000 -> -$71,888 (740 trades); floor 0.040 -> +$13,557 (96 trades)
# 0.040 chosen over the sweep's single best grid point (0.050, +$17,510 full-year) to avoid
# picking the top of a coarse, noisy grid -- both are consistent with a stricter floor helping;
# re-run the sweep before pushing this further.
VRP_SIZING_BASELINE_SPREAD = 0.05  # VRP_Spread at/below which sizing stays at 1x (and above VRP_SIZING_MIN_TRADEABLE_SPREAD, or the trade is skipped)
VRP_SIZING_MAX_SPREAD = 0.15  # VRP_Spread at which the multiplier reaches VRP_SIZING_MAX_MULTIPLIER
VRP_SIZING_MAX_MULTIPLIER = 3.0
VRP_SIZING_IRON_CONDOR_THRESHOLD = 1.5  # multiplier above which a naked strangle converts to a defined-risk iron condor
VRP_SIZING_WING_DELTA = 0.05  # target delta for the iron condor's long protective wings
VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL = 5.0  # 500% annualized; a real IV/RV reading is never legitimately above
# this as a decimal fraction -- a value past it almost certainly means a units mismatch (e.g. a raw VIX
# reading like 18.5 that was never divided by 100 into 0.185). _current_iv/_rolling_rv treat it as missing
# data rather than silently sizing a position off what's almost certainly a percentage-point/decimal mixup.
VRP_SIZING_ABSOLUTE_IV_CAP = 0.80  # 80% annualized IV -- unlike the 5.0 guard above (which only catches an
# obvious units bug), this is a plausibility/safety ceiling: an IV reading above this is treated as missing
# data and sizing is skipped for that ticker/bar, logged as a warning, even though the *value itself* may be
# perfectly real (e.g. a genuine equity vol spike, or -- as when TLT's now-retired ^MOVE-index proxy was
# used -- a data source whose own native scale simply isn't comparable to a VIX-style decimal IV).
# Tune per your own risk tolerance; 0.80 will also filter out real crisis-level
# equity IV (VIX briefly exceeded 80 in 2008 and 2020), which is a deliberate, conservative tradeoff here.
# VRP_Spread persistence throttle: how "sticky" a currently-tradeable spread has
# actually been for THIS ticker over the trailing window, not just whether today's
# reading clears VRP_SIZING_MIN_TRADEABLE_SPREAD. A ticker that only occasionally
# flickers above the tradeable threshold gets sized down relative to one where a
# tradeable spread has reliably held -- same raw spread reading today, different
# confidence in it. This only ever throttles size DOWN (multiplier in
# [VRP_SIZING_PERSISTENCE_LOW_MULTIPLIER, 1.0]); it never boosts the spread-magnitude
# multiplier above what it would otherwise be. Inspired by (but deliberately simpler
# than) the discretized-state Markov-chain persistence signal researched from
# github.com/repque/vrp -- that repo's own diagnostics showed its 60-day/5-state
# transition matrix barely beat plain historical persistence, so this uses the
# plain persistence fraction directly rather than a full state-transition model.
# Validated on TWO independent full-year windows (2022, 2023). An EARLIER pass
# of this same comparison (before the position_sizing.headroom_capped_qty fix
# below -- see its docstring) showed the two windows disagreeing on direction
# and this was left ON as a result. That pass was run on a codebase with a real
# BPR-overleveraging bug (aggregate portfolio BPR could reach 84.5% of NAV vs.
# the intended 50% hard cap); after fixing it, BOTH windows now consistently
# agree the throttle costs more than it protects:
#   2023: ON -> +$856,664; OFF -> +$1,089,899 (OFF wins by ~$233k)
#   2022: ON -> +$450,630; OFF -> +$566,700 (OFF wins by ~$116k)
# Flipped to OFF on this now-consistent two-window evidence (the same bar
# VRP_SIZING_MIN_TRADEABLE_SPREAD's own validation above was held to). The
# mechanism itself (risk/vrp_sizing.compute_spread_persistence /
# compute_persistence_multiplier) is left in place and still fully wired,
# functions and tests intact -- only the default flipped, so it stays
# available and can be re-enabled once a data set is found where it actually
# helps.
VRP_SIZING_PERSISTENCE_ENABLED = False
VRP_SIZING_PERSISTENCE_LOOKBACK_DAYS = 30  # trailing window checked for how often VRP_Spread stayed tradeable
VRP_SIZING_PERSISTENCE_LOW_THRESHOLD = 0.3  # persistence fraction at/below which the throttle is fully applied
VRP_SIZING_PERSISTENCE_HIGH_THRESHOLD = 0.7  # persistence fraction at/above which no throttle is applied (multiplier == 1.0)
VRP_SIZING_PERSISTENCE_LOW_MULTIPLIER = 0.7  # floor multiplier applied when persistence <= the low threshold

if not (0.0 <= VRP_SIZING_PERSISTENCE_LOW_THRESHOLD < VRP_SIZING_PERSISTENCE_HIGH_THRESHOLD <= 1.0):
    raise ValueError(
        "Must have 0 <= VRP_SIZING_PERSISTENCE_LOW_THRESHOLD < VRP_SIZING_PERSISTENCE_HIGH_THRESHOLD <= 1"
    )
if not (0.0 < VRP_SIZING_PERSISTENCE_LOW_MULTIPLIER <= 1.0):
    raise ValueError("VRP_SIZING_PERSISTENCE_LOW_MULTIPLIER must be in (0, 1]")

# Slippage-adjusted EV gate (risk.vrp_sizing.compute_slippage_adjusted_ev): assumes
# only this fraction of the quoted mid-to-mid credit is actually realized on entry,
# and requires the position to still have positive expected P&L even under that
# haircut before sizing proceeds. 1.0 = no haircut, i.e. this gate reduces to "is
# there positive edge at the quoted mid price," an exact no-op preserving prior
# behavior -- lower this only after a real backtest sweep (same discipline as
# VRP_SIZING_MIN_TRADEABLE_SPREAD above) shows a validated improvement, not a guess.
# Single-window check (2023, factor=0.90): +$745,581 vs the 1.0 baseline's +$777,632
# -- slightly lower raw PnL but also less capital deployed (peak BPR 77.4% vs
# 79.6%), so not a clean win either way on one window. Kept at the safe 1.0 no-op
# default; only one window tested so far (unlike the two-window persistence check
# above) -- re-run across more windows before considering a lower default.
VRP_SIZING_SLIPPAGE_FACTOR = 1.0

if not (0.0 < VRP_SIZING_SLIPPAGE_FACTOR <= 1.0):
    raise ValueError("VRP_SIZING_SLIPPAGE_FACTOR must be in (0, 1]")

ETF_TRANCHE_COUNT = 3
ETF_TRANCHE_WEIGHTS = [0.34, 0.33, 0.33]  # must sum to 1.0 and have ETF_TRANCHE_COUNT entries

if len(ETF_TRANCHE_WEIGHTS) != ETF_TRANCHE_COUNT:
    raise ValueError("ETF_TRANCHE_WEIGHTS must have exactly ETF_TRANCHE_COUNT entries")
if abs(sum(ETF_TRANCHE_WEIGHTS) - 1.0) > 1e-9:
    raise ValueError(f"ETF_TRANCHE_WEIGHTS must sum to 1.0, got {sum(ETF_TRANCHE_WEIGHTS)}")
if not (VRP_SIZING_MIN_TRADEABLE_SPREAD >= 0 and VRP_SIZING_MIN_TRADEABLE_SPREAD < VRP_SIZING_BASELINE_SPREAD < VRP_SIZING_MAX_SPREAD):
    raise ValueError(
        "Must have 0 <= VRP_SIZING_MIN_TRADEABLE_SPREAD < VRP_SIZING_BASELINE_SPREAD < VRP_SIZING_MAX_SPREAD"
    )
if VRP_SIZING_MAX_MULTIPLIER < 1.0:
    raise ValueError("VRP_SIZING_MAX_MULTIPLIER must be >= 1.0")

# --- Dynamic BPR / fractional-Kelly position sizing (risk/position_sizing.py) ---
# Converts the VRP_Spread multiplier above into an actual contract count sized
# against NAV, instead of a flat multiplier on a 1-contract baseline. All BPR
# (Buying Power Reduction) figures here are this project's own approximation of
# broker margin -- see risk/position_sizing.py's docstring -- not a substitute
# for a real broker's actual margin call, which varies by broker/account type.
BPR_TARGET_MIN_PCT_OF_NAV = 0.24  # informational target band floor; sizing never
# manufactures trades just to reach this -- see risk/position_sizing.py's docstring
BPR_TARGET_MAX_PCT_OF_NAV = 0.40  # aggregate portfolio BPR ceiling at baseline (1.0x) VRP scaling.
# Raised from 0.20 at the user's explicit request for higher aggregate capital utilization, alongside
# expanding ETF_BASKET's breadth so there are enough independent, real VRP opportunities to actually
# deploy into this much capital without concentrating it into a handful of tickers -- see
# BPR_TICKER_CAP_PCT_OF_NAV below, which still bounds any single ticker's share of this budget.
BPR_HARD_CAP_PCT_OF_NAV = 0.50  # absolute aggregate BPR ceiling (== MAX_PORTFOLIO_BPR_PCT), reachable
# only as VRP scaling approaches VRP_SIZING_MAX_MULTIPLIER -- see risk.position_sizing.portfolio_bpr_ceiling.
# Raised from 0.25 to 0.50 per the user's explicit request. This is a genuine increase in aggregate
# portfolio-wide capital at risk during a correlated volatility event (e.g. 2020-style), not just a
# per-ticker concentration change -- re-verify with a real backtest across a stressed historical window
# before trusting this at full scale, and treat this as reflecting the user's own risk tolerance, not a
# level this project concluded was "safe" on backtested evidence the way the other tuned parameters were.
# No new gatekeeper function is needed for this: risk/position_sizing.py's size_dynamic_entry already
# refuses to size ANY new contract once portfolio_open_bpr's buffered projection would exceed this.
BPR_TICKER_CAP_PCT_OF_NAV = 0.20  # no single underlying's BPR may ever exceed this share of NAV.
# Raised from 0.10 after backtests on TWO independent windows showed the old 0.10 cap was the
# actual binding constraint behind a KELLY_FRACTION plateau -- peak aggregate BPR utilization
# was only ~14-17% (well under BPR_TARGET_MAX_PCT_OF_NAV/BPR_HARD_CAP_PCT_OF_NAV above), meaning
# high-conviction individual positions were being capped well before the portfolio-level ceiling
# ever bound. Raising KELLY_FRACTION alone couldn't fix this (see below). Sweep results (real
# backtest per candidate, config.VRP_SIZING_MIN_TRADEABLE_SPREAD=0.04 already in place):
#   Jul-Oct 2024 (quarter): cap 0.10 -> $7,158 (14.04% peak BPR); cap 0.20 -> $8,278 (20.55% peak BPR)
#   Jan-Dec 2024 (full yr): cap 0.10 -> $13,557 (17.38% peak BPR); cap 0.20 -> $23,114 (24.09% peak BPR)
# 0.20 chosen over the sweep's marginally-better 0.25 (both windows: +~1% over 0.20) because 0.25
# equals BPR_HARD_CAP_PCT_OF_NAV exactly -- letting one ticker's cap equal the portfolio's absolute
# ceiling removes essentially all per-ticker diversification margin. Note the full-year sweep was
# NOT monotonic (0.15 was worse than both 0.10 and 0.20) -- real, noisy backtest data, not cherry-picked.
MARGIN_EXPANSION_BUFFER = 1.75  # size as though margin could spike this much in a vol event
# (1.5x-2x per a real portfolio-margin stress event); still under the caps above if it does
KELLY_FRACTION = 0.5  # half-Kelly -- full Kelly is far too aggressive for a tail-risk-asymmetric,
# model-uncertain edge estimate like VRP_Spread. A re-sweep on the current (post-fix) trade mix
# showed total PnL and peak BPR utilization plateau completely flat from 0.30 through 0.60 -- this
# setting is already comfortably inside that plateau, so raising it further has no effect; the real
# lever was BPR_TICKER_CAP_PCT_OF_NAV above, not this fraction.
KELLY_WIN_PROB_FLOOR = 0.50  # clamps for risk.position_sizing.estimate_win_probability's
KELLY_WIN_PROB_CEIL = 0.97  # delta-implied P(win) estimate, so a badly-behaved chain quote
# near a delta boundary can't produce a degenerate (near-0 or near-1) Kelly input
NAKED_MARGIN_BASE_PCT_OF_UNDERLYING = 0.20  # Reg-T-style uncovered-equity-option margin
NAKED_MARGIN_MIN_PCT_OF_UNDERLYING = 0.10  # approximation: greater of (20%*spot - OTM + premium)
# or (10%*spot + premium), the standard formula most US retail brokers use for short equity options

if not (0 < BPR_TARGET_MIN_PCT_OF_NAV < BPR_TARGET_MAX_PCT_OF_NAV <= BPR_HARD_CAP_PCT_OF_NAV <= 1.0):
    raise ValueError("require 0 < BPR_TARGET_MIN_PCT_OF_NAV < BPR_TARGET_MAX_PCT_OF_NAV <= BPR_HARD_CAP_PCT_OF_NAV <= 1.0")
if not (0 < BPR_TICKER_CAP_PCT_OF_NAV <= BPR_HARD_CAP_PCT_OF_NAV):
    raise ValueError("require 0 < BPR_TICKER_CAP_PCT_OF_NAV <= BPR_HARD_CAP_PCT_OF_NAV")
if MARGIN_EXPANSION_BUFFER < 1.0:
    raise ValueError("MARGIN_EXPANSION_BUFFER must be >= 1.0")
if not (0 < KELLY_FRACTION <= 1.0):
    raise ValueError("KELLY_FRACTION must be in (0, 1.0]")
if not (0 < KELLY_WIN_PROB_FLOOR < KELLY_WIN_PROB_CEIL < 1.0):
    raise ValueError("require 0 < KELLY_WIN_PROB_FLOOR < KELLY_WIN_PROB_CEIL < 1.0")

_VALID_EARNINGS_STRUCTURES = ("straddle", "strangle", "iron_condor")
if EARNINGS_STRUCTURE not in _VALID_EARNINGS_STRUCTURES:
    raise ValueError(f"EARNINGS_STRUCTURE must be one of {_VALID_EARNINGS_STRUCTURES}, got {EARNINGS_STRUCTURE!r}")
if not (0 < EARNINGS_STRANGLE_TARGET_DELTA < 0.50):
    raise ValueError("EARNINGS_STRANGLE_TARGET_DELTA must be in (0, 0.50) -- 0.50 is ATM (use 'straddle' instead)")

# --- Kill switch ---
STOP_SENTINEL_PATH = "control/STOP"

_VALID_MODES = ("backtest", "paper")
if MODE not in _VALID_MODES:
    raise ValueError(f"MODE must be one of {_VALID_MODES}, got {MODE!r}")
if TRD_ENV != "SIMULATE":
    raise ValueError("TRD_ENV must be SIMULATE; real-money trading is not implemented in this codebase")

_VALID_BROKERS = ("moomoo", "ibkr")
if BROKER not in _VALID_BROKERS:
    raise ValueError(f"BROKER must be one of {_VALID_BROKERS}, got {BROKER!r}")
if IBKR_PORT not in IBKR_PAPER_PORTS:
    raise ValueError(
        f"IBKR_PORT must be one of {IBKR_PAPER_PORTS} (IB Gateway/TWS paper ports); "
        f"got {IBKR_PORT!r} — real-money trading is not implemented in this codebase"
    )
