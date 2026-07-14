"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

All strategy, risk, and gateway parameters live here. There is exactly one runtime
mode switch (MODE) and it only ever takes the values "backtest" or "paper" — there
is no "live" value, no --live flag, and no code path anywhere in this project that
constructs a Moomoo trade context with TrdEnv.REAL. See gateway/moomoo_client.py.
"""

MODE = "backtest"  # "backtest" | "paper" — validated at CLI startup, nothing else is valid
TRD_ENV = "SIMULATE"  # Moomoo paper-trading environment; hardcoded, never overridden to REAL

MOOMOO_HOST = "127.0.0.1"
MOOMOO_PORT = 11111

# --- ETF Premium Strategy ---
ETF_BASKET = [
    "SPY",  # S&P 500 Index (Broad Market Equity)
    "IWM",  # Russell 2000 (Small Cap Equity - Excellent Volatility Premium)
    "QQQ",  # Nasdaq 100 (Tech Heavy - High Premium Volatility)
    "TLT",  # 20+ Year Treasury Bonds (Fixed Income Volatility)
    "GLD",  # Gold Shares (Precious Metals / Alternative Asset)
    "EEM",  # Emerging Markets ETF (Geopolitical Risk Premium)
    "XLE",  # Energy Select Sector (High Skew Commodities Play)
    "XLK",  # Technology Select Sector
    "XLF",  # Financial Select Sector
    "FXE"   # Euro Trust (Currency Volatility)
] # user must populate; no default list is prescribed as a recommendation
ETF_TARGET_DELTA = 0.20
ETF_TARGET_DTE = 7
ETF_DTE_TOLERANCE_DAYS = 2
ETF_ROTATION_WEEKS = 4
ETF_DELTA_HEDGE = False
ETF_HEDGE_ENABLED = False
ETF_HEDGE_DTE = 90
ETF_MIN_OPEN_INTEREST = 100
ETF_MIN_VOLUME = 10

# --- VRP screen ---
MAX_IV_PERCENTILE = 80
IV_RV_LOOKBACK_DAYS = 252
IV_RV_MATURITY_DAYS = 30
REALIZED_VOL_WINDOW_DAYS = 20

# --- Earnings Premium Strategy ---
EARNINGS_STRUCTURE = "straddle"  # "straddle" | "strangle"
EARNINGS_ENTRY_MINUTES_BEFORE_CLOSE = 15
EARNINGS_CRUSH_WAIT_THRESHOLD = 1.1
EARNINGS_BREACH_MULTIPLIER = 1.0
EARNINGS_IV_CRUSH_EXIT_PCT = 0.10
EARNINGS_MAX_HOLD_MINUTES = 90
EARNINGS_MAX_NAMES_PER_NIGHT = 10
EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT = 0.20
EARNINGS_MIN_OPEN_INTEREST = 50
EARNINGS_MIN_VOLUME = 5

# --- Risk / bankroll ---
MAX_RISK_PER_TRADE_PCT = 0.03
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
ETF_DYNAMIC_SIZING_ENABLED = False
VRP_SIZING_RV_WINDOW_DAYS = 30  # rolling realized-vol window for VRP_Spread; distinct from REALIZED_VOL_WINDOW_DAYS/IV_RV_MATURITY_DAYS used elsewhere
VRP_SIZING_BASELINE_SPREAD = 0.05  # VRP_Spread at/below which sizing stays at 1x (and above 0, or the trade is skipped)
VRP_SIZING_MAX_SPREAD = 0.15  # VRP_Spread at which the multiplier reaches VRP_SIZING_MAX_MULTIPLIER
VRP_SIZING_MAX_MULTIPLIER = 3.0
VRP_SIZING_IRON_CONDOR_THRESHOLD = 1.5  # multiplier above which a naked strangle converts to a defined-risk iron condor
VRP_SIZING_WING_DELTA = 0.05  # target delta for the iron condor's long protective wings
VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL = 5.0  # 500% annualized; a real IV/RV reading is never legitimately above
# this as a decimal fraction -- a value past it almost certainly means a units mismatch (e.g. a raw VIX
# reading like 18.5 that was never divided by 100 into 0.185). _current_iv/_rolling_rv treat it as missing
# data rather than silently sizing a position off what's almost certainly a percentage-point/decimal mixup.
ETF_TRANCHE_COUNT = 3
ETF_TRANCHE_WEIGHTS = [0.34, 0.33, 0.33]  # must sum to 1.0 and have ETF_TRANCHE_COUNT entries

if len(ETF_TRANCHE_WEIGHTS) != ETF_TRANCHE_COUNT:
    raise ValueError("ETF_TRANCHE_WEIGHTS must have exactly ETF_TRANCHE_COUNT entries")
if abs(sum(ETF_TRANCHE_WEIGHTS) - 1.0) > 1e-9:
    raise ValueError(f"ETF_TRANCHE_WEIGHTS must sum to 1.0, got {sum(ETF_TRANCHE_WEIGHTS)}")
if not (0 < VRP_SIZING_BASELINE_SPREAD < VRP_SIZING_MAX_SPREAD):
    raise ValueError("VRP_SIZING_BASELINE_SPREAD must be > 0 and < VRP_SIZING_MAX_SPREAD")
if VRP_SIZING_MAX_MULTIPLIER < 1.0:
    raise ValueError("VRP_SIZING_MAX_MULTIPLIER must be >= 1.0")

# --- Kill switch ---
STOP_SENTINEL_PATH = "control/STOP"

_VALID_MODES = ("backtest", "paper")
if MODE not in _VALID_MODES:
    raise ValueError(f"MODE must be one of {_VALID_MODES}, got {MODE!r}")
if TRD_ENV != "SIMULATE":
    raise ValueError("TRD_ENV must be SIMULATE; real-money trading is not implemented in this codebase")
