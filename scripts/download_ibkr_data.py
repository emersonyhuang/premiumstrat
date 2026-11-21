#!/usr/bin/env python
"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Standalone historical data downloader for Interactive Brokers, using ib_async
(see setup step 0 below for why, if you came here expecting ib_insync).
Pulls daily OHLCV *and* IB's own precomputed 30-day composite Implied Volatility
line for each ticker in TICKERS, merges them on date, and writes one CSV per
ticker to OUTPUT_DIR.

SPX/NDX (see INDEX_UNDERLYINGS below) are fetched as index contracts, not
stocks -- they track the same underlying level as SPY/QQQ, but trading SPX/XSP
or NDX/XND *options* against that same VRP signal gets Section 1256 60/40 tax
treatment and Cboe's cash-settled-index margin relief that SPY/QQQ options
don't. Pass --tickers SPX (or NDX) to pull one; nothing here changes the
strategy/execution side automatically -- see this script's own comment above
INDEX_UNDERLYINGS for what's unverified about the index side specifically.

This script is the actual network-facing half of the pipeline: it's the only
thing that talks to IBKR. `alpha_bot_engine.py download-data` is the other
half -- a pure file-reshaping step (backtest.data_loader.ingest_ibkr_output)
that reads this script's output CSVs and splits them into the
backtest/_cache/{prices,iv}/{ticker}.csv format HistoricalDataSource reads.
Run this script first, then that command, before backtesting.

I have no live IB Gateway/TWS connection available to test this against, so
treat it as a solid first draft, not verified end-to-end -- run it against a
single ticker and a short date range first (see --tickers and --start/--end)
before trusting it for the full universe/window.

------------------------------------------------------------------------------
Setup
------------------------------------------------------------------------------
0. IMPORTANT -- ib_insync vs ib_async: ib_insync (the package this script was
   originally requested against) is unmaintained -- its author archived the
   GitHub repo, and the last PyPI release (0.9.86) fails to import at all on
   Python 3.10+ (a RuntimeError from its eventkit dependency calling asyncio's
   now-stricter get_event_loop(), not a missing-package error -- verified
   directly against Python 3.14 while writing this script). `ib_async` is the
   actively maintained, drop-in-compatible community fork (same class/method
   names and signatures -- IB, Stock, util.df, reqHistoricalData, etc.) and is
   what this script actually imports, below, falling back to ib_insync only if
   that's what's installed and it happens to import cleanly on your Python
   version. If you're on Python < 3.10, plain ib_insync may still work fine.
1. pip install ib_async pandas   (or: pip install ib_insync pandas, if you're
   deliberately staying on the original package and your Python version supports it)
2. Start IB Gateway or TWS and enable API connections:
     - TWS: File -> Global Configuration -> API -> Settings -> "Enable ActiveX
       and Socket Clients" checked, "Read-Only API" checked (this script never
       places an order, so read-only is the safer setting to leave on).
     - Confirm the socket port matches what you pass via --port:
         IB Gateway, live account   : 4001
         IB Gateway, paper account  : 4002
         TWS, live account          : 7496
         TWS, paper account         : 7497
     - Add 127.0.0.1 to the API's "Trusted IPs" if connecting from the same
       machine (usually the default).
3. Confirm your account has active market data subscriptions for the relevant
   exchanges (NYSE/AMEX/NASDAQ for the ETFs themselves; OPTION_IMPLIED_VOLATILITY
   is IB's own derived line computed from the underlying's options, so it also
   depends on your options/OPRA permissions being active for that symbol) --
   if a ticker silently returns zero IV rows, check permissions before assuming
   this script is broken.

------------------------------------------------------------------------------
Usage
------------------------------------------------------------------------------
    python scripts/download_ibkr_data.py
    python scripts/download_ibkr_data.py --tickers SPY --start 2024-01-01 --end 2024-03-01
    python scripts/download_ibkr_data.py --port 7497 --client-id 17
    python scripts/download_ibkr_data.py --tickers SPX --start 2024-01-01 --end 2024-03-01
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger("download_ibkr_data")

# See setup note 0 above: ib_async first (actively maintained, verified to
# import cleanly on modern Python), ib_insync as a fallback for anyone
# deliberately on the original package. Both expose the same IB/Stock/util
# names with the same signatures, so nothing else in this file branches on
# which one actually loaded.
try:
    from ib_async import IB, Index, Stock, util
except Exception:  # ib_async not installed, or (more likely) only ib_insync is,
    try:            # broken as it is on Python 3.10+ (see setup note 0) --
        from ib_insync import IB, Index, Stock, util  # noqa: F401 -- re-exported for the functions below
    except Exception as exc:
        raise ImportError(
            "Neither ib_async nor ib_insync could be imported. Run `pip install ib_async` "
            "(recommended) or `pip install ib_insync` -- see this file's module docstring, "
            "setup step 0, for why ib_insync alone may fail to import on modern Python."
        ) from exc

TICKERS = ["SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "USO", "EEM", "EFA", "XLF", "GDX"]
START_DATE = date(2021, 1, 1)
END_DATE = date(2025, 12, 31)

# Cash-settled index underlyings (SPX tracks/settles the same S&P 500 level as
# SPY; NDX tracks/settles the same Nasdaq-100 level as QQQ) -- fetched as an
# ib_async/ib_insync Index contract, not Stock. The VRP/IV signal computed
# from here is the same either way; the reason to prefer these over SPY/QQQ
# is downstream, at the options level -- SPX/XSP get Section 1256 60/40 tax
# treatment and Cboe's cash-settled-index margin relief that SPY/QQQ options
# don't (see the chat this was scoped in). A ticker in this map is requested
# as Index(ticker, exchange, currency) here; everything else stays Stock(...).
# SPX's exchange (CBOE) is well-documented; NDX's is my best-supported guess
# (also CBOE, where NDX-linked options list) -- I have no live IB connection
# to confirm either against a real account. If NDX's contract fails to
# qualify, try "NASDAQ" here instead and see which one IB actually accepts.
INDEX_UNDERLYINGS: dict[str, tuple[str, str]] = {
    "SPX": ("CBOE", "USD"),
    "NDX": ("CBOE", "USD"),
}
OUTPUT_DIR = Path("output")

# IB Gateway (4001 live / 4002 paper) or TWS (7496 live / 7497 paper) -- see
# the setup notes above. Defaults to the PAPER Gateway port -- this script is
# read-only (readonly=True below) so a live-port connection couldn't place an
# order even if pointed at one, but nothing in this project should default to
# a live port regardless; override with --port if you're intentionally on TWS.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 4002
DEFAULT_CLIENT_ID = 42  # must be unique among any other simultaneously-connected API clients

# Daily bars are requested one calendar year at a time (see _year_chunks)
# rather than as one multi-year request. This is deliberately conservative:
# IB's exact duration cap per request varies by whatToShow/bar size and has
# drifted across API versions, and OPTION_IMPLIED_VOLATILITY in particular
# tends to have tighter duration limits than TRADES -- chunking by year
# sidesteps needing to know the exact current cap, at the cost of more
# (smaller, paced) requests.
PACING_DELAY_SECONDS = 2.0  # gap between consecutive historical data requests
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 10.0  # doubled on each retry


def _year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Splits [start, end] into <=1-calendar-year chunks (366 days on a leap
    year -- see _duration_str for how that's kept IB-request-legal), each
    ending on the earlier of a calendar-year boundary or `end` -- e.g.
    2021-01-01..2025-12-31 becomes [(2021-01-01, 2021-12-31), (2022-01-01,
    2022-12-31), ..., (2025-01-01, 2025-12-31)]."""
    chunks = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(date(chunk_start.year, 12, 31), end)
        chunks.append((chunk_start, chunk_end))
        chunk_start = date(chunk_end.year + 1, 1, 1)
    return chunks


def connect_ib(host: str, port: int, client_id: int):
    """Connects to IB Gateway/TWS. Raises ConnectionRefusedError if Gateway/TWS
    isn't running or the API isn't enabled."""
    ib = IB()
    logger.info("Connecting to IBKR at %s:%s (clientId=%s)...", host, port, client_id)
    # readonly=True: this script only ever reads historical bars, and never has
    # a legitimate reason to place/modify/cancel an order -- enforcing that at
    # the connection level (in addition to the "Read-Only API" TWS/Gateway
    # setting from setup step 2) means a bug here can't accidentally submit one.
    ib.connect(host, port, clientId=client_id, timeout=15, readonly=True)
    logger.info("Connected. Server version: %s", ib.client.serverVersion())
    return ib


def _request_historical_chunk(ib, contract, end_dt: datetime, duration_str: str, what_to_show: str, bar_size: str = "1 day"):
    """
    One reqHistoricalData call with retry/backoff on empty results (a common
    symptom of a transient pacing violation -- IB error 162/420-class errors
    surface via ib.errorEvent, logged but not raised, since the synchronous
    call already returns an empty list on failure rather than throwing).
    Uses ib.sleep(), never time.sleep(), so the event loop that ib_async/
    ib_insync needs to actually receive the response keeps running.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_dt,
            durationStr=duration_str,
            barSizeSetting=bar_size,
            whatToShow=what_to_show,
            useRTH=True,
            formatDate=1,
        )
        if bars:
            return util.df(bars)

        if attempt < MAX_RETRIES:
            backoff = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "Empty result for %s %s ending %s (attempt %d/%d) -- possible pacing violation "
                "or no data for this window; retrying in %.0fs",
                contract.symbol, what_to_show, end_dt.date(), attempt, MAX_RETRIES, backoff,
            )
            ib.sleep(backoff)
        else:
            logger.warning(
                "No data for %s %s ending %s after %d attempts -- giving up on this chunk",
                contract.symbol, what_to_show, end_dt.date(), MAX_RETRIES,
            )

    return pd.DataFrame()


def _duration_str(chunk_start: date, chunk_end: date) -> str:
    """
    IB rejects any duration expressed in 'D' (day) units beyond 365 -- "Error
    validating request...Historical data requests for durations longer than
    365 days must be made in years." A full leap-year chunk (e.g. all of
    2024, 366 days) trips this even though _year_chunks never produces a
    chunk spanning more than one calendar year. Use '1 Y' for that one case;
    every other chunk (a non-leap full year, or any partial/custom window,
    which is always <=365 days by construction) stays in 'D' units so a
    short test window (e.g. --start/--end spanning a few weeks) doesn't
    overshoot into whole extra years of unwanted data.
    """
    days = (chunk_end - chunk_start).days + 1
    return "1 Y" if days > 365 else f"{days} D"


def fetch_daily_series(ib, contract, start: date, end: date, what_to_show: str) -> pd.DataFrame:
    """
    Fetches daily bars for [start, end] in <=1-year chunks, pacing between
    every request (chunk AND retry) with ib.sleep(PACING_DELAY_SECONDS).
    Returns a DataFrame indexed by date, columns depend on what_to_show:
    TRADES -> open/high/low/close/volume; OPTION_IMPLIED_VOLATILITY -> the
    same OHLC-shaped columns, but each represents that day's IV range rather
    than a price (see merge_price_iv for how the Close column is used here).
    """
    frames = []
    for chunk_start, chunk_end in _year_chunks(start, end):
        end_dt = datetime.combine(chunk_end, datetime.min.time())
        duration_str = _duration_str(chunk_start, chunk_end)
        df = _request_historical_chunk(ib, contract, end_dt, duration_str, what_to_show)
        if not df.empty:
            frames.append(df)
        ib.sleep(PACING_DELAY_SECONDS)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.drop_duplicates(subset="date").sort_values("date").set_index("date")
    return combined


def merge_price_iv(price_df: pd.DataFrame, iv_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges TRADES bars (OHLCV) with OPTION_IMPLIED_VOLATILITY bars (IV) on
    date. Only the IV bar's Close is kept -- IB's IV bars are OHLC-shaped
    (representing the day's IV range), and Close-as-the-daily-reading is the
    convention this project uses for every volatility series. An inner join:
    a date missing from either side is dropped rather than forward-filled or
    fabricated -- a gap here means IB didn't have a real reading, not that the
    market was flat.
    """
    if price_df.empty or iv_df.empty:
        return pd.DataFrame()

    merged = price_df[["open", "high", "low", "close", "volume"]].join(
        iv_df[["close"]].rename(columns={"close": "iv"}), how="inner"
    )
    merged.columns = ["Open", "High", "Low", "Close", "Volume", "IV"]
    merged.index.name = "Date"
    return merged


def download_ticker(ib, ticker: str, start: date, end: date, output_dir: Path) -> bool:
    """Downloads, merges, and writes one ticker's CSV. Returns True on success,
    False on failure (logged, never raised -- one bad ticker shouldn't abort the batch)."""
    logger.info("=== %s: qualifying contract ===", ticker)
    if ticker in INDEX_UNDERLYINGS:
        exchange, currency = INDEX_UNDERLYINGS[ticker]
        contract = Index(ticker, exchange, currency)
    else:
        contract = Stock(ticker, "SMART", "USD")
    qualified = ib.qualifyContracts(contract)
    if not qualified:
        logger.error("%s: could not qualify contract -- skipping (check the symbol is correct/tradeable)", ticker)
        return False

    logger.info("%s: fetching TRADES (OHLCV) bars, %s to %s...", ticker, start, end)
    price_df = fetch_daily_series(ib, contract, start, end, "TRADES")
    if price_df.empty:
        logger.error("%s: no price data returned at all -- skipping", ticker)
        return False
    logger.info("%s: got %d price rows", ticker, len(price_df))

    logger.info("%s: fetching OPTION_IMPLIED_VOLATILITY bars, %s to %s...", ticker, start, end)
    iv_df = fetch_daily_series(ib, contract, start, end, "OPTION_IMPLIED_VOLATILITY")
    if iv_df.empty:
        logger.error(
            "%s: no IV data returned -- check that options/OPRA market data permissions "
            "are active for this symbol on your account; skipping", ticker,
        )
        return False
    logger.info("%s: got %d IV rows", ticker, len(iv_df))

    merged = merge_price_iv(price_df, iv_df)
    if merged.empty:
        logger.error("%s: price and IV date ranges didn't overlap at all -- skipping", ticker)
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{ticker}_daily_data_2021_2025.csv"
    merged.to_csv(out_path)
    logger.info("%s: wrote %d merged rows -> %s", ticker, len(merged), out_path)
    return True


def update_ticker_incremental(ib, ticker: str, output_dir: Path, as_of: date | None = None) -> bool:
    """
    Appends just the new bars since this ticker's existing output CSV's last
    date (or does a full download_ticker-equivalent fetch if no file exists
    yet) -- for keeping backtest/_cache/{prices,iv} current between full
    re-downloads, without re-fetching years of history every day. Used by
    `python alpha_bot_engine.py paper daemon` (see its README.md section) so
    the VRP screen's lookback window doesn't silently go stale while the
    daemon runs unattended for weeks. Returns True on success (including a
    no-op "already up to date" case), False on failure (logged, never raised).
    """
    as_of = as_of or date.today()
    out_path = output_dir / f"{ticker}_daily_data_2021_2025.csv"

    existing = pd.DataFrame()
    fetch_start = START_DATE
    if out_path.exists():
        existing = pd.read_csv(out_path, index_col="Date", parse_dates=True)
        if not existing.empty:
            fetch_start = (existing.index.max() + pd.Timedelta(days=1)).date()

    if fetch_start > as_of:
        logger.info("%s: already up to date through %s -- nothing to fetch", ticker, existing.index.max().date())
        return True

    logger.info("=== %s: incremental update, %s to %s ===", ticker, fetch_start, as_of)
    if ticker in INDEX_UNDERLYINGS:
        exchange, currency = INDEX_UNDERLYINGS[ticker]
        contract = Index(ticker, exchange, currency)
    else:
        contract = Stock(ticker, "SMART", "USD")
    qualified = ib.qualifyContracts(contract)
    if not qualified:
        logger.error("%s: could not qualify contract -- skipping", ticker)
        return False

    price_df = fetch_daily_series(ib, contract, fetch_start, as_of, "TRADES")
    iv_df = fetch_daily_series(ib, contract, fetch_start, as_of, "OPTION_IMPLIED_VOLATILITY")
    new_rows = merge_price_iv(price_df, iv_df)
    if new_rows.empty:
        logger.warning("%s: no new price+IV rows for %s..%s (holiday-only window, or a data gap)", ticker, fetch_start, as_of)
        return True  # not an error -- e.g. running again on the same day after a prior successful run

    combined = pd.concat([existing, new_rows])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path)
    logger.info("%s: added %d new row(s), %d total -> %s", ticker, len(new_rows), len(combined), out_path)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", default=TICKERS)
    parser.add_argument("--start", type=lambda s: date.fromisoformat(s), default=START_DATE)
    parser.add_argument("--end", type=lambda s: date.fromisoformat(s), default=END_DATE)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--incremental", action="store_true",
        help="Fetch only bars newer than each ticker's existing output CSV (or a full download_ticker "
             "if no file exists yet) instead of always re-fetching --start..--end. Used by "
             "`python alpha_bot_engine.py paper daemon` to keep the VRP screen's lookback window "
             "current without re-downloading years of history on every run.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ib = connect_ib(args.host, args.port, args.client_id)
    succeeded, failed = [], []
    try:
        for i, ticker in enumerate(args.tickers, start=1):
            logger.info("[%d/%d] %s", i, len(args.tickers), ticker)
            if args.incremental:
                ok = update_ticker_incremental(ib, ticker, args.output_dir)
            else:
                ok = download_ticker(ib, ticker, args.start, args.end, args.output_dir)
            (succeeded if ok else failed).append(ticker)
    finally:
        ib.disconnect()
        logger.info("Disconnected from IBKR.")

    logger.info("Done. %d succeeded: %s", len(succeeded), succeeded)
    if failed:
        logger.warning("%d failed: %s (see errors above)", len(failed), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
