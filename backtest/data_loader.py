"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Historical data loader for the backtest engine. This project does not assume or
bundle any specific paid market-data vendor: callers supply their own underlying
price and IV history as local CSV files under BACKTEST_DATA_CACHE_DIR (see
`load_price_history` / `load_iv_history` for the expected format). Nothing in this
module fabricates market data — if a file is missing, loading fails loudly.

Where a real historical options-chain snapshot isn't available for a given date,
`model_chain_snapshot` builds a Black-Scholes-priced chain from the historical
underlying price + IV. Every row is tagged `source='MODELED'` (vs `source='HISTORICAL'`
for a real, vendor-supplied chain loaded by `load_historical_chain`) so backtest
reports can show what fraction of results rest on modeled vs. historical prices.

Interactive Brokers (via scripts/download_ibkr_data.py, using ib_async) is this
project's data source: it pulls daily OHLCV and IBKR's own precomputed
OPTION_IMPLIED_VOLATILITY line for each ticker -- a real per-ticker IV reading
computed directly from that ticker's own options, not a correlated-index proxy
(the previous approach, via yfinance + a curated Cboe-index map, could only ever
cover a handful of tickers that happened to have a well-known published vol
index; IBKR's per-ticker IV has no such limitation). `ingest_ibkr_output` reads
that script's output CSVs and splits each into the {prices,iv}/{ticker}.csv cache
format `load_price_history`/`load_iv_history` expect -- run the script first,
then `alpha_bot_engine.py download-data` to ingest its output.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import pandas as pd

import config
from gateway.chain_parser import CHAIN_COLUMNS

MODELED_CHAIN_COLUMNS = CHAIN_COLUMNS + ["source"]


class DataNotFoundError(Exception):
    """Raised when required historical data isn't present in the local cache."""


def _cache_dir(cache_dir: str | Path | None = None) -> Path:
    return Path(cache_dir or config.BACKTEST_DATA_CACHE_DIR)


def load_price_history(ticker: str, cache_dir: str | Path | None = None) -> pd.Series:
    """
    Loads daily close prices from `{cache_dir}/prices/{ticker}.csv`
    (columns: date, close, plus optional open/high/low -- see
    load_price_ohlc_history), indexed by date, sorted ascending.
    """
    path = _cache_dir(cache_dir) / "prices" / f"{ticker}.csv"
    if not path.exists():
        raise DataNotFoundError(
            f"No price history for {ticker!r} at {path}. Populate this file yourself "
            "(no market-data vendor is bundled with this project)."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    series = df.set_index("date")["close"].sort_index()
    series.index.name = "date"
    return series


def load_price_ohlc_history(ticker: str, cache_dir: str | Path | None = None) -> pd.DataFrame | None:
    """
    Loads open/high/low/close history from the same `{cache_dir}/prices/{ticker}.csv`
    file `load_price_history` reads, for estimators (e.g. Yang-Zhang realized vol,
    see strategies/vrp_screen.py) that need more than the close series alone.

    Returns None -- not an error -- when the file is missing or lacks open/high/low
    columns, so callers can gracefully fall back to a close-only estimator instead
    of failing. This is a real "data isn't available" case, not a bug to raise on:
    older caches and any non-IBKR data source may only ever have close prices.
    """
    path = _cache_dir(cache_dir) / "prices" / f"{ticker}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    if not {"open", "high", "low", "close"}.issubset(df.columns):
        return None
    return df.set_index("date")[["open", "high", "low", "close"]].sort_index()


def load_iv_history(ticker: str, cache_dir: str | Path | None = None) -> pd.Series:
    """
    Loads constant-maturity IV history from `{cache_dir}/iv/{ticker}.csv`
    (columns: date, iv), indexed by date, sorted ascending.
    """
    path = _cache_dir(cache_dir) / "iv" / f"{ticker}.csv"
    if not path.exists():
        raise DataNotFoundError(
            f"No IV history for {ticker!r} at {path}. Populate this file yourself "
            "(no market-data vendor is bundled with this project)."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    series = df.set_index("date")["iv"].sort_index()
    series.index.name = "date"
    return series


def load_historical_chain(
    ticker: str, expiration, quote_date, cache_dir: str | Path | None = None
) -> pd.DataFrame | None:
    """
    Loads a real historical options-chain snapshot from
    `{cache_dir}/chains/{ticker}/{expiration}_{quote_date}.csv` if present
    (columns matching gateway.chain_parser.CHAIN_COLUMNS). Returns None (not an
    error) if no historical snapshot exists for that date — callers should fall
    back to `model_chain_snapshot`.
    """
    exp_str = _to_date(expiration).isoformat()
    qd_str = _to_date(quote_date).isoformat()
    path = _cache_dir(cache_dir) / "chains" / ticker / f"{exp_str}_{qd_str}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["expiration"])
    df["expiration"] = df["expiration"].dt.date
    df["source"] = "HISTORICAL"
    return df[MODELED_CHAIN_COLUMNS]


def _to_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def _lookup_as_of(series: pd.Series, quote_date, ticker: str, kind: str) -> float:
    """
    Returns `series`'s last value on or before `quote_date`. Raises
    DataNotFoundError both when there's no data at or before quote_date AND
    when the closest available point is more than config.MAX_STALE_LOOKUP_DAYS
    before quote_date -- see that constant's comment for the real incident
    (a frozen price silently reused past its cache's actual coverage,
    fabricating $364,901 of one backtest's PnL purely from a value that could
    never move) that motivated this check. Shared by get_spot and get_chain's
    IV lookup so the same staleness discipline applies to both.
    """
    qd = pd.Timestamp(_to_date(quote_date))
    window = series[series.index <= qd]
    if window.empty:
        raise DataNotFoundError(f"No {kind} for {ticker!r} on or before {qd.date()}")
    last_date = window.index[-1]
    staleness_days = (qd - last_date).days
    if staleness_days > config.MAX_STALE_LOOKUP_DAYS:
        raise DataNotFoundError(
            f"{kind} for {ticker!r} is stale: latest cached value is from {last_date.date()}, "
            f"{staleness_days} days before requested {qd.date()} (max allowed: "
            f"{config.MAX_STALE_LOOKUP_DAYS}). The cache likely doesn't cover this date -- "
            f"refresh it rather than silently trust a frozen value."
        )
    return float(window.iloc[-1])


# -- Black-Scholes pricer (no external dependency) -----------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi)


def black_scholes(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    call_put: str,
    r: float | None = None,
    q: float | None = None,
) -> dict:
    """Returns price + delta/gamma/theta/vega for a European option under Black-Scholes."""
    r = config.BACKTEST_RISK_FREE_RATE if r is None else r
    q = config.BACKTEST_DIVIDEND_YIELD if q is None else q
    call_put = call_put.upper()

    if t_years <= 0 or iv <= 0:
        if call_put == "CALL":
            intrinsic = max(spot - strike, 0.0)
            delta = 1.0 if spot > strike else 0.0
        else:
            intrinsic = max(strike - spot, 0.0)
            delta = -1.0 if spot < strike else 0.0
        return {"price": intrinsic, "delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t

    if call_put == "CALL":
        price = spot * math.exp(-q * t_years) * _norm_cdf(d1) - strike * math.exp(-r * t_years) * _norm_cdf(d2)
        delta = math.exp(-q * t_years) * _norm_cdf(d1)
        theta = (
            -(spot * _norm_pdf(d1) * iv * math.exp(-q * t_years)) / (2 * sqrt_t)
            - r * strike * math.exp(-r * t_years) * _norm_cdf(d2)
            + q * spot * math.exp(-q * t_years) * _norm_cdf(d1)
        ) / 365.0
    else:
        price = strike * math.exp(-r * t_years) * _norm_cdf(-d2) - spot * math.exp(-q * t_years) * _norm_cdf(-d1)
        delta = -math.exp(-q * t_years) * _norm_cdf(-d1)
        theta = (
            -(spot * _norm_pdf(d1) * iv * math.exp(-q * t_years)) / (2 * sqrt_t)
            + r * strike * math.exp(-r * t_years) * _norm_cdf(-d2)
            - q * spot * math.exp(-q * t_years) * _norm_cdf(-d1)
        ) / 365.0

    gamma = math.exp(-q * t_years) * _norm_pdf(d1) / (spot * iv * sqrt_t)
    vega = spot * math.exp(-q * t_years) * _norm_pdf(d1) * sqrt_t / 100.0  # per 1 vol point

    return {"price": price, "delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def model_chain_snapshot(
    ticker: str,
    quote_date,
    expiration,
    spot: float,
    iv: float,
    strikes: list[float] | None = None,
    contract_multiplier: float = 100.0,
    synthetic_spread_pct: float | None = None,
) -> pd.DataFrame:
    """
    Builds a Black-Scholes-priced synthetic chain for dates/tickers without a real
    historical chain snapshot. Every row is tagged source='MODELED'. bid/ask are
    constructed as a synthetic spread around the modeled mid — this is explicitly
    a proxy, not a claim of real historical market prices.
    """
    quote_date = _to_date(quote_date)
    expiration = _to_date(expiration)
    dte = (expiration - quote_date).days
    t_years = max(dte, 0) / 365.0
    spread_pct = config.BACKTEST_SYNTHETIC_SPREAD_PCT if synthetic_spread_pct is None else synthetic_spread_pct

    if strikes is None:
        # Scale the grid to the option's own 1-stdev move rather than a fixed
        # percentage of spot: a fixed 1%-of-spot step is far too coarse for a
        # short-dated, low-IV weekly option (the ETF Premium Strategy's typical
        # case) — delta can swing well past a tight +/-0.03 selection tolerance
        # between two adjacent strikes, making every delta-targeted entry fail.
        stdev_move = spot * iv * (t_years**0.5) if (iv > 0 and t_years > 0) else 0.0
        if stdev_move > 0:
            step = max(stdev_move / config.BACKTEST_MODELED_STRIKES_PER_STDEV, 0.01)
            span = stdev_move * config.BACKTEST_MODELED_STDEV_RANGE
        else:
            step = spot * config.BACKTEST_MODELED_STRIKE_STEP_PCT
            span = spot * config.BACKTEST_MODELED_STRIKE_RANGE_PCT
        lo, hi = max(spot - span, 0.01), spot + span
        n_steps = min(max(int(round((hi - lo) / step)), 1), 2000)  # safety cap on grid size
        strikes = [round(lo + i * step, 2) for i in range(n_steps + 1)]

    rows = []
    for strike in strikes:
        for call_put in ("CALL", "PUT"):
            greeks = black_scholes(spot, strike, t_years, iv, call_put)
            mid = round(greeks["price"], 2)
            half_spread = round(mid * spread_pct / 2, 2)
            rows.append(
                {
                    "code": f"MODELED.{ticker}.{expiration.isoformat()}.{call_put[0]}.{strike}",
                    "strike": strike,
                    "call_put": call_put,
                    "bid": max(mid - half_spread, 0.01) if mid > 0 else 0.0,
                    "ask": mid + half_spread,
                    "mid": mid,
                    "last": mid,
                    "iv": iv,
                    "delta": greeks["delta"],
                    "gamma": greeks["gamma"],
                    "theta": greeks["theta"],
                    "vega": greeks["vega"],
                    "open_interest": None,
                    "volume": None,
                    "dte": dte,
                    "source": "MODELED",
                }
            )
    return pd.DataFrame(rows, columns=MODELED_CHAIN_COLUMNS)


class HistoricalDataSource:
    """
    Concrete data source consumed by strategy modules during backtesting. Exposes
    the same shape of methods (get_price_series / get_iv_series / get_spot /
    get_chain) that a live-gateway data source will expose in paper mode, so
    strategy logic never branches on mode internally.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = _cache_dir(cache_dir)
        self._price_cache: dict[str, pd.Series] = {}
        self._ohlc_cache: dict[str, pd.DataFrame | None] = {}
        self._iv_cache: dict[str, pd.Series] = {}
        # (ticker, expiration, quote_date, strikes-as-tuple) -> already-built
        # chain DataFrame. Added 2026-08-30: strategies/earnings_premium_v2.py's
        # composite-score-gating fix (see MEMORY earnings_premium_v2_composite_
        # score_no_gating.md) now calls get_chain 2-3x for the SAME candidate
        # within one evaluation (the strangle build, compute_skew_features'
        # own explicit re-fetch, and a possible iron_condor wing rebuild), and
        # evaluates every nightly candidate instead of a pre-filtered ~10 --
        # model_chain_snapshot's per-call Black-Scholes grid (up to 2000
        # strikes) was never memoized, so this combination made a full-
        # universe backtest impractically slow (observed: ~10+ hours
        # projected for a single run). This cache has no effect on any
        # trading decision -- it returns the exact same DataFrame a second,
        # uncached call would have recomputed -- so it's a pure performance
        # fix, safe regardless of the caller.
        self._chain_cache: dict[tuple, pd.DataFrame] = {}
        self.chain_source_counts = {"MODELED": 0, "HISTORICAL": 0}

    def get_price_series(self, ticker: str) -> pd.Series:
        if ticker not in self._price_cache:
            self._price_cache[ticker] = load_price_history(ticker, self.cache_dir)
        return self._price_cache[ticker]

    def get_price_ohlc(self, ticker: str) -> pd.DataFrame | None:
        """Open/high/low/close history for `ticker`, or None if unavailable (see
        load_price_ohlc_history) -- callers needing realized vol should go through
        strategies.vrp_screen.realized_vol_from_source, which handles this fallback."""
        if ticker not in self._ohlc_cache:
            self._ohlc_cache[ticker] = load_price_ohlc_history(ticker, self.cache_dir)
        return self._ohlc_cache[ticker]

    def get_iv_series(self, ticker: str) -> pd.Series:
        if ticker not in self._iv_cache:
            self._iv_cache[ticker] = load_iv_history(ticker, self.cache_dir)
        return self._iv_cache[ticker]

    def get_spot(self, ticker: str, quote_date) -> float:
        prices = self.get_price_series(ticker)
        return _lookup_as_of(prices, quote_date, ticker, "price")

    def get_chain(self, ticker: str, expiration, quote_date, strikes: list[float] | None = None) -> pd.DataFrame:
        cache_key = (ticker, _to_date(expiration), _to_date(quote_date), tuple(strikes) if strikes is not None else None)
        cached = self._chain_cache.get(cache_key)
        if cached is not None:
            return cached

        historical = load_historical_chain(ticker, expiration, quote_date, self.cache_dir)
        if historical is not None:
            self.chain_source_counts["HISTORICAL"] += len(historical)
            self._chain_cache[cache_key] = historical
            return historical

        spot = self.get_spot(ticker, quote_date)
        iv_series = self.get_iv_series(ticker)
        current_iv = _lookup_as_of(iv_series, quote_date, ticker, "IV")

        modeled = model_chain_snapshot(ticker, quote_date, expiration, spot, current_iv, strikes=strikes)
        self.chain_source_counts["MODELED"] += len(modeled)
        self._chain_cache[cache_key] = modeled
        return modeled


# -- backtest cache population: ingest scripts/download_ibkr_data.py's output ---


def ingest_ibkr_output(
    ibkr_output_dir: str | Path,
    tickers: list[str],
    cache_dir: str | Path | None = None,
    log=print,
) -> dict:
    """
    Reads {ibkr_output_dir}/{ticker}_daily_data_2021_2025.csv -- the merged
    Date,Open,High,Low,Close,Volume,IV format scripts/download_ibkr_data.py
    writes -- for each ticker, and splits it into the two files
    load_price_history/load_iv_history/load_price_ohlc_history expect:
    {cache_dir}/prices/{ticker}.csv (date,open,high,low,close) and
    {cache_dir}/iv/{ticker}.csv (date,iv). No network access, no scaling/
    conversion -- the IBKR script already wrote real decimal IV
    (OPTION_IMPLIED_VOLATILITY, computed directly from that ticker's own
    options, not a correlated-index proxy) and real OHLCV; this only reshapes
    the file layout.

    Returns a per-ticker status dict: {"prices": {...}, "iv": {...}}, values in
    {"ok", "missing", "empty"} -- "missing" means scripts/download_ibkr_data.py
    hasn't been run for this ticker yet (no source CSV at all); run it first.
    """
    ibkr_output_dir = Path(ibkr_output_dir)
    cache_dir = _cache_dir(cache_dir)
    results: dict[str, dict[str, str]] = {"prices": {}, "iv": {}}

    for ticker in tickers:
        src_path = ibkr_output_dir / f"{ticker}_daily_data_2021_2025.csv"
        if not src_path.exists():
            log(f"[ingest_ibkr_output] no IBKR output file for {ticker!r} at {src_path} -- "
                f"run scripts/download_ibkr_data.py first")
            results["prices"][ticker] = "missing"
            results["iv"][ticker] = "missing"
            continue

        df = pd.read_csv(src_path, parse_dates=["Date"])
        if df.empty:
            log(f"[ingest_ibkr_output] {src_path} has zero rows")
            results["prices"][ticker] = "empty"
            results["iv"][ticker] = "empty"
            continue

        dates = df["Date"].dt.date

        price_df = pd.DataFrame({
            "date": dates, "open": df["Open"], "high": df["High"], "low": df["Low"], "close": df["Close"],
        }).sort_values("date").drop_duplicates(subset="date")
        price_out = cache_dir / "prices" / f"{ticker}.csv"
        price_out.parent.mkdir(parents=True, exist_ok=True)
        price_df.to_csv(price_out, index=False)
        results["prices"][ticker] = "ok"
        log(f"[ingest_ibkr_output] wrote {len(price_df)} price rows for {ticker} (from {src_path})")

        iv_df = pd.DataFrame({"date": dates, "iv": df["IV"]}).sort_values("date").drop_duplicates(subset="date")
        iv_out = cache_dir / "iv" / f"{ticker}.csv"
        iv_out.parent.mkdir(parents=True, exist_ok=True)
        iv_df.to_csv(iv_out, index=False)
        results["iv"][ticker] = "ok"
        log(f"[ingest_ibkr_output] wrote {len(iv_df)} IV rows for {ticker} (from {src_path})")

    return results


# -- ingestion dry-run validation -----------------------------------------------

# Ratio beyond which IV and RV are almost certainly not on the same scale, even
# if each individually looks plausible on its own (e.g. a units mismatch too
# small to trip VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL) -- the exact TLT/^MOVE-class
# bug this check exists to catch pre-emptively, before it reaches a backtest.
IV_RV_SAME_SCALE_MAX_RATIO = 20.0


def validate_universe_ingestion(data_source, tickers: list[str], as_of_date=None) -> pd.DataFrame:
    """
    Dry-run ingestion check for a ticker universe: for each ticker, attempts to
    load one day's IV and realized-vol (RV) reading and verifies:
      1. price + IV data actually load (missing/unreadable data is a FAIL, not
         a crash -- this function never raises for one bad ticker)
      2. neither value is None/NaN
      3. both are > 0
      4. both are plausible as decimal annualized vol (< VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL)
      5. IV and RV are on a comparable scale to EACH OTHER (ratio <
         IV_RV_SAME_SCALE_MAX_RATIO) -- catches a scale mismatch between the two
         that's too subtle for check 4 alone (e.g. one proxy index's native
         units simply aren't comparable to the other's, even though both
         individually look like plausible decimals)

    A ticker with no ingested price/IV data at all (see ingest_ibkr_output --
    scripts/download_ibkr_data.py hasn't been run for it yet, or its output
    hasn't been ingested) is reported as SKIPPED, not FAIL -- that's an
    expected, not-yet-populated state, not an ingestion bug. Any OTHER
    failure to load (corrupt file, unexpected format, etc.) is a FAIL.

    Returns a DataFrame (columns: ticker, status, iv, rv, reason) -- never
    raises; every row's `status` is one of "PASS" | "FAIL" | "SKIPPED".
    """
    import config
    from strategies import vrp_screen

    as_of = pd.Timestamp(as_of_date) if as_of_date is not None else None
    rows = []

    for ticker in tickers:
        try:
            price_series = data_source.get_price_series(ticker)
            iv_series = data_source.get_iv_series(ticker)
        except DataNotFoundError:
            rows.append({"ticker": ticker, "status": "SKIPPED", "iv": None, "rv": None,
                         "reason": "no ingested price/IV data yet (see ingest_ibkr_output)"})
            continue
        except Exception as exc:
            rows.append({"ticker": ticker, "status": "FAIL", "iv": None, "rv": None,
                         "reason": f"could not load price/IV data: {exc}"})
            continue

        iv_trimmed = iv_series[iv_series.index <= as_of] if as_of is not None else iv_series
        if iv_trimmed.empty:
            rows.append({"ticker": ticker, "status": "FAIL", "iv": None, "rv": None,
                         "reason": "no IV data on or before as_of_date" if as_of is not None else "IV series is empty"})
            continue
        iv = float(iv_trimmed.iloc[-1])

        rv_series = vrp_screen.realized_vol_from_source(data_source, ticker, window=config.VRP_SIZING_RV_WINDOW_DAYS)
        rv_trimmed = (rv_series[rv_series.index <= as_of] if as_of is not None else rv_series).dropna()
        if rv_trimmed.empty:
            rows.append({"ticker": ticker, "status": "FAIL", "iv": iv, "rv": None,
                         "reason": "not enough price history to compute realized vol"})
            continue
        rv = float(rv_trimmed.iloc[-1])

        if math.isnan(iv) or math.isnan(rv):
            rows.append({"ticker": ticker, "status": "FAIL", "iv": iv, "rv": rv, "reason": "IV or RV is NaN"})
            continue
        if iv <= 0 or rv <= 0:
            rows.append({"ticker": ticker, "status": "FAIL", "iv": iv, "rv": rv,
                         "reason": f"IV/RV must be > 0 (iv={iv}, rv={rv})"})
            continue
        if iv > config.VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL or rv > config.VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL:
            rows.append({"ticker": ticker, "status": "FAIL", "iv": iv, "rv": rv,
                         "reason": f"implausible as decimal annualized vol (cap={config.VRP_SIZING_MAX_PLAUSIBLE_DECIMAL_VOL})"})
            continue
        ratio = max(iv, rv) / min(iv, rv)
        if ratio > IV_RV_SAME_SCALE_MAX_RATIO:
            rows.append({"ticker": ticker, "status": "FAIL", "iv": iv, "rv": rv,
                         "reason": f"IV/RV ratio {ratio:.1f}x exceeds {IV_RV_SAME_SCALE_MAX_RATIO}x -- likely a scale mismatch, not a real vol reading"})
            continue

        rows.append({"ticker": ticker, "status": "PASS", "iv": iv, "rv": rv, "reason": ""})

    return pd.DataFrame(rows, columns=["ticker", "status", "iv", "rv", "reason"])
