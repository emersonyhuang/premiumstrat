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
    (columns: date, close), indexed by date, sorted ascending.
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
        self._iv_cache: dict[str, pd.Series] = {}
        self.chain_source_counts = {"MODELED": 0, "HISTORICAL": 0}

    def get_price_series(self, ticker: str) -> pd.Series:
        if ticker not in self._price_cache:
            self._price_cache[ticker] = load_price_history(ticker, self.cache_dir)
        return self._price_cache[ticker]

    def get_iv_series(self, ticker: str) -> pd.Series:
        if ticker not in self._iv_cache:
            self._iv_cache[ticker] = load_iv_history(ticker, self.cache_dir)
        return self._iv_cache[ticker]

    def get_spot(self, ticker: str, quote_date) -> float:
        prices = self.get_price_series(ticker)
        qd = pd.Timestamp(_to_date(quote_date))
        window = prices[prices.index <= qd]
        if window.empty:
            raise DataNotFoundError(f"No price for {ticker!r} on or before {qd.date()}")
        return float(window.iloc[-1])

    def get_chain(self, ticker: str, expiration, quote_date, strikes: list[float] | None = None) -> pd.DataFrame:
        historical = load_historical_chain(ticker, expiration, quote_date, self.cache_dir)
        if historical is not None:
            self.chain_source_counts["HISTORICAL"] += len(historical)
            return historical

        spot = self.get_spot(ticker, quote_date)
        iv_series = self.get_iv_series(ticker)
        qd = pd.Timestamp(_to_date(quote_date))
        iv_window = iv_series[iv_series.index <= qd]
        if iv_window.empty:
            raise DataNotFoundError(f"No IV for {ticker!r} on or before {qd.date()}")
        current_iv = float(iv_window.iloc[-1])

        modeled = model_chain_snapshot(ticker, quote_date, expiration, spot, current_iv, strikes=strikes)
        self.chain_source_counts["MODELED"] += len(modeled)
        return modeled
