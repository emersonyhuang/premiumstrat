"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Backtest performance reporting: equity curve, max drawdown, per-trade PnL
distribution, win rate, average VRP captured, and the fraction of the backtest
period that rested on MODELED (Black-Scholes) chain prices vs. real HISTORICAL
chain snapshots. Every report carries `DISCLAIMER` — backtested results are
hypothetical and must never be presented as a forecast or a guarantee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from journal.trade_logger import TradeLogger

DISCLAIMER = (
    "Backtested results are hypothetical, subject to look-ahead and survivorship "
    "biases, and do not guarantee future paper or live performance."
)

TRADING_DAYS_PER_YEAR = 252


def _closed_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    return trades_df[trades_df["exit_ts"].notna()].copy()


def compute_equity_curve(trades_df: pd.DataFrame) -> pd.Series:
    """Cumulative realized PnL, indexed by exit_ts, over closed trades only."""
    closed = _closed_trades(trades_df).sort_values("exit_ts")
    if closed.empty:
        return pd.Series(dtype=float)
    curve = closed.set_index("exit_ts")["realized_pnl"].cumsum()
    return curve


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return 0.0
    running_peak = equity_curve.cummax()
    drawdown = running_peak - equity_curve
    return float(drawdown.max())


def compute_max_drawdown_pct(equity_curve: pd.Series, starting_net_liq: float) -> float:
    """
    Max drawdown as a fraction of NAV at the running peak (not of cumulative
    PnL, which compute_max_drawdown uses) -- dividing by cumulative-PnL-since-
    inception would wildly overstate drawdown early in a curve when
    cumulative PnL is near zero. NAV curve = starting_net_liq + cumulative
    realized PnL, since compute_equity_curve's curve starts at 0.
    """
    if equity_curve.empty or starting_net_liq <= 0:
        return 0.0
    nav_curve = equity_curve + starting_net_liq
    running_peak = nav_curve.cummax()
    drawdown_pct = (running_peak - nav_curve) / running_peak
    return float(drawdown_pct.max())


def compute_win_rate(trades_df: pd.DataFrame) -> float:
    closed = _closed_trades(trades_df)
    if closed.empty:
        return float("nan")
    return float((closed["realized_pnl"] > 0).mean())


def compute_pnl_distribution(trades_df: pd.DataFrame) -> dict:
    closed = _closed_trades(trades_df)
    pnl = closed["realized_pnl"].astype(float)
    if pnl.empty:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "count": int(pnl.shape[0]),
        "mean": float(pnl.mean()),
        "std": float(pnl.std()) if pnl.shape[0] > 1 else 0.0,
        "median": float(pnl.median()),
        "min": float(pnl.min()),
        "max": float(pnl.max()),
    }


def compute_return_correlation_matrix(
    price_data: dict[str, pd.Series],
    lookback_days: int | None = None,
    as_of_date=None,
) -> pd.DataFrame:
    """
    Pairwise Pearson correlation of daily log returns across `price_data`'s
    tickers, over the trailing `lookback_days` window ending at `as_of_date`
    (or each series' own last available date if not given -- backtest callers
    should pass the same as_of_date used elsewhere to avoid look-ahead).

    Informational only -- this project's actual capital gates are the per-
    ticker/aggregate BPR caps in risk/position_sizing.py, which this does NOT
    replace or feed into. A basket this size (many sector SPDRs, single-
    country EM funds, currency-hedged funds) has real clusters that move
    together in a shared volatility event, which those BPR caps -- sized per
    ticker and in aggregate, not per correlated GROUP -- don't otherwise
    surface; see find_correlated_pairs for turning this into a flagged list.
    Tickers with fewer than 2 valid return observations in the window are
    dropped rather than propagating NaN correlations.
    """
    lookback = config.CORRELATION_LOOKBACK_DAYS if lookback_days is None else lookback_days
    cutoff = pd.Timestamp(as_of_date) if as_of_date is not None else None

    returns = {}
    for ticker, prices in price_data.items():
        series = prices[prices.index <= cutoff] if cutoff is not None else prices
        log_returns = np.log(series / series.shift(1)).dropna().iloc[-lookback:]
        if len(log_returns) >= 2:
            returns[ticker] = log_returns

    if not returns:
        return pd.DataFrame()
    aligned = pd.DataFrame(returns).dropna(how="any")
    if aligned.shape[0] < 2:
        return pd.DataFrame()
    return aligned.corr()


def find_correlated_pairs(correlation_matrix: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """
    Ticker pairs whose trailing return correlation (see
    compute_return_correlation_matrix) exceeds `threshold` in absolute value
    (default config.CORRELATION_FLAG_THRESHOLD), sorted by |correlation|
    descending. Informational only -- see compute_return_correlation_matrix's
    docstring for why this doesn't feed into or replace this project's actual
    BPR-based capital gates.
    """
    threshold = config.CORRELATION_FLAG_THRESHOLD if threshold is None else threshold
    columns = ["ticker_a", "ticker_b", "correlation"]
    if correlation_matrix.empty:
        return pd.DataFrame(columns=columns)

    tickers = list(correlation_matrix.columns)
    rows = []
    for i, ticker_a in enumerate(tickers):
        for ticker_b in tickers[i + 1:]:
            corr = correlation_matrix.loc[ticker_a, ticker_b]
            if pd.notna(corr) and abs(corr) >= threshold:
                rows.append({"ticker_a": ticker_a, "ticker_b": ticker_b, "correlation": float(corr)})

    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    return df.reindex(df["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def _realized_vol_over_window(price_series: pd.Series, start_ts, end_ts) -> float:
    start_ts, end_ts = pd.Timestamp(start_ts), pd.Timestamp(end_ts)
    window = price_series[(price_series.index >= start_ts) & (price_series.index <= end_ts)]
    if window.shape[0] < 2:
        return float("nan")
    log_returns = np.log(window / window.shift(1)).dropna()
    if log_returns.empty:
        return float("nan")
    return float(log_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def compute_avg_vrp_captured(trades_df: pd.DataFrame, price_data: dict[str, pd.Series] | None) -> float:
    """
    Average of (entry_iv - realized vol actually observed over the holding
    period) across closed trades — how much of the sold vol premium was, in
    hindsight, "real" edge versus vol that subsequently materialized anyway.
    Requires `price_data` (ticker -> price Series); returns NaN without it.
    """
    if not price_data:
        return float("nan")
    closed = _closed_trades(trades_df)
    if closed.empty:
        return float("nan")

    captured = []
    for _, row in closed.iterrows():
        prices = price_data.get(row["underlying"])
        if prices is None or pd.isna(row["entry_iv"]):
            continue
        rv = _realized_vol_over_window(prices, row["entry_ts"], row["exit_ts"])
        if not np.isnan(rv):
            captured.append(row["entry_iv"] - rv)

    if not captured:
        return float("nan")
    return float(np.mean(captured))


def compute_pnl_by_size_multiplier(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups closed trades by size_multiplier (rounded to 1 decimal, so tiny
    floating-point drift doesn't fragment an otherwise-identical bucket) and
    reports count/win_rate/mean/total PnL per bucket. A backtest with dynamic
    VRP sizing disabled (config.ETF_DYNAMIC_SIZING_ENABLED=False) has a single
    1.0x bucket — that's the "baseline" row to compare a scaled run against.
    """
    closed = _closed_trades(trades_df)
    columns = ["size_multiplier", "count", "win_rate", "mean_pnl", "total_pnl"]
    if closed.empty:
        return pd.DataFrame(columns=columns)

    closed = closed.copy()
    closed["size_multiplier"] = closed["size_multiplier"].fillna(1.0).round(1)
    grouped = (
        closed.groupby("size_multiplier")["realized_pnl"]
        .agg(count="count", win_rate=lambda s: float((s > 0).mean()), mean_pnl="mean", total_pnl="sum")
        .reset_index()
        .sort_values("size_multiplier")
        .reset_index(drop=True)
    )
    grouped["count"] = grouped["count"].astype(int)
    return grouped[columns]


def compute_pnl_by_underlying(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups closed trades by underlying and reports count/win_rate/mean/total
    PnL per ticker -- the per-ticker analogue of compute_pnl_by_size_multiplier,
    used to check whether a basket's aggregate PnL is broad-based or concentrated
    in a small number of tickers (e.g. deciding whether to drop a ticker from
    config.ETF_BASKET should rest on its own real per-ticker total, not a guess).
    """
    closed = _closed_trades(trades_df)
    columns = ["underlying", "count", "win_rate", "mean_pnl", "total_pnl"]
    if closed.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        closed.groupby("underlying")["realized_pnl"]
        .agg(count="count", win_rate=lambda s: float((s > 0).mean()), mean_pnl="mean", total_pnl="sum")
        .reset_index()
        .sort_values("total_pnl")
        .reset_index(drop=True)
    )
    grouped["count"] = grouped["count"].astype(int)
    return grouped[columns]


def compute_chain_quality_fraction(chain_source_counts: dict | None) -> float:
    """Fraction of chain rows served that were MODELED rather than real HISTORICAL data."""
    if not chain_source_counts:
        return float("nan")
    modeled = chain_source_counts.get("MODELED", 0)
    historical = chain_source_counts.get("HISTORICAL", 0)
    total = modeled + historical
    if total == 0:
        return float("nan")
    return modeled / total


def generate_report(
    trade_logger: TradeLogger,
    mode: str = "backtest",
    price_data: dict[str, pd.Series] | None = None,
    chain_source_counts: dict | None = None,
    start=None,
    end=None,
    run_id: str | None = None,
) -> dict:
    """
    Builds a full backtest report dict from the trade journal. No forward-looking
    projections. Pass `run_id` (see TradeLogger.get_run_ids / BacktestEngine.run_id)
    to scope this report to one specific backtest evaluation -- the journal file
    persists across every CLI invocation, so without it, re-running the same
    trading-day window (e.g. while iterating on a parameter) silently accumulates
    every prior run's trades into this same report.
    """
    trades_df = trade_logger.get_trades(mode=mode, run_id=run_id)
    if start is not None or end is not None:
        entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if start is not None:
            trades_df = trades_df[entry_ts >= pd.Timestamp(start)]
            entry_ts = pd.to_datetime(trades_df["entry_ts"])
        if end is not None:
            trades_df = trades_df[entry_ts <= pd.Timestamp(end)]

    equity_curve = compute_equity_curve(trades_df)
    return {
        "mode": mode,
        "run_id": run_id if run_id is not None else "(all runs -- pass run_id to scope to one)",
        "trade_count": int(trades_df.shape[0]),
        "closed_trade_count": int(_closed_trades(trades_df).shape[0]),
        "equity_curve": equity_curve,
        "max_drawdown": compute_max_drawdown(equity_curve),
        "win_rate": compute_win_rate(trades_df),
        "pnl_distribution": compute_pnl_distribution(trades_df),
        "pnl_by_size_multiplier": compute_pnl_by_size_multiplier(trades_df),
        "pnl_by_underlying": compute_pnl_by_underlying(trades_df),
        "avg_vrp_captured": compute_avg_vrp_captured(trades_df, price_data),
        "modeled_chain_fraction": compute_chain_quality_fraction(chain_source_counts),
        "disclaimer": DISCLAIMER,
    }
