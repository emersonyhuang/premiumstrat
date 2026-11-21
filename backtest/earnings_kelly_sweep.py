"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Parameter sweeps for the three still-untuned Earnings Premium risk knobs:
config.EARNINGS_KELLY_FRACTION, config.EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE,
and config.EARNINGS_MAX_TICKER_PROFIT_SHARE. Each sweep runs the same backtest
window once per candidate value (fully isolated in-memory trade journal --
nothing here touches journal/trades.sqlite3), and reports total realized PnL,
max drawdown (% of NAV), peak portfolio BPR utilization, and a top-6-ticker
PnL concentration share for each -- see backtest/kelly_sweep.py's identical
ETF-strategy counterpart for why this is a real re-run per candidate, not an
estimate.

The concentration metric exists because two of these three knobs (the BPR and
profit caps) were built SPECIFICALLY to address concentration -- see
config.py's comments next to each: "65.9% of one real earnings-premium
backtest's total PnL came from just 6 of ~310 traded tickers". A sweep that
only reported PnL/drawdown/BPR would miss whether a given cap setting
actually moves that number, which is the whole point of tuning it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from backtest.report import compute_equity_curve, compute_max_drawdown_pct
from journal.trade_logger import TradeLogger
from strategies.earnings_premium import EarningsPremiumStrategy, StubEarningsCalendarProvider


def _top_n_pnl_share(trades_df: pd.DataFrame, n: int = 6) -> float:
    """
    Fraction of TOTAL realized PnL contributed by the top-N tickers by their
    own summed realized PnL -- the same concentration measure behind the
    65.9%-from-6-tickers finding that motivated the two concentration caps
    swept below. NaN (not 0.0) when there are no closed trades or total PnL
    is exactly zero, since "share" is undefined there, not "0% concentrated".
    """
    closed = trades_df[trades_df["exit_ts"].notna()] if not trades_df.empty else trades_df
    if closed.empty:
        return float("nan")
    by_ticker = closed.groupby("underlying")["realized_pnl"].sum()
    total = by_ticker.sum()
    if total == 0:
        return float("nan")
    top_n_sum = by_ticker.sort_values(ascending=False).head(n).sum()
    return float(top_n_sum / total)


@dataclass
class EarningsSweepResult:
    param_value: float
    total_net_pnl: float
    max_drawdown_pct: float
    peak_bpr_pct_of_nav: float
    closed_trades: int
    top6_ticker_pnl_share: float


def _run_one_backtest(
    start: str,
    end: str,
    calendar: dict,
    ticker_quality: dict | None,
    starting_net_liq: float,
    cache_dir=None,
) -> EarningsSweepResult:
    ds = HistoricalDataSource(cache_dir)
    with TradeLogger(db_path=":memory:") as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=starting_net_liq)
        strategy = EarningsPremiumStrategy(ds, StubEarningsCalendarProvider(calendar), ticker_quality=ticker_quality)
        trading_days = list(pd.bdate_range(start, end))
        summary = engine.run(strategy, trading_days)

        trades_df = logger.get_trades(mode="backtest")
        equity_curve = compute_equity_curve(trades_df)
        max_dd_pct = compute_max_drawdown_pct(equity_curve, starting_net_liq)
        top6_share = _top_n_pnl_share(trades_df)

    return EarningsSweepResult(
        param_value=0.0,  # filled in by each run_*_sweep caller, which knows which config attr it just set
        total_net_pnl=summary["realized_pnl_total"],
        max_drawdown_pct=max_dd_pct,
        peak_bpr_pct_of_nav=summary["peak_portfolio_bpr_pct_of_nav"],
        closed_trades=summary["closed_trades"],
        top6_ticker_pnl_share=top6_share,
    )


def _run_sweep(config_attr: str, values: list[float], start, end, calendar, ticker_quality, starting_net_liq, cache_dir) -> pd.DataFrame:
    original_value = getattr(config, config_attr)
    results = []
    try:
        for value in values:
            setattr(config, config_attr, value)
            result = _run_one_backtest(start, end, calendar, ticker_quality, starting_net_liq, cache_dir)
            result.param_value = value
            results.append(result)
    finally:
        setattr(config, config_attr, original_value)
    return pd.DataFrame([r.__dict__ for r in results]).sort_values("param_value").reset_index(drop=True)


def run_earnings_kelly_sweep(
    start: str,
    end: str,
    calendar: dict,
    ticker_quality: dict | None = None,
    fractions: list[float] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per EARNINGS_KELLY_FRACTION candidate (default:
    0.05 through 1.00 in steps of 0.05), restoring config.EARNINGS_KELLY_FRACTION
    to its original value afterward regardless of how the sweep exits. Returns
    a DataFrame sorted by param_value.
    """
    if fractions is None:
        fractions = [round(0.05 + 0.05 * i, 2) for i in range(20)]  # 0.05 .. 1.00
    return _run_sweep(
        "EARNINGS_KELLY_FRACTION", fractions, start, end, calendar, ticker_quality, starting_net_liq, cache_dir
    )


def run_earnings_concentration_cap_sweep(
    start: str,
    end: str,
    calendar: dict,
    ticker_quality: dict | None = None,
    shares: list[float] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE
    candidate (default: 0.05 through 0.50 in steps of 0.05) -- the cap on how
    much of the book's CUMULATIVE CAPITAL DEPLOYED any one ticker may
    represent (risk.position_sizing.concentration_capped_qty). Restores the
    original value afterward regardless of how the sweep exits.
    """
    if shares is None:
        shares = [round(0.05 + 0.05 * i, 2) for i in range(10)]  # 0.05 .. 0.50
    return _run_sweep(
        "EARNINGS_MAX_TICKER_CUMULATIVE_BPR_SHARE", shares, start, end, calendar, ticker_quality,
        starting_net_liq, cache_dir,
    )


def run_earnings_profit_cap_sweep(
    start: str,
    end: str,
    calendar: dict,
    ticker_quality: dict | None = None,
    shares: list[float] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per EARNINGS_MAX_TICKER_PROFIT_SHARE candidate
    (default: 0.10 through 0.55 in steps of 0.05) -- the cap on how much of
    the book's CUMULATIVE REALIZED PROFIT any one ticker may represent
    (risk.position_sizing.profit_capped_qty). Restores the original value
    afterward regardless of how the sweep exits.
    """
    if shares is None:
        shares = [round(0.10 + 0.05 * i, 2) for i in range(10)]  # 0.10 .. 0.55
    return _run_sweep(
        "EARNINGS_MAX_TICKER_PROFIT_SHARE", shares, start, end, calendar, ticker_quality,
        starting_net_liq, cache_dir,
    )


def format_sweep_markdown(df: pd.DataFrame, config_attr: str = "param_value") -> str:
    """Renders any of the run_*_sweep functions' output as a markdown table."""
    if df.empty:
        return "(no results)"
    header = f"| {config_attr} | Total Net PnL | Max Drawdown (%) | Peak Portfolio BPR (%) | Closed Trades | Top-6-Ticker PnL Share (%) |"
    sep = "|---|---|---|---|---|---|"
    lines = [header, sep]
    for _, row in df.iterrows():
        top6 = f"{row['top6_ticker_pnl_share'] * 100:.1f}%" if row["top6_ticker_pnl_share"] == row["top6_ticker_pnl_share"] else "n/a"
        lines.append(
            f"| {row['param_value']:.3f} | ${row['total_net_pnl']:,.2f} | "
            f"{row['max_drawdown_pct'] * 100:.2f}% | {row['peak_bpr_pct_of_nav'] * 100:.2f}% | "
            f"{int(row['closed_trades'])} | {top6} |"
        )
    return "\n".join(lines)
