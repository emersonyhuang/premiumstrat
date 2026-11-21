"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Parameter sweep over config.KELLY_FRACTION: runs the same ETF Premium backtest
window once per candidate fraction (each in a fully isolated in-memory trade
journal -- nothing here touches journal/trades.sqlite3), and reports total
realized PnL, max drawdown (% of NAV), and peak portfolio BPR utilization for
each, so the tradeoff between capital utilization and drawdown risk is visible
side by side rather than guessed at from a single run.

This is a real backtest re-run per fraction, not a fabricated/interpolated
estimate -- an 11-point sweep over a 4-month window means genuinely running
the engine 11 times end to end.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from backtest.report import compute_equity_curve, compute_max_drawdown_pct
from journal.trade_logger import TradeLogger
from risk.friday_roll import EtfPremiumWithRoll
from strategies.etf_premium import EtfPremiumStrategy


@dataclass
class SweepResult:
    kelly_fraction: float
    total_net_pnl: float
    max_drawdown_pct: float
    peak_bpr_pct_of_nav: float
    closed_trades: int


def _run_one_backtest(start: str, end: str, starting_net_liq: float, cache_dir=None) -> SweepResult:
    ds = HistoricalDataSource(cache_dir)
    with TradeLogger(db_path=":memory:") as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=starting_net_liq)
        strategy = EtfPremiumStrategy(ds)
        runner = EtfPremiumWithRoll(strategy, mode="backtest")
        trading_days = list(pd.bdate_range(start, end))
        summary = engine.run(runner, trading_days)

        trades_df = logger.get_trades(mode="backtest")
        equity_curve = compute_equity_curve(trades_df)
        max_dd_pct = compute_max_drawdown_pct(equity_curve, starting_net_liq)

    return SweepResult(
        kelly_fraction=config.KELLY_FRACTION,
        total_net_pnl=summary["realized_pnl_total"],
        max_drawdown_pct=max_dd_pct,
        peak_bpr_pct_of_nav=summary["peak_portfolio_bpr_pct_of_nav"],
        closed_trades=summary["closed_trades"],
    )


def run_kelly_sweep(
    start: str,
    end: str,
    fractions: list[float] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per KELLY_FRACTION candidate (default: 0.10 through
    0.60 in steps of 0.05), restoring config.KELLY_FRACTION and
    ETF_DYNAMIC_SIZING_ENABLED to their original values afterward regardless
    of how the sweep exits. Returns a DataFrame sorted by kelly_fraction.
    """
    if fractions is None:
        fractions = [round(0.10 + 0.05 * i, 2) for i in range(11)]  # 0.10 .. 0.60

    original_fraction = config.KELLY_FRACTION
    original_dynamic_sizing = config.ETF_DYNAMIC_SIZING_ENABLED
    results = []
    try:
        config.ETF_DYNAMIC_SIZING_ENABLED = True  # KELLY_FRACTION only matters when this is on
        for fraction in fractions:
            config.KELLY_FRACTION = fraction
            results.append(_run_one_backtest(start, end, starting_net_liq, cache_dir))
    finally:
        config.KELLY_FRACTION = original_fraction
        config.ETF_DYNAMIC_SIZING_ENABLED = original_dynamic_sizing

    df = pd.DataFrame([r.__dict__ for r in results]).sort_values("kelly_fraction").reset_index(drop=True)
    return df


def format_sweep_markdown(df: pd.DataFrame) -> str:
    """Renders run_kelly_sweep's output as a markdown table."""
    if df.empty:
        return "(no results)"
    header = "| KELLY_FRACTION | Total Net PnL | Max Drawdown (%) | Peak Portfolio BPR (%) | Closed Trades |"
    sep = "|---|---|---|---|---|"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['kelly_fraction']:.2f} | ${row['total_net_pnl']:,.2f} | "
            f"{row['max_drawdown_pct'] * 100:.2f}% | {row['peak_bpr_pct_of_nav'] * 100:.2f}% | "
            f"{int(row['closed_trades'])} |"
        )
    return "\n".join(lines)
