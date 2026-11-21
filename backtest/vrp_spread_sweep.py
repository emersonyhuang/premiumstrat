"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Parameter sweep over config.VRP_SIZING_BASELINE_SPREAD: runs the same ETF Premium
backtest window once per candidate baseline spread (each in a fully isolated
in-memory trade journal -- nothing here touches journal/trades.sqlite3), and
reports total realized PnL, max drawdown (% of NAV), peak portfolio BPR
utilization, and the pnl_by_size_multiplier breakdown for each, so it's visible
whether raising the baseline spread threshold actually filters out the
loss-making thin-edge (multiplier == 1.0) bucket without also cutting
profitable higher-conviction trades.

This is a real backtest re-run per candidate, not a fabricated/interpolated
estimate. Uses a short, consistent window by design -- candidates only need to
be comparable to each other, and the 15-ticker ETF_BASKET is too slow (~5+
minutes per year of trading days) to make a multi-year sweep practical.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from backtest.report import compute_equity_curve, compute_max_drawdown_pct, compute_pnl_by_size_multiplier
from journal.trade_logger import TradeLogger
from risk.friday_roll import EtfPremiumWithRoll
from strategies.etf_premium import EtfPremiumStrategy


@dataclass
class SweepResult:
    baseline_spread: float
    total_net_pnl: float
    max_drawdown_pct: float
    peak_bpr_pct_of_nav: float
    closed_trades: int
    skipped_below_baseline_pnl: float  # total_pnl of the size_multiplier==1.0 bucket, if any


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
        by_multiplier = compute_pnl_by_size_multiplier(trades_df)

    baseline_row = by_multiplier[by_multiplier["size_multiplier"] == 1.0]
    baseline_pnl = float(baseline_row["total_pnl"].iloc[0]) if not baseline_row.empty else 0.0

    return SweepResult(
        baseline_spread=config.VRP_SIZING_BASELINE_SPREAD,
        total_net_pnl=summary["realized_pnl_total"],
        max_drawdown_pct=max_dd_pct,
        peak_bpr_pct_of_nav=summary["peak_portfolio_bpr_pct_of_nav"],
        closed_trades=summary["closed_trades"],
        skipped_below_baseline_pnl=baseline_pnl,
    )


def run_vrp_spread_sweep(
    start: str,
    end: str,
    spreads: list[float] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per VRP_SIZING_BASELINE_SPREAD candidate (default:
    0.02 through 0.12 in steps of 0.01), restoring config.VRP_SIZING_BASELINE_SPREAD
    and ETF_DYNAMIC_SIZING_ENABLED to their original values afterward regardless of
    how the sweep exits. Returns a DataFrame sorted by baseline_spread.
    """
    if spreads is None:
        spreads = [round(0.02 + 0.01 * i, 2) for i in range(11)]  # 0.02 .. 0.12

    original_spread = config.VRP_SIZING_BASELINE_SPREAD
    original_dynamic_sizing = config.ETF_DYNAMIC_SIZING_ENABLED
    results = []
    try:
        config.ETF_DYNAMIC_SIZING_ENABLED = True  # VRP_SIZING_BASELINE_SPREAD only matters when this is on
        for spread in spreads:
            config.VRP_SIZING_BASELINE_SPREAD = spread
            results.append(_run_one_backtest(start, end, starting_net_liq, cache_dir))
    finally:
        config.VRP_SIZING_BASELINE_SPREAD = original_spread
        config.ETF_DYNAMIC_SIZING_ENABLED = original_dynamic_sizing

    df = pd.DataFrame([r.__dict__ for r in results]).sort_values("baseline_spread").reset_index(drop=True)
    return df


def format_sweep_markdown(df: pd.DataFrame) -> str:
    """Renders run_vrp_spread_sweep's output as a markdown table."""
    if df.empty:
        return "(no results)"
    header = (
        "| VRP_SIZING_BASELINE_SPREAD | Total Net PnL | Max Drawdown (%) | "
        "Peak Portfolio BPR (%) | Closed Trades | 1.0x-Bucket PnL |"
    )
    sep = "|---|---|---|---|---|---|"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['baseline_spread']:.2f} | ${row['total_net_pnl']:,.2f} | "
            f"{row['max_drawdown_pct'] * 100:.2f}% | {row['peak_bpr_pct_of_nav'] * 100:.2f}% | "
            f"{int(row['closed_trades'])} | ${row['skipped_below_baseline_pnl']:,.2f} |"
        )
    return "\n".join(lines)
