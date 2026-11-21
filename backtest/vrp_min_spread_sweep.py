"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Parameter sweep over config.VRP_SIZING_MIN_TRADEABLE_SPREAD: runs the same ETF
Premium backtest window once per candidate floor (each in a fully isolated
in-memory trade journal -- nothing here touches journal/trades.sqlite3), and
reports total realized PnL, max drawdown (% of NAV), peak portfolio BPR
utilization, and closed trade count for each.

Motivation: a real 2024 full-year ETF_BASKET backtest (run_id 0bc0c789fbeb)
showed the size_multiplier==1.0 bucket -- every trade entered on a VRP_Spread
between 0 and VRP_SIZING_BASELINE_SPREAD -- alone responsible for -$81,479 of
the run's -$71,888 net loss, while every bucket with a spread already above
VRP_SIZING_BASELINE_SPREAD was net profitable except a small 7-trade 1.5x
sample. VRP_SIZING_BASELINE_SPREAD itself only controls when the multiplier
starts scaling past 1.0x -- it does not gate entry -- so raising it cannot fix
this bucket. VRP_SIZING_MIN_TRADEABLE_SPREAD (see compute_size_multiplier in
risk/vrp_sizing.py) is the actual entry gate: raising it above 0 requires a
larger minimum edge before a trade is taken at all. This sweep tests, with a
real re-run per candidate rather than assumption, whether raising that floor
actually improves results.

Uses a short, consistent window by design -- candidates only need to be
comparable to each other, and the 15-ticker ETF_BASKET is too slow (~5+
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
    min_tradeable_spread: float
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
        min_tradeable_spread=config.VRP_SIZING_MIN_TRADEABLE_SPREAD,
        total_net_pnl=summary["realized_pnl_total"],
        max_drawdown_pct=max_dd_pct,
        peak_bpr_pct_of_nav=summary["peak_portfolio_bpr_pct_of_nav"],
        closed_trades=summary["closed_trades"],
    )


def run_vrp_min_spread_sweep(
    start: str,
    end: str,
    floors: list[float] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per VRP_SIZING_MIN_TRADEABLE_SPREAD candidate
    (default: 0.00 through 0.04 in steps of 0.005, all comfortably below the
    default VRP_SIZING_BASELINE_SPREAD of 0.05 per config.py's validation),
    restoring config.VRP_SIZING_MIN_TRADEABLE_SPREAD and
    ETF_DYNAMIC_SIZING_ENABLED afterward regardless of how the sweep exits.
    Returns a DataFrame sorted by min_tradeable_spread.
    """
    if floors is None:
        floors = [round(0.005 * i, 3) for i in range(9)]  # 0.000 .. 0.040

    original_floor = config.VRP_SIZING_MIN_TRADEABLE_SPREAD
    original_dynamic_sizing = config.ETF_DYNAMIC_SIZING_ENABLED
    results = []
    try:
        config.ETF_DYNAMIC_SIZING_ENABLED = True  # only matters when this is on
        for floor in floors:
            config.VRP_SIZING_MIN_TRADEABLE_SPREAD = floor
            results.append(_run_one_backtest(start, end, starting_net_liq, cache_dir))
    finally:
        config.VRP_SIZING_MIN_TRADEABLE_SPREAD = original_floor
        config.ETF_DYNAMIC_SIZING_ENABLED = original_dynamic_sizing

    df = pd.DataFrame([r.__dict__ for r in results]).sort_values("min_tradeable_spread").reset_index(drop=True)
    return df


def format_sweep_markdown(df: pd.DataFrame) -> str:
    """Renders run_vrp_min_spread_sweep's output as a markdown table."""
    if df.empty:
        return "(no results)"
    header = "| VRP_SIZING_MIN_TRADEABLE_SPREAD | Total Net PnL | Max Drawdown (%) | Peak Portfolio BPR (%) | Closed Trades |"
    sep = "|---|---|---|---|---|"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['min_tradeable_spread']:.3f} | ${row['total_net_pnl']:,.2f} | "
            f"{row['max_drawdown_pct'] * 100:.2f}% | {row['peak_bpr_pct_of_nav'] * 100:.2f}% | "
            f"{int(row['closed_trades'])} |"
        )
    return "\n".join(lines)
