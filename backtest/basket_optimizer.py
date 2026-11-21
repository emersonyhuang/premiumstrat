"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Systematic, multi-window ETF_BASKET ticker attribution: runs the same ETF
Premium backtest once per (start, end) window over a candidate ticker universe
(each window in a fully isolated in-memory trade journal -- nothing here
touches journal/trades.sqlite3), aggregates each ticker's total realized PnL
and win/loss record across ALL windows, and recommends which tickers to keep
vs drop.

Why multi-window, not a single backtest: a ticker that looks like a clear
outlier in one window can look completely different in another -- this
project's own FXI/SLV episode (badly negative over one quarter, solidly fine
over a full year) and its mirror image with XBI/XOP/EWZ/UNG (negative in BOTH
a quarter and a full year, and dropping them roughly doubled full-year profit)
are real precedents from this same codebase. A single-window elimination pass
just curve-fits the basket to whichever regime happened to be sampled. This
tool's default elimination rule requires a ticker to be net-negative AND
net-negative in a strict MAJORITY of the windows it actually traded in before
recommending it be dropped -- a single bad regime for an otherwise-fine ticker
will not get it removed. It never adds a ticker on its own; it only reports
attribution and a keep/drop recommendation for tickers you already fed it as
candidates. It recommends -- config.ETF_BASKET must still be edited by hand
(or by the caller) to act on it.
"""
from __future__ import annotations

import pandas as pd

import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from backtest.report import compute_pnl_by_underlying
from journal.trade_logger import TradeLogger
from risk.friday_roll import EtfPremiumWithRoll
from strategies.etf_premium import EtfPremiumStrategy


def _run_one_window(start: str, end: str, starting_net_liq: float, cache_dir=None) -> pd.DataFrame:
    """Returns compute_pnl_by_underlying's per-ticker DataFrame for one window's real backtest."""
    ds = HistoricalDataSource(cache_dir)
    with TradeLogger(db_path=":memory:") as logger:
        engine = BacktestEngine(ds, logger, starting_net_liq=starting_net_liq)
        strategy = EtfPremiumStrategy(ds)
        runner = EtfPremiumWithRoll(strategy, mode="backtest")
        trading_days = list(pd.bdate_range(start, end))
        engine.run(runner, trading_days)
        trades_df = logger.get_trades(mode="backtest")
    return compute_pnl_by_underlying(trades_df)


def run_multi_window_attribution(
    windows: list[tuple[str, str]],
    candidate_tickers: list[str] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs one full backtest per (start, end) window in `windows`, over
    `candidate_tickers` (defaults to a copy of the current config.ETF_BASKET),
    and returns one row per candidate ticker with:
      - total_pnl: summed realized PnL across every window
      - total_trades: summed closed-trade count across all windows
      - windows_tested: how many windows this ticker had >= 1 closed trade in
        (a window with zero trades for this ticker counts toward neither
        windows_tested, windows_positive, nor windows_negative)
      - windows_positive / windows_negative: count of windows where this
        ticker's own per-window total_pnl was > 0 / < 0
      - mean_pnl_per_trade: total_pnl / total_trades (nan if total_trades == 0)

    Sorted by total_pnl ascending, so the worst aggregate performers surface
    first. Restores config.ETF_BASKET afterward regardless of how this exits.
    """
    if not windows:
        raise ValueError("windows must be a non-empty list of (start, end) tuples")

    original_basket = config.ETF_BASKET
    tickers = list(candidate_tickers) if candidate_tickers is not None else list(config.ETF_BASKET)
    per_window_frames = []
    try:
        config.ETF_BASKET = tickers
        for start, end in windows:
            df = _run_one_window(start, end, starting_net_liq, cache_dir)
            per_window_frames.append(df.set_index("underlying"))
    finally:
        config.ETF_BASKET = original_basket

    rows = []
    for ticker in tickers:
        total_pnl = 0.0
        total_trades = 0
        windows_tested = 0
        windows_positive = 0
        windows_negative = 0
        for df in per_window_frames:
            if ticker not in df.index:
                continue
            pnl = float(df.loc[ticker, "total_pnl"])
            count = int(df.loc[ticker, "count"])
            if count <= 0:
                continue
            windows_tested += 1
            total_trades += count
            total_pnl += pnl
            if pnl > 0:
                windows_positive += 1
            elif pnl < 0:
                windows_negative += 1

        rows.append(
            {
                "ticker": ticker,
                "total_pnl": total_pnl,
                "total_trades": total_trades,
                "windows_tested": windows_tested,
                "windows_positive": windows_positive,
                "windows_negative": windows_negative,
                "mean_pnl_per_trade": (total_pnl / total_trades) if total_trades > 0 else float("nan"),
            }
        )

    return pd.DataFrame(rows).sort_values("total_pnl").reset_index(drop=True)


def recommend_basket(attribution: pd.DataFrame, min_windows_tested: int = 2) -> tuple[list[str], list[str]]:
    """
    Splits `attribution` (from run_multi_window_attribution) into (keep, drop)
    ticker lists. A ticker is recommended for dropping only if ALL of:
      - it was tested (>= 1 closed trade) in at least `min_windows_tested`
        windows -- guards against a one-window sample driving the decision;
        a ticker tested in fewer windows than this is always kept, since there
        isn't enough evidence yet either way, not because it's assumed good;
      - its total_pnl summed across every window it traded in is negative;
      - it was net-negative in a strict MAJORITY of the windows it traded in
        (not just one bad window out of several).
    This mirrors, as an explicit and repeatable rule, the same reasoning this
    project has applied by hand each time so far (see this module's docstring)
    -- it never removes a ticker on the strength of a single bad window.
    """
    keep, drop = [], []
    for _, row in attribution.iterrows():
        ticker = row["ticker"]
        if row["windows_tested"] < min_windows_tested:
            keep.append(ticker)
            continue
        is_net_negative = row["total_pnl"] < 0
        is_majority_negative = row["windows_negative"] > row["windows_tested"] / 2
        if is_net_negative and is_majority_negative:
            drop.append(ticker)
        else:
            keep.append(ticker)
    return keep, drop


def format_attribution_markdown(df: pd.DataFrame) -> str:
    """Renders run_multi_window_attribution's output as a markdown table."""
    if df.empty:
        return "(no results)"
    header = "| Ticker | Total PnL (all windows) | Trades | Windows Tested | Windows +/- | Mean PnL/Trade |"
    sep = "|---|---|---|---|---|---|"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['ticker']} | ${row['total_pnl']:,.2f} | {int(row['total_trades'])} | "
            f"{int(row['windows_tested'])} | {int(row['windows_positive'])}/{int(row['windows_negative'])} | "
            f"${row['mean_pnl_per_trade']:,.2f} |"
        )
    return "\n".join(lines)
