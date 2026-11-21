"""
Educational/operational tool only. Not financial advice. Past strategy descriptions
are not guarantees of future performance.

Statistical ticker outlier screen: runs ONE continuous real backtest over a
candidate universe, then flags/removes tickers whose per-trade realized PnL is
STATISTICALLY SIGNIFICANTLY negative (one-sample, one-tailed t-test), rather
than the multi-round "backtest -> drop -> re-test survivors -> repeat" cycle
this project used before (backtest/basket_optimizer.py) -- that cycle required
running the same multi-year window many times over to converge (5-13+ rounds
across a full basket-expansion pass, 3-4+ hours each) and, while each round's
evidence was real, the WHOLE PROCESS was too slow to use as routine, ongoing
maintenance of the tradeable universe.

This tool is a single-pass alternative: one backtest, one statistical test,
done. A ticker with too few closed trades to draw a reliable conclusion either
way (below `min_trades`) is always kept, not assumed good or bad -- the same
"don't decide on weak evidence" principle basket_optimizer.py's majority-of-
years rule was built on, just expressed as a real significance test (which
properly accounts for sample size and variance) instead of a heuristic
re-sampling rule across separate years.
"""
from __future__ import annotations

import pandas as pd
from scipy import stats

import config
from backtest.data_loader import HistoricalDataSource
from backtest.engine import BacktestEngine
from journal.trade_logger import TradeLogger
from risk.friday_roll import EtfPremiumWithRoll
from strategies.etf_premium import EtfPremiumStrategy


def run_single_backtest(
    start: str,
    end: str,
    candidate_tickers: list[str] | None = None,
    starting_net_liq: float = 1_000_000.0,
    cache_dir=None,
) -> pd.DataFrame:
    """
    Runs ONE continuous real backtest over [start, end] (default: a copy of
    the current config.ETF_BASKET), in a fully isolated in-memory journal --
    nothing here touches journal/trades.sqlite3 -- and returns the raw closed
    trades DataFrame (trade_id, underlying, exit_ts, realized_pnl, ...) for
    statistical analysis. This is a single pass, not a multi-round convergence
    loop; callers decide what to do with the result (see compute_ticker_statistics
    / recommend_outliers below). Restores config.ETF_BASKET afterward regardless
    of how this exits.
    """
    original_basket = config.ETF_BASKET
    tickers = list(candidate_tickers) if candidate_tickers is not None else list(config.ETF_BASKET)
    try:
        config.ETF_BASKET = tickers
        ds = HistoricalDataSource(cache_dir)
        with TradeLogger(db_path=":memory:") as logger:
            engine = BacktestEngine(ds, logger, starting_net_liq=starting_net_liq)
            strategy = EtfPremiumStrategy(ds)
            runner = EtfPremiumWithRoll(strategy, mode="backtest")
            trading_days = list(pd.bdate_range(start, end))
            engine.run(runner, trading_days)
            trades_df = logger.get_trades(mode="backtest")
    finally:
        config.ETF_BASKET = original_basket
    return trades_df


def compute_ticker_statistics(trades_df: pd.DataFrame, min_trades: int = 15) -> pd.DataFrame:
    """
    Per-ticker statistics from a single backtest's closed trades: trade count,
    mean/std of realized_pnl per trade, a one-sample t-statistic, and a
    one-tailed p-value testing H0: mean PnL >= 0 vs H1: mean PnL < 0 (i.e. "is
    this ticker's per-trade PnL statistically distinguishable from zero-or-
    better, in the negative direction"). `sufficient_sample` flags whether
    count >= min_trades -- tickers below that are never treated as reliably
    good or bad regardless of their p-value.

    A ticker needs at least 2 closed trades with nonzero variance for a t-test
    to be defined; anything else gets NaN statistics (sufficient_sample will
    also be False for any ticker below min_trades, so these can never be
    recommended for removal -- see recommend_outliers). Returns one row per
    ticker with >= 1 closed trade, sorted by mean_pnl ascending (worst first).
    """
    columns = ["ticker", "count", "mean_pnl", "std_pnl", "t_stat", "p_value_negative", "sufficient_sample"]
    closed = trades_df[trades_df["exit_ts"].notna()] if not trades_df.empty else trades_df
    if closed.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for ticker, group in closed.groupby("underlying"):
        pnl = group["realized_pnl"].astype(float)
        count = int(pnl.shape[0])
        mean_pnl = float(pnl.mean())
        std_pnl = float(pnl.std()) if count > 1 else float("nan")

        if count >= 2 and std_pnl > 0:
            t_stat, p_two_tailed = stats.ttest_1samp(pnl, popmean=0.0)
            t_stat = float(t_stat)
            # One-tailed p-value for H1: mean < 0. When t_stat < 0 (sample mean
            # negative), halving the two-tailed p-value gives the probability
            # mass in the negative tail. When t_stat >= 0, the ticker shows no
            # sign of being negative at all, so the correct one-tailed p-value
            # for "is it negative" is large (1 - two_tailed/2), not small.
            p_value_negative = (p_two_tailed / 2.0) if t_stat < 0 else (1.0 - p_two_tailed / 2.0)
        else:
            t_stat, p_value_negative = float("nan"), float("nan")

        rows.append(
            {
                "ticker": ticker,
                "count": count,
                "mean_pnl": mean_pnl,
                "std_pnl": std_pnl,
                "t_stat": t_stat,
                "p_value_negative": p_value_negative,
                "sufficient_sample": count >= min_trades,
            }
        )

    return pd.DataFrame(rows).sort_values("mean_pnl").reset_index(drop=True)


def recommend_outliers(stats_df: pd.DataFrame, p_threshold: float = 0.10) -> tuple[list[str], list[str]]:
    """
    Splits compute_ticker_statistics' output into (keep, drop) ticker lists. A
    ticker is only recommended for dropping if ALL of:
      - it has a sufficient sample (count >= min_trades, set when stats_df
        was built) -- not enough evidence otherwise, kept by default;
      - its mean PnL is negative;
      - its one-tailed p-value (H1: mean < 0) is below p_threshold.
    Never recommends dropping a ticker on the strength of a small sample or a
    negative-but-not-significant result -- mirrors the same "real, repeated
    evidence required" discipline as backtest/basket_optimizer.py's
    majority-of-years rule, just via a proper significance test in one pass.
    """
    keep, drop = [], []
    for _, row in stats_df.iterrows():
        ticker = row["ticker"]
        if not row["sufficient_sample"] or pd.isna(row["p_value_negative"]):
            keep.append(ticker)
            continue
        if row["mean_pnl"] < 0 and row["p_value_negative"] < p_threshold:
            drop.append(ticker)
        else:
            keep.append(ticker)
    return keep, drop


def format_stats_markdown(df: pd.DataFrame) -> str:
    """Renders compute_ticker_statistics' output as a markdown table."""
    if df.empty:
        return "(no results)"
    header = "| Ticker | Trades | Mean PnL/Trade | Std Dev | t-stat | p(negative) | Sufficient Sample |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for _, row in df.iterrows():
        p_str = f"{row['p_value_negative']:.4f}" if pd.notna(row["p_value_negative"]) else "n/a"
        t_str = f"{row['t_stat']:.2f}" if pd.notna(row["t_stat"]) else "n/a"
        lines.append(
            f"| {row['ticker']} | {int(row['count'])} | ${row['mean_pnl']:,.2f} | "
            f"${row['std_pnl']:,.2f} | {t_str} | {p_str} | {'yes' if row['sufficient_sample'] else 'no'} |"
        )
    return "\n".join(lines)
