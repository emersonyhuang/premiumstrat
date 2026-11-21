# -*- coding: utf-8 -*-
"""
Concentration + temporal walk-forward check for the exploratory-floor
counterfactual (floor-ON canonical run, run_id a1ab7f5b37ed, 732 trades vs.
floor-OFF counterfactual run, run_id 9863bc6e4596, 142 trades -- see MEMORY
earnings_premium_exploratory_floor_counterfactual.md). Read-only: joins two
already-completed backtest runs already sitting in journal/trades.sqlite3,
does not re-run anything or touch production code.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from journal.trade_logger import TradeLogger


def metrics(df):
    n = len(df)
    if n == 0:
        return dict(n=0, total_pnl=0, win_rate=float("nan"), pf=float("nan"), sharpe=float("nan"),
                     avg_pnl=float("nan"), avg_ret_on_bpr=float("nan"), max_dd=float("nan"), worst=float("nan"))
    pnl = df["realized_pnl"].astype(float)
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    pf = wins / losses if losses > 0 else float("inf")
    sharpe = pnl.mean() / pnl.std(ddof=1) if n > 1 and pnl.std(ddof=1) > 0 else float("nan")
    ret_on_bpr = (pnl / df["bpr"].astype(float).replace(0, np.nan))
    cum = pnl.cumsum()
    running_max = cum.cummax()
    dd = (cum - running_max)
    return dict(
        n=n, total_pnl=round(pnl.sum(), 0), win_rate=round((pnl > 0).mean(), 4),
        pf=round(pf, 2) if pf != float("inf") else "inf",
        sharpe_per_trade=round(sharpe, 4), avg_pnl=round(pnl.mean(), 1),
        avg_ret_on_bpr=round(ret_on_bpr.mean(), 4), max_drawdown=round(dd.min(), 0),
        worst_trade=round(pnl.min(), 0),
    )


with TradeLogger() as logger:
    floor_on = logger.get_trades(run_id="a1ab7f5b37ed")
    floor_off = logger.get_trades(run_id="9863bc6e4596")

floor_on = floor_on[floor_on["exit_ts"].notna()].copy()
floor_off = floor_off[floor_off["exit_ts"].notna()].copy()
for df in (floor_on, floor_off):
    df["realized_pnl"] = df["realized_pnl"].astype(float)
    df["entry_ts"] = pd.to_datetime(df["entry_ts"])
    df["quarter"] = df["entry_ts"].dt.to_period("Q").astype(str)

print("=== FULL-PERIOD METRICS ===")
print("floor ON (732):", metrics(floor_on))
print("floor OFF (142):", metrics(floor_off))

print("\n=== CONCENTRATION CHECK (floor OFF, 142 trades) ===")
sorted_pnl = floor_off["realized_pnl"].sort_values(ascending=False).reset_index(drop=True)
total = sorted_pnl.sum()
for topn in (5, 10, 20):
    share = sorted_pnl.head(topn).sum() / total
    print(f"  top {topn} trades: {share*100:.1f}% of total P&L (n={len(sorted_pnl)})")
print(f"  single best trade: {sorted_pnl.iloc[0]:.0f} ({sorted_pnl.iloc[0]/total*100:.1f}% of total)")
# Sharpe with best trade removed
without_best = floor_off.drop(floor_off["realized_pnl"].idxmax())
print(f"  Sharpe with best trade removed: {metrics(without_best)['sharpe_per_trade']} (vs {metrics(floor_off)['sharpe_per_trade']} with it)")
without_best5 = floor_off.drop(floor_off.nlargest(5, "realized_pnl").index)
print(f"  Sharpe with best 5 trades removed: {metrics(without_best5)['sharpe_per_trade']}")

print("\n=== CONCENTRATION CHECK (floor ON, 732 trades, for comparison) ===")
sorted_pnl_on = floor_on["realized_pnl"].sort_values(ascending=False).reset_index(drop=True)
total_on = sorted_pnl_on.sum()
for topn in (5, 10, 20):
    share = sorted_pnl_on.head(topn).sum() / total_on
    print(f"  top {topn} trades: {share*100:.1f}% of total P&L (n={len(sorted_pnl_on)})")

print("\n=== TEMPORAL WALK-FORWARD (by quarter, independently computed per period) ===")
quarters = sorted(set(floor_on["quarter"]) | set(floor_off["quarter"]))
rows = []
for q in quarters:
    on_q = floor_on[floor_on["quarter"] == q]
    off_q = floor_off[floor_off["quarter"] == q]
    m_on, m_off = metrics(on_q), metrics(off_q)
    rows.append({"quarter": q, "on_n": m_on["n"], "on_sharpe": m_on.get("sharpe_per_trade"), "on_pf": m_on.get("pf"),
                 "off_n": m_off["n"], "off_sharpe": m_off.get("sharpe_per_trade"), "off_pf": m_off.get("pf")})
wf_df = pd.DataFrame(rows)
print(wf_df.to_string(index=False))
wf_df.to_csv("scratchpad/floor_walkforward_by_quarter.csv", index=False)

print("\n=== OVERLAP CHECK: how much do the two trade sets actually share? ===")
on_keys = set(zip(floor_on["underlying"], floor_on["entry_ts"].dt.date.astype(str)))
off_keys = set(zip(floor_off["underlying"], floor_off["entry_ts"].dt.date.astype(str)))
shared = on_keys & off_keys
print(f"floor-OFF trades also present (same ticker+entry date) in floor-ON set: {len(shared)}/{len(off_keys)}")
print(f"floor-OFF-only trades (never appear in floor-ON at all): {len(off_keys - on_keys)}")
