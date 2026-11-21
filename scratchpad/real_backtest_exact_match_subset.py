# -*- coding: utf-8 -*-
"""
The real backtest recommended after the onclickmedia pull: for the 80 trades
where the strategy's assumed next-day expiration genuinely existed as a real
listed contract (confirmed via a real EOD snapshot on both the entry AND exit
date containing that exact expiration), reconstruct entry/exit P&L entirely
from real quoted bid/ask -- zero synthetic pricing anywhere in this run.

Not a re-run of the backtest engine -- a direct real-data reconstruction of
each trade's economics, computed the same way scratchpad/entry_exit_realism_
split.py did, but restricted to the subset where BOTH entry and exit are
verified-real (that script's Scenario C, on the correct trade set this time)
and using onclickmedia (richer schema: real OI/volume too, captured here as
a liquidity-feasibility byproduct) instead of DoltHub.

Two pricing conventions reported side by side, as throughout this research
program: conservative (sell at real bid, buy back at real ask) and mid
(sell/buy at real mid) -- the gap between them IS the execution-friction
question this whole project has been trying to answer.
"""
import sys, os, json
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

manifest = json.load(open('scratchpad/trade_manifest_732_postfix.json'))
STRIKE_TOL = 2.5


def load_snapshot(ticker, date, expiration_dte):
    fp = f'backtest/_cache/onclickmedia_chains/{ticker}.csv'
    if not os.path.exists(fp):
        return None
    df = pd.read_csv(fp)
    if df.empty:
        return None
    sub = df[(df['date'].astype(str) == date) & (df['dte'] == expiration_dte)].copy()
    if sub.empty:
        return None
    for c in ['strike', 'bid', 'ask', 'mid', 'open_interest', 'volume']:
        sub[c] = pd.to_numeric(sub[c], errors='coerce')
    return sub


def nearest_row(chain, strike, cp):
    if chain is None or strike is None:
        return None
    sub = chain[chain['call_put'] == cp]
    if sub.empty:
        return None
    sub = sub.copy()
    sub['dist'] = (sub['strike'] - strike).abs()
    row = sub.sort_values('dist').iloc[0]
    return row if row['dist'] <= STRIKE_TOL else None


rows = []
for m in manifest:
    t = m['ticker']
    if not t or not isinstance(t, str):
        continue
    entry_date = m['earnings_date']
    exit_date = str(m['exit_ts'])[:10] if m['exit_ts'] else None
    exp = m.get('expiration')
    if not entry_date or not exit_date or not exp:
        continue
    entry_dte = (pd.to_datetime(exp) - pd.to_datetime(entry_date)).days
    exit_dte = (pd.to_datetime(exp) - pd.to_datetime(exit_date)).days

    entry_chain = load_snapshot(t, entry_date, entry_dte)
    exit_chain = load_snapshot(t, exit_date, exit_dte)
    if entry_chain is None or exit_chain is None:
        continue  # not in the exact-match-both-sides subset

    is_ic = m['structure'] == 'iron_condor'
    call_strike, put_strike = m['call_strike'], m['put_strike']
    wing_call, wing_put = m.get('wing_call_strike'), m.get('wing_put_strike')

    entry_call = nearest_row(entry_chain, call_strike, 'CALL')
    entry_put = nearest_row(entry_chain, put_strike, 'PUT')
    exit_call = nearest_row(exit_chain, call_strike, 'CALL')
    exit_put = nearest_row(exit_chain, put_strike, 'PUT')
    if entry_call is None or entry_put is None or exit_call is None or exit_put is None:
        continue  # strike not in the real chain within tolerance

    entry_wing_call = entry_wing_put = exit_wing_call = exit_wing_put = None
    if is_ic:
        entry_wing_call = nearest_row(entry_chain, wing_call, 'CALL')
        entry_wing_put = nearest_row(entry_chain, wing_put, 'PUT')
        exit_wing_call = nearest_row(exit_chain, wing_call, 'CALL')
        exit_wing_put = nearest_row(exit_chain, wing_put, 'PUT')
        if any(x is None for x in (entry_wing_call, entry_wing_put, exit_wing_call, exit_wing_put)):
            continue

    qty = m['quantity_contracts'] or 1
    CM = 100.0

    # Conservative: sell at bid, buy back at ask
    entry_credit_cons = (entry_call['bid'] + entry_put['bid'])
    exit_cost_cons = (exit_call['ask'] + exit_put['ask'])
    # Mid: both legs at mid
    entry_credit_mid = (entry_call['mid'] + entry_put['mid'])
    exit_cost_mid = (exit_call['mid'] + exit_put['mid'])
    if is_ic:
        entry_credit_cons -= (entry_wing_call['ask'] + entry_wing_put['ask'])
        exit_cost_cons -= (exit_wing_call['bid'] + exit_wing_put['bid'])
        entry_credit_mid -= (entry_wing_call['mid'] + entry_wing_put['mid'])
        exit_cost_mid -= (exit_wing_call['mid'] + exit_wing_put['mid'])

    pnl_cons = (entry_credit_cons - exit_cost_cons) * CM * qty
    pnl_mid = (entry_credit_mid - exit_cost_mid) * CM * qty

    rows.append({
        'trade_id': m['trade_id'], 'ticker': t, 'entry_date': entry_date, 'exit_date': exit_date,
        'structure': m['structure'], 'qty': qty,
        'synthetic_realized_pnl': m['realized_pnl'],
        'real_pnl_conservative': round(pnl_cons, 2), 'real_pnl_mid': round(pnl_mid, 2),
        'entry_call_oi': entry_call['open_interest'], 'entry_put_oi': entry_put['open_interest'],
        'entry_call_vol': entry_call['volume'], 'entry_put_vol': entry_put['volume'],
    })

out = pd.DataFrame(rows)
print(f"Trades with BOTH entry and exit verified real (exact expiration, exact strikes within ${STRIKE_TOL}): {len(out)}")
out.to_csv('scratchpad/real_backtest_exact_match_results.csv', index=False)


def summarize(pnl_series, label):
    n = len(pnl_series)
    if n == 0:
        print(f"{label}: n=0")
        return
    wins = pnl_series[pnl_series > 0].sum()
    losses = -pnl_series[pnl_series < 0].sum()
    pf = wins / losses if losses > 0 else float('inf')
    sharpe = pnl_series.mean() / pnl_series.std(ddof=1) if n > 1 and pnl_series.std(ddof=1) > 0 else float('nan')
    downside = pnl_series[pnl_series < 0]
    dd_dev = downside.std(ddof=1) if len(downside) > 1 else float('nan')
    sortino = pnl_series.mean() / dd_dev if dd_dev and dd_dev > 0 else float('nan')
    win_rate = (pnl_series > 0).mean()
    print(f"{label}: n={n}  total_pnl=${pnl_series.sum():,.0f}  avg=${pnl_series.mean():,.0f}  "
          f"win_rate={win_rate*100:.1f}%  PF={pf:.2f}  Sharpe={sharpe:.3f}  Sortino={sortino:.3f}")


if len(out):
    print()
    summarize(out['synthetic_realized_pnl'], "SYNTHETIC (original canonical backtest, same 80 trades)")
    summarize(out['real_pnl_conservative'], "REAL, conservative (sell@bid, buy back@ask)")
    summarize(out['real_pnl_mid'], "REAL, mid (sell@mid, buy back@mid)")

    print()
    print("=== Liquidity snapshot (real OI/volume, first time available) ===")
    print(out[['entry_call_oi', 'entry_put_oi', 'entry_call_vol', 'entry_put_vol']].describe())
    zero_oi_both_legs = ((out['entry_call_oi'].fillna(0) == 0) & (out['entry_put_oi'].fillna(0) == 0)).sum()
    print(f"\nTrades where BOTH legs show zero real open interest at entry: {zero_oi_both_legs} / {len(out)} ({zero_oi_both_legs/len(out)*100:.1f}%)")
