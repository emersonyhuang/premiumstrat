# -*- coding: utf-8 -*-
"""
Same as build_trade_manifest.py, but sourced from the POST-FIX instrumented
run's own output (validation_instrumented_trades.csv / validation_sizing_
calls.csv) instead of the pre-fix output/analytics/trades_master.csv --
needed to re-run the entry/exit realism split against the corrected exit-
pricing code (2026-09-01 fix) rather than the stale pre-fix trade set.
"""
import sys, json, glob, os
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

df = pd.read_csv('scratchpad/validation_instrumented_trades.csv')
sizing = pd.read_csv('scratchpad/validation_sizing_calls.csv')
df['entry_date'] = pd.to_datetime(df['entry_ts']).dt.date.astype(str)
sizing['as_of_date'] = sizing['as_of_date'].astype(str)
merged = df.merge(sizing, left_on=['underlying', 'entry_date'], right_on=['ticker', 'as_of_date'], how='left')

dolthub_tickers = {os.path.basename(fp).replace('.csv', '') for fp in glob.glob('backtest/_cache/dolthub_chains/*.csv')}
dolthub_dates = {}
for fp in glob.glob('backtest/_cache/dolthub_chains/*.csv'):
    t = os.path.basename(fp).replace('.csv', '')
    d = pd.read_csv(fp)
    dolthub_dates[t] = set(d['date'].astype(str))

manifest = []
for _, r in merged.iterrows():
    strikes = json.loads(r['strikes']) if isinstance(r['strikes'], str) else []
    is_ic = r['structure'] == 'iron_condor'
    entry = {
        "trade_id": r['trade_id'],
        "ticker": r['underlying'],
        "earnings_date": r['entry_date'],
        "entry_ts": r['entry_ts'],
        "expiration": r['expiration'],
        "structure": r['structure'],
        "call_strike": strikes[0] if len(strikes) > 0 else None,
        "put_strike": strikes[1] if len(strikes) > 1 else None,
        "wing_call_strike": strikes[2] if is_ic and len(strikes) > 2 else None,
        "wing_put_strike": strikes[3] if is_ic and len(strikes) > 3 else None,
        "quantity_contracts": int(r['final_qty']) if pd.notna(r.get('final_qty')) else None,
        "credit_received": r['credit_received'],
        "bpr": r['bpr'],
        "exit_ts": r['exit_ts'],
        "exit_reason": r['exit_reason'],
        "realized_pnl": r['realized_pnl'],
        "ticker_in_dolthub_cache": r['underlying'] in dolthub_tickers,
        "exact_date_in_dolthub_cache": r['entry_date'] in dolthub_dates.get(r['underlying'], set()),
    }
    manifest.append(entry)

with open('scratchpad/trade_manifest_732_postfix.json', 'w') as f:
    json.dump(manifest, f, indent=1, default=str)

n = len(manifest)
qty_known = sum(1 for m in manifest if m['quantity_contracts'] is not None)
print(f"Manifest (post-fix): {n} trades written to trade_manifest_732_postfix.json")
print(f"Quantity resolved via sizing-call join: {qty_known}/{n} ({qty_known/n*100:.1f}%)")
