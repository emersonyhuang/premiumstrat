# -*- coding: utf-8 -*-
"""
Machine-readable manifest of the 732 canonical-run trades that would need
real option data to reconstruct, plus a coverage check against the one real
historical chain source already in this repo (dolthub cache, 87 tickers).
Read-only: joins existing files, runs no backtest, changes no code.
"""
import sys, json, glob, os
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

df = pd.read_csv('output/analytics/trades_master.csv')
sizing = pd.read_csv('scratchpad/validation_sizing_calls.csv')
df['entry_date'] = df['date'].astype(str)
sizing['as_of_date'] = sizing['as_of_date'].astype(str)
merged = df.merge(sizing, left_on=['ticker', 'entry_date'], right_on=['ticker', 'as_of_date'], how='left')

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
        "ticker": r['ticker'],
        "earnings_date": r['entry_date'],
        "entry_ts": r['entry_ts'],
        "underlying_price_at_entry": r['entry_underlying_price'],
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
        # data-source coverage flags
        "ticker_in_dolthub_cache": r['ticker'] in dolthub_tickers,
        "exact_date_in_dolthub_cache": r['entry_date'] in dolthub_dates.get(r['ticker'], set()),
    }
    manifest.append(entry)

with open('scratchpad/trade_manifest_732.json', 'w') as f:
    json.dump(manifest, f, indent=1, default=str)

n = len(manifest)
ticker_cov = sum(1 for m in manifest if m['ticker_in_dolthub_cache'])
exact_cov = sum(1 for m in manifest if m['exact_date_in_dolthub_cache'])
qty_known = sum(1 for m in manifest if m['quantity_contracts'] is not None)
print(f"Manifest: {n} trades written to trade_manifest_732.json")
print(f"Ticker present in dolthub cache (any date): {ticker_cov}/{n} ({ticker_cov/n*100:.1f}%)")
print(f"EXACT (ticker, earnings_date) present in dolthub cache: {exact_cov}/{n} ({exact_cov/n*100:.1f}%)")
print(f"Quantity (contracts) resolved via sizing-call join: {qty_known}/{n} ({qty_known/n*100:.1f}%)")
print(f"Distinct tickers traded: {df['ticker'].nunique()}")
print(f"Distinct tickers with ANY dolthub coverage: {len(dolthub_tickers & set(df['ticker'].unique()))}")
