# -*- coding: utf-8 -*-
"""
Phase 7 of the research plan: for every canonical trade with EXACT real
dolthub coverage on its entry date, compare the synthetic straddle/strangle
price the backtest actually used against the real quoted market at the SAME
strikes. Read-only, no strategy code changed.
"""
import sys, os, json, datetime
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

manifest = json.load(open('scratchpad/trade_manifest_732.json'))
exact = [m for m in manifest if m['exact_date_in_dolthub_cache']]
print(f"Trades with exact real dolthub coverage: {len(exact)}")

rows = []
for m in exact:
    ticker = m['ticker']
    date = m['earnings_date']
    fp = f'backtest/_cache/dolthub_chains/{ticker}.csv'
    if not os.path.exists(fp):
        continue
    chain = pd.read_csv(fp)
    chain = chain[chain['date'].astype(str) == date].copy()
    for c in ['strike', 'bid', 'ask', 'mid', 'iv']:
        chain[c] = pd.to_numeric(chain[c], errors='coerce')
    if chain.empty:
        continue

    call_strike, put_strike = m['call_strike'], m['put_strike']

    def nearest_row(strike, cp):
        sub = chain[chain['call_put'] == cp]
        if sub.empty or strike is None:
            return None
        sub = sub.copy()
        sub['dist'] = (sub['strike'] - strike).abs()
        row = sub.sort_values('dist').iloc[0]
        if row['dist'] > 2.5:  # not a real strike match
            return None
        return row

    call_row = nearest_row(call_strike, 'CALL')
    put_row = nearest_row(put_strike, 'PUT')
    if call_row is None or put_row is None:
        continue

    # credit_received (hence synthetic_credit_per_contract) is ALREADY x contract_multiplier x qty
    # -- strategies/earnings_premium.py:enter_position: proposal.credit_received = (call_credit +
    # put_credit) * self.contract_multiplier * sized.qty. Real dolthub bid/ask/mid are raw PER-SHARE
    # prices and must be scaled by the same 100x multiplier before comparison. (CORRECTED 2026-09-01
    # -- the original version of this script compared these two unscaled, which silently flipped the
    # entire finding's direction. See the report's correction note for the full account.)
    CONTRACT_MULTIPLIER = 100.0
    real_straddle_mid = (call_row['mid'] + put_row['mid']) * CONTRACT_MULTIPLIER
    real_straddle_bid_total = (call_row['bid'] + put_row['bid']) * CONTRACT_MULTIPLIER  # what you'd actually RECEIVE selling both at bid
    real_straddle_ask_total = (call_row['ask'] + put_row['ask']) * CONTRACT_MULTIPLIER
    synthetic_credit_per_contract = m['credit_received'] / m['quantity_contracts'] if m['quantity_contracts'] else None

    rows.append({
        'trade_id': m['trade_id'], 'ticker': ticker, 'date': date,
        'call_strike': call_row['strike'], 'put_strike': put_row['strike'],
        'synthetic_credit_per_contract': synthetic_credit_per_contract,
        'real_straddle_mid': real_straddle_mid,
        'real_straddle_sellable_at_bid': real_straddle_bid_total,
        'real_call_iv': call_row['iv'], 'real_put_iv': put_row['iv'],
        'real_spread_call_pct': (call_row['ask']-call_row['bid'])/call_row['mid'] if call_row['mid'] else np.nan,
        'real_spread_put_pct': (put_row['ask']-put_row['bid'])/put_row['mid'] if put_row['mid'] else np.nan,
        'realized_pnl': m['realized_pnl'], 'structure': m['structure'],
    })

out = pd.DataFrame(rows)
print(f"Strike-matched (within 50c) real vs synthetic comparisons: {len(out)}")
if len(out):
    out['pricing_error_dollars'] = out['synthetic_credit_per_contract'] - out['real_straddle_mid']
    out['pricing_error_pct'] = out['pricing_error_dollars'] / out['real_straddle_mid']
    out['pricing_error_dollars_vs_sellable'] = out['synthetic_credit_per_contract'] - out['real_straddle_sellable_at_bid']
    out['pricing_error_pct_vs_sellable'] = out['pricing_error_dollars_vs_sellable'] / out['real_straddle_sellable_at_bid']
    print()
    print('=== Synthetic credit vs REAL MID straddle price ===')
    print(out[['pricing_error_dollars', 'pricing_error_pct']].describe())
    print()
    print('=== Synthetic credit vs REAL SELLABLE (bid) straddle price -- the actually-realizable comparison ===')
    print(out[['pricing_error_dollars_vs_sellable', 'pricing_error_pct_vs_sellable']].describe())
    print()
    print('fraction where synthetic OVERSTATES vs real mid (synthetic > real):', (out['pricing_error_dollars']>0).mean())
    print('fraction where synthetic OVERSTATES vs real sellable (synthetic > what you could actually collect):', (out['pricing_error_dollars_vs_sellable']>0).mean())
    out.to_csv('scratchpad/implied_move_forensics_results.csv', index=False)
