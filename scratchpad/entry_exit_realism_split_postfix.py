# -*- coding: utf-8 -*-
"""
Entry/exit realism split (report Phase 6 of "Can the Edge Be Measured?"):
  A. Real historical entry price + current (synthetic-backtest) exit assumption
  B. Current (synthetic-backtest) entry assumption + real historical exit price
  C. Real entry + real exit
For every trade with the relevant real dolthub coverage. Read-only -- derives
everything from trades_master.csv, the manifest, and the dolthub cache; no
backtest re-run, no strategy code touched.

Mechanics: for a credit strategy, realized_pnl (as actually booked) =
credit_received (synthetic entry) - exit_cost (synthetic exit, implicit).
So exit_cost_synthetic = credit_received - realized_pnl, recoverable without
re-deriving the backtest's own exit logic. Real entry credit and real exit
cost are computed by matching strikes (within $2.50) in the real dolthub
chain on the entry date and exit date respectively, mirroring
implied_move_forensics.py's approach -- SELL side (bid, receive-side realism)
for entry, BUY side (ask, pay-side realism) for exit, plus MID as the
non-conservative reference for both.
"""
import sys, os, json
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

manifest = json.load(open('scratchpad/trade_manifest_732_postfix.json'))
trades = pd.read_csv('scratchpad/validation_instrumented_trades.csv')
trades['trade_id_key'] = trades['trade_id']

STRIKE_TOL = 2.5
# credit_received (and hence synthetic_credit_per_contract / synthetic_exit_cost_per_contract
# derived from it below) is ALREADY multiplied by contract_multiplier * qty -- confirmed via
# strategies/earnings_premium.py:enter_position: proposal.credit_received = (call_credit +
# put_credit) * self.contract_multiplier * sized.qty. Real dolthub bid/ask/mid are raw PER-SHARE
# option prices and must be scaled by the same contract_multiplier before comparison, or every
# "real vs synthetic" comparison in this script is off by ~100x. (Caught 2026-09-01 after this
# exact bug produced an impossible 100%-win-rate Scenario B result -- see the report's correction
# note for the full account; this comment exists so it's never silently reintroduced.)
CONTRACT_MULTIPLIER = 100.0


def load_chain_for(ticker, date):
    fp = f'backtest/_cache/dolthub_chains/{ticker}.csv'
    if not os.path.exists(fp):
        return None
    chain = pd.read_csv(fp)
    chain = chain[chain['date'].astype(str) == date].copy()
    if chain.empty:
        return None
    for c in ['strike', 'bid', 'ask', 'mid']:
        chain[c] = pd.to_numeric(chain[c], errors='coerce')
    return chain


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
    ticker = m['ticker']
    if not ticker or not isinstance(ticker, str):
        continue
    entry_date = m['earnings_date']
    exit_date = str(m['exit_ts'])[:10] if m['exit_ts'] else None
    if not exit_date:
        continue

    entry_chain = load_chain_for(ticker, entry_date)
    exit_chain = load_chain_for(ticker, exit_date)

    call_strike, put_strike = m['call_strike'], m['put_strike']
    is_ic = m['structure'] == 'iron_condor'
    wing_call, wing_put = m.get('wing_call_strike'), m.get('wing_put_strike')

    def straddle_prices(chain, side_field):
        """side_field: 'mid', 'bid' (sell/receive), or 'ask' (buy/pay). Returns
        None if any required leg is unmatched."""
        c = nearest_row(chain, call_strike, 'CALL')
        p = nearest_row(chain, put_strike, 'PUT')
        if c is None or p is None:
            return None
        val = c[side_field] + p[side_field]
        if is_ic:
            wc = nearest_row(chain, wing_call, 'CALL')
            wp = nearest_row(chain, wing_put, 'PUT')
            if wc is None or wp is None:
                return None
            # wings are long -- net cost/value nets AGAINST the short straddle's
            # side (a wing bought reduces net credit at entry, and reduces net
            # cost to close at exit since it's sold back)
            opposite = {'bid': 'ask', 'ask': 'bid', 'mid': 'mid'}[side_field]
            val = val - (wc[opposite] + wp[opposite])
        return val

    def scaled(v):
        return None if v is None else v * CONTRACT_MULTIPLIER

    real_entry_mid = scaled(straddle_prices(entry_chain, 'mid'))
    real_entry_bid = scaled(straddle_prices(entry_chain, 'bid'))  # what you'd actually RECEIVE selling
    real_exit_mid = scaled(straddle_prices(exit_chain, 'mid'))
    real_exit_ask = scaled(straddle_prices(exit_chain, 'ask'))  # what you'd actually PAY buying back

    trade_row = trades[trades['trade_id'] == m['trade_id']]
    if trade_row.empty:
        continue
    trade_row = trade_row.iloc[0]
    qty = m['quantity_contracts'] or 1
    realized_pnl = float(trade_row['realized_pnl'])
    synthetic_credit_total = float(trade_row['credit_received'])
    synthetic_credit_per_contract = synthetic_credit_total / qty
    synthetic_exit_cost_per_contract = synthetic_credit_per_contract - (realized_pnl / qty)

    rows.append({
        'trade_id': m['trade_id'], 'ticker': ticker, 'entry_date': entry_date, 'exit_date': exit_date,
        'qty': qty, 'realized_pnl': realized_pnl,
        'synthetic_credit_per_contract': synthetic_credit_per_contract,
        'synthetic_exit_cost_per_contract': synthetic_exit_cost_per_contract,
        'real_entry_mid': real_entry_mid, 'real_entry_bid': real_entry_bid,
        'real_exit_mid': real_exit_mid, 'real_exit_ask': real_exit_ask,
    })

df = pd.DataFrame(rows)
df.to_csv('scratchpad/entry_exit_realism_raw_postfix.csv', index=False)
print(f"Total trades with a joined record: {len(df)}")
print(f"Real ENTRY strike-matched: {df['real_entry_mid'].notna().sum()}")
print(f"Real EXIT strike-matched: {df['real_exit_mid'].notna().sum()}")
print(f"Real BOTH strike-matched: {(df['real_entry_mid'].notna() & df['real_exit_mid'].notna()).sum()}")


def summarize(sub, label):
    n = len(sub)
    if n == 0:
        print(f"{label}: n=0")
        return None
    pnl = sub['scenario_pnl']
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    pf = wins / losses if losses > 0 else float('inf')
    sharpe = pnl.mean() / pnl.std(ddof=1) if n > 1 and pnl.std(ddof=1) > 0 else float('nan')
    print(f"{label}: n={n}  total_pnl={pnl.sum():.0f}  avg_pnl={pnl.mean():.1f}  "
          f"win_rate={((pnl>0).mean()*100):.1f}%  PF={pf:.2f}  Sharpe={sharpe:.3f}")
    return dict(n=n, total_pnl=round(pnl.sum(), 0), avg_pnl=round(pnl.mean(), 1),
                win_rate=round((pnl > 0).mean(), 4), pf=round(pf, 3) if pf != float('inf') else 'inf',
                sharpe=round(sharpe, 4))


print("\n=== BASELINE (current, fully synthetic) on the SAME joined trades, for reference ===")
base_all = df.copy()
base_all['scenario_pnl'] = base_all['realized_pnl']
r_base_entry = summarize(base_all[base_all['real_entry_mid'].notna()], "Baseline, on entry-covered subset")
r_base_exit = summarize(base_all[base_all['real_exit_mid'].notna()], "Baseline, on exit-covered subset")
r_base_both = summarize(base_all[base_all['real_entry_mid'].notna() & base_all['real_exit_mid'].notna()], "Baseline, on both-covered subset")

print("\n=== SCENARIO A: real entry (sell at real bid) + synthetic exit (as backtest computed) ===")
a = df[df['real_entry_mid'].notna()].copy()
a['scenario_pnl'] = (a['real_entry_bid'] - a['synthetic_exit_cost_per_contract']) * a['qty']
r_a = summarize(a, "Scenario A (real entry @ bid)")
a['scenario_pnl_mid'] = (a['real_entry_mid'] - a['synthetic_exit_cost_per_contract']) * a['qty']
r_a_mid = summarize(a.assign(scenario_pnl=a['scenario_pnl_mid']), "Scenario A (real entry @ mid, less conservative)")

print("\n=== SCENARIO B: synthetic entry (as backtest computed) + real exit (buy at real ask) ===")
b = df[df['real_exit_mid'].notna()].copy()
b['scenario_pnl'] = (b['synthetic_credit_per_contract'] - b['real_exit_ask']) * b['qty']
r_b = summarize(b, "Scenario B (real exit @ ask)")
b['scenario_pnl_mid'] = (b['synthetic_credit_per_contract'] - b['real_exit_mid']) * b['qty']
r_b_mid = summarize(b.assign(scenario_pnl=b['scenario_pnl_mid']), "Scenario B (real exit @ mid, less conservative)")

print("\n=== SCENARIO C: real entry (bid) + real exit (ask) -- fully real, conservative ===")
c = df[df['real_entry_mid'].notna() & df['real_exit_mid'].notna()].copy()
c['scenario_pnl'] = (c['real_entry_bid'] - c['real_exit_ask']) * c['qty']
r_c = summarize(c, "Scenario C (real both, conservative)")
c['scenario_pnl_mid'] = (c['real_entry_mid'] - c['real_exit_mid']) * c['qty']
r_c_mid = summarize(c.assign(scenario_pnl=c['scenario_pnl_mid']), "Scenario C (real both, mid)")

summary = {
    'baseline_entry_subset': r_base_entry, 'baseline_exit_subset': r_base_exit, 'baseline_both_subset': r_base_both,
    'scenario_A_bid': r_a, 'scenario_A_mid': r_a_mid,
    'scenario_B_ask': r_b, 'scenario_B_mid': r_b_mid,
    'scenario_C_conservative': r_c, 'scenario_C_mid': r_c_mid,
}
with open('scratchpad/entry_exit_realism_summary_postfix.json', 'w') as f:
    json.dump(summary, f, indent=2)
print("\nWrote entry_exit_realism_raw_postfix.csv and entry_exit_realism_summary_postfix.json")
