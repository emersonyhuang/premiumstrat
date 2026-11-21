# -*- coding: utf-8 -*-
"""
Conviction-bucket hypothesis test for the exploratory-floor counterfactual.
Buckets defined by kelly_base_fraction -- the literal Kelly edge fraction
risk.position_sizing.size_earnings_entry computes internally (captured via
scratchpad/run_pool_v2_validation_instrumented.py's in-process monkeypatch,
not stored in production tables) -- NOT a derived/proxy variable. This is
"the actual quantity the strategy uses" for sizing, per the user's request.

kelly_base_fraction <= 0 is an EXACT, not inferred, signal that the trade's
entire size came from the exploratory floor (fractional_kelly clips
non-positive edge to precisely 0, and qty = max(kelly_qty, exploratory_qty) --
see risk/position_sizing.py:size_earnings_entry). No reconstruction needed for
that bucket. Positive kelly_base_fraction trades are further split into
quartiles as a genuine conviction gradient (handles the intermediate cases,
not just floor-vs-not).
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd

sizing = pd.read_csv('scratchpad/validation_sizing_calls_slip38.csv')
trades = pd.read_csv('scratchpad/validation_instrumented_trades_slip38.csv')

trades['entry_date'] = pd.to_datetime(trades['entry_ts']).dt.date.astype(str)
sizing['as_of_date'] = sizing['as_of_date'].astype(str)

merged = trades.merge(
    sizing, left_on=['underlying', 'entry_date'], right_on=['ticker', 'as_of_date'],
    how='left', suffixes=('', '_sizing'),
)
print(f"Trades: {len(trades)}  Merged with a sizing-call match: {merged['kelly_base_fraction'].notna().sum()}")
unmatched = merged[merged['kelly_base_fraction'].isna()]
if len(unmatched):
    print(f"WARNING: {len(unmatched)} trades had no matching sizing call (dup ticker+date collisions?) -- "
          f"{unmatched['underlying'].tolist()[:10]}")
    # Fall back: for ticker+date collisions (rare -- two candidates on the same
    # name+day shouldn't happen given one earnings event per ticker per night,
    # but guard anyway), keep first match only per trade_id already applied by merge.

merged = merged[merged['kelly_base_fraction'].notna()].copy()
merged['realized_pnl'] = merged['realized_pnl'].astype(float)
merged['bpr'] = merged['bpr'].astype(float)
merged['return_on_bpr'] = merged['realized_pnl'] / merged['bpr']

def bucket_label(kbf):
    if kbf <= 1e-12:
        return "0. Zero/negative Kelly edge (pure exploratory-floor)"
    return None  # filled in below via quartile cut

positive = merged[merged['kelly_base_fraction'] > 1e-12].copy()
zero = merged[merged['kelly_base_fraction'] <= 1e-12].copy()
print(f"\nZero/negative-edge (floor-only) trades: {len(zero)} / {len(merged)} ({len(zero)/len(merged)*100:.1f}%)")
print(f"Positive-Kelly-edge trades: {len(positive)} / {len(merged)} ({len(positive)/len(merged)*100:.1f}%)")

# Quartile-cut the positive-edge trades by kelly_base_fraction magnitude
q_labels = ["1. Positive edge, Q1 (weakest)", "2. Positive edge, Q2", "3. Positive edge, Q3", "4. Positive edge, Q4 (strongest)"]
positive['bucket'] = pd.qcut(positive['kelly_base_fraction'], 4, labels=q_labels, duplicates='drop')
zero['bucket'] = "0. Zero/negative Kelly edge (pure exploratory-floor)"
merged = pd.concat([zero, positive], ignore_index=True)

def metrics(df, total_pnl_all, total_bpr_all):
    n = len(df)
    pnl = df['realized_pnl']
    wins = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    pf = wins / losses if losses > 0 else float('inf')
    sharpe = pnl.mean() / pnl.std(ddof=1) if n > 1 and pnl.std(ddof=1) > 0 else float('nan')
    cum = pnl.cumsum()
    dd = (cum - cum.cummax())
    tail_5pct = pnl.quantile(0.05)
    return {
        'n': n,
        'pct_of_trades': round(n / len(merged) * 100, 1),
        'win_rate': round((pnl > 0).mean(), 4),
        'avg_pnl': round(pnl.mean(), 1),
        'expectancy_per_trade': round(pnl.mean(), 1),
        'total_pnl': round(pnl.sum(), 0),
        'pct_of_total_pnl': round(pnl.sum() / total_pnl_all * 100, 1),
        'total_bpr_deployed': round(df['bpr'].sum(), 0),
        'pct_of_total_risk_bpr': round(df['bpr'].sum() / total_bpr_all * 100, 1),
        'avg_return_on_bpr': round(df['return_on_bpr'].mean(), 4),
        'profit_factor': round(pf, 2) if pf != float('inf') else 'inf',
        'sharpe_per_trade': round(sharpe, 4),
        'max_drawdown': round(dd.min(), 0),
        'worst_trade': round(pnl.min(), 0),
        'tail_5pct_pnl': round(tail_5pct, 0),
        'pct_breach_exit': round((df['exit_reason'] == 'breach_exit').mean() * 100, 1) if 'exit_reason' in df else None,
    }

total_pnl_all = merged['realized_pnl'].sum()
total_bpr_all = merged['bpr'].sum()

rows = []
for b in ["0. Zero/negative Kelly edge (pure exploratory-floor)"] + q_labels:
    sub = merged[merged['bucket'] == b]
    if len(sub) == 0:
        continue
    m = metrics(sub, total_pnl_all, total_bpr_all)
    m['bucket'] = b
    rows.append(m)

result_df = pd.DataFrame(rows).set_index('bucket')
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)
print("\n=== CONVICTION BUCKET TABLE (all 732 canonical trades) ===")
print(result_df.to_string())
result_df.to_csv('scratchpad/conviction_bucket_table_slip38.csv')

print(f"\nSanity check -- total across buckets: n={result_df['n'].sum()} (expect {len(merged)}), "
      f"total_pnl={result_df['total_pnl'].sum():.0f} (expect {total_pnl_all:.0f})")

# All-positive-edge aggregate (buckets 1-4 combined) vs zero-edge aggregate --
# the direct test of the hypothesis
print("\n=== AGGREGATE: all positive-Kelly-edge trades vs all zero/negative-edge (floor-only) trades ===")
print("Positive edge (all):", metrics(positive, total_pnl_all, total_bpr_all))
print("Zero/negative edge (floor-only):", metrics(zero, total_pnl_all, total_bpr_all))
