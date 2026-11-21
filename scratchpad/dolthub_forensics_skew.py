import sys, os
sys.path.insert(0, '.')
import pandas as pd, glob, numpy as np
from strategies.earnings_premium_v2 import compute_skew_features

frames = []
for fp in glob.glob('backtest/_cache/dolthub_chains/*.csv'):
    t = os.path.basename(fp).replace('.csv', '')
    df = pd.read_csv(fp)
    df['ticker'] = t
    frames.append(df)
all_df = pd.concat(frames, ignore_index=True)
for c in ['bid', 'ask', 'mid', 'strike', 'iv']:
    all_df[c] = pd.to_numeric(all_df[c], errors='coerce')

all_df['expiration_key'] = all_df['date'].astype(str) + '_' + all_df['dte'].astype(str)
results = []
for (ticker, exp_key), g in all_df.groupby(['ticker', 'expiration_key']):
    spot_guess = g['strike'].median()
    feat = compute_skew_features(g, spot_guess, min_rows=6)
    if feat is not None:
        results.append({'ticker': ticker, 'expiration_key': exp_key, 'n': feat['n_points'],
                         'skew_slope': feat['skew_slope'], 'skew_curvature': feat['skew_curvature']})

res_df = pd.DataFrame(results)
print('n option-date-expiration groups with a fitted skew:', len(res_df))
print(res_df[['skew_slope', 'skew_curvature']].describe())
print()
print('fraction with |skew_slope| < 0.01 (essentially flat, synthetic-like):', (res_df['skew_slope'].abs() < 0.01).mean())
print('fraction with |skew_slope| > 0.05 (meaningful real skew):', (res_df['skew_slope'].abs() > 0.05).mean())
print('fraction with |skew_curvature| > 0.1 (meaningful real smile curvature):', (res_df['skew_curvature'].abs() > 0.1).mean())
res_df.to_csv('scratchpad/dolthub_skew_fingerprint.csv', index=False)

# For comparison: run the SAME test against MODELED (synthetic) chains for a
# handful of the same tickers/dates, to show what "flat/no smile" looks like
# from this project's own synthetic generator, using the identical function.
from backtest.data_loader import model_chain_snapshot
import datetime
synthetic_results = []
sample = all_df.dropna(subset=['iv']).groupby('ticker').first().reset_index().head(20)
for _, row in sample.iterrows():
    try:
        exp = datetime.date.fromisoformat(str(row['date'])) + datetime.timedelta(days=int(row['dte']))
        modeled = model_chain_snapshot(row['ticker'], row['date'], exp, spot=float(row['strike']), iv=float(row['iv']))
        feat = compute_skew_features(modeled, float(row['strike']), min_rows=6)
        if feat is not None:
            synthetic_results.append({'ticker': row['ticker'], 'skew_slope': feat['skew_slope'], 'skew_curvature': feat['skew_curvature']})
    except Exception as e:
        pass
syn_df = pd.DataFrame(synthetic_results)
print()
print('=== SYNTHETIC (MODELED) chain skew fingerprint, same function, comparable tickers ===')
print(syn_df[['skew_slope', 'skew_curvature']].describe())
