# -*- coding: utf-8 -*-
"""
CU-SRT-STYLE re-derivation of decompose_event_iv, applied to real data.

Honest scope note: this is NOT a full re-implementation of the paper's
genetic-programming symbolic regression (arbitrary equation-tree mutation,
formal exponential-decay guarantees) -- that's a much larger undertaking.
This is a faithful adaptation of its CORE mechanism: a small library of
candidate functional forms competes across independent "universes" (here:
the 7 real calendar quarters this project already uses elsewhere), survivors
are selected by cross-universe generalization rather than a single fit, and
the champion is picked by cross-universe accuracy minus a complexity penalty
-- mirroring the paper's arg max phi {Gbar(phi) - lambda*l(phi)} rule.

Ground truth: for each of the 371 trades with a real, strike-matched DoltHub
quote (implied_move_forensics_results.csv), back out the single annualized
IV that makes Black-Scholes reproduce the REAL observed straddle mid price
-- that's the target every candidate formula is scored against, not a proxy.
"""
import sys, json
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from backtest.data_loader import black_scholes
import config

# -- load & join ------------------------------------------------------------
forensics = pd.read_csv('scratchpad/implied_move_forensics_results.csv')
trades = pd.read_csv('scratchpad/validation_instrumented_trades.csv')
trades['entry_date'] = pd.to_datetime(trades['entry_ts']).dt.date.astype(str)
# NOTE: trade_id includes a per-run random hash (regenerated every backtest run),
# so it can never match across implied_move_forensics_results.csv (built from an
# earlier instrumented run) and the current validation_instrumented_trades.csv
# (overwritten by the post-exit-pricing-fix rerun) -- join on (ticker, entry
# date) instead, same pattern used elsewhere in this session. Entry-side fields
# (strikes, credit, IV) are unaffected by the exit-pricing fix, so this is safe.
merged = forensics.merge(trades, left_on=['ticker', 'date'], right_on=['underlying', 'entry_date'], suffixes=('', '_t'))
merged['dte'] = (pd.to_datetime(merged['expiration']) - pd.to_datetime(merged['entry_ts'])).dt.days.clip(lower=1)
merged['t_years'] = merged['dte'] / 365.0
merged['quarter'] = pd.to_datetime(merged['entry_ts']).dt.to_period('Q').astype(str)

# -- back out the REAL implied annualized vol from the real straddle price --
def invert_iv(spot, call_strike, put_strike, t_years, target_price):
    if target_price <= 0 or spot <= 0:
        return np.nan
    def f(iv):
        c = black_scholes(spot, call_strike, t_years, iv, "CALL")["price"]
        p = black_scholes(spot, put_strike, t_years, iv, "PUT")["price"]
        return (c + p) - target_price
    try:
        lo, hi = f(0.001), f(5.0)
        if lo * hi > 0:
            return np.nan
        return brentq(f, 0.001, 5.0, xtol=1e-5)
    except Exception:
        return np.nan

real_ivs = []
for _, r in merged.iterrows():
    target = r['real_straddle_mid'] / 100.0  # real_straddle_mid is already x100-scaled (per-contract $); Black-Scholes wants raw per-share
    real_ivs.append(invert_iv(r['entry_underlying_price'], r['call_strike'], r['put_strike'], r['t_years'], target))
merged['real_implied_annual_iv'] = real_ivs
merged = merged.dropna(subset=['real_implied_annual_iv'])
print(f"Trades with a real, invertible target IV: {len(merged)}")

# -- candidate formulas: (name, complexity, fn(baseline_iv, event_iv, n) -> effective_annual_iv) --
N_DEFAULT = config.EARNINGS_IV_COMPOSITE_WINDOW_TRADING_DAYS


def current_formula(baseline_iv, event_iv, n, t_years):
    if baseline_iv <= 0 or event_iv <= 0 or n <= 1:
        return np.nan
    baseline_daily_var = (baseline_iv ** 2) / 252.0
    event_day_var = n * (event_iv ** 2) / 252.0 - (n - 1) * baseline_daily_var
    daily_move = max(event_day_var, baseline_daily_var) ** 0.5
    return daily_move / (t_years ** 0.5)


def damped_formula(alpha):
    def fn(baseline_iv, event_iv, n, t_years):
        if baseline_iv <= 0 or event_iv <= 0 or n <= 1:
            return np.nan
        baseline_daily_var = (baseline_iv ** 2) / 252.0
        event_day_var = alpha * (n * (event_iv ** 2) / 252.0 - (n - 1) * baseline_daily_var)
        daily_move = max(event_day_var, baseline_daily_var) ** 0.5
        return daily_move / (t_years ** 0.5)
    return fn


def naive_scale(k):
    def fn(baseline_iv, event_iv, n, t_years):
        return event_iv * k
    return fn


def ratio_power(gamma):
    def fn(baseline_iv, event_iv, n, t_years):
        if baseline_iv <= 0:
            return event_iv
        return event_iv * (event_iv / baseline_iv) ** gamma
    return fn


CANDIDATES = [
    ("current (decompose_event_iv)", 2, current_formula),
    ("damped alpha=0.5", 2, damped_formula(0.5)),
    ("damped alpha=0.7", 2, damped_formula(0.7)),
    ("damped alpha=1.3", 2, damped_formula(1.3)),
    ("damped alpha=1.6", 2, damped_formula(1.6)),
    ("naive event_iv * 1.0 (no decomposition)", 1, naive_scale(1.0)),
    ("naive event_iv * 0.7", 1, naive_scale(0.7)),
    ("naive event_iv * 0.5", 1, naive_scale(0.5)),
    ("ratio_power gamma=0.5", 2, ratio_power(0.5)),
    ("ratio_power gamma=-0.5", 2, ratio_power(-0.5)),
    ("ratio_power gamma=1.0", 2, ratio_power(1.0)),
]

universes = sorted(merged['quarter'].unique())
print(f"Universes (quarters): {universes}\n")

LAMBDA_COMPLEXITY = 0.01  # small penalty, mirrors the paper's arg max Gbar - lambda*l(phi)

results = []
for name, complexity, fn in CANDIDATES:
    per_universe_err = {}
    for q in universes:
        sub = merged[merged['quarter'] == q]
        preds = sub.apply(lambda r: fn(r['baseline_iv'], r['entry_iv'], N_DEFAULT, r['t_years']), axis=1)
        valid = preds.notna() & (preds > 0)
        if valid.sum() == 0:
            per_universe_err[q] = np.nan
            continue
        pct_err = (np.abs(preds[valid] - sub.loc[valid, 'real_implied_annual_iv']) / sub.loc[valid, 'real_implied_annual_iv'])
        per_universe_err[q] = pct_err.mean()
    errs = pd.Series(per_universe_err)
    mean_err = errs.mean()
    worst_err = errs.max()
    accuracy = 1.0 - mean_err  # Gbar: cross-universe accuracy proxy
    score = accuracy - LAMBDA_COMPLEXITY * complexity
    results.append({
        "candidate": name, "complexity": complexity,
        "mean_pct_error": round(mean_err, 4), "worst_universe_pct_error": round(worst_err, 4),
        "score": round(score, 4),
    })

res_df = pd.DataFrame(results).sort_values("score", ascending=False)
pd.set_option('display.width', 160)
print(res_df.to_string(index=False))
res_df.to_csv('scratchpad/cusrt_decompose_event_iv_results.csv', index=False)
