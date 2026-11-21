"""
Diagnoses WHY iron_condor sizing fails so often -- reconstructs a real
candidate from the full-universe backtest's decision log and walks through
size_earnings_entry's exact intermediate math, assuming a CLEAN slate (zero
competing capital pressure: portfolio_open_bpr=0, ticker_open_bpr=0) so a
failure here is decisively about wing economics / Kelly edge, not capital
competition from other open positions.

Run from repo root: python scratchpad/diagnose_iron_condor_sizing.py TICKER DATE
"""
import sys
sys.path.insert(0, '.')
from datetime import date as _date
from unittest import mock

import config
from backtest.data_loader import HistoricalDataSource
from strategies.earnings_premium import StubEarningsCalendarProvider, load_ticker_quality_win_probs, load_ticker_iv_richness_baseline
from strategies.earnings_premium_v2 import EarningsPremiumV2Strategy, load_ticker_worst_ratios
from risk import position_sizing, vrp_sizing

ticker, date_str = sys.argv[1], sys.argv[2]
as_of = _date.fromisoformat(date_str)
expiration = _date.fromisoformat(date_str)  # placeholder, real one computed below

ds = HistoricalDataSource()
tq = load_ticker_quality_win_probs('output/earnings_ticker_quality_summary.csv')
ivb = load_ticker_iv_richness_baseline('output/earnings_ticker_quality_summary.csv')
wr = load_ticker_worst_ratios('output/earnings_ticker_quality_summary.csv')
strategy = EarningsPremiumV2Strategy(ds, StubEarningsCalendarProvider({}), ticker_quality=tq, iv_richness_baseline=ivb, worst_ratios=wr)

import pandas as pd
expiration = (pd.Timestamp(as_of) + pd.tseries.offsets.BDay(1)).date()

built = strategy.build_entry_proposal(ticker, as_of, expiration, qty=1)
if built is None:
    print("build_entry_proposal returned None -- candidate didn't even clear the veto cascade / chain build.")
    sys.exit(0)
proposal, meta = built
print(f"structure chosen: {proposal.structure}")
print(f"spot: {meta['spot']:.2f}")
print(f"short call strike: {meta['call_row']['strike']:.2f}  mid: {meta['call_row']['mid']:.3f}")
print(f"short put strike:  {meta['put_row']['strike']:.2f}  mid: {meta['put_row']['mid']:.3f}")

is_iron_condor = proposal.structure == "iron_condor"
if not is_iron_condor:
    print("Not routed to iron_condor for this candidate -- nothing to diagnose.")
    sys.exit(0)

print(f"wing call strike: {meta['wing_call_row']['strike']:.2f}  mid: {meta['wing_call_row']['mid']:.3f}")
print(f"wing put strike:  {meta['wing_put_row']['strike']:.2f}  mid: {meta['wing_put_row']['mid']:.3f}")

call_width = meta['wing_call_row']['strike'] - meta['call_row']['strike']
put_width = meta['put_row']['strike'] - meta['wing_put_row']['strike']
print(f"call-side wing width: {call_width:.2f} ({call_width/meta['spot']*100:.1f}% of spot)")
print(f"put-side wing width:  {put_width:.2f} ({put_width/meta['spot']*100:.1f}% of spot)")

win_prob = tq.get(ticker, config.KELLY_WIN_PROB_FLOOR)
iv_baseline = ivb.get(ticker)
if iv_baseline is not None:
    from strategies.earnings_premium import compute_iv_richness_boost
    boost = compute_iv_richness_boost(meta["implied_move_pct"], iv_baseline[0], iv_baseline[1])
    win_prob = min(win_prob + boost, config.KELLY_WIN_PROB_CEIL)
print(f"\nwin_prob fed to Kelly: {win_prob:.4f}")

sized = position_sizing.size_earnings_entry(
    nav=1_000_000.0, portfolio_open_bpr=0.0, ticker_open_bpr=0.0, win_prob=win_prob,
    spot=proposal.underlying_price,
    call_strike=float(meta["call_row"]["strike"]), put_strike=float(meta["put_row"]["strike"]),
    call_mid=float(meta["call_row"]["mid"]), put_mid=float(meta["put_row"]["mid"]),
    contract_multiplier=100.0, is_iron_condor=True,
    wing_call_strike=float(meta["wing_call_row"]["strike"]), wing_put_strike=float(meta["wing_put_row"]["strike"]),
    wing_call_mid=float(meta["wing_call_row"]["mid"]), wing_put_mid=float(meta["wing_put_row"]["mid"]),
)
print(f"\nsized.qty (clean-slate, zero competing BPR): {sized.qty}")
print(f"sized.per_contract_bpr (real max loss/contract): ${sized.per_contract_bpr:,.2f}")

# Reproduce the internal headroom math for full transparency
short_credit = (meta["call_row"]["mid"] + meta["put_row"]["mid"]) * 100
wing_debit = (meta["wing_call_row"]["mid"] + meta["wing_put_row"]["mid"]) * 100
credit_per_contract = short_credit - wing_debit
per_contract_bpr = vrp_sizing.compute_iron_condor_max_loss(
    short_call_strike=meta["call_row"]["strike"], long_call_strike=meta["wing_call_row"]["strike"],
    short_put_strike=meta["put_row"]["strike"], long_put_strike=meta["wing_put_row"]["strike"],
    net_credit=credit_per_contract, contract_multiplier=100, qty=1,
)
base_fraction = position_sizing.fractional_kelly(win_prob, credit_per_contract, per_contract_bpr, config.EARNINGS_KELLY_FRACTION)
buffered = per_contract_bpr * config.MARGIN_EXPANSION_BUFFER
kelly_dollars = base_fraction * 1_000_000.0
ticker_headroom = 1_000_000.0 * config.BPR_TICKER_CAP_PCT_OF_NAV
portfolio_headroom = 1_000_000.0 * config.EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT
per_trade_risk_headroom = 1_000_000.0 * config.MAX_RISK_PER_TRADE_PCT

print(f"\ncredit_per_contract (net of wings): ${credit_per_contract:,.2f}")
print(f"per_contract_bpr (real max loss):   ${per_contract_bpr:,.2f}")
print(f"buffered_per_contract_bpr ({config.MARGIN_EXPANSION_BUFFER}x): ${buffered:,.2f}")
print(f"fractional_kelly base_fraction: {base_fraction:.6f}  -> kelly_dollars: ${kelly_dollars:,.2f}")
print(f"ticker_headroom (clean slate):    ${ticker_headroom:,.2f}")
print(f"portfolio_headroom (clean slate): ${portfolio_headroom:,.2f}")
print(f"per_trade_risk_headroom (MAX_RISK_PER_TRADE_PCT={config.MAX_RISK_PER_TRADE_PCT}): ${per_trade_risk_headroom:,.2f}")
target_dollars = min(kelly_dollars, ticker_headroom, portfolio_headroom, per_trade_risk_headroom)
binding = {"kelly_dollars": kelly_dollars, "ticker_headroom": ticker_headroom, "portfolio_headroom": portfolio_headroom, "per_trade_risk_headroom": per_trade_risk_headroom}
binder = min(binding, key=binding.get)
print(f"target_dollars = min(...) = ${target_dollars:,.2f}  <- binding constraint: {binder}")
print(f"kelly_qty = target_dollars // buffered_per_contract_bpr = {int(target_dollars // buffered) if buffered > 0 else 'n/a (buffered<=0)'}")
