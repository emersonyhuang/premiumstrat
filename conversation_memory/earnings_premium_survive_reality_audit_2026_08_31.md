---
name: earnings_premium_survive_reality_audit_2026_08_31
description: "2026-08-31 adversarial 9-phase audit ('Can This Strategy Survive Reality?') of whether the backtest survives realistic execution. Headline: breakeven (PF=1.0) sits between 38% and 77% one-sided slippage, which BRACKETS the real measured median spread (76.9% touch-to-touch = 38% one-sided) for this exact instrument. The realistic case is not comfortably profitable."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-31T18:51:35.391Z
---

Full report: https://claude.ai/code/artifact/4816d760-c9c3-4fec-a3aa-2a66778f5f53 ("Can This Strategy Survive Reality?")

**Scenario sweep (BACKTEST_SLIPPAGE_PCT, existing lever, real backtest re-runs, strategy logic untouched):**
| Scenario | One-sided slippage | Total P&L | Sharpe | Sortino | PF | Win rate |
|---|---|---|---|---|---|---|
| 0% (true zero-friction reference) | 0% | $834,040 | 0.335 | — | 9.67 | 77.9% |
| A: current baseline | 2% | $776,397 | 0.329 | 0.951 | 8.71 | 77.7% |
| B: realistic spreads (touch cross, real median) | 38% | $165,998 | 0.131 | 0.131 | 1.84 | 68.6% |
| C: worst-quartile spreads (touch cross, real 75th pct) | 81% | -$250,895 | -0.212 | -0.164 | 0.21 | 44.8% |
| D: conservative fills (full-spread haircut, real median) | 77% | -$223,578 | -0.192 | -0.132 | 0.27 | 61.9% |
| E/F (stress) | 162%/187% | -$489k/-$507k | negative | negative | ~0* | 0%* |

*E/F exceed 100% one-sided slippage, where `simulate_fill`'s linear formula saturates (entry credit floors at $0) — directional stress signal only, not literal point estimates.

**Edge survivability**: true theoretical edge (0% friction) = $1,138/trade. At realistic spreads (B): $230/trade survives = **20.2% of edge survives, 79.8% consumed**. At worst-quartile (C): edge inverts to -$352/trade (131% of theoretical edge gone).

**Real spread measurement (dolthub, 87 tickers, real historical quotes)**: near-ATM 0-1 DTE (the strategy's actual structure) median spread = 110.7% of mid (n=45, thin); ≤3 DTE aggregate (more stable, n=115) = 76.9% median. Spread widens monotonically with IV (21% at IV<30% → 94% at IV>100%) — earnings events sit exactly where IV is elevated AND DTE is shortest, compounding both effects for this specific strategy.

**Chain data**: canonical 732-trade backtest is 100% MODELED (synthetic Black-Scholes), 0% real historical — confirmed again this pass (see [[earnings_premium_paper_never_places_real_orders]]).

**Paper trading reality check**: only 13 real earnings_premium paper trades exist (2026-08-10 to 2026-08-28, all AFTER the canonical backtest's window ends 2026-07-27 — no overlapping-date comparison possible). Real result: **net -$703, PF 0.86** — already negative even with paper's currently-favorable zero-slippage execution assumption. n=13 is not statistically meaningful alone, but it does not support the backtest's claimed edge either.

**Confidence scores assigned**: Signal 60/100 (real thesis, but ticker-selection bias + IV-estimate caveats), Execution 12/100 (no order ever placed, ladder inadequate), Profitability 18/100 (breakeven sits AT the realistic spread level), Scalability 10/100 (OI/volume missing everywhere, live and historical — real liquidity feasibility completely unverified).

**Most important conclusion**: base case is "roughly breakeven," not confidently positive. Every currently-reported headline number (Sharpe 0.361, PF 8.71, $776,397) is the Scenario A (2%) number — the one scenario in this sweep proven not to reflect real market friction.

**How to apply**: this is the reference point for any "is this strategy actually profitable" question going forward. Do not cite Scenario A / current backtest numbers as expected real-world performance without this caveat attached. The #1 lever to actually resolve the uncertainty (not just characterize it) is real historical bid/ask coverage matched to the traded universe — same conclusion as [[earnings_premium_validation_2026_08_31]], now with much sharper numbers behind it.
