---
name: earnings_premium_first_real_backtest_2026_09_03
description: "2026-09-03: built and ran the first-ever fully real-data (zero synthetic pricing) backtest for this project, on the 70 trades (of 732) where the exact assumed contract genuinely existed on both entry and exit dates. Real conservative (bid/ask) pricing: PF 0.17, -$70,151, 31.4% win rate — a clear loser. Real mid-price: PF 2.04, +$15,852, 57.1% win rate — smaller than synthetic ($55,278 on the same 70 trades) but still positive. Splitting by real Kelly conviction produced a genuinely new, partially-contradictory finding: see below."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-09-12T22:30:33.754Z
---

Script: `scratchpad/real_backtest_exact_match_subset.py`. Data: onclickmedia (paid tier, see [[earnings_premium_onclickmedia_paid_tier_2026_09_03]]) real bid/ask/mid, 80 trades with exact-expiration-match on both entry+exit dates, 70 survived strike-matching tolerance ($2.50).

**The headline real-vs-synthetic comparison, same 70 trades:**
| | Total P&L | Win rate | PF |
|---|---|---|---|
| Synthetic (original canonical backtest) | $55,278 | 75.7% | 4.90 |
| REAL conservative (sell@bid, buy back@ask) | −$70,151 | 31.4% | 0.17 |
| REAL mid-price | $15,852 | 57.1% | 2.04 |

This is the first time in the whole research program a result comes from zero synthetic pricing anywhere — not an extrapolation, not a percentage-friction sweep, not a proxy comparison. Directly confirms every prior finding pointing toward the strategy's real edge being much smaller than reported, and negative under conservative (cross-the-spread) execution assumptions.

**Real open interest/volume (first time ever available)**: only 3/70 trades (4.3%) show zero real OI on both legs at entry — most of the structurally-real trades also had genuine market depth, a positive finding for liquidity feasibility specifically (previously "0% testable," see the "Survive Reality" Phase 8 gap).

**NEW finding, splitting this real result by Kelly conviction — genuinely complicates the "high conviction survives" pattern found everywhere else this session**:
| | n | Real conservative P&L | Real mid P&L |
|---|---|---|---|
| Floor-only (zero/negative Kelly edge) | 59 | −$14,059 (PF 0.37) | $1,852 (PF 1.17) |
| Positive Kelly edge | 11 | **−$56,092 (PF 0.10)** | $14,000 (PF 4.08) |

At real MID pricing, the established pattern holds (high conviction clearly better, PF 4.08 vs 1.17) — consistent with every other test this session. At real CONSERVATIVE pricing, it FLIPS — the positive-edge bucket loses more, both in total $ and per-trade. Root-caused, not noise: 2 of 11 trades (CNS 33 contracts -$30,360, WAFD 21 contracts -$19,740) account for 89% of that bucket's loss. Mechanism: Kelly sizing deliberately scales position size UP with conviction, so when a real bid/ask spread gets crossed on both legs, the dollar cost of that spread scales with size too — the floor-only bucket is capped small (mostly 1 contract) so never pays this penalty at scale. NOT universal: RCAT (qty 321, the largest position in the subset) made real money (+$6,420) at conservative pricing, presumably a genuinely tight-spread name — so it's "wide spread × big size," not size alone.

**How to apply**: n=11 in the positive-edge real bucket is too small to treat this as overturning the broader "high conviction survives stress" finding from earlier, larger-sample tests ([[earnings_premium_exploratory_floor_counterfactual]]). But it IS a real, mechanistically sound, newly-visible result that no earlier flat-percentage friction sweep could show: Kelly sizing that scales up with conviction can make the strategy MORE exposed to real execution cost exactly when the real spread happens to be wide, not less. Worth testing at a larger real-data sample size once more of the 597-trade "real data exists but wrong expiration" bucket is converted into a usable backtest (via the nearest-real-expiration redesign).

**Overall verdict delivered to the user**: the specific $782,338/732-trade backtest number is confirmed not real — every real-data test (this one, real paper trading, every stress test) points negative-to-marginal, not confidently profitable. The underlying thesis (real moves undershoot implied) remains real and independently evidenced. Whether a narrower, redesigned version has genuine edge is still open, leaning negative-to-marginal on current evidence, not proven dead.
