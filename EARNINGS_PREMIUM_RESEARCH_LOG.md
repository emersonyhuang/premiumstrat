# Earnings Premium — Research Log

**Status: IN PROGRESS. Not a finished result, not a shipped conclusion.** This document is a factual handoff record of a research program investigating whether the `earnings_premium` options-selling strategy in this repo has a real, exploitable market edge, or whether its backtested profitability is an artifact of synthetic data and unrealistic execution assumptions. Written so a future session (human or AI) can pick this up without re-deriving what's already been established.

Last updated: 2026-09-03.

---

## 1. What the strategy is

A volatility-risk-premium (VRP) harvesting strategy: sell short-dated options into a company's earnings announcement, betting the stock's realized move will be smaller than what the options market implies.

Mechanism (`strategies/earnings_premium_v2.py`, class `EarningsPremiumV2Strategy`):
1. **Scan** every ticker reporting earnings tonight, across a ~2,014-ticker rated universe.
2. **Score** each candidate: win-probability (the ticker's own historical earnings-day blowout rate, Wilson-bound estimate) × richness-z (is tonight's implied move unusually rich vs. this ticker's own history), plus a tail-risk hard veto and a liquidity gate.
3. **Choose a structure**: short strangle (naked) or iron condor (defined-risk, bought wings), based on tail-risk score.
4. **Size** with fractional Kelly (currently 0.15) off the win-probability edge, plus a small guaranteed minimum "exploratory floor" position even when Kelly finds zero edge.
5. **Hold exactly one trading day**: enter the night before/morning of earnings, exit the next trading day via a fixed rule cascade (breach of implied move → IV-crush → premium stop → time stop).

The 1-day hold is a deliberate design choice, not incidental — it exists to capture the immediate post-earnings IV crush and get out before post-earnings-announcement drift (PEAD) sets in.

Backtest and live paper trading share the identical decision code (`BacktestEngine`/`PaperEngine`, dependency-injected data source) — they differ only in what data source sits underneath.

---

## 2. The headline number, and why it turned out not to be real

The canonical backtest reports **$782,338 P&L over 732 trades** (2025-01-28 to 2026-07-27), Sharpe 0.361, profit factor 8.71. This number looked good enough to justify going live with real paper trading. It is not trustworthy, for reasons discovered one at a time over this research program — each one independently verified, not assumed:

| # | Finding | What it means |
|---|---|---|
| 1 | **100% synthetic pricing.** Every one of 701,490 option quotes in the canonical backtest comes from `model_chain_snapshot`, a Black-Scholes generator — confirmed directly via `chain_source_counts`, and via a skew-fingerprint test (real markets show non-zero IV skew across strikes; this generator's output is flat to ~10⁻¹⁶). | The $782,338 was never computed against a single real market quote. |
| 2 | **Paper trading never places a real order.** `fill_leg` is called without `code=` anywhere in the codebase — every "paper fill" is a zero-slippage theoretical mid price. | Even live paper P&L is systematically optimistic. |
| 3 | **Real spread is ~19× the backtest's slippage assumption.** Backtest assumes 2% friction; real measured median spread on this exact instrument (1-DTE, near-ATM) is 76.9% touch-to-touch. At that friction, profit factor falls from 8.71 to below 1.0. | Breakeven sits almost exactly where real spreads actually are. |
| 4 | **Exit pricing bug** (found and fixed 2026-09-01): non-stop-loss exits priced at bare intrinsic value instead of a real market mid — a 0-DTE Black-Scholes degeneracy silently zeroed out exit cost, while real markets were charging $122–$740 for the same close. Fixed in `strategies/earnings_premium.py::_manage_exits`; 733/733 tests pass. Fix is architecturally correct but numerically invisible on synthetic chains (0-DTE Black-Scholes already equals intrinsic) — it will matter on real data or live quotes. |
| 5 | **Contract-existence gap** (the deepest finding — see §3). |
| 6 | **Holiday-calendar bug**: the backtest's day-generator (`pd.bdate_range`) has zero US-market-holiday awareness, unlike the live path (`execution/scheduling.py::is_trading_day`, which already handles this correctly). 18/732 trades (2.5%) were entered on a real market holiday; $6,959 P&L impact (0.9%). Root-caused, not fixed. |

Stop-condition scorecard (defined in advance, checked honestly): **4 of 7 triggered** — realistic execution produces negative expectancy, real prices don't support the theoretical exit, performance collapses under realistic friction, and the assumed contract often doesn't exist. Not triggered: results are not concentrated in a handful of lucky trades (removing the best 5 trades *raises* Sharpe). Unverifiable: whether required position sizes are plausibly fillable. Cannot test yet: true out-of-sample decay.

---

## 3. The deepest finding: the contract-existence gap

Most single-name US equity options only list **weekly (Friday)** or **monthly (3rd-Friday)** expirations — not an arbitrary next-business-day date. This strategy always requests expiration = literal next business day after earnings.

**The mechanism is exact, not approximate** — verified directly on the 732-trade manifest: every trade where earnings fell on a **Thursday** (152 of 732, 20.8%) landed on a real Friday expiration target. Every trade where earnings fell on any other day (580 of 732, 79.2%) landed on a non-Friday target. 100% and 0%, no exceptions. The strategy structurally needs "tomorrow"; the market only offers "this Friday"; those two align only when earnings happens to fall on a Thursday — pure chance, since earnings scheduling has nothing to do with the options calendar.

**Measured directly, not just estimated**, by individually querying a live options API for all 124 trades within the testable date window (never batch-scripted — batch queries triggered hours-long rate-limit blocks; every query was a separate, manually-issued request):

| Bucket | Tested | Real contract found | Rate |
|---|---|---|---|
| Non-Friday | 98 | 1 (ACN/Accenture, the sole exception — a Thursday expiration) | **1.0%** |
| Friday-aligned | 26 | 16 | **61.5%** |
| Combined | 124 | 17 | **13.7%** |

Even large, liquid names (Citigroup, Broadcom, ASML, Copart, Booz Allen) failed on non-Friday dates without exception except ACN. Within the Friday bucket, whether a ticker has genuine *weekly* listings (not just Friday-ness) is the real signal: guaranteed monthly (3rd-Friday) listings hit 100% (9/9 tested); other-Friday (weekly, uncertain) hit only 41.2% (7/17 tested).

**No data vendor can fix this.** It's a fact about the real options market, not a coverage gap — verified again at much larger scale after the full onclickmedia pull (§5): even with 96.9% ticker-level real coverage, only **10.9% of all 732 trades** contain a real snapshot with the exact assumed expiration in it.

**Scaled by ticker, not just by trade**: of 485 distinct tickers ever traded, only 119 (24.5%) ever had even one trade land on a Friday. Directly tested: 17 of 116 individually-tested tickers (14.7%) confirmed to have a real tradable contract.

---

## 4. Data sourcing: what's real, what's synthetic, what each vendor can and can't do

| Source | Real or synthetic | Strengths | Structural gaps |
|---|---|---|---|
| `backtest/data_loader.py::model_chain_snapshot` (this project's own) | **100% synthetic** (Black-Scholes) | Never empty, any date | Zero skew, zero OI/volume, not real |
| DoltHub (free, own SQL-over-HTTP API) | **Real**, confirmed via skew-fingerprint | Real bid/ask/mid/Greeks | No open interest or volume columns AT ALL (schema gap, not coverage); EOD only; 54.6% exact-date hit rate, 233/485 traded tickers confirmed zero data anywhere |
| onclickmedia.com (paid, $15/mo Curated tier) | **Real**, cross-validated directly against DoltHub: 28 overlapping quotes, 78.6% exact match on both bid+ask, 92.9% on ask alone | Real bid/ask/**bid_size/ask_size/open_interest/volume** (richest schema of any source checked); full chain unlocked on paid tier; rate limit removed (20/20 burst succeeded vs. free tier's 15-90 min blocks) | Curation limit only pre-2025-01-01 (this project's whole backtest window is after that cutoff, so not a real limitation here); still EOD only |

**Free-tier verification discipline** (important, repeatable pattern): the free tier's advertised "1 year" window was empirically only ~5.5 months (boundary tested directly: 2026-04-01 worked, 2026-03-01 didn't) — a real gap between marketing and reality, found before spending money. Purchased the paid tier only after independently confirming accuracy; verified the purchase's own claims live afterward (full chain, no rate limit) rather than trusting the pricing page at face value.

**Full real-data pull, 2026-09-03**: `scripts/download_onclickmedia_options.py` pulled all 485 traded tickers' entry+exit dates — 470/485 (96.9%) gained real coverage, 685,279 new rows, 1,464 requests, zero failures after fixing a real encoding bug (`resp.json()` intermittently corrupted large gzip responses with no declared charset; fixed via `json.loads(resp.text)`).

**The critical caveat, easy to misread**: combined real coverage is 95.5% of trade-dates and 97.7% of tickers — but that only means "a real chain exists for that date," not "the assumed contract is in it." The real, meaningful number is **10.9%** (§3) — more data closed the coverage gap almost completely without moving the contract-existence number at all, which is exactly what the theory predicted and is itself a form of verification.

---

## 5. The first fully real-data backtest (2026-09-03) — the actual answer, on a narrow slice

For the 70 trades (of 732) where the exact assumed contract genuinely existed on both entry and exit dates, P&L was reconstructed entirely from real quotes — zero synthetic pricing anywhere in the computation (`scratchpad/real_backtest_exact_match_subset.py`):

| | n | Total P&L | Win rate | PF |
|---|---|---|---|---|
| Synthetic (original backtest, same 70 trades) | 70 | $55,278 | 75.7% | 4.90 |
| **Real, conservative (sell@bid, buy back@ask)** | 70 | **−$70,151** | 31.4% | **0.17** |
| **Real, mid-price** | 70 | **$15,852** | 57.1% | **2.04** |

At real conservative pricing: a clear loser. At real mid-price (optimistic but not unreasonable): smaller than claimed but still positive.

**Splitting by real Kelly conviction produced a new, partially complicating result** — the "high conviction survives stress better" pattern found in every earlier (synthetic/proxy-based) test **held at real mid-price** (PF 4.08 vs 1.17) but **flipped at real conservative pricing** (positive-edge bucket lost more: PF 0.10 vs 0.37). Root-caused, not noise: 2 of 11 positive-edge trades (both large-quantity: CNS 33 contracts, WAFD 21 contracts) caused 89% of that bucket's loss. Mechanism: Kelly sizing scales position size *up* with conviction, so real spread cost — which scales with size — hits high-conviction trades harder in dollar terms, exactly when the strategy's own design makes those positions bigger. Not universal (RCAT, the largest position at 321 contracts, made real money — presumably a genuinely tight-spread name). n=11 is too small to overturn the broader pattern, but it's a real, mechanistically sound result no earlier flat-percentage friction sweep could reveal.

**Real open interest/volume, first time ever available**: only 3/70 trades (4.3%) show zero real OI on both legs — most structurally-real trades also had genuine market depth. A rare positive finding.

---

## 6. Bugs found and fixed this program (chronological, for anyone auditing the work)

- **Iron condor sizing** — corrected twice (a "never sizes" claim was itself wrong, then a follow-up "~61%" fix was also wrong due to a stale decision-log flag; true result: 264/264 succeed once sizing is reached).
- **Composite-score gating** — built, tested worse, left unconditionally active in code for hours (a real near-miss, caught via an unrelated sweep's trade count); now gated behind a default-off flag.
- **Cooldown persistence** — was pure in-memory, dead across process restarts; fixed via a new state table + StateManager, verified by 11 restart/parity tests.
- **Units-scale bug, found twice independently** (`implied_move_forensics.py`, then `entry_exit_realism_split.py`): real per-share quotes compared directly against already-×100×qty-scaled synthetic dollar figures with no `CONTRACT_MULTIPLIER` correction — flipped a finding's direction entirely (+50.9% overstatement reported, corrected to −48.1% understatement) and produced an impossible 100%-win-rate result the second time, which is what actually revealed it. Lesson: sanity-check outputs for impossible values, don't just trust the pipeline.
- **Exit pricing bug** (§2, item 4) — found via real-vs-synthetic exit cost forensics, fixed, all tests pass.
- **Holiday-calendar bug** (§2, item 6) — root-caused, not yet fixed.
- **Test fixture staleness** after the exit-pricing fix — a static test chain didn't reprise for a new day's spot; fixed by supplying an explicit chain override matching an existing test's pattern.
- **onclickmedia JSON encoding bug** (§5) — `resp.json()` corrupted large responses; fixed via `json.loads(resp.text)`.
- **Rate-limit discipline** — batch-scripted API queries reliably triggered 15-90 min blocks on the free tier regardless of pacing (a session-level quota, not a throughput throttle); resolved by switching to individually-issued queries, and later by the paid tier removing the limit entirely (verified: 20/20 rapid requests, zero delay, zero blocks).

---

## 7. Current honest verdict

**The specific $782,338/732-trade result is confirmed not real.** Every real-data test performed — real paper trading (13 trades, net −$703 despite favorable zero-slippage execution), the 70-trade fully-real backtest (conservative pricing PF 0.17), every realistic-friction stress sweep — points negative-to-marginal, not confidently profitable.

**The underlying thesis is still real, independent of all of the above**: realized earnings moves are smaller than implied moves, persistently, measured directly from real prices with zero synthetic component (median RM/EM = 0.479 across all 732 trades).

**Whether any redesigned version of this strategy has genuine, tradeable edge is still open** — not proven, not disproven. Arguments for "maybe": the underlying thesis is real; real mid-price backtesting is still marginally positive; the high-conviction subset has outperformed at every test except one small-sample exception. Arguments for "probably not as currently built": real conservative pricing is clearly negative; real paper trading is negative; the strategy can only ever trade its assumed structure on ~11-21% of its own decisions, and even Kelly's own sizing logic can work against it under real spread cost.

**Recommendation already given to the user**: stop trading the current design as-is; the case for a narrower, redesigned version (see §8) is unresolved, not closed.

---

## 8. Open work — not yet done

1. **Decide on and possibly fix the holiday-calendar bug** (§2, item 6) — reuse `execution/scheduling.py::is_trading_day`'s logic in the backtest's day-generator rather than building a second holiday calendar.
2. **Test the "nearest real expiration" redesign** on the 597-trade "real data exists, wrong expiration" bucket newly available after the full onclickmedia pull — this is a genuinely different strategy (multi-day hold, real PEAD exposure), not a filter tweak, and has never been validated.
3. **TWS/live paper trading is currently stalled** — the main 16:15 ET cycle has been crash-looping since IB Gateway went down; confirmed connection-refused, not a code bug; a graceful-skip fix has been proposed but not built.
4. **A separate, older, not-yet-executed plan exists** (`sprightly-growing-beaver.md`) targeting a different open question — whether the original 87-ticker active pool's backtest profitability survives genuine out-of-sample testing (2021-2024, via Alpha Vantage's full-history earnings endpoint, since yfinance's free tier only returns ~1.5-2 years trailing). That plan also includes an iron-condor risk-cap port from `etf_premium.py`, an incremental ticker-rating engine, and IBKR incremental-fetch wiring. Not started as of this log.
5. **CU-SRT re-derivation of `decompose_event_iv`** — a symbolic-regression-tournament prototype found the current formula overshoots real implied vol ~3.7× and loses to raw undecomposed IV across all 7 tested quarters — real finding, but has an un-addressed strike-selection-cascade caveat, not deploy-ready.
6. **The exploratory-sizing floor counterfactual** — disabling it: 732→142 trades, only −9.3% P&L, but Sharpe 0.361→1.234, PF 8.71→29.38 (on the synthetic backtest — not yet re-tested on real data at scale). Frozen, not deployed, pending explicit discussion given the ~80% trade-count drop it implies.

---

## 9. Where to look for more detail

This log is a summary; six detailed reports (published as Claude Artifacts) carry the full methodology, tables, and per-trade numbers behind every claim above:

- **"Earnings Premium: Where Things Stand"** — consolidated status dashboard, updated in place as findings land: https://claude.ai/code/artifact/eb02494d-4c0b-4159-aac5-b39473360540
- **"System Anatomy"** — full technical reverse-engineering, equivalence audit, counterfactuals: https://claude.ai/code/artifact/4ba5f9d1-ca74-440a-92ad-035b7133ba54
- **"Execution & Sizing Validation"** — order-path trace, bug/choice/unknown classification: https://claude.ai/code/artifact/7edb0285-62e3-49b9-a41c-b082b47e92cd
- **"Can This Strategy Survive Reality?"** — 9-phase adversarial audit, edge-survival waterfall: https://claude.ai/code/artifact/4816d760-c9c3-4fec-a3aa-2a66778f5f53
- **"Can the Edge Be Measured?"** — data reconstruction, forensics, contract-existence check: https://claude.ai/code/artifact/5ba66daa-d5e1-4733-b4ea-6646342516c9
- **"Two Papers, Applied"** — external research fit assessment (CU-SRT, cross-impact model): https://claude.ai/code/artifact/480bf781-2cb8-475a-ab0d-05482bcf734b

Persistent memory of every individual finding, in more granular form, lives in this session's memory system (`earnings_premium_*.md` files) — useful for a future AI session resuming this work to check before re-deriving something already established.
