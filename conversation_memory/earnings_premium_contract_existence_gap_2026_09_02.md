---
name: earnings_premium_contract_existence_gap_2026_09_02
description: "2026-09-02: formalized the contract-existence finding into both published reports. 79.2% of the 732 canonical trades assume an option expiration (next business day after earnings) that near-certainly never existed as a real listed contract — verified 8/9 individually against a live API, and sized analytically across the full manifest. Now a 4th triggered stop condition in 'Can the Edge Be Measured?' and a new confidence-lowering finding in 'Can This Strategy Survive Reality?'."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-09-02T09:09:43.899Z
---

Full detail: "Can the Edge Be Measured?" Phase 8B — https://claude.ai/code/artifact/5ba66daa-d5e1-4733-b4ea-6646342516c9
Cross-referenced in: "Can This Strategy Survive Reality?" — https://claude.ai/code/artifact/4816d760-c9c3-4fec-a3aa-2a66778f5f53

**The finding, restated**: most single-name US equity options only list weekly (Friday) or monthly (3rd-Friday) expirations — not an arbitrary next-business-day date. This strategy always enters with expiration = literal next business day after the earnings announcement. Only a small set of daily/0DTE-eligible names (index ETFs, a handful of mega-caps) would ever have a real contract there.

**Sized across the full 732-trade manifest** (pure calendar arithmetic, no new API calls): 41 trades (5.6%) land on a 3rd Friday — real listing essentially guaranteed. 111 (15.2%) land on some other Friday — real only if that ticker specifically has weekly listings, unverified per-ticker. **580 (79.2%) don't land on a Friday at all** — near-certainly no real listed contract for a typical mid/small-cap.

**Cross-checked directly, one query at a time** (batch/scripted attempts against the vendor triggered hours-long blocks twice — this had to be done as genuinely separate manual requests, no script/loop): **60 of the 124 in-window trades tested individually** (half the free-tier-covered population). Once the non-Friday pattern showed zero exceptions, remaining testing was prioritized toward the genuinely uncertain Friday-aligned bucket.

**FINAL, COMPLETE result, 2026-09-02: all 124 in-window trades tested — not a sample, the full population.**

| Bucket | n | Real hits | Rate |
|---|---|---|---|
| Non-Friday | 98 | 1 (ACN/Accenture, Thursday exp.) | **1.0%** |
| Friday-aligned | 26 | 16 | **61.5%** |
| Combined | 124 | 17 | 13.7% |

Confirms "Friday necessary but not sufficient" precisely: even large liquid names (Citigroup, Broadcom, ASML, Copart, Booz Allen) failed on non-Friday dates; only Accenture (ACN) was a genuine exception out of 98. The Friday-aligned population itself is 26/124 = 21.0% of in-window trades — matching the full-manifest pure-calendar estimate (20.8%) almost exactly, now cross-validated at 100% coverage rather than a proxy. Both published reports updated with these final numbers, superseding the earlier 9-trade and 60-trade interim samples.

**Bonus finding, unresolved**: testing CSW and SKY at their assumed entry date (2026-05-25) returned "Date does not exist" — that date is Memorial Day, a US market holiday. At least these two manifest trades were scheduled to enter on a day markets were closed. Flagged in both reports as a real, separate, NOT-yet-investigated calendar-handling question — could indicate a broader bug in the earnings-date pipeline's holiday handling, unverified beyond these 2 trades.

**Where this sits relative to everything else found this session**: upstream of price, execution, and liquidity. Not "was it priced/filled realistically" — "could this contract have been bought or sold at all." Now the report's 4th triggered stop condition (of 7): "The assumed contract does not exist in the real market on the assumed date."

**What it does NOT prove**: that 580 trades are worthless or that the thesis is wrong. The strategy's live/paper code path (`build_entry_proposal`'s `max_expiration_probe_days`) already has logic to probe forward for a real listed expiration — it's just never exercised meaningfully in backtest, because `model_chain_snapshot` always synthesizes a chain for whatever date is asked, so the probe never needs to fall back. A real trade might have used a 2-4-day-out expiration instead of 1 day — different decay, different realized-move statistics than what the backtest's edge was ever actually measured against.

**How to apply**: this is now baked into both published reports' stop-conditions/confidence-scoring sections, not a standalone side-finding. If asked "how many stop conditions are triggered," the answer is 4 of 7 (was 3 of 6 before this).

**Cross-check CLOSED, same day**: does the high-conviction Kelly-edge subset (Phase 9's conviction buckets) skew toward the Friday-aligned "safer" bucket? Cross-tabulated directly: positive-Kelly-edge trades are 26.7% Friday-aligned vs. 20.8% population-wide (73.3% vs. 79.2% non-Friday) — a real, modest positive alignment (n=146, ~6pt gap vs ~7pt standard error, suggestive not conclusive), NOT a resolution. Even the surviving high-conviction trades are still 73.3% non-Friday. The floor-only bucket (586 trades) tracks the overall population almost exactly. The two findings partially offset, not fully. Now documented directly in "Can the Edge Be Measured?" Phase 8B and Phase 13.
