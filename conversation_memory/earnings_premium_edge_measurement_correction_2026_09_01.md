---
name: earnings_premium_edge_measurement_correction_2026_09_01
description: "2026-09-01: a units-scale bug (real dolthub quotes never multiplied by contract_multiplier=100 before comparing to already-scaled synthetic credit figures) flipped the implied-move forensics finding's direction. Corrected + the entry/exit realism split (Scenarios A/B/C) run with the fix already applied: the real degradation concentrates at EXIT, not entry."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-09-01T07:34:07.400Z
---

**The bug**: `credit_received` (and `synthetic_credit_per_contract`/`synthetic_exit_cost_per_contract` derived from it) is already multiplied by `contract_multiplier` (100) and `qty` — confirmed in `strategies/earnings_premium.py:enter_position`. Real dolthub `bid`/`ask`/`mid` columns are raw per-share option prices. Two analytics scripts (`scratchpad/implied_move_forensics.py` and the first version of `scratchpad/entry_exit_realism_split.py`) compared these directly with no ×100 scaling on the real side. The bug produced a plausible-looking ~50 (as a ratio) which got misread as "50%" instead of recognized as the ~5000% a real bug of this magnitude implies — the main reason it survived a first sanity check. Caught when Scenario B of the entry/exit split (below) came back with an impossible 100% win rate / infinite profit factor.

**Corrected implied-move finding (Phase 7, n=371, same sample)**: median error -48.1% — **synthetic UNDERSTATES the real quoted mid straddle price**, not overstates it. Only 11.3% of trades show overstatement (was reported as 100%). See [[earnings_premium_edge_measurement_2026_08_31]] for the original wrong number and the correction note.

**Entry/exit realism split (report's Phase 6, Scenarios A/B/C), run correctly from the start**:

| Scenario | n | Total P&L | PF | Win rate | vs. baseline on same subset |
|---|---|---|---|---|---|
| Baseline (same joined trades) | 351/325/322 | $311k/$321k/$321k | 8-12 | 76-80% | reference |
| A: real entry @ bid, synthetic exit | 351 | $227,719 | 5.90 | 63.8% | weaker but still solidly profitable |
| A: real entry @ mid | 351 | $637,557 | 36.87 | 80.6% | BETTER than baseline |
| B: synthetic entry, real exit @ ask | 325 | **-$610,889** | **0.04** | 17.2% | catastrophic |
| B: synthetic entry, real exit @ mid | 325 | -$255,498 | 0.12 | 30.8% | still catastrophic |
| C: real both, conservative (bid/ask) | 322 | -$708,232 | 0.03 | 18.6% | catastrophic |
| C: real both, mid/mid | 322 | $51,878 | 1.65 | 56.5% | roughly breakeven |

**The real answer to "is edge destroyed at entry, exit, or both": primarily at EXIT.** Entry-side realism alone (Scenario A) barely dents the strategy and can even look better than baseline at mid-pricing. Exit-side realism alone (Scenario B) is catastrophic on its own — buying back at a real ask when the synthetic backtest's own exit-cost estimate is frequently exactly $0.00 (spot-checked: STBA, LUV, TSN, EQR, NXPI, DIS all show `synthetic_exit_cost_per_contract=0.0` while the real exit ask ran $122-$740).

**This connects directly to, and gives real dollar teeth to, a previously-deprioritized finding**: [[earnings_premium_iv_crush_exit_label_finding]] found 100% of exits hit 0-DTE Black-Scholes degeneracy where `current_iv` silently falls back to `baseline_iv`, and characterized it as "P&L unaffected, diagnostics only, not fixed yet." That claim was about the EXIT-REASON LABEL not affecting the P&L FORMULA (still true) — it did NOT claim the computed exit cost matches real market reality (never tested until now). This new evidence shows the computed exit cost is frequently far below what a real market would have charged to close, sometimes exactly zero when a real ask exists at $1-7+/share. The exit-pricing degeneracy is not a cosmetic diagnostic issue — it's a likely primary driver of the backtest's overstated profitability, more consequential than the entry-pricing question the report originally flagged as "most important."

**How to apply**: (1) if asked about the implied-move/entry-pricing finding, use the corrected numbers (-48.1% median, understatement) not the original wrong ones (+50.9%, overstatement) — both this file and the corrected artifact section supersede the original claim. (2) The 0-DTE exit-pricing degeneracy should be re-prioritized as a real, high-impact, unfixed issue, not left in "diagnostics only" status. (3) Any future real-data comparison script must explicitly scale raw per-share dolthub quotes by `contract_multiplier` (100) before comparing to any already-scaled dollar figure in this project (`credit_received`, `realized_pnl`, `bpr`, etc.) — this is now a documented, easy-to-reintroduce trap.
