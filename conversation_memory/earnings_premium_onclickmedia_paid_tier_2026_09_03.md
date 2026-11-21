---
name: earnings_premium_onclickmedia_paid_tier_2026_09_03
description: "2026-09-03: purchased onclickmedia's $15/mo Curated tier, verified it live (full chain unlocked, rate limit removed, structural misses unchanged confirming they're real not free-tier artifacts), then ran a full real-data pull against all 485 traded tickers: 470/485 (96.9%) gained real coverage, 685,279 new real chain rows, 1,464 requests, zero failures after fixing a resp.json() encoding bug. Combined with DoltHub, exact-date coverage rose from 54.6% to 95.5%, but only 10.9% of trades contain the EXACT assumed expiration (confirms contract-existence is structural, not a coverage gap)."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-09-12T22:30:12.446Z
---

**What was verified live, with the real paid key** (script: `scripts/download_onclickmedia_options.py`):
- Full strike chain unlocked (99 strikes / 198 rows for AAPL vs. free tier's capped 16 strikes).
- Rate limit removed: 20/20 rapid requests succeeded with zero delay (same burst pattern blocked the free tier for 15-90 min repeatedly earlier this session).
- Structural misses (non-Friday expirations) and Friday-aligned misses returned the SAME "expiration not found" on the paid key as the free tier — confirms those were never a free-tier/curation artifact, they're genuinely real market facts.
- Pricing page detail worth remembering: Curated tier's "limited to curated tickers" restriction only applies to dates BEFORE 2025-01-01. This project's entire canonical backtest window (2025-01-28 to 2026-07-27) is after that cutoff, so full-universe coverage was expected and was confirmed.

**Real bug found and fixed in the download script**: `resp.json()` intermittently corrupted large (1MB+) gzip-compressed responses with no explicit charset in Content-Type (reproducible on AAPL's 2,330-contract/20-expiration response) — "Expecting value" JSON parse errors at a specific byte offset. Fix: use `json.loads(resp.text)` instead of `resp.json()` — parsed the identical response correctly every time in side-by-side testing. Also bumped per-request timeout 20s->45s for large chains.

**Full pull result** (all 485 traded tickers, entry+exit date each, ~970 requests planned, 1,464 actual after resume-merging with the bounded test runs): 470/485 tickers (96.9%) gained real coverage, 685,279 new rows, 15 tickers 0-covered, 56 initial failures (mostly real market holidays returning 404 instead of an error body — not a bug, a correct "market was closed" answer) all resumable.

**The critical, easy-to-misread result — READ THIS BEFORE CITING A COVERAGE NUMBER**: combined DoltHub+onclickmedia exact-date coverage is 95.5% (699/732) and ticker-level coverage is 97.7% (474/485) — but that only means "a real EOD snapshot exists for that ticker on that date," NOT "the strategy's assumed next-day expiration is in it." Checked precisely: only **80/732 trades (10.9%)** have a real snapshot AND contain the exact assumed expiration. 81.6% (597 trades) have real data for that date but the assumed expiration isn't listed (a different real expiration is). 7.5% (55 trades) have no real data at all. **This is the same [[earnings_premium_contract_existence_gap_2026_09_02]] finding, reconfirmed at full scale: more/better data sources cannot fix a structural market-calendar mismatch.**

**How to apply**: never quote the 95.5%/92.5% "coverage" numbers alone as evidence the data problem is solved — always pair with the 10.9% exact-match number, or it will be read as far more optimistic than it is. The 597-trade "real data exists, wrong expiration" bucket is a genuine new asset though — it's the raw material needed to test a redesigned "hold until nearest real expiration" strategy variant, which wasn't possible before this pull.
