---
name: earnings_premium_finnhub_calendar_retry_fix
description: "2026-08-31: scripts/download_earnings_calendar_forward.py crashed with an unhandled traceback on a Finnhub 503, repeating identically on every ~15-min scheduled poll for hours (pure monitor noise, not a trading-path issue). Added retry-with-backoff + graceful degradation (leaves the existing calendar file untouched, exits 0) instead of crashing. Finnhub recovered on its own; the fix guards against the next occurrence."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-31T10:29:32.991Z
---

First real Monday (2026-08-31) trading-day signal: the standing monitor watching `logs/earnings_paper_cycle.log` for crash signatures fired repeatedly (6+ times over ~1.5 hours) on the identical `requests.exceptions.HTTPError: 503 Server Error` from Finnhub's `/calendar/earnings` endpoint inside `scripts/download_earnings_calendar_forward.py` — a separate, non-critical calendar-refresh step in the scheduled wrapper, NOT the actual `alpha_bot_engine.py` trading path (which kept correctly gating on run-time throughout, unaffected).

**Root cause of the noise, not the trading risk**: the fetch had no retry logic at all — one transient 503 produced an unhandled exception and a full traceback on stdout, and since the wrapper re-invokes this script every ~15 minutes regardless of outcome, the SAME failure re-logged identically each time, needlessly re-triggering the crash-signature monitor with zero new information each cycle.

**Fix**: `fetch_forward_calendar` now retries up to 3x with a 5s linear backoff on 5xx/connection errors (NOT on 4xx — a bad API key won't fix itself on retry). `main()` catches an exhausted-retries failure and degrades gracefully: prints one concise warning, leaves the existing `--output` CSV completely untouched (a ~1-week earnings calendar doesn't meaningfully change within a few hours), and exits 0 — only exits 1 if there's no prior calendar file to fall back to at all. 7 new tests in `tests/test_download_earnings_calendar_forward.py` (retry-then-succeed, retry-exhausted, 4xx-not-retried, connection-error retry, graceful degradation with/without a prior file). 733/733 total tests pass.

**Outcome**: Finnhub recovered on its own within the same session (a manual re-run succeeded cleanly, 178 entries). No trading impact at any point — this was purely a log-noise/observability issue, caught and fixed the same day it first appeared, which is the whole point of the standing monitor.

**How to apply**: if this monitor fires again on a DIFFERENT signature (not this exact Finnhub 503), it's genuinely new — investigate fresh, don't assume it's the same already-fixed issue.
