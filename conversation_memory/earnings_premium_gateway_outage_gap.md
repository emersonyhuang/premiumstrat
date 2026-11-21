---
name: earnings-premium-gateway-outage-gap
description: "alpha_bot_engine's paper-trading loop has crash-looped from IB Gateway being unreachable, with no alerting to catch it — check logs before trusting \"no candidates\" explanations."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-26T14:53:21.057Z
---

`alpha_bot_engine`'s live paper-trading loop for `earnings_premium` needs **IB Gateway** (not TWS) reachable on `127.0.0.1:4002` at its 16:15 ET run gate to fetch chains and place orders (`.env`'s `IBKR_PORT=4002` is Gateway's paper port, not TWS's 7497).

Found 2026-08-26: `logs/earnings_paper_cycle.log` shows 185 total `"ERROR: paper earnings run exited with code 1"` crashes since 2026-07-31, from `ConnectionRefusedError` on port 4002 — including full crash-loop evenings on 2026-08-20 and 2026-08-21 (31 failed retries each, roughly every 15 minutes all night, never completing a scan). The bot's `last_run_date` was stuck at 2026-08-18, which had earlier been explained to the user as "no qualifying earnings candidates since then" — that explanation was wrong for at least those two days; Gateway was actually down. Port 4002 answered when checked live on 2026-08-26 (Gateway was up at that moment), but there is **no alerting** on this failure mode — it can recur silently and cost real trade opportunities.

**Why this matters:** journal-based "quiet stretch" or "no trades" observations about this bot should not be taken at face value without also checking `logs/earnings_paper_cycle.log` for crash-loop errors first — the two look identical from the trades table alone (no new rows either way).

**How to apply:** Before explaining an apparent gap in paper-trading activity, grep `logs/earnings_paper_cycle.log` for `ConnectionRefusedError`/`exited with code 1` around the relevant dates. If asked to improve reliability here, adding a monitoring/alert on repeated run-exit failures (not yet built) would directly close this gap.
