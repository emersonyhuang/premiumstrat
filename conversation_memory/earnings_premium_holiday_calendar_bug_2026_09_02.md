---
name: earnings_premium_holiday_calendar_bug_2026_09_02
description: "2026-09-02: root-caused the CSW/SKY Memorial Day finding — it's not isolated. The BACKTEST trading-day generator (pd.bdate_range, used project-wide in alpha_bot_engine.py's backtest commands and all canonical-run scripts) has ZERO holiday awareness, unlike the LIVE/paper path (execution/scheduling.py::is_trading_day, which correctly excludes 9 of 10 real NYSE holidays via USFederalHolidayCalendar, with an already-documented Good Friday gap). 18 of 732 canonical trades (2.5%) were entered on a real market holiday; $6,959 total P&L (0.9% of canonical total), 94.4% win rate on that subset."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-09-02T09:25:10.624Z
---

**Root cause, precisely**: the raw earnings calendar data (`output/earnings_calendar_extended_v67.csv`) genuinely lists `2026-05-25,CSW` and `2026-05-25,SKY` — the calendar SOURCE reported these dates, not a bug in this project's own date arithmetic. The actual bug is downstream: `alpha_bot_engine.py::cmd_backtest_etf` (line 263) and `cmd_backtest_earnings` (line 297), plus every scratchpad canonical-run script that mirrors them, generate the backtest's trading-day sequence via `trading_days = list(pd.bdate_range(args.start, args.end))` — this excludes weekends only, NOT US market holidays. So whatever date the calendar source reports gets treated as a tradeable day without ever being checked against a real holiday calendar.

**This is NOT symmetric with the live/paper path.** `execution/scheduling.py::is_trading_day` already does this correctly — checks weekday AND cross-references `USFederalHolidayCalendar`, with an existing, deliberate, documented caveat that Good Friday (an NYSE closure, not a federal holiday) can still slip through ("a false positive here is harmless -- the chain/price data source simply won't have a fresh bar for that date"). So the backtest and the live path have genuinely different, divergent calendar logic: live excludes 9 of 10 real NYSE holidays; backtest excludes 0.

**Full scope, sized across all 732 canonical trades** (real NYSE holiday list, 2025-01-28 to 2026-07-27):
- **18 trades entered on a holiday** (2.5%): 8 on Presidents Day (TNC, WAY, HUN, FLR 2025; KRG, WAY, IDYA, SUN 2026), 2 on Good Friday (DX, BOH), 1 on Labor Day (NIO), 5 on MLK Day (FITB, MMM, UAL, DHI, USB), 2 on Memorial Day (CSW, SKY).
- **3 trades exited on a holiday** (INDB, BANF on Good Friday 2025; WSBF on Presidents Day 2026).
- **P&L impact of the 18 holiday-entry trades: $6,959 total (0.9% of the canonical $776,397/$782,338), 94.4% win rate** — notably higher than the strategy's overall ~77-80% win rate, though n=18 is too small to read much into that. Small dollar impact, but a real correctness issue: these trades could not have been entered in a real live/paper run, since `is_trading_day` would have correctly skipped them and the cycle would never have run that day.

**Connects to, and extends, the contract-existence finding** ([[earnings_premium_contract_existence_gap_2026_09_02]]) — a second, independent way the backtest counts trades that could not have happened in the real market. Also a gap the earlier "Backtest vs Paper Behavioral Equivalence Audit" (done earlier this session, part of the original "Can the Edge Be Measured?" 13-point research plan) did not catch — worth noting as a real miss in that audit's own coverage.

**Not fixed** — root-caused and sized only, per the user's request to investigate, not remediate. A real fix would mean either: (a) generating backtest trading-day sequences via the SAME `is_trading_day`-style holiday-aware logic the live path already has (the more consistent, lower-effort fix — reuse existing code, don't duplicate it), or (b) filtering the earnings calendar source itself to shift/drop holiday-landing dates before they ever reach the backtest loop. Not decided; flagged for a future call, not deployed.

**How to apply**: if asked "is this just CSW and SKY," the answer is no — 18 trades project-wide, this exact holiday list. If asked to fix it, option (a) above (reuse `execution/scheduling.py::is_trading_day`) is the more consistent, less redundant approach and would also close the Good-Friday gap for free if `is_trading_day` itself is ever tightened later.
