---
name: earnings-premium-selection-bias
description: "The earnings_premium VRP campaign's ticker-pool selection method has a real in-sample bias; paper trading, not the backtest $977,683 figure, is the trusted signal going forward."
metadata: 
  node_type: memory
  type: project
  originSessionId: 2558009f-6cf0-4068-911a-7f3d6ce20dd8
  modified: 2026-08-17T02:57:18.004Z
---

The alpha_bot_engine "earnings_premium" options strategy (short strangles harvesting the volatility risk premium around earnings) had been driven for many rounds by a "keep only if marginal backtest P&L is positive" rule: each new candidate ticker was tested by simulating trades over the *same* fixed window (2025-01-28 to 2026-07-27) whose cumulative P&L was then reported as the campaign's headline number. Across ~27 sourcing rounds and thousands of tickers screened, this is textbook in-sample selection via massive multiple comparisons — the $977,683 backtest figure (87-ticker pool) reflects a curated survivor set, not demonstrated forward edge.

**Validation performed (2026-08-17):**
- Concentration check passed: 82/87 tickers individually net-positive, top-10 tickers only 37.9% of profit, biggest single trade only 2.5% of total.
- Quarter-by-quarter robustness passed: all 7 quarters in the window were independently net-positive.
- A genuine 2021-2024 out-of-sample backtest (a period the selection rule never touched) was attempted but is **structurally blocked**: `scripts/download_earnings_calendar_yfinance.py` calls yfinance's `Ticker.get_earnings_dates()`, which — regardless of the `limit` parameter passed (DEFAULT_LIMIT=40) — only actually returns roughly the trailing ~1.5–2 years from Yahoo's free endpoint. As a result, 86 of the 87 pool tickers have **zero** calendar-listed earnings events before 2025-01-28 in `earnings_calendar_test_v67.csv`. Only PCRX (pulled from an older/different source early in the campaign) has real pre-2025 dates; its standalone 2021-2024 result (13 trades, 12W/1L, +$36,825) is genuinely out-of-sample and encouraging, but is one ticker, not the pool.
- Getting real multi-year OOS coverage for the rest of the pool would need a different historical earnings-date source (e.g. SEC EDGAR filing-date history) — not pursued.

**Why:** User (2026-08-16/17) pushed back on the "keep grinding tickers to reach $1M" framing, correctly identifying the selection-bias mechanism. Decision made together: stop treating the backtest number as the goal, stop launching further ticker-sourcing rounds (round 27 paused after chunk e, zero net contribution across all of round 27 anyway), and lean on the live IBKR paper account — which trades the already-selected pool forward, untouched by any selection process — as the one trustworthy signal. As of the decision point: 9 paper trades, -$1,035 realized, 77.8% win rate, dominated by one NBIS blowout (-$4,257) bigger than all wins combined — small sample, but it's the real one.

**How to apply:** In any future session on this project, do not resume the "source new tickers, keep only if marginal backtest P&L > 0" campaign or treat "$1M backtest cumulative P&L" as a goal unless the user explicitly asks to resume that track. Default to reporting/monitoring live paper-trading results (`journal/trades.sqlite3` mode='paper', `logs/earnings_paper_cycle.log`) as the metric that matters. See [[paper-trading-dashboard]] if a memory for that exists.
