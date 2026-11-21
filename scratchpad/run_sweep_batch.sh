#!/bin/bash
set -e
cd /c/Users/BC-Tech/alpha_bot_engine

run_one() {
  local key=$1
  local val=$2
  local label=$3
  echo "=== $label ($key=$val) ==="
  python scratchpad/run_pool_v2_sweep_config.py output/earnings_calendar_extended_v67.csv output/earnings_ticker_quality_summary.csv scratchpad/pool_full_rated.txt "$key" "$val" 2>&1 | grep -E "SUMMARY|Traceback|Error" | head -5
  echo ""
}

run_one EARNINGS_KELLY_FRACTION 0.375 "Kelly 1.5x current"
run_one EARNINGS_KELLY_FRACTION 0.125 "Kelly 0.5x current"
run_one MAX_RISK_PER_TRADE_PCT 0.05 "Per-trade cap 5%"
run_one MAX_RISK_PER_TRADE_PCT 0.08 "Per-trade cap 8%"
run_one EARNINGS_MAX_PORTFOLIO_ALLOCATION_PCT 0.30 "Portfolio cap 30%"

echo "=== SWEEP BATCH DONE ==="
