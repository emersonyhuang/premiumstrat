#!/bin/bash
set -e
cd /c/Users/BC-Tech/alpha_bot_engine

run_one() {
  local val=$1
  local label=$2
  echo "=== $label (EARNINGS_KELLY_FRACTION=$val) ==="
  python scratchpad/run_pool_v2_sweep_config.py output/earnings_calendar_extended_v67.csv output/earnings_ticker_quality_summary.csv scratchpad/pool_full_rated.txt EARNINGS_KELLY_FRACTION "$val" 2>&1 | grep -E "SUMMARY|Traceback|Error" | head -5
  echo ""
}

run_one 0.05  "Kelly 0.2x current"
run_one 0.075 "Kelly 0.3x current"
run_one 0.10  "Kelly 0.4x current"
run_one 0.15  "Kelly 0.6x current"
run_one 0.175 "Kelly 0.7x current"

echo "=== KELLY SWEEP DONE ==="
