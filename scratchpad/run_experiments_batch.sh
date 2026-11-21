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

# Kelly fraction: re-validate the 0.15 sweet spot on the CURRENT (post-fix) baseline
run_one EARNINGS_KELLY_FRACTION 0.125 "Kelly 0.125 (re-validate)"
run_one EARNINGS_KELLY_FRACTION 0.15  "Kelly 0.15 (re-validate)"
run_one EARNINGS_KELLY_FRACTION 0.175 "Kelly 0.175 (re-validate)"

# Hard tail-risk veto ratio
run_one EARNINGS_V2_HARD_VETO_WORST_RATIO 4.0 "Hard veto ratio 4.0"
run_one EARNINGS_V2_HARD_VETO_WORST_RATIO 6.0 "Hard veto ratio 6.0"

# Cooldown window
run_one EARNINGS_V2_COOLDOWN_EVENTS 0 "Cooldown disabled (0 events)"
run_one EARNINGS_V2_COOLDOWN_EVENTS 2 "Cooldown 2 events"
run_one EARNINGS_V2_COOLDOWN_EVENTS 3 "Cooldown 3 events"

# Liquidity threshold
run_one EARNINGS_V2_MIN_LIQUIDITY_SCORE 0.7 "Liquidity threshold 0.7"

# Richness threshold
run_one EARNINGS_V2_MIN_RICHNESS_Z 0.5 "Richness threshold 0.5"
run_one EARNINGS_V2_MIN_RICHNESS_Z 1.0 "Richness threshold 1.0"

echo "=== EXPERIMENTS BATCH DONE ==="
