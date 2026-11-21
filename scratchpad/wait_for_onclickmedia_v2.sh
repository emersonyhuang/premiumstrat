#!/bin/bash
DEADLINE=$(( $(date +%s) + 90*60 ))
TICKERS=("MSFT" "NVDA" "AMZN" "GOOGL" "META" "JPM" "XOM" "V" "UNH" "HD" "PG" "MA" "KO" "PEP" "WMT" "DIS" "BA" "IBM" "GE" "CAT")
i=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  T=${TICKERS[$((i % ${#TICKERS[@]}))]}
  i=$((i+1))
  STATUS=$(curl -sS -m 15 -o /tmp/ocm_probe.json -w "%{http_code}" "https://api.onclickmedia.com/options/?ticker=${T}&date=2026-08-14&expiration=2026-08-21&data=all&output=json-v1" 2>/dev/null)
  if [ "$STATUS" = "200" ]; then
    BODY=$(head -c 200 /tmp/ocm_probe.json)
    if echo "$BODY" | grep -q '"error"'; then
      echo "[$T] 200 but app-level error: $BODY -- retrying in 180s..."
    else
      echo "ONCLICKMEDIA_UNBLOCKED ticker=$T status=$STATUS body_preview=$BODY"
      exit 0
    fi
  else
    echo "[$T] still blocked (status=${STATUS:-timeout}), retrying in 180s..."
  fi
  sleep 180
done
echo "ONCLICKMEDIA_STILL_BLOCKED after 90 minutes"
exit 1
