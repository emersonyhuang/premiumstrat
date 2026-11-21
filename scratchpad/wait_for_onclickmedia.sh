#!/bin/bash
DEADLINE=$(( $(date +%s) + 15*60 ))
URL="https://api.onclickmedia.com/options/?ticker=MU&date=2025-09-22&expiration=2025-09-23&type=call&data=all&output=json-v1"
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  STATUS=$(curl -sS -m 15 -o /dev/null -w "%{http_code}" "$URL" 2>/dev/null)
  if [ "$STATUS" = "200" ]; then
    echo "ONCLICKMEDIA_UNBLOCKED status=$STATUS"
    exit 0
  fi
  echo "still blocked (status=${STATUS:-timeout}), retrying in 20s..."
  sleep 20
done
echo "ONCLICKMEDIA_STILL_BLOCKED after 15 minutes"
exit 1
