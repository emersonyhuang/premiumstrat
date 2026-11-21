#!/bin/bash
DEADLINE=$(( $(date +%s) + 60*60 ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  STATUS=$(curl -sS -m 15 -o /dev/null -w "%{http_code}" "https://api.onclickmedia.com/options/?ticker=NVDA&date=2026-08-14&expiration=2026-08-21&data=all&output=json-v1" 2>/dev/null)
  if [ "$STATUS" = "200" ]; then
    echo "ONCLICKMEDIA_UNBLOCKED status=$STATUS"
    exit 0
  fi
  echo "still blocked (status=${STATUS:-timeout}), retrying in 240s..."
  sleep 240
done
echo "ONCLICKMEDIA_STILL_BLOCKED after 60 minutes"
exit 1
