#!/bin/bash
DEADLINE=$(( $(date +%s) + 20*60 ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  STATUS=$(curl -sS -m 12 -o /tmp/dh_probe.json -w "%{http_code}" "https://www.dolthub.com/api/v1alpha1/post-no-preference/options?q=SELECT%201" 2>/dev/null)
  if [ "$STATUS" = "200" ]; then
    echo "DOLTHUB_API_REACHABLE status=$STATUS body_preview=$(head -c 200 /tmp/dh_probe.json)"
    exit 0
  fi
  echo "still unreachable (status=${STATUS:-timeout}), retrying in 30s..."
  sleep 30
done
echo "DOLTHUB_API_STILL_UNREACHABLE after 20 minutes of polling"
exit 1
