#!/usr/bin/env bash
# on the pod: stops the pod (its disk is kept) once the student is uploaded, at a deadline, or when the logs go quiet.
#   usage: bash watch_sft.sh <deadline minutes> <quiet minutes>
END=$(( $(date +%s) + $1 * 60 )); QUIET=$(( $2 * 60 ))
key=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p'); id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
size() { cat /workspace/logs/*.log /workspace/sft/*.log /workspace/sft/run*/train.log 2>/dev/null | wc -c; }
n=$(size); last=$(date +%s); why=
while [ -z "$why" ]; do
  sleep 60; now=$(date +%s); s=$(size); [ "$s" -gt "$n" ] && { n=$s; last=$now; }
  echo "$(date -u +%T) quiet=$(( (now - last) / 60 ))min left=$(( (END - now) / 60 ))min"
  grep -q "UPLOADED" /workspace/sft/staged.log 2>/dev/null && why=uploaded
  grep -q "SETUP_EXIT [1-9]" /workspace/logs/setup.log 2>/dev/null && why=setup_failed
  [ "$now" -ge "$END" ] && why=deadline
  [ $((now - last)) -ge "$QUIET" ] && why=quiet
done
echo "STOPPING $why"; sleep 30
curl -s -X POST "https://api.runpod.io/v2/pods/$id/action" -H "Authorization: Bearer $key" -H 'Content-Type: application/json' -d '{"action":"stop"}' | head -c 200
