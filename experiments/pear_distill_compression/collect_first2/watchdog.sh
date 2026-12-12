#!/usr/bin/env bash
# on the pod: winds the collection down and stops the pod (its disk is kept) at a deadline, when no trial finishes, or
# when the collection ends.   usage: bash watchdog.sh <deadline minutes from now> <minutes allowed without a new trial>
START=$(date +%s); END=$(( $(date +%s) + $1 * 60 )); QUIET=$(( $2 * 60 ))
key=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p'); id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
[ -n "$key" ] && [ -n "$id" ] || { echo "NO_POD_KEY: cannot stop itself"; }
records() { cat /workspace/w/runs/*/val_dumps/*.jsonl 2>/dev/null | wc -l; }
n=0; last=$(date +%s); why=
while [ -z "$why" ]; do
  sleep 60; now=$(date +%s); r=$(records)
  if ! grep -q "SETUP_EXIT 0" /workspace/logs/setup.log 2>/dev/null; then  # setup: its own limit of 100 minutes
    last=$now; [ $((now - START)) -ge 6000 ] && why=setup_hung
  fi
  [ "$r" -gt "$n" ] && { n=$r; last=$now; }
  echo "$(date -u +%T) records=$r quiet=$(( (now - last) / 60 ))min left=$(( (END - now) / 60 ))min"
  [ "$now" -ge "$END" ] && why=deadline
  [ $((now - last)) -ge "$QUIET" ] && why=no_new_trial
  grep -q "SETUP_FAILED" /workspace/logs/go.log 2>/dev/null && why=setup_failed
  grep -q "DRIVER_DONE" /workspace/logs/collect.log 2>/dev/null && why=collection_ended
done
echo "WIND_DOWN $why"
pkill -f "[c]ollect_pod.sh"; pkill -f "[s]cripts/run.sh"; pkill -f "[s]cripts/collect.sh"; sleep 5
/workspace/w/envs/verl/bin/ray stop --force > /dev/null 2>&1
touch /workspace/STOP_UPLOAD
for t in $(seq 1 30); do grep -q UPLOAD_FINAL_DONE /workspace/logs/upload.log 2>/dev/null && break; sleep 30; done
echo "STOPPING uploaded=$(grep -c UPLOAD_FINAL_DONE /workspace/logs/upload.log 2>/dev/null)"
curl -s -X POST "https://api.runpod.io/v2/pods/$id/action" -H "Authorization: Bearer $key" -H 'Content-Type: application/json' -d '{"action":"stop"}' | head -c 300
command -v runpodctl > /dev/null && RUNPOD_API_KEY=$key runpodctl stop pod "$id"
