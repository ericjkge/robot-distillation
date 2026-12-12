#!/usr/bin/env bash
# on the eval pod: final upload of the records, then stop the pod (disk kept) when the evaluation ends, at a deadline,
# when setup fails or takes over 100 min, or when no episode finishes for QUIET minutes after setup.
#   usage: bash watch_eval.sh <deadline minutes> <quiet minutes>
START=$(date +%s); END=$((START + $1 * 60)); QUIET=$(($2 * 60))
key=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p'); id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
rec() { cat /workspace/eval/libero/*/*/val_dumps/*.jsonl 2>/dev/null | wc -l; }
n=0; last=$START; why=
while [ -z "$why" ]; do
  sleep 60; now=$(date +%s); r=$(rec)
  if ! grep -q "SETUP_EXIT 0" /workspace/logs/setup.log 2>/dev/null; then last=$now; [ $((now - START)) -ge 6000 ] && why=setup_hung; fi
  [ "$r" -gt "$n" ] && { n=$r; last=$now; }
  echo "$(date -u +%T) episodes=$r quiet=$(((now - last) / 60))min left=$(((END - now) / 60))min"
  grep -q "SETUP_FAILED" /workspace/logs/go.log 2>/dev/null && why=setup_failed
  grep -q "EVAL_DONE\|every episode is done" /workspace/logs/eval.log 2>/dev/null && why=eval_done
  grep -q "GO_DONE" /workspace/logs/go.log 2>/dev/null && [ -z "$why" ] && why=eval_exited
  [ "$now" -ge "$END" ] && why=deadline
  [ $((now - last)) -ge "$QUIET" ] && why=no_new_episode
done
echo "WIND_DOWN $why"
pkill -f "[q]uick_eval.sh"; pkill -f "[s]cripts/run.sh"; sleep 5; /workspace/w/envs/verl/bin/ray stop --force > /dev/null 2>&1
pkill -f "[u]pload_eval.sh"; sleep 2
for t in 1 2 3; do
  HF_TOKEN=$(cat /workspace/hf_token) /workspace/w/envs/verl/bin/hf upload jenniepan/pear-libero-student-quick-eval /workspace/eval . \
    --repo-type dataset --private --include "*/val_dumps/*" --include "*/sim/turns_*" --include "*.json" --commit-message "records (final)" \
    > /workspace/logs/final_upload.log 2>&1 && { echo "FINAL_UPLOAD_OK episodes=$(rec)"; break; }
  echo "final upload failed ($t)"; sleep 60
done
echo STOPPING
curl -s -X POST "https://api.runpod.io/v2/pods/$id/action" -H "Authorization: Bearer $key" -H 'Content-Type: application/json' -d '{"action":"stop"}' | head -c 200
