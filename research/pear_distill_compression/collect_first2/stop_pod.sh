#!/usr/bin/env bash
# stop_pod.sh <i> <ip> <port>: stop collection (no new episodes), final HF upload, then compare local .pt vs Hub.
i=$1; ip=$2; port=$3
SSH="ssh -o ConnectTimeout=30 -o StrictHostKeyChecking=no -p $port root@$ip"
$SSH 'pkill -f collect_pod.sh; pkill -f scripts/run.sh; pkill -f collect.sh; sleep 5; /workspace/w/envs/verl/bin/ray stop --force >/dev/null 2>&1; pkill -f main_ppo; touch /workspace/STOP_UPLOAD; echo stopped' < /dev/null
for t in $(seq 1 90); do
  $SSH 'grep -q UPLOAD_FINAL_DONE /workspace/logs/upload.log' < /dev/null && break; sleep 20
done
$SSH 'tail -3 /workspace/logs/upload.log; echo "local pt: $(ls /workspace/w/runs/*/episodes/*.pt 2>/dev/null | wc -l)"' < /dev/null
