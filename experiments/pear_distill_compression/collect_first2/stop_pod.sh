#!/usr/bin/env bash
# stop_pod.sh <i> <ip> <port>: stop collection (no new episodes), final HF upload, then compare local .pt vs Hub.
i=$1; ip=$2; port=$3
SSH="ssh -o ConnectTimeout=30 -o StrictHostKeyChecking=no -p $port root@$ip"
$SSH 'pkill -f "[c]ollect_(pod|hard).sh"; pkill -f "[s]cripts/run.sh"; pkill -f "[s]cripts/collect.sh"; sleep 5; /workspace/w/envs/verl/bin/ray stop --force >/dev/null 2>&1; pkill -f "[m]ain_ppo"; nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9; pkill -9 -f "[p]ear.sim.process"; pkill -9 -f "[V]LLM"; pkill -9 -f "[r]ay::"; touch /workspace/STOP_UPLOAD; echo stopped' < /dev/null
for t in $(seq 1 90); do
  $SSH 'grep -q UPLOAD_FINAL_DONE /workspace/logs/upload.log' < /dev/null && break; sleep 20
done
$SSH 'tail -3 /workspace/logs/upload.log; echo "local pt: $(ls /workspace/w/runs/*/episodes/*.pt 2>/dev/null | wc -l)"' < /dev/null
