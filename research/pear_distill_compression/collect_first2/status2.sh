#!/usr/bin/env bash
# per live pod: setup/collect/upload tails and kept-episode count
S=$(dirname "$0")
while read i ip port; do
  echo "== pod $i"
  ssh -o ConnectTimeout=20 -o StrictHostKeyChecking=no -p $port root@$ip 'tail -2 /workspace/logs/setup.log 2>/dev/null; grep -E "WAVE_EXIT|ALL_DONE|DRIVER_DONE|SETUP" /workspace/logs/collect.log /workspace/logs/go.log 2>/dev/null | tail -3; tail -2 /workspace/logs/upload.log 2>/dev/null; echo "pt: $(ls /workspace/w/runs/*/episodes/*.pt 2>/dev/null | wc -l)"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader' < /dev/null
done < $S/pods_live.txt
