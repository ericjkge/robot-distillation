#!/usr/bin/env bash
# on the laptop: wait for the eval pod's setup, then start the first-of-2 student's quick evaluation and the uploader
SSH="ssh -o ConnectTimeout=30 -p 10762 root@152.236.142.241"
for i in $(seq 1 150); do
  o=$($SSH 'grep -a SETUP_EXIT /workspace/logs/setup.log' 2>/dev/null)
  case "$o" in *"SETUP_EXIT 0"*) break;; *"SETUP_EXIT 1"*) echo SETUP_FAILED; $SSH 'tail -40 /workspace/logs/setup.log'; exit 1;; esac
  sleep 60
done
echo "setup done $(date -u +%T)"
$SSH 'cd /workspace; ls -la w/models/sft-first2 | tail -4; (NAME=sft-first2 MODEL=/workspace/w/models/sft-first2 CODE=/workspace/rd nohup bash quick_eval.sh > logs/eval.log 2>&1 < /dev/null &); (nohup bash upload_eval.sh > logs/upload_eval.log 2>&1 < /dev/null &); sleep 900; head -1 logs/eval.log; tail -c 1500 logs/eval.log | cut -c1-250; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'
