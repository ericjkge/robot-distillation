#!/usr/bin/env bash
# setup, then the uploader (to the Hub, in the background) and the collection waves.  usage: bash go.sh <TP> <source>
bash /workspace/setup_pod.sh > /workspace/logs/setup.log 2>&1
grep -q "SETUP_EXIT 0" /workspace/logs/setup.log || { echo SETUP_FAILED; exit 1; }
nohup /workspace/w/envs/verl/bin/python /workspace/upload_hf.py jenniepan/qwen3.8-27b-pear-libero-rollouts-first2 "$2" 600 \
  > /workspace/logs/upload.log 2>&1 < /dev/null &
bash /workspace/collect_pod.sh "$1" > /workspace/logs/collect.log 2>&1
