#!/usr/bin/env bash
# every 15 min: this pod's evaluation records (val_dumps, PEAR's per-turn records, episode files) to a private Hub dataset
export HF_HOME=/workspace/hf
while true; do
  HF_TOKEN=$(cat /workspace/hf_token) /workspace/w/envs/verl/bin/hf upload jenniepan/pear-libero-student-quick-eval /workspace/eval . \
    --repo-type dataset --private --include "*/val_dumps/*" --include "*/sim/turns_*" --include "*.json" --commit-message records > /dev/null 2>&1 \
    && echo "$(date -u +%H:%M) uploaded $(cat /workspace/eval/libero/*/*/val_dumps/*.jsonl 2>/dev/null | wc -l) episodes" \
    || echo "$(date -u +%H:%M) upload failed"
  sleep 900
done
