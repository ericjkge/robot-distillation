#!/usr/bin/env bash
# setup, then the retrain (sft_retrain.sh).   usage: bash go_sft.sh
bash /workspace/setup_sft.sh > /workspace/logs/setup.log 2>&1
grep -q "SETUP_EXIT 0" /workspace/logs/setup.log || { echo SETUP_FAILED; exit 1; }
mkdir -p /workspace/sft && cp /workspace/final_set.py /workspace/sft/
bash /workspace/sft_retrain.sh >> /workspace/sft/staged.log 2>&1
