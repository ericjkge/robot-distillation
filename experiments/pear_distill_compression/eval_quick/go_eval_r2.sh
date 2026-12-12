#!/usr/bin/env bash
# on the eval pod: setup, then the retrained student's quick evaluation (quick_eval.sh, settings as for the two earlier
# students) with the 15-minute uploader; watch_eval.sh stops the pod.   usage: bash go_eval_r2.sh
bash /workspace/eval_setup_r2.sh > /workspace/logs/setup.log 2>&1
grep -q "SETUP_EXIT 0" /workspace/logs/setup.log || { echo SETUP_FAILED; exit 1; }
cd /workspace; (nohup bash upload_eval.sh > logs/upload_eval.log 2>&1 < /dev/null &)
NAME=sft-first2-r2 MODEL=/workspace/w/models/sft-first2-r2 CODE=/workspace/rd bash quick_eval.sh > logs/eval.log 2>&1
echo GO_DONE
