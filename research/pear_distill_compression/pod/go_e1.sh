#!/bin/bash
# E1: setup, server, stop-signal scoring (phase A) and cut-and-regenerate (phase B). Resumable.
cd /workspace; mkdir -p logs results
[ -f logs/setup.done ] || { bash setup.sh > logs/setup.log 2>&1; grep -q DOWNLOAD_DONE logs/download.log && touch logs/setup.done; }
[ -d results/dflash2_main ] || tar xzf dflash2_main.tgz -C results --no-same-owner
. /workspace/lib.sh; start_server || exit 1
( . /workspace/simenv.sh; sim/bin/python score_stop.py > logs/e1.log 2>&1 )
echo E1_DONE >> logs/e1.log
