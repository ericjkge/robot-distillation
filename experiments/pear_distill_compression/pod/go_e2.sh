#!/bin/bash
# E2 closed-loop pilot. usage: go_e2.sh "<name>|<run_stop.py args>" ... ; 20 paired episodes per arm (5 per suite,
# tasks 1 3 5 7 9, trial 1), PARALLEL episodes in total across arms. Server must be up (lib.sh start_server).
cd /workspace; mkdir -p results/e2 logs/e2
EPS=""; for s in libero_spatial libero_object libero_goal libero_10; do for t in 1 3 5 7 9; do EPS="$EPS $s:$t:1"; done; done
for spec in "$@"; do name=${spec%%|*}; args=${spec#*|}; for e in $EPS; do echo "$name|$args|$e"; done; done |
  xargs -P ${PARALLEL:-12} -I{} bash -c '. /workspace/simenv.sh; spec="{}"; name=${spec%%|*}; rest=${spec#*|}; args=${rest%|*}; e=${rest##*|}
    n=${e//:/_}; out=results/e2/$name; mkdir -p $out
    grep -q "\"episode\": \"$n\"" $out/episodes.jsonl 2>/dev/null && exit 0
    sim/bin/python run_stop.py --out $out --episodes $e $args > logs/e2/${name}_$n.log 2>&1; echo "EP_DONE $name $n"'
echo E2_DONE
