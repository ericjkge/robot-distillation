#!/bin/bash
# eval/run.sh's end: the job keeps its GPU for another shard of the same set (a GPU given back may not come back for
# days): the first shard not done and not running, one that a job left part-way (a time limit) before a fresh one, until
# none is left. $SET/claims/<i> holds the id of the job that runs shard i.
set -euo pipefail
OUT=/n/scratch/users/e/edk005/vla/on-policy-distillation
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval
BENCH=${BENCH:-libero}
n=${SHARD#*/}
SET=$OUT/runs/$KIND-${CODE_SHA:0:7}/$BENCH/$NAME
CODE=$OUT/code/$CODE_SHA
if [ "$BENCH" = libero ]; then
  EPISODES=${EPISODES:-$CODE/third_party/pear/pear/envs/libero/configs/libero_all.json}
else
  EPISODES=${EPISODES:-$CODE/third_party/pear/pear/envs/$BENCH/configs/all.json}
fi
# a claim is a job id or a name for a shard run elsewhere (colab: colab/accuracy.sh, modal: modal/app.py), never taken
# back; a claim of a job still queued is taken over (that job cancelled): a GPU in hand beats one waiting in the queue
declare -F running > /dev/null || running() { [[ ! $1 =~ ^[0-9]+$ ]] || squeue -h -j "$1" -t R,CF 2> /dev/null | grep -q .; }  # CF: just started
declare -F queued > /dev/null || queued() { [[ $1 =~ ^[0-9]+$ ]] && squeue -h -j "$1" -t PD 2> /dev/null | grep -q .; }
left() {  # left <i>: the episodes of shard i not yet recorded (main's opd.episodes)
  (cd "$CODE" && PYTHONPATH=src "$OUT/work/envs/verl/bin/python" -m opd.episodes "$EPISODES" "$SET/shard-$1-of-$n" \
    --shard "$1/$n")
}
mkdir -p "$SET/claims"
exec 8> "$SET/claims/.lock"
# $SET/shards, if present, lists the only shards this cluster may run (one owner per shard: the lead's item 18)
shards=$(cat "$SET/shards" 2> /dev/null || seq 0 $((n - 1)))
pick() {  # next: the shard to take (empty: none)
  next=
  for pass in stopped fresh; do
    for i in $shards; do
      claim=$SET/claims/$i
      if [ -e "$claim" ]; then
        # a job's own claim, from before a requeue, counts as stopped: it takes its shard up again
        if [ "$pass" != stopped ] || { [ "$(cat "$claim")" != "${SLURM_JOB_ID:-}" ] && running "$(cat "$claim")"; }; then continue; fi
      else
        [ "$pass" = fresh ] || continue
      fi
      [ -n "$(left "$i")" ] || continue
      next=$i
      break 2
    done
  done
}
# a job that has run no shard yet waits for a held shard to free (every 2 min, up to 2 h) instead of giving up its GPU;
# one that has (its id is in a claim) leaves
grep -qx "${SLURM_JOB_ID:-none}" "$SET"/claims/[0-9]* 2> /dev/null && waits=0 || waits=60
for ((try = 0; ; try++)); do
  flock 8
  pick
  [ -n "$next" ] && break
  held=; for i in $shards; do [ -z "$(left "$i")" ] || held=$i; done
  flock -u 8
  [ -n "$held" ] && ((try < waits)) || { echo "relay: every shard is done or running"; exit 0; }
  echo "relay: shard $held is held; waiting"
  sleep 120
done
if [ -e "$SET/claims/$next" ] && queued "$(cat "$SET/claims/$next")"; then
  scancel "$(cat "$SET/claims/$next")"
  echo "relay: took shard $next from queued job $(cat "$SET/claims/$next")"
fi
echo "${SLURM_JOB_ID:?}" > "$SET/claims/$next"
flock -u 8
echo "relay: shard $next/$n"
SHARD=$next/$n exec bash "$HERE/run.sh"
