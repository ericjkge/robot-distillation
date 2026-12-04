#!/usr/bin/env bash
# Run in the background of a Slurm GPU job: every minute it logs each node's GPU utilization to LOG, and cancels the job
# when its GPUs are wasted:
#   - without RUN_PATTERN (a held debug allocation): every GPU at 0% for IDLE_MIN minutes in a row;
#   - with RUN_PATTERN (a run's job): no process on this machine matching RUN_PATTERN (pgrep -f) for NORUN_MIN minutes
#     in a row (the run crashed and was not relaunched), or, while one is, every GPU at 0% for IDLE_MIN minutes (a hung
#     run; a run's start, loading a checkpoint, can leave the GPUs at 0% for more than 30 minutes).
# A distillation's roles take turns, so idle means every GPU of every node at once.
#   LOG=<file> [IDLE_MIN=30] [RUN_PATTERN=<pgrep -f pattern> NORUN_MIN=20]  (distill.sbatch: IDLE_MIN=45) bash scripts/cannon/gpu_guard.sh &
set -uo pipefail

LOG=${LOG:?the log file}
IDLE_MIN=${IDLE_MIN:-30}
RUN_PATTERN=${RUN_PATTERN:-}
NORUN_MIN=${NORUN_MIN:-20}
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
idle=0
norun=0
cancel() {
  echo "$(date -u +%FT%TZ) $1: cancelling job $SLURM_JOB_ID" >> "$LOG"
  scancel "$SLURM_JOB_ID"
  exit 0
}
while true; do
  line="$(date -u +%FT%TZ)"
  max=0
  for node in "${NODES[@]}"; do
    utils=$(timeout 60 srun --jobid="$SLURM_JOB_ID" --overlap --nodes=1 --ntasks=1 -w "$node" \
      nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2> /dev/null | tr -d ' ' | paste -sd, -)
    line+=" $node:[${utils:-?}]"
    for u in ${utils//,/ }; do
      [[ $u =~ ^[0-9]+$ ]] && ((u > max)) && max=$u
    done
    # a node that did not answer counts as busy: no cancel on a monitoring failure
    [ -z "$utils" ] && max=100
  done
  if ((max == 0)); then idle=$((idle + 1)); else idle=0; fi
  if [ -n "$RUN_PATTERN" ]; then
    if pgrep -u "$USER" -f "$RUN_PATTERN" > /dev/null; then norun=0; else norun=$((norun + 1)) idle=0; fi
    line+=" norun_min=$norun"
  fi
  echo "$line idle_min=$idle" >> "$LOG"
  ((idle >= IDLE_MIN)) && cancel "every GPU idle for $IDLE_MIN minutes"
  [ -n "$RUN_PATTERN" ] && ((norun >= NORUN_MIN)) && cancel "no run for $NORUN_MIN minutes"
  sleep 60
done
