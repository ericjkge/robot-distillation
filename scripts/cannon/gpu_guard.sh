#!/usr/bin/env bash
# Run in the background of a Slurm GPU job: every minute it logs each node's GPU utilization to LOG, and cancels the job
# once every GPU of every node has sat at 0% for IDLE_MIN minutes in a row (a hung or broken run that would otherwise
# hold the GPUs idle). A distillation's roles take turns, so it cancels only when all of them are idle at once.
#   LOG=<file> [IDLE_MIN=30] bash scripts/cannon/gpu_guard.sh &
set -uo pipefail

LOG=${LOG:?the log file}
IDLE_MIN=${IDLE_MIN:-30}
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
idle=0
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
  echo "$line idle_min=$idle" >> "$LOG"
  if ((idle >= IDLE_MIN)); then
    echo "$(date -u +%FT%TZ) every GPU idle for $IDLE_MIN minutes: cancelling job $SLURM_JOB_ID" >> "$LOG"
    scancel "$SLURM_JOB_ID"
    exit 0
  fi
  sleep 60
done
