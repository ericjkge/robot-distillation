#!/usr/bin/env bash
# Relaunches a distillation run inside its held job (scripts/cannon/distill.sbatch) after it exited early, on the job's
# first machine and detached from this shell; it resumes from the run's latest checkpoint. Its output goes to
# $RUN/driver.log (the trainer's own in $RUN/train.log).
#   RUN=<run dir> [STEPS=200] bash scripts/cannon/relaunch.sh <job id> [overrides]
set -euo pipefail
J=${1:?the job id}
shift
RUN=${RUN:?the run directory}
NODELIST=$(squeue -j "$J" -h -o %N)
HEAD=$(scontrol show hostnames "$NODELIST" | head -1)
if srun --jobid="$J" --overlap -N1 -n1 -w "$HEAD" pgrep -u "$USER" -f "run.sh scripts/distill.sh" > /dev/null; then
  echo "a run is still up in job $J" >&2
  exit 1
fi
# the job's machine list, which the step's own environment narrows to one
setsid nohup srun --jobid="$J" --overlap -N1 -n1 -w "$HEAD" env SLURM_JOB_NODELIST="$NODELIST" RELAUNCH=1 \
  RUN="$RUN" STEPS="${STEPS:-200}" bash "$HOME/robot-distillation/scripts/cannon/distill.sbatch" "$@" \
  > /dev/null 2>&1 < /dev/null &
echo "relaunched in job $J on $HEAD; log $RUN/driver.log, $RUN/train.log"
