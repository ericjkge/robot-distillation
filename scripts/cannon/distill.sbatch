#!/usr/bin/env bash
# On-policy distillation on FASRC Cannon: two 4-GPU H200 machines, the first the trainer's (2 GPUs for the actor, 2 for
# the teacher at TP 2), the second the rollout's (4 student replicas and the LIBERO simulators). Resubmitted with the
# same RUN, a job resumes from the run's latest checkpoint; beside the trainer, scripts/upload_checkpoints.sh exports
# every EVERY-th checkpoint to REPO.
#
# The job holds its machines until the run reaches STEPS: if the run exits early, it can be fixed and relaunched in the
# same allocation (scripts/cannon/relaunch.sh). scripts/cannon/gpu_guard.sh cancels the job after NORUN_MIN minutes
# without a run, or IDLE_MIN minutes of every GPU idle while one is up.
#   sbatch [-p seas_gpu --constraint=h200 -c 64] --export=ALL,RUN=<run dir>[,STEPS=200,MODEL=...,REPO=...,EVERY=...] \
#     scripts/cannon/distill.sbatch [overrides]
#SBATCH -J opd-9b
#SBATCH -A ydu_lab
#SBATCH -p gpu_h200
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH -c 112
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH -t 2-00:00:00
#SBATCH -o %x-%j.out
set -euo pipefail

export WORK_DIR=${WORK_DIR:-/n/netscratch/ydu_lab/Everyone/$USER}
export HF_HOME=${HF_HOME:-$WORK_DIR/hf} HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
# gcc 13 (wrappers that restore its module's libraries) for every process, the Ray workers' included: tilelang and
# LMCache compile CUDA with -std=c++20 at runtime, which the system gcc 8.5 lacks
export PATH=$WORK_DIR/toolchain/bin:$PATH CXX=$WORK_DIR/toolchain/bin/g++ CC=$WORK_DIR/toolchain/bin/gcc
ROOT=${ROOT:-$HOME/robot-distillation}  # under sbatch this file runs from a copy
cd "$ROOT"
# the run's own settings (scripts/cannon/settings/*.env, copied to $RUN/run.env): the variables below and OVERRIDES, read
# by every launch of the run, relaunches included
if [ -f "${RUN:?the run directory}/run.env" ]; then
  OVERRIDES=()
  # shellcheck source=/dev/null
  source "$RUN/run.env"
  set -- "${OVERRIDES[@]}" "$@"
fi

export ROLES=${ROLES:-"trainer rollout"}
export TRAINER_GPUS=${TRAINER_GPUS:-2} TEACHER_GPUS=${TEACHER_GPUS:-2}
export MODEL_FILE=${MODEL_FILE:-configs/models/qwen3_5_9b.sh}
export MODEL=${MODEL:-$WORK_DIR/models/qwen3.5-9b-pear-libero-sft}
export TEACHER=${TEACHER:-$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only}
export RUN=${RUN:?the run directory, the same on every resubmission}
export STEPS=${STEPS:-200}
REPO=${REPO:-eddykang06/qwen3.5-9b-pear-libero-opd}

run() {  # one launch of the run, its output appended to $RUN/driver.log (the trainer's own goes to $RUN/train.log)
  echo "==== $(date -u +%FT%TZ) launch in job $SLURM_JOB_ID: $*" >> "$RUN/driver.log"
  local status=0
  bash scripts/run.sh scripts/distill.sh "$@" >> "$RUN/driver.log" 2>&1 || status=$?
  echo "==== $(date -u +%FT%TZ) run exited with $status" >> "$RUN/driver.log"
  return "$status"
}

# scripts/cannon/relaunch.sh: the run alone, inside this job's allocation
if [ -n "${RELAUNCH:-}" ]; then
  run "$@"
  exit
fi

# one job per run: a copy queued elsewhere (another partition, for whichever starts first) that starts while the run's
# job is up leaves at once, releasing its machines
if [ -f "$RUN/job.id" ] && [ "$(cat "$RUN/job.id")" != "$SLURM_JOB_ID" ] \
  && squeue -h -t R -j "$(cat "$RUN/job.id")" 2> /dev/null | grep -q .; then
  echo "job $(cat "$RUN/job.id") already runs $RUN: leaving"
  exit 0
fi
echo "$SLURM_JOB_ID" > "$RUN/job.id"

# ckpt/ before the run: the driver lists it from another machine right after the trainer's first save, and the shared
# filesystem's directory cache there may not yet show a directory created on the trainer's machine
mkdir -p "$RUN/ckpt"
# $RUN/gpu_util.log is the utilization per minute; 45 minutes idle with a run up: a start that loads a checkpoint (the
# 9B's model and optimizer state, 108 GB) on A100s can leave the GPUs idle past 30
RUN_PATTERN="run.sh scripts/distill.sh"
LOG=$RUN/gpu_util.log IDLE_MIN=${IDLE_MIN:-45} RUN_PATTERN=$RUN_PATTERN NORUN_MIN=${NORUN_MIN:-20} \
  bash scripts/cannon/gpu_guard.sh &
if [ "${UPLOAD:-1}" = 1 ]; then
  # on this (the trainer's) machine, which has the memory for a merge; it ends at STEPS, or with the job and resumes
  # with the next
  RUN=$RUN REPO=$REPO STEPS=$STEPS bash scripts/upload_checkpoints.sh >> "$RUN/upload.log" 2>&1 &
  UPLOADER=$!
fi
run "$@" || echo "the run exited early: holding the machines for a relaunch (scripts/cannon/relaunch.sh)"

# until the run, this launch's or a relaunch's, has saved STEPS and ended; the guard ends a job left without a run
latest() { cat "$RUN/ckpt/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0; }
until [ "$(latest)" -ge "$STEPS" ] && ! pgrep -u "$USER" -f "$RUN_PATTERN" > /dev/null; do sleep 60; done
# the last export
[ -z "${UPLOADER:-}" ] || wait "$UPLOADER"
