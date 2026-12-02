#!/usr/bin/env bash
# On-policy distillation on FASRC Cannon: two 4-GPU H200 machines, the first the trainer's (2 GPUs for the actor, 2 for
# the teacher at TP 2), the second the rollout's (4 student replicas and the LIBERO simulators). Resubmitted with the
# same RUN, a job resumes from the run's latest checkpoint; beside the trainer, scripts/upload_checkpoints.sh exports
# every EVERY-th checkpoint to REPO.
#   sbatch [-t 2-00:00:00] --export=ALL,RUN=<run dir>,STEPS=<updates>[,MODEL=...,REPO=...,EVERY=...] \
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

export ROLES=${ROLES:-"trainer rollout"}
export TRAINER_GPUS=${TRAINER_GPUS:-2} TEACHER_GPUS=${TEACHER_GPUS:-2}
export MODEL_FILE=${MODEL_FILE:-configs/models/qwen3_5_9b.sh}
export MODEL=${MODEL:-$WORK_DIR/models/qwen3.5-9b-pear-libero-sft}
export TEACHER=${TEACHER:-$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only}
export RUN=${RUN:?the run directory, the same on every resubmission}
export STEPS=${STEPS:-200}
REPO=${REPO:-eddykang06/qwen3.5-9b-pear-libero-opd}

# ckpt/ before the run: the driver lists it from another machine right after the trainer's first save, and the shared
# filesystem's directory cache there may not yet show a directory created on the trainer's machine
mkdir -p "$RUN/ckpt"
# cancels the job if every GPU sits idle for IDLE_MIN minutes; $RUN/gpu_util.log is the utilization per minute
LOG=$RUN/gpu_util.log IDLE_MIN=${IDLE_MIN:-30} bash scripts/cannon/gpu_guard.sh &
if [ "${UPLOAD:-1}" = 1 ]; then
  # on this (the trainer's) machine, which has the memory for a merge; it ends with the job and resumes with the next
  RUN=$RUN REPO=$REPO STEPS=$STEPS bash scripts/upload_checkpoints.sh >> "$RUN/upload.log" 2>&1 &
fi
bash scripts/run.sh scripts/distill.sh "$@"
# the run reached STEPS: let the last export finish
wait
