#!/bin/bash
# OPD from Jennie's first2-r2 SFT (models/sft-9b-first2-r2, ded568c4) with main 1618c9f's 9B A100 layout
# (scripts/cannon/settings/opd-9b-a100.env, as $RUN/run.env: trainer, teacher and rollout on one 4 x A100-80GB machine
# each), changed only to STEPS=100 and trainer.save_freq=1; Sophie's training episodes ($RUN/train.json). O2 allows one
# machine per job, so the three are separate jobs joined by main's scripts/ray_job.sh; NCCL between them over TCP (O2).
#   ROLE=trainer|teacher|rollout LAUNCH=<new tag per launch> interns/bin/submit .../opd/first2.sbatch [--partition=...]
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:a100:4
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=20  # the partitions' limit per job
#SBATCH --mem=400G  # the trainer's fp32 state on the CPU (the SFT probe's 9B step peaked at 212 GB on 2 GPUs)
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/opd-first2-%x-%j.out
set -euo pipefail
O=/n/scratch/users/e/edk005/vla/on-policy-distillation
export RUN=$O/runs/opd-first2-r2-1618c9f WORK_DIR=$O/work NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,idrac
cd "$O/code/1618c9f"
OVERRIDES=()
# shellcheck source=/dev/null
source "$RUN/run.env"
export ROLE=${ROLE:?trainer | teacher | rollout} CLUSTER=$RUN/cluster-${LAUNCH:?} NODES=3 \
  MODEL=$O/models/sft-9b-first2-r2 MODEL_FILE=configs/models/qwen3_5_9b.sh \
  TEACHER=$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only TRAINER_NNODES=1 TEACHER_NNODES=1 ROLLOUT_NNODES=1
echo "$ROLE on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c)"
exec bash scripts/ray_job.sh bash scripts/run.sh scripts/distill.sh "${OVERRIDES[@]}"
