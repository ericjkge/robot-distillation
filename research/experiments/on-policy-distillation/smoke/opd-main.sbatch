#!/bin/bash
# Smoke of main's OPD as main runs it (scripts/distill.sh with its defaults: configs/step/distill.yaml, the generic
# hardware profile, verl's patches incl. the teacher log-prob floor), on O2's shape: separate jobs forming one Ray
# cluster (opd/node.sh; O2 allows one machine per job, NCCL over TCP): trainer 4 GPUs (this job), teacher 2 (TP 2) and
# rollout 2 (smoke/opd-main-node.sbatch). Our 9B SFT checkpoint, the real teacher, 2 updates of BATCH episodes. Only
# STEPS and BATCH differ from a real run.
#   ROLE=trainer|teacher|rollout LAUNCH=<new tag> [BATCH=8]
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:4,vram:48G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[245-247]  # no bf16 (RTX 8000, V100, A100 MIG); 169: a GPU fault
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G  # the trainer's fp32 state on the CPU: the SFT probe's 9B step peaked at 212 GB on 2 GPUs
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/smoke-opd-main-%x-%j.out
set -euo pipefail
OUT=/n/scratch/users/e/edk005/vla/on-policy-distillation
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation
RUN=$OUT/runs/smoke-opd-fd115fb/${LAUNCH:?a new tag per launch}
export WORK_DIR=$OUT/work ROLE=${ROLE:?trainer | teacher | rollout} CLUSTER=$RUN/cluster NODES=3
cd "$OUT/code/fd115fb"
echo "$ROLE on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"
[ "$ROLE" = trainer ] || exec bash "$HERE/opd/node.sh"
bash "$HERE/opd/node.sh" env TRAINER_NNODES=1 TEACHER_NNODES=1 ROLLOUT_NNODES=1 \
  TRAINER_GPUS=4 ROLLOUT_GPUS=2 TEACHER_GPUS=2 STEPS=2 BATCH="${BATCH:-8}" \
  MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL="$OUT/runs/sft-bf9b274/Qwen3.5-9B-final/ckpt/global_step_25/huggingface" \
  TEACHER="$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only" RUN="$RUN" \
  bash scripts/run.sh scripts/distill.sh
ls "$RUN/ckpt"
