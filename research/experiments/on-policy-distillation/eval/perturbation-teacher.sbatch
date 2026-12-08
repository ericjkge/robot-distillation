#!/bin/bash
# The teacher on LIBERO-Pro or LIBERO-Plus, as eval/perturbation.sbatch runs a student but as O2 runs the teacher (TP 2 on
# two 48 GB GPUs, 4 at once); OVERRIDES=+data.apply_chat_template_kwargs.reasoning_effort=low for low effort.
#   EVAL_NAME=teacher-xhigh|teacher-low BENCH=libero_pro|libero_plus [OVERRIDES=...] interns/bin/submit .../eval/perturbation-teacher.sbatch
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:2,vram:48G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[242,245-247]  # no bf16 (RTX 8000, V100, A100 MIG); g-17-169, gc-17-242: GPU faults
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=11
#SBATCH --mem=128G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/perturbation-%x-%j.out
O=/n/scratch/users/e/edk005/vla/on-policy-distillation
export NAME=${EVAL_NAME:?} KIND=perturbation SESSIONS=4 TP=2 CODE_SHA=4638640 SHARD=0/8 MODEL_FILE=configs/models/teacher.sh \
  MODEL=$O/work/models/Qwen3.8-27B-PEAR-LIBERO_only EPISODES=$O/code/4638640/configs/episodes/${BENCH:?}_every20.json
exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/relay.sh
