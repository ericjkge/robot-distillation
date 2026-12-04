#!/bin/bash
# The teacher at low effort on the every-fifth 400, as eval/accuracy-teacher.sbatch runs it (code afc54e3, TP 2, 4 at
# once, the same episodes and protocol), in 32 shards of about 12 episodes and short jobs that backfill: each job takes
# whatever shard is free when it starts (eval/relay.sh) and the next until its time is up; a shard cut by the time limit
# is taken up again where its records end. Submit with --partition=gpu_requeue or gpu_quad.
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:2,vram:48G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[245-247]  # no bf16 (RTX 8000, V100, A100 MIG); 169: a GPU fault
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=11
#SBATCH --mem=128G  # the teacher's collection peaked at 75 GB
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/accuracy-%x-%j.out
O=/n/scratch/users/e/edk005/vla/on-policy-distillation
export KIND=accuracy SESSIONS=4 TP=2 NAME=teacher-low CODE_SHA=afc54e3 SHARD=0/32 \
  MODEL=$O/work/models/Qwen3.8-27B-PEAR-LIBERO_only MODEL_FILE=configs/models/teacher.sh \
  EPISODES=$O/code/afc54e3/configs/episodes/libero_every5.json \
  OVERRIDES=+data.apply_chat_template_kwargs.reasoning_effort=low
exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/relay.sh
