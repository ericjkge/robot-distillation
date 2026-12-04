#!/bin/bash
# smoke/opd-main.sbatch's teacher or rollout machine (2 GPUs).
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:2,vram:48G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[245-247]
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/smoke-opd-main-%x-%j.out
exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/smoke/opd-main.sbatch
