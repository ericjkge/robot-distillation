#!/bin/bash
# eval/run.sh's speed evaluation: time per episode on one L40S per student replica, 4 episodes at once (the teacher's
# TP2 replica holds about 4 long contexts), the same for every model on the same shards. Usage: eval/run.sh.
#SBATCH --partition=gpu_requeue  # preemptible and billed at 0.1 per GPU instead of 5; a requeued job resumes
#SBATCH --requeue
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/speed-%x-%j.out
KIND=speed SESSIONS=4 exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/run.sh
