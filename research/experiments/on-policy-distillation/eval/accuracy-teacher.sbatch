#!/bin/bash
# eval/run.sh's accuracy evaluation for the 27B teacher: one TP2 replica on two GPUs of 48 GB, 4 episodes at once (as
# the teacher's collection ran; resources only, no key of PEAR's protocol). Usage: eval/run.sh.
#SBATCH --partition=gpu_requeue  # preemptible and billed at 0.1 per GPU instead of 5; a requeued job resumes
#SBATCH --requeue
#SBATCH --gres=gpu:2,vram:48G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[245-247]  # Quadro RTX 8000, V100, A100 MIG: no bf16; 169: a GPU fault
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=11
#SBATCH --mem=128G  # the teacher's collection peaked at 75 GB
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/accuracy-%x-%j.out
KIND=accuracy SESSIONS=4 TP=2 exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/run.sh
