#!/bin/bash
# eval/run.sh's accuracy evaluation: success rates and tokens on any GPU of 45 GB or more with bf16, one student replica
# per GPU, 8 episodes at once (as the 9B baseline ran). Usage: eval/run.sh.
#SBATCH --partition=gpu_requeue  # preemptible and billed at 0.1 per GPU instead of 5; a requeued job resumes
#SBATCH --requeue
#SBATCH --gres=gpu:1,vram:45G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[242,245-247]  # Quadro RTX 8000, V100, A100 MIG: no bf16; g-17-169, gc-17-242: GPU faults
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=11  # three jobs fit the gpu partition's 34 CPUs per user
#SBATCH --mem=96G  # the 9B baseline measured 35 GB
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/accuracy-%x-%j.out
: "${EPISODES:?the episode file, e.g. code/afc54e3/configs/episodes/libero_every5.json (run.sh would default to all 2,000)}"
NAME=${EVAL_NAME:?interns/bin/submit sets NAME to the project name} KIND=accuracy SESSIONS=8 exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/run.sh
