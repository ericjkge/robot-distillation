#!/bin/bash
# A student on LIBERO-Pro or LIBERO-Plus (main 4638640's default episodes: configs/episodes/<bench>_every20.json), PEAR's
# protocol as for LIBERO (eval/accuracy.sbatch: one GPU, 8 at once), in 8 shards that relaying jobs take as they start;
# records in runs/perturbation-4638640/<bench>/<model>.
#   EVAL_NAME=<model> BENCH=libero_pro|libero_plus MODEL=<dir> interns/bin/submit .../eval/perturbation.sbatch
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:1,vram:45G
#SBATCH --exclude=compute-g-17-[145-161,165],compute-gc-17-[245-247]  # RTX 8000, V100, A100 MIG, RTX 6000 (the human, Dec 10: the L40S nodes g-17-169, gc-17-242 back in)
#SBATCH --time=4:00:00  # the lead's item 15: short jobs backfill into free L40S/A40 slots; a job resumes from its records
#SBATCH --cpus-per-task=11
#SBATCH --mem=64G  # item 15: peak RSS ~45 GB
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/perturbation-%x-%j.out
C=/n/scratch/users/e/edk005/vla/on-policy-distillation/code/4638640
export NAME=${EVAL_NAME:?} KIND=perturbation SESSIONS=8 CODE_SHA=4638640 SHARD=0/8 MODEL_FILE=configs/models/qwen3_5_9b.sh \
  EPISODES=$C/configs/episodes/${BENCH:?}_every20.json
exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/relay.sh
