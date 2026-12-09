#!/bin/bash
# A student on LIBERO-Pro or LIBERO-Plus (main 4638640's default episodes: configs/episodes/<bench>_every20.json), PEAR's
# protocol as for LIBERO (eval/accuracy.sbatch: one GPU, 8 at once), in 8 shards that relaying jobs take as they start;
# records in runs/perturbation-4638640/<bench>/<model>.
#   EVAL_NAME=<model> BENCH=libero_pro|libero_plus MODEL=<dir> interns/bin/submit .../eval/perturbation.sbatch
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:1,vram:45G
#SBATCH --exclude=compute-g-17-[145-161,165,169],compute-gc-17-[242,245-247]  # no bf16 (RTX 8000, V100, A100 MIG); g-17-169, gc-17-242: GPU faults
#SBATCH --time=1-00:00:00  # 12 h cost up to 8 in-flight episodes per job at each limit
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/perturbation-%x-%j.out
C=/n/scratch/users/e/edk005/vla/on-policy-distillation/code/4638640
export NAME=${EVAL_NAME:?} KIND=perturbation SESSIONS=8 CODE_SHA=4638640 SHARD=0/8 MODEL_FILE=configs/models/qwen3_5_9b.sh \
  EPISODES=$C/configs/episodes/${BENCH:?}_every20.json
exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/relay.sh
