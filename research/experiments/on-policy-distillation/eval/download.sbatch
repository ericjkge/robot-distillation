#!/bin/bash
# Downloads a Hub model at a pinned revision to $RI_SCRATCH/models/<NAME>, for eval/run.sh.
#   REPO=<repo> REVISION=<sha> MODEL_DIR=<dir name> interns/bin/submit research/experiments/on-policy-distillation/eval/download.sbatch
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/download-%j.out
set -euo pipefail
O=/n/scratch/users/e/edk005/vla/on-policy-distillation
"$O/work/envs/verl/bin/hf" download "${REPO:?}" --revision "${REVISION:?}" --local-dir "$O/models/${MODEL_DIR:?}"
ls -la "$O/models/$MODEL_DIR"
