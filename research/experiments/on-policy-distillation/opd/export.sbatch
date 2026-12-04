#!/bin/bash
# Exports a verified Cannon OPD checkpoint (Sophie's PR, pulled by opd/prs.py) to a Hugging Face model directory for
# eval/run.sh: PEAR's export_checkpoint.sh with the run's own config (resume/original-config.yaml names the fp32 modules).
#   STEP=30 interns/bin/submit research/experiments/on-policy-distillation/opd/export.sbatch
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/opd-export-%j.out
set -euo pipefail
OUT=/n/scratch/users/e/edk005/vla/on-policy-distillation
H=$OUT/opd-prs/qwen3.5-9b-pear-libero-opd/pr-1/cannon-handoff
MODEL=$OUT/models/opd-9b-cannon-step${STEP:?the update}
WORK_DIR=$OUT/work RUN_CONFIG=$H/resume/original-config.yaml \
  bash "$OUT/code/fd115fb/third_party/pear/scripts/export_checkpoint.sh" "$H/run/ckpt/global_step_$STEP" "$MODEL"
ls -la "$MODEL"
