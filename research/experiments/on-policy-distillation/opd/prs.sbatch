#!/bin/bash
# Hourly: opd/prs.py pulls, verifies and merges Sophie's OPD checkpoint PRs into $RI_SCRATCH/opd-prs; its log is
# $RI_SCRATCH/opd-prs/prs.log.
#SBATCH --partition=medium
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/opd-prs-%j.out
set -euo pipefail
OUT=/n/scratch/users/e/edk005/vla/on-policy-distillation/opd-prs
mkdir -p "$OUT"
while true; do
  /n/scratch/users/e/edk005/vla/on-policy-distillation/work/envs/verl/bin/python \
    /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/opd/prs.py \
    "$OUT" 2>&1 | grep -E '#[0-9]+ |Error' | tee -a "$OUT/prs.log" || true
  sleep 3600
done
