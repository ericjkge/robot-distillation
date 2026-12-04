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
# a pull is cut after an hour (a download can hang: 61744393 stalled after 51 GB) and retried at once, resuming its
# partial files; otherwise the next pull is an hour later
while true; do
  status=0
  timeout 1h /n/scratch/users/e/edk005/vla/on-policy-distillation/work/envs/verl/bin/python \
    /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/opd/prs.py \
    "$OUT" > "$OUT/last.out" 2>&1 || status=$?
  grep -E '#[0-9]+ ' "$OUT/last.out" >> "$OUT/prs.log" || true
  [ "$status" = 124 ] || sleep 3600
done
