#!/usr/bin/env bash
# Speed evaluation on FASRC Cannon (README, Evaluation): one 4-GPU H200 machine of seas_gpu (AMD EPYC), whole, for
# every speed run, so that all of them are timed on the same GPU and CPU. For each model of SPEED_MODELS (the settings
# file, scripts/cannon/settings/speed-h200.env) in order, scripts/eval.sh SPEED=1 on LIBERO's 80: one episode at a
# time per replica, 4 replicas of a student (1 GPU each), 2 of the teacher (2 GPUs each). A model's episodes already
# recorded under its run directory are skipped (python -m opd.episodes), so a resubmission resumes, and a model whose
# directory is missing (not downloaded yet) is skipped with a note. scripts/cannon/gpu_guard.sh cancels the job after
# NORUN_MIN minutes without an evaluation or IDLE_MIN minutes of every GPU idle while one is up.
#   sbatch --export=ALL,SETTINGS=scripts/cannon/settings/speed-h200.env scripts/cannon/speed.sbatch
# HOLD=1 holds the machine without evaluating, for interactive debugging: the guard cancels it after IDLE_MIN minutes
# (60) of every GPU idle; inside it, srun --jobid=<job> --overlap runs this file (HOLD unset) or a single eval.
#   sbatch --export=ALL,HOLD=1,SETTINGS=... scripts/cannon/speed.sbatch
#SBATCH -J opd-speed
#SBATCH -A ydu_lab
#SBATCH -p seas_gpu
#SBATCH --constraint=h200
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH -t 2-00:00:00
#SBATCH -o %x-%j.out
set -euo pipefail

export WORK_DIR=${WORK_DIR:-/n/netscratch/ydu_lab/Everyone/$USER}
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}
# gcc 13 for every process (scripts/cannon/distill.sbatch): tilelang compiles CUDA with -std=c++20 at runtime
export PATH=$WORK_DIR/toolchain/bin:$PATH CXX=$WORK_DIR/toolchain/bin/g++ CC=$WORK_DIR/toolchain/bin/gcc
ROOT=${ROOT:-$HOME/robot-distillation}  # under sbatch this file runs from a copy
cd "$ROOT"
# shellcheck source=/dev/null
source "${SETTINGS:?the settings file: SPEED_DIR and SPEED_MODELS}"
: "${SPEED_DIR:?set by the settings file}" "${SPEED_MODELS:?set by the settings file}"
mkdir -p "$SPEED_DIR"
LOG=$SPEED_DIR/gpu_util-$SLURM_JOB_ID.log

# the protocol's machine: H200s (the report also compares the CPU, which each run records in its speed.json)
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
[[ $gpu_name == *H200* ]] || { echo "speed runs are timed on H200s, not $gpu_name" >&2 && exit 1; }

if [ -n "${HOLD:-}" ]; then
  LOG=$LOG IDLE_MIN=${IDLE_MIN:-60} bash scripts/cannon/gpu_guard.sh
  exit
fi

RUN_PATTERN="run.sh scripts/eval.sh"
LOG=$LOG IDLE_MIN=${IDLE_MIN:-45} RUN_PATTERN=$RUN_PATTERN NORUN_MIN=${NORUN_MIN:-20} bash scripts/cannon/gpu_guard.sh &
GUARD=$!
trap 'kill $GUARD 2> /dev/null || true' EXIT

EPISODE_FILE=$ROOT/configs/episodes/libero_speed80.json
for spec in "${SPEED_MODELS[@]}"; do
  read -r name model_file model step overrides <<< "$spec"
  run_dir=$SPEED_DIR/$name
  if [ ! -d "$model" ]; then
    echo "$(date -u +%FT%TZ) $name: no model at $model, skipped"
    continue
  fi
  mkdir -p "$run_dir"
  episodes=$run_dir/episodes-$SLURM_JOB_ID.json
  PYTHONPATH=$ROOT/src "$WORK_DIR/envs/verl/bin/python" -m opd.episodes "$EPISODE_FILE" "$run_dir" > "$episodes"
  if [ ! -s "$episodes" ]; then
    echo "$(date -u +%FT%TZ) $name: every episode recorded"
    continue
  fi
  echo "$(date -u +%FT%TZ) $name: evaluating ($run_dir/driver.log)"
  read -r -a extra <<< "${overrides:-}"
  status=0
  MODEL_FILE=$model_file MODEL=$model RUN=$run_dir CKPT_STEP=$step EPISODES=$episodes SPEED=1 \
    bash scripts/run.sh scripts/eval.sh "${extra[@]}" >> "$run_dir/driver.log" 2>&1 || status=$?
  echo "$(date -u +%FT%TZ) $name: eval exited with $status"
done
