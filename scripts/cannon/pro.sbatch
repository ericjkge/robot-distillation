#!/usr/bin/env bash
# LIBERO-Pro on FASRC Cannon: one part of one shard (configs/episodes/libero_pro_every20.json in 8 shards of 60), its
# episodes in $RUN/episodes.json, written by scripts/cannon/pro_submit.sh, which splits a shard's missing episodes
# into parts and submits this file for each. eval.sh runs on the job's GPUs, one replica each with 8 sessions (the
# protocol's per-replica sizes) and 4 LIBERO simulators per GPU. Each episode's record is written when it ends, so a
# job ended early keeps the episodes it finished; pro_submit.sh again runs the rest. scripts/cannon/gpu_guard.sh cancels
# the job after NORUN_MIN minutes without the evaluation or IDLE_MIN minutes of every GPU idle while it runs.
#SBATCH -J opd-pro
#SBATCH -A ydu_lab
#SBATCH -p gpu,seas_gpu,gpu_h200
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH -c 32
#SBATCH --mem=240G
#SBATCH -t 1-06:00:00
#SBATCH -o %x-%j.out
set -euo pipefail

export WORK_DIR=${WORK_DIR:-/n/netscratch/ydu_lab/Everyone/$USER}
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}
# gcc 13 for every process (scripts/cannon/distill.sbatch): tilelang compiles CUDA with -std=c++20 at runtime
export PATH=$WORK_DIR/toolchain/bin:$PATH CXX=$WORK_DIR/toolchain/bin/g++ CC=$WORK_DIR/toolchain/bin/gcc
ROOT=${ROOT:-$HOME/robot-distillation}  # under sbatch this file runs from a copy
cd "$ROOT"
: "${RUN:?the attempt directory, with its episodes.json}" "${MODEL:?the model dir}"
MODEL_FILE=${MODEL_FILE:-configs/models/qwen3_5_9b.sh}
BENCH=${BENCH:-libero_pro}  # libero for accuracy (pro_submit.sh); THINK_CAP, if set, reaches eval.sh too
GPUS=$(nvidia-smi -L | wc -l)

n=$("$WORK_DIR/envs/verl/bin/python" -c "import json,sys;print(len(json.load(open(sys.argv[1]))['env']))" "$RUN/episodes.json")
echo "$(date -u +%FT%TZ) $n episodes on $GPUS GPUs ($(hostname), $RUN)"

LOG=$RUN/gpu_util.log IDLE_MIN=${IDLE_MIN:-45} RUN_PATTERN="run.sh scripts/eval.sh" NORUN_MIN=${NORUN_MIN:-20} \
  bash scripts/cannon/gpu_guard.sh &
GUARD=$!
trap 'kill $GUARD 2> /dev/null || true' EXIT

unset SLURM_JOB_NODELIST  # this one machine (run.sh), as the handoff's runs
RUN=$RUN SESSIONS_PER_REPLICA=8 LIBERO_SERVERS=$((4 * GPUS)) BENCH=$BENCH EPISODES=$RUN/episodes.json \
  MODEL_FILE=$MODEL_FILE MODEL=$MODEL \
  bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
  > "$RUN/driver.log" 2>&1  # common.sh tees the step into train.log
