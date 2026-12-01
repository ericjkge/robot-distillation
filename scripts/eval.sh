#!/usr/bin/env bash
# Step 4: evaluates a model on a benchmark's episode file. LIBERO by default on every fifth of its 50 initial states per
# task (configs/episodes/libero_every5.json: 400 of PEAR's 2,000 episodes, the same for every model);
# EPISODES=<file> evaluates another, e.g. PEAR's full set or a shard (python -m opd.episodes).
#   MODEL_FILE=configs/models/<model>.sh MODEL=<model dir> RUN=<run dir> [CKPT_STEP=<checkpoint step>] \
#     [BENCH=libero|libero_plus|libero_pro] bash scripts/run.sh scripts/eval.sh [overrides]
# The teacher's effort is an override: +data.apply_chat_template_kwargs.reasoning_effort=xhigh (or low).
source "$(dirname "$0")/common.sh"

MAX_RESPONSE=${MAX_RESPONSE:-256000}  # PEAR's evaluation recipes' (training runs at common.sh's 160,000)
[ "${BENCH:-libero}" != libero ] || EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_every5.json}

pear_args

RUN_ARGS+=(trainer.eval_step="${CKPT_STEP:-0}")  # the step in the records' names
pear_exec eval "$@"
