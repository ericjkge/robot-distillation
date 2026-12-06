#!/usr/bin/env bash
# Step 4: evaluates a model with PEAR's protocol on a benchmark's fixed subset, the same for every model (README):
# accuracy on LIBERO (configs/episodes/libero_every5.json, 400 of 2,000), generalization on LIBERO-Pro
# (libero_pro_every20.json, 480 of 10,000) and LIBERO-Plus (libero_plus_every20.json, 503 of 10,030).
# EPISODES=<file> evaluates another, e.g. PEAR's full set or a shard (python -m opd.episodes).
#   MODEL_FILE=configs/models/<model>.sh MODEL=<model dir> RUN=<run dir> [CKPT_STEP=<checkpoint step>] \
#     [BENCH=libero|libero_plus|libero_pro] bash scripts/run.sh scripts/eval.sh [overrides]
# The teacher's effort is an override: +data.apply_chat_template_kwargs.reasoning_effort=xhigh (or low).
source "$(dirname "$0")/common.sh"

MAX_RESPONSE=${MAX_RESPONSE:-256000}  # PEAR's evaluation recipes' (training runs at common.sh's 160,000)
case ${BENCH:-libero} in
  libero) EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_every5.json} ;;
  libero_pro) EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_pro_every20.json} ;;
  libero_plus) EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_plus_every20.json} ;;
  *) echo "BENCH=$BENCH: libero, libero_pro or libero_plus" >&2 && exit 1 ;;
esac

pear_args

RUN_ARGS+=(trainer.eval_step="${CKPT_STEP:-0}")  # the step in the records' names
pear_exec eval "$@"
