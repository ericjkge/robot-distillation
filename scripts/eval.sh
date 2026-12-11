#!/usr/bin/env bash
# Step 4: evaluates a model with PEAR's protocol on a benchmark's fixed subset, the same for every model (README):
# accuracy on LIBERO (configs/episodes/libero_every5.json, 400 of 2,000), generalization on LIBERO-Pro
# (libero_pro_every20.json, 480 of 10,000) and LIBERO-Plus (libero_plus_every20.json, 503 of 10,030); with SPEED=1,
# speed on LIBERO (libero_speed80.json, 80: every task at initial states 0 and 25), one episode at a time per replica
# on the model's own tensor parallelism (its file's SPEED_TP), PEAR's agent loop timed (src/opd/speed.py).
# EPISODES=<file> evaluates another, e.g. PEAR's full set or a shard (python -m opd.episodes).
#   MODEL_FILE=configs/models/<model>.sh MODEL=<model dir> RUN=<run dir> [CKPT_STEP=<checkpoint step>] \
#     [BENCH=libero|libero_plus|libero_pro] [SPEED=1] [THINK_CAP=<tokens>] bash scripts/run.sh scripts/eval.sh [overrides]
# The teacher's effort is an override: +data.apply_chat_template_kwargs.reasoning_effort=xhigh (or low).
source "$(dirname "$0")/common.sh"

MAX_RESPONSE=${MAX_RESPONSE:-256000}  # PEAR's evaluation recipes' (training runs at common.sh's 160,000)
SPEED=${SPEED:-0}
if [ "$SPEED" = 1 ]; then
  [ "${BENCH:-libero}" = libero ] || { echo "SPEED=1 times LIBERO, not BENCH=$BENCH" >&2 && exit 1; }
  [ "${SESSIONS_PER_REPLICA:-1}" = 1 ] || { echo "SPEED=1 runs one session per replica" >&2 && exit 1; }
  SESSIONS_PER_REPLICA=1
  EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_speed80.json}
fi
case ${BENCH:-libero} in
  libero) EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_every5.json} ;;
  libero_pro) EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_pro_every20.json} ;;
  libero_plus) EPISODES=${EPISODES:-$ROOT/configs/episodes/libero_plus_every20.json} ;;
  *) echo "BENCH=$BENCH: libero, libero_pro or libero_plus" >&2 && exit 1 ;;
esac

pear_args

RUN_ARGS+=(trainer.eval_step="${CKPT_STEP:-0}")  # the step in the records' names
if [ "$SPEED" = 1 ]; then
  RUN_ARGS+=(
    actor_rollout_ref.rollout.tensor_model_parallel_size="${SPEED_TP:?set by the model file}"
    # one agent-loop process per session: PEAR's 8 decoding slots per process leave none below 4 replicas
    run_sizes.seqs_per_agent_worker=2
    actor_rollout_ref.rollout.enable_prefix_caching=true  # a session's next round prefills only its new tokens
    "+actor_rollout_ref.rollout.custom.lmcache={enable: false}"  # one session's prefixes fit its replica's KV cache
    +actor_rollout_ref.rollout.custom.request_timing=true  # patch 0047: each request's engine timestamps
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROOT/configs/agent_loop_speed.yaml"
  )
  # what the run's times depend on, which opd.report checks before comparing two runs: the GPU, and the CPU, which
  # runs the simulators (Cannon's H200s come in AMD and Intel machines)
  mkdir -p "$RUN"
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null || echo unknown)
  cpu_name=$(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -1)
  printf '{"gpu": "%s", "gpu_name": "%s", "cpu_name": "%s", "tp": %s, "think_cap": %s}\n' "$GPU" "$gpu_name" \
    "${cpu_name:-unknown}" "$SPEED_TP" "${THINK_CAP:-null}" > "$RUN/speed.json"
fi
# THINK_CAP=<tokens>: each turn's reasoning stops there and the model answers (src/opd/think_cap.py); a speed run caps
# inside its timed loop, any other run through PEAR's loop with the cap. $RUN/think_cap.json records it.
if [ -n "${THINK_CAP:-}" ]; then
  RUN_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.THINK_CAP='$THINK_CAP'")
  [ "$SPEED" = 1 ] || RUN_ARGS+=(actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROOT/configs/agent_loop_capped.yaml")
  mkdir -p "$RUN"
  printf '{"think_cap": %s}\n' "$THINK_CAP" > "$RUN/think_cap.json"
fi
pear_exec eval "$@"
