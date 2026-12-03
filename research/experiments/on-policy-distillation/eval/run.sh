#!/bin/bash
# Evaluation of any model (a base model, an SFT or OPD checkpoint's huggingface/ directory, or the teacher) on a PEAR
# episode file by PEAR's protocol (examples/eval/: one run per episode, 256,000 response tokens, main's scripts/eval.sh)
# (xhigh effort, the chat template's default) as one of two kinds, run by their own job scripts (main's README, step 4):
#   - accuracy (eval/accuracy.sbatch): success rates and tokens, on any GPU, 8 episodes at once per replica (which,
#     with the storage units, changes no key of PEAR's protocol: main's tests/test_eval_protocol.py);
#   - speed (eval/speed.sbatch): time per episode, on one GPU type (L40S) and 4 episodes at once per replica, so that
#     times compare across models.
# SHARD=i/n runs every n-th episode, so a set splits across jobs, each an unbiased sample; a requeued job resumes (main's
# opd.episodes). Records land in runs/<accuracy | speed>-<sha>/<BENCH>/<NAME>/, which main's opd.report reads.
#   DESC=... NAME=sft-9b MODEL=<model dir> MODEL_FILE=configs/models/qwen3_5_9b.sh CODE_SHA=<sha> \
#     [BENCH=libero | libero_pro | libero_plus] [EPISODES=<episode file>] [SHARD=0/8] research/bin/submit \
#     on-policy-distillation research/experiments/on-policy-distillation/eval/<accuracy | speed>.sbatch
# The teacher (MODEL_FILE=configs/models/teacher.sh) runs TP2 on two GPUs: eval/accuracy-teacher.sbatch; its effort is
# OVERRIDES=+data.apply_chat_template_kwargs.reasoning_effort=low (main's scripts/eval.sh; xhigh is the default).
set -euo pipefail
OUT=/n/scratch/users/e/edk005/vla/on-policy-distillation
KIND=${KIND:?accuracy | speed}
SESSIONS=${SESSIONS:?episodes at once per replica}
NAME=${NAME:?a name for the evaluated model, e.g. sft-9b}
MODEL=${MODEL:?the model directory}
MODEL_FILE=${MODEL_FILE:?configs/models/qwen3_5_9b.sh | qwen3_5_4b.sh | teacher.sh}
BENCH=${BENCH:-libero}
SHARD=${SHARD:-0/1}
CODE_SHA=${CODE_SHA:?the commit of the code to run}
CODE=$OUT/code/$CODE_SHA
export WORK_DIR=$OUT/work
exec 9> "$OUT/code/.lock"
flock 9  # the jobs may start together
if [ ! -d "$CODE" ]; then
  git clone -q /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation "$CODE"
  git -C "$CODE" checkout -q "$CODE_SHA"
  git -C "$CODE" submodule update -q --init
  (cd "$CODE" && bash scripts/verl.sh)  # PEAR's verl with main's patches
fi
flock -u 9
cd "$CODE"
echo "code $(git rev-parse HEAD) on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"
echo "model $MODEL"

if [ "$BENCH" = libero ]; then
  EPISODES=${EPISODES:-$CODE/third_party/pear/pear/envs/libero/configs/libero_all.json}
else
  EPISODES=${EPISODES:-$CODE/third_party/pear/pear/envs/$BENCH/configs/all.json}
fi
SHARD_DIR=$OUT/runs/$KIND-${CODE_SHA:0:7}/$BENCH/$NAME/shard-${SHARD/\//-of-}
RUN=$SHARD_DIR/attempt-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
export RUN
mkdir -p "$RUN"
PYTHONPATH=src "$WORK_DIR/envs/verl/bin/python" -m opd.episodes "$EPISODES" "$SHARD_DIR" --shard "$SHARD" > "$RUN/episodes.json"
if [ ! -s "$RUN/episodes.json" ]; then
  echo "$KIND $NAME $BENCH shard $SHARD: every episode is done"
  exit 0
fi
start=$SECONDS
# Ray reserves 2 CPUs per GPU for the replicas' placement groups; 4 simulators, 2 storage units and the queue's
# controller take the rest
# one machine: Ray starts here, not through srun, whose CPU binding O2 refuses for this step (61099506)
unset SLURM_JOB_NODELIST
SESSIONS_PER_REPLICA=$SESSIONS LIBERO_SERVERS=4 BENCH=$BENCH EPISODES=$RUN/episodes.json \
  MODEL_FILE=$MODEL_FILE MODEL=$MODEL \
  bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=2 ${OVERRIDES:-}
echo "$KIND $NAME $BENCH shard $SHARD: $((SECONDS - start)) s"
# then another shard in this allocation (eval/relay.sh); appended only, so jobs running this file read it at their end
exec bash /n/data1/hms/dbmi/zitnik/lab/users/edk005/robot-distillation/.wt/on-policy-distillation/research/experiments/on-policy-distillation/eval/relay.sh
