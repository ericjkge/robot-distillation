#!/bin/bash
# SFT accuracy shards on one Colab GPU of 40 GB or more (A100, G4 or H100), for the shards O2 cannot start before the
# presentation: main's scripts/eval.sh (PEAR's LIBERO evaluation; tests/test_eval_protocol.py), the same shards of 24 as
# O2's eval/run.sh: PEAR's own 32 episodes at once per replica on 80 GB or more, 6 on an A100 of 40 GB (the 9B's
# weights take 23 GB; episodes at once change no key of the protocol). Records go to Google Drive, where O2 merges them;
# PEAR's environments (~17 GB) are restored from Drive when saved there (goal9.sh did). Run all again after a
# disconnect: a shard resumes from its recorded episodes.
#   SHARDS="23 19" bash accuracy.sh
set -euo pipefail
: "${SHARDS:?the shards of 24 to run, in order}"
DRIVE=/content/drive/MyDrive/robot-distillation
CODE=/content/robot-distillation
# Colab sets no USER, which PEAR's LIBERO server reads, and its notebook's matplotlib backend, which the simulator's rejects
export WORK_DIR=/content/work USER=${USER:-$(id -un)} MPLBACKEND=Agg
SET=$DRIVE/accuracy-25ccc2c/libero/sft-9b
MODEL=$WORK_DIR/models/sft-9b
mkdir -p "$SET"
step() { echo "== $(date +%H:%M) $*"; }
# while a long step runs: every 2 minutes, the time and the last line of its log (the notebook shows it)
beat() {
  [ -z "${BEAT:-}" ] || kill "$BEAT" 2> /dev/null || true
  (while sleep 120; do echo ".. $(date +%H:%M) $(tail -n 1 "$1" 2> /dev/null | tr -d '\r' | cut -c1-160)"; done) &
  BEAT=$!
}
trap '[ -z "${BEAT:-}" ] || kill "$BEAT" 2> /dev/null || true' EXIT

step "code (main 25ccc2c, PEAR's verl with main's patches)"
if [ ! -f "$CODE/.ready" ]; then
  rm -rf "$CODE"
  git clone -q https://github.com/ericjkge/robot-distillation "$CODE"
  git -C "$CODE" checkout -q 25ccc2c
  git -C "$CODE" submodule update -q --init
  bash "$CODE/scripts/verl.sh"
  touch "$CODE/.ready"
fi
cd "$CODE"

if [ ! -f "$WORK_DIR/.ready" ]; then
  mkdir -p "$WORK_DIR"
  if [ -f "$DRIVE/envs.tar" ]; then
    step "restoring PEAR's environments from Drive"
    rm -rf "$WORK_DIR/envs"
    tar -xf "$DRIVE/envs.tar" -C "$WORK_DIR"
  else
    step "building PEAR's environments (1-2 h, less when a stopped build left them; full log: $DRIVE/setup.log)"
    beat "$DRIVE/setup.log"
    BENCHES=libero MODEL_FILES=" " bash scripts/setup.sh >> "$DRIVE/setup.log" 2>&1 || { tail -n 30 "$DRIVE/setup.log"; exit 1; }
    if tar -cf "$DRIVE/envs.tar.part" -C "$WORK_DIR" envs; then mv "$DRIVE/envs.tar.part" "$DRIVE/envs.tar"; else rm -f "$DRIVE/envs.tar.part"; fi
  fi
  step "the SFT checkpoint (38 GB) and the teacher's chat template, which the student's model file reads"
  HF=$WORK_DIR/envs/verl/bin/hf
  "$HF" download eddykang06/qwen3.5-9b-pear-libero-sft --local-dir "$MODEL" > /dev/null
  "$HF" download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \
    --local-dir "$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only" > /dev/null
  touch "$WORK_DIR/.ready"
fi

# the progress the notebook shows: episodes recorded and successes, this notebook's shards and every shard on Drive
tally() {
  python3 - "$SET" "$SHARDS" << 'PY'
import json, sys
from pathlib import Path
root, mine = Path(sys.argv[1]), set(sys.argv[2].split())
def count(dirs):
    rows = [json.loads(l) for d in dirs for f in d.glob("attempt-*/val_dumps/*.jsonl") for l in f.read_text().splitlines() if l.strip()]
    return len(rows), sum(r["score"] > 0 for r in rows)
shards = sorted(root.glob("shard-*-of-24"))
n, k = count([d for d in shards if d.name.split("-")[1] in mine])
N, K = count(shards)
print(f"this notebook: {n} episodes, {k} successes | Colab total: {N} episodes, {K} successes")
PY
}

# simulators: one per CPU beyond Ray's 2, the queue's 3 and a spare, at most 16
SERVERS=$(($(nproc) - 6 < 16 ? $(nproc) - 6 : 16))
if [ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -lt 70000 ]; then
  export SESSIONS_PER_REPLICA=6
fi
for i in $SHARDS; do
  SHARD_DIR=$SET/shard-$i-of-24
  RUN=$SHARD_DIR/attempt-colab-$(date +%s)
  export RUN
  mkdir -p "$RUN"
  PYTHONPATH=src "$WORK_DIR/envs/verl/bin/python" -m opd.episodes third_party/pear/pear/envs/libero/configs/libero_all.json \
    "$SHARD_DIR" --shard "$i/24" > "$RUN/episodes.json"
  [ -s "$RUN/episodes.json" ] || { step "shard $i: done"; continue; }
  step "shard $i: $(grep -o '"trial_id"' "$RUN/episodes.json" | wc -l) episodes, ${SESSIONS_PER_REPLICA:-32} at once, $SERVERS simulators (log: $RUN/train.log)"
  [ -z "${BEAT:-}" ] || kill "$BEAT" 2> /dev/null || true
  (while sleep 120; do echo ".. $(date +%H:%M) $(tally)"; done) &
  BEAT=$!
  LIBERO_SERVERS=$SERVERS EPISODES=$RUN/episodes.json MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=$MODEL \
    bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=2
  step "shard $i: $(cat "$SHARD_DIR"/attempt-*/val_dumps/*.jsonl 2> /dev/null | wc -l) episodes recorded"
done
