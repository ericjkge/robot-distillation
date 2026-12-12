#!/usr/bin/env bash
# Side-by-side quick evaluation of a 9B student: Eddy's evaluation code (main 25ccc2c scripts/eval.sh, the commit of his
# sft-9b accuracy shards: PEAR's LIBERO protocol, xhigh by the template's default, 256,000 response tokens) on the 80
# episodes of the all-suite teacher comparison (every task of the 4 suites, initial states 0 and 1), all 80 at once on
# one H200, 10 simulators: the same settings for every model, so tokens per turn pair by (episode, turn) and success by
# episode. A rerun resumes (opd.episodes skips recorded episodes).
#   NAME=sft-first2 MODEL=/workspace/w/models/sft-first2 CODE=/workspace/rd bash quick_eval.sh
set -euo pipefail
: "${NAME:?}" "${MODEL:?}" "${CODE:?the clone at 25ccc2c}"
export WORK_DIR=/workspace/w HF_HOME=/workspace/hf USER=root
# RunPod containers see the host's 128-192 CPUs but allow ~8,700-12,800 threads: per-process thread pools sized by nproc
# (Ray, OpenMP, BLAS, tokenizers) hit that limit ("pthread_create failed: Resource temporarily unavailable"). Speed only;
# set the same on every pod (launched with these on 2026-11-29 20:00 UTC).
export NUM_CPUS=${NUM_CPUS:-16} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  NUMEXPR_MAX_THREADS=2 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
cd "$CODE"; [ "$(git rev-parse --short=7 HEAD)" = 25ccc2c ] || { echo "code is not 25ccc2c"; exit 1; }
SET=/workspace/eval/libero/$NAME; RUN=$SET/attempt-$(date +%s); export RUN; mkdir -p "$RUN"
PY=$WORK_DIR/envs/verl/bin/python
PYTHONPATH=src $PY - third_party/pear/pear/envs/libero/configs/libero_all.json "$SET" > "$RUN/episodes.json" <<'PY'
import json, sys
from pathlib import Path
from opd.episodes import expand, recorded
f = json.loads(Path(sys.argv[1]).read_text())
eps = [e for e in expand(f["env"]) if int(e["trial_id"]) in (0, 1)]
fields = list(eps[0])
done = {tuple(str(r["extra_fields"]["episode"]["env"][k]) for k in fields) for r in recorded(Path(sys.argv[2]))}
left = [{k: [e[k]] for k in fields} for e in eps if tuple(str(e[k]) for k in fields) not in done]
print(f"{len(eps)} episodes, {len(left)} left", file=sys.stderr)
if left:
    print(json.dumps({**f, "env": left}))
PY
[ -s "$RUN/episodes.json" ] || { echo "every episode is done"; exit 0; }
SESSIONS_PER_REPLICA=80 LIBERO_SERVERS=10 EPISODES=$RUN/episodes.json MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=$MODEL \
  bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=2
echo EVAL_DONE
