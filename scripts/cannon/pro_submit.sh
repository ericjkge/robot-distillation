#!/usr/bin/env bash
# Submits LIBERO-Pro shards on FASRC Cannon (scripts/cannon/pro.sbatch): for each shard, its episodes not yet recorded
# under its directory (python -m opd.episodes; any attempt's val_dumps), split into PARTS jobs, each in an attempt
# directory of its own under the shard's. Run on a login node (light: it reads the records and calls sbatch). Again
# after jobs end, it submits only what is still missing; while a shard's jobs still run, don't (they'd be run twice).
#   NAME=opd-9b-sft-step100 MODEL=<dir> PARTS=4 bash scripts/cannon/pro_submit.sh 5 6 7 [-- sbatch options]
# BENCH=libero evaluates LIBERO accuracy instead (configs/episodes/libero_every5.json, 400 in 8 shards of 50), and
# THINK_CAP=<tokens> caps each turn's reasoning (scripts/eval.sh); both reach the jobs.
set -euo pipefail
export WORK_DIR=${WORK_DIR:-/n/netscratch/ydu_lab/Everyone/$USER}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
: "${NAME:?the run name}" "${MODEL:?the model dir}"
PARTS=${PARTS:-4}
BENCH=${BENCH:-libero_pro}
case $BENCH in
  libero) EPISODE_FILE=configs/episodes/libero_every5.json ;;
  libero_pro) EPISODE_FILE=configs/episodes/libero_pro_every20.json ;;
  *) echo "BENCH=$BENCH: libero or libero_pro" >&2 && exit 1 ;;
esac
PY=$WORK_DIR/envs/verl/bin/python
SHARDS=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do SHARDS+=("$1"); shift; done
[ "${1:-}" = -- ] && shift
stamp=$(date +%s)
for shard in "${SHARDS[@]}"; do
  shard_dir=${RUNS_DIR:-$WORK_DIR/runs}/$BENCH/$NAME/shard-$shard-of-8
  mkdir -p "$shard_dir"
  missing=$(PYTHONPATH=src "$PY" -m opd.episodes "$EPISODE_FILE" "$shard_dir" --shard "$shard/8")
  if [ -z "$missing" ]; then
    echo "shard $shard: every episode recorded"
    continue
  fi
  for ((k = 0; k < PARTS; k++)); do
    run=$shard_dir/attempt-$stamp-part$k
    mkdir -p "$run"
    "$PY" -c "import json,sys;d=json.loads(sys.stdin.read());d['env']=d['env'][$k::$PARTS];json.dump(d,sys.stdout)" \
      <<< "$missing" > "$run/episodes.json"
    n=$("$PY" -c "import json,sys;print(len(json.load(open(sys.argv[1]))['env']))" "$run/episodes.json")
    if [ "$n" -eq 0 ]; then
      rm -r "$run"
      continue
    fi
    job=$(sbatch --parsable -J "${BENCH#libero_}-$shard.$k" -o "$run/slurm-%j.out" "$@" \
      --export=ALL,RUN="$run",MODEL="$MODEL",ROOT="$ROOT",BENCH="$BENCH" scripts/cannon/pro.sbatch)
    echo "shard $shard part $k: $n episodes, job $job, $run"
  done
done
