#!/usr/bin/env bash
# a pod's first-of-2 collection: waves of plan_wave.py until its tasks are done (or the pod is stopped).
#   usage: bash collect_pod.sh <TP>
TP=$1
export WORK_DIR=/workspace/w HF_HOME=/workspace/hf USER=root
cd /workspace/rd
M=$(ls -d $WORK_DIR/models/*PEAR-LIBERO_only* | head -1)
CPUS=${NUM_CPUS:-$(nproc)}; [ "$CPUS" -gt 64 ] && CPUS=64  # NUM_CPUS: a container that allows few threads (RunPod 16 vCPU: 8,704)
w=1
for attempt in $(seq 1 30); do
  /workspace/w/envs/verl/bin/python /workspace/plan_wave.py /workspace/tasks.json $WORK_DIR/runs /workspace/wave_$w.json $w \
    || { echo ALL_DONE; break; }
  if [ "$(python3 -c "import json;print(len(json.load(open('/workspace/wave_$w.json'))['env']))")" = 0 ]; then w=$((w + 1)); continue; fi
  FIRST_K=2 TP=$TP NUM_CPUS=$CPUS LIBERO_SERVERS=${LIBERO_SERVERS:-$((CPUS / 2))} SESSIONS_PER_REPLICA=8 \
    EPISODES=/workspace/wave_$w.json MODEL=$M RUN=$WORK_DIR/runs/wave_${w}_$attempt \
    bash scripts/run.sh scripts/collect.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=${STORAGE_UNITS:-6}
  echo WAVE_EXIT $w $attempt $?
done
echo DRIVER_DONE
