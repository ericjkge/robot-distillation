"""SFT accuracy on Modal: main's scripts/eval.sh, PEAR's LIBERO protocol on every fifth initial state (400 episodes,
configs/episodes/libero_every5.json), in the same 8 shards as O2's eval/run.sh, one H100 per shard with PEAR's own 32
episodes at once. Each shard starts from the records O2 already has (uploaded from runs/accuracy-afc54e3), so only the
rest runs; a rerun resumes. Every Function sets max_containers and a timeout (the course's rule). Run in the team's
environment, e.g. -e Noise-Robust-Flow-Maps:
    modal run -e <env> modal/app.py::setup                          # once, CPU only: PEAR's environments, the checkpoint
    modal run -e <env> modal/app.py --shards 2 --episodes 8         # pilot: 8 episodes of shard 2 on one H100 (its cost)
    modal run -e <env> modal/app.py --shards 2,3,6,7                # whole shards, one H100 each (at most 4 at once)
    modal volume get -e <env> opd-eval runs/accuracy-afc54e3 <O2 runs dir>   # the records, for O2 to merge
Before the first H100 run, post on Ed what runs and what the pilot cost (the course's rule)."""

import subprocess
from pathlib import Path

import modal

WORK = "/work"
CODE = "/root/robot-distillation"
COMMIT = "afc54e3"  # main: the every-fifth evaluation (PR #12)
SET = f"{WORK}/runs/accuracy-{COMMIT}/libero/sft-9b"
O2_SET = Path(f"/n/scratch/users/e/edk005/vla/on-policy-distillation/runs/accuracy-{COMMIT}/libero/sft-9b")
MODEL = f"{WORK}/models/sft-9b"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "wget", "bzip2", "ca-certificates", "build-essential", "numactl", "libegl1", "libgl1")
    .run_commands(
        f"git clone -q https://github.com/ericjkge/robot-distillation {CODE}",
        f"git -C {CODE} checkout -q {COMMIT}",
        f"git -C {CODE} submodule update -q --init",
        f"cd {CODE} && bash scripts/verl.sh",  # PEAR's verl with main's patches
    )
)
volume = modal.Volume.from_name("opd-eval", create_if_missing=True)
app = modal.App("opd-eval", image=image)


def sh(command: str) -> None:
    """Runs a bash command in the code directory with WORK_DIR set, its output streamed to the Modal logs."""
    subprocess.run(["bash", "-c", f"set -euo pipefail; export WORK_DIR={WORK}; cd {CODE}; {command}"], check=True)


@app.function(cpu=16, memory=65536, max_containers=1, timeout=4 * 3600, volumes={WORK: volume})
def setup():
    """PEAR's environments (CUDA extensions built for the H100, 9.0), the SFT checkpoint and the teacher's chat template,
    which the student's model file reads, into the volume."""
    sh(f"""
    CUDA_ARCH=9.0 MAX_JOBS=8 BENCHES=libero MODEL_FILES=" " bash scripts/setup.sh
    {WORK}/envs/verl/bin/hf download eddykang06/qwen3.5-9b-pear-libero-sft --local-dir {MODEL} > /dev/null
    {WORK}/envs/verl/bin/hf download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \\
      --local-dir {WORK}/models/Qwen3.8-27B-PEAR-LIBERO_only > /dev/null
    """)
    volume.commit()


@app.function(gpu="H100", cpu=16, memory=131072, max_containers=4, timeout=12 * 3600, volumes={WORK: volume})
def shard(i: int, episodes: int = 0):
    """Shard i of 8: the episodes not yet recorded (the first `episodes` of them for a pilot), 32 at once."""
    sh(f"""
    run={SET}/shard-{i}-of-8/attempt-modal-$(date +%s)
    mkdir -p $run
    PYTHONPATH=src {WORK}/envs/verl/bin/python -m opd.episodes configs/episodes/libero_every5.json \\
      {SET}/shard-{i}-of-8 --shard {i}/8 > $run/episodes.json
    [ -s $run/episodes.json ] || {{ echo "shard {i}: every episode is recorded"; exit 0; }}
    if [ {episodes} -gt 0 ]; then
      python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['env']=d['env'][:{episodes}]; json.dump(d,open(sys.argv[1],'w'))" \\
        $run/episodes.json
    fi
    echo "== shard {i}: $(grep -o '"trial_id"' $run/episodes.json | wc -l) episodes"
    LIBERO_SERVERS=10 EPISODES=$run/episodes.json MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL={MODEL} RUN=$run \\
      bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=2
    """)
    volume.commit()


@app.local_entrypoint()
def main(shards: str, episodes: int = 0):
    """Uploads O2's records of these shards (so they are not rerun), then runs the shards, one H100 each."""
    ids = [int(i) for i in shards.split(",")]
    with volume.batch_upload(force=True) as batch:
        for i in ids:
            for dump in (O2_SET / f"shard-{i}-of-8").glob("attempt-*/val_dumps/*.jsonl"):
                batch.put_file(dump, f"/{SET[len(WORK) + 1 :]}/{dump.relative_to(O2_SET)}")
    print(f"shards {ids}: O2's records uploaded; running" + (f" the first {episodes} episodes of each" if episodes else ""))
    list(shard.map(ids, kwargs={"episodes": episodes}))
