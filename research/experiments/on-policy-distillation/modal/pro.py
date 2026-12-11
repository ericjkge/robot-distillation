"""SFT 9B LIBERO-Pro on Modal (the lead's items 18, 19): main 4638640's scripts/eval.sh with BENCH=libero_pro on
configs/episodes/libero_pro_every20.json, in the same 8 shards as O2's eval/perturbation.sbatch, one H100 per shard
with PEAR's 32 episodes at once. A shard starts from the records O2 already has (uploaded from
runs/perturbation-4638640), so only the rest runs; a rerun resumes. In the environment `test` (the human, Dec 10):
    modal run -e test modal/pro.py --shards 4,5,6,7 [--name opd-9b-sft-step100]
    modal volume get -e test opd-pro runs/perturbation-4638640/libero_pro/sft-9b <dir>   # the records, for O2 to merge
PEAR's environments are built into the image (CPU; CUDA extensions for the H100); the volume holds only the records."""

import shutil
import subprocess
import threading
from pathlib import Path

import modal

ENVS = "/opt/work"  # PEAR's environments and the teacher's chat template, in the image (WORK_DIR)
RECORDS = "/records"  # the volume
CODE = "/root/robot-distillation"
COMMIT = "4638640"  # main: the perturbation evaluation, as O2's runs
SETS = "runs/perturbation-4638640/libero_pro"  # in the volume, as on O2: <SETS>/<name>/shard-i-of-8
O2_RUNS = Path("/n/scratch/users/e/edk005/vla/on-policy-distillation")
MODELS = {  # name: Hub repo, revision, files left out (the OPD repo also holds the 251 GB Cannon handoff)
    "sft-9b": ("eddykang06/qwen3.5-9b-pear-libero-sft", "82a14d6ae1c862c6d3cce48e95b89036c916240e", ""),
    "opd-9b-sft-step100": ("eddykang06/qwen3.5-9b-pear-libero-opd", "1c4f73cd69d7eb69bb4564349cd0a93ada10217f", "cannon-handoff/*"),  # item 20
}
EPISODES = "configs/episodes/libero_pro_every20.json"
CPUS = 24  # Ray's 2 for the replica, 16 simulators for 32 episodes at once, the data queue's 3 and its controller
ENV = {"WORK_DIR": ENVS, "USER": "root", "MPLBACKEND": "Agg", "NUM_CPUS": str(CPUS)}


def sh(command: str) -> None:
    subprocess.run(["bash", "-c", f"set -euo pipefail; cd {CODE}; {command}"], check=True)


def build():
    """PEAR's environments for LIBERO-Pro, built for the H100, and the teacher's chat template (the student's model
    file reads it)."""
    sh(f"""
    CUDA_ARCH=9.0 MAX_JOBS=16 BENCHES=libero_pro MODEL_FILES=" " bash scripts/setup.sh
    {ENVS}/envs/verl/bin/hf download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \\
      --local-dir {ENVS}/models/Qwen3.8-27B-PEAR-LIBERO_only > /dev/null
    """)


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "wget", "bzip2", "ca-certificates", "build-essential", "numactl", "libegl1", "libgl1",
                 "libglib2.0-0", "libsm6", "libxext6", "libxrender1")  # the last four: LIBERO's OpenCV
    .env(ENV)
    .add_local_dir(str(O2_RUNS / "code" / COMMIT), CODE, copy=True)
    .run_commands(  # the copy drops symlinks (verl has some): git restores them, then the checks
        "git config --global --add safe.directory '*'",
        f"cd {CODE} && git checkout -- . && git -C third_party/pear checkout -- . && "
        "git -C third_party/pear/3rdparty/verl/src checkout -- .",
        f"cd {CODE} && test $(git rev-parse --short=7 HEAD) = {COMMIT} && bash scripts/verl.sh --check",
    )
    .run_function(build, cpu=16, memory=65536, timeout=4 * 3600)
)
volume = modal.Volume.from_name("opd-pro", create_if_missing=True)
app = modal.App("opd-pro", image=image)


@app.function(gpu="H100!", cpu=CPUS, memory=163840, max_containers=5, timeout=24 * 3600, volumes={RECORDS: volume})
def shard(i: int, name: str = "sft-9b") -> None:
    """Shard i of 8: the episodes not yet recorded, 32 at once, on local disk; its records and log reach the volume
    every 10 minutes and at the end."""
    shard_dir = Path(RECORDS) / SETS / name / f"shard-{i}-of-8"
    repo, revision, exclude = MODELS[name]
    run = Path(f"/tmp/run/shard-{i}-of-8/attempt-modal")
    run.mkdir(parents=True)
    stop = threading.Event()
    out = shard_dir / f"attempt-modal-{modal.current_function_call_id()}"

    def save():
        for f in [*run.glob("val_dumps/*.jsonl"), run / "train.log"]:
            if f.exists():
                (out / f.parent.relative_to(run)).mkdir(parents=True, exist_ok=True)
                shutil.copy(f, out / f.relative_to(run))
        volume.commit()

    def save_every_10_min():
        while not stop.wait(600):
            save()

    threading.Thread(target=save_every_10_min, daemon=True).start()
    try:
        sh(f"""
        [ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA H100 80GB HBM3" ]
        PYTHONPATH=src {ENVS}/envs/verl/bin/python -m opd.episodes {EPISODES} {shard_dir} --shard {i}/8 > {run}/episodes.json
        [ -s {run}/episodes.json ] || {{ echo "shard {i}: every episode is recorded"; exit 0; }}
        echo "== shard {i}: $(grep -o '"trial_id"' {run}/episodes.json | wc -l) episodes"
        get() {{ {ENVS}/envs/verl/bin/hf download {repo} --revision {revision} ${{exclude:+--exclude "$exclude"}} --local-dir /tmp/{name} > /dev/null; }}
        exclude='{exclude}'
        get || {{ sleep 60; get; }}
        GPU=generic BENCH=libero_pro LIBERO_SERVERS=16 EPISODES={run}/episodes.json MODEL_FILE=configs/models/qwen3_5_9b.sh \\
          MODEL=/tmp/{name} RUN={run} bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=3
        """)
    finally:
        stop.set()
        save()


@app.local_entrypoint()
def main(shards: str = "4,5,6,7", name: str = "sft-9b"):
    """Uploads O2's records of these shards (so they are not rerun), then runs the shards, one H100 each."""
    ids = [int(i) for i in shards.split(",")]
    o2_set = O2_RUNS / SETS / name
    with volume.batch_upload(force=True) as batch:
        for i in ids:
            for dump in (o2_set / f"shard-{i}-of-8").glob("attempt-*/val_dumps/*.jsonl"):
                batch.put_file(dump, f"/{SETS}/{name}/{dump.relative_to(o2_set)}")
    print(f"shards {ids}: O2's records uploaded; running")
    for i, result in zip(ids, shard.map(ids, kwargs={"name": name}, return_exceptions=True)):
        print(f"shard {i}: {'failed: ' + repr(result) if isinstance(result, Exception) else 'done'}")
