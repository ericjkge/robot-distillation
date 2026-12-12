"""Thinking-cap demo episodes for the project page (the lead's item 22; not a result): SFT-OPD step-100 with
THINK_CAP=16384 (main 600fb05's scripts/eval.sh), GPU=generic, one H100, on 4 LIBERO episodes where uncapped OPD ended
at the 256k budget. In the environment `test`, app `test`:
    modal run -e test modal/demo.py
    modal volume get -e test opd-demo opd-9b-sft-step100-think16k <dir>   # records, train.log and sim/ (actions, turns)
The run directory reaches the volume every 10 minutes and at the end."""

import shutil
import subprocess
import threading
from pathlib import Path

import modal

COMMIT = "600fb05"  # main: THINK_CAP in scripts/eval.sh (src/opd/think_cap.py, configs/agent_loop_capped.yaml)
CODE = "/root/robot-distillation"
WORK = "/opt/work"
OUT = "/out"
NAME = "opd-9b-sft-step100-think16k"
REPO, REVISION = "eddykang06/qwen3.5-9b-pear-libero-opd", "1c4f73cd69d7eb69bb4564349cd0a93ada10217f"
EPISODES = ('{"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite", "env": ['
            '{"suite": ["libero_object"], "task_id": [1], "trial_id": [30]}, '
            '{"suite": ["libero_object"], "task_id": [2], "trial_id": [20]}, '
            '{"suite": ["libero_spatial"], "task_id": [9], "trial_id": [10]}, '
            '{"suite": ["libero_goal"], "task_id": [0], "trial_id": [0]}]}')
CPUS = 16
ENV = {"WORK_DIR": WORK, "USER": "root", "MPLBACKEND": "Agg", "NUM_CPUS": str(CPUS)}


def sh(command: str) -> None:
    subprocess.run(["bash", "-c", f"set -euo pipefail; cd {CODE}; {command}"], check=True)


def build():
    sh(f"""
    CUDA_ARCH=9.0 MAX_JOBS=16 BENCHES=libero MODEL_FILES=" " bash scripts/setup.sh
    {WORK}/envs/verl/bin/hf download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \\
      --local-dir {WORK}/models/Qwen3.8-27B-PEAR-LIBERO_only > /dev/null
    """)


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "wget", "bzip2", "ca-certificates", "build-essential", "numactl", "libegl1", "libgl1",
                 "libglib2.0-0", "libsm6", "libxext6", "libxrender1")
    .env(ENV)
    .add_local_dir(f"/n/scratch/users/e/edk005/vla/on-policy-distillation/code/{COMMIT}", CODE, copy=True)
    .run_commands(
        "git config --global --add safe.directory '*'",
        f"cd {CODE} && git checkout -- . && git -C third_party/pear checkout -- . && "
        "git -C third_party/pear/3rdparty/verl/src checkout -- .",
        f"cd {CODE} && test $(git rev-parse --short=7 HEAD) = {COMMIT} && bash scripts/verl.sh --check",
    )
    .run_function(build, cpu=16, memory=65536, timeout=4 * 3600)
)
volume = modal.Volume.from_name("opd-demo", create_if_missing=True)
app = modal.App("test", image=image)


@app.function(gpu="H100!", cpu=CPUS, memory=98304, max_containers=1, timeout=12 * 3600, volumes={OUT: volume})
def demo() -> None:
    run = Path(f"/tmp/run/{NAME}")
    run.mkdir(parents=True)
    stop = threading.Event()

    def save():
        shutil.copytree(run, Path(OUT) / NAME, dirs_exist_ok=True)
        volume.commit()

    def save_every_10_min():
        while not stop.wait(600):
            save()

    threading.Thread(target=save_every_10_min, daemon=True).start()
    Path(f"{run}/episodes.json").write_text(EPISODES)
    try:
        sh(f"""
        [ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA H100 80GB HBM3" ]
        get() {{ {WORK}/envs/verl/bin/hf download {REPO} --revision {REVISION} --exclude 'cannon-handoff/*' --local-dir /tmp/opd > /dev/null; }}
        get || {{ sleep 60; get; }}
        GPU=generic THINK_CAP=16384 LIBERO_SERVERS=4 EPISODES={run}/episodes.json MODEL_FILE=configs/models/qwen3_5_9b.sh \\
          MODEL=/tmp/opd RUN={run} bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=2
        """)
    finally:
        stop.set()
        save()


@app.local_entrypoint()
def main():
    demo.remote()
    print("demo: done")
