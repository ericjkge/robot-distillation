"""Speed evaluations on Modal: main's scripts/eval.sh SPEED=1 (TP1 for a student), one H100 80GB per container, one
container per GPU profile (GPU=h100: PEAR's Hopper kernels; GPU=generic). The lead's item 11 pilots it on the 9B SFT
model; the full speed evals reuse it with --episodes speed80. In the team's environment:
    modal run -e Noise-Robust-Flow-Maps modal/speed.py --name sft-9b --profiles h100,generic --episodes pilot4
    modal volume get -e Noise-Robust-Flow-Maps opd-speed <name>-<profile> <local dir>
Each run's directory (records, sim/ timings, speed.json, train.log) and its opd.report speed line (report.json) reach
the volume opd-speed under <name>-<profile>/ every 10 minutes and at the end."""

import shutil
import subprocess
import threading
from pathlib import Path

import modal

COMMIT = "82d6c91"  # main: the speed evaluation (scripts/eval.sh SPEED=1, src/opd/speed.py, patch 0047)
CODE = "/root/robot-distillation"
WORK = "/opt/work"  # PEAR's environments and the teacher's chat template (WORK_DIR), in the image
OUT = "/out"  # the volume
MODELS = {  # Hub repo and revision, model file
    "sft-9b": ("eddykang06/qwen3.5-9b-pear-libero-sft", "82a14d6ae1c862c6d3cce48e95b89036c916240e",
               "configs/models/qwen3_5_9b.sh"),
}
EPISODES = {  # pilot4: one episode per suite at initial state 0 (task 0), all in libero_speed80.json
    "pilot4": '{"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite", "env": {"suite": '
              '["libero_goal", "libero_spatial", "libero_object", "libero_10"], "task_id": [0], "trial_id": [0]}}',
    "speed80": None,  # configs/episodes/libero_speed80.json, scripts/eval.sh's default with SPEED=1
}
# fixed per replica (main's README): Ray's 2 for the replica, 2 simulators, the data queue's 2 storage units and its
# controller, the evaluation's driver; 8 left the replica unscheduled (Ray: 8.0/8.0 CPU, 0.0/1.0 GPU)
CPUS = 16
GPU = "H100!"  # the "!" pins an H100: plain "H100" may be served by an H200 (the pilot's first generic run was)
ENV = {"WORK_DIR": WORK, "USER": "root", "MPLBACKEND": "Agg", "NUM_CPUS": str(CPUS)}


def sh(command: str) -> None:
    subprocess.run(["bash", "-c", f"set -euo pipefail; cd {CODE}; {command}"], check=True)


def build():
    """PEAR's environments for LIBERO, built for the H100 (CUDA 9.0, with flash-attn 3), and the teacher's chat
    template, which the student's model file reads."""
    sh(f"""
    CUDA_ARCH=9.0 MAX_JOBS=16 BENCHES=libero MODEL_FILES=" " bash scripts/setup.sh
    {WORK}/envs/verl/bin/hf download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \\
      --local-dir {WORK}/models/Qwen3.8-27B-PEAR-LIBERO_only > /dev/null
    """)


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "wget", "bzip2", "ca-certificates", "build-essential", "numactl", "libegl1", "libgl1",
                 "libglib2.0-0", "libsm6", "libxext6", "libxrender1")  # the last four: LIBERO's OpenCV
    .env(ENV)
    .add_local_dir(f"/n/scratch/users/e/edk005/vla/on-policy-distillation/code/{COMMIT}", CODE, copy=True)
    .run_commands(  # the copy drops symlinks (verl has some): git restores them, then the checks
        "git config --global --add safe.directory '*'",
        f"cd {CODE} && git checkout -- . && git -C third_party/pear checkout -- . && "
        "git -C third_party/pear/3rdparty/verl/src checkout -- .",
        f"cd {CODE} && test $(git rev-parse --short=7 HEAD) = {COMMIT} && bash scripts/verl.sh --check",
    )
    .run_function(build, cpu=16, memory=65536, timeout=4 * 3600)
)
volume = modal.Volume.from_name("opd-speed", create_if_missing=True)
app = modal.App("opd-speed", image=image)


@app.function(gpu=GPU, cpu=CPUS, memory=98304, max_containers=2, timeout=4 * 3600, volumes={OUT: volume})
def speed(name: str, profile: str, episodes: str) -> None:
    """One speed run of model `name` under GPU=`profile`, then its report; the run directory is copied to the volume
    every 10 minutes and at the end."""
    repo, revision, model_file = MODELS[name]
    model, run = f"/tmp/{name}", Path(f"/tmp/run/{name}-{profile}")
    run.mkdir(parents=True)
    episode_file = f"{run}/episodes.json"
    if EPISODES[episodes]:
        Path(episode_file).write_text(EPISODES[episodes])
    else:
        episode_file = f"{CODE}/configs/episodes/libero_speed80.json"
    stop = threading.Event()

    def save():
        shutil.copytree(run, Path(OUT) / run.name, dirs_exist_ok=True)
        volume.commit()

    def save_every_10_min():
        while not stop.wait(600):
            save()

    threading.Thread(target=save_every_10_min, daemon=True).start()
    try:
        sh(f"""
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
        [ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA H100 80GB HBM3" ]  # every run on one GPU type
        get() {{ {WORK}/envs/verl/bin/hf download {repo} --revision {revision} --local-dir {model} > /dev/null; }}
        get || {{ sleep 60; get; }}
        # ROLLOUT_GPUS: PEAR's h100 recipe counts 8 GPUs per machine; a container has 1
        GPU={profile} ROLLOUT_GPUS=1 SPEED=1 LIBERO_SERVERS=2 EPISODES={episode_file} MODEL_FILE={model_file} \\
          MODEL={model} RUN={run} bash scripts/run.sh scripts/eval.sh \\
          transfer_queue.backend.SimpleStorage.num_data_storage_units=2 run_sizes.seqs_per_agent_worker=2
        # seqs_per_agent_worker: PEAR's agent-loop processes are replicas x 2 slots // 8, 0 for one replica of one
        # session (ZeroDivisionError at the first episode); 2 gives one process per session, no protocol key
        PYTHONPATH=src {WORK}/envs/verl/bin/python -m opd.report speed {run} --episodes {episode_file} \\
          --tokenizer {model} | tee {run}/report.json
        """)
    finally:
        stop.set()
        save()


@app.local_entrypoint()
def main(name: str = "sft-9b", profiles: str = "h100,generic", episodes: str = "pilot4"):
    jobs = profiles.split(",")
    for profile, result in zip(jobs, speed.starmap([(name, p, episodes) for p in jobs], return_exceptions=True)):
        print(f"{name} {profile}: {'failed: ' + repr(result) if isinstance(result, Exception) else 'done'}")
