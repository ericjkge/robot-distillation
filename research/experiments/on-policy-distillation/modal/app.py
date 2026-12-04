"""SFT accuracy on Modal: main's scripts/eval.sh, PEAR's LIBERO protocol on every fifth initial state (400 episodes,
configs/episodes/libero_every5.json), in the same 8 shards as O2's eval/run.sh, one H100 per shard with PEAR's own 32
episodes at once. Each shard starts from the records O2 already has (uploaded from runs/accuracy-afc54e3), so only the
rest runs; a rerun resumes. Every Function sets max_containers and a timeout (the course's rule). In the team's
environment, e.g. -e Noise-Robust-Flow-Maps:
    modal run -e <env> modal/app.py::check                     # CPU only: builds the image once, then checks it
    modal run -e <env> modal/app.py::gpu_check                 # an L4 for a minute: the driver runs this torch
    modal run -e <env> modal/app.py --shards 0 --episodes 2    # pilot: 2 episodes of shard 0 on one H100 (its cost)
    modal run -e <env> modal/app.py --shards 0,4,5,6,7         # whole shards, one H100 each (at most 4 at once)
    modal volume get -e <env> opd-eval runs/accuracy-afc54e3 <O2 runs dir>   # the records, for O2 to merge
PEAR's environments are built into the image (CPU, CUDA extensions for the H100): its installer cannot work on a Volume,
and the image is cached. The volume holds only the records. Before the first H100 run, post on Ed what runs and what the
pilot cost (the course's rule)."""

import shutil
import subprocess
import threading
from pathlib import Path

import modal

ENVS = "/opt/work"  # PEAR's environments and the teacher's chat template, in the image (WORK_DIR)
RECORDS = "/records"  # the volume
CODE = "/root/robot-distillation"
COMMIT = "afc54e3"  # main: the every-fifth evaluation (PR #12)
SET = f"runs/accuracy-{COMMIT}/libero/sft-9b"  # in the volume, as on O2
O2_RUNS = Path("/n/scratch/users/e/edk005/vla/on-policy-distillation")
# the evaluated models: Hub repo, the model's files in it (the OPD repo also holds the Cannon handoff), revision, model
# file, GPU, and the run's variables and overrides. The teacher as O2's eval/accuracy-teacher.sbatch runs it, but on one
# H200 (TP 1: its 54 GB of weights and the KV cache fit), which changes no key of the protocol.
STUDENT = ("configs/models/qwen3_5_9b.sh", "H100", "", "")
TEACHER = ("mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only", "*", "63e96d966ad0af83f4eb63b79b94cadb06289bea",
           "configs/models/teacher.sh", "H200", "TP=1")
MODELS = {
    "sft-9b": ("eddykang06/qwen3.5-9b-pear-libero-sft", "*", "main", *STUDENT),
    "opd-9b-cannon-step30": ("eddykang06/qwen3.5-9b-pear-libero-opd", "step30/*", "main", *STUDENT),
    "teacher-low": (*TEACHER, "+data.apply_chat_template_kwargs.reasoning_effort=low"),
    "teacher-xhigh": (*TEACHER, ""),  # xhigh is the template's default, as in the SFT evaluation
}
CPUS = 24  # Ray's 2 for the replica, 16 simulators for 32 episodes at once, the data queue's 3 and its controller
# Modal sets no USER, which PEAR's LIBERO server reads; NUM_CPUS is the reservation (nproc counts the host's)
ENV = {"WORK_DIR": ENVS, "USER": "root", "MPLBACKEND": "Agg", "NUM_CPUS": str(CPUS)}


def sh(command: str) -> None:
    """Runs a bash command in the code directory, its output streamed to the Modal logs."""
    subprocess.run(["bash", "-c", f"set -euo pipefail; cd {CODE}; {command}"], check=True)


def build():
    """PEAR's environments for LIBERO (LIBERO's install runs a simulator) and the teacher's chat template, which the
    student's model file reads."""
    sh(f"""
    CUDA_ARCH=9.0 MAX_JOBS=16 BENCHES=libero MODEL_FILES=" " bash scripts/setup.sh
    {ENVS}/envs/verl/bin/hf download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \\
      --local-dir {ENVS}/models/Qwen3.8-27B-PEAR-LIBERO_only > /dev/null
    """)


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "wget", "bzip2", "ca-certificates", "build-essential", "numactl", "libegl1", "libgl1",
                 "libglib2.0-0", "libsm6", "libxext6", "libxrender1")  # the last four: LIBERO's OpenCV
    .env(ENV)
    # the code at COMMIT with PEAR and its patched verl, as O2 runs it (code/afc54e3, from main)
    .add_local_dir(f"/n/scratch/users/e/edk005/vla/on-policy-distillation/code/{COMMIT}", CODE, copy=True)
    .run_commands(  # the copy drops symlinks (verl has some): git restores them, then the checks
        "git config --global --add safe.directory '*'",
        f"cd {CODE} && git checkout -- . && git -C third_party/pear checkout -- . && "
        "git -C third_party/pear/3rdparty/verl/src checkout -- .",
        f"cd {CODE} && test $(git rev-parse --short=7 HEAD) = {COMMIT} && bash scripts/verl.sh --check",
    )
    .run_function(build, cpu=16, memory=65536, timeout=4 * 3600)
)
volume = modal.Volume.from_name("opd-eval", create_if_missing=True)
app = modal.App("opd-eval", image=image)


@app.function(cpu=8, memory=32768, max_containers=1, timeout=1800, volumes={RECORDS: volume})
def check():
    """Before any GPU: the code and verl checkouts, the environment's imports, one LIBERO simulator step, the chat
    template, the shards' episode files and the volume's records."""
    sh(f"""
    bash scripts/verl.sh --check
    {ENVS}/envs/verl/bin/python -c "import torch, vllm, ray, verl; print('verl env:', torch.__version__, vllm.__version__)"
    LIBERO_PYTHON={ENVS}/envs/libero/bin/python LIBERO_CONFIG_PATH={ENVS}/envs/libero/etc/libero \\
      LIBERO_MESA_DIR={ENVS}/envs/mesa {ENVS}/envs/verl/bin/python -m pear.sim.checker \\
      --tool-config third_party/pear/pear/envs/libero/configs/tool_config.yaml \\
      --env-args '{{"suite": "libero_spatial", "task_id": 0, "trial_id": 0}}' \\
      --action '{{"arm": {{"x": 2.0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}}, "gripper": {{"width": 0}}}}' \\
      --log-dir /tmp/sim_check
    ls -la {ENVS}/models/Qwen3.8-27B-PEAR-LIBERO_only/chat_template.jinja
    for i in 0 1 2 3 4 5 6 7; do
      left=$(PYTHONPATH=src {ENVS}/envs/verl/bin/python -m opd.episodes configs/episodes/libero_every5.json \\
        {RECORDS}/{SET}/shard-$i-of-8 --shard $i/8 | python3 -c "import json,sys; print(len(json.load(sys.stdin)['env']))")
      echo "shard $i: $left of 50 episodes left (records in the volume)"
    done
    """)


@app.function(gpu="L4", cpu=4, memory=16384, max_containers=1, timeout=600)
def gpu_check():
    """On the cheapest GPU (an L4): the driver runs this torch build (CUDA 13.0) and a kernel."""
    sh(f"""
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    {ENVS}/envs/verl/bin/python -c "import torch; x = torch.ones(1024, 1024, device='cuda'); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'ok:', float((x @ x).sum()))"
    """)


@app.function(gpu="H100", cpu=CPUS, memory=163840, max_containers=4, timeout=12 * 3600, volumes={RECORDS: volume})
def shard(i: int, episodes: int = 0, name: str = "sft-9b"):
    """Shard i of 8: the episodes not yet recorded (the first `episodes` of them for a pilot), 32 at once, on local disk;
    its records and log reach the volume every 10 minutes and at the end, so a crash or the timeout loses at most 10."""
    shard_dir = Path(RECORDS) / SET.replace("sft-9b", name) / f"shard-{i}-of-8"
    repo, files, revision, model_file, _, variables, overrides = MODELS[name]
    model = f"/tmp/{name}" + ("/" + files.removesuffix("/*") if files != "*" else "")
    run = Path(f"/tmp/run/shard-{i}-of-8/attempt-modal")
    run.mkdir(parents=True)
    stop = threading.Event()
    out = shard_dir / f"attempt-modal-{modal.current_function_call_id()}"  # read here: the saving thread sees None

    def save():  # the run's records and log into the volume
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
        PYTHONPATH=src {ENVS}/envs/verl/bin/python -m opd.episodes configs/episodes/libero_every5.json {shard_dir} \\
          --shard {i}/8 > {run}/episodes.json
        [ -s {run}/episodes.json ] || {{ echo "shard {i}: every episode is recorded"; exit 0; }}
        if [ {episodes} -gt 0 ]; then
          python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['env']=d['env'][:{episodes}]; json.dump(d,open(sys.argv[1],'w'))" \\
            {run}/episodes.json
        fi
        echo "== shard {i}: $(grep -o '"trial_id"' {run}/episodes.json | wc -l) episodes"
        get() {{ {ENVS}/envs/verl/bin/hf download {repo} --revision {revision} --include '{files}' --local-dir /tmp/{name} > /dev/null; }}
        get || {{ sleep 60; get; }}  # a reset connection failed shard 0 once; the download resumes
        {variables} LIBERO_SERVERS=16 EPISODES={run}/episodes.json MODEL_FILE={model_file} MODEL={model} \\
          RUN={run} bash scripts/run.sh scripts/eval.sh transfer_queue.backend.SimpleStorage.num_data_storage_units=3 {overrides}
        """)
    finally:
        stop.set()
        save()


@app.local_entrypoint()
def main(shards: str, episodes: int = 0, name: str = "sft-9b"):
    """Uploads O2's records of these shards (so they are not rerun), then runs the shards, one H100 each."""
    ids = [int(i) for i in shards.split(",")]
    with volume.batch_upload(force=True) as batch:
        for i in ids:
            o2_set = O2_RUNS / SET.replace("sft-9b", name)
            for dump in (o2_set / f"shard-{i}-of-8").glob("attempt-*/val_dumps/*.jsonl"):
                batch.put_file(dump, f"/{SET.replace('sft-9b', name)}/{dump.relative_to(o2_set)}")
    print(f"shards {ids}: O2's records uploaded; running" + (f" the first {episodes} episodes of each" if episodes else ""))
    run = shard.with_options(gpu=MODELS[name][4])
    for i, result in zip(ids, run.map(ids, kwargs={"episodes": episodes, "name": name}, return_exceptions=True)):
        print(f"shard {i}: {'failed: ' + repr(result) if isinstance(result, Exception) else 'done'}")
