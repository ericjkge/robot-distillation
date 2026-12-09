# On-Policy Distillation for Robot-Use Agents

Project page: <https://eddykang06.github.io/robot-distillation/>

## Motivation

[PEAR](https://arxiv.org/abs/2611.18562) trains a 27B reasoning model to control robots, with reinforcement learning
in simulation alone. The model reasons in a chain of thought before every action. At its highest reasoning effort it
solves 74.4% of LIBERO, but each round of thought adds latency on a real robot. Lowering the effort shortens the thought
but costs most of the success: 21.9% at low effort.

This project asks whether a smaller student, trained to imitate the teacher on the states the student itself reaches,
can keep the teacher's success at a fraction of its time per episode. Training on the student's own states (on-policy
distillation) avoids the compounding errors of imitating teacher trajectories alone.

- **Teacher:** [Qwen3.8-27B-PEAR-LIBERO_only](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only)
- **Students:** [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). They share the teacher's tokenizer and use
  its chat template, which sets the reasoning effort in the system prompt, so a student's prompts match the teacher's
  token for token.
- **Teacher rollouts:** [eddykang06/qwen3.8-27b-pear-libero-rollouts](https://huggingface.co/datasets/eddykang06/qwen3.8-27b-pear-libero-rollouts),
  the teacher's episodes at xhigh effort, used for SFT
- **Models:** the [robot-distillation collection](https://huggingface.co/collections/eddykang06/robot-distillation-6b072adc11798b1c0c17c36c):
  the rollouts and each trained student (`qwen3.5-<9b|4b>-pear-libero-<sft|opd|...>`)
- **Benchmarks:** LIBERO (2,000 episodes: 4 suites × 10 tasks × 50 initial states), LIBERO-Pro and LIBERO-Plus

## Pipeline

| Step | | Script |
| --- | --- | --- |
| 1. Teacher data | Run the teacher on LIBERO's four suites. Keep each successful episode's full multi-round context: images, reasoning and actions. | `scripts/collect.sh` |
| 2. SFT | Fine-tune each student on the teacher's episodes, up to 25 per task (`src/opd/select_episodes.py`), with the loss on every generated token, in the same context format as at inference. | `scripts/sft.sh` |
| 3. On-policy distillation | Starting from the SFT checkpoint, at each step the student runs 32 LIBERO episodes, the teacher scores every student token, and the student takes one policy-gradient step on the per-token reverse KL. There is no task reward. | `scripts/distill.sh` |
| 4. Evaluation | Accuracy on LIBERO; generalization on LIBERO-Pro and LIBERO-Plus; speed on LIBERO, one episode at a time on a fixed GPU. Each on a fixed subset, the same for every model. | `scripts/eval.sh` |

The project is built on [PEAR](https://github.com/mit-han-lab/pear), which provides the LIBERO environments, the
prompt format, the rollout and the trainer. Distillation uses the on-policy distillation of the
[verl](https://github.com/volcengine/verl) version that PEAR pins.

## Layout

```
configs/
  models/       one file per model: its Hub repository and pinned revision
  hardware/     GPU profiles beyond PEAR's own H100 and GB300 recipes
  step/         each step's settings, an overlay on the PEAR or verl config it runs on
  episodes/     the evaluations' fixed episode sets
patches/verl/   changes to verl applied on top of PEAR's own (scripts/verl.sh; setup applies them)
scripts/        setup, one script per step, and the Ray launcher (run.sh, ray_node.sh)
src/opd/        entry points, teacher-episode collection, the SFT dataset and the evaluation report
third_party/    PEAR, pinned as a submodule
```

## Setup

```bash
git clone --recursive https://github.com/ericjkge/robot-distillation.git && cd robot-distillation
export WORK_DIR=/shared/path       # a directory every machine sees: environments, models and runs
bash scripts/setup.sh              # PEAR's environments (verl, LIBERO, LIBERO-Pro, LIBERO-Plus) and the three models
```

Setup compiles flash-attn for the GPU it runs on. If your cluster mixes GPU types, set `CUDA_ARCH=8.0`: those kernels
run on every 8.x GPU (A100, A6000, A40, L40S), while a build for an L40S (8.9) fails on the others. H100s (9.0) need a
build of their own.

## Running

Steps take their settings from environment variables. Extra arguments are Hydra overrides. The Ray steps (`collect`,
`distill` and `eval`) start through `scripts/run.sh`:

- **One machine:** `bash scripts/run.sh <step>`.
- **Slurm:** `sbatch [resources] scripts/run.sh <step>`. With several machines, `ROLES` gives each one a role, in node
  order: `trainer`, `rollout` or `teacher`.
- **An existing Ray cluster:** run `scripts/ray_node.sh <role> [head address]` on every machine, set `RAY_ADDRESS` and
  `ROLLOUT_NNODES`, `TRAINER_NNODES` and `TEACHER_NNODES`, then run the step. `scripts/ray_job.sh` builds such a
  cluster from one-machine jobs. If NCCL fails over RoCE, set `NCCL_IB_DISABLE=1`.

PEAR's data queue uses 32 one-CPU storage units. On a smaller machine, lower them with
`transfer_queue.backend.SimpleStorage.num_data_storage_units=<n>`, leaving 2 CPUs per rollout GPU, 1 per LIBERO
simulator and 1 for the queue's controller.

```bash
M=$WORK_DIR/models R=$WORK_DIR/runs

# 1. teacher episodes (xhigh effort)
MODEL=$M/Qwen3.8-27B-PEAR-LIBERO_only RUN=$R/teacher bash scripts/run.sh scripts/collect.sh

# 2. SFT on up to 25 teacher episodes per task
python -m opd.select_episodes --per-task 25 --out $R/sft-set $R/teacher [<Hub dataset download>]
MODEL=$M/Qwen3.5-9B EPISODES_DIR=$R/sft-set RUN=$R/sft-9b bash scripts/sft.sh

# 3. on-policy distillation from the SFT checkpoint (one 8-GPU machine; resumes from the latest update)
TRAINER_GPUS=4 ROLLOUT_GPUS=2 TEACHER_GPUS=2 MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<SFT checkpoint> \
  TEACHER=$M/Qwen3.8-27B-PEAR-LIBERO_only RUN=$R/opd-9b STEPS=<updates> bash scripts/run.sh scripts/distill.sh

# 4. evaluation: one run directory per model and benchmark
MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<model> RUN=$R/libero-9b bash scripts/run.sh scripts/eval.sh
```

Our SFT checkpoints are on the Hub: `hf download eddykang06/qwen3.5-9b-pear-libero-sft --local-dir <dir>`.

## Evaluation

Every evaluation uses PEAR's protocol: one rollout per episode, xhigh effort, a 256k-token budget and temperature 1. It
runs on a fixed subset of episodes, the same for every model. The simulators are seeded, so every model sees the same
episodes.

| Evaluation | Settings | Episodes | Score |
| --- | --- | --- | --- |
| Accuracy | `BENCH=libero` (default) | 400 of 2,000: every task at initial states 0, 5, ..., 45 | `success_rate` |
| Generalization | `BENCH=libero_pro` | 480 of 10,000: every task at initial states 0, 20, 40 under the `lan`, `object`, `swap` and `task` perturbations | `success_rate` |
| Generalization | `BENCH=libero_plus` | 503 of 10,030: a seeded random 1/20 of each suite × category block | `full_suite_rate` |
| Speed | `SPEED=1` | 80 of 2,000: every task at initial states 0 and 25 | `opd.report speed` |

- **LIBERO-Plus:** blocks differ in size, so `full_suite_rate` weights each block's success rate by its size. That gives
  an unbiased estimate of the full suite's score, good to about ±4.4 points (95%). Report it as one overall number.
- **Speed:** each run measures tokens, time and decode speed per episode, plus rounds, the per-round time split
  (prefill, decode, simulator), end reasons and success. Every speed run uses the same setup:
  - H200 141 GB on one of Cannon's `seas_gpu` machines (4 H200s, 64 AMD EPYC cores), whole: the teacher on 2 GPUs
    (2 replicas), a student on 1 (4 replicas). `scripts/cannon/speed.sbatch` runs them all
    (`scripts/cannon/settings/speed-h200.env`).
  - One episode at a time per replica, prefix caching on and no speculative decoding.
  - `GPU=generic` for every run: PEAR's Hopper kernels serve only 4-GPU tensor parallelism.
  - The report refuses to compare runs timed on a different GPU, profile or CPU (`speed.json`). Cannon's `gpu_h200`
    machines are Intel, so use `seas_gpu` only.
  - The times are H200 times, not comparable with PEAR's or any H100 numbers; compare models only with each other.
- **Options:**
  - `+data.apply_chat_template_kwargs.reasoning_effort=low` sets another effort.
  - `EPISODES=<file>` runs another episode set, such as PEAR's full one.
  - `python -m opd.episodes <episode file> <run dir> --shard i/n` splits a set across resumable jobs.
  - `SESSIONS_PER_REPLICA` sets how many episodes run at once per replica in accuracy runs (8 fits the 9B on 48 GB).

Records go to `$RUN/val_dumps/eval_<step>.jsonl`. Report a score only when `missing` is 0:

```bash
python -m opd.report summary $R/libero-9b --episodes configs/episodes/libero_every5.json --tokenizer $M/Qwen3.5-9B \
  [--vs $R/libero-sft-9b]
python -m opd.report speed $R/speed-9b --episodes configs/episodes/libero_speed80.json --tokenizer $M/Qwen3.5-9B \
  [--vs $R/speed-teacher-xhigh]
python -m opd.report plot $R/plots $R/libero-9b $R/libero-sft-9b   # needs matplotlib
```

**General capability.** `scripts/eval_general.sh` runs PEAR's nine EvalScope benchmarks unchanged. Install them once
with `bash third_party/pear/scripts/install.sh evalscope`, then:

```bash
MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<model> NAME=<served name> RUN=$R/general-9b \
  bash scripts/eval_general.sh serve                     # on every GPU machine
bash scripts/eval_general.sh run <host>:8000,<host>:8001  # on one of them
```

**Hardware.** `GPU=h100` and `GPU=gb300` use PEAR's tuned recipes. The default, `GPU=generic`, runs on any CUDA GPU
and fits the distillation teacher on two 48 GB GPUs. To add a profile, put a file in `configs/hardware/`.

## Tests

The tests run on CPU: each step's command and config, the SFT data and the chat template.

```bash
pip install -r requirements.txt
pytest                # -m "not network" skips the tests that fetch pinned files from the Hugging Face Hub
```

## Acknowledgments

Built on [PEAR](https://github.com/mit-han-lab/pear), [verl](https://github.com/volcengine/verl),
[vLLM](https://github.com/vllm-project/vllm) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
