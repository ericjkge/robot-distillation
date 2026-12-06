# On-Policy Distillation for Robot-Use Agents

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
  episodes/     the evaluations' fixed episode sets; agent_loop_speed.yaml selects the speed run's timed agent loop
patches/verl/   changes to verl applied on top of PEAR's own (scripts/verl.sh; setup applies them)
scripts/        setup, one script per step, and the Ray launcher (run.sh, ray_node.sh)
src/opd/        entry points, teacher-episode collection, the SFT dataset, the evaluation report and the timed loop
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

Each step reads its settings from environment variables and passes extra arguments to Hydra as config overrides. The
Ray steps (`collect`, `distill`, `eval`) start through `scripts/run.sh`:

- **One machine:** `bash scripts/run.sh <step>` starts Ray locally and gives the machine every role.
- **Slurm:** `sbatch [resources] scripts/run.sh <step>` starts Ray over the job's machines. `ROLES` names each machine's
  role, one per machine in node order: `trainer`, `rollout` or `teacher`.
- **An existing Ray cluster:** start `scripts/ray_node.sh <role> [head address]` on every machine, set `RAY_ADDRESS`
  and `ROLLOUT_NNODES`, `TRAINER_NNODES` and `TEACHER_NNODES`, then run the step. On a cluster that allows one machine
  per job, `scripts/ray_job.sh` forms this cluster from separate jobs. Where NCCL cannot connect over RoCE
  (`socketFinalizeAccept ... wrong type`), export `NCCL_IB_DISABLE=1` on every machine to use TCP.

Each run starts its own Ray cluster (a free port, or `PORT`), so runs can share a machine.

**CPUs.** PEAR's data queue waits for 32 one-CPU storage units. On a smaller machine, lower them with
`transfer_queue.backend.SimpleStorage.num_data_storage_units=<n>`, leaving 2 CPUs per rollout GPU, one per LIBERO
simulator (`LIBERO_SERVERS`) and one for the queue's controller. For example, 20 CPUs with 4 rollout GPUs and 8
simulators leave room for 3 units.

```bash
M=$WORK_DIR/models R=$WORK_DIR/runs

# 1. teacher episodes, at xhigh effort
MODEL=$M/Qwen3.8-27B-PEAR-LIBERO_only RUN=$R/teacher bash scripts/run.sh scripts/collect.sh

# 2. SFT on up to 25 teacher episodes per task, from collection runs and/or a download of the Hub dataset
python -m opd.select_episodes --per-task 25 --out $R/sft-set $R/teacher [<Hub dataset download> ...]
MODEL=$M/Qwen3.5-9B EPISODES_DIR=$R/sft-set RUN=$R/sft-9b bash scripts/sft.sh

# 3. on-policy distillation from the SFT checkpoint, e.g. one 8-GPU machine: 4 trainer, 2 rollout, 2 teacher GPUs
TRAINER_GPUS=4 ROLLOUT_GPUS=2 TEACHER_GPUS=2 MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<SFT checkpoint> \
  TEACHER=$M/Qwen3.8-27B-PEAR-LIBERO_only RUN=$R/opd-9b STEPS=<updates> bash scripts/run.sh scripts/distill.sh
# or three machines, one per role
sbatch --nodes=3 --export=ALL,ROLES="trainer rollout teacher",MODEL_FILE=configs/models/qwen3_5_9b.sh,\
MODEL=<SFT checkpoint>,TEACHER=$M/Qwen3.8-27B-PEAR-LIBERO_only,RUN=$R/opd-9b scripts/run.sh scripts/distill.sh

# 4. evaluation (below), one run directory per model and benchmark: BENCH=libero (default), libero_pro or libero_plus
MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<model> RUN=$R/libero-9b bash scripts/run.sh scripts/eval.sh
BENCH=libero_pro MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<model> RUN=$R/libero_pro-9b bash scripts/run.sh scripts/eval.sh
SPEED=1 GPU=<profile> MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<model> RUN=$R/speed-9b bash scripts/run.sh scripts/eval.sh
```

Evaluation runs PEAR's protocol (its recipes `examples/eval/eval_libero.sh`, `eval_libero_pro.sh`,
`eval_libero_plus.sh`: one rollout per episode, xhigh effort, 256k tokens) on a fixed subset of each benchmark, the same
for every model; only the episodes differ from PEAR's. `EPISODES=<file>` runs another set, e.g. PEAR's full one
(`third_party/pear/pear/envs/<bench>/configs/all.json`, LIBERO's `libero_all.json`). The score to report is
`opd.report summary`'s (below), given the run's episode file: it refuses an episode outside the file, and a score
counts only when `missing` is 0 (an unfinished episode is more often a long, failing one). The simulators are seeded
(LIBERO-Plus's scenes and sensor noise per suite, task, trial and step) and their assets pinned, so every model sees
the same episodes; the model's own sampling (temperature 1, as PEAR's) varies between runs, which the SE covers.

| Evaluation | `BENCH` | Episodes (default) | Score |
| --- | --- | --- | --- |
| Accuracy | `libero` | `libero_every5.json`: initial states 0, 5, ..., 45 of every task; 400 of 2,000 | `success_rate` |
| Generalization | `libero_pro` | `libero_pro_every20.json`: initial states 0, 20, 40 under `lan`, `object`, `swap`, `task` (Table 3; `none` is LIBERO's own tasks); 480 of 10,000 | `success_rate` |
| Generalization | `libero_plus` | `libero_plus_every20.json`: a seeded random twentieth of each of the 28 blocks (suite x category); 503 of 10,030 | `full_suite_rate` |
| Speed | `libero`, `SPEED=1` | `libero_speed80.json`: every task at initial states 0 and 25; 80 of 2,000, inside the 400 | `opd.report speed` |

- **LIBERO-Pro:** its initial states show no order structure, so every twentieth is an unbiased choice; 3 per task and
  perturbation, so the plain mean is the full set's without weighting. Adding states 10 and 30 gives 800, if needed.
- **LIBERO-Plus:** its variants are ordered by how they were generated (noise in cycles of 10 severities), so each block
  is a simple random sample: round(N/20) of its N episodes, seeded by `"<suite>/<category>"`, 12 to 22 per block.
  `full_suite_rate` weights the blocks' success rates by their sizes, an unbiased estimate of the full suite's (PEAR's
  plain mean over the 503, `success_rate`, may differ from it by up to 0.74 points), about ±4.4 points (95%) at 50%: a
  bulk score, not per block or category. PEAR's `bad_tasks.json` (437 flagged variants) is unused by its code, so they
  stay in, as in its 10,030.
- **Speed:** one run per model and effort measures, on the same 80 episodes, tokens per episode, time per episode and
  decode speed, with rounds per episode, reasoning and answer tokens per round, each round's time split (queue,
  prefill, decode, simulator), end reasons and success; mean, median and 90th percentile per episode. Fixed for every
  run, so that the runs compare:
  - H100 80 GB, the teacher on 2 GPUs (TP2) and each student on 1 (`SPEED_TP` in its model file): each model on the
    fewest GPUs that hold its weights and a full 260k-token session.
  - One episode at a time per replica (`SESSIONS_PER_REPLICA=1`), vLLM's prefix cache on (a session's next round
    prefills only its new tokens, as PEAR serves a robot), no LMCache, no speculative decoding, BF16; the protocol
    otherwise the accuracy run's, key for key (`tests/test_eval_protocol.py`).
  - Exclusive nodes and a fixed number of CPUs per replica (the simulator runs on them): the submission's to set.
  - The GPU profile (`GPU=`: PEAR's H100 kernels or `generic`, vLLM's own) is chosen by whoever runs the speed
    evaluation, once, and must be the same for every speed run: `speed.json` records it with the GPU's name, and `opd.report speed --vs` refuses runs
    timed on another.

  Each round's times are vLLM's engine timestamps for the request (patch 0047), from its arrival; server start,
  model load and graph capture are outside every episode. PEAR reports no time per episode: its decode speeds (747
  tokens/s on one GB300) are of NVFP4 weights with a DFlash2 drafter, one session on one device, and its seconds per
  round are those speeds over its thinking tokens per round. This protocol is ours.
- **Resources:** a run may fit `SESSIONS_PER_REPLICA` (episodes at once per replica; 8 keeps the 9B's contexts in a
  48 GB GPU) and the storage units to its machines; `tests/test_eval_protocol.py` checks that these change no key of
  the protocol. The time per episode of such runs depends on their machines and concurrency, so it is not a speed
  measurement.

Our SFT checkpoints are on the Hub (`hf download eddykang06/qwen3.5-9b-pear-libero-sft --local-dir <dir>`).
Distillation checkpoints every update and resumes from the latest when restarted with the same `RUN`. Keep the
default `GPU=generic` for it: it fits the teacher on two GPUs of 48 GB or more.

Evaluation writes per-episode records to `$RUN/val_dumps/eval_<step>.jsonl` and success rates to
`eval_<step>_summary.json`, with 256,000 response tokens per episode as in PEAR's evaluation (training uses 160,000).
`tests/test_eval_protocol.py` checks that, on the same episodes, it composes the config of PEAR's own recipe (`examples/eval/eval_libero.sh`, `eval_libero_pro.sh`, `eval_libero_plus.sh`) key for key, apart from the hardware profile's kernels and caches, and that the defaults are the intended subsets: LIBERO's every-fifth 400 of the paper's 2,000, LIBERO-Pro's every-twentieth 480, LIBERO-Plus's random twentieth 503 (rebuilt from PEAR's `all.json` by its rule), the speed run's 80, read alike by PEAR's dataset; and that a speed run differs from the accuracy run only in its timing setup.

- **Other reasoning effort:** add `+data.apply_chat_template_kwargs.reasoning_effort=low`.
- **Large sets:** split across resumable jobs with `python -m opd.episodes <episode file> <run dir> --shard i/n`.
- **Comparing models** (success rate ± SE, tokens per episode; one run directory per model and benchmark):

```bash
python -m opd.report summary $R/libero-9b --episodes configs/episodes/libero_every5.json --tokenizer $M/Qwen3.5-9B \
  [--vs $R/libero-sft-9b]
python -m opd.report plot $R/plots $R/libero-9b $R/libero-sft-9b   # needs matplotlib
python -m opd.report speed $R/speed-9b --episodes configs/episodes/libero_speed80.json --tokenizer $M/Qwen3.5-9B \
  [--vs $R/speed-teacher-xhigh]
```

**Bonus: general capability.** `scripts/eval_general.sh` runs PEAR's general-capability evaluation unchanged (nine
EvalScope benchmarks: math, science, coding, instruction following, vision), so a student's retention of general
skills compares with PEAR's numbers; `tests/test_eval_general.py` checks that it starts exactly what PEAR's recipe
starts. Install its environment and datasets once (`bash third_party/pear/scripts/install.sh evalscope`), then:

```bash
MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL=<model> NAME=<served name> RUN=$R/general-9b \
  bash scripts/eval_general.sh serve                     # on every GPU machine, left running
bash scripts/eval_general.sh run <host>:8000,<host>:8001  # on one of them, with the same variables
```

**Hardware.** `GPU=h100` or `GPU=gb300` uses PEAR's tuned recipes. The default, `GPU=generic`, runs on any CUDA GPU
without PEAR's custom kernels and fits the distillation teacher on two 48 GB GPUs. Add a profile as a file in
`configs/hardware/`.

## Tests

The tests run on CPU: each step's command and config, the SFT data and the chat template.

```bash
pip install -r requirements.txt
pytest                # -m "not network" skips the tests that fetch pinned files from the Hugging Face Hub
```

## Acknowledgments

Built on [PEAR](https://github.com/mit-han-lab/pear), [verl](https://github.com/volcengine/verl),
[vLLM](https://github.com/vllm-project/vllm) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
