# On-Policy Distillation for Robot-Use Agents

[Project page](https://eddykang.com/robot-distillation/) ·
[Released 9B OPD checkpoint](https://huggingface.co/eddykang06/qwen3.5-9b-pear-libero-opd/tree/step-100)

We distill [PEAR](https://arxiv.org/abs/2611.18562)'s 27B robot-use agent into a 9B student with supervised
fine-tuning (SFT) and on-policy distillation (OPD). With a 16,384-token cap on reasoning per turn, the student keeps
84% of the teacher's success rate on LIBERO and takes less time per episode than the teacher.

## Results

Success rate on [400 LIBERO episodes](configs/episodes/libero_every5.json) and mean time per episode on a separate
[80-episode timing set](configs/episodes/libero_speed80.json) (H200 GPUs, one episode at a time per inference
replica, prefix caching on, no speculative decoding; [timing settings](scripts/cannon/settings/speed-h200.env)).

| Model | Success (%) | Time, successful episodes (min) | Time, all episodes (min) |
| --- | ---: | ---: | ---: |
| Teacher 27B, xhigh effort | 73.00 | 3.2 | 10.6 |
| Teacher 27B, low effort | 20.25 | 1.9 | 6.6 |
| 9B SFT | 53.50 | 2.5 | 10.9 |
| 9B compressed SFT | 57.25 | 2.1 | 12.2 |
| 9B SFT + OPD | 58.75 | 2.2 | 12.6 |
| 9B SFT + OPD + thinking cap | **61.50** | 2.1 | **9.9** |

Generalization on [480 LIBERO-Pro episodes](configs/episodes/libero_pro_every20.json), four perturbations:

| Model | Language | Object | Swap | Task | Overall (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher 27B, xhigh effort | | | | | 61.67 |
| 9B SFT | 53.33 | 45.83 | 40.00 | 40.00 | 44.79 |
| 9B SFT + OPD | 60.83 | 48.33 | 44.17 | 40.83 | 48.54 |

<details>
<summary>By suite, models, and notes</summary>

LIBERO success (%) by suite:

| Model | Spatial | Object | Goal | LIBERO-10 |
| --- | ---: | ---: | ---: | ---: |
| Teacher 27B, xhigh effort | 86 | 96 | 59 | 51 |
| Teacher 27B, low effort | 28 | 32 | 16 | 5 |
| 9B SFT | 72 | 76 | 41 | 25 |
| 9B compressed SFT | 70 | 82 | 44 | 33 |
| 9B SFT + OPD | 79 | 87 | 46 | 23 |
| 9B SFT + OPD + thinking cap | 81 | 89 | 50 | 26 |

LIBERO-Pro success (%) by suite:

| Model | Spatial | Object | Goal | LIBERO-10 |
| --- | ---: | ---: | ---: | ---: |
| Teacher 27B, xhigh effort | 75.00 | 85.83 | 46.67 | 39.17 |
| 9B SFT | 59.17 | 65.00 | 40.00 | 15.00 |
| 9B SFT + OPD | 68.33 | 77.50 | 35.00 | 13.33 |

Models:

- **Teacher:** `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only`. Its success rates are the PEAR authors' per-episode
  results on these exact episodes ([mit-han-lab/pear#27](https://github.com/mit-han-lab/pear/issues/27); low effort
  is their run 1).
- **9B SFT:** `eddykang06/qwen3.5-9b-pear-libero-sft` @ `82a14d6a`.
- **9B SFT + OPD:** `eddykang06/qwen3.5-9b-pear-libero-opd` @ `1c4f73cd` (`step-100`).
- **9B compressed SFT:** `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` @ `ded568c4`.

Of the 400 LIBERO episodes, 320 use initial states in the OPD training pool, as PEAR itself trains and evaluates on
the same episodes.

</details>

## Quickstart

Evaluate the released step-100 checkpoint on the same 400 LIBERO episodes as the results above. Use a Linux
machine with an NVIDIA CUDA GPU (48 GB or more) and at least 16 CPU cores. Setup installs the simulation and
inference environments and compiles CUDA extensions. The evaluation can take many GPU-hours.

```bash
git clone --recurse-submodules https://github.com/ericjkge/robot-distillation.git
cd robot-distillation
export WORK_DIR="$HOME/robot-distillation-work"

# Install only LIBERO and skip the default model downloads.
BENCHES=libero MODEL_FILES=' ' bash scripts/setup.sh
HF="$WORK_DIR/envs/verl/bin/hf"
MODEL="$WORK_DIR/models/qwen3.5-9b-pear-libero-opd-step-100"
RUN="$WORK_DIR/runs/libero-opd-step-100"

"$HF" download eddykang06/qwen3.5-9b-pear-libero-opd \
  --revision 1c4f73cd69d7eb69bb4564349cd0a93ada10217f \
  --local-dir "$MODEL" --exclude 'cannon-handoff/*'
"$HF" download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja \
  --revision 63e96d966ad0af83f4eb63b79b94cadb06289bea \
  --local-dir "$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only"

BENCH=libero GPU=generic ROLLOUT_GPUS=1 LIBERO_SERVERS=4 SESSIONS_PER_REPLICA=8 \
  MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL="$MODEL" RUN="$RUN" CKPT_STEP=100 \
  bash scripts/run.sh scripts/eval.sh \
  +data.apply_chat_template_kwargs.reasoning_effort=xhigh \
  transfer_queue.backend.SimpleStorage.num_data_storage_units=2

PYTHONPATH="$PWD/src" "$WORK_DIR/envs/verl/bin/python" -m opd.report summary "$RUN" \
  --episodes configs/episodes/libero_every5.json --tokenizer "$MODEL"
```

The teacher's chat template keeps the prompts consistent with training. The report writes `$RUN/episodes.jsonl`
and prints a JSON summary. Check that `missing` is 0 for a complete score.

## Motivation

[PEAR](https://arxiv.org/abs/2611.18562) trains a 27B reasoning model for robot control with reinforcement learning
in simulation. The model reasons before each action, adding latency on a real robot. In PEAR's reported runs,
lowering reasoning effort from xhigh to low drops LIBERO success from 74.4% to 21.9%.

We ask how much task success a smaller student can retain while reducing episode time. On-policy distillation
gives the student supervision on states it reaches during its own rollouts.

- **Teacher:** [Qwen3.8-27B-PEAR-LIBERO_only](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only).
- **Reported evaluations:** [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) students on LIBERO and
  LIBERO-Pro. The full standard LIBERO benchmark has 2,000 episodes across 4 suites, 40 tasks, and 50 initial
  states per task.
- **Additional configurations:** the code also supports [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
  students and LIBERO-Plus evaluation.
- **Released data and models:** the teacher's xhigh [LIBERO rollouts](https://huggingface.co/datasets/eddykang06/qwen3.8-27b-pear-libero-rollouts)
  and the [robot-distillation model collection](https://huggingface.co/collections/eddykang06/robot-distillation-6b072adc11798b1c0c17c36c).

## Pipeline

| Step | | Script |
| --- | --- | --- |
| 1. Teacher data | Run the teacher on LIBERO's four suites. Keep each successful episode's full multi-round context: images, reasoning, and actions. | `scripts/collect.sh` |
| 2. SFT | Fine-tune each student on the teacher's episodes, up to 25 per task (`src/opd/select_episodes.py`), with the loss on every generated token, in the same context format as at inference. | `scripts/sft.sh` |
| 3. On-policy distillation | Starting from the SFT checkpoint, at each step the student runs 32 LIBERO episodes, the teacher scores every student token, and the student takes one policy-gradient step on the per-token reverse KL. There is no task reward. | `scripts/distill.sh` |
| 4. Evaluation | Measure accuracy on LIBERO, generalization on LIBERO-Pro, and latency on LIBERO. Each comparison uses a fixed set of episodes shared across models. | `scripts/eval.sh` |

The project is built on [PEAR](https://github.com/mit-han-lab/pear), which provides the LIBERO environments, the
prompt format, the rollout, and the trainer. Distillation uses the on-policy distillation of the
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
src/opd/        entry points, teacher-episode collection, the SFT dataset, the thinking cap, and the evaluation report
third_party/    PEAR, pinned as a submodule
```

## Training

For training, install the base student and full teacher alongside the environments. Set `WORK_DIR` to a shared
filesystem when using multiple machines.

```bash
BENCHES="libero libero_pro" \
  MODEL_FILES="configs/models/teacher.sh configs/models/qwen3_5_9b.sh" bash scripts/setup.sh
```

The following example uses one 8-GPU machine with enough host memory for SFT's CPU offload. For the settings
used to continue the published OPD run to step 100 on Cannon, see the
[12-A100 run configuration](scripts/cannon/settings/opd-9b-a100.env).

```bash
M="$WORK_DIR/models"
R="$WORK_DIR/runs"
TEACHER="$M/Qwen3.8-27B-PEAR-LIBERO_only"

# 1. Collect teacher episodes at xhigh effort.
MODEL="$TEACHER" RUN="$R/teacher" SESSIONS_PER_REPLICA=8 \
  bash scripts/run.sh scripts/collect.sh
#    Concise episodes: each turn samples twice and keeps the first sample to finish with a usable action (opd.first_k).
FIRST_K=2 MODEL="$TEACHER" RUN="$R/teacher-first2" SESSIONS_PER_REPLICA=8 \
  bash scripts/run.sh scripts/collect.sh

# 2. Fine-tune on up to 25 successful teacher episodes per task.
PYTHONPATH="$PWD/src" "$WORK_DIR/envs/verl/bin/python" -m opd.select_episodes \
  --per-task 25 --out "$R/sft-set" "$R/teacher"
MODEL="$M/Qwen3.5-9B" EPISODES_DIR="$R/sft-set" RUN="$R/sft-9b" bash scripts/sft.sh

# 3. Start OPD from the last SFT export. Reuse RUN to resume an OPD run.
SFT_MODEL="$(find "$R/sft-9b/ckpt" -mindepth 2 -maxdepth 2 -type d -name huggingface | sort -V | tail -n 1)"
test -s "$SFT_MODEL/config.json" && \
  TRAINER_GPUS=4 ROLLOUT_GPUS=2 TEACHER_GPUS=2 SESSIONS_PER_REPLICA=8 \
  MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL="$SFT_MODEL" \
  TEACHER="$TEACHER" RUN="$R/opd-9b" STEPS=100 \
  bash scripts/run.sh scripts/distill.sh
```

You can also use the released [teacher rollouts](https://huggingface.co/datasets/eddykang06/qwen3.8-27b-pear-libero-rollouts)
as input to `opd.select_episodes` or start OPD from the released
[9B SFT checkpoint](https://huggingface.co/eddykang06/qwen3.5-9b-pear-libero-sft/tree/82a14d6a).

## Evaluation

The reported accuracy runs follow PEAR's protocol with one rollout per episode, xhigh reasoning effort, a
256,000-token response budget and temperature 1. The matched episode files fix the task and initial state for each
comparison.

| Evaluation | Settings | Episodes | Score |
| --- | --- | --- | --- |
| LIBERO accuracy | `BENCH=libero` | [400 of 2,000](configs/episodes/libero_every5.json). Every task at initial states 0, 5, …, 45. | `success_rate` |
| LIBERO-Pro robustness | `BENCH=libero_pro` | [480 of 10,000](configs/episodes/libero_pro_every20.json). Every task at initial states 0, 20, and 40 under each of four perturbations. | `success_rate` |
| LIBERO latency | `SPEED=1` | [80 of 2,000](configs/episodes/libero_speed80.json). Every task at initial states 0 and 25. | `opd.report speed` |
| LIBERO-Plus (additional configuration) | `BENCH=libero_plus` | [503 of 10,030](configs/episodes/libero_plus_every20.json). Seeded samples within each suite and category. | `full_suite_rate` |

For LIBERO-Pro, include `libero_pro` in `BENCHES` at setup, use `BENCH=libero_pro` with a separate `RUN`
directory, and pass its episode file to `opd.report summary`. For a paired comparison, add `--vs` followed by
the other model's run directory. Per-episode evaluation records are saved in `$RUN/val_dumps/`.

Set `THINK_CAP=16384` to reproduce the per-turn reasoning cap used for the OPD results. For latency, run one
episode at a time per replica and use the same GPU, CPU, and inference profile across models. The published
measurements used the H200 [timing settings](scripts/cannon/settings/speed-h200.env) and
[cap settings](scripts/cannon/settings/speed-h200-think16k.env).

With the quickstart variables still set, use these commands after the SFT baseline and timing evaluation have
completed. The plot uses each accuracy run's `episodes.jsonl` from `opd.report summary` and requires matplotlib.

```bash
PY="$WORK_DIR/envs/verl/bin/python"
R="$WORK_DIR/runs"
export PYTHONPATH="$PWD/src"

"$PY" -m opd.report summary "$RUN" --episodes configs/episodes/libero_every5.json \
  --tokenizer "$MODEL" --vs "$R/libero-sft-9b"
"$PY" -m opd.report speed "$R/speed-9b" --episodes configs/episodes/libero_speed80.json \
  --tokenizer "$MODEL" --vs "$R/speed-teacher-xhigh"
"$PY" -m opd.report plot "$R/plots" "$RUN" "$R/libero-sft-9b"
```

## Acknowledgments

Built on [PEAR](https://github.com/mit-han-lab/pear), [verl](https://github.com/volcengine/verl),
[vLLM](https://github.com/vllm-project/vllm), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
