# On-Policy Distillation for Robot-Use Agents

[Project page](https://eddykang.com/robot-distillation/) ·
[9B OPD checkpoint](https://huggingface.co/eddykang06/qwen3.5-9b-pear-libero-opd/tree/step-100)

[PEAR](https://arxiv.org/abs/2611.18562) trains a 27B reasoning model to control a robot directly. It reasons
before every action, which makes it slow, yet reasoning less sharply reduces its success (74.4% to 21.9% on LIBERO
from xhigh to low effort). We distill it into a 9B student with supervised fine-tuning (SFT) and on-policy
distillation (OPD). With a 16,384-token cap on reasoning per turn, the student keeps 84% of the teacher's success
rate and takes less time per episode than the teacher.

- **Teacher:** [Qwen3.8-27B-PEAR-LIBERO_only](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only).
- **Student:** [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B).
- **Released:** [teacher rollouts](https://huggingface.co/datasets/eddykang06/qwen3.8-27b-pear-libero-rollouts) and
  their [compressed version](https://huggingface.co/datasets/eddykang06/qwen3.8-27b-pear-libero-rollouts-compressed),
  the [SFT](https://huggingface.co/eddykang06/qwen3.5-9b-pear-libero-sft/tree/82a14d6a),
  [compressed SFT](https://huggingface.co/eddykang06/qwen3.5-9b-pear-libero-sft-compressed/tree/11325e2a), and
  [OPD](https://huggingface.co/eddykang06/qwen3.5-9b-pear-libero-opd/tree/step-100) checkpoints, and per-episode
  [accuracy](https://huggingface.co/datasets/eddykang06/robot-distillation-accuracy) and
  [speed](https://huggingface.co/datasets/eddykang06/robot-distillation-speed) results.

## Results

Success rate on [400 LIBERO episodes](configs/episodes/libero_every5.json) and mean time per episode on a separate
[80-episode timing set](configs/episodes/libero_speed80.json) (H200 GPUs).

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
- **9B compressed SFT:** `eddykang06/qwen3.5-9b-pear-libero-sft-compressed` @ `11325e2a`.

Of the 400 LIBERO episodes, 320 use initial states in the OPD training pool, as PEAR itself trains and evaluates on
the same episodes.

</details>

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

## Setup and training

Setup installs PEAR's environments, the simulators, and the models under `WORK_DIR` (a shared filesystem when using
multiple machines), on Linux with NVIDIA GPUs.

```bash
git clone --recurse-submodules https://github.com/ericjkge/robot-distillation.git && cd robot-distillation
export WORK_DIR="$HOME/robot-distillation-work"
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

Every model runs the same fixed episodes: [400 on LIBERO](configs/episodes/libero_every5.json) (`BENCH=libero`),
[480 on LIBERO-Pro](configs/episodes/libero_pro_every20.json) (`BENCH=libero_pro`), and
[80 for time](configs/episodes/libero_speed80.json) (`SPEED=1`). For example, OPD with the thinking cap on LIBERO:

```bash
BENCH=libero THINK_CAP=16384 MODEL_FILE=configs/models/qwen3_5_9b.sh MODEL="$MODEL" RUN="$RUN" \
  bash scripts/run.sh scripts/eval.sh +data.apply_chat_template_kwargs.reasoning_effort=xhigh
PYTHONPATH="$PWD/src" "$WORK_DIR/envs/verl/bin/python" -m opd.report summary "$RUN" \
  --episodes configs/episodes/libero_every5.json --tokenizer "$MODEL"
```

## Acknowledgments

Built on [PEAR](https://github.com/mit-han-lab/pear), [verl](https://github.com/volcengine/verl),
[vLLM](https://github.com/vllm-project/vllm), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
