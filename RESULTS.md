# Results

On matched episodes, the 9B student gains **5.25 percentage points on LIBERO** and **3.75 points on LIBERO-Pro**
after on-policy distillation (OPD) from the supervised fine-tuning (SFT) checkpoint.

The first two tables report success rates (%) ± one standard error from `opd.report summary`, with all episodes completed.

## Accuracy: LIBERO ([episode set](configs/episodes/libero_every5.json), 400 episodes)

| Model | Spatial | Object | Goal | LIBERO-10 | Overall |
|---|---|---|---|---|---|
| Teacher, xhigh effort | 86.00 | 96.00 | 59.00 | 51.00 | 73.00 ± 2.22 |
| Teacher, low effort | 28.00 | 32.00 | 16.00 | 5.00 | 20.25 ± 2.01 |
| 9B-SFT | 72.00 | 76.00 | 41.00 | 25.00 | 53.50 ± 2.49 |
| 9B-SFT-OPD | 79.00 | 87.00 | 46.00 | 23.00 | 58.75 ± 2.46 |
| 9B-SFT-compressed | 70.00 | 82.00 | 44.00 | 33.00 | 57.25 ± 2.47 |

Of the 400 LIBERO accuracy episodes, 320 use initial states in the [OPD training pool](scripts/cannon/settings/opd-9b-a100.env).
This overlap limits what the paired comparison can say about performance on unseen initial states.

## Perturbation: LIBERO-Pro ([episode set](configs/episodes/libero_pro_every20.json), 480 episodes)

| Model | Spatial | Object | Goal | LIBERO-10 | Overall |
|---|---|---|---|---|---|
| Teacher, xhigh effort | 75.00 | 85.83 | 46.67 | 39.17 | 61.67 ± 2.22 |
| 9B-SFT | 59.17 | 65.00 | 40.00 | 15.00 | 44.79 ± 2.27 |
| 9B-SFT-OPD | 68.33 | 77.50 | 35.00 | 13.33 | 48.54 ± 2.28 |

By perturbation (language / object / swap / task): 9B-SFT 53.33 / 45.83 / 40.00 / 40.00; 9B-SFT-OPD 60.83 / 48.33 / 44.17 / 40.83.

## Thinking cap on LIBERO (400 episodes)

A 16,384-token cap on reasoning per turn changes inference for the same step-100 OPD checkpoint. These are
descriptive results from the final project report on the [standard accuracy set](configs/episodes/libero_every5.json).

| Model | Successes | Success rate | Episodes that reached the token budget |
| --- | ---: | ---: | ---: |
| 9B-SFT-OPD | 235/400 | 58.75% | 163/400 |
| 9B-SFT-OPD with thinking cap | 246/400 | 61.50% | 133/400 |

## LIBERO latency on H200 (80 episodes)

Wall-clock time per episode from the final project report on the separate [80-episode timing set](configs/episodes/libero_speed80.json).
Each run used NVIDIA H200 GPUs, one episode at a time per inference replica, with prefix caching enabled and
speculative decoding disabled. See the [timing settings](scripts/cannon/settings/speed-h200.env) and the
[thinking-cap variant](scripts/cannon/settings/speed-h200-think16k.env).

| Model | Mean time, all episodes (min) | Mean time, successful episodes (s) | Episodes that reached the token budget |
| --- | ---: | ---: | ---: |
| Teacher, xhigh effort | 10.6 | 194 | 9/80 |
| 9B-SFT | 10.9 | 152 | 21/80 |
| 9B-SFT-compressed | 12.2 | 124 | 27/80 |
| 9B-SFT-OPD | 12.6 | 132 | 30/80 |
| 9B-SFT-OPD with thinking cap | 9.9 | 127 | 23/80 |

With the cap, OPD's mean time fell from 12.6 to 9.9 minutes per episode, compared with 10.6 minutes for the teacher.

## Setup

- **Teacher:** `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only`. Its rows are the PEAR authors' per-episode results on these exact episodes ([mit-han-lab/pear#27](https://github.com/mit-han-lab/pear/issues/27); low effort is their run 1).
- **9B-SFT:** `eddykang06/qwen3.5-9b-pear-libero-sft` @ `82a14d6a`.
- **9B-SFT-OPD:** `eddykang06/qwen3.5-9b-pear-libero-opd` @ `1c4f73cd` (`step-100`).
- **9B-SFT-compressed:** `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` @ `ded568c4`.
- **Code:** LIBERO at `afc54e3`, LIBERO-Pro at `4638640`. Students at xhigh effort, `GPU=generic`.
