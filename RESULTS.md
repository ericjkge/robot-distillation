# Results

Success rates (%) ± one standard error, from `opd.report summary` with `missing` = 0 against each episode file.

## Accuracy: LIBERO (`libero_every5.json`, 400 episodes)

| Model | Spatial | Object | Goal | LIBERO-10 | Overall |
|---|---|---|---|---|---|
| Teacher, xhigh effort | 86.00 | 96.00 | 59.00 | 51.00 | 73.00 ± 2.22 |
| Teacher, low effort | 28.00 | 32.00 | 16.00 | 5.00 | 20.25 ± 2.01 |
| 9B-SFT | 72.00 | 76.00 | 41.00 | 25.00 | 53.50 ± 2.49 |
| 9B-SFT-OPD | 79.00 | 87.00 | 46.00 | 23.00 | 58.75 ± 2.46 |
| 9B-SFT-compressed | 70.00 | 82.00 | 44.00 | 33.00 | 57.25 ± 2.47 |

## Perturbation: LIBERO-Pro (`libero_pro_every20.json`, 480 episodes)

| Model | Spatial | Object | Goal | LIBERO-10 | Overall |
|---|---|---|---|---|---|
| Teacher, xhigh effort | 75.00 | 85.83 | 46.67 | 39.17 | 61.67 ± 2.22 |
| 9B-SFT | 59.17 | 65.00 | 40.00 | 15.00 | 44.79 ± 2.27 |
| 9B-SFT-OPD (partial: shards 0–4, 300 of 480) | 69.33 | 80.00 | 42.67 | 12.00 | 51.00 ± 2.89 |

The shards split every suite evenly, so the partial row is an unbiased estimate (75 episodes per suite). 9B-SFT by perturbation: language 53.33, object 45.83, swap 40.00, task 40.00.

## Setup

- **Teacher:** `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only`. Its rows are the PEAR authors' per-episode results on these exact episodes (mit-han-lab/pear#27; low effort is their run 1).
- **9B-SFT:** `eddykang06/qwen3.5-9b-pear-libero-sft` @ `82a14d6a`.
- **9B-SFT-OPD:** `eddykang06/qwen3.5-9b-pear-libero-opd` @ `1c4f73cd` (`step-100`).
- **9B-SFT-compressed:** `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` @ `ded568c4`.
- **Code:** LIBERO at `afc54e3`, LIBERO-Pro at `4638640`. Students at xhigh effort, `GPU=generic`.
- **LIBERO-Plus:** dropped for the students.
