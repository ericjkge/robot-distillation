---
status: running
result: SFT 9B 53.5% (214/400, LIBERO every-fifth, PEAR protocol, xhigh) vs base 9B 0.1% (2,000); teacher on the same 400 running
---

# on-policy-distillation

**Claim.** On-policy distillation from the SFT 9B raises LIBERO success above the SFT checkpoint (PEAR's protocol on the every-fifth 400, the human's eval set since Nov 30) at less time per episode than the teacher at xhigh.

**Results.** (`research/runs/on-policy-distillation.jsonl`; teacher rows from the paper are on all 2,000)

| Model | Episodes | Success | spatial / object / goal / libero_10 |
| --- | --- | --- | --- |
| Base Qwen3.5-9B | 2,000 | 0.1% | 0.0 / 0.0 / 0.4 / 0.0 |
| SFT 9B (`eddykang06/qwen3.5-9b-pear-libero-sft`) | 400 | 53.5% ± 2.5 | 72 / 76 / 41 / 25 |
| Teacher xhigh / low, same 400 | running | — | paper (2,000): 74.4% / 21.9% |

**Jobs.** Teacher on the 400, code afc54e3, `eval/accuracy-teacher.sbatch` (gpu_requeue header, `--partition` per job, gpu:2 vram:48G, 36 h or 12 h for low, 11 CPUs, 128G; TP 2, 4 at once): xhigh 61706505–07 running (52/400 at 22:00 Dec 3), 61710239, 61706508 queued; low 61711311–16, 61706886, 61706899 queued. `eval/relay.sh` hands a finished job the next shard, cancelling a queued claimant. xhigh's pace is set by the tasks the teacher rarely solves (goal 0, 3, 5, 9; libero_10 3, 5, 8, 9 in our collection): their episodes take 7–17 min a turn and run toward the 256k budget, 4–6 h each, about 10 per shard; so a shard takes ~15–25 h and xhigh ends ~Dec 5–6, not Dec 5. OPD smoke of main fd115fb on O2 (`smoke/opd-main.sbatch`, gpu_requeue: trainer gpu:4 400G, teacher and rollout gpu:2 160G, 6 h; 2 updates of 8): 61720654, 61720650, 61720651 queued.

**Next.** When the smoke runs: per-update time, memory and NaN-free losses on O2's layout (trainer 4, teacher 2, rollout 2), then OPD from the teammate's checkpoint.

**Needs you.** OPD validates on PEAR's `libero_goal_val.json` = libero_goal tasks 0–9 × initial states 40–49: all 100 are among the 2,000 evaluation episodes and 20 among the 400 (states 40, 45); PEAR also trains on the evaluation's initial states (its issue #11). So OPD checkpoints are picked by a fixed update count, never by validation score; confirm. Email: the Gmail connector is disconnected, so the per-teacher result emails cannot be sent from here.

**Dead ends.** Teacher prefix caching on 2 × 48 GB: a 159k-token prefill never returns (61014031); off on main. Colab A100s for eval shards: setup failures, no records; Modal ran them ($99).
