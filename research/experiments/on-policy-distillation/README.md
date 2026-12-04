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
| OPD 9B, Cannon step 30 (from SFT) | running | — | |

**Jobs.** Teacher on the 400, code afc54e3, `eval/accuracy-teacher.sbatch` (gpu_requeue header, `--partition` per job, gpu:2 vram:48G, 36 h or 12 h for low, 11 CPUs, 128G; TP 2, 4 at once): xhigh 61706505–07 running (149/400 at 11:18 Dec 4; the relay moved 61706507 from the finished shard 4 to shard 0), 61710239 queued; low: see below. `eval/relay.sh` hands a finished job the next shard, cancelling a queued claimant. xhigh's pace is set by the tasks the teacher rarely solves (goal 0, 3, 5, 9; libero_10 3, 5, 8, 9 in our collection): their episodes take 7–17 min a turn and run toward the 256k budget, 4–6 h each, about 10 per shard; so a shard takes ~15–25 h and xhigh ends ~Dec 5–6, not Dec 5. OPD smoke of main fd115fb on O2 (`smoke/opd-main.sbatch`, gpu_requeue: trainer gpu:4 400G, teacher and rollout gpu:2 160G, 6 h; 2 updates of 8): 61720654, 61720650, 61720651 queued.

**Cannon OPD handoff.** Sophie's PR #1 on `eddykang06/qwen3.5-9b-pear-libero-opd` (`cannon-handoff/`, 269 GB): Eric's Cannon OPD from our SFT, to update 30 (resume state; step 25; step-10 weights; validation at 10, 20; `SHA256SUMS`). `opd/prs.py`, hourly in job 61752558 (each pull cut at 1 h and retried at once: 61744393's download hung at 51 GB) (`opd/prs.sbatch`: medium, 4 days, 4 CPUs, 8G), downloads each new revision of Sophie's open PRs on `eddykang06/*-opd*` to `$RI_SCRATCH/opd-prs/<repo>/pr-<n>`, checks it against its `SHA256SUMS` and merges it if all match (else it stays open); log `$RI_SCRATCH/opd-prs/prs.log`. Newest verified checkpoint: `$RI_SCRATCH/opd-prs/qwen3.5-9b-pear-libero-opd/pr-1/cannon-handoff/run/ckpt/global_step_30` (PR #1 at 49ec7ce verified against its 84 checksums and merged, 02:09 Dec 4). Export to `$RI_SCRATCH/models/opd-9b-cannon-step30` (61756736, `opd/export.sbatch`: short, 4 h, 8 CPUs, 160G; done 02:22: bf16 but the run's fp32 modules, as the evaluation serves SFT's fp32 weights). Its 400-episode evaluation runs exactly as SFT's (`eval/accuracy.sbatch`, code afc54e3, `configs/models/qwen3_5_9b.sh`, 8 at once, 8 shards) under `runs/accuracy-afc54e3/libero/opd-9b-cannon-step30`: 61757198 on shard 0, relaying on (one slot left under the 16-job cap). The xhigh shard-5 job (61706508) was cancelled for the slot; the relay takes the shard.

**Cannon run, as logged** (`cannon-handoff/run`; 6 nodes × 2 A100 80 GB, 4 trainer ranks): trains on LIBERO's 40 tasks × initial states 0–39 (`train.json`), so 8 of the 10 states per task in our 400 were trained on (PEAR's practice) and validation (40–49) was not. Updates 1–29 logged: 1.2–2.1 h each (3,450–7,670 s, one 1,068 s); loss 0.19 → ~0.08–0.13, finite throughout; mean response 37–114k tokens over updates 1–9, 17–60k over 15–29. Validation, libero_goal states 40–49 (100 episodes): 24% at update 10, 40% at 20 (not used to pick a checkpoint). The teacher log-prob floor (−20) was set to apply from the next restart after update 3; which update it started at is not recorded here (`kl-provenance.json`).

**Next.** When the smoke runs: per-update time, memory and NaN-free losses on O2's layout (trainer 4, teacher 2, rollout 2), then OPD from the teammate's checkpoint.

**Checkpoint.** OPD runs STEPS=30 and the update-30 checkpoint is the one evaluated, fixed before the run (the lead agrees); if O2 cannot reach 30 by Dec 9 08:00, the last checkpoint before then, chosen by the clock. Never by validation score: PEAR's `libero_goal_val.json` (libero_goal tasks 0–9 × initial states 40–49) lies inside the 2,000 evaluation episodes and 20 of the 400 (states 40, 45), and PEAR trains on the evaluation's initial states (its issue #11).

**Needs you.** O2's queue (03:28 Dec 4) puts the OPD step-30 evaluation at Dec 13, past the Dec 11 report; teacher low at Dec 7–8 and the OPD smoke at Dec 8 (only xhigh runs: 83/400). The 16-job cap leaves the OPD evaluation one job. Options, the human's: (a) run the OPD evaluation on Modal as the SFT one ran (`modal/app.py --name opd-9b-cannon-step30`, now taking any model in `MODELS`; same protocol; SFT's cost $99, $651 left), about a day, after uploading the export to the OPD repo under `step30/` (a short CPU job); (b) cancel the queued smoke (3 jobs) to give the OPD evaluation 4 jobs on O2 (still queued behind the same estimates); (c) more of O2's `gpu` partition, which the per-user GPU-minute cap blocks while the `learned-hierarchy` jobs run.

**Teacher low on O2** (the human: no Modal; the lead's plan, Dec 4). The Modal launch (ap-19ElQvoE2eCqE9daF409Ky) was stopped before any shard ran: 0 tasks, no cost. Low now runs as 32 shards of ~12 episodes (`eval/accuracy-teacher-low.sbatch`: gpu:2 vram:48G, 4 h, 11 CPUs, 128G, `--requeue`; same code afc54e3, episodes, TP 2, 4 at once and effort override as before), 11 jobs that each take a free shard at start and relay on (a requeued job retakes its own shard; tested): 61793496–506, `gpu_requeue` and `gpu_quad` alternating, top of our queue. The 8 old low jobs and the smoke (61720650/51/54) were cancelled for the slots; the smoke is resubmitted after low. One 80 GB A100 cannot hold the 27B at this protocol: ~52–56 GB of weights leave ~12–16 GB of KV at 0.85, and one 260k-token sequence needs 17 GB (16 full-attention layers × 4 KV heads × 256); two A100s already qualify for the 2-GPU jobs. The 4 h limit is a guess until the first shards give low's time per episode.

**Dead ends.** Teacher prefix caching on 2 × 48 GB: a 159k-token prefill never returns (61014031); off on main. Colab A100s for eval shards: setup failures, no records; Modal ran them ($99).
