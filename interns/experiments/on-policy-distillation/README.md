---
status: promising
result: OPD from SFT (Cannon, update 100) 58.75% vs SFT 9B 53.50% on LIBERO (400, paired McNemar p 0.031); LIBERO-Pro 48.54% vs 44.79% (480, p 0.101)
---

# on-policy-distillation

**Claim.** On-policy distillation from the SFT 9B raises LIBERO success above the SFT checkpoint (PEAR's protocol, 256k, xhigh, on the every-fifth 400) at less time per episode than the teacher at xhigh.

**Results.** (`interns/runs/on-policy-distillation.jsonl`; all on the same episode sets, missing 0; teacher rows from PEAR's per-episode records, mit-han-lab/pear#27)

| Model | LIBERO (400) | spatial / object / goal / libero_10 | LIBERO-Pro (480) | spatial / object / goal / libero_10 |
| --- | --- | --- | --- | --- |
| Teacher xhigh / low (run 1) | 73.00% / 20.25% | 86 / 96 / 59 / 51 | 61.67% (xhigh) | 75.0 / 85.8 / 46.7 / 39.2 |
| SFT 9B (`…-sft` at 82a14d6a) | 53.50% ± 2.5 | 72 / 76 / 41 / 25 | 44.79% ± 2.3 | 59.2 / 65.0 / 40.0 / 15.0 |
| OPD from SFT, Cannon update 100 (`…-opd` 1c4f73cd) | **58.75% ± 2.5** | 79 / 87 / 46 / 23 | **48.54% ± 2.3** | 68.3 / 77.5 / 35.0 / 13.3 |
| first2-r2 SFT 9B (Jennie, ded568c4) | 57.25% ± 2.5 | 70 / 82 / 44 / 33 | the teammate's | |

Paired with SFT on the same episodes: LIBERO OPD-only 54 vs SFT-only 33 (p 0.031); Pro 63 vs 45 (p 0.101). OPD ends more episodes at the 256k budget (Pro 237/480 vs 161). Scoring: main's `opd.report summary` (code afc54e3 for LIBERO, 4638640 for Pro) and `eval/paired.py`. Pro shards ran on O2, Modal (env `test`, ~$105 SFT + ~$77 OPD) and the teammate's cluster, merged per shard.

**Next.** Lead's audit of the LIBERO gain (item 8's checkpoint and eval setup); speed evals are the teammate's (`GPU=generic`; main eed095b's fixes; `modal/speed.py` ready).

**Dead ends.** `GPU=h100` for the 9B: PEAR's Hopper kernels are TP4-only (item 11). OPD from first2-r2 on O2's A100s: dropped (item 10). 4 h Pro jobs: a Pro batch of 8 records only when it ends (40 min–12 h), so they lost their work (items 15, 17).
