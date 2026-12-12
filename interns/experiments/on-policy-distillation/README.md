---
status: promising
result: OPD from SFT (Cannon, update 100) 58.75% vs SFT 9B 53.50% on LIBERO (400, paired McNemar p 0.031; 320 of the 400 use initial states in OPD's training pool, so mostly in-distribution); LIBERO-Pro 48.54% vs 44.79% (480, p 0.101, not significant)
---

# on-policy-distillation

**Claim.** On-policy distillation from the SFT 9B raises LIBERO success above the SFT checkpoint (PEAR's protocol, 256k, xhigh, on the every-fifth 400). It is faster per episode than the teacher at xhigh only with main's 16,384-token thinking cap (9.9 vs 10.6 min, 61.50% on the 400; uncapped OPD is slower, 12.6 min: main's RESULTS.md, H200 speed set).

**Results.** (`interns/runs/on-policy-distillation.jsonl`; all on the same episode sets, missing 0; teacher rows from PEAR's per-episode records, mit-han-lab/pear#27)

| Model | LIBERO (400) | spatial / object / goal / libero_10 | LIBERO-Pro (480) | spatial / object / goal / libero_10 |
| --- | --- | --- | --- | --- |
| Teacher xhigh / low (run 1) | 73.00% / 20.25% | 86 / 96 / 59 / 51 | 61.67% (xhigh) | 75.0 / 85.8 / 46.7 / 39.2 |
| SFT 9B (`…-sft` at 82a14d6a) | 53.50% ± 2.5 | 72 / 76 / 41 / 25 | 44.79% ± 2.3 | 59.2 / 65.0 / 40.0 / 15.0 |
| OPD from SFT, Cannon update 100 (`…-opd` 1c4f73cd) | **58.75% ± 2.5** | 79 / 87 / 46 / 23 | **48.54% ± 2.3** | 68.3 / 77.5 / 35.0 / 13.3 |
| first2-r2 SFT 9B (Jennie, ded568c4) | 57.25% ± 2.5 | 70 / 82 / 44 / 33 | the teammate's | |

Paired with SFT on the same episodes: LIBERO OPD-only 54 vs SFT-only 33 (p 0.031); Pro 63 vs 45 (p 0.101). OPD ends more episodes at the 256k budget (Pro 237/480 vs 161). Scoring: main's `opd.report summary` (code afc54e3 for LIBERO, 4638640 for Pro) and `eval/paired.py`. Pro shards ran on O2, Modal (env `test`, ~$105 SFT + ~$77 OPD) and the teammate's cluster, merged per shard.

**Next.** Audited by the lead (item 21: every number reproduced from the records); speed evals are the teammate's (`GPU=generic`; main eed095b's fixes; `modal/speed.py` ready).

**Demo (item 22, not a result), done 22:30 Dec 11.** SFT-OPD step-100 with `THINK_CAP=16384` (main 600fb05, `GPU=generic`, 1 H100, Modal env/app `test`, `modal/demo.py`) on the 4 LIBERO episodes where uncapped OPD hit the budget: libero_object task 1 trial 30 and task 2 trial 20 succeeded; libero_spatial task 9 trial 10 and libero_goal task 0 trial 0 failed. Full run dir (val_dumps, train.log, sim/ actions and turns for all 4, think_cap.json) on O2 at `runs/demo-thinkcap/opd-9b-sft-step100-think16k`. Spend ~$4 (image build + ~30 min of one H100); the app has ended. **Item 23 (22:48 Dec 11):** none of those 4 both succeeds and caps (the successes never hit the cap; the failures capped 13 and 3 rounds), so 16 more budget-ending episodes run as batch b (`modal/demo.py --batch b`, 8 at once, image cached; app ap-zN73fHvElCmneRTS18MsSq; hard stop $30), recorded under the same run dir's `attempt-b/`; a watcher reports the first success with a capped round. 00:22 Dec 12: 10 of 16 recorded, 8 successes, every one with 0 capped rounds; 2 failures (goal t0 s5: 16 capped, spatial t6 s35: 7). The 6 still running all have capped rounds (8–13 each): goal t2 s0, t3 s0, t5 s0, t9 s5, object t7 s25, spatial t4 s10; a hit if any succeeds. Spend ~$12. (The watcher now counts capped rounds per episode; turns files hold several episodes each.)

**Dead ends.** `GPU=h100` for the 9B: PEAR's Hopper kernels are TP4-only (item 11). OPD from first2-r2 on O2's A100s: dropped (item 10). 4 h Pro jobs: a Pro batch of 8 records only when it ends (40 min–12 h), so they lost their work (items 15, 17).
