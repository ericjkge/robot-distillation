# Lead notes: on-policy-distillation

0. **Evaluate Jennie's raced SFT** (the human, Dec 5 14:15). Model
   `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` (public), pinned to
   revision ded568c4 (weights from 3db2b2aa, Dec 2; final, two-stage 2 + 1
   epochs on 808 raced episodes). Run exactly the SFT 9B's accuracy evaluation:
   `configs/episodes/libero_every5.json`, code afc54e3, `eval/accuracy.sbatch`,
   `configs/models/qwen3_5_9b.sh`, same shards, same precision as SFT (its
   config.json says bfloat16 but the weights are fp32: serve them as SFT's
   were served, and say which in your note). Queue it now so it gains age
   priority. **As soon as possible** (the human, Dec 5 14:20): its jobs go to
   the top of our pending queue (`scontrol top`), ahead of the OPD step-30
   evaluation and pending teacher jobs; running jobs are left alone. **No new
   `gpu`-partition jobs** for now (the human's fair share is shared with
   other projects): `gpu_requeue`/`gpu_quad` only; the `gpu` jobs already
   queued may stay. Log it in the run log like SFT's, with the
   per-suite tally, and compare it to SFT's 214/400 (53.5%) on the same
   episodes. Jennie's own quick eval (80 episodes, 50/80 vs SFT 40/80) is in
   `jenniepan/pear-libero-student-quick-eval`, for reference only.
1. **Teacher evals.** The 8 `learned-hierarchy` jobs the lead held were
   released at the human's request (Dec 5 14:25); the per-user GPU-minute cap
   will close `gpu` again as they start. No new `gpu` jobs (item 0).
2. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
3. **Checkpoint choice.** Fixed update count, not validation score (done).
