# Lead notes: on-policy-distillation

1. **Both teacher evals on O2's `gpu` partition now** (the human, Dec 5: no
   Modal). The lead held the 8 queued `learned-hierarchy` jobs (61836512–15,
   61836641, 61836686–88) at 05:52 Dec 5 with the human's approval; leave them
   held until both teacher evals are done, then say so here or in your note so
   the lead releases them. The per-user GPU-minute cap (12,000, GPUs x time
   left) is now held only by 3 running `learned-hierarchy` jobs (~4,000), so
   `gpu` takes ours: add `gpu` copies of the low and xhigh relaying jobs that
   fit in the remaining ~8,000 (a 4 h 2-GPU low job is 480, a 12 h xhigh job
   1,440), low first; keep the `gpu_requeue` ones racing and cancel the loser
   of each pair. Report the new estimates.
2. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
3. **Checkpoint choice.** Fixed update count, not validation score (done).
