# Lead notes: on-policy-distillation

1. **Teacher low on Modal now** (the human, Dec 4 11:30: it must finish within
   the next few days; O2 estimates Dec 11–18). Run all 8 low shards on Modal
   at once, as the SFT evaluation ran (`modal/app.py`; same code afc54e3,
   episodes and protocol as `eval/accuracy-teacher.sbatch` at low; the 27B on
   2 × 48 GB or 1 × 80 GB per shard). Stream progress to a log you check each
   turn. Once Modal records a shard's first episodes, cancel that shard's
   queued O2 job; a Modal shard that fails goes back to O2. Report the cost;
   if it would pass the $651 left, stop and put it under **Needs you**. This
   comes before every other task.
2. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
3. **Checkpoint choice.** Fixed update count, not validation score (done).
