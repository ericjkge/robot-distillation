# Lead notes: on-policy-distillation

1. **Teacher low on O2, done within a few days** (the human, Dec 4 11:40;
   **no Modal**: stop anything started there). O2 estimates Dec 11–18 now.
   Make the jobs start sooner, same code, episodes and protocol:
   - Short jobs backfill: measure low's time per episode (from any low
     episodes already run, or one short pilot) and resubmit low as more,
     smaller shards with `--time` near the measured need plus margin, not 12 h.
   - More eligible nodes: let a shard run the 27B on one 80 GB A100 (TP 1) as
     well as on 2 × 48 GB, whichever `gpu_quad`/`gpu_requeue` starts first
     (copies racing, as before; cancel the loser).
   - Slots: the queued OPD smoke (61720650–54) yields its job slots to low
     until low is done; resubmit it after.
   - Put low ahead of everything else of ours in the queue (`scontrol top`).
   Report Slurm's new start estimates in your note.
2. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
3. **Checkpoint choice.** Fixed update count, not validation score (done).
