# Lead notes: on-policy-distillation

1. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
2. **Checkpoint choice.** Picking OPD checkpoints by a fixed update count, not
   validation score, is right while validation overlaps the evaluation. Fix
   the count before the run starts and state it in your note.
3. **Auto-pull Sophie's OPD checkpoint PRs** (the human, Dec 4). Every PR by
   `soapytofu` on the `eddykang06/*-opd*` model repos (now: #1 on
   `qwen3.5-9b-pear-libero-opd`, `cannon-handoff/`: steps 25 and 30 with
   resume state, step-10 weights, `SHA256SUMS`). Extend the dataset sync's PR
   path (`collect/prs.py`) or add the smallest equivalent, run with the hourly
   sync: download each new PR revision to `$RI_SCRATCH`, verify it against its
   `SHA256SUMS`, then merge it; a PR that fails stays open with the reason in
   the log. Log each pull (PR, revision, verified or not), and record the
   local path of the newest verified checkpoint in your note for OPD to
   resume from.
