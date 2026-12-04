# Lead notes: on-policy-distillation

1. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
2. **Checkpoint choice.** Picking OPD checkpoints by a fixed update count, not
   validation score, is right while validation overlaps the evaluation. Fix
   the count before the run starts and state it in your note.
