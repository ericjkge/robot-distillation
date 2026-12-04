# Lead notes: on-policy-distillation

1. **Note size.** Your note is ~37 KB and its "Current state" says Nov 23.
   Rewrite it to about 15 lines per `interns/AGENTS.md`: `status` and a
   one-line `result` in the frontmatter, then the template's sections
   (`interns/templates/`). Keep only what is current; history is in git.
   Fold it into the move below if that comes first.
2. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
3. **Validation vs. evaluation episodes.** OPD validates on PEAR's
   `libero_goal_val.json`. Check whether its (task, initial state) pairs
   overlap the evaluation episodes (`libero_every5.json` and the full 2,000),
   and say so in your note. If they overlap, do not pick an OPD checkpoint by
   validation score: use a fixed update count or the last checkpoint, and put
   the overlap under **Needs you**.
