# Project notebook

<!-- Agents read this file every turn and must follow it. Keep it short and
durable. -->

## Goal

Cut the reasoning latency of PEAR, the robot-use reasoning model from Song
Han's group (https://arxiv.org/pdf/2611.18562), by distilling it on-policy into
smaller students. The setup, baselines and method are in
`directions/on-policy-distillation.md`.

## Conventions

- Environment: conda `vla` (Python 3.11), activated inside each job script.
- Infrastructure: the PEAR repo (LIBERO environment, prompt format, RL trainer).
- GPU jobs go on `--partition=gpu_requeue` (preemptible, billed at 0.1 per GPU
  instead of 5) unless the human says otherwise for a job.
- Large outputs go under `$RI_SCRATCH` (`/n/scratch/users/e/edk005/vla/<direction>/`),
  never into Git.
- Record each job's `#SBATCH` header and job ID in your note, so the human can
  audit it.
- Keep unique scientific material once; verify a retained copy before deleting
  a sole source or result.
- Evidence: a claimed improvement needs more than one seed and a stated
  comparison, under one protocol and matched compute, not matched steps. A
  difference inside seed variance is not a result.

## Resources

- Paper: none yet.

## Directions from the old setup

`on-policy-distillation` predates `interns/`. Its note is
`research/experiments/on-policy-distillation/README.md` and its run log
`research/runs/on-policy-distillation.jsonl`, on its branch. Its queued and
running jobs use those paths and the branch's `research/bin/submit`, so keep
them in place while any of its jobs needs them; then move the note and run log
into `interns/` in one commit, and point its scripts at `interns/bin/submit`.
New jobs go through `interns/bin/submit`.
