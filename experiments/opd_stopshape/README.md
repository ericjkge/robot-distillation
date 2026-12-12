# Stop-shaped OPD (unfinished)

A length penalty for on-policy distillation that applies only to reasoning tokens generated after the point where the
teacher would have stopped thinking. Implemented and CPU-tested (`tests/test_stopshape.py`), but **never run on GPU**.

The code is kept as a patch, `stopshape.patch`, made against commit `47200a9`. It adds `src/opd/stopshape.py`, a
`sitecustomize` hook, `configs/step/distill_stopshape.yaml` and a test, and makes a small change to `src/opd/distill.py`.
It still applies to `main` as of 2026-12-12 (`git apply --check`), but `main`'s distillation code has changed since
(for example the masked k1 loss), so check it against the current loss before running:
`git apply --3way experiments/opd_stopshape/stopshape.patch`.
