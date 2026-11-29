# Requests to teammates (draft, from Jennie)

## Eddy: teacher at medium effort (baseline) — UPDATE: E2 settled it, not needed as a collection
X2 (`DIRECTION.md`) found the teacher at `medium` uses ~0.63× the thinking tokens of `xhigh` at statistically
indistinguishable per-round action error. "Distill the teacher at medium" is therefore the baseline our compression
method must beat, and it needs closed-loop numbers.

**Update (E2, closed loop):** the teacher at medium succeeded in 6/16 paired episodes vs 14/16 at xhigh, at no token
saving per episode (shorter rounds, more of them). Medium is a weak baseline; a full medium eval is optional, not needed.

Original ask, when O2 has room after the xhigh collection (free on `gpu_requeue`):
1. Teacher LIBERO eval at `reasoning_effort=medium` on PEAR's protocol (the same jobs as the xhigh collection with the
   effort changed; the chat template supports xhigh, medium and low only). Record success, thinking tokens per round,
   rounds per episode, and the share of episodes ending on the context budget.
2. If success is close to xhigh's: also keep its successful episodes (25 per task) as an SFT set, so "SFT on medium
   episodes" can be a baseline.

## (superseded) what the stop-shaped OPD needs in the pipeline
**Superseded by E1:** the teacher's P(</think>) is ~0 everywhere but the true end, so there is no stop point to
shape against. Code: branch `itsjenniepan/stopshape` (`src/opd/stopshape.py`, CPU tests in `tests/test_stopshape.py`). Not yet run on
GPU. To verify on the smoke run before a real run:
- the teacher's two-column prompt logprobs survive padding and transfer to the actor (`teacher_logprobs` is (S, 2));
- `data["responses"]` reaches the loss function (the penalty finds rounds by `<think>` / `</think>` ids);
- an episode-success flag can be passed as `data["episode_success"]` (without it the penalty applies to every
  episode, i.e. no success gating).

## Eddy: concise-mode teacher episodes (the new ask)
E3 (closed loop): running the teacher with **first-valid-of-4** control (4 parallel samples per round, execute the
first that finishes with a parseable action) kept success (12/15 vs 13/15 paired) at **0.49× the executed thinking
tokens**, and avoided a 178k-token failure. These concise episodes are the SFT data the compression method needs.
Ask: a collection variant where each round samples k = 4 (or 2, pending E5) in parallel and keeps the first valid
finisher; save the executed rounds exactly as the xhigh collection does. Same filter (successful episodes, 25 per
task). Implementation: PEAR's agent loop with n = k and first-finished selection, or our `pod/run_stop.py --rule
first_k` as a reference.
