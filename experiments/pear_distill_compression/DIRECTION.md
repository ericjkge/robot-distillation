# Reasoning compression for distilled robot-use agents (2026-11-23)

**Owner:** Jennie. **Context:** Eddy runs the teacher rollouts → SFT pipeline; Sophie runs vanilla OPD (untuned and SFT
students). This direction is the method contribution: a student that reasons in fewer tokens per action than the
teacher at matched success. Literature: `../../docs/distillation-literature-review.md`.

## What we already know (prior PEAR studies in this repo)
- Truncating a round's reasoning hurts closed-loop success: PEAR's action converges late (~15% of tokens after the
  provisional action is within 1 cm), and imprecise moves are paid back in correction rounds (`../pear_anytime_act`).
- Dropping earlier rounds' thinking shifts actions (+0.016 nats/token). Hand-made selectors (geometry, grounded claims)
  do not beat random sentences at the same budget (`../pear_context_exhaustion`, `../pear_anytime_act` §9).
- So the redundancy, if any, is not findable by heuristics. The candidate learned signal is COPD's: the teacher's own
  log-prob gap between a light-thinking (effort=low) and a heavy-thinking (effort=xhigh) instruction.

## X1 (offline, teacher-forced): does the effort contrast point at reasoning the action does not need?
Pre-registered 2026-11-23, before any data. Script `pod/score_effort.py`, analysis `scripts/analyze_effort.py`.

- **Teacher:** Qwen3.8-27B-PEAR-LIBERO_only (the distillation teacher), BF16, SGLang, 1× H200.
- **Data:** 14 recorded PEAR episodes (`../pear_specdec/results/dflash2_main`), every 3rd round.
- **Signal:** gap_t = log p_low(y_t) − log p_xhigh(y_t) on round r's thinking tokens (COPD's advantage). Round r's
  thinking is cut into K ≈ equal sentence chunks (K = clamp(chars/300, 4, 16)); chunk score = mean gap.
- **Outcome (lesson from earlier studies: score actions, not thinking):** action-token NLL under xhigh after deleting
  chunks covering ~30% (and ~60%) of the round's thinking characters, chosen by
  `copd` (most negative gap first), `anti` (most positive), `rand0/rand1`, `oracle` (smallest single-deletion action
  dNLL), `tail` (drop the end: early-exit analogue). dNLL is relative to the undeleted round on the same cached path.
- **Statistic:** per-round mean action dNLL, averaged over rounds; 95% CI by episode bootstrap (2,000 resamples);
  paired differences per round.

**GO (effort contrast localizes removable reasoning) — all of:**
1. at 30%: dNLL(copd) ≤ 0.5 × dNLL(rand), with the paired rand − copd CI above 0;
2. dNLL(copd) < dNLL(anti), paired CI above 0;
3. reported: how close copd is to oracle, i.e. (rand − copd)/(rand − oracle).

**NO-GO:** rand − copd CI includes 0. Then COPD in the robot setting acts as generic length pressure; the method needs
an action-grounded signal (the oracle map's direction), not the effort contrast.

**Also recorded:** action NLL under low vs xhigh with the same reasoning (does the effort tag change actions by itself);
Spearman correlation between chunk gap and single-deletion necessity.

**Caveats:** teacher forcing on edited reasoning is off-distribution; it ranks selectors, it is not closed-loop success.
The recorded episodes come from the sibling full PEAR checkpoint, not from LIBERO_only.

## X2 (offline, sampled): the teacher's per-round effort frontier
Pre-registered 2026-11-23, before any data. `pod/sample_effort.py`, `scripts/analyze_frontier.py`.
- Same teacher and recorded episodes; 4 rounds per episode; 4 samples per round at each effort the template supports (low, medium,
  xhigh), T=1, top-p 0.95, up to 32k new tokens.
- Per effort: mean completion tokens; action error = translation distance from each sample to the medoid of the xhigh
  samples (for xhigh itself: leave-one-out medoid of the other 3); gripper-command agreement; parse failures.
- **Reading, fixed now:** an effort e < xhigh with ≤ 0.6× xhigh's tokens and action error within xhigh's own
  sample-to-sample error (paired CI on rounds includes 0 or is below it) means the cheap baseline "distill the teacher
  at effort e" already compresses, and our method must beat it. If every cheaper effort's error is clearly above
  xhigh's, the paper's 74.4 → 21.9 drop is per-round precision, and compression has to be selective (X1).
- Caveat: action error is a proxy; PEAR's closed loop corrects small errors (and pays in rounds).

**Budget:** one H200, cap $25 for X1 + X2.

## X1 result (2026-11-23, 61 rounds from 14 episodes; `results/effort.jsonl`, `results/effort_summary.txt`)

Run: one Secure H200 (pod `btf6569cfqy8yk`), about 1 h 15 min including setup. 57/61 rounds have exact token-to-chunk
alignment; excluding the other 4 does not change any conclusion (copd/rand 0.54 at 30%).

| Delete ~f of round's thinking, chosen by | dNLL action @30% [95% CI] | @60% |
|---|---|---|
| oracle (smallest single-deletion effect) | −0.003 [−0.008, +0.003] | −0.000 [−0.004, +0.004] |
| **copd (most negative low−xhigh gap)** | **+0.019 [+0.007, +0.032]** | +0.042 [+0.024, +0.060] |
| random (2 seeds) | +0.030 / +0.027 | +0.045 / +0.058 |
| anti (most positive gap) | +0.035 [+0.022, +0.050] | +0.054 |
| tail (drop the end) | +0.080 [+0.058, +0.100] | +0.091 |

Paired: rand − copd +0.0096 [+0.0019, +0.0185] at 30%, +0.0092 [+0.0001, +0.0189] at 60%; anti − copd +0.016
[+0.005, +0.033] at 30%.

**Verdict against the pre-registration: not GO, not NO-GO.**
- Criterion 1 fails: copd/rand = 0.66 at 30% (bar ≤ 0.5); 0.82 at 60%.
- Criterion 1's CI part and criterion 2 hold: the effort contrast is a real but weak pointer to removable reasoning. It
  captures 31% of the oracle headroom at 30% and 18% at 60%.

**What the data say:**
1. **The effort tag does not change the action given the same reasoning** (−0.002 [−0.006, +0.002] nats/token). A COPD
   advantage is ≈ 0 on action tokens; all of its pressure is on the thinking.
2. **COPD's signal is the opening of each round.** Mean gap in the first fifth of a round's chunks is −0.052 vs
   −0.003 to −0.007 elsewhere; copd@30% picks 55% of first-fifth chunks vs 32% for random. The light-effort teacher
   mostly declines to write the opening scene read-out. Averaged over all thinking tokens the gap is small (−0.013
   nats/token; 39% of tokens negative), so as a training signal it is sparse.
3. **The action hangs on the round's conclusion.** The last chunk's single-deletion dNLL is +0.053 vs +0.0003 for every
   other chunk, and it is the most needed chunk in 46/61 rounds. Deleting the tail is by far the worst.
4. **The oracle result is not compressibility.** Teacher forcing keeps the recorded conclusion; it shows the action is
   read off the final plan, not that the earlier reasoning was unnecessary to *reach* that plan. Earlier closed-loop
   evidence (`../pear_anytime_act` §4: action converges late; truncation costs correction rounds) says it was needed.
   Teacher-forced deletion is the wrong necessity oracle for designing a compression reward; a regeneration test is.

**Implication for the method.** Plain COPD would mainly teach the student to skip the scene read-out at the start of a
round. Whether that is safe is a perception question teacher forcing cannot answer (the conclusion still names the
target). The decisive check is closed loop or regeneration: does reasoning that skips the opening still reach the same
plan?

## X2 result (2026-11-23, 55 rounds × 3 efforts × 4 samples; `results/frontier.jsonl`, `results/frontier_summary.txt`)

Rounds have prompts ≤ 60k characters (4 per episode), so they skew to earlier, shorter rounds than the paper's averages.
Action error = distance (state units) from each sample's translation to the medoid of the xhigh samples.

| Effort | Mean tokens (×xhigh) | Median tokens | p90 | Action error, mean [95% CI] | Paired vs xhigh |
|---|---|---|---|---|---|
| low | 1,049 (0.68) | 451 | 1,533 | 4.38 [3.74, 4.99] | +1.36 [+0.40, +2.29] |
| medium | 968 (0.63) | 587 | 1,823 | 3.46 [3.00, 4.02] | +0.44 [−0.43, +1.16] |
| xhigh | 1,546 (1.00) | 604 | 3,916 | 3.02 [2.38, 3.70] (leave-one-out) | — |

Gripper agreement 0.97–0.99 and parse rate 1.00 at every effort.

**Reading against the pre-registration:** `medium` meets the "cheap baseline" condition (0.63× tokens, paired error CI
includes 0). So "distill the teacher at medium" is a baseline our method must beat. `low` is clearly less precise,
consistent with the paper's 74.4 → 21.9.

**The more important finding: reasoning cost is a tail.**
- The *median* round is ~450–600 tokens at every effort; per round, low and medium use 0.86× of xhigh's median.
- The longest 20% of xhigh samples hold 62% of its tokens (recorded X1 rounds: 55%). xhigh's extra cost over medium is
  almost entirely in its p90 (3.9k vs 1.8k).
- Effort does not control the tail cleanly: `low` produced the single longest sample (23.5k tokens), and its longest
  10% hold 57% of its tokens. 15–16 of 55 rounds use *more* tokens at low/medium than at xhigh.

**Implication for the method.** Compression should target the long rounds, not shave every round. A uniform
light-effort contrast (COPD) spreads pressure evenly and, per X1, lands mostly on the opening scene read-out. A
tail-aware objective (advantage or length pressure applied in proportion to how far a round exceeds the teacher's
typical length for that state, with conclusions protected) is the candidate. Its closed-loop test needs a trained
student, i.e. Sophie's OPD pipeline.

**Cost:** pod `btf6569cfqy8yk`, ~2.0 h Secure H200, ≈ $11 for X1 + X2. Terminated and verified (no pods).

## E1 (offline): is the teacher's own stop signal a safe place to cut reasoning?
Pre-registered 2026-11-23 09:15 UTC, before any data. `pod/score_stop.py`, `scripts/analyze_stop.py`. Budget for this
phase (E1, E2 and follow-ups): $52.88 of Runpod.

**Why.** The proposed method penalizes thinking tokens after the first position where the teacher's P(`</think>`)
crosses τ. X1 showed teacher-forced deletion cannot tell whether reasoning was needed to *reach* the conclusion, so
the test here regenerates: cut, close the thinking, let the teacher write the action.

- **Phase A** (all 170 closing rounds): p_stop(t) at every thinking position, teacher at xhigh and at medium prompt.
  Reported: share of rounds where the rule fires before the end, share of thinking tokens after the cut, and the share
  of cut tokens that come from the longest 20% of rounds.
- **Phase B** (the 55 X2 rounds): 4 answer samples per arm. Arms: `full`; `stop_{xhigh,medium}_{0.05,0.2}`;
  `budget_<stop arm>` = one global token budget keeping the same total thinking tokens as that stop arm.
- **Metric:** action error = translation distance to the medoid of the 4 X2 xhigh samples (independent full
  regenerations by the same teacher). Compared per round, paired, against `full` (same recorded thinking, uncut).

**GO (for the closed-loop pilot E2), for at least one stop arm, all of:**
1. it removes ≥ 25% of the thinking tokens over the 55 rounds;
2. its error − `full` error, paired over rounds, has a 95% episode-bootstrap CI whose upper end is ≤ +1.0 state units
   (X2: medium vs xhigh was +0.44, low vs xhigh +1.36);
3. it beats its matched `budget` arm: budget − stop error > 0 with CI above 0.
The arm that passes with the largest savings goes to E2.

**If no arm passes:**
- the rule never fires (criterion 1 fails everywhere): the teacher does not "know" it is done mid-round; pivot to a
  length reference from the teacher's own medium-effort lengths, or penalize only rounds above a per-suite percentile;
- it fires but loses precision (2 fails) while budget does no better: cutting is unsafe in general; pivot from
  truncation pressure to *round-count* compression (fewer correction rounds, which X1 of anytime-act blamed);
- 1 and 2 pass but 3 fails: the stop signal is no better than a length budget; the method becomes the simpler
  long-round budget and the stop signal is dropped.

## E1 result (2026-11-23): NO-GO for the stop-signal rule; phase B not run
Phase A on 51 rounds before stopping (`results/stop_A.jsonl`, `results/stop_A_summary.txt`): the teacher's
P(`</think>`) is **1.000 (median) at the recorded end and essentially 0 everywhere else**, under both the xhigh and the
medium prompt. Over ~130k thinking positions, </think> appears in the top 20 at 0.007% of them; the largest value
before an end is 0.0095. No τ ≥ 0.02 ever fires before the end, so criterion 1 fails for every arm. Phase B would only
have regenerated uncut rounds, and was stopped to save budget (~$1 spent on E1 GPU time after setup).
**Reading:** the RL-trained teacher does not carry a graded "I could stop here" belief; it closes only at the end of
its own plan. A token-level stop signal is not available, so the method cannot use it.

**Free follow-up on X2** (`results/frontier_by_length.txt`): in the shortest 70% of rounds, effort barely matters
(median ~330 tokens at every level; medium − xhigh error +0.14 [−0.47, +0.65]). In the longest 30%, medium writes
0.41× xhigh's tokens (1,216 vs 2,965) at +1.12 [−1.11, +3.43] error: inconclusive offline (17 rounds, xhigh's own
spread is 5.6 there). Whether the long-round reasoning is needed can only be settled in closed loop.

## E2 (pivoted, closed loop): is the teacher's long-round reasoning needed?
Pre-registered 2026-11-23 before any episode. `pod/run_stop.py`, `pod/go_e2.sh`, `scripts/analyze_e2.py`.
- Teacher LIBERO_only, PEAR's sampling, no round cap, 256k response budget. 20 paired episodes per arm: tasks 1, 3, 5,
  7, 9 of each suite, trial 1 (not the recorded episodes).
- Arms: `full` (xhigh); `medium` (the teacher at medium effort: the cheap baseline); `cap1200` (xhigh, but a round's
  thinking is closed after 1,200 tokens: a tail-only cut, at medium's long-round median; ~75% of rounds are shorter).
- **Readings, fixed now** (n = 20 is a pilot; differences of 1–2 episodes are noise):
  - `medium` success ≥ full − 2 and tokens/episode ≤ 0.75× full → effort-style reasoning in long rounds is safe; the
    method makes the student reason like medium where the teacher runs long, and must beat plain medium distillation.
  - `cap1200` success ≥ full − 2 at ≤ 0.75× tokens → a plain tail budget suffices (method = tail length penalty;
    weaker novelty). If `cap1200` loses ≥ 3 while `medium` does not, *how* the reasoning is shortened matters, which is
    the case for a learned (distilled) compression over truncation.
  - both lose ≥ 3 → the long-round reasoning is needed; per-round compression is the wrong target, and compression
    has to come from rounds per episode or context (fewer correction rounds; shorter carried history).

## E3 (closed loop, queued behind E2): do the teacher's own concise samples keep success?
Pre-registered 2026-11-23 ~10:35 UTC, before any E3 episode. Motivation: X2 within-round, the shortest of 4 xhigh
samples uses 0.58× the mean tokens at +0.51 [−0.42, +1.60] action error (`results/shortest_of_k.txt`: inconclusive
offline). If concise samples hold up in closed loop, they are a distillation target (train the student toward the
teacher's concise mode) that keeps the teacher's own style, unlike medium effort or truncation.
- Arm `first4`: each round, 4 parallel xhigh samples of the whole round; the first to finish with a parseable action
  is executed, the others aborted. Same 20 paired episodes as E2.
- **Reading:** GO for "concise-mode distillation" if `first4` success ≥ full − 2 and the executed (critical-path)
  thinking tokens per episode ≤ 0.75× full. Otherwise the teacher's concise samples are not precise enough either,
  and per-round compression has no safe target in the teacher's own distribution.
- Known prior: `../pear_anytime_act` found first-valid-finisher k=4 roughly halved critical-path tokens at no detectable
  success cost, on the full PEAR checkpoint and a small sample. This replicates it on the distillation teacher.

### E2/E3 run notes (deviations, recorded as they happened)
- Running `first4` concurrently with E2 filled the teacher's KV cache (97%, 30 queued, 0 prefix-cache hits), so a
  115-token round took ~14 min. E3 was paused at 10 episodes and resumed later at 3 episodes at a time.
- `medium` was stopped at 18/20 episodes: it was already decided (paired 6/16 vs 14/16).
- **Four `full` episodes were cut unfinished** (budget): libero_10 t3/t5/t9 and libero_goal t3. At the cut they had used
  155k–211k thinking tokens in 15–30 rounds, with single rounds of 29k–57k tokens and contexts of 440k–620k
  characters; they were heading for PEAR's 256k budget (`results/e2/full_unfinished.txt`). Paired comparisons use the
  other 16 tasks; `cap1200` and `first4` skip these four tasks. This is a deviation from the pre-registered 20.

## E4 (closed loop): dose-response of the per-round cap, and the runaway tasks
Pre-registered 2026-11-23 ~12:50 UTC, after the interim E2 numbers (cap1200 10/12 vs full 11/12 paired, 0.80×
tokens; first4 10/13 vs 12/13, 0.98× tokens) but before any E4 episode.
- `cap1200` on the four cut tasks (libero_10 t3/t5/t9, libero_goal t3): does a cap finish the episodes where xhigh ran
  away to 155k–211k tokens without finishing? Reported as success and tokens, against full's unfinished state.
- `cap600` and `cap2400` on all 20 E2 tasks: the success vs tokens curve that the student's length target sits on.
- **Readings:** (1) if `cap1200` succeeds on ≥ 2 of the 4 runaway tasks, the runaway deliberation is not needed for
  success and is pure cost; (2) the largest cap whose paired success is ≥ full − 2 on the 16 paired tasks, and its
  token ratio, set the target length for the student; (3) a cap that loses ≥ 3 marks where per-round precision breaks.

## E2/E3 result (16 paired tasks; 4 runaway tasks cut, see run notes)
| Arm | Success (paired with full) | Thinking tokens/episode vs full | Rounds/ep | Longest round (median / max) |
|---|---|---|---|---|
| full (xhigh) | 14/16 | 1.00 (25.3k) | 14.1 | 3.4k / 27.4k |
| medium | **6/16** (full-only wins 8) | 0.54 | 18.6 | 1.9k / 6.1k |
| cap1200 | **10/16** (full-only wins 4) | 0.56 | 18.4 | 1.26k (cap) |
| **first4** (critical path) | **12/15** vs 13/15 (arm-only 1, full-only 2) | **0.49** | 14.7 | 2.3k / 20.9k |

- **medium: NO.** Shorter rounds, many more rounds, 8 paired losses. Per-round action error (X2) did not predict this.
- **cap1200: NO** (loses 4 ≥ 3). Truncated rounds cost extra correction rounds (up to 47) and failures, as with early exit.
- **first4: GO** under E3's pre-registration (success ≥ full − 2, ≤ 0.75× tokens). It also solved libero_goal t9 in 17k
  tokens where full failed after 178k. The teacher's *own concise samples* keep closed-loop precision; truncating or
  lowering effort does not. This makes "concise-mode distillation" the method candidate: train the student on (and
  toward) the teacher's first-finisher behaviour rather than penalizing length directly.

## E5 (closed loop): concise mode on the runaway tasks, and with k = 2
Pre-registered 2026-11-23 ~13:20 UTC, before any E5 episode.
- `first4` on the four runaway tasks (libero_10 t3/t5/t9, libero_goal t3), 2 episodes at a time (KV).
  **Reading:** success on ≥ 2 of 4 at < 100k tokens each means concise mode also avoids the runaway episodes, the
  largest single cost (and failure) source of the xhigh teacher.
- `first2` on the 16 paired tasks: if success ≥ full − 2 at ≤ 0.75× tokens, k = 2 suffices, which halves the cost of
  collecting concise teacher data (relevant for Eddy's collection).

**What concise mode removes** (`results/concise_style.txt`, all recorded rounds of E2/E3; regex counts, so a rough
measure). Later rounds (round ≥ 1):

| Arm | Median tokens | Hedges / 1k words ("wait", "actually", "re-check", …) | Numbers / 1k words |
|---|---|---|---|
| full | 429 | 12.0 | 175 |
| first4 (executed sample) | 264 | **7.5** | 159 |
| medium | 461 | 8.9 | **45** |
| cap1200 | 1,257 | **18.0** | 153 |

Within full, hedging rises with round length (2.0 → 9.5 → 18.7 → 18.6 per 1k words by length quartile).
**Reading:** the teacher's concise samples drop hedging and re-verification but keep the quantitative reasoning
(coordinates, offsets). Medium effort drops the quantitative reasoning itself (4× fewer numbers), which is a plausible
mechanism for its closed-loop failure. Truncation makes the following rounds *more* hedged and longer (45% of cap1200
rounds hit the cap). So the student should be pushed toward the concise mode, not toward fewer tokens as such.

**E4 reading (1), runaway tasks under cap1200: 0/4.** All four ran out of environment steps (300 or 520) after 26–41
rounds and 33k–47k tokens. That is about 4× fewer tokens than full used before it was cut, but no success. So capping does
not turn a runaway into a solved episode; it turns it into a failure that runs out of steps. (first4 on these tasks: pending, E5.)

**E5 runaway tasks under first4: stopped unfinished (budget).** libero_10 t3 had used 79.5k tokens in 28 rounds and
libero_10 t5 81.6k in 23 rounds, neither done. With 4 samples on 80k+ contexts they filled the KV cache (95%), which
stalled every other arm. libero_10 t9 and libero_goal t3 were not run. That is about half of full's tokens at the
same point, but there is no evidence that concise mode solves the runaway tasks; reading (E5, runaway) is **not met / inconclusive**.
The hardest LIBERO-Long tasks stay unsolved by every inference-time variant tried.

## E6 (closed loop): replicate first2 vs full on new initial states
Pre-registered 2026-11-23 ~15:15 UTC, after interim first2 = 14/15 vs full 13/15 paired at 0.36× tokens (one trial
per task), before any E6 episode. The four runaway tasks were dropped from E4's cap600/cap2400 (no full pair).
- `full` and `first2` on trial 2 of the same 16 tasks (new initial states), run concurrently.
- Hard stop at ~18:10 UTC (budget). A full episode still running then is reported as "unfinished" with its tokens so far,
  and excluded from the paired success count (reported separately, so this cannot favour first2 silently).
- **GO (concise mode is the method target):** pooled over trials 1+2, first2 success ≥ full − 2 and executed thinking
  tokens ≤ 0.6× full. **NO-GO:** first2 loses ≥ 4 paired episodes on trial 2 alone.

## E4 result: per-round caps fail at every size (paired with full, runaway tasks excluded)
| Per-round cap | Success vs full | Full-only wins | Tokens vs full | Rounds/ep | Rounds hitting the cap |
|---|---|---|---|---|---|
| 600 | 7/15 vs 13/15 | 6 | 0.49 | 22.9 | 72% |
| 1200 | 10/16 vs 14/16 | 4 | 0.56 | 18.4 | 45% |
| 2400 | 10/15 vs 13/15 | 4 | 0.90 | 17.2 | 41% |

Readings: (2) **no cap meets success ≥ full − 2**; there is no safe per-round length target. (3) Every cap loses ≥ 3.
Even a 2,400-token cap, above full's median longest round, loses 4 episodes and saves only 10% of tokens. Cut rounds
cause extra correction rounds (17–23 rounds/ep vs 14). **A length penalty or truncation is the wrong objective for the
student**; whatever produces a short round must be a sample the teacher would itself have finished.

## E6 result (as of the last pull, 16:44 UTC; the pod then stopped when the RunPod balance ran out)
| | n (task, trial) pairs | full | first2 | first2-only wins | full-only wins | executed thinking tokens first2/full |
|---|---|---|---|---|---|---|
| trial 1 | 16 | 14/16 | 14/16 | 1 | 1 | 0.50 |
| trial 2 | 14 | 13/14 | 12/14 | 0 | 1 | 0.78 |
| pooled | 30 | 27/30 | **26/30** | 1 | 2 | **0.59** |

Unfinished at the stop: libero_10 t1 trial 2 in both arms (full 72k tokens/13 rounds, first2 125k/25 rounds);
full's libero_goal t5 trial 2 finished after the last pull (108k tokens, outcome not copied).
**Verdict: success criterion met (26 ≥ 27 − 2); token criterion (≤ 0.6×) met narrowly at 0.59×, pending the 2
unfinished pairs.** Note: first2 also spends compute on the losing sample until it is aborted; the 0.59× counts
executed reasoning, i.e. what a student distilled from these episodes would learn to write.

## Summary of the closed-loop study (E2–E6)
- Forcing shorter reasoning fails at every setting tried: medium effort (6/16 vs 14/16), and per-round caps of 600,
  1,200 and 2,400 tokens (each loses 4–6 paired episodes). Shorter rounds produce more correction rounds and failures.
- The teacher's own fastest-finishing sample (first-of-2) keeps success (26/30 vs 27/30) at 0.59× the executed thinking
  tokens. Its rounds drop hedging and re-verification but keep the quantitative reasoning.
- **Method implication:** compress by distilling the teacher's concise samples (concise-mode SFT and OPD targets),
  not by length penalties or truncation. The hardest LIBERO-Long runaway tasks remain unsolved by every variant.

**Data note (2026-11-25):** the E2–E6 pod (`ow6lvtd11xqi84`) was terminated without copying its raw per-episode files
(its host GPU was taken and it could not be restarted). The aggregate results above are the record; the per-round
reasoning text, actions and logs for E2–E6 are not retained. Rerun with `pod/run_stop.py` if examples are needed.

## Smoke test: first-of-2 collection in the pipeline (2026-11-27)
Branch `itsjenniepan/concise-collect` (f31456d), pod `znwffrtrgl7viy` (1x H200 Secure, $5.29/h, ~1.5 h; terminated,
verified no pods). 4 LIBERO-Spatial episodes (tasks 0-3, trial 0), FIRST_K=2 vs FIRST_K=1, rollout T=1.0 top_p=0.95.
- **Works:** OPD_FIRST_K reached the Ray workers; the first_k loop config was used; 46 turns raced, winners split 26/20
  between the two slots (abort works both ways); 4/4 successes saved; the saved episodes hold exactly the winners
  (24,100 generated tokens = the step log's sum, 46 rounds); `select_episodes` and `EpisodeDataset` load them.
  Full test suite passes on Linux (90 tests, incl. test_scripts, ruff and shellcheck).
- **No token saving on this sample:** first2 24,100 tokens / 46 rounds vs full 18,693 / 37 (1.29x); per-round median
  260 vs 266. n = 4 easy tasks: not evidence either way against E6 (0.59x on 30 paired, the saving there coming
  largely from long-tail episodes), but the full collection should check the ratio early (first ~100 episodes,
  k=1 vs k=2 on the same episodes) before spending the whole budget.
- Data: `results/smoke_first2/` (step logs, turn records, val dumps, run logs).

## All-suite comparison: first-of-2 vs k=1 collection (2026-11-28)

80 paired episodes per arm (libero_goal / spatial / object / 10, tasks 0-9, initial states 0-1), teacher
Qwen3.8-27B-PEAR-LIBERO_only, collection sampling (T=1.0, top_p 0.95), one 2xH200 pod, two TP1 replicas.
Tokens are the teacher's generated tokens per episode, re-tokenized from PEAR's turn records.
Analysis: `scripts/analyze_compare.py`; data: `results/compare_all_suites/`.

| suite | success k=1 | success first2 | tokens first2/k=1 | turns k=1 -> first2 | tokens/turn k=1 -> first2 |
|---|---|---|---|---|---|
| libero_10 | 13/20 | 11/20 | 0.83 | 518 -> 780 | 2816 -> 1548 |
| libero_goal | 11/20 | 11/20 | 0.68 | 282 -> 372 | 4914 -> 2543 |
| libero_object | 19/20 | 19/20 | 0.72 | 228 -> 256 | 900 -> 579 |
| libero_spatial | 17/20 | 18/20 | 0.71 | 259 -> 235 | 1009 -> 790 |
| all | 60/80 | 59/80 | 0.75 | 1287 -> 1643 | |

- Success is preserved (59 vs 60 of 80; 11 discordant pairs, 5 one way and 6 the other).
- Per turn, thinking is ~0.5-0.8x. Per episode the saving is only 0.75x, because first2 episodes take more turns
  (1643 vs 1287). Most of the extra turns are failures that run to the turn limit (e.g. libero_10 4/0 and 8/0, 49 turns).
- Race (all 1643 turns): the winner was <= the other sample in 1623 of them; median 291 vs 486 tokens; the winner is
  0.60x the mean of the two samples, which is what a k=1 turn costs on average. That matches E6's 0.59x.
- The losers in these arms ran to completion: verl's abort was a no-op (vLLM's internal request ids). Tokens and
  success are unaffected; only wall time is (the first2 arm took 4h20m vs 2h20m for k=1).
- Abort fix (`opd.vllm_abort`) checked live on 4 libero_10 episodes, 40 turns: every loser was aborted, within 1 token
  of the winner's length (`results/compare_all_suites/abortcheck/`).

## How different are the two samples of a turn? (from the all-suite comparison)

The comparison's first2 arm ran before the abort fix, so both samples of every turn completed: exact lengths for both.
Analysis: `scripts/analyze_race_variance.py results/compare_all_suites/first2`.

| per turn (1643 turns) | shorter sample | longer sample |
|---|---|---|
| median tokens | 291 | 486 |
| mean tokens | 1514 | 3519 |

- longer/shorter: p25 1.09, median 1.34, p75 2.25, p90 4.70. Difference: median 128 tokens, mean 2005 (heavy tail).
- By turn length (mean of the two): < 300 tokens n=669, median ratio 1.10; 300-1000 n=412, 1.49; > 1000 n=562, 2.28.
  Short turns barely vary; when the teacher reasons at length, one sample is often 2-5x the other.
- First-to-finish is effectively shortest-of-2: the winner was the shorter sample in 1623/1643 turns, and the kept
  tokens are 0.60x the mean of both (what a k=1 turn costs). Per episode the saving is 0.75x because first2 episodes
  take more turns (1643 vs 1287).
- So the compression signal for SFT sits in the long-tail turns: expect the student's change to show there, not in
  typical turns.

## Is Eddy's k=1 set a fair baseline for the first2 set? (checked 2026-11-29)

Baseline: `eddykang06/qwen3.8-27b-pear-libero-rollouts` (k=1). The first2 set
(`jenniepan/qwen3.8-27b-pear-libero-rollouts-first2`) is matched to it: same teacher, same 37 tasks, per-task target
min(25, his successes), his successful initial states first, so `paired_sets.py` can build equal-size paired sets.

- Sampling: T=1.0, top_p 0.95, top_k -1 from PEAR's `pear/models/qwen3_5/deploy.yaml`; the PEAR submodule pin
  (faff474) has not moved since the repo skeleton (a4330ed, 2026-11-19), before his collection.
- Lengths/effort: MAX_PROMPT 4096, MAX_RESPONSE 160000, reasoning effort xhigh (`scripts/common.sh`,
  `scripts/collect.sh`); `configs/step/collect.yaml` unchanged. Everything else since then is infrastructure (Ray
  launch, ports, verl check, a training-side verl patch); the only generation change is the opt-in FIRST_K block.
- Data check (libero_object, his `o2` records, 291 runs, vs our comparison's k=1 arm): identical system prompt;
  successes' chars/turn median 992 vs 888, turns/episode 23.5 vs 22.3; 9 paired (same state, both succeeded) give
  ours/his chars/turn 1.04. First2 on the same suite is 0.72x tokens, so the gap is first-of-2's, not setup's.
- Caveats: his set mixes three sources (`o2`, `runpod`, `sophie`) on different hardware (same sampling, more noise);
  the data check covers one suite (n=9 pairs). Redo it on all four suites when building the paired SFT sets.

## First-of-2 SFT collection (in progress, from 2026-11-28 23:28 UTC)

Collector: `collect_first2/` (copied from the scratchpad; tasks3_* is the current 3-pod split) (`plan_wave.py`, `collect_pod.sh`, `upload_hf.py`), FIRST_K=2 with `opd.vllm_abort`;
waves of min(keep, 5*wave) per task so a stop leaves a balanced set; every successful episode's `.pt`, records and
`index.jsonl` stream to the HF dataset every 10 min. Pods: one 1xH200 (school RunPod account, 1 high-performance
GPU cap) and two 2xH200 (personal account). Live check: every turn raced with k=2, losers aborted.

## First-of-2 SFT student (2026-11-29, done 13:32 UTC)

`jenniepan/qwen3.5-9b-pear-libero-sft-first2` (private, fp32 HF, revision 7b0bc29; SHA-256 checked against the pod's
file). Scripts: `sft_first2/` (`sft_staged.sh` stage 1, `sft_staged2.sh` stage 2, `final_set.py` from Eddy's branch).

- Recipe = the k=1 baseline's (`eddykang06/qwen3.5-9b-pear-libero-sft`, his `sft/staged.sh` two-stage mode and
  `sft/run.sbatch` overrides): Qwen3.5-9B at his revision, `configs/step/sft.yaml` (lr 1e-5 cosine, 5% warmup, batch 32),
  `opd.sft`/`opd.sft_data` identical to his commit bf9b274, fused kernels, up to 25 episodes per task drawn with seed 0.
  Differences: 2xH200 (Ulysses SP 2) instead of 4xL40S (SP 4), same global batch; `data.num_workers=2` (loading only).
- Stage 1: 2 epochs (48 steps) on 783 episodes over 36 tasks (09:17 Hub snapshot), loss 0.86 at step 3 to 0.47 at 48.
  Stage 2: 1 epoch (25 steps) on 804 files (783 once + 7 hard-task episodes that arrived since, x3), loss 0.49 -> 0.52.
- Data gaps vs his set: libero_goal 3 has no episode (0/1 target); hard tasks thin (libero_spatial 9, goal 9, goal 5,
  10/8 well under target); his set also lacked libero_10 3 and 9. Compare per task, or on the tasks both sets cover.
- Run notes: the first stage-1 run (09:18-11:00) was lost: its final save died with the pod's 250 GB volume full (a
  save is 75 GB: fp32 shards + fp32 HF model) and host memory at the 503 GB limit. Rerun with space freed and 2 loader
  workers; stage 2 saved the HF model only. Cost of the loss about $18.
- Not done: success-rate and token evaluation against the baseline (PEAR protocol), the comparison itself.

## Student side-by-side quick evaluation (2026-11-29/30)

Eddy's k=1 SFT student (`eddykang06/qwen3.5-9b-pear-libero-sft`) vs the first-of-2 SFT student
(`jenniepan/qwen3.5-9b-pear-libero-sft-first2`), same recipe, on the same 80 LIBERO episodes (every task, initial
states 0-1: the all-suite teacher comparison's set), Eddy's evaluation code (main 25ccc2c: PEAR's protocol, xhigh,
256k-token budget), all 80 at once on one H200 each, identical settings. Scripts and data: `eval_quick/`; records on
the Hub (private) `jenniepan/pear-libero-student-quick-eval`; figures `figures/4-6_*` (`make_eval_figures.py`).

| | k=1 student | first-of-2 student |
|---|---|---|
| success | 40/80 | 41/80 (discordant 10 vs 11; hard tasks 0 vs 0) |
| tokens/episode, 30 episodes both solved | | median ratio 0.70x, geo-mean 0.69x, fewer in 20/30 |
| tokens/turn, 1,332 paired (episode, turn) | 4,448 | 2,819 (0.63x; 0.70x with the longest 5% capped; median 0.63x) |
| turn 0 (identical input) | 3,038 | 3,066 (1.01x) |

- Same success at ~0.7x reasoning: the first-of-2 student inherits about half of the teacher's per-turn saving
  (teacher first-of-2: 0.79x at turn 0, ~0.5x after), none at turn 0. By suite per turn: Spatial 0.55, Object 0.46,
  Long 0.49, Goal 1.09.
- Failures run until the 256k-token budget is spent, so tokens/episode over all episodes measures failure, not
  concision; compare on episodes both solved. The mean over solved episodes (0.59x) rests on one episode (108k vs
  3.9k tokens; 0.80x without it): quote the median.
- Training set: 790 distinct successful episodes (783 in stage 1, 7 hard-task ones added in stage 2) vs the k=1
  student's 819. Per-task counts of the files actually trained on were not recorded here. Counting the Hub indexes on
  2026-11-29 ~23:00 UTC (successes, capped at 25 per task; ours includes episodes collected after training): non-hard
  769 (k=1: 775), the one short task being libero_10 7 (19 vs 25); hard 31 (k=1: 44), so fewer than 31 were trained on.
- Whether the hard-task data gap matters is untested: both students solved 0 of 12 hard-task episodes. All 21
  discordant episodes are non-hard.
- The ~0.7x headline (0.70x per turn with the longest 5% of turns capped) was chosen after seeing several variants
  (0.63x uncapped and by median; 0.71x tokens/episode over all 80). They agree in direction, but: one run, one sample
  per episode, turn 0 1.01x, Goal 1.09x, and 20 of 30 shorter on the solved-by-both episodes (p ~ 0.1). Turns after
  turn 0 are matched by index, not by state.
- n = 80: success is "comparable", not a measured difference (about +/-10 points).
- Run notes: RunPod containers see the host's 128-192 CPUs but cap threads (8,704 / 12,800); thread pools sized by
  nproc crashed Ray at start ("pthread_create failed") on both pods: `quick_eval.sh` caps them (speed only).

## Hard-task collection retry (2026-11-30): failed, no episodes

A fresh 1xH200 school pod (`first2-hard`, 16 vCPU, source `first2-s3`, `collect_first2/tasks4_0.json`) was launched at
about 02:08 UTC, as pod 0's host had no free GPU. Setup was done by the 03:08 check; waves wave_1_1 to at least wave_1_11
(06:08) yielded no episode (0 `.pt`, GPU 0% at each hourly sample). The school balance went from $45.11 to -$0.27.
Nothing was lost (every earlier episode was already on the Hub) and nothing was gained.

- Cause unknown: the logs were on the pod, which could not be started with a negative balance and was terminated.
  Untested differences from pod 0's working collection: NUM_CPUS=16 and thread-pool caps, 8 simulators instead of 32.
- The laptop watcher matched only thread and worker error strings, so zero output looked healthy, and its stop at $6 did
  not run in time (laptop asleep at least part of the time). No episode check was made after launch.
- Next time: require one finished trial record from a short test before leaving it running; alert when trial records
  stop growing; put the balance stop on the pod, not the laptop.

## Gap collection and retrained student (2026-11-30 to 2026-12-02)

**Gap collection** (personal pod `first2-gap`, 1xH200 24 vCPU, source `first2-s4`, `collect_first2/tasks5.json`,
`NO_DEFER=1 STORAGE_UNITS=2 LIBERO_SERVERS=10 NUM_CPUS=24`; on-pod `watchdog.sh` stopped it at its deadline):
untried initial states only, one sample per state as before. 27 trials, 10 successes: libero_10 7 8/8, libero_10 8 1/6,
libero_spatial 9 1/4, libero_goal 3 0/9. Hub: 837 successful episodes, files match the index, no state sampled twice.
Still short of the k=1 set: libero_spatial 9 (9 vs 17; all 50 states tried), libero_goal 5 (3 vs 7; all tried),
libero_goal 3 (0 vs 1). Closing them would need a second sample of failed states, which the k=1 set never took.
Cost about $30. The 16-CPU failure of the night before likely came from 6 storage units on 16 Ray CPUs (not confirmed).

**Retrained student** `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` (private, revision 3db2b2a, uploaded 07:42 UTC
Dec 2; same file set and size as the first student): `sft_first2/sft_retrain.sh` = `sft_staged2.sh` on one Hub
snapshot, so stage 2 adds no episode (808 episodes after the 25-per-task cap, 2 + 1 epochs), from Qwen3.5-9B
c202236. Pod `first2-sft-r2` (2xH200, 503 GB RAM, 400 GB disk): setup 04:24-04:53, training from 04:53, upload 07:42,
then stopped by `watch_sft.sh`; about $36. Training losses are in the pod's logs (stopped pod, not copied).
Not done: its evaluation.

**Retrained student, quick evaluation (2026-12-02, pod `first2-eval-r2`, 19:57-23:58 UTC, stopped itself; ~$22):** the
same 80 episodes and settings as the two earlier students (`eval_quick/eval_setup_r2.sh`, `go_eval_r2.sh`,
`watch_eval.sh`); records on the Hub as `sft-first2-r2`; tokens re-counted on the laptop from the Hub records with the
model's tokenizer.json (identical to the pod counts on all 1,964 turns of `sft-first2`): `eval_quick/data/sft-first2-r2.json`.

| vs Eddy's k=1 student | first-of-2 student (790 eps) | retrained first-of-2 student (808 eps) |
|---|---|---|
| success | 41 vs 40 | **50 vs 40** (only-r2 16, only-Eddy 6; exact McNemar p = 0.052) |
| hard tasks | 0/12 | 0/12 |
| tokens/episode, solved by both | median 0.70x, geo 0.69x (n=30, 20 shorter) | median 0.81x, geo 0.72x (n=34, 22 shorter) |
| tokens/turn, paired: median / sum | 0.63x / 0.63x | 0.69x / 0.93x |

By suite (successes): Spatial 17, Object 14, Goal 11, Long 8 of 20. The 0.93x sum comes from a few runaway turns of
190k-246k tokens in failed episodes (Object 4/0, Long 8/0 and 3/0, Goal 3/1). One run per student: the gain over the
first concise student may be the completed data or noise.

