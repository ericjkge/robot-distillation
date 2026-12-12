# Lead notes: on-policy-distillation

0. **Evaluate Jennie's raced SFT** (the human, Dec 5 14:15). Model
   `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` (public), pinned to
   revision ded568c4 (weights from 3db2b2aa, Dec 2; final, two-stage 2 + 1
   epochs on 808 raced episodes). Run exactly the SFT 9B's accuracy evaluation:
   `configs/episodes/libero_every5.json`, code afc54e3, `eval/accuracy.sbatch`,
   `configs/models/qwen3_5_9b.sh`, same shards, same precision as SFT (its
   config.json says bfloat16 but the weights are fp32: serve them as SFT's
   were served, and say which in your note). Queue it now so it gains age
   priority. **As soon as possible** (the human, Dec 5 14:20): its jobs go to
   the top of our pending queue (`scontrol top`), ahead of the OPD step-30
   evaluation and pending teacher jobs; running jobs are left alone. **No new
   `gpu`-partition jobs** for now (the human's fair share is shared with
   other projects): `gpu_requeue`/`gpu_quad` only; the `gpu` jobs already
   queued may stay. Log it in the run log like SFT's, with the
   per-suite tally, and compare it to SFT's 214/400 (53.5%) on the same
   episodes. Jennie's own quick eval (80 episodes, 50/80 vs SFT 40/80) is in
   `jenniepan/pear-libero-student-quick-eval`, for reference only.
1. **Teacher evals.** The 8 `learned-hierarchy` jobs the lead held were
   released at the human's request (Dec 5 14:25); the per-user GPU-minute cap
   will close `gpu` again as they start. No new `gpu` jobs (item 0).
2. **Move into `interns/`.** As soon as no queued or running job reads the
   `research/` paths, move the note and run log into `interns/` in one commit
   and point the scripts at `interns/bin/submit` (`interns/README.md`).
3. **Checkpoint choice.** Fixed update count, not validation score (done).
4. **Perturbation evals, queue all now** (the human, Dec 5 20:45: "queue
   everything and try to get it to run asap"). Four models × two benchmarks:
   - **Models.**
     - Teacher at xhigh, the template's default.
     - Teacher at low, `+data.apply_chat_template_kwargs.reasoning_effort=low`.
     - SFT 9B.
     - Jennie's first2-r2 SFT (ded568c4).

     Same model files, weights and precision as their LIBERO runs (item 0).
     **Not OPD step 30** (the human, Dec 5): don't queue its perturbation evals until the human says so.
   - **Benchmarks.** `BENCH=libero_pro` (480 episodes) and
     `BENCH=libero_plus` (503), each on its default episode file from main
     **4638640** (`configs/episodes/libero_pro_every20.json`,
     `libero_plus_every20.json`). Pin that commit for these runs. Nothing else
     changes: PEAR's protocol, 256k tokens, `scripts/eval.sh`.
     `tests/test_eval_protocol.py` covers it, and the README on main
     describes it.
   - **Install first.** Install the simulators into your `WORK_DIR` with a
     CPU job: `bash third_party/pear/scripts/install.sh libero_pro`, then
     `libero_plus`, which brings ImageMagick. Before queueing GPU work, run
     one CPU smoke episode per benchmark if PEAR offers one.
   - **Queue.**
     - Order: in the pending queue, behind the LIBERO jobs already there:
       SFT 9B, teacher xhigh, first2-r2, teacher low. Within each model, Pro
       before Plus.
     - Partitions: `gpu_requeue`/`gpu_quad` only, no new `gpu` jobs.
     - Shards: resumable (`python -m opd.episodes ... --shard i/n`), relaying
       as your LIBERO jobs do, filling every free slot under the 16-job cap.
     - Run directories: one per model and benchmark, e.g.
       `runs/perturbation-4638640/<bench>/<model>`.
   - **Score.** `python -m opd.report summary <run dir> --episodes <the
     episode file> --tokenizer ...`.
     - LIBERO-Pro: `success_rate`.
     - LIBERO-Plus: `full_suite_rate`, the size-weighted, unbiased bulk
       score.
     - Count a score only when `missing` is 0.

     Log each in the run log with the episodes and the commit.
   - **Report in your note.** The queue plan with estimated start and finish
     per model, and what limits it (slots, partitions, the GPU-minute cap).
     The human is looking for more compute (Kempner, Modal), so say early
     which runs O2 can't finish by Dec 10.
5. **Stop the OPD step-30 LIBERO evaluation** (the human, Dec 5). Cancel its
   jobs (61906049–50, and any queued or relaying successors) and requeue none.
   Leave its partial records where they are. Give the freed slots to the
   perturbation evals (item 4). Don't evaluate step 30 on anything unless the
   human asks.
6. **More capacity, guarded fair share** (the human, Dec 5 21:55: lift the job
   cap and allow the other partitions, without tanking fair share). The cap is
   now **32** jobs per direction (`interns/ri.conf`). Item 0's "no new `gpu`"
   rule is lifted, within these limits:
   - **Partitions.** Submit the waiting perturbation jobs (item 4's order) on
     `gpu_requeue` and `gpu_quad`, and `gpu` within its floor below.
     - BF16-capable cards only: L40S, A40, A6000, A100. Not RTX 8000 or V100.
     - Put the long teacher-xhigh and first2-r2 shards on `gpu_quad`, which is
       never preempted.
   - **Fair-share floor.** Check `sshare -U -u $USER` (FairShare; 0.189 at
     21:50 Dec 5) before each batch of submissions:
     - **New `gpu` jobs only while FairShare ≥ 0.15.**
     - **No new jobs on any partition below 0.10.** Running jobs are left
       alone.
     - Log FairShare in your note with each batch.
     - If it drops below 0.12, tell the lead in your note.
   - Don't re-add the OPD step-30 evaluation (item 5).
7. **OPD from first2-r2 on O2's A100s, now** (the human, Dec 6 08:40: "run as
   much as you can starting now"). The brief now covers it (OPD from Jennie's
   compressed SFT).
   - **Model.** Student `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2` at
     ded568c4 (already in `$RI_SCRATCH/models/sft-9b-first2-r2`, served as on
     LIBERO).
   - **Settings identical to the other OPD runs.**
     - Main's `scripts/cannon/settings/opd-9b-a100.env` layout: 3 machines × 4
       A100 80 GB; trainer 4, teacher 4 (two TP2 replicas), rollout 4.
     - Batch 32, lr 1e-6, k1, on-policy only, validation every 10, the −20
       teacher floor (main's masked k1 + patch 0046).
     - Train episodes: 4 suites × 10 tasks × initial states 0–39, as Sophie's
       run.
     - Changes, and only these: `STEPS=100` (the human, Dec 6: 100 updates in
       total is the goal), and `trainer.save_freq=1` so a preemption loses at
       most one update. Keep `trainer.max_actor_ckpt_to_keep` so that update
       30 stays on disk.
     - Code: a pinned main commit.
   - **Placement.** One-machine jobs through `scripts/ray_job.sh` (O2 allows
     one node per job), with `--gres=gpu:a100:4` on 80 GB nodes:
     - the trainer on `gpu_quad`'s A100 node, which never preempts, if it
       starts sooner;
     - otherwise all three on `gpu_requeue` (3 such nodes).
   - **Slots.** These 3 jobs come first: free 3 slots now by cancelling the
     newest pending (never running) perturbation jobs; they come back through
     the loop. OPD jobs are exempt from the fair-share floor once running
     (log FairShare as usual).
   - **Checkpoints.** Two fixed counts, never chosen by validation score:
     - **Update 30,** evaluated as soon as it exists, for the Dec 11 report.
       If it isn't reached by Dec 9 08:00, take the last checkpoint by the
       clock.
     - **Update 100,** the run's end, evaluated when reached.
     - Keep both (copy update 30 aside before rotation deletes it).
   - **Log.** Per-update time (the first update is O2's first OPD run: report
     time, memory and finite losses as soon as it lands), GPU-hours, and
     upload the update-30 and update-100 checkpoints to
     `eddykang06/qwen3.5-9b-pear-libero-opd-compressed`.
   - **Then.** Evaluate it on `libero_every5` exactly as SFT, top of the
     queue.
8. **OPD from SFT continues on Cannon** (the human, Dec 6). The Cannon run
   from our SFT (Sophie's step 30 → 100, main's `opd-9b-a100.env`) is running
   now. Don't start another OPD-from-SFT run. When its update-100 checkpoint
   lands on the Hub, evaluate it on `libero_every5` exactly as SFT (top of the
   queue), then LIBERO-Pro and LIBERO-Plus.
   **Dec 11 fallback** (the human, Dec 6): if update 100 isn't evaluated by
   Dec 10, evaluate the latest Hub checkpoint by the clock instead, and log
   its update count with the result.
9. **Full eval suite on OPD-from-SFT update 100, now** (the human, Dec 7
   10:15). Cannon's `step-100` (`eddykang06/qwen3.5-9b-pear-libero-opd`,
   commit 1c4f73cd) is OPD from our SFT (a6fbd17, per the handoff's
   `student.revision`). It is the 9B-SFT-OPD row.
   - **Benchmarks.** LIBERO accuracy keeps running. Queue **LIBERO-Pro and
     LIBERO-Plus now**, in parallel, not after LIBERO.
   - **Setup.** Same model files and precision as 9B-SFT; main 4638640's
     episode files and code; run directories
     `runs/perturbation-4638640/<bench>/opd-9b-sft-step100`.
   - **Order.** First in the loop's order: ahead of the 9B-SFT and first2-r2
     perturbation jobs.
   - **Not speed:** that's the teammate's.
10. **OPD from first2-r2 is dropped** (the human, Dec 9 02:10: "no way this
    runs"). The lead cancelled its 3 pending jobs (trainer, teacher, rollout).
    Don't resubmit it. Item 7 is closed. Its freed slots go to the
    perturbation evals.
11. **Modal pilot: PEAR's H100 kernels on the 9B** (the human, Dec 9). Check
    that `GPU=h100` works for the student before every speed eval uses it.
    - **Setup.** Modal (profile `sitan-chen-cs`), 1× H100 80GB per container,
      main 82d6c91's speed eval (`SPEED=1`, TP1), the 9B-SFT model file
      unchanged. Keep the Modal launcher minimal; the full speed evals will
      reuse it.
    - **Episodes.** 4 from `libero_speed80.json`, one per suite (state 0),
      run twice in parallel containers: `GPU=h100` and `GPU=generic`.
    - **Pass.** The h100 server starts on the 9B; all 4 episodes finish
      without errors; `opd.report speed` reads every timing field; thinking
      tokens per round and actions look like generic's (no degenerate
      output); decode tok/s at least generic's.
    - **Budget.** About $10–15; stop at $25 and report.
    - **Report.** Pass or fail, decode tok/s and tokens per round for both
      profiles, wall-clock and cost. On a pass, `GPU=h100` becomes the one
      profile for every speed eval (the human); on a fail, `generic` for all.
12. **Job cap 48** (the human, Dec 9 12:10). `MAX_JOBS` is 48 in
    `interns/ri.conf`, so everything can finish by Dec 11. Fill the 16 new
    slots now, in this order: SFT-OPD Pro and Plus, then 9B-SFT Pro and Plus,
    then compressed. Item 6's fair-share floors still apply; big_things stays
    paused.
13. **`gpu_quad` too** (the human, Dec 9 13:05). Give every pending
    perturbation job all three partitions (`scontrol update JobId=…
    Partition=gpu,gpu_quad,gpu_requeue`, QoS `gpuquad_qos` where needed),
    so each starts on whichever frees first; new jobs the same. Order as
    item 12. Item 6's floor still applies: at < 0.15 new jobs and pending
    ones drop back to `gpu_requeue` only. Report the FairShare and jobs
    started within an hour.
14. **Speed eval fixed on main** (PR #18, merged; main eed095b). Rebuild the Modal
    image at eed095b and rerun the pilot's generic check on 1 episode (~$3):
    pass if it finishes and `opd.report speed` gives decode tok/s, tokens and
    time per episode. Drop the `seqs_per_agent_worker` workaround from
    `modal/speed.py` (main has it now). `GPU=generic` for every speed eval.
15. **Shorter jobs for backfill** (the human, Dec 9 19:30). Nothing has
    started since 15:00 (all pending on Priority, estimate Dec 13), while
    O2 has free L40S/A40 slots that 24 h jobs can't backfill into. Cancel
    and resubmit every pending perturbation job with `--time=4:00:00`,
    `--mem=64G` (peak RSS ~45 GB), still 11 CPUs and all three partitions,
    excluding RTX 8000 and V100 nodes (sm < 8.0). Everything else is
    unchanged: model files, code 4638640, episode files, run dirs; jobs
    resume from recorded episodes. Same order as item 12. Report how many
    start within 2 h.
16. **Excluded L40S nodes** (lead, Dec 9 22:00). The Pro jobs exclude
    `compute-g-17-169` (gpu, gpu_quad) and `compute-gc-17-242` (gpu_requeue),
    both L40S 48 GB. A fresh 4 h job on gpu_quad is estimated for Dec 10
    16:00 on compute-g-17-166, while ours say Dec 13. Drop those two from
    the exclusion unless a job failed there (say which, if so); keep RTX
    8000, V100, MIG and RTX 6000 excluded. Report the new start estimates.
17. **Keep SFT-OPD Pro running** (the human, Dec 10 04:10). Its 5 running
    4 h jobs end ~07:00. Now: submit 5 replacement SFT-OPD Pro jobs with
    `--time=12:00:00` (gpu_quad, same 64G/11 CPUs/exclusions) so they queue
    before the expiry, and set its 3 pending jobs to 12 h too (cancel and
    resubmit). Resumes skip recorded episodes, so overlap is harmless.
    9B-SFT and compressed Pro stay as they are. Report starts.
18. **Three-way Pro split, no overlap** (the human, Dec 10 14:10). One owner
    per shard (8 shards of 60 per model, `libero_pro_every20.json`, code
    4638640, `GPU=generic`):
    - **O2:** SFT-OPD shards 0-4 only. Keep their running jobs; queue 12 h
      replacements for 0-4 now so they wait before the ~midnight expiry.
      Cancel every pending 9B-SFT and compressed Pro job, and stop
      submitting them. Shards 5-7 of SFT-OPD: cancel pending jobs for them
      now; shard 5's running job keeps going until the teammate starts
      shard 5, then cancel it (the lead will say).
    - **Modal, $100 hard cap:** 9B-SFT Pro, all remaining (169). Copy O2's
      9B-SFT Pro records to the volume first so only missing episodes run;
      go shard by shard; at $100 stop and report which shards are done and
      which are untouched (those go to the teammate). Report spend every
      2 h.
    - **Teammate:** SFT-OPD shards 5-7, then compressed. The lead hands
      them O2's shard-5 records.
    At the end, merge per model; done = `opd.report` missing 0.
19. **Modal: finish 9B-SFT Pro** (the human, Dec 10 ~14:30, in the lead
    session: "we can go over the cap a little bit. but we need 9B SFT to
    finish on modal."). Run 9B-SFT Pro shards 4-7 (169 left) to completion
    on Modal, starting from O2's records. Soft cap $100, hard stop $150;
    report spend every 2 h. Use a plainly named environment
    (`test`, the human Dec 10), not the NRFM one. Same code 4638640, episode
    file, checkpoint 82a14d6a, `GPU=generic`, H100 pinned.
20. **SFT-OPD Pro shards 0-4 on Modal, now** (the human, Dec 11 ~11:50).
    Modal environment `test`. Minimal cost: one H100 per shard (5
    containers), no extra splitting. First cancel O2's SFT-OPD Pro jobs
    (3 running on shards 0-2, 2 pending for 3-4) and stop the manager from
    resubmitting them; then copy O2's shard 0-4 records to the volume so
    only the 86 missing run (19/15/20/14/18). Same code 4638640, episode
    file, step-100 at 1c4f73cd, `GPU=generic`. Hard stop $80. Copy the
    records back when done. Shards 5-7 are done by the teammate (merge
    separately; O2's shard-5 records are dropped).
21. **Audit of `promising` (lead, Dec 11 19:20).** Numbers verified
    independently from the records: LIBERO OPD 235/400 vs SFT 214/400
    (SFT = O2 221 + Modal 300, 121 overlapping and identical), 54 vs 33,
    McNemar p 0.031; LIBERO-Pro 233 vs 215, 63 vs 45, p 0.101; missing 0
    everywhere. Two fixes before the status stands:
    - **Claim:** "at less time per episode than the teacher" is not
      supported. Uncapped OPD is slower (12.6 vs 10.6 min on the H200
      speed set); only OPD with the 16,384-token thinking cap is faster
      (9.9 min, 61.50%). Either drop the time clause or state it for the
      capped variant, citing main's RESULTS.md.
    - **Caveat:** 320 of the 400 LIBERO episodes use initial states in
      OPD's training pool (states 0-39), so the LIBERO gain is mostly
      in-distribution; LIBERO-Pro's +3.75 is not significant. Say both
      in the result line.
22. **Thinking-cap demo episodes on Modal, now** (the human, Dec 11 ~21:00,
    for the project page's episode viewer). Modal environment `test`, app
    name `test`. SFT-OPD step-100 (1c4f73cd) with `THINK_CAP=16384`
    (main's scripts/eval.sh), code: current main, `GPU=generic`, 1 H100,
    LIBERO, these 4 episodes where uncapped OPD ended at the budget:
    libero_object task 1 trial 30; libero_object task 2 trial 20;
    libero_spatial task 9 trial 10; libero_goal task 0 trial 0.
    Record to O2 runs/demo-thinkcap/opd-9b-sft-step100-think16k (val_dumps
    with full input/output and actions, as the LIBERO eval). Hard stop $25.
    Not a result: demo only.
23. **More thinking-cap demo episodes, now** (the human, Dec 11 ~23:00:
    "I need an episode where the cap fires and the episode succeeds").
    Same setup as item 22 (Modal env and app `test`, SFT-OPD step-100,
    THINK_CAP=16384, current main, GPU=generic, 1 H100, 8 at once), on 16
    more episodes where uncapped OPD ended at the budget, one per task:
    libero_goal t0 s5, t2 s0, t3 s0, t4 s20, t5 s0, t6 s5, t8 s0, t9 s5;
    libero_object t0 s20, t1 s15, t3 s20, t4 s25, t7 s25;
    libero_spatial t0 s0, t4 s10, t6 s35.
    Same run dir (runs/demo-thinkcap/opd-9b-sft-step100-think16k), full
    copy with sim/. Hard stop $30. Report as soon as any episode both
    succeeds and has a capped round (the cap sentence in its output).
