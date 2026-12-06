PEAR's per-episode teacher results, from the authors (Sakits) on mit-han-lab/pear issue #27, 07:37 Dec 6 2026:
https://github.com/user-attachments/files/35932085/libero_episode_results.zip (checksum in SHA256SUMS). Five JSONL files,
one row per episode ({suite, task_id, trial_id[, perturbation | category], success}): LIBERO xhigh (2,000), low runs 1
and 2 (2,000 each), LIBERO-Pro xhigh (8,000: lan, object, swap, task) and LIBERO-Plus xhigh (10,030). They reproduce
the paper's numbers. summary-our-sets.json: main's opd.report summary (code 4638640) of each on our evaluation
episodes (libero_every5, libero_pro_every20, libero_plus_every20), missing 0 for every file.
