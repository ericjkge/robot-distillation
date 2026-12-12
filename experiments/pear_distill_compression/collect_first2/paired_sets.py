"""The two SFT sets of the reasoning-compression comparison, from the Hub indexes: for each task, up to N first-of-2
successes (jenniepan/qwen3.8-27b-pear-libero-rollouts-first2) whose initial state Eddy's k=1 teacher also solved
(eddykang06/qwen3.8-27b-pear-libero-rollouts), and his episodes on the same states. Same tasks, same initial states,
same count: the sets differ only in first-of-2.   python paired_sets.py <first2 index.jsonl> <k1 index.jsonl> <out.json> [--per-task 25]"""
import argparse, json
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("first2"); ap.add_argument("k1"); ap.add_argument("out")
ap.add_argument("--per-task", type=int, default=25); a = ap.parse_args()
def ok(path, src=None):
    d = {}
    for l in open(path):
        x = json.loads(l)
        if x["success"] and (src is None or x["source"].startswith(src)):
            d.setdefault((x["suite"], x["task_id"], x["trial_id"]), x["episode"])
    return d
f2, k1 = ok(a.first2, "first2"), ok(a.k1)
by_task = defaultdict(list)
for key in sorted(set(f2) & set(k1)):
    by_task[key[:2]].append(key)
pairs = [k for t in sorted(by_task) for k in by_task[t][: a.per_task]]
json.dump({"first2": [f2[k] for k in pairs], "k1": [k1[k] for k in pairs], "states": pairs}, open(a.out, "w"))
print(f"{len(pairs)} paired episodes over {len(by_task)} tasks ({len(f2)} first-of-2 successes, {len(set(f2) - set(k1))} on states k=1 did not solve)")
