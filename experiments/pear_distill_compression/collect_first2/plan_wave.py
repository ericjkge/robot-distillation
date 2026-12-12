"""Next wave of a pod's collection, matched to Eddy's SFT set (Hub eddykang06/qwen3.8-27b-pear-libero-rollouts): each
task [suite, task, keep, trials] is done once it has `keep` saved episodes (successes; keep = min(25, his successes on
the task)) or has run all its `trials` (his successful initial states first, then the ones he did not run, then his
failures; at most 50). Waves fill tasks evenly: wave w aims every task at min(keep, STEP * w) successes, so a
collection stopped early is still balanced over tasks. Counts every run under <runs dir>, and the rows of first-of-2
sources in an optional Hub index.jsonl (a later round resumes from the dataset); writes the next episode list or exits
1 when every task is done.   python plan_wave.py <tasks.json> <runs dir> <out.json> <wave> [index.jsonl]"""
import json, math, os, sys
from collections import Counter
from pathlib import Path

STEP = 5
tasks = json.loads(Path(sys.argv[1]).read_text())
runs, out, wave = Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
ran, kept = {}, Counter()
for dump in runs.glob("*/val_dumps/*.jsonl"):
    for line in dump.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        env = r["extra_fields"]["episode"]["env"]
        key = (env["suite"], int(env["task_id"]))
        if int(env["trial_id"]) not in ran.setdefault(key, set()):
            ran[key].add(int(env["trial_id"]))
            kept[key] += (dump.parent.parent / "episodes" / f"{r['uid']}.pt").exists()
INDEX = sys.argv[5] if len(sys.argv) > 5 else "/workspace/hub_index_auto.jsonl"
if len(sys.argv) <= 5:  # no index given: fetch the Hub one, so other pods' trials of a task are not run again
    try:
        import urllib.request
        req = urllib.request.Request("https://huggingface.co/datasets/jenniepan/qwen3.8-27b-pear-libero-rollouts-first2/"
                                     "resolve/main/index.jsonl", headers={"Authorization": "Bearer " + Path(
                                         "/workspace/hf_token").read_text().strip()})
        Path(INDEX).write_bytes(urllib.request.urlopen(req, timeout=60).read())
    except Exception as e:
        print("hub index fetch failed:", e, file=sys.stderr)
if Path(INDEX).exists():
    for line in Path(INDEX).read_text().splitlines():
        x = json.loads(line)
        key = (x["suite"], x["task_id"])
        if x["source"].startswith("first2") and x["trial_id"] not in ran.setdefault(key, set()):
            ran[key].add(x["trial_id"])
            kept[key] += bool(x["success"])
try:  # a run's sessions (8 per GPU replica) six times over: a smaller wave pulls in the next waves' targets, so the
    # stragglers that end a run (failures run to the turn limit) are a small share of it
    import subprocess
    GPUS = max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("\n")) - 1)
except Exception:
    GPUS = 1
MIN_EPISODES = 48 * GPUS
# the tasks the teacher fails at least half the time on Eddy's run (his successes / runs): costly per kept episode, so
# planned only once every other task of the pod is done
HARD = {("libero_spatial", 9), ("libero_goal", 3), ("libero_goal", 5), ("libero_goal", 9), ("libero_10", 5),
        ("libero_10", 8)}


def finished(suite, task, keep, trials):
    return kept[(suite, task)] >= keep or not [t for t in trials if t not in ran.get((suite, task), set())]


easy_left = not os.environ.get("NO_DEFER") and any(not finished(*t) for t in tasks if (t[0], t[1]) not in HARD)


def plan(ahead):
    specs, tally, all_done = [], [], True
    for suite, task, keep, trials in tasks:
        if easy_left and (suite, task) in HARD:
            all_done = all_done and finished(suite, task, keep, trials)
            tally.append(f"{suite[7:]}{task}:later")
            continue
        key = (suite, task)
        done = ran.get(key, set())
        tally.append(f"{suite[7:]}{task}:{kept[key]}/{len(done)}(of {keep})")
        left = [t for t in trials if t not in done]
        if kept[key] >= keep or not left:
            continue
        all_done = False
        target = min(keep, STEP * (wave + ahead))
        if kept[key] >= target:
            continue
        p = (kept[key] + 4 * 0.85) / (len(done) + 4)  # the teacher's rate on his successful states, a prior of 4 trials
        n = max(1, math.ceil((target - kept[key]) / max(p, 0.1)))
        specs.append({"suite": [suite], "task_id": [task], "trial_id": sorted(left[:n])})
    return specs, tally, all_done


for ahead in range(11):
    specs, tally, all_done = plan(ahead)
    if all_done or sum(len(s["trial_id"]) for s in specs) >= MIN_EPISODES:
        break
print(f"wave {wave}:", " ".join(tally), f"| next: {sum(len(s['trial_id']) for s in specs)} episodes", flush=True)
if all_done:
    sys.exit(1)
out.write_text(json.dumps({"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite", "env": specs}))
