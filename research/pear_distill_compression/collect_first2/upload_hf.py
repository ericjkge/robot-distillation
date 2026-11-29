"""Streams a pod's first-of-2 collection to the Hub dataset in the layout of Eddy's rollouts
(eddykang06/qwen3.8-27b-pear-libero-rollouts): <suite>/episodes/<uid>.pt for every success (the SFT tensors),
<suite>/records/<source>.jsonl with every episode's record (val_dumps line, failures included), and index.jsonl
(one row per episode over every source on the Hub) rebuilt after each upload. Runs every PERIOD seconds until
/workspace/STOP_UPLOAD exists, then does a final pass.   python upload_hf.py <repo> <source> [period]"""
import json, os, sys, time
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

repo, source = sys.argv[1], sys.argv[2]
period = int(sys.argv[3]) if len(sys.argv) > 3 else 600
runs = Path(os.environ.get("RUNS", "/workspace/w/runs"))
state = Path(os.environ.get("UPLOAD_STATE", "/workspace/uploaded.txt"))
STOP = Path(os.environ.get("STOP_FILE", "/workspace/STOP_UPLOAD"))
TOKEN = Path(os.environ.get("HF_TOKEN_FILE", "/workspace/hf_token"))
api = HfApi()


def refresh_api():
    """the token file is refreshed from the laptop (an OAuth token expires): re-read it every pass"""
    global api
    api = HfApi(token=TOKEN.read_text().strip() if TOKEN.exists() else None)
done = set(state.read_text().split()) if state.exists() else set()


def local_records():
    out = {}
    for dump in sorted(runs.glob("*/val_dumps/*.jsonl")):
        for line in dump.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line still being written
                continue
            pt = dump.parent.parent / "episodes" / f"{r['uid']}.pt"
            out[r["uid"]] = (r, pt if pt.exists() else None)
    return out


def rebuild_index():
    files = [f for f in api.list_repo_files(repo, repo_type="dataset") if "/records/" in f and f.endswith(".jsonl")]
    rows = []
    for f in files:
        suite, src = f.split("/")[0], Path(f).stem
        for line in Path(hf_hub_download(repo, f, repo_type="dataset", force_download=True)).read_text().splitlines():
            r = json.loads(line)
            env = r["extra_fields"]["episode"]["env"]
            ep = f"{suite}/episodes/{r['uid']}.pt" if r.get("_episode") else None
            rows.append({"suite": suite, "task_id": int(env["task_id"]), "trial_id": int(env["trial_id"]),
                         "success": ep is not None, "num_turns": r.get("num_turns"), "uid": r["uid"],
                         "source": src, "episode": ep})
    rows.sort(key=lambda x: (x["suite"], x["task_id"], x["trial_id"], x["source"]))
    body = "".join(json.dumps(x) + "\n" for x in rows).encode()
    api.create_commit(repo, repo_type="dataset", operations=[CommitOperationAdd("index.jsonl", body)],
                      commit_message=f"index: {sum(x['success'] for x in rows)} episodes of {len(rows)} trials")


def upload_once():
    refresh_api()
    recs = local_records()
    new = [u for u in recs if u not in done]
    if not new:
        return 0
    ops, by_suite = [], {}
    for uid, (r, pt) in recs.items():
        suite = r["extra_fields"]["episode"]["env"]["suite"]
        r = dict(r, _episode=pt is not None)
        by_suite.setdefault(suite, []).append(r)
        if uid in new and pt is not None:
            ops.append(CommitOperationAdd(f"{suite}/episodes/{uid}.pt", str(pt)))
    for suite, rs in by_suite.items():
        body = "".join(json.dumps(r) + "\n" for r in rs).encode()
        ops.append(CommitOperationAdd(f"{suite}/records/{source}.jsonl", body))
    n_pt = sum(1 for o in ops if o.path_in_repo.endswith(".pt"))
    api.create_commit(repo, repo_type="dataset", operations=ops,
                      commit_message=f"{source}: +{n_pt} episodes, {len(new)} new records")
    done.update(new)
    state.write_text("\n".join(sorted(done)))
    rebuild_index()
    return n_pt


while True:
    stop = STOP.exists()
    try:
        n = upload_once()
        print(time.strftime("%H:%M:%S"), f"uploaded {n} episodes; {len(done)} records total", flush=True)
    except Exception as e:  # retried next period (a token refresh, a Hub hiccup)
        print(time.strftime("%H:%M:%S"), "UPLOAD_ERROR", repr(e)[:300], flush=True)
        if stop:
            time.sleep(30)
            continue
    if stop:
        print("UPLOAD_FINAL_DONE", flush=True)
        break
    time.sleep(period)
