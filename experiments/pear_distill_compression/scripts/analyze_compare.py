"""first2 vs full in the pipeline (scripts/collect.sh, FIRST_K=2 vs 1), paired per (suite, task, trial).
usage: python3 analyze_compare.py <runs dir with first2/ and full/>
Success from val_dumps; per-turn generated tokens from PEAR's turn records (sim/turns_*.jsonl, re-tokenized with the
tokenizer at argv[2], else characters); the race (winner vs the other sample at its abort) from sim/first_k_*.jsonl."""
import glob, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path


def episodes(run: Path) -> dict:
    out = {}
    for f in glob.glob(str(run / "val_dumps" / "*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            ep = d["extra_fields"]["episode"]
            env = ep["env"]
            key = (env["suite"], int(env["task_id"]), int(env["trial_id"]))
            out[key] = {"success": ep.get("success", d.get("score", 0) >= 1), "uid": d["uid"], "record": d}
    return out


def turn_tokens(run: Path, tokenizer=None) -> dict:
    """(suite, task, trial) -> generated tokens per turn (characters when no tokenizer), from PEAR's turn records."""
    per = defaultdict(dict)
    for f in glob.glob(str(run / "sim" / "turns_*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            env = d["env"]
            key = (env["suite"], int(env["task_id"]), int(env["trial_id"]))
            per[key][d["turn"]] = len(tokenizer.encode(d["text"])) if tokenizer else len(d["text"])
    return {k: [v[t] for t in sorted(v)] for k, v in per.items()}


def main(root: str) -> None:
    root = Path(root)
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(sys.argv[2]) if len(sys.argv) > 2 else None
    except Exception:
        pass
    unit = "tokens" if tok else "chars"
    A, F = episodes(root / "first2"), episodes(root / "full")
    TA, TF = turn_tokens(root / "first2", tok), turn_tokens(root / "full", tok)
    keys = sorted(set(A) & set(F))
    print(f"paired episodes: {len(keys)} (first2 {len(A)}, full {len(F)}); unit: {unit}")
    by_suite = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])  # n, succ F, succ A, tok F, tok A, turns F, turns A
    for k in keys:
        a, f = A[k], F[k]
        ta, tf = TA.get(k, []), TF.get(k, [])
        row = by_suite[k[0]]
        for i, v in enumerate([1, f["success"], a["success"], sum(tf), sum(ta), len(tf), len(ta)]):
            row[i] += v
        if f["success"] != a["success"]:
            print(f"  {k}: full {'S' if f['success'] else 'F'} {sum(tf)} {len(tf)}t | first2 {'S' if a['success'] else 'F'} {sum(ta)} {len(ta)}t")
    tot = [0] * 7
    for s, r in sorted(by_suite.items()):
        tot = [x + y for x, y in zip(tot, r)]
        print(f"{s:15s} n={r[0]:3d} success full {r[1]}/{r[0]} first2 {r[2]}/{r[0]}  {unit} first2/full {r[4]/max(1,r[3]):.2f}"
              f"  turns {r[5]} -> {r[6]}  per-turn {r[3]/max(1,r[5]):.0f} -> {r[4]/max(1,r[6]):.0f}")
    print(f"{'ALL':15s} n={tot[0]:3d} success full {tot[1]}/{tot[0]} first2 {tot[2]}/{tot[0]}  {unit} first2/full "
          f"{tot[4]/max(1,tot[3]):.2f}  turns {tot[5]} -> {tot[6]}")
    # the race itself: winner vs the other sample at its abort
    L = [json.loads(l) for f in glob.glob(str(root / "first2" / "sim" / "first_k_*.jsonl")) for l in open(f)]
    raced = [l for l in L if l.get("others")]
    if raced:
        # losers that ran to completion (verl's abort was a no-op before opd.vllm_abort) give their full length;
        # aborted ones a lower bound
        done = [l for l in raced if not l["others_aborted"][0]]
        ab = [l for l in raced if l["others_aborted"][0]]
        print(f"race: {len(L)} turns ({len(done)} loser completed, {len(ab)} loser aborted)")
        for name, group in (("completed", done), ("aborted", ab)):
            if group:
                w, o = [l["tokens"] for l in group], [l["others"][0] for l in group]
                print(f"  {name:9s}: winner <= loser {sum(a <= b for a, b in zip(w, o))}/{len(group)}; median winner "
                      f"{st.median(w):.0f}, loser {st.median(o):.0f}; sum winner/loser {sum(w)/sum(o):.2f};"
                      f" winner/mean(both) {sum(w)/(sum(w)/2+sum(o)/2):.2f}")

if __name__ == "__main__":
    main(*sys.argv[1:2])
