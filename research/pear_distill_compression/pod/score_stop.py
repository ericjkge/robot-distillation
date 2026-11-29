"""E1: is the teacher's own stop signal a safe place to cut reasoning?

Teacher: PEAR LIBERO_only. Data: recorded PEAR rounds (14 LIBERO episodes).
Phase A (all rounds whose thinking closes): teacher-force the round under the xhigh and the medium system prompt, with
  top-20 logprobs at every position of the round; record p_stop(t) = P(</think> | prefix up to t) at every thinking
  position (0 if </think> is outside the top 20), plus token texts (to cut at token boundaries).
Phase B (the 55 X2 rounds): cut the recorded thinking at a rule's position, close it with "\n</think>", and sample the
  teacher's answer 4 times (T=1, top-p 0.95, as PEAR). Arms:
    full            : no cut (the reference: same recorded thinking, regenerated answer)
    stop_{sig}_{tau}: first thinking position with p_stop >= tau under signal sig (xhigh or medium), tau in 0.05/0.2
    budget_{arm}    : a global token budget B (same B for every round) that keeps the same total thinking tokens over
                      the 55 rounds as stop arm `arm`; each round is cut at min(len, B)
  Rules that never fire leave the round uncut (identical to full).
Outputs results/stop_A.jsonl and results/stop_B.jsonl. Resumable."""
import argparse, json, re, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/workspace")
from replay_bench import context  # noqa: E402
from run_episodes import Template  # noqa: E402

JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
TAUS = (0.05, 0.2)


def post(url, body):
    req = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def ctx_len(url, text, images):
    return post(url, {"text": text, "image_data": images, "sampling_params": {"max_new_tokens": 1, "temperature": 0}})["meta_info"]["prompt_tokens"]


def stop_profile(url, ctx, gen, images, think_end_id):
    """Thinking tokens of the round (texts) and p_stop before each of them, plus p_stop at the recorded </think>."""
    n = ctx_len(url, ctx, images)
    m = post(url, {"text": ctx + gen, "image_data": images, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                   "return_logprob": True, "logprob_start_len": max(0, n - 4), "top_logprobs_num": 20,
                   "return_text_in_logprobs": True})["meta_info"]
    lp, top = m["input_token_logprobs"], m["input_top_logprobs"]
    toks, ps = [], []
    i = n - max(0, n - 4)  # first generated token: absolute position n (the context's own tokens come before)
    while i < len(lp):
        tid, t = lp[i][1], lp[i][2]
        p = next((pow(2.718281828459045, l) for l, j, _ in (top[i] or []) if j == think_end_id), 0.0)
        if tid == think_end_id:
            return toks, ps, p
        toks.append(t); ps.append(p); i += 1
    return toks, ps, None


def answer_samples(url, text, images):
    sp = {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 1024, "skip_special_tokens": False, "n": 4}
    outs = post(url, {"text": text, "image_data": images, "sampling_params": sp})
    outs = outs if isinstance(outs, list) else [outs]
    res = []
    for o in outs:
        b = JSON_BLOCK.findall(o["text"])
        try:
            a = json.loads(b[-1]) if b else None
        except Exception:
            a = None
        res.append(a)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--results", default="/workspace/results/dflash2_main")
    ap.add_argument("--rounds", default="/workspace/frontier.jsonl", help="X2 output: the rounds of phase B")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    tok = json.loads(Path("/workspace/models/pear/tokenizer.json").read_text())
    think_end_id = next(t["id"] for t in tok["added_tokens"] if t["content"] == "</think>")
    T = {"xhigh": Template("/workspace/models/pear", "xhigh"), "medium": Template("/workspace/models/pear", "medium")}
    res = Path(a.results); outA = Path("/workspace/results/stop_A.jsonl"); outB = Path("/workspace/results/stop_B.jsonl")
    eps = {p.stem: [r for r in map(json.loads, p.open()) if r.get("generated")] for p in res.glob("libero_*.jsonl")}
    lock = threading.Lock()

    # ---- phase A
    doneA = {(d["ep"], d["round"]) for d in map(json.loads, outA.open())} if outA.exists() else set()
    jobs = [(ep, r) for ep, rows in sorted(eps.items()) for r in range(len(rows))
            if "</think>" in rows[r]["generated"] and all("</think>" in x["generated"] for x in rows[:r]) and (ep, r) not in doneA]

    def runA(ep, r):
        rows = eps[ep]; g = rows[r]["generated"]; rec = {"ep": ep, "round": r}
        for sig, tm in T.items():
            ctx, images = context(rows, r, res / "frames" / ep, tm)
            toks, ps, pend = stop_profile(a.url, ctx, g, images, think_end_id)
            rec[sig] = {"p": [round(x, 5) for x in ps], "p_end": pend}
            rec["toks"] = toks
        rec["aligned"] = "".join(rec["toks"]).strip() == g.split("</think>", 1)[0].strip()
        with lock:
            with outA.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        print("A", ep, r, len(rec["toks"]), rec["aligned"], flush=True)

    with ThreadPoolExecutor(a.threads) as ex:
        for f in [ex.submit(runA, *j) for j in jobs]:
            try:
                f.result()
            except Exception as e:
                print("ERR A", repr(e), flush=True)
    print("PHASE_A_DONE", flush=True)

    # ---- phase B
    A = {(d["ep"], d["round"]): d for d in map(json.loads, outA.open())}
    rounds = sorted({(d["ep"], d["round"]) for d in map(json.loads, open(a.rounds))} & set(A))
    cut = {}  # arm -> {(ep, r): n_tokens_kept}
    for sig in T:
        for tau in TAUS:
            arm = f"stop_{sig}_{tau}"
            cut[arm] = {}
            for k in rounds:
                p = A[k][sig]["p"]; n = len(p)
                cut[arm][k] = next((t for t in range(n) if p[t] >= tau), n)
    for arm in list(cut):
        kept = sum(cut[arm].values()); L = {k: len(A[k]["toks"]) for k in rounds}
        lo, hi = 0, max(L.values())
        while lo < hi:  # smallest B with sum(min(L, B)) >= kept
            mid = (lo + hi) // 2
            if sum(min(v, mid) for v in L.values()) >= kept:
                hi = mid
            else:
                lo = mid + 1
        cut[f"budget_{arm}"] = {k: min(L[k], lo) for k in rounds}
    cut["full"] = {k: len(A[k]["toks"]) for k in rounds}
    doneB = {(d["ep"], d["round"], d["arm"]) for d in map(json.loads, outB.open())} if outB.exists() else set()

    def runB(ep, r, arm, n):
        rows = eps[ep]; toks = A[(ep, r)]["toks"]
        ctx, images = context(rows, r, res / "frames" / ep, T["xhigh"])
        think = "".join(toks[:n])
        acts = answer_samples(a.url, ctx + think + ("\n</think>" if n < len(toks) else "</think>"), images)
        with lock:
            with outB.open("a") as f:
                f.write(json.dumps({"ep": ep, "round": r, "arm": arm, "kept": n, "len": len(toks), "actions": acts}) + "\n")
        print("B", ep, r, arm, n, len(toks), flush=True)

    jobs = [(k[0], k[1], arm, cut[arm][k]) for arm in cut for k in rounds if (k[0], k[1], arm) not in doneB]
    with ThreadPoolExecutor(a.threads) as ex:
        for f in [ex.submit(runB, *j) for j in jobs]:
            try:
                f.result()
            except Exception as e:
                print("ERR B", repr(e), flush=True)
    print("PHASE_B_DONE", flush=True)


if __name__ == "__main__":
    main()
