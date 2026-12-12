"""E1 analysis (DIRECTION.md). usage: python3 analyze_stop.py results/stop_A.jsonl results/stop_B.jsonl results/frontier.jsonl"""
import json, random, sys
from collections import defaultdict

TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def vec(a):
    try:
        return [float(a["arm"][k]) for k in ("x", "y", "z")]
    except Exception:
        return None


def dist(u, v):
    return sum((a - b) ** 2 for a, b in zip(u, v)) ** 0.5


def medoid(vs):
    return min(vs, key=lambda v: sum(dist(v, w) for w in vs))


def boot(per_ep, f, B=2000, seed=0):
    rnd = random.Random(seed); eps = sorted(per_ep); vals = []
    for _ in range(B):
        rows = [x for e in (rnd.choice(eps) for _ in eps) for x in per_ep[e]]
        vals.append(f(rows))
    vals.sort()
    return f([x for e in eps for x in per_ep[e]]), vals[int(.025 * B)], vals[int(.975 * B) - 1]


def phase_a(A):
    print(f"phase A: {len(A)} rounds; aligned {sum(r['aligned'] for r in A)}; thinking tokens mean "
          f"{sum(len(r['toks']) for r in A)/len(A):.0f}")
    L = sorted(len(r["toks"]) for r in A); top20 = L[int(0.8 * len(L))]
    for sig in ("xhigh", "medium"):
        pe = [r[sig]["p_end"] for r in A if r[sig]["p_end"] is not None]
        print(f"\n[{sig}] p_stop at the recorded </think>: median {sorted(pe)[len(pe)//2]:.3f}")
        print("  tau   fires-before-end  tokens-cut  cut-share-from-longest-20%  median cut position (frac of round)")
        for tau in TAUS:
            fired, cut, cut_long, pos = 0, 0, 0, []
            for r in A:
                p = r[sig]["p"]; n = len(p)
                t = next((i for i in range(n) if p[i] >= tau), n)
                if t < n:
                    fired += 1; pos.append(t / n)
                cut += n - t
                if n >= top20:
                    cut_long += n - t
            tot = sum(len(r["toks"]) for r in A)
            print(f"  {tau:<5} {fired/len(A):16.2f} {cut/tot:11.2f} {cut_long/max(1,cut):27.2f} "
                  f"{(sorted(pos)[len(pos)//2] if pos else float('nan')):.2f}")


def phase_b(B, F):
    X = defaultdict(list)
    for r in F:
        if r["effort"] == "xhigh":
            X[(r["ep"], r["round"])] = [vec(s["action"]) for s in r["samples"] if vec(s["action"])]
    by = defaultdict(dict)
    for r in B:
        by[(r["ep"], r["round"])][r["arm"]] = r
    arms = sorted({a for v in by.values() for a in v})
    err = defaultdict(dict)  # arm -> round -> mean error
    kept = defaultdict(lambda: [0, 0])
    for k, v in by.items():
        if len(X.get(k, [])) < 3:
            continue
        m = medoid(X[k])
        for a, r in v.items():
            vs = [vec(x) for x in r["actions"] if x and vec(x)]
            if vs:
                err[a][k] = sum(dist(u, m) for u in vs) / len(vs)
            kept[a][0] += r["kept"]; kept[a][1] += r["len"]
    print(f"\nphase B: {len(err['full'])} rounds with a reference; error = distance to the xhigh-sample medoid")
    print("  arm                               kept   error   paired vs full [95% CI]        vs own budget [CI] (budget - stop)")
    for a in arms:
        ks = [k for k in err[a] if k in err["full"]]
        d = defaultdict(list)
        for k in ks:
            d[k[0]].append(err[a][k] - err["full"][k])
        mean_err = sum(err[a][k] for k in ks) / len(ks)
        pv = boot(d, lambda rows: sum(rows) / len(rows)) if a != "full" else (0, 0, 0)
        extra = ""
        if a.startswith("stop_") and f"budget_{a}" in err:
            db = defaultdict(list)
            for k in ks:
                if k in err[f"budget_{a}"]:
                    db[k[0]].append(err[f"budget_{a}"][k] - err[a][k])
            bb = boot(db, lambda rows: sum(rows) / len(rows))
            extra = f"{bb[0]:+.2f} [{bb[1]:+.2f}, {bb[2]:+.2f}]"
        print(f"  {a:32s} {kept[a][0]/kept[a][1]:5.2f} {mean_err:7.2f}   {pv[0]:+.2f} [{pv[1]:+.2f}, {pv[2]:+.2f}]          {extra}")


def main(a, b=None, f=None):
    A = [json.loads(l) for l in open(a)]
    phase_a(A)
    if b:
        phase_b([json.loads(l) for l in open(b)], [json.loads(l) for l in open(f)])


if __name__ == "__main__":
    main(*sys.argv[1:])
