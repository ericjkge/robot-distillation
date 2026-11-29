"""How different the two samples of a first-of-2 turn are, from the race log (sim/first_k_*.jsonl) of a run whose
losers ran to completion (the all-suite comparison, before opd.vllm_abort), so both lengths are exact.
usage: python3 analyze_race_variance.py <run dir, e.g. results/compare_all_suites/first2>"""
import glob, json, statistics as st, sys

L = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/sim/first_k_*.jsonl") for l in open(f)]
C = [l for l in L if l.get("others") and not l["others_aborted"][0]]
print(f"turns with both samples complete: {len(C)} of {len(L)}")
a = [min(l["tokens"], l["others"][0]) for l in C]
b = [max(l["tokens"], l["others"][0]) for l in C]
w, o = [l["tokens"] for l in C], [l["others"][0] for l in C]
r = sorted(y / x for x, y in zip(a, b) if x > 0)
q = lambda p: r[int(p * (len(r) - 1))]
print(f"median shorter {st.median(a):.0f} longer {st.median(b):.0f} | mean shorter {st.mean(a):.0f} longer {st.mean(b):.0f}")
print(f"longer/shorter: p25 {q(.25):.2f} median {q(.5):.2f} p75 {q(.75):.2f} p90 {q(.9):.2f}")
d = [y - x for x, y in zip(a, b)]
print(f"difference (tokens): median {st.median(d):.0f} mean {st.mean(d):.0f}")
print(f"winner is the shorter sample: {sum(x <= y for x, y in zip(w, o))}/{len(C)}")
print(f"sum winner / sum mean(both): {sum(w) / (sum(w) / 2 + sum(o) / 2):.2f}")
for lo, hi in ((0, 300), (300, 1000), (1000, 10**9)):
    s = [(x, y) for x, y in zip(a, b) if lo <= (x + y) / 2 < hi and x > 0]
    if s:
        print(f"  mean length {lo}-{hi}: n={len(s)} median longer/shorter {st.median([y / x for x, y in s]):.2f}")
