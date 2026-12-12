"""Side-by-side quick evaluation: Eddy's k=1 SFT student vs the first-of-2 SFT student on the same 80 episodes.
Tokens per turn are paired by (episode, turn): only turns both students reached, so neither the episode mix nor how far
each run has got biases the ratio. Success counts episodes finished by both; unfinished ones are listed.
usage: python3 compare.py <sft-eddy.json> <sft-first2.json>"""
import json, statistics as st, sys
from collections import defaultdict
E, F = (json.load(open(p)) for p in sys.argv[1:3])
def bykey(d):
    m = {}
    for k, t, n, _ in d["turns"]:
        m[(k, t)] = n
    return m
te, tf = bykey(E), bykey(F)
both = sorted(set(te) & set(tf))
print(f"turns: eddy {len(te)}, first2 {len(tf)}, paired {len(both)} over {len({k for k, _ in both})} episodes")
if both:
    a, b = [te[x] for x in both], [tf[x] for x in both]
    print(f"paired tokens/turn: eddy mean {st.mean(a):.0f} median {st.median(a):.0f} | first2 mean {st.mean(b):.0f} "
          f"median {st.median(b):.0f} | ratio of sums first2/eddy {sum(b)/sum(a):.2f}")
    by = defaultdict(lambda: [0, 0])
    for x, p, q in zip(both, a, b):
        by[x[0].split("/")[0]][0] += p; by[x[0].split("/")[0]][1] += q
    for s, (p, q) in sorted(by.items()):
        print(f"  {s:15s} first2/eddy {q/p:.2f}")
    for lo, hi in ((0, 300), (300, 1000), (1000, 10**9)):
        s = [(p, q) for p, q in zip(a, b) if lo <= p < hi]
        if s: print(f"  eddy turn {lo}-{hi}: n={len(s)} first2/eddy {sum(q for _, q in s)/sum(p for p, _ in s):.2f}")
ee, ef = E["episodes"], F["episodes"]
fin = sorted(set(ee) & set(ef))
print(f"finished: eddy {len(ee)} ({sum(ee.values())} success), first2 {len(ef)} ({sum(ef.values())} success)")
print(f"finished by both: {len(fin)}; success eddy {sum(ee[k] for k in fin)}, first2 {sum(ef[k] for k in fin)}")
def per_ep(d):
    m = defaultdict(lambda: [0, 0])
    for k, t, n, _ in d["turns"]:
        m[k][0] += n; m[k][1] += 1
    return m
pe, pf = per_ep(E), per_ep(F)
if fin:
    x = [pe[k][0] for k in fin]; y = [pf[k][0] for k in fin]
    print(f"finished by both, tokens/episode: eddy {st.mean(x):.0f}, first2 {st.mean(y):.0f} ({sum(y)/max(1,sum(x)):.2f}x); "
          f"turns/episode {st.mean(pe[k][1] for k in fin):.1f} vs {st.mean(pf[k][1] for k in fin):.1f}")

# --- the cleanest and the fairest views ---------------------------------------------------------------------------
HARD = {"libero_goal/9", "libero_10/8", "libero_goal/3", "libero_10/5", "libero_spatial/9", "libero_goal/5"}
task = lambda k: k.rsplit("/", 1)[0]

# turn 0: the identical input (same image, same prompt) for both students; later turns follow different actions
z = [(te[x], tf[x]) for x in both if x[1] == 0]
for name, sel in (("all tasks", z), ("non-hard tasks", [(p, q) for (p, q), x in zip(z, [x for x in both if x[1] == 0])
                                                        if task(x[0]) not in HARD])):
    if sel:
        print(f"turn 0 ({name}, n={len(sel)}): eddy mean {st.mean(p for p, _ in sel):.0f} median {st.median(p for p, _ in sel):.0f}"
              f" | first2 mean {st.mean(q for _, q in sel):.0f} median {st.median(q for _, q in sel):.0f}"
              f" | first2/eddy {sum(q for _, q in sel)/sum(p for p, _ in sel):.2f}; first2 shorter in "
              f"{sum(q < p for p, q in sel)}/{len(sel)}")

# all of each episode's turns, episodes both have, with and without the hard tasks
for name, keep in (("all tasks", lambda k: True), ("non-hard tasks", lambda k: task(k) not in HARD)):
    ks = [k for k in set(pe) & set(pf) if keep(k)]
    if ks:
        print(f"tokens/turn over whole episodes ({name}, {len(ks)} episodes): eddy {sum(pe[k][0] for k in ks)/sum(pe[k][1] for k in ks):.0f}"
              f", first2 {sum(pf[k][0] for k in ks)/sum(pf[k][1] for k in ks):.0f}")

# success within N turns: N = the fewest turns any unfinished episode has reached on either pod, so both students get
# the same turn budget whatever each pod's speed
eps = sorted(set(pe) | set(pf) | set(ee) | set(ef))
unfinished = [d[k][1] for k in eps for d, done in ((pe, ee), (pf, ef)) if k not in done]
N = min(unfinished) if unfinished else max(max(v[1] for v in pe.values()), max(v[1] for v in pf.values()))
for name, keep in (("all tasks", lambda k: True), ("non-hard tasks", lambda k: task(k) not in HARD)):
    ks = [k for k in eps if keep(k)]
    s = lambda d, done: sum(1 for k in ks if done.get(k) and d[k][1] <= N)
    print(f"success within {N} turns ({name}, {len(ks)} episodes): eddy {s(pe, ee)}, first2 {s(pf, ef)}")
