"""Paired comparison on the every-fifth 400 (as first2-r2's row): per-suite successes and McNemar's exact p against a
reference run. python -I paired.py <code dir> <run dirs> <reference run dirs> (":"-joined)"""
import json, math, sys
from pathlib import Path

code = Path(sys.argv[1]); run, ref = ([Path(x) for x in a.split(":")] for a in sys.argv[2:4])  # roots, ":"-joined
sys.path.insert(0, str(code / "src"))
from opd.episodes import expand, recorded  # noqa: E402

eps = expand(json.load(open(code / "configs/episodes/libero_every5.json"))["env"])
F = list(eps[0])
key = lambda e: tuple(str(e[f]) for f in F)  # noqa: E731
want = {key(e) for e in eps}


def load(roots):
    rows = {}
    for r in (r for root in roots for r in recorded(root)):
        k = key(r["extra_fields"]["episode"]["env"])
        if k in want:
            rows.setdefault(k, float(r["score"]) > 0)  # a requeued episode counts once
    return rows


a, b = load(run), load(ref)
both = sorted(set(a) & set(b))
only_a = sum(a[k] and not b[k] for k in both)
only_b = sum(b[k] and not a[k] for k in both)
n = only_a + only_b
p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
suites = {}
for k, v in a.items():
    s = suites.setdefault(k[F.index("suite")], [0, 0])
    s[0] += v
    s[1] += 1
print(json.dumps({"n": len(a), "successes": sum(a.values()), "missing": len(want - set(a)), "by_suite": suites,
                  "vs_ref": {"ref_successes": sum(b.values()), "run_only": only_a, "ref_only": only_b,
                             "mcnemar_exact_p": round(p, 3)}}))
