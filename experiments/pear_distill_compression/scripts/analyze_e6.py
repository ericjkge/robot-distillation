"""E6: first2 vs full, paired per (task, trial), trial 1 (E2/E5) and trial 2 (E6) pooled.
usage: python3 analyze_e6.py results/e2"""
import json, sys
from pathlib import Path


def load(d):
    p = Path(d) / "episodes.jsonl"
    if not p.exists():
        return {}
    return {e["episode"]: e for e in (json.loads(l) for l in open(p)) if "error" not in e}


def main(root):
    r = Path(root)
    pairs = {"trial 1": (load(r / "full"), load(r / "first2")), "trial 2": (load(r / "full2"), load(r / "first2_t2"))}
    pooled = [0, 0, 0, 0, 0, 0, 0]  # n, full succ, arm succ, arm-only, full-only, full tok, arm tok
    for name, (F, A) in pairs.items():
        ks = sorted(set(F) & set(A))
        fs = sum(F[k]["success"] for k in ks); a_s = sum(A[k]["success"] for k in ks)
        both = sum(F[k]["success"] and A[k]["success"] for k in ks)
        ft = sum(F[k]["tokens"] for k in ks); at = sum(A[k]["tokens"] for k in ks)
        row = [len(ks), fs, a_s, a_s - both, fs - both, ft, at]
        pooled = [x + y for x, y in zip(pooled, row)]
        print(f"{name}: n={len(ks)}  full {fs}/{len(ks)}  first2 {a_s}/{len(ks)}  first2-only {a_s-both}  "
              f"full-only {fs-both}  tokens first2/full {at/max(1,ft):.2f}  (full {ft/max(1,len(ks)):.0f}/ep, "
              f"first2 {at/max(1,len(ks)):.0f}/ep)")
        for k in ks:
            if F[k]["success"] != A[k]["success"]:
                print(f"    {k}: full {'S' if F[k]['success'] else 'F'} {F[k]['tokens']}  first2 "
                      f"{'S' if A[k]['success'] else 'F'} {A[k]['tokens']}")
    n, fs, a_s, ao, fo, ft, at = pooled
    print(f"pooled: n={n}  full {fs}/{n}  first2 {a_s}/{n}  first2-only {ao}  full-only {fo}  tokens {at/max(1,ft):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
