"""E2 analysis: closed-loop arms vs full, paired by episode. usage: python3 analyze_e2.py results/e2"""
import json, sys
from pathlib import Path


def load(arm_dir):
    eps = {}
    for l in open(arm_dir / "episodes.jsonl"):
        e = json.loads(l)
        if "error" in e:
            continue
        rows = [json.loads(x) for x in open(arm_dir / f"{e['episode']}.jsonl")]
        think = sum(r.get("completion_tokens", 0) for r in rows)
        gen = sum(r.get("reason_generated") or 0 for r in rows)
        cuts = sum(r.get("cut_at") is not None for r in rows)
        rt = [r.get("completion_tokens", 0) for r in rows]
        e["max_round"] = max(rt) if rt else 0
        e["tok_in_5k_rounds"] = sum(t for t in rt if t > 5000)
        eps[e["episode"]] = {**e, "think_tok": think, "generated": gen, "cut_rounds": cuts, "n_rounds": len(rows)}
    return eps


def main(d):
    d = Path(d)
    arms = {p.name: load(p) for p in sorted(d.iterdir()) if (p / "episodes.jsonl").exists()}
    full = arms.get("full", {})
    print(f"{'arm':22s} {'n':>3s} {'success':>8s} {'tokens/ep':>10s} {'x full':>7s} {'rounds/ep':>9s} {'tok/round':>9s} "
          f"{'cut rounds':>10s} {'end reasons'}")
    for a, E in arms.items():
        common = sorted(set(E) & set(full)) if a != "full" else sorted(E)
        if not common:
            continue
        s = sum(E[k]["success"] for k in common); t = sum(E[k]["tokens"] for k in common)
        tf = sum(full[k]["tokens"] for k in common) if full else t
        r = sum(E[k]["n_rounds"] for k in common)
        ends = {}
        for k in common:
            ends[E[k]["end_reason"]] = ends.get(E[k]["end_reason"], 0) + 1
        cut = sum(E[k]["cut_rounds"] for k in common)
        print(f"{a:22s} {len(common):3d} {s:4d}/{len(common):<3d} {t/len(common):10.0f} {t/tf:7.2f} {r/len(common):9.1f} "
              f"{t/r:9.0f} {cut/r:10.2f} {ends}")
        mx = sorted(E[k]["max_round"] for k in common)
        print(f"{'':22s} longest round per episode: median {mx[len(mx)//2]}, max {mx[-1]}; share of tokens in rounds >5k: "
              f"{sum(E[k]['tok_in_5k_rounds'] for k in common)/max(1,t):.2f}")
        if a != "full" and full:
            sf = sum(full[k]["success"] for k in common)
            both = sum(E[k]["success"] and full[k]["success"] for k in common)
            print(f"{'':22s} paired: full {sf}/{len(common)}; arm-only wins {s-both}, full-only wins {sf-both}")


if __name__ == "__main__":
    main(*sys.argv[1:])
