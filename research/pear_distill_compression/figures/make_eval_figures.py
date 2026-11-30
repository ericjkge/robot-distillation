"""Student figures: Eddy's k=1 SFT student vs the first-of-2 SFT student, both Qwen3.5-9B, same recipe, on the same
80 LIBERO episodes (every task, initial states 0-1) by Eddy's evaluation code (main 25ccc2c; PEAR's protocol, xhigh,
256k-token budget). Data: eval_quick/data/sft-{eddy,first2}.json (eval_quick/turn_tokens.py on each pod; records on
the Hub at jenniepan/pear-libero-student-quick-eval).   usage: python3 figures/make_eval_figures.py"""
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DATA = HERE.parent / "eval_quick/data"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#ffffff"
K1, F2 = "#2a78d6", "#eb6834"  # same slots as figure 3: k=1 data, first-of-2 data
LAB = {"eddy": "Student trained on k=1 teacher data", "first2": "Student trained on first-of-2 teacher data"}
plt.rcParams.update({"font.family": "Helvetica", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200})
SUITES = [("libero_spatial", "LIBERO-Spatial"), ("libero_object", "LIBERO-Object"), ("libero_goal", "LIBERO-Goal"),
          ("libero_10", "LIBERO-Long")]

E, F = (json.load(open(DATA / f"sft-{n}.json")) for n in ("eddy", "first2"))
def per(d):
    m = defaultdict(lambda: [0, 0])
    for k, t, n, _ in d["turns"]:
        m[k][0] += n; m[k][1] += 1
    return m
pe, pf = per(E), per(F)
ee, ef = E["episodes"], F["episodes"]
fin = sorted(set(ee) & set(ef))
suite = lambda k: k.split("/")[0]
N = len(fin)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def header(fig, head, sub):
    fig.suptitle(head, x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, sub, fontsize=11, color=INK2)


def legend(fig):
    from matplotlib.patches import Patch
    fig.legend([Patch(color=K1), Patch(color=F2)], [LAB["eddy"], LAB["first2"]], frameon=False, loc="upper left",
               bbox_to_anchor=(0.003, 0.885), ncol=2, fontsize=11, handlelength=1.2)


def grouped(ax, vals_e, vals_f, labels, fmt):
    w = 0.36
    for j, (vals, col) in enumerate(((vals_e, K1), (vals_f, F2))):
        xs = np.arange(len(labels)) + (j - 0.5) * (w + 0.02)
        ax.bar(xs, vals, width=w, color=col)
        for xx, v in zip(xs, vals):
            ax.text(xx, v, fmt(v), ha="center", va="bottom", fontsize=10, color=INK2)
    ax.set_xticks(range(len(labels)), labels); ax.grid(axis="x", visible=False)


# 4. success is unchanged
se = [sum(ee[k] for k in fin if suite(k) == s) for s, _ in SUITES] + [sum(ee[k] for k in fin)]
sf = [sum(ef[k] for k in fin if suite(k) == s) for s, _ in SUITES] + [sum(ef[k] for k in fin)]
ns = [sum(suite(k) == s for k in fin) for s, _ in SUITES] + [N]
pe_ = [100 * a / n for a, n in zip(se, ns)]; pf_ = [100 * a / n for a, n in zip(sf, ns)]
fig, ax = plt.subplots(figsize=(11, 5.2))
grouped(ax, pe_, pf_, [l for _, l in SUITES] + ["All"], lambda v: f"{v:.0f}%")
for i, (a, b, n) in enumerate(zip(se, sf, ns)):
    ax.text(i, -0.13, f"{a} vs {b} of {n}", ha="center", va="top", fontsize=10, color=MUTED, transform=ax.get_xaxis_transform())
ax.axvline(3.5, color=GRID, lw=1.2)
ax.set_ylim(0, 105); ax.set_ylabel("Episodes solved (%)")
only_e = sum(ee[k] and not ef[k] for k in fin); only_f = sum(ef[k] and not ee[k] for k in fin)
header(fig, f"Success is unchanged: {sum(ee[k] for k in fin)} vs {sum(ef[k] for k in fin)} of {N} episodes",
       f"Same {N} LIBERO episodes, same evaluation protocol; solved by only one student: {only_e} vs {only_f}")
legend(fig); fig.subplots_adjust(top=0.8, bottom=0.16, left=0.07, right=0.99)
save(fig, "4_student_success")

# 5. when both solve an episode, the first-of-2 student reasons less: one dot per episode
ks = [k for k in fin if ee[k] and ef[k]]
a = np.array([pe[k][0] for k in ks], float); b = np.array([pf[k][0] for k in ks], float)
fig, ax = plt.subplots(figsize=(7.2, 6.4))
lo, hi = 10 ** np.floor(np.log10(min(a.min(), b.min()))), 2 * 10 ** np.ceil(np.log10(max(a.max(), b.max())) - 1)
ax.fill_between([lo, hi], [lo, lo], [lo, hi], color=F2, alpha=0.07, lw=0)
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.scatter(a, b, s=64, color=F2, edgecolor=SURF, linewidth=2, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xlabel("k=1 student: reasoning tokens per episode"); ax.set_ylabel("First-of-2 student: reasoning tokens per episode")
ax.text(hi / 1.3, lo * 1.5, f"first-of-2 student uses fewer\n({int((b < a).sum())} of {len(ks)} episodes)", ha="right",
        va="bottom", fontsize=11, color=INK)
ax.text(lo * 1.5, hi / 1.3, "same length", ha="left", va="top", fontsize=10, color=MUTED, rotation=0)
ax.set_title(f"Same episode, both solve it: ~{np.median(b / a):.1f}× the reasoning tokens", loc="left",
             fontsize=15, fontweight="bold", color=INK, pad=30)
ax.text(0, 1.02, f"{len(ks)} episodes; per-episode ratio median {np.median(b / a):.2f}×, geometric mean "
        f"{np.exp(np.mean(np.log(b / a))):.2f}×", transform=ax.transAxes, fontsize=11, color=INK2, va="bottom")
save(fig, "5_student_tokens_solved")

# 6. per turn, across every turn both students reached (all 80 episodes, successes and failures)
te = {(k, t): n for k, t, n, _ in E["turns"]}; tf = {(k, t): n for k, t, n, _ in F["turns"]}
both = [x for x in te if x in tf]
ve = [np.mean([te[x] for x in both if suite(x[0]) == s]) for s, _ in SUITES] + [np.mean([te[x] for x in both])]
vf = [np.mean([tf[x] for x in both if suite(x[0]) == s]) for s, _ in SUITES] + [np.mean([tf[x] for x in both])]
fig, ax = plt.subplots(figsize=(11, 5.2))
grouped(ax, ve, vf, [l for _, l in SUITES] + ["All"], lambda v: f"{v:,.0f}")
for i, (p, q) in enumerate(zip(ve, vf)):
    ax.text(i, -0.13, f"{q / p:.2f}×", ha="center", va="top", fontsize=11, color=INK, fontweight="bold",
            transform=ax.get_xaxis_transform())
ax.axvline(3.5, color=GRID, lw=1.2); ax.set_ylabel("Reasoning tokens per turn (mean)")
x_, y_ = np.array([te[x] for x in both], float), np.array([tf[x] for x in both], float)
cap = np.percentile(np.concatenate([x_, y_]), 95)
r = np.minimum(y_, cap).sum() / np.minimum(x_, cap).sum()  # robust to a few runaway turns (uncapped: see below)
header(fig, f"Per turn, the first-of-2 student reasons ~{100 * (1 - r):.0f}% less",
       f"Every turn both students reached on the same {len({x[0] for x in both})} episodes ({len(both):,} turns), "
       f"successes and failures; {r:.2f}× with the longest 5% capped ({y_.sum() / x_.sum():.2f}× uncapped); suite means below")
legend(fig); fig.subplots_adjust(top=0.8, bottom=0.16, left=0.07, right=0.99)
save(fig, "6_student_tokens_per_turn")
print(f"figures from {N} episodes finished by both; {len(ks)} solved by both; {len(both)} paired turns")
