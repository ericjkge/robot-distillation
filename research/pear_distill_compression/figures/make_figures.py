"""Motivation figures for reasoning compression, from the all-suite comparison (results/compare_all_suites/).
Every turn of the first2 arm sampled the teacher twice and, before the abort fix, both samples ran to completion, so
sim/first_k_*.jsonl holds two exact, independent k=1 draws per turn (1,643 turns, 3,286 samples).
usage: python3 figures/make_figures.py   (writes figures/*.png and *.svg)"""
import glob, json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RACE = HERE.parent / "results/compare_all_suites/first2/sim"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#ffffff"
K1, F2 = "#2a78d6", "#eb6834"  # categorical slots 1, 2: k=1 teacher, first-of-2
plt.rcParams.update({"font.family": "Helvetica", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200})

L = [json.loads(l) for f in sorted(glob.glob(str(RACE / "first_k_*.jsonl"))) for l in open(f)]
L = [l for l in L if l.get("others") and not l["others_aborted"][0]]
pairs = np.array([(l["tokens"], l["others"][0]) for l in L], float)
samples = pairs.ravel()  # each one a k=1 turn


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=15, fontweight="bold", color=INK, pad=26 + 15 * sub.count("\n"))
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11, color=INK2, va="bottom")


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# 1. the cost sits in a few long turns
s = np.sort(samples)[::-1]
x = np.arange(1, len(s) + 1) / len(s) * 100
y = np.cumsum(s) / s.sum() * 100
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(62, 55, "if every turn cost the same", color=MUTED, fontsize=10, rotation=0)
ax.plot(x, y, color=K1, lw=2.5)
for q in (10, 20):
    yy = np.interp(q, x, y)
    ax.plot([q], [yy], "o", ms=8, color=K1, mec=SURF, mew=2)
    ax.annotate(f"longest {q}% of turns\n= {yy:.0f}% of reasoning tokens", (q, yy), xytext=(q + 8, yy - 14),
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.set_xlabel("Turns, longest first (%)"); ax.set_ylabel("Share of all reasoning tokens (%)")
title(ax, "A few long turns carry most of the reasoning cost",
      f"PEAR teacher (Qwen3.8-27B, xhigh), {len(samples):,} sampled turns from 80 LIBERO episodes\n"
      f"Median turn {st.median(samples):.0f} tokens, mean {samples.mean():,.0f}: the mean is set by the tail")
save(fig, "1_tail_cost")

# 2. those long turns are not necessary: two samples at the same state differ most exactly there
a, b = pairs.min(1), pairs.max(1)
mean = pairs.mean(1)
bins = [(0, 300, "< 300"), (300, 1000, "300 – 1,000"), (1000, 1e9, "> 1,000")]
med = [np.median(b[(mean >= lo) & (mean < hi)] / np.maximum(a[(mean >= lo) & (mean < hi)], 1)) for lo, hi, _ in bins]
n = [int(((mean >= lo) & (mean < hi)).sum()) for lo, hi, _ in bins]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
bars = ax.bar(range(3), med, width=0.55, color=K1)
for i, (v, k) in enumerate(zip(med, n)):
    ax.text(i, v + 0.05, f"{v:.2f}×", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    ax.text(i, -0.08, f"{bins[i][2]} tokens\n(n = {k})", ha="center", va="top", fontsize=11, color=INK2,
            transform=ax.get_xaxis_transform() if False else ax.transData)
ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(-0.55, 1.03, "same length", color=MUTED, fontsize=10, ha="left", va="bottom")
ax.set_xticks([]); ax.set_ylim(0, max(med) * 1.25); ax.set_xlim(-0.6, 2.6)
ax.set_ylabel("Longer sample ÷ shorter sample (median)")
ax.grid(axis="x", visible=False)
title(ax, "Where the teacher reasons longest, it could have stopped sooner",
      "Two samples of the same turn (same state, same prompt), grouped by turn length")
fig.subplots_adjust(bottom=0.2)
save(fig, "2_sample_spread")

# 3. picking the shorter of 2 keeps success and cuts tokens (analyze_compare.py; DIRECTION.md all-suite table)
suites = ["LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", "LIBERO-Long"]
succ = {"k=1": [17, 19, 11, 13], "first-of-2": [18, 19, 11, 11]}
tpt = {"k=1": [1009, 900, 4914, 2816], "first-of-2": [790, 579, 2543, 1548]}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
w = 0.36
for ax, data, ylab, fmt, head in (
        (axes[0], succ, "Successful episodes (of 20)", "{:.0f}", "Success is unchanged: 60 vs 59 of 80"),
        (axes[1], tpt, "Reasoning tokens per turn", "{:,.0f}", "Tokens per turn drop to 0.5–0.8×")):
    for j, (name, col) in enumerate((("k=1", K1), ("first-of-2", F2))):
        xs = np.arange(4) + (j - 0.5) * (w + 0.02)
        ax.bar(xs, data[name], width=w, color=col, label="Teacher, one sample (k=1)" if j == 0 else
               "Teacher, first of 2 samples to finish")
        for xx, v in zip(xs, data[name]):
            ax.text(xx, v, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK2)
    ax.set_xticks(range(4), suites); ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylab); ax.set_title(head, loc="left", fontsize=13, fontweight="bold", color=INK, pad=10)
axes[0].set_ylim(0, 22); axes[0].set_yticks(range(0, 21, 5))
fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="upper left", bbox_to_anchor=(0.003, 0.9), ncol=2, fontsize=11, handlelength=1.2)
fig.suptitle("The teacher's own shorter samples keep success: a target the student can learn",
             x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
fig.text(0.01, 0.905, "80 paired LIBERO episodes (same tasks and initial states); per episode first-of-2 uses 0.75× "
         "the tokens, as it takes more turns", fontsize=11, color=INK2)
fig.subplots_adjust(top=0.74, left=0.06, right=0.99, wspace=0.18)
save(fig, "3_first2_keeps_success", tight=False)
print("done", len(L), "turns")
