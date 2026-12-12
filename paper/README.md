# Paper draft: Racing the Teacher

`main.tex` → `main.pdf` (`make`; needs a LaTeX install with latexmk). Figures in `figures/` are copies of
`experiments/pear_distill_compression/figures/` (rebuild there, copy here).

- **TEAM sections** (blue box): abstract, introduction, method. Drafted so the paper reads end to end; the team will
  rewrite them by hand.
- **Orange `[PENDING: ...]`**: results still running or references still to check. Search `\pending` in `main.tex`.
- Every number comes from `experiments/pear_distill_compression/DIRECTION.md`, `experiments/pear_anytime_act/DIRECTION.md`
  or Eddy's `claude/on-policy-distillation` branch (`research/experiments/on-policy-distillation/README.md`, Results).

## Open items

| Item | Where in the paper | Source / owner |
|---|---|---|
| OPD from the k=1 SFT student: step-10 Goal validation (~Dec 2), matched 80-episode eval (~Dec 11), 200 steps (~Dec 14+) | Table 4, §8.1, abstract, conclusion | Eric/Eddy/Sophie |
| Retrained concise-mode student (808 episodes), every-fifth and paired evals | Table 4, §8.2 | Jennie (training on RunPod, `jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2`) |
| OPD from the concise-mode student | Table 4, §9 | not started |
| Wall-clock speed on matched hardware | §3 Cost, §9 | not started |
| Bibliography: full PEAR title/authors; authors of COPD, CRISP, VLA-OPD, TCOD, EmbodyAgent; ECoT-Lite check | References | verify on arXiv before submission |
| Figures still carry slide-style titles | Figs. 1–5 | remake without titles for the paper |
| Author contributions | end of paper | each author to confirm |
