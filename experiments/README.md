# Experiments (itsjenniepan)

Each folder is self-contained, with its write-up, code and results. `pear_distill_compression/` is the study behind
the paper draft in `paper/` (racing the teacher, and the concise SFT student). The others ended **NO-GO**, or were left
unfinished, against the bar we set ourselves: a novel, provable method, not analysis and not a bag of tricks. They are
kept for the record.

| Folder | Date | Question | Verdict | Write-up |
|---|---|---|---|---|
| `openvla_oft_offline_calibration/` | 2026-11-09 | Does LIBERO-Plus–perturbed calibration data make W4 GPTQ on OpenVLA-OFT more robust? (offline layer-streaming harness) | **Unfinished:** code and tests only, never run to results | `scripts/offline_pass.py` docstring |
| `pi05_contact_guard/` | 2026-11-14 | Do 4-bit activation errors near contact flip π0.5's contact outcomes, and can contact-aware rounding prevent it? | **NO-GO:** A4 damage is no worse than random error of the same size; the real failure (a `down_proj`-outlier speed bias) is already fixed by Hadamard rotation | `results/2026-11-14-pi05-contact/SUMMARY.md` |
| `pear_specdec/` | 2026-11-15 | Can PEAR's robot-reasoning structure (phases, cross-round reuse) beat DFlash2 speculative decoding? | **NO-GO:** oracle headroom ≤ 4.4%, and each piece is already published | `RESEARCH_DECISION.md` |
| `pear_efficiency_ideas/` | 2026-11-15 | Screen of the team's robot-LLM efficiency ideas | **NO-GO** on all of them (CPU-only checks) | `IDEAS_ASSESSMENT.md` |
| `pear_anytime_act/` | 2026-11-16 | Can PEAR act before finishing its reasoning (early exit, consensus, restarts, irreversibility gating, grounded-claim retention)? | **NO-GO.** Gated k=4 halves latency, but its principle failed validation; grounded retention is no better than random | `DIRECTION.md` (§7–§10) |
| `pear_context_exhaustion/` | 2026-11-16 | Can compact "servo memory" replace PEAR's growing reasoning history? | **NO-GO** | `IDEATION.md` §5 |
| `pear_rl_delta_quant/` | 2026-11-16 | Does protecting the RL update Δ = W_PEAR − W_base help NVFP4 quantization (exact-Δ oracle; Δ-regularized GPTQ H + λΔᵀΔ)? | **NO-GO.** The oracle is worse than RTN; Δ-GPTQ makes actions worse than plain GPTQ (paired CI excludes 0) | `DIRECTION.md` §9 |
| `pear_distill_compression/` | 2026-11-22 to 12-03 | Can the teacher's reasoning be made shorter without losing success, and does a student distilled from it keep that? | **GO.** Forcing shorter reasoning (effort, caps, stop signals) fails; racing two teacher samples per turn keeps success (59/80 vs 60/80) at 0.60x tokens per turn. The SFT student trained on raced episodes solves 50/80 vs 40/80 for the standard SFT student (p = 0.052) at 0.69-0.81x tokens. Racing code: `src/opd/first_k.py`; models and data on the Hub (`jenniepan/...-first2`) | `DIRECTION.md`, `../paper/` |
| `opd_stopshape/` | 2026-11-23 | Can OPD penalize only the reasoning a student generates after the teacher's stop point? | **Unfinished:** CPU-tested, never run on GPU | `README.md` |
