#!/bin/bash
# SFT of Qwen3.5-9B on the first-of-2 episodes (jenniepan/qwen3.8-27b-pear-libero-rollouts-first2), the recipe of the
# k=1 baseline (eddykang06/qwen3.5-9b-pear-libero-sft: Eddy's sft/staged.sh, two-stage mode, and sft/run.sbatch's
# overrides) on one 2xH200 pod: configs/step/sft.yaml (lr 1e-5 cosine, 5% warmup, batch 32), each episode split across
# the GPUs (Ulysses), the update on the CPU.
#   stage 1: 2 epochs on up to 25 episodes per task (opd.select_episodes, seed 0) of what is on the Hub now;
#   stage 2: 1 epoch from stage 1's checkpoint on final_set.py's set (stage 1's episodes once, each task topped up to
# Retrain (2026-12-01, sft_retrain.sh): both stages run on one Hub snapshot, so stage 2 adds no episode and is 1 epoch
# over stage 1's set (3 epochs in all, as before); output to a new repo, the first student is kept.
#            25 with episodes that reached the Hub since, each 3 times), so every episode gets 3 epochs in all.
# The final checkpoint goes to a private Hub model repo.   usage: bash sft_staged.sh   (logs: /workspace/sft/*.log)
set -euo pipefail
export WORK_DIR=/workspace/w HF_HOME=/workspace/hf USER=root HF_TOKEN=$(cat /workspace/hf_token)
export PATH=/workspace/w/envs/verl/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=/workspace/sft; STAGE=$S/stage; M=/workspace/w/models/Qwen3.5-9B; OUTREPO=jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2
DATA=jenniepan/qwen3.8-27b-pear-libero-rollouts-first2
cd /workspace/rd
# data.num_workers 8 -> 2: run 1 held ~413 GB of host memory (episode prefetch) and its final save died
# with the 250 GB volume full (and host memory at the 503 GB limit); loading only, the recipe is unchanged
ARGS=(trainer.save_freq=-1 'checkpoint.save_contents=[model,extra,hf_model]' model.use_fused_kernels=true data.num_workers=2)
pull() { hf download "$DATA" --repo-type dataset --local-dir "$STAGE" > "$S/pull.log" 2>&1; }
last() { ls -d "$1"/ckpt/global_step_*/huggingface | sort -V | tail -1; }
train() {  # train <model> <set> <run> <epochs> [overrides]
  echo "== $(date -u +%H:%M) SFT on $(ls "$2"/*.pt | wc -l) episodes, $4 epochs, from $1"
  MODEL=$1 EPISODES_DIR=$2 RUN=$3 NGPUS=2 bash scripts/sft.sh "${ARGS[@]}" trainer.total_epochs="$4" "${@:5}"
}
if [ ! -d "$S/set1" ]; then
  pull
  PYTHONPATH=src python -m opd.select_episodes --per-task 25 --seed 0 --out "$S/set1" "$STAGE"
fi
if [ ! -e "$S/stage1.done" ]; then
  train "$M" "$S/set1" "$S/run1" 2 trainer.save_freq=24  # a save after epoch 1 too: memory trouble shows early
  touch "$S/stage1.done"
fi
# the pod's volume is 250 GB (run 1's final save filled it): of stage 1 keep only the last checkpoint's HF model,
# which stage 2 starts from
for c in $(ls -d "$S"/run1/ckpt/global_step_* | sort -V | head -n -1); do rm -rf "$c"; done
rm -f "$(dirname "$(last "$S/run1")")"/*.pt
if [ ! -d "$S/set2" ]; then
  pull
  rm -rf "$S/set2.part"
  python "$S/final_set.py" "$STAGE" "$S/set1" "$S/set2.part"
  mv "$S/set2.part" "$S/set2"
fi
# a full save is 75 GB (fp32 shards + fp32 HF model); stage 2 is not resumed, so its HF model alone (37.6 GB)
train "$(last "$S/run1")" "$S/set2" "$S/run2" 1 'checkpoint.save_contents=[extra,hf_model]'
last "$S/run2" > "$S/sft.final"
echo "== $(date -u +%H:%M) SFT done: $(cat "$S/sft.final")"
hf upload "$OUTREPO" "$(cat "$S/sft.final")" . --private --commit-message "SFT on first-of-2 episodes (two-stage, 3 epochs)"
echo "== $(date -u +%H:%M) UPLOADED $OUTREPO"
