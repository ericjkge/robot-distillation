#!/usr/bin/env bash
# eval pod setup: Eddy's evaluation code (main 25ccc2c, the commit his sft-9b accuracy shards run), PEAR's LIBERO env only
# (no teacher weights), the retrained first-of-2 student (r2) and the teacher's chat template (the student's model file reads it).
set -x
export TAR_OPTIONS=--no-same-owner WORK_DIR=/workspace/w HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 USER=root
export HF_TOKEN=$(cat /workspace/hf_token)
mkdir -p $WORK_DIR /workspace/logs; cd /workspace
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq git curl perl numactl gcc g++ >/dev/null 2>&1
if [ ! -d rd ]; then
  git clone -q https://github.com/ericjkge/robot-distillation.git rd && git -C rd checkout -q 25ccc2c && git -C rd submodule update -q --init
fi
cd rd; git log --oneline -1
sed -i 's/^    install_flash_attn_3$/    : skip fa3/' third_party/pear/scripts/install/verl/install.sh  # Hopper-only, training only
bash scripts/verl.sh
BENCHES=libero MODEL_FILES=" " MAX_JOBS=16 bash scripts/setup.sh || { echo SETUP_EXIT 1; exit 1; }
HF=$WORK_DIR/envs/verl/bin/hf
$HF download jenniepan/qwen3.5-9b-pear-libero-sft-first2-r2 --local-dir $WORK_DIR/models/sft-first2-r2 > /dev/null
$HF download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only chat_template.jinja --local-dir $WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only > /dev/null
ls -la $WORK_DIR/models/*
echo SETUP_EXIT 0
