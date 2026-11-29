#!/usr/bin/env bash
# setup of the distillation repo at concise-collect merged with main (code.tgz overlaid on the pushed branch)
set -x
export TAR_OPTIONS=--no-same-owner WORK_DIR=/workspace/w HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 USER=root
mkdir -p $WORK_DIR /workspace/logs
cd /workspace
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq git curl perl numactl gcc g++ >/dev/null 2>&1
[ -d rd ] || git clone -q --recursive -b itsjenniepan/concise-collect https://github.com/ericjkge/robot-distillation.git rd
cd rd && tar xzf /workspace/code.tgz && git log --oneline -1 && git status -s | head
sed -i 's/^    install_flash_attn_3$/    : skip fa3/' third_party/pear/scripts/install/verl/install.sh
grep -n "skip fa3" third_party/pear/scripts/install/verl/install.sh
BENCHES=libero MODEL_FILES=configs/models/teacher.sh MAX_JOBS=16 bash scripts/setup.sh
echo SETUP_EXIT $?
