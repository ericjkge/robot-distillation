#!/usr/bin/env bash
# Exports every EVERY-th checkpoint of a distillation run (and STEPS, the last) as a Hugging Face model and uploads it
# to REPO as the branch step-<n>. It polls the run until the trainer has saved STEPS, or until it is killed; a restart
# skips the steps already uploaded ($RUN/uploaded.txt). The trainer keeps its last two checkpoints only
# (max_actor_ckpt_to_keep), so this exports a step as soon as its save completes, while the next update runs.
#   WORK_DIR=<work dir> RUN=<run dir> REPO=<user>/<model repo> [EVERY=10] [STEPS=200] bash scripts/upload_checkpoints.sh
source "$(dirname "$0")/common.sh"

RUN=$(readlink -m "${RUN:?the distillation run directory}")
REPO=${REPO:?the Hub model repository}
EVERY=${EVERY:-10}
STEPS=${STEPS:-200}
POLL=${POLL:-60}
CKPT=$RUN/ckpt
DONE=$RUN/uploaded.txt
touch "$DONE"

latest() {  # the trainer's last completed save: verl writes this file after the checkpoint's files
  cat "$CKPT/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0
}

upload() {  # <step>
  local step=$1 out=$RUN/export/step-$1
  echo "$(date -u +%FT%TZ) exporting step $step"
  rm -rf "$out"
  # explicit: this runs in a condition, where set -e does not apply
  bash "$PEAR/scripts/export_checkpoint.sh" "$CKPT/global_step_$step" "$out" || { echo "export of $step failed"; return 1; }
  "$VERL_ENV/bin/python" - "$REPO" "step-$step" "$out" << 'EOF' || { echo "upload of $step failed"; return 1; }
import sys
from huggingface_hub import HfApi
repo, branch, folder = sys.argv[1:]
api = HfApi()
api.create_branch(repo, branch=branch, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=folder, revision=branch, commit_message=f"OPD checkpoint {branch}")
print(f"uploaded {folder} to {repo}@{branch}")
EOF
  echo "$step" >> "$DONE"
  rm -rf "$out"
}

while true; do
  last=$(latest)
  # every due step not yet uploaded whose checkpoint is still on disk, oldest first
  for ((step = EVERY; step <= last; step += EVERY)); do
    grep -qx "$step" "$DONE" && continue
    if [ -d "$CKPT/global_step_$step" ]; then
      upload "$step" || true  # retried at the next poll while the checkpoint lasts
    elif ! grep -qx "missed $step" "$DONE"; then
      echo "step $step was pruned before its export" | tee -a /dev/stderr
      echo "missed $step" >> "$DONE"
    fi
  done
  if [ "$last" -ge "$STEPS" ]; then
    grep -qx "$STEPS" "$DONE" || upload "$STEPS"
    exit 0
  fi
  sleep "$POLL"
done
