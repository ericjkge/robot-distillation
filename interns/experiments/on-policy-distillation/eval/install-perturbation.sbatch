#!/bin/bash
# Installs LIBERO-Pro and LIBERO-Plus (with ImageMagick) into the shared WORK_DIR with PEAR's installer at main 4638640,
# then runs one simulator step of each benchmark's first episode on CPU (pear.sim.checker), before any GPU run.
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/n/scratch/users/e/edk005/vla/on-policy-distillation/logs/install-perturbation-%j.out
set -euo pipefail
O=/n/scratch/users/e/edk005/vla/on-policy-distillation
export WORK_DIR=$O/work USER=${USER:-$(id -un)} MPLBACKEND=Agg
cd "$O/code/4638640"
for target in libero_pro libero_plus; do
  echo "== install $target"
  bash third_party/pear/scripts/install.sh "$target"
done
check() {  # check <bench> <env args>: one simulator step
  local bench=$1 args=$2 magick=()
  [ "$bench" != libero_plus ] || magick=(env MAGICK_HOME="$WORK_DIR/envs/imagemagick")
  echo "== check $bench $args"
  "${magick[@]}" env LIBERO_PYTHON="$WORK_DIR/envs/$bench/bin/python" LIBERO_CONFIG_PATH="$WORK_DIR/envs/$bench/etc/libero" \
    LIBERO_MESA_DIR="$WORK_DIR/envs/mesa" "$WORK_DIR/envs/verl/bin/python" -m pear.sim.checker \
    --tool-config "third_party/pear/pear/envs/$bench/configs/tool_config.yaml" --env-args "$args" \
    --action '{"arm": {"x": 2.0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}' \
    --log-dir "/tmp/sim_check_$bench"
}
first() {  # the first episode of a benchmark's default episode file, as env args
  PYTHONPATH=src "$WORK_DIR/envs/verl/bin/python" -c "import json,sys; from opd.episodes import expand; e=expand(json.load(open(sys.argv[1]))['env'])[0]; print(json.dumps({k: (int(v) if str(v).isdigit() else v) for k, v in e.items()}))" "$1"
}
check libero_pro "$(first configs/episodes/libero_pro_every20.json)"
check libero_plus "$(first configs/episodes/libero_plus_every20.json)"
echo "== both simulators installed and stepped"
