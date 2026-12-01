#!/bin/bash
# task1 action-expert training with SwanLab + DCP rotation.
# Works from any clone location: paths are derived from this file.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK_ROOT="${WORK_ROOT:-$(dirname "$REPO_ROOT")}"
LINGBOT_ROOT="$REPO_ROOT/kuavo_model/external_models/lingbot-vla-v2"
CFG="${CFG:-$WORK_ROOT/configs/train/task1_parts_pick.yaml}"
NORM="${NORM:-$WORK_ROOT/configs/norm_stats/task1_parts_pick.json}"
OUT="${OUT:-$WORK_ROOT/outputs/task1_parts_pick}"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/train-$(date +%Y%m%d-%H%M).log"

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-lingbotvla2}"
cd "$LINGBOT_ROOT"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export SWANLAB_ENABLE=1
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-OpenLET}"
export SWANLAB_RUN_NAME="${SWANLAB_RUN_NAME:-task1_expert_only_$(date +%m%d-%H%M)}"
if [ -z "${SWANLAB_MODE:-}" ]; then
  if [ -n "${SWANLAB_API_KEY:-}" ]; then
    export SWANLAB_MODE=cloud
  else
    export SWANLAB_MODE=local
  fi
fi

cleanup_loop() {
  while true; do
    sleep 300
    python "$REPO_ROOT/tools/swanlab/cleanup_dcp.py" \
      "$OUT/checkpoints" 1 >>"$OUT/logs/cleanup.log" 2>&1 || true
  done
}
cleanup_loop &
CLEAN_PID=$!
trap 'kill $CLEAN_PID 2>/dev/null || true' EXIT

if [ ! -f "$NORM" ]; then
  echo "[norm] computing norm stats -> $NORM"
  bash train.sh scripts/compute_norm_stats.py "$CFG" 2>&1 | tee "$LOG.norm"
fi

echo "[train] repo=$REPO_ROOT"
echo "[train] config=$CFG"
echo "[train] swanlab project=$SWANLAB_PROJECT run=$SWANLAB_RUN_NAME mode=$SWANLAB_MODE"
echo "[train] log=$LOG"
bash train.sh tasks/vla/train_lingbotvla.py "$CFG" 2>&1 | tee -a "$LOG"
