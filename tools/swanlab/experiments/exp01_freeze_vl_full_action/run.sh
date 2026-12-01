#!/bin/bash
# exp01: freeze the VL backbone (vision + language), fully train the action side.
#
# Freezing is done by `train_expert_only: true`, which calls
# qwenvl.eval() + requires_grad_(False) on every qwenvl parameter
# (lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py:206). The action
# expert, state projection and action head keep the base lr.
#
# Paths are derived from this file, so the clone can live anywhere.
set -euo pipefail

EXP_ID=exp01
EXP_NAME=freeze_vl_full_action
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
WORK_ROOT="${WORK_ROOT:-$(dirname "$REPO_ROOT")}"
LINGBOT_ROOT="$REPO_ROOT/kuavo_model/external_models/lingbot-vla-v2"

# Optional local secrets (SwanLab key); never committed.
if [ -f "$WORK_ROOT/.swanlab.env" ]; then
  set -a
  . "$WORK_ROOT/.swanlab.env"
  set +a
fi

CFG="${CFG:-$WORK_ROOT/configs/train/task1_parts_pick.yaml}"
NORM="${NORM:-$WORK_ROOT/configs/norm_stats/task1_parts_pick.json}"
# Must match train.output_dir in CFG: checkpoints, runs/ and swanlog/ are all
# written under that path by the training code.
OUT="${OUT:-$WORK_ROOT/outputs/task1_parts_pick}"

# Hyperparameters (override from the environment; snapshotted into $OUT).
LR="${LR:-1.0e-4}"
SAVE_STEPS="${SAVE_STEPS:-20000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1}"

mkdir -p "$OUT/logs"
LOG="$OUT/logs/train-$(date +%Y%m%d-%H%M).log"

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-lingbotvla2}"

# Pin one GPU early so norm stats and training use the same device.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Hard preflight: no GPU or too little free space must fail before model load.
MIN_FREE_GB="${MIN_FREE_GB:-60}"
DISK_GUARD_FREE_GB="${DISK_GUARD_FREE_GB:-45}"
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[exp01] FAIL: no GPU visible (nvidia-smi -L is empty)"
  exit 2
fi

free_gb() { df -P -B1 "$1" | awk 'NR==2 {printf "%d", $4 / 1000000000}'; }
FREE_GB="$(free_gb "$WORK_ROOT")"
echo "[exp01] free before start: ${FREE_GB}GB (min ${MIN_FREE_GB}GB)"
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
  echo "[exp01] FAIL: not enough free space on $WORK_ROOT"
  exit 3
fi

# Keep compile/temp caches off the small root overlay.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORK_ROOT/cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORK_ROOT/cache/triton}"
export TMPDIR="${TMPDIR:-$WORK_ROOT/tmp}"
export HF_HOME="${HF_HOME:-$WORK_ROOT/cache/hf}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR" "$HF_HOME"

# 1. Idempotent SwanLab wire-in of the training entrypoint.
python "$REPO_ROOT/tools/swanlab/apply_patch.py"

# 2. Freeze VL + train action. apply_config.py is idempotent and writes a .bak
#    next to the YAML on the first change.
python "$REPO_ROOT/tools/swanlab/apply_config.py" "$CFG" \
  --lr "$LR" --save-steps "$SAVE_STEPS" --global-batch "$GLOBAL_BATCH_SIZE"

# 3. Fail fast if the YAML is not in the frozen-VL state. Parsed by hand (no
#    pyyaml dependency) so the check works on any training host.
python - "$CFG" <<'PY'
import re
import sys

lines = open(sys.argv[1], encoding="utf-8-sig").read().splitlines()
try:
    start = next(i for i, l in enumerate(lines) if l.rstrip() == "train:")
except StopIteration:
    raise SystemExit("[exp01] no top-level 'train:' block in the config")

train, indent = {}, " " * 2
for line in lines[start + 1:]:
    if re.match(r"^[A-Za-z_]", line):      # next top-level key
        break
    m = re.match(rf"^{indent}([A-Za-z_]\w*):(?:\s*(.*))?$", line)
    if m:
        train[m.group(1)] = (m.group(2) or "").strip()

bad = {k: train.get(k) for k in ("train_expert_only", "freeze_vision_encoder")
       if train.get(k) != "true"}
if bad:
    raise SystemExit(f"[exp01] config not frozen-VL: {bad}")
if "align_params" in train:
    raise SystemExit("[exp01] align_params still set; freezing would be bypassed")
print(f"[exp01] ok: train_expert_only=true freeze_vision_encoder=true "
      f"lr={train.get('lr')}")
PY

cp "$CFG" "$OUT/config.snapshot.${EXP_ID}.yaml"

cd "$LINGBOT_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export SWANLAB_ENABLE=1
export OPENLET_SWANLAB_PROJECT="${OPENLET_SWANLAB_PROJECT:-OpenLET}"
export OPENLET_SWANLAB_RUN_NAME="${OPENLET_SWANLAB_RUN_NAME:-${EXP_ID}_${EXP_NAME}_$(date +%m%d-%H%M)}"
export OPENLET_SWANLAB_LOGDIR="${OPENLET_SWANLAB_LOGDIR:-$OUT/swanlog}"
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

# Proactive guard: free the oldest DCP before the disk gets close to full.
python "$REPO_ROOT/tools/swanlab/disk_guard.py" \
  --checkpoints "$OUT/checkpoints" \
  --free-gb "$DISK_GUARD_FREE_GB" --interval 10 \
  >>"$OUT/logs/disk_guard.log" 2>&1 &
GUARD_PID=$!

trap 'kill $CLEAN_PID $GUARD_PID 2>/dev/null || true' EXIT

if [ ! -f "$NORM" ]; then
  echo "[norm] computing norm stats -> $NORM"
  bash train.sh scripts/compute_norm_stats.py "$CFG" --data.num_workers 4 2>&1 | tee "$LOG.norm"
fi

echo "[exp01] repo=$REPO_ROOT"
echo "[exp01] config=$CFG"
echo "[exp01] swanlab project=$OPENLET_SWANLAB_PROJECT run=$OPENLET_SWANLAB_RUN_NAME mode=$SWANLAB_MODE"
echo "[exp01] log=$LOG"
bash train.sh tasks/vla/train_lingbotvla.py "$CFG" 2>&1 | tee -a "$LOG"
