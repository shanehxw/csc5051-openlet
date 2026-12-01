#!/bin/bash
# exp00: 2-step smoke test. No checkpoint, isolated output, no compile.
#
# Checks: GPU visible, config is frozen-VL, 2 optimizer steps complete, loss
# is finite, and no checkpoint was written. Exit 0 = PASS.
set -euo pipefail

EXP_ID=exp00
EXP_NAME=smoke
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
OUT="${OUT:-$WORK_ROOT/outputs/${EXP_ID}_${EXP_NAME}}"
SMOKE_CFG="$OUT/config.smoke.yaml"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/smoke-$(date +%Y%m%d-%H%M).log"

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-lingbotvla2}"

# Pin one GPU early so norm stats and training use the same device.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "[exp00] repo=$REPO_ROOT"
echo "[exp00] config=$CFG"
echo "[exp00] out=$OUT"
echo "[exp00] log=$LOG"

# 1. Hard requirement: a visible GPU.
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[exp00] FAIL: no GPU visible (nvidia-smi -L is empty)" | tee -a "$LOG"
  exit 2
fi

MIN_FREE_GB="${MIN_FREE_GB:-60}"
free_gb() { df -P -B1 "$1" | awk 'NR==2 {printf "%d", $4 / 1000000000}'; }
FREE_GB="$(free_gb "$WORK_ROOT")"
echo "[exp00] free before start: ${FREE_GB}GB (min ${MIN_FREE_GB}GB)"
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
  echo "[exp00] FAIL: not enough free space on $WORK_ROOT" | tee -a "$LOG"
  exit 3
fi

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORK_ROOT/cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORK_ROOT/cache/triton}"
export TMPDIR="${TMPDIR:-$WORK_ROOT/tmp}"
export HF_HOME="${HF_HOME:-$WORK_ROOT/cache/hf}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR" "$HF_HOME"

# 2. Idempotent SwanLab wire-in of the training entrypoint.
python "$REPO_ROOT/tools/swanlab/apply_patch.py"

# 3. Norm stats (shared with the real run; only computed if missing).
if [ ! -f "$NORM" ]; then
  echo "[exp00] norm stats missing, computing -> $NORM"
  cd "$LINGBOT_ROOT"
  bash train.sh scripts/compute_norm_stats.py "$CFG" --data.num_workers 4 2>&1 | tee "$LOG.norm"
fi

# 4. Isolated copy of the config: frozen VL, no align, no checkpoint, no compile.
cp "$CFG" "$SMOKE_CFG"
python "$REPO_ROOT/tools/swanlab/apply_config.py" "$SMOKE_CFG" \
  --lr 1.0e-4 --save-steps 999999 --output-dir "$OUT" --global-batch 1

python - "$SMOKE_CFG" <<'PY'
import re
import sys

path = sys.argv[1]
text = open(path, encoding="utf-8").read()

def set_key(text, key, value):
    pattern = re.compile(rf"^(  {re.escape(key)}:\s*).*$", re.M)
    if not pattern.search(text):
        raise SystemExit(f"[exp00] missing train key: {key}")
    return pattern.sub(rf"\g<1>{value}", text, count=1)

text = set_key(text, "max_steps", "2")
text = set_key(text, "use_compile", "false")
text = set_key(text, "num_workers", "0")
open(path, "w", encoding="utf-8").write(text)
print(f"[exp00] smoke overrides: max_steps=2 use_compile=false num_workers=0")
PY

rm -rf "$OUT/checkpoints"

cd "$LINGBOT_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export OPENLET_SKIP_FINAL_SAVE=1
export SWANLAB_ENABLE=1
export OPENLET_SWANLAB_PROJECT="${OPENLET_SWANLAB_PROJECT:-OpenLET}"
export OPENLET_SWANLAB_RUN_NAME="${OPENLET_SWANLAB_RUN_NAME:-${EXP_ID}_${EXP_NAME}_$(date +%m%d-%H%M)}"
export SWANLAB_MODE="${SWANLAB_MODE:-local}"
export OPENLET_SWANLAB_LOGDIR="${OPENLET_SWANLAB_LOGDIR:-$OUT/swanlog}"

set +e
bash train.sh tasks/vla/train_lingbotvla.py "$SMOKE_CFG" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e

# 5. Assertions against the captured log.
FAIL=0
if [ "$RC" -ne 0 ]; then
  echo "[exp00] FAIL: train.sh exit=$RC"
  FAIL=1
fi
if ! grep -q "Step 2/" "$LOG"; then
  echo "[exp00] FAIL: did not reach Step 2"
  FAIL=1
fi
if grep -E "Loss[^,]*(nan|NaN)" "$LOG" >/dev/null; then
  echo "[exp00] FAIL: NaN loss"
  FAIL=1
fi
if find "$OUT/checkpoints" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | grep -q .; then
  echo "[exp00] FAIL: smoke run wrote a checkpoint"
  FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
  echo "[exp00] FAIL (log: $LOG)"
  exit 1
fi

echo "[exp00] PASS: 2 steps, finite loss, no checkpoint"
echo "[exp00] log: $LOG"
