#!/usr/bin/env bash
# OpenLET submission Docker preflight.
#
# Usage:
#   ./check_submission_docker.sh <image:tag> [--run-with-gpu /path/to/run_with_gpu.sh]
#
# Optional env:
#   WORKDIR=/root/kuavo_data_challenge   # repo root inside the image
#   MODEL_DIR=/root/.../hf_ckpt          # checkpoint dir; auto-detected if empty
#   DEPLOY_CONFIG=/root/.../task1*.yaml  # deploy yaml; auto-detected if empty
#   SMOKE_CMD='...'                      # optional extra command to run offline
#
# The container is started with:
#   --gpus all --network none
# and no host bind mounts.  A failure here means the image is not self-contained.
set -uo pipefail

IMAGE="${1:-}"
RUN_WITH_GPU=""
if [[ "${2:-}" == "--run-with-gpu" ]]; then
    RUN_WITH_GPU="${3:-}"
fi

if [[ -z "$IMAGE" ]]; then
    echo "usage: $0 <image:tag> [--run-with-gpu /path/to/run_with_gpu.sh]" >&2
    exit 2
fi

WORKDIR="${WORKDIR:-/root/kuavo_data_challenge}"
MODEL_DIR="${MODEL_DIR:-}"
DEPLOY_CONFIG="${DEPLOY_CONFIG:-}"
SMOKE_CMD="${SMOKE_CMD:-}"

pass=0
fail=0
warn=0
ok()   { printf '  [PASS] %s\n' "$*"; pass=$((pass+1)); }
bad()  { printf '  [FAIL] %s\n' "$*"; fail=$((fail+1)); }
note() { printf '  [WARN] %s\n' "$*"; warn=$((warn+1)); }

echo "============================================================"
echo "OpenLET Docker preflight"
echo "image      : $IMAGE"
echo "workdir    : $WORKDIR"
echo "no network : yes (--network none)"
echo "no mounts  : yes"
echo "============================================================"

# ---------- host-side checks ----------
echo "[1] image / launch script"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    ok "image exists"
else
    bad "image not found: $IMAGE"
    echo "RESULT: FAIL ($fail failed)"
    exit 1
fi

if [[ -n "$RUN_WITH_GPU" ]]; then
    if [[ -f "$RUN_WITH_GPU" ]]; then
        ok "run_with_gpu.sh exists: $RUN_WITH_GPU"
    else
        bad "run_with_gpu.sh not found: $RUN_WITH_GPU"
    fi
    if [[ -f "$RUN_WITH_GPU" ]]; then
        if grep -qE -- '--gpus[= ]all|--runtime[= ]nvidia' "$RUN_WITH_GPU"; then
            ok "run_with_gpu.sh requests GPU"
        else
            bad "run_with_gpu.sh does not request --gpus all / nvidia runtime"
        fi
        if grep -qE -- '--net[= ]host|--network[= ]host' "$RUN_WITH_GPU"; then
            note "run_with_gpu.sh uses host network (allowed at runtime, but must not download anything)"
        fi
        if grep -qE -- '-v[ =]/home|--volume[= ]/home|/root/kuavo_ws:/root/kuavo_ws' "$RUN_WITH_GPU"; then
            bad "run_with_gpu.sh bind-mounts a host source tree; submission must be self-contained"
        fi
        if grep -qE -- 'wget |curl |docker pull|apt-get update' "$RUN_WITH_GPU"; then
            bad "run_with_gpu.sh performs network/package downloads"
        fi
        if grep -qE -- 'xhost|DISPLAY=' "$RUN_WITH_GPU"; then
            note "run_with_gpu.sh depends on X11/DISPLAY; official headless run may fail"
        fi
    fi
else
    note "no --run-with-gpu supplied; launch-script checks skipped"
fi

# ---------- in-container checks ----------
echo "[2] container starts offline with GPU"
if ! docker run --rm --gpus all --network none --entrypoint bash "$IMAGE" -lc 'true' >/dev/null 2>&1; then
    bad "container cannot start with --gpus all --network none"
    echo "RESULT: FAIL ($fail failed)"
    exit 1
fi
ok "container starts with --gpus all --network none"

docker run --rm --gpus all --network none \
    --entrypoint bash \
    -e "WORKDIR=$WORKDIR" -e "MODEL_DIR=$MODEL_DIR" -e "DEPLOY_CONFIG=$DEPLOY_CONFIG" \
    -e "SMOKE_CMD=$SMOKE_CMD" \
    "$IMAGE" -lc '
set -uo pipefail
pass=0; fail=0; warn=0
ok(){ printf "  [PASS] %s\n" "$*"; pass=$((pass+1)); }
bad(){ printf "  [FAIL] %s\n" "$*"; fail=$((fail+1)); }
note(){ printf "  [WARN] %s\n" "$*"; warn=$((warn+1)); }

echo "[3] ROS / Python / GPU"
if [ -f /opt/ros/noetic/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/noetic/setup.bash
    ok "ROS Noetic found"
else
    bad "ROS Noetic missing (/opt/ros/noetic)"
fi

python3 - <<"PY"
import importlib, sys
for name in ("torch", "yaml", "numpy", "rospy"):
    try:
        m = importlib.import_module(name)
        print(f"  [PASS] import {name}")
    except Exception as e:
        print(f"  [FAIL] import {name}: {type(e).__name__}: {e}")
try:
    import torch
    print(f"  [PASS] torch {torch.__version__} cuda={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("  [FAIL] torch.cuda.is_available() is False")
except Exception as e:
    print(f"  [FAIL] torch probe: {e}")
PY

echo "[4] model / deploy config"
MODEL_DIR="${MODEL_DIR:-}"
if [ -z "$MODEL_DIR" ]; then
    MODEL_DIR=$(find /root -maxdepth 5 -name model.safetensors.index.json -printf "%h\n" 2>/dev/null | head -1)
fi
if [ -n "$MODEL_DIR" ] && [ -d "$MODEL_DIR" ]; then
    shards=$(find "$MODEL_DIR" -maxdepth 1 -name "*.safetensors" | wc -l)
    if [ "$shards" -eq 6 ]; then ok "6 safetensors shards"; else note "safetensors shards=$shards (task1 expects 6)"; fi
    [ -f "$MODEL_DIR/model.safetensors.index.json" ] && ok "index json present" || bad "index json missing"
    [ -f "$MODEL_DIR/config.json" ] && ok "config.json present" || bad "config.json missing"
    python3 - "$MODEL_DIR" <<"PY"
import json, sys, os
d=sys.argv[1]
idx=json.load(open(os.path.join(d,"model.safetensors.index.json")))
print("  [PASS] index total_size:", idx["metadata"]["total_size"])
print("  [PASS] index tensors   :", len(idx["weight_map"]))
PY
else
    bad "checkpoint dir not found (set MODEL_DIR)"
fi

if [ -z "$DEPLOY_CONFIG" ]; then
    DEPLOY_CONFIG=$(find "$WORKDIR" -path "*configs/deploy*" -name "*task1*.yaml" 2>/dev/null | head -1)
fi
if [ -n "$DEPLOY_CONFIG" ] && [ -f "$DEPLOY_CONFIG" ]; then
    ok "deploy config: $DEPLOY_CONFIG"
    python3 - "$DEPLOY_CONFIG" <<"PY"
import sys, yaml
c=yaml.safe_load(open(sys.argv[1])) or {}
env=c.get("env",{}) or {}
inf=c.get("inference",{}) or {}
checks={
 "image_size": (env.get("image_size"), [640,480]),
 "head_init": (env.get("head_init"), [0.0,0.209]),
 "which_arm": (env.get("which_arm"), "right"),
 "eef_type": (env.get("eef_type"), "sg100"),
 "camera_encoding": (env.get("camera_encoding"), "jpeg"),
 "task_prompt": (inf.get("task_prompt"), "Pick and Place"),
 "max_episode_steps": (inf.get("max_episode_steps"), 700),
}
for k,(got,want) in checks.items():
    if got == want:
        print(f"  [PASS] {k} = {got!r}")
    else:
        print(f"  [FAIL] {k} = {got!r}, expected {want!r}")
PY
else
    note "deploy config not found; set DEPLOY_CONFIG"
fi

echo "[5] image hygiene"
if find /root -maxdepth 6 \( -name run_remote_eval.py -o -name serve_jpeg.py -o -name openlet_remote_eval \) 2>/dev/null | grep -q .; then
    bad "remote-eval sidecar found inside image"
else
    ok "no remote-eval sidecar"
fi
if env | grep -q "OPENLET_JPEG_TRANSPORT"; then
    bad "OPENLET_JPEG_TRANSPORT env leaked into image"
else
    ok "no JPEG-transport env"
fi
if grep -RInE "/path/to/home|/path/to/openlet" "$WORKDIR" 2>/dev/null | head -5 | grep -q .; then
    bad "host/cloud absolute paths found under $WORKDIR"
    grep -RInE "/path/to/home|/path/to/openlet" "$WORKDIR" 2>/dev/null | head -5 | sed "s/^/         /"
else
    ok "no host/cloud absolute paths under workdir"
fi
if python3 -m pip list --editable 2>/dev/null | grep -q .; then
    note "editable installs present; submission should use non-editable installs"
else
    ok "no editable installs"
fi

if [ -n "$SMOKE_CMD" ]; then
    echo "[6] optional smoke command"
    if timeout 120 bash -lc "$SMOKE_CMD"; then ok "SMOKE_CMD passed"; else bad "SMOKE_CMD failed"; fi
fi

echo "RESULT: PASS=$pass FAIL=$fail WARN=$warn"
[ "$fail" -eq 0 ]
'
rc=$?
echo "============================================================"
if [[ $rc -eq 0 ]]; then
    echo "RESULT: PASS"
else
    echo "RESULT: FAIL"
fi
exit $rc
