#!/usr/bin/env bash
# OpenLET 2026 winter · one-command packaging for a self-contained VLA image.
#
#   ./package_openlet.sh check
#   ./package_openlet.sh prepare
#   ./package_openlet.sh build
#   ./package_openlet.sh test
#   ./package_openlet.sh export
#   ./package_openlet.sh all
#   ./package_openlet.sh clean [--all]
#
# Main env knobs (all optional):
#   TEAM_NAME=OPENLET              file prefix: <TEAM_NAME>_task1
#   TASK=1                         only task1 is prepared by this kit
#   NAME=<TEAM_NAME>_task<TASK>    tar/zip/container/image name
#   MODEL_DIR=.../hf_ckpt_40k      float32 task1 checkpoint
#   MODEL_DTYPE=bf16               bf16 halves 24.9GB -> ~12.5GB (recommended)
#   QWEN_DIR=.../Qwen3-VL-4B-Instruct
#   SOURCE_ENV=letools             conda env used for conda-pack
#   BUILD_DIR=$ROOT/build          context + env archive
#   DIST_DIR=$ROOT/dist            tar/zip output
#   IMAGE_TAG=latest
#   FORCE=1                        overwrite prepared model/context
#   SKIP_ENV=1                     prepare code/model without conda-pack
#   ALLOW_NO_FLASH_ATTN=1          build even if flash-attn is missing (not recommended)
#
# The script refuses to build when disk space, CUDA torch, transformers or the
# model files are insufficient. It never modifies the source checkpoint.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEAM_NAME="${TEAM_NAME:-OPENLET}"
TASK="${TASK:-1}"
case "${TASK}" in
    1) TASK_NAME="task1_parts_pick" ;;
    *) echo "only TASK=1 is implemented by this kit" >&2; exit 2 ;;
esac
NAME="${NAME:-${TEAM_NAME}_task${TASK}}"
IMAGE_NAME="${IMAGE_NAME:-$(printf '%s' "${NAME}" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9_.-' '-')}"
# Keep tar/zip/container names identical to the image name.  The official
# rule is "<team-or-person>_task1"; ASCII lowercase is the safe form.
NAME="${IMAGE_NAME}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
BASE_IMAGE="${BASE_IMAGE:-ros:noetic-ros-core-focal}"
SKIP_APT="${SKIP_APT:-0}"

MODEL_DIR="${MODEL_DIR:-/path/to/work/MODEL/OpenLET_task1/hf_ckpt_40k}"
QWEN_DIR="${QWEN_DIR:-/path/to/work/MODEL/OpenLET_task1/Qwen3-VL-4B-Instruct}"
SRC_REPO="${SRC_REPO:-/path/to/work/CODE_REPOSITORY/OpenLET/LeTools-Learning}"
ROS_PY_SHIM="${ROS_PY_SHIM:-/path/to/work/ENVIRONMENTS/ros_noetic_py}"
ROS_WS="${ROS_WS:-/path/to/work/CODE_REPOSITORY/OpenLET/kuavo-ros-opensource}"
SOURCE_ENV="${SOURCE_ENV:-letools}"
MODEL_DTYPE="${MODEL_DTYPE:-bf16}"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build}"
DIST_DIR="${DIST_DIR:-${ROOT}/dist}"
CTX="${BUILD_DIR}"
APP_IN_IMAGE="/root/letools-learning"

CONDA_BASE="${CONDA_BASE:-/path/to/work/ENVIRONMENTS/anaconda3}"
CONDA_BIN="${CONDA_BIN:-${CONDA_BASE}/bin/conda}"
CONDA_PACK="${CONDA_PACK:-${CONDA_BASE}/bin/conda-pack}"

log()  { printf '\033[1;34m[openlet]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[openlet][WARN]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[openlet][ERROR]\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

avail_gb() {
    df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'
}

need_space() {
    local path="$1" need="$2" what="$3"
    local free
    free="$(avail_gb "$path")"
    [ -n "${free}" ] || die "cannot read free space for ${path}"
    if [ "${free}" -lt "${need}" ]; then
        die "${what}: need about ${need}GB free at ${path}, only ${free}GB available. See README '磁盘与构建机要求'."
    fi
    log "${what}: ${free}GB free at ${path} (need ~${need}GB)"
}

conda_run() {
    "${CONDA_BIN}" run --no-capture-output -n "${SOURCE_ENV}" "$@"
}

first_safetensors_dtype() {
    python3 - "$1" <<'PY'
import json, struct, sys
with open(sys.argv[1], "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
dtypes = {v["dtype"] for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
print(",".join(sorted(dtypes)))
PY
}

# ---------------------------------------------------------------- checks
check_prereqs() {
    log "checking prerequisites"
    [ -d "${SRC_REPO}" ] || die "source repo not found: ${SRC_REPO}"
    [ -f "${SRC_REPO}/setup.py" ] || die "not a LeTools-Learning checkout: ${SRC_REPO}"
    [ -f "${SRC_REPO}/third_party/lerobot/pyproject.toml" ] || die "lerobot submodule missing"
    [ -d "${MODEL_DIR}" ] || die "model dir not found: ${MODEL_DIR}"
    [ -f "${MODEL_DIR}/model.safetensors.index.json" ] || die "model index missing in ${MODEL_DIR}"
    local shards
    shards=$(find "${MODEL_DIR}" -maxdepth 1 -name '*.safetensors' | wc -l)
    [ "${shards}" -ge 1 ] || die "no safetensors in ${MODEL_DIR}"
    log "model shards: ${shards}, size: $(du -sh "${MODEL_DIR}" | awk '{print $1}')"
    [ -d "${QWEN_DIR}" ] || die "Qwen dir not found: ${QWEN_DIR}"
    for f in config.json preprocessor_config.json tokenizer_config.json tokenizer.json; do
        [ -f "${QWEN_DIR}/${f}" ] || die "Qwen ${f} missing in ${QWEN_DIR}"
    done
    [ -d "${ROS_WS}/devel/lib/python3/dist-packages/kuavo_msgs" ] || \
        warn "kuavo_msgs not found under ${ROS_WS}; message imports may fail"
    have docker || die "docker not found"
    have zip || die "zip not found"
    have rsync || die "rsync not found"
    have python3 || die "python3 not found"
    docker info >/dev/null 2>&1 || die "docker daemon not available"
}

check_env() {
    log "checking conda env: ${SOURCE_ENV}"
    [ -x "${CONDA_BIN}" ] || die "conda not found: ${CONDA_BIN}"
    [ -x "${CONDA_PACK}" ] || die "conda-pack not found: ${CONDA_PACK}"
    if ! conda_run python - <<'PY'
import sys
try:
    import torch
except Exception as e:
    raise SystemExit(f"torch import failed: {e}")
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if torch.version.cuda is None:
    raise SystemExit("torch is a CPU build; install a CUDA build in this env")
try:
    import transformers
    print("transformers", transformers.__version__)
except Exception as e:
    raise SystemExit(f"transformers import failed: {e}")
try:
    import lerobot
    print("lerobot", getattr(lerobot, "__version__", "?"))
except Exception as e:
    raise SystemExit(f"lerobot import failed: {e}")
try:
    import flash_attn
    print("flash_attn", getattr(flash_attn, "__version__", "?"))
except Exception as e:
    print("flash_attn missing:", e)
PY
    then
        die "conda env ${SOURCE_ENV} is not a GPU inference environment (need CUDA torch + transformers)"
    fi
    if ! conda_run python -c 'import flash_attn' >/dev/null 2>&1; then
        if [ "${ALLOW_NO_FLASH_ATTN:-0}" != "1" ]; then
            die "flash_attn missing in ${SOURCE_ENV}. Install it or set ALLOW_NO_FLASH_ATTN=1 (not recommended)."
        fi
        warn "flash_attn missing; build continues because ALLOW_NO_FLASH_ATTN=1"
    fi
}

check_space_prepare() {
    local src_gb env_gb need
    src_gb=$(du -sBG "${MODEL_DIR}" | awk '{print $1}' | tr -dc '0-9')
    if [ "${MODEL_DTYPE}" = "bf16" ]; then
        need=$(( src_gb / 2 + 6 ))
    else
        need=$(( src_gb + 6 ))
    fi
    if conda env list | awk '{print $1}' | grep -qx "${SOURCE_ENV}"; then
        env_gb=$(du -sBG "${CONDA_BASE}/envs/${SOURCE_ENV}" 2>/dev/null | awk '{print $1}' | tr -dc '0-9')
        need=$(( need + env_gb / 2 + 3 ))
    fi
    mkdir -p "${BUILD_DIR}"
    need_space "${BUILD_DIR}" "${need}" "prepare context"
}

# -------------------------------------------------------------- prepare
link_or_copy() {
    local src="$1" dst="$2"
    if [ "$(stat -c %d "${src}")" = "$(stat -c %d "$(dirname "${dst}")")" ]; then
        ln "${src}" "${dst}"
    else
        cp --reflink=auto --preserve=mode,timestamps "${src}" "${dst}"
    fi
}

copy_tree() {
    local src="$1" dst="$2"
    mkdir -p "${dst}"
    local f rel
    while IFS= read -r -d '' f; do
        rel="${f#${src}/}"
        mkdir -p "$(dirname "${dst}/${rel}")"
        link_or_copy "${f}" "${dst}/${rel}"
    done < <(find "${src}" -type f -print0)
}

prepare_repo() {
    log "preparing code tree in ${CTX}/LeTools-Learning"
    mkdir -p "${CTX}/LeTools-Learning"
    rsync -a --delete \
        --exclude='.git/' \
        --exclude='.github/' \
        --exclude='log/' \
        --exclude='outputs/' \
        --exclude='build/' \
        --exclude='datasets/' \
        --exclude='myenv/' \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='*.tar' \
        --exclude='*.tar.gz' \
        --exclude='*.zip' \
        --exclude='kuavo_model/.runtime_staging/' \
        "${SRC_REPO}/" "${CTX}/LeTools-Learning/"

    mkdir -p "${CTX}/LeTools-Learning/configs/openlet/task1" \
             "${CTX}/LeTools-Learning/configs/deploy" \
             "${CTX}/ros_msgs"
    cp -a "${ROOT}/configs/task1/." "${CTX}/LeTools-Learning/configs/openlet/task1/"
    cp -a "${ROOT}/configs/task1/deploy.yaml" "${CTX}/LeTools-Learning/configs/deploy/deploy.yaml"
    # sim auto_test does not use rosbag; the import only breaks Python 3.12
    # when the Noetic python3-roslz4 extension is unavailable.
    sed -i '/^import rosbag$/d' "${CTX}/LeTools-Learning/kuavo_deploy/src/scripts/script_auto_test.py" || true
    # LeRobot 0.5.2 moved hf_transform_to_torch from datasets.utils to io_utils.
    sed -i 's#from lerobot.datasets.utils import hf_transform_to_torch#from lerobot.datasets.io_utils import hf_transform_to_torch#' \
        "${CTX}/LeTools-Learning/kuavo_model/external_models/lingbot-vla-v2/lingbotvla/data/vla_data/base_dataset.py" || true
    rm -rf "${CTX}/openlet"
    cp -a "${ROOT}/openlet" "${CTX}/openlet"
    chmod +x "${CTX}/openlet/"*.sh "${CTX}/openlet/bin/"* 2>/dev/null || true

    local pkg
    for pkg in kuavo_msgs ocs2_msgs kuavo_ros_interfaces leju_mobile_base_msgs kuavo_sdk; do
        if [ -d "${ROS_WS}/devel/lib/python3/dist-packages/${pkg}" ]; then
            cp -a "${ROS_WS}/devel/lib/python3/dist-packages/${pkg}" "${CTX}/ros_msgs/"
        fi
    done
    [ -d "${CTX}/ros_msgs/kuavo_msgs" ] || warn "kuavo_msgs was not copied; check ROS_WS"

    # Pure-python Noetic modules so Python 3.12 can import rospy/msg types.
    if [ -d "${ROS_PY_SHIM}" ]; then
        rm -rf "${CTX}/ros_noetic_py"
        cp -a "${ROS_PY_SHIM}" "${CTX}/ros_noetic_py"
        log "ros_noetic_py: $(du -sh "${CTX}/ros_noetic_py" | awk '{print $1}')"
    else
        warn "ros_noetic_py not found at ${ROS_PY_SHIM}; openlet-eval may fail on Python 3.12"
    fi
}

prepare_model() {
    local dst="${CTX}/models/OpenLET_task1/hf_ckpt"
    local marker="${CTX}/models/OpenLET_task1/.source"
    mkdir -p "$(dirname "${dst}")"

    if [ -f "${marker}" ] && [ "${FORCE:-0}" != "1" ]; then
        if [ "$(cat "${marker}")" = "${MODEL_DIR}|${MODEL_DTYPE}" ] && [ -f "${dst}/model.safetensors.index.json" ]; then
            log "model already prepared: ${dst}"
            return
        fi
    fi

    rm -rf "${CTX}/models/OpenLET_task1"
    mkdir -p "${dst}"

    local dtype
    dtype="$(first_safetensors_dtype "$(find "${MODEL_DIR}" -maxdepth 1 -name '*.safetensors' | sort | head -1)")"
    log "source model dtype: ${dtype}"

    if [ "${MODEL_DTYPE}" = "bf16" ] && [ "${dtype}" != "BF16" ]; then
        log "converting model to bfloat16 (shard by shard, source untouched)"
        conda_run python "${ROOT}/tools/convert_ckpt_bf16.py" "${MODEL_DIR}" "${dst}" --force
    else
        log "linking/copying model files (no conversion)"
        copy_tree "${MODEL_DIR}" "${dst}"
    fi
    printf '%s|%s\n' "${MODEL_DIR}" "${MODEL_DTYPE}" > "${marker}"
    log "model prepared: $(du -sh "${dst}" | awk '{print $1}')"
}

prepare_qwen() {
    log "preparing Qwen processor"
    local dst="${CTX}/models/Qwen3-VL-4B-Instruct"
    rm -rf "${dst}"
    copy_tree "${QWEN_DIR}" "${dst}"
    log "Qwen files: $(du -sh "${dst}" | awk '{print $1}')"
}

prepare_env() {
    if [ "${SKIP_ENV:-0}" = "1" ]; then
        warn "SKIP_ENV=1: not packing conda env; build will fail until openlet_env.tar.gz exists"
        return
    fi
    check_env
    log "packing conda env ${SOURCE_ENV} (this can take several minutes)"
    local out="${CTX}/openlet_env.tar.gz"
    local args=(-n "${SOURCE_ENV}" -o "${out}" --force)
    if [ "${CONDA_PACK_IGNORE:-0}" = "1" ]; then args+=(--ignore-missing-files); fi
    if ! "${CONDA_PACK}" "${args[@]}"; then
        die "conda-pack failed. Fix the env or see README 'conda-pack 报文件被覆盖'."
    fi
    [ -s "${out}" ] || die "conda-pack did not create ${out}"
    log "env archive: $(du -sh "${out}" | awk '{print $1}')"
}

prepare() {
    check_prereqs
    if [ "${SKIP_ENV:-0}" != "1" ]; then
        check_env
    fi
    check_space_prepare
    prepare_repo
    prepare_model
    prepare_qwen
    prepare_env
    cp -a "${ROOT}/docker/Dockerfile" "${CTX}/Dockerfile"
    cp -a "${ROOT}/docker/.dockerignore" "${CTX}/.dockerignore"
    {
        echo "NAME=${NAME}"
        echo "IMAGE_NAME=${IMAGE_NAME}:${IMAGE_TAG}"
        echo "TASK=${TASK_NAME}"
        echo "MODEL_SOURCE=${MODEL_DIR}"
        echo "MODEL_DTYPE=${MODEL_DTYPE}"
        echo "SOURCE_ENV=${SOURCE_ENV}"
        echo "BASE_IMAGE=${BASE_IMAGE}"
        echo "SKIP_APT=${SKIP_APT}"
        echo "PREPARED_AT=$(date -Iseconds)"
        echo "REPO_COMMIT=$(git -C "${SRC_REPO}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    } > "${CTX}/BUILD_INFO.txt"
    log "context ready: ${CTX}"
    log "next: $0 build"
}

# --------------------------------------------------------------- build
build() {
    [ -f "${CTX}/Dockerfile" ] || die "context not prepared; run '$0 prepare'"
    [ -f "${CTX}/openlet_env.tar.gz" ] || die "openlet_env.tar.gz missing; run '$0 prepare'"
    local root src_gb env_gb img_gb need free
    root="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || true)"
    [ -n "${root}" ] || root="/var/lib/docker"
    src_gb=$(du -sBG "${CTX}/models" | awk '{print $1}' | tr -dc '0-9')
    env_gb=$(du -sBG "${CTX}/openlet_env.tar.gz" | awk '{print $1}' | tr -dc '0-9')
    img_gb=$(( src_gb + env_gb + 5 ))
    # BuildKit keeps layers once; leave ~12GB for metadata/base deltas.
    need=$(( img_gb + 12 ))
    free="$(avail_gb "${root}")"
    [ -n "${free}" ] || die "cannot read docker root free space: ${root}"
    if [ "${free}" -lt "${need}" ] && [ "${SKIP_SPACE_CHECK:-0}" != "1" ]; then
        die "docker root ${root} needs ~${need}GB free (image ~${img_gb}GB + build workspace); only ${free}GB. Move Docker data-root, free space, or set SKIP_SPACE_CHECK=1 after checking manually."
    fi
    log "building ${IMAGE_NAME}:${IMAGE_TAG} (docker root ${root}, ~${img_gb}GB image)"
    DOCKER_BUILDKIT=1 docker build \
        --network=host \
        --progress=plain \
        --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
        --build-arg "SKIP_APT=${SKIP_APT}" \
        -t "${IMAGE_NAME}:${IMAGE_TAG}" \
        "${CTX}"
    docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" --format 'image id={{.Id}} size={{.Size}}' || true
    log "build finished"
}

# ---------------------------------------------------------------- test
test_image() {
    docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1 || die "image not found: ${IMAGE_NAME}:${IMAGE_TAG}"
    local load="${LOAD_MODEL:-0}"
    local mode="--static"
    [ "${load}" = "1" ] && mode="--load"
    log "running offline self-check (mode=${mode})"
    docker run --rm --gpus all --network none \
        --entrypoint bash \
        -e "OPENLET_LOAD_TIMEOUT=${OPENLET_LOAD_TIMEOUT:-900}" \
        -e "OPENLET_REQUIRE_GPU=1" \
        "${IMAGE_NAME}:${IMAGE_TAG}" -lc "openlet-selfcheck ${mode}"
}

# -------------------------------------------------------------- export
export_submission() {
    docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1 || die "image not found: ${IMAGE_NAME}:${IMAGE_TAG}"
    mkdir -p "${DIST_DIR}"
    local img_gb need free tar zip
    img_gb=$(docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" --format '{{.Size}}' | awk '{printf "%d", $1/1024/1024/1024}')
    need=$(( img_gb * 2 + 2 ))
    free="$(avail_gb "${DIST_DIR}")"
    [ -n "${free}" ] || die "cannot read free space: ${DIST_DIR}"
    if [ "${free}" -lt "${need}" ]; then
        die "export needs ~${need}GB free at ${DIST_DIR} (tar + zip); only ${free}GB"
    fi

    tar="${DIST_DIR}/${NAME}.tar"
    zip="${DIST_DIR}/${NAME}.zip"
    rm -f "${tar}" "${zip}" "${DIST_DIR}/run_with_gpu.sh"

    sed -e "s|@IMAGE_NAME@|${IMAGE_NAME}|g" \
        -e "s|@CONTAINER_NAME@|${IMAGE_NAME}|g" \
        "${ROOT}/run_with_gpu.template.sh" > "${DIST_DIR}/run_with_gpu.sh"
    chmod +x "${DIST_DIR}/run_with_gpu.sh"
    bash -n "${DIST_DIR}/run_with_gpu.sh"

    log "saving image to ${tar} (this can take 10+ minutes)"
    docker save -o "${tar}" "${IMAGE_NAME}:${IMAGE_TAG}"
    if [ "${SKIP_ZIP:-0}" = "1" ]; then
        ( cd "${DIST_DIR}" && sha256sum "$(basename "${tar}")" run_with_gpu.sh > "${NAME}.sha256" )
        log "SKIP_ZIP=1: tar only, no zip"
        log "output: ${tar}"
        log "run_with_gpu.sh: ${DIST_DIR}/run_with_gpu.sh"
        return
    fi
    log "compressing tar + run_with_gpu.sh into ${zip} (level ${ZIP_LEVEL:-9})"
    ( cd "${DIST_DIR}" && zip "-${ZIP_LEVEL:-9}" -j "${zip}" "$(basename "${tar}")" run_with_gpu.sh )
    ( cd "${DIST_DIR}" && sha256sum "$(basename "${tar}")" run_with_gpu.sh > "${NAME}.sha256" )

    log "zip contents:"
    unzip -l "${zip}" | sed -n '1,10p'
    log "output: ${zip}"
    log "upload rule: <队伍/个人姓名>_task${TASK}.zip; tar and run_with_gpu.sh inside"
    log "note: files larger than ~5GB may need retries on the official upload page"
}

# --------------------------------------------------------------- clean
clean() {
    if [ "${2:-}" = "--all" ]; then
        log "removing ${BUILD_DIR} and ${DIST_DIR}"
        rm -rf "${BUILD_DIR}" "${DIST_DIR}"
    else
        log "removing ${BUILD_DIR}"
        rm -rf "${BUILD_DIR}"
    fi
}

# ---------------------------------------------------------------- main
cmd="${1:-}"
case "${cmd}" in
    check)
        check_prereqs
        ( check_env ) || true
        echo
        echo "model: ${MODEL_DIR}"
        echo "qwen : ${QWEN_DIR}"
        echo "repo : ${SRC_REPO}"
        echo "env  : ${SOURCE_ENV}"
        echo "out  : ${NAME}"
        ;;
    prepare) prepare ;;
    build)   build ;;
    test)    test_image ;;
    export)  export_submission ;;
    all)     prepare; build; test_image; export_submission ;;
    clean)   clean "$@" ;;
    *)
        sed -n '2,30p' "${BASH_SOURCE[0]}"
        exit 2
        ;;
esac
