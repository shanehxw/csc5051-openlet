#!/usr/bin/env bash
# OpenLET submission launcher (official skeleton, adapted for policy_type=client).
set -Eeuo pipefail

IMAGE_NAME="@IMAGE_NAME@"
CONTAINER_NAME="@CONTAINER_NAME@"
IMAGE_TAR="${IMAGE_NAME}.tar"

if [ "$(docker ps -aq -f name=${CONTAINER_NAME})" ]; then
    echo "Container exists. Removing..."
    docker rm -f "${CONTAINER_NAME}"
fi

EXISTING_IMAGE=$(docker images -q "$IMAGE_NAME")
if [ "$EXISTING_IMAGE" ]; then
    echo "Image $IMAGE_NAME already exists. Removing..."
    docker rmi -f "$IMAGE_NAME"
fi

if [ -f "$IMAGE_TAR" ]; then
    echo "Loading image from $IMAGE_TAR..."
    docker load -i "$IMAGE_TAR"
else
    echo "Error: $IMAGE_TAR not found!"
    exit 1
fi

DOCKER_COMMON_ARGS=(
    --gpus all
    --net=host
    --shm-size=8g
    -e ROS_MASTER_URI=http://127.0.0.1:11311
    -e ROS_IP=127.0.0.1
    --name "${CONTAINER_NAME}"
)

# Keep the container alive for `docker exec` in both TTY and non-TTY runs.
docker run -d "${DOCKER_COMMON_ARGS[@]}" "${IMAGE_NAME}" tail -f /dev/null
echo "Container ${CONTAINER_NAME} started in background."

# deploy.yaml uses policy_type=client, so the 5555 policy server must run.
docker exec -d "${CONTAINER_NAME}" bash -lc \
    'cd /root/letools-learning && mkdir -p log/openlet && exec openlet-serve > log/openlet/server.log 2>&1'
echo "Policy server starting in ${CONTAINER_NAME} (log: /root/letools-learning/log/openlet/server.log)."

if [[ -t 0 && -t 1 ]]; then
    exec docker exec -it "${CONTAINER_NAME}" bash
fi
echo "Container ${CONTAINER_NAME} is running; official evaluator can docker exec."
