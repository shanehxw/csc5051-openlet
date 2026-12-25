#!/usr/bin/env bash
# Sourced by every bash in the image. Keep it side-effect free except exports.
APP_DIR="/root/letools-learning"

if [ -f /opt/ros/noetic/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/noetic/setup.bash
fi

if [ -f "${APP_DIR}/myenv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${APP_DIR}/myenv/bin/activate"
fi

export APP_DIR
# ros_noetic_py first: pure-python Noetic modules that import cleanly on 3.12.
export PYTHONPATH="${APP_DIR}:${APP_DIR}/ros_msgs:${APP_DIR}/ros_noetic_py:${APP_DIR}/ros_shim${PYTHONPATH:+:${PYTHONPATH}}"
export QWEN3VL_PATH="${QWEN3VL_PATH:-${APP_DIR}/models/Qwen3-VL-4B-Instruct}"
export KUAVO_DEPLOY_CONFIG="${KUAVO_DEPLOY_CONFIG:-${APP_DIR}/configs/deploy/deploy.yaml}"
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://127.0.0.1:11311}"
export ROS_IP="${ROS_IP:-127.0.0.1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
