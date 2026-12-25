#!/usr/bin/env python3
"""Remote-eval sidecar: JPEG-encode observations before ZMQ sends.

Timing is NOT instrumented here.  Use:
  - latency_chunks.csv `infer_ms` as end-to-end chunk total;
  - a separately measured cloud-local inference time;
  - latency_steps.csv `env_step_ms` for simulation time.

This file lives outside the LeTools repo and is not used by the submission
Docker image.
"""
import os
import sys

import cv2
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_REPO = os.path.normpath(
    os.path.join(_HERE, "..", "..", "10_assets", "code", "LeTools-Learning")
)
REPO = os.environ.get("OPENLET_LETOOLS", _DEFAULT_REPO)
sys.path.insert(0, REPO)

from kuavo_deploy.kuavo_service.client import PolicyClient  # noqa: E402


def _encode_jpeg(value):
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


_orig_prepare_obs = PolicyClient._prepare_obs


def _prepare_obs_jpeg(self, obs_dict):
    payload = dict(obs_dict)
    total = 0
    for key, value in list(payload.items()):
        if "images" in key:
            encoded = _encode_jpeg(value)
            payload[key] = encoded
            total += len(encoded)
    if os.environ.get("OPENLET_DEBUG_PAYLOAD") == "1":
        print(f"[remote-eval] image payload = {total / 1024.0:.1f} KiB", flush=True)
    return _orig_prepare_obs(self, payload)


PolicyClient._prepare_obs = _prepare_obs_jpeg


if __name__ == "__main__":
    script = os.path.join(REPO, "kuavo_deploy/src/scripts/script_auto_test.py")
    sys.argv = [script] + sys.argv[1:]
    runpy = __import__("runpy")
    runpy.run_path(script, run_name="__main__")
