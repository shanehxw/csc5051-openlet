#!/usr/bin/env python3
"""Cloud-only sidecar for remote evaluation (JPEG decode only).

Decodes JPEG observation payloads produced by
MODEL/OpenLET_task1/eval/run_remote_eval.py, then runs the unmodified
kuavo_server/serve.py.

No timing wrappers: timing is computed from the client-side chunk total minus
a separately measured server-local inference time.  This file is outside the
LeTools repo and is not used by the submission Docker image.
"""
import os
import runpy
import sys

import cv2
import numpy as np

REPO = os.environ.get("OPENLET_LETOOLS", "/path/to/openlet/LeTools-Learning")
sys.path.insert(0, REPO)

import kuavo_server.adapters.lingbot_vla_v2 as adapter  # noqa: E402

_orig_as_hwc_uint8 = adapter._as_hwc_uint8


def _as_hwc_uint8_maybe_jpeg(image):
    if isinstance(image, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(bytes(image), dtype=np.uint8)
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("JPEG decode failed in remote-eval sidecar")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return _orig_as_hwc_uint8(image)


adapter._as_hwc_uint8 = _as_hwc_uint8_maybe_jpeg
# The warmup signature check expects an array; skip it for byte payloads.
adapter.LingBotVlaV2Adapter._warn_on_warmup_mismatch = lambda self, obs: None

if __name__ == "__main__":
    serve = os.path.join(REPO, "kuavo_server/serve.py")
    runpy.run_path(serve, run_name="__main__")
