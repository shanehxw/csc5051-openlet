"""Verify a HuggingFace safetensors checkpoint without loading weights."""

import argparse
import base64
import hashlib
import hmac
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

from safetensors import safe_open


def read_env(path):
    webhook = secret = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("FEISHU_WEBHOOK="):
            webhook = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif line.startswith("FEISHU_SECRET="):
            secret = line.split("=", 1)[1].strip().strip('"').strip("'")
    return webhook, secret


def send(webhook, secret, text):
    payload = {"msg_type": "text", "content": {"text": text}}
    if secret:
        ts = str(int(time.time()))
        sign = base64.b64encode(
            hmac.new(
                f"{ts}\n{secret}".encode("utf-8"), digestmod=hashlib.sha256
            ).digest()
        ).decode("utf-8")
        payload["timestamp"] = ts
        payload["sign"] = sign
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--env-file", default="/root/rivermind-data/.notify.env")
    args = ap.parse_args()

    root = Path(args.ckpt)
    cfg = json.loads((root / "config.json").read_text())
    idx = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = idx["weight_map"]
    files = sorted(set(weight_map.values()))

    actual = {}
    duplicates = []
    total_params = 0
    dtypes = set()
    shards_ok = 0
    total_bytes = 0

    for name in files:
        path = root / name
        total_bytes += path.stat().st_size
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            shards_ok += 1
            for key in keys:
                if key in actual:
                    duplicates.append(key)
                actual[key] = name
                sl = f.get_slice(key)
                shape = sl.get_shape()
                total_params += math.prod(shape)
                dtypes.add(str(sl.get_dtype()))

    index_keys = set(weight_map)
    actual_keys = set(actual)
    missing = sorted(index_keys - actual_keys)
    extra = sorted(actual_keys - index_keys)
    ok = not missing and not extra and not duplicates and shards_ok == len(files)

    lines = [
        "[OpenLET] 40k checkpoint 校验完成",
        f"1. 路径：{root}",
        f"2. shard：{shards_ok}/{len(files)} 可读",
        f"3. index keys：{len(index_keys)}，missing={len(missing)}，extra={len(extra)}，duplicate={len(duplicates)}",
        f"4. 参数量：{total_params:,}",
        f"5. dtype：{', '.join(sorted(dtypes))}",
        f"6. 总大小：{total_bytes / 1e9:.1f} GB",
        f"7. 结论：{'PASS' if ok else 'FAIL'}",
    ]
    if not ok:
        if missing:
            lines.append(f"8. missing 示例：{missing[:5]}")
        if extra:
            lines.append(f"9. extra 示例：{extra[:5]}")
        if duplicates:
            lines.append(f"10. duplicate 示例：{duplicates[:5]}")

    print("\n".join(lines), flush=True)

    if args.notify:
        webhook, secret = read_env(args.env_file)
        if webhook:
            print("[verify] feishu:", send(webhook, secret, "\n".join(lines)), flush=True)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
