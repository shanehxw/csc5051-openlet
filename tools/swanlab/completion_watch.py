"""Completion watcher for exp01.

Checks every 60 seconds. When the 40000-step checkpoint is written and the
training process has exited, sends one signed Feishu summary and stops.

Also alerts if the process exits before a complete 40000 checkpoint exists.
"""

import argparse
import base64
import glob
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

DEFAULT_LOG = "/root/rivermind-data/outputs/task1_parts_pick/logs/train-20261201-0634.log"
DEFAULT_CKPT = "/root/rivermind-data/outputs/task1_parts_pick/checkpoints"
DEFAULT_ENV = "/root/rivermind-data/.notify.env"
TARGET_STEP = 40000


def read_env(path):
    webhook = secret = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("FEISHU_WEBHOOK="):
            webhook = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif line.startswith("FEISHU_SECRET="):
            secret = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not webhook:
        raise SystemExit(f"no FEISHU_WEBHOOK in {path}")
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


def tail(path, n=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def alive():
    try:
        return bool(
            subprocess.check_output(
                ["pgrep", "-f", "tasks/vla/train_lingbotvla.py"], text=True
            ).strip()
        )
    except Exception:
        return False


def field(text, key):
    vals = re.findall(rf"(?:^|[,;]\s*){re.escape(key)}\s+([0-9.eE+\-]+)", text, re.M)
    return vals[-1] if vals else "?"


def step(text):
    vals = re.findall(r"Step (\d+)/", text)
    return vals[-1] if vals else "?"


def hf_ready(hf_dir):
    if not os.path.isfile(os.path.join(hf_dir, "config.json")):
        return False
    for path in glob.glob(os.path.join(hf_dir, "*.safetensors")):
        try:
            if os.path.getsize(path) > 1_000_000_000:
                return True
        except OSError:
            pass
    return False


def du_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--checkpoints", default=DEFAULT_CKPT)
    ap.add_argument("--env-file", default=DEFAULT_ENV)
    ap.add_argument("--interval", type=float, default=60.0)
    args = ap.parse_args()

    webhook, secret = read_env(args.env_file)
    final_dir = os.path.join(args.checkpoints, f"global_step_{TARGET_STEP}")
    hf_dir = os.path.join(final_dir, "hf_ckpt")
    warned_dead = False

    print(f"[donewatch] watching {final_dir}; interval={args.interval}s", flush=True)
    while True:
        text = tail(args.log)
        reached = f"Reached max_steps={TARGET_STEP}" in text
        saved = "Distributed checkpoint saved" in text
        ready = hf_ready(hf_dir)
        running = alive()
        cur = step(text)
        print(
            f"[donewatch] {time.strftime('%F %T')} step={cur} "
            f"reached={reached} saved={saved} hf_ready={ready} alive={running}",
            flush=True,
        )

        if ready and not running:
            disk = shutil.disk_usage(args.checkpoints).free / 1e9
            hf_gb = du_gb(hf_dir)
            dcp_gb = du_gb(os.path.join(final_dir, "model")) + du_gb(
                os.path.join(final_dir, "optimizer")
            )
            send(webhook, secret, "\n".join([
                "[OpenLET] exp01 训练完成",
                f"1. 最终 step：{cur}",
                f"2. 最终 Loss：{field(text, 'Loss')}",
                f"3. checkpoint：{hf_dir}",
                f"4. hf_ckpt 大小：{hf_gb:.1f} GB",
                f"5. DCP 大小：{dcp_gb:.1f} GB",
                f"6. 数据盘可用：{disk:.1f} GB",
                "7. 下一步：对比 20k / 40k，跑 10 episode",
            ]))
            print("[donewatch] completion sent", flush=True)
            return

        if not running and not warned_dead:
            send(webhook, secret, "\n".join([
                "[OpenLET] exp01 进程已退出",
                f"1. 最后 step：{cur}",
                f"2. 40000 checkpoint 是否就绪：{ready}",
                f"3. 路径：{hf_dir}",
                "4. 处理：检查 train 日志与 tmux exp01",
            ]))
            warned_dead = True

        time.sleep(max(30.0, args.interval))


if __name__ == "__main__":
    main()
