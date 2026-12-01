"""Anomaly-only Feishu notifier for the OpenLET run.

Watches exp00 console / newest task1 log / disk-guard log and sends only:
  - exp00 failure
  - OOM
  - disk-guard critical warning

No PASS, step milestone or checkpoint messages. `--status` is manual.
Webhook and signature secret are read from a file, never from the repo.
"""

import argparse
import base64
import glob
import hashlib
import hmac
import json
import os
import re
import time
import urllib.request
from pathlib import Path

DEFAULT_CONSOLE = "/root/rivermind-data/exp00-console.log"
DEFAULT_TRAIN_GLOB = "/root/rivermind-data/outputs/task1_parts_pick/logs/train-*.log"
DEFAULT_GUARD = "/root/rivermind-data/outputs/task1_parts_pick/logs/disk_guard.log"
DEFAULT_STATE = "/root/rivermind-data/.notify_state.json"
DEFAULT_ENV = "/root/rivermind-data/.notify.env"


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


def feishu_sign(secret, timestamp):
    string_to_sign = f"{timestamp}\n{secret}"
    digest = hmac.new(
        string_to_sign.encode("utf-8"), digestmod=hashlib.sha256
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


def send(webhook, secret, text):
    payload = {"msg_type": "text", "content": {"text": text}}
    if secret:
        timestamp = str(int(time.time()))
        payload["timestamp"] = timestamp
        payload["sign"] = feishu_sign(secret, timestamp)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "replace")


def read_tail(path, nbytes=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ""


def newest(paths):
    files = [p for p in glob.glob(paths) if os.path.isfile(p)]
    return max(files, key=os.path.getmtime) if files else None


def load_state(path):
    try:
        return set(json.loads(Path(path).read_text()))
    except Exception:
        return set()


def save_state(path, state):
    Path(path).write_text(json.dumps(sorted(state)), encoding="utf-8")


def field_value(text, key):
    vals = re.findall(
        rf"(?:^|[,;]\s*){re.escape(key)}\s+([0-9.eE+\-]+)",
        text,
        flags=re.M,
    )
    return vals[-1] if vals else "?"


def step_value(text):
    vals = re.findall(r"Step (\d+)/", text)
    return vals[-1] if vals else "?"


def last_error_line(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"(Error|Exception|FAIL|Killed|FATAL)", line)
    ]
    return lines[-1][:300] if lines else "unknown"


def build_events(console, train_log, guard_log):
    events = {}
    if "[exp00] FAIL" in console:
        fails = [l.strip() for l in console.splitlines() if "[exp00] FAIL" in l]
        events["exp00_fail"] = "\n".join([
            "[OpenLET] exp00 冒烟失败",
            f"1. 失败阶段：{fails[0] if fails else 'unknown'}",
            f"2. 最后错误：{last_error_line(console)}",
            "3. 日志：/root/rivermind-data/outputs/exp00_smoke/logs/",
        ])

    if "CUDA out of memory" in train_log or "OutOfMemoryError" in train_log:
        events["oom_train"] = "\n".join([
            "[OpenLET] 训练 OOM",
            f"1. 当前 step：{step_value(train_log)}",
            "2. 处理：降低 batch / 关闭 compile / 冻结 vision",
        ])

    if "WARN" in guard_log and "no removable DCP left" in guard_log:
        frees = re.findall(r"free=([0-9.]+)GB", guard_log)
        events["disk_guard_warn"] = "\n".join([
            "[OpenLET] 磁盘守卫告警",
            f"1. 剩余空间：{frees[-1] if frees else '?'} GB",
            "2. 状态：没有可删除的旧 DCP",
            "3. 处理：检查 checkpoint 大小，必要时停止训练",
        ])

    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default=DEFAULT_CONSOLE)
    ap.add_argument("--train-glob", default=DEFAULT_TRAIN_GLOB)
    ap.add_argument("--guard", default=DEFAULT_GUARD)
    ap.add_argument("--state", default=DEFAULT_STATE)
    ap.add_argument("--env-file", default=DEFAULT_ENV)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    webhook, secret = read_env(args.env_file)

    if args.status:
        train = newest(args.train_glob)
        text = read_tail(train) if train else ""
        send(webhook, secret, "\n".join([
            "[OpenLET] exp01 当前状态",
            f"1. Step：{step_value(text)} / 40000",
            f"2. 总 Loss：{field_value(text, 'Loss')}",
            f"3. VLA_Loss：{field_value(text, 'VLA_Loss')}",
            f"4. 单步耗时：{field_value(text, 'StepTime')} s",
            "5. 说明：Depth / FutureVideo / RouterZ 为 0 是关闭蒸馏的结果",
        ]))
        return

    if args.test:
        send(webhook, secret, "\n".join([
            "[OpenLET] 通知服务已启动",
            "1. 认证：飞书签名校验",
            "2. 策略：仅异常告警（失败 / OOM / 磁盘告警）",
            "3. 常规训练进度请查看 SwanLab",
        ]))
        return

    state = load_state(args.state)
    print(f"[notify] watching anomalies only; state events={len(state)}", flush=True)
    while True:
        console = read_tail(args.console)
        train = newest(args.train_glob)
        train_log = read_tail(train) if train else ""
        guard_log = read_tail(args.guard)

        for key, message in build_events(console, train_log, guard_log).items():
            if key in state:
                continue
            try:
                send(webhook, secret, message)
                state.add(key)
                save_state(args.state, state)
            except Exception as exc:
                print(f"[notify] send failed for {key}: {exc}", flush=True)

        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    main()
