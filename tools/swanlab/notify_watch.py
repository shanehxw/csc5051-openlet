"""Feishu (Lark) notifier for the OpenLET training run.

Watches the exp00 console, the newest task1 training log and the disk-guard
log. Sends one message per event to a Feishu custom-bot webhook.

Webhook is read from a file (never from the repo):
  FEISHU_WEBHOOK=https://open.feishu.cn/open-apis/bot/v2/hook/...

Usage:
  python notify_watch.py --test
  python notify_watch.py            # poll forever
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

MILESTONES = (1, 10, 100, 1000, 10000, 20000, 30000, 40000)


def read_env(path):
    webhook = None
    secret = None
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


def read_tail(path, nbytes=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ""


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
        payload = resp.read().decode("utf-8", "replace")
    print(f"[notify] sent status={resp.status} body={payload[:200]}", flush=True)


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
    """Match the field name exactly, not substrings like VLA_Loss/Expert_LR."""
    vals = re.findall(
        rf"(?:^|[,;]\s*){re.escape(key)}\s+([0-9.eE+\-]+)",
        text,
        flags=re.M,
    )
    return vals[-1] if vals else "?"


def step_value(text):
    vals = re.findall(r"Step (\d+)/", text)
    return vals[-1] if vals else "?"


def last_value(text, key):
    # kept for compatibility with older call sites
    if key == "Step":
        return step_value(text)
    return field_value(text, key)


def last_error_line(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"(Error|Exception|FAIL|Killed|FATAL)", line)
    ]
    return lines[-1][:300] if lines else "unknown"


def vram_max(text):
    vals = re.findall(r"max\s+([0-9.]+)GB", text)
    return vals[-1] if vals else "?"


def build_events(console, train_log, guard_log):
    events = {}
    c = console
    if "[exp00] PASS" in c:
        events["exp00_pass"] = "\n".join(
            [
                "[OpenLET] exp00 冒烟通过",
                "1. 进度：Step 2/2",
                f"2. Loss：{last_value(c, 'Loss')}",
                f"3. 峰值显存：{vram_max(c)} GB",
                "4. 结论：数据加载、冻结 V/L、前向/反向、SwanLab 记录均正常",
            ]
        )
    elif "[exp00] FAIL" in c:
        fails = [l.strip() for l in c.splitlines() if "[exp00] FAIL" in l]
        events["exp00_fail"] = "\n".join(
            [
                "[OpenLET] exp00 冒烟失败",
                f"1. 失败阶段：{fails[0] if fails else 'unknown'}",
                f"2. 最后错误：{last_error_line(c)}",
                f"3. 日志：{args_log_hint('exp00')}",
            ]
        )

    for text, key, title in (
        (c, "oom_console", "[OpenLET] exp00 致命错误"),
        (train_log, "oom_train", "[OpenLET] exp01 致命错误"),
    ):
        if "CUDA out of memory" in text or "OutOfMemoryError" in text:
            events[key] = "\n".join(
                [
                    title,
                    "1. 类型：CUDA OOM",
                    f"2. 当前 step：{last_value(text, 'Step')}",
                    "3. 建议：降低 batch / 关闭 compile / 冻结 vision，等待人工处理",
                ]
            )

    t = train_log
    steps = [int(x) for x in re.findall(r"Step (\d+)/", t)]
    if steps:
        current = max(steps)
        for m in MILESTONES:
            if current >= m:
                key = f"step_{m}"
                if m in (1, 1000, 10000, 20000, 40000):
                    events[key] = "\n".join(
                        [
                            "[OpenLET] exp01 训练进度",
                            f"1. 当前 step：{current}",
                            f"2. Loss：{last_value(t, 'Loss')}",
                            f"3. LR：{last_value(t, 'LR')}",
                            f"4. 单步耗时：{last_value(t, 'StepTime')} s",
                        ]
                    )
    if "Reached max_steps" in t:
        events["exp01_done"] = "\n".join(
            [
                "[OpenLET] exp01 训练结束",
                "1. 状态：达到 max_steps",
                f"2. 最后 step：{last_value(t, 'Step')}",
                f"3. 最后 Loss：{last_value(t, 'Loss')}",
            ]
        )
    if "Distributed checkpoint saved" in t:
        paths = re.findall(r"saved at (\S+) successfully", t)
        events["ckpt_saved"] = "\n".join(
            [
                "[OpenLET] checkpoint 保存完成",
                f"1. step：{last_value(t, 'Step')}",
                f"2. 路径：{paths[-1] if paths else 'unknown'}",
            ]
        )

    g = guard_log
    if "WARN" in g and "no removable DCP left" in g:
        frees = re.findall(r"free=([0-9.]+)GB", g)
        events["disk_guard_warn"] = "\n".join(
            [
                "[OpenLET] 磁盘守卫告警",
                f"1. 剩余空间：{frees[-1] if frees else '?'} GB",
                "2. 状态：没有可删除的旧 DCP",
                "3. 建议：检查 checkpoint 大小，必要时停止训练",
            ]
        )

    return events


def args_log_hint(name):
    return f"/root/rivermind-data/outputs/{name}/logs/"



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
        send(
            webhook,
            secret,
            "\n".join([
                "[OpenLET] exp01 当前状态",
                f"1. Step：{step_value(text)} / 40000",
                f"2. 总 Loss：{field_value(text, 'Loss')}",
                f"3. VLA_Loss：{field_value(text, 'VLA_Loss')}",
                f"4. 单步耗时：{field_value(text, 'StepTime')} s",
                "5. 说明：Depth / FutureVideo / RouterZ 为 0 是关闭蒸馏的结果，不是总 Loss",
            ]),
        )
        return

    if args.test:
        send(
            webhook,
            secret,
            "\n".join([
                "[OpenLET] 通知服务已启动",
                "1. 认证：飞书签名校验",
                "2. 监控：exp00 冒烟 / exp01 训练 / 磁盘守卫",
                "3. 推送：PASS、失败、step 里程碑、checkpoint、磁盘/资源告警",
            ]),
        )
        return

    state = load_state(args.state)
    print(f"[notify] watching; state events={len(state)}", flush=True)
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
