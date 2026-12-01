"""Resource + liveness monitor for the OpenLET exp01 run.

Every 5 minutes for the first 2 hours:
  - disk free on WORK_ROOT
  - available system RAM
  - free GPU memory
  - training process alive
  - fatal errors / OOM in the newest train log

Sends Feishu alerts only on thresholds or anomalies (with cooldown), plus one
start/end message. Signed with FEISHU_SECRET.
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

DEFAULT_ENV = "/root/rivermind-data/.notify.env"
DEFAULT_WORK = "/root/rivermind-data"
DEFAULT_LOG_GLOB = "/root/rivermind-data/outputs/task1_parts_pick/logs/train-*.log"
COOLDOWN = 1800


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
        sts = f"{ts}\n{secret}"
        sign = base64.b64encode(
            hmac.new(sts.encode("utf-8"), digestmod=hashlib.sha256).digest()
        ).decode("utf-8")
        payload["timestamp"] = ts
        payload["sign"] = sign
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "replace")


def ram_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return -1.0


def gpu_free_gb():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        values = [float(x) for x in out.strip().splitlines() if x.strip()]
        return min(values) / 1024 if values else -1.0
    except Exception:
        return -1.0


def training_alive():
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "tasks/vla/train_lingbotvla.py"], text=True
        )
        return bool(out.strip())
    except subprocess.CalledProcessError:
        return False
    except Exception:
        return False


def newest_log(pattern):
    files = [p for p in glob.glob(pattern) if os.path.isfile(p)]
    return max(files, key=os.path.getmtime) if files else None


def tail(path, n=4000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def current_step(text):
    steps = [int(x) for x in re.findall(r"Step (\d+)/", text)]
    return max(steps) if steps else None


def error_line(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"(Error|Exception|Killed|FAIL)", line)
    ]
    return lines[-1][:300] if lines else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", default=DEFAULT_ENV)
    ap.add_argument("--work-root", default=DEFAULT_WORK)
    ap.add_argument("--log-glob", default=DEFAULT_LOG_GLOB)
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--duration", type=float, default=7200.0)
    ap.add_argument("--disk-min-gb", type=float, default=20.0)
    ap.add_argument("--ram-min-gb", type=float, default=20.0)
    ap.add_argument("--gpu-min-gb", type=float, default=20.0)
    args = ap.parse_args()

    webhook, secret = read_env(args.env_file)
    start = time.time()
    last_alert = {}
    first = True

    while True:
        elapsed = time.time() - start
        if elapsed > args.duration:
            send(webhook, secret, "\n".join([
                "[OpenLET] 资源监控结束",
                f"1. 监控时长：{args.duration/3600:.1f} 小时",
                f"2. 训练进程：{'alive' if training_alive() else 'NOT FOUND'}",
                "3. 后续：notify watcher 继续推送 step / 异常事件",
            ]))
            return

        disk = shutil.disk_usage(args.work_root).free / 1e9
        ram = ram_available_gb()
        gpu = gpu_free_gb()
        alive = training_alive()
        log = newest_log(args.log_glob)
        text = tail(log) if log else ""
        step = current_step(text)
        fatal = None
        for marker in (
            "CUDA out of memory",
            "OutOfMemoryError",
            "torch.OutOfMemoryError",
            "RuntimeError:",
        ):
            if marker in text:
                fatal = marker
                break

        metrics = (
            f"step={step} disk_free={disk:.1f}G ram_avail={ram:.1f}G "
            f"gpu_free={gpu:.1f}G alive={alive}"
        )

        if first:
            lines = [
                "[OpenLET] 资源监视已启动",
                f"1. 频率：每 {args.interval/60:.0f} 分钟，持续 {args.duration/3600:.1f} 小时",
                f"2. 磁盘可用：{disk:.1f} GB（阈值 {args.disk_min_gb:.0f} GB）",
                f"3. 系统内存可用：{ram:.1f} GB（阈值 {args.ram_min_gb:.0f} GB）",
                f"4. GPU 可用显存：{gpu:.1f} GB（阈值 {args.gpu_min_gb:.0f} GB）",
                f"5. 训练进程：{'alive' if alive else 'NOT FOUND'}",
            ]
            if disk < args.disk_min_gb:
                lines.append(f"6. 注意：磁盘已低于阈值（{disk:.1f} GB）")
            if ram < args.ram_min_gb:
                lines.append(f"6. 注意：系统内存已低于阈值（{ram:.1f} GB）")
            if gpu >= 0 and gpu < args.gpu_min_gb:
                lines.append(f"6. 注意：GPU 可用显存已低于阈值（{gpu:.1f} GB）")
            send(webhook, secret, "\n".join(lines))
            for key in ("disk", "ram", "gpu", "dead", "fatal"):
                last_alert[key] = time.time()
            first = False
        else:
            now = time.time()
            if disk < args.disk_min_gb and now - last_alert.get("disk", 0) > COOLDOWN:
                send(webhook, secret, "\n".join([
                    "[OpenLET] 磁盘空间告警",
                    f"1. 当前可用：{disk:.1f} GB",
                    f"2. 阈值：{args.disk_min_gb:.0f} GB",
                    f"3. 当前 step：{step}",
                    "4. 建议：检查 checkpoint / 日志，必要时停止训练",
                ]))
                last_alert["disk"] = now
            if ram < args.ram_min_gb and now - last_alert.get("ram", 0) > COOLDOWN:
                send(webhook, secret, "\n".join([
                    "[OpenLET] 系统内存告警",
                    f"1. 当前可用：{ram:.1f} GB",
                    f"2. 阈值：{args.ram_min_gb:.0f} GB",
                    f"3. 当前 step：{step}",
                ]))
                last_alert["ram"] = now
            if gpu >= 0 and gpu < args.gpu_min_gb and now - last_alert.get("gpu", 0) > COOLDOWN:
                send(webhook, secret, "\n".join([
                    "[OpenLET] GPU 显存告警",
                    f"1. 当前可用：{gpu:.1f} GB",
                    f"2. 阈值：{args.gpu_min_gb:.0f} GB",
                    f"3. 当前 step：{step}",
                    "4. 风险：继续下降可能 OOM",
                ]))
                last_alert["gpu"] = now
            if not alive and now - last_alert.get("dead", 0) > COOLDOWN:
                send(webhook, secret, "\n".join([
                    "[OpenLET] 训练进程消失",
                    "1. 状态：pgrep 找不到 train_lingbotvla.py",
                    f"2. 最后 step：{step}",
                    f"3. 日志：{log or 'no train log'}",
                    "4. 建议：检查 tmux exp01 与日志末尾",
                ]))
                last_alert["dead"] = now
            if fatal and now - last_alert.get("fatal", 0) > COOLDOWN:
                err = error_line(text)
                send(webhook, secret, "\n".join([
                    "[OpenLET] 训练异常",
                    f"1. 类型：{fatal}",
                    f"2. 当前 step：{step}",
                    f"3. 关键错误：{err}",
                    "4. 建议：查看 train 日志末尾并人工处理",
                ]))
                last_alert["fatal"] = now

        time.sleep(max(30.0, args.interval))


if __name__ == "__main__":
    main()
