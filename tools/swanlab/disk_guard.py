"""Proactive disk guard for training checkpoints.

Runs beside training. When free space on the checkpoint filesystem drops below
``--free-gb``, it deletes the DCP shards (model/, optimizer/, extra_state/) of
the oldest completed steps, keeping every hf_ckpt/ and the newest step intact.
The newest step is never touched because it may be the one being written.

Usage:
  python disk_guard.py --checkpoints /path/checkpoints --free-gb 45
  python disk_guard.py --checkpoints /path/checkpoints --once
"""

import argparse
import os
import re
import shutil
import sys
import time

KEEP_SUBDIRS = ("model", "optimizer", "extra_state")


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def list_steps(root):
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return []
    steps = [n for n in names if re.fullmatch(r"global_step_\d+", n)]
    steps.sort(key=lambda n: int(n.rsplit("_", 1)[1]))
    return steps


def du(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def prune_step(step_dir):
    freed = 0
    for sub in KEEP_SUBDIRS:
        target = os.path.join(step_dir, sub)
        if os.path.isdir(target):
            size = du(target)
            shutil.rmtree(target)
            freed += size
    return freed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True)
    ap.add_argument("--free-gb", type=float, default=45.0)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    root = args.checkpoints
    print(
        f"[disk_guard] start root={root} threshold={args.free_gb:.1f}GB "
        f"interval={args.interval:.0f}s",
        flush=True,
    )

    last_heartbeat = 0.0
    while True:
        now = time.time()
        if os.path.isdir(root):
            free = free_gb(root)
            root_free = free_gb("/")

            if free < args.free_gb:
                steps = list_steps(root)
                # Newest step is potentially being written: never delete it.
                for name in steps[:-1]:
                    step = os.path.join(root, name)
                    if not os.path.isdir(os.path.join(step, "hf_ckpt")):
                        print(f"[disk_guard] skip {name}: hf_ckpt not ready", flush=True)
                        continue
                    freed = prune_step(step)
                    free = free_gb(root)
                    print(
                        f"[disk_guard] {time.strftime('%F %T')} pruned {name} "
                        f"freed={freed / 1e9:.1f}GB free={free:.1f}GB",
                        flush=True,
                    )
                    if free >= args.free_gb:
                        break
                else:
                    if free < args.free_gb:
                        print(
                            f"[disk_guard] {time.strftime('%F %T')} WARN "
                            f"free={free:.1f}GB < {args.free_gb:.1f}GB, "
                            f"no removable DCP left",
                            flush=True,
                        )

            if now - last_heartbeat >= 60:
                print(
                    f"[disk_guard] {time.strftime('%F %T')} free={free:.1f}GB "
                    f"root_free={root_free:.1f}GB",
                    flush=True,
                )
                last_heartbeat = now

            if root_free < 5:
                print(
                    f"[disk_guard] {time.strftime('%F %T')} WARN root free "
                    f"{root_free:.1f}GB < 5GB",
                    flush=True,
                )

        if args.once:
            break
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
