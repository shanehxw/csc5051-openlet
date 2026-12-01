"""Delete old DCP shards, keep hf_ckpt and the newest DCP.

Usage: python cleanup_dcp.py <checkpoints_dir> [keep]
Only touches global_step_* dirs under <checkpoints_dir>; inside an old step it
removes model/, optimizer/, extra_state/ and leaves hf_ckpt/ alone. A step is
cleaned only after its hf_ckpt/ exists, so an in-flight async HF save is never
disturbed.
"""

import os
import re
import shutil
import sys
import time

KEEP_SUBDIRS = ("model", "optimizer", "extra_state")


def du(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "checkpoints"
    keep = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    if not os.path.isdir(root):
        print(f"[cleanup] skip: {root} does not exist")
        return

    steps = [d for d in os.listdir(root) if re.fullmatch(r"global_step_\d+", d)]
    steps.sort(key=lambda d: int(d.rsplit("_", 1)[1]))

    if len(steps) <= keep:
        print(f"[cleanup] {time.strftime('%F %T')} {len(steps)} step dirs, nothing to do")
        return

    for name in steps[:-keep]:
        path = os.path.join(root, name)
        if not os.path.isdir(os.path.join(path, "hf_ckpt")):
            print(f"[cleanup] skip {name}: hf_ckpt not ready")
            continue
        for sub in KEEP_SUBDIRS:
            target = os.path.join(path, sub)
            if os.path.isdir(target):
                size = du(target)
                shutil.rmtree(target)
                print(
                    f"[cleanup] {time.strftime('%F %T')} removed {target} "
                    f"({size / 1e9:.1f} GB), kept hf_ckpt"
                )


if __name__ == "__main__":
    main()
