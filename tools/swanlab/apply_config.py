"""Make a lingbot-vla-v2 training YAML action-only + SwanLab friendly.

Idempotent edits inside the ``train:`` block:
  - train_expert_only: true
  - freeze_vision_encoder: true
  - lr: <value>                 (default 1e-4)
  - save_steps: <value>         (optional)
  - output_dir: <path>          (optional; smoke tests use an isolated dir)
  - global_batch_size: <n>      (optional; single GPU defaults to 1)
  - align_params: removed       (default; keep with --keep-align)

Usage:
  python tools/swanlab/apply_config.py /path/to/task1_parts_pick.yaml
  python tools/swanlab/apply_config.py CFG --lr 5e-5 --save-steps 20000
"""

import argparse
import re
from pathlib import Path


def set_train_value(lines, key, value, seen):
    pattern = re.compile(rf"^(\s{{2}}{re.escape(key)}:\s*).*$")
    out = []
    done = False
    for line in lines:
        m = pattern.match(line)
        if m:
            if not done:
                out.append(f"{m.group(1)}{value}\n")
                done = True
                seen.add(key)
            # drop duplicate keys inside the same block
            continue
        out.append(line)
    return out, done


def drop_align_block(lines):
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("  align_params:"))
    except StopIteration:
        return lines, False

    end = len(lines)
    for i in range(start + 1, len(lines)):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", lines[i]):
            end = i
            break
    return lines[:start] + lines[end:], True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--lr", default="1.0e-4")
    p.add_argument("--save-steps", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--global-batch", type=int, default=None)
    p.add_argument("--keep-align", action="store_true")
    args = p.parse_args()

    path = Path(args.config)
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)

    try:
        train_idx = next(i for i, l in enumerate(lines) if l.rstrip() == "train:")
    except StopIteration:
        raise SystemExit(f"no top-level 'train:' block in {path}")

    head, body = lines[: train_idx + 1], lines[train_idx + 1 :]
    seen = set()

    for key, value in (
        ("train_expert_only", "true"),
        ("freeze_vision_encoder", "true"),
        ("lr", args.lr),
    ):
        body, _ = set_train_value(body, key, value, seen)

    if args.save_steps is not None:
        body, _ = set_train_value(body, "save_steps", args.save_steps, seen)

    if args.output_dir is not None:
        body, _ = set_train_value(body, "output_dir", args.output_dir, seen)

    if args.global_batch is not None:
        body, _ = set_train_value(body, "global_batch_size", str(args.global_batch), seen)
        # The training loop has no true gradient accumulation: this value only
        # feeds dataloader_batch_size, so keep it 1 on a single GPU.
        if any(re.match(r"^  gradient_accumulation_steps:", l) for l in body):
            body, _ = set_train_value(body, "gradient_accumulation_steps", "1", seen)

    missing = [
        (k, v)
        for k, v in (
            ("train_expert_only", "true"),
            ("freeze_vision_encoder", "true"),
            ("lr", args.lr),
        )
        if k not in seen
    ]
    for key, value in missing:
        head.append(f"  {key}: {value}\n")

    if not args.keep_align:
        body, _ = drop_align_block(body)

    updated = "".join(head + body)
    if updated == original:
        print(f"unchanged: {path}")
        return 0

    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        backup.write_text(original, encoding="utf-8")
    path.write_text(updated, encoding="utf-8")
    print(f"updated: {path} (backup: {backup})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
