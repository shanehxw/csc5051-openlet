"""Wire SwanLab into tasks/vla/train_lingbotvla.py.

Idempotent: running twice is a no-op. The patch only:
  1. puts the repo root on sys.path (so ``tools.swanlab`` is importable);
  2. imports SwanLabMirror next to AsyncTBWriter;
  3. wraps the rank-0 writer when SWANLAB_ENABLE=1.

It does not change training logic, hyperparameters or model code.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN = (
    REPO_ROOT
    / "kuavo_model/external_models/lingbot-vla-v2/tasks/vla/train_lingbotvla.py"
)

PATH_HEADER = (
    "import sys as _sys\n"
    "from pathlib import Path as _Path\n"
    "_OPENLET_REPO_ROOT = _Path(__file__).resolve().parents[5]\n"
    "if str(_OPENLET_REPO_ROOT) not in _sys.path:\n"
    "    _sys.path.insert(0, str(_OPENLET_REPO_ROOT))\n"
)

WRAP_OLD = "        writer = AsyncTBWriter(log_dir=log_dir)\n"
WRAP_NEW = (
    "        writer = AsyncTBWriter(log_dir=log_dir)\n"
    '        if os.getenv("SWANLAB_ENABLE", "0") == "1":\n'
    "            writer = SwanLabMirror(\n"
    "                writer,\n"
    "                output_dir=args.train.output_dir,\n"
    "                config={**vars(args.model), **vars(args.data), **vars(args.train)},\n"
    "            )\n"
)


def main():
    if not TRAIN.is_file():
        print(f"missing training script: {TRAIN}", file=sys.stderr)
        return 1

    text = TRAIN.read_text(encoding="utf-8")
    if "tools.swanlab.writer" in text:
        print(f"already patched: {TRAIN}")
        return 0

    anchor = "from lingbotvla.utils.async_tb_writer import AsyncTBWriter"
    if anchor not in text:
        print(f"anchor not found in {TRAIN}; upstream layout changed", file=sys.stderr)
        return 2

    header_anchor = "import json\nimport os\n"
    if header_anchor not in text:
        print(f"header anchor not found in {TRAIN}", file=sys.stderr)
        return 2

    text = text.replace(header_anchor, header_anchor + PATH_HEADER, 1)
    text = text.replace(
        anchor,
        anchor + "\nfrom tools.swanlab.writer import SwanLabMirror",
        1,
    )

    if WRAP_OLD not in text:
        print(f"writer block not found in {TRAIN}", file=sys.stderr)
        return 2

    text = text.replace(WRAP_OLD, WRAP_NEW, 1)
    TRAIN.write_text(text, encoding="utf-8")
    print(f"patched: {TRAIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
