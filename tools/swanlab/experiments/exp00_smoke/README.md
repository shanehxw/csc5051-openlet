# exp00 — 2-step smoke test

First gate before any real training: prove the whole train path starts, loads
the frozen-VL config, runs two optimizer steps and does not save a checkpoint.

```bash
bash tools/swanlab/experiments/exp00_smoke/run.sh
```

What it does:

1. aborts if `nvidia-smi -L` shows no GPU;
2. wires SwanLab (idempotent) and computes norm stats only if missing;
3. copies the task1 config to `$OUT/config.smoke.yaml` and sets
   `max_steps: 2`, `save_steps: 999999`, `use_compile: false`,
   `num_workers: 0`, `output_dir: $OUT`;
4. runs `train.sh tasks/vla/train_lingbotvla.py`;
5. fails if the process exits non-zero, `Step 2/` is missing, the loss is NaN,
   or `checkpoints/global_step_*` exists.

Defaults:

| var | default |
|---|---|
| `CFG` | `$WORK_ROOT/configs/train/task1_parts_pick.yaml` |
| `OUT` | `$WORK_ROOT/outputs/exp00_smoke` |
| `SWANLAB_MODE` | `local` (smoke runs do not pollute the cloud project) |

Expected output:

```text
[exp00] PASS: 2 steps, finite loss, no checkpoint
```

Model load dominates the runtime (a few minutes); the two steps themselves are
seconds. `use_compile=false` keeps the smoke test short, so it does not cover
the `torch.compile` path of the real run.
