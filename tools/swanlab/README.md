# tools/swanlab — SwanLab + DCP rotation for lingbot-vla-v2

Self-contained add-on for the LeTools-Learning / lingbot-vla-v2 training stack.
No training logic is changed; the patch only mirrors TensorBoard scalars to
SwanLab and rotates large DCP checkpoints.

## Files

| file | purpose |
|---|---|
| `writer.py` | `SwanLabMirror`: wraps `AsyncTBWriter`, batches scalars per step |
| `apply_patch.py` | idempotent patch of `tasks/vla/train_lingbotvla.py` |
| `apply_config.py` | turns a training YAML into action-expert-only + no distillation |
| `cleanup_dcp.py` | deletes old `model/ optimizer/ extra_state/`, keeps `hf_ckpt/` |
| `disk_guard.py` | watches free space and prunes old DCP before the disk fills |
| `experiments/exp00_smoke/` | 2-step smoke test (no checkpoint) |
| `experiments/exp01_freeze_vl_full_action/` | exp01: freeze VL backbone, train action side only |

## Experiments

Each experiment lives in its own directory under `experiments/`, with a
manifest, a launcher that reuses the scripts above, and a results table.

| id | branch | freeze | trainable |
|---|---|---|---|
| exp01 | `CSC5051--freeze-vl-full-action--20261201` | `qwenvl` (vision + language) | action expert, state proj, action head |

```bash
bash tools/swanlab/experiments/exp00_smoke/run.sh      # 2-step smoke, isolated output
bash tools/swanlab/experiments/exp01_freeze_vl_full_action/run.sh
```

`exp00_smoke` checks GPU visibility, runs 2 optimizer steps without saving a
checkpoint, and fails on non-zero exit, missing `Step 2/`, NaN loss, or any
`checkpoints/global_step_*`.

## Install

```bash
pip install swanlab
# swanlab 0.10.x needs protobuf>=6.31; lingbotvla's metadata pins 3.20.3.
# Training code does not import protobuf, so keep 6.x:
pip install "protobuf==6.33.6"
```

Do not install `swanlab[dashboard]`: it downgrades `rich` and conflicts with
`lingbotvla`'s `rich==14.1.0`. Use cloud mode, or read TensorBoard locally.

## Wire it in

```bash
python tools/swanlab/apply_patch.py
python tools/swanlab/apply_config.py /root/rivermind-data/configs/train/task1_parts_pick.yaml
```

`apply_patch.py` is idempotent and only touches:

- a `sys.path` header in `tasks/vla/train_lingbotvla.py`;
- one import line;
- the rank-0 writer block.

`apply_config.py` sets `train_expert_only: true`,
`freeze_vision_encoder: true`, `lr: 1e-4`, and removes `align_params`.
A `.bak` is written next to the YAML.

## Run

```bash
export SWANLAB_API_KEY=...            # cloud mode; omit for local mode
bash tools/swanlab/experiments/exp01_freeze_vl_full_action/run.sh
```

Relative paths are derived from the script location:

```
REPO_ROOT = <this clone>
WORK_ROOT = parent of REPO_ROOT        # override with WORK_ROOT=...
CFG       = $WORK_ROOT/configs/train/task1_parts_pick.yaml
OUT       = $WORK_ROOT/outputs/task1_parts_pick   # must match train.output_dir
```

## Disk safety (150G)

Two gates run on every launch:

1. **Preflight**: refuse to start if free space on `WORK_ROOT` is below
   `MIN_FREE_GB` (default 60G), or if no GPU is visible.
2. **Disk guard**: `disk_guard.py` checks every 10s; below
   `DISK_GUARD_FREE_GB` (default 45G) it deletes the oldest completed step's
   `model/ optimizer/ extra_state/`, keeps `hf_ckpt/`, and never touches the
   newest step. Log: `$OUT/logs/disk_guard.log`.

Compile/temp caches are redirected away from the 30G root overlay:

```bash
TORCHINDUCTOR_CACHE_DIR=$WORK_ROOT/cache/inductor
TRITON_CACHE_DIR=$WORK_ROOT/cache/triton
TMPDIR=$WORK_ROOT/tmp
HF_HOME=$WORK_ROOT/cache/hf
```

Budget at 150G (fp32 hf_ckpt ~25.4G, DCP ~33G):

| state | size |
|---|---:|
| base (weights + data + code) | ~21G |
| keep 20k hf + 40k hf | ~51G |
| one DCP at a time | ~33G |
| caches/tmp | ~10G |
| **peak** | **~115G** |

Keeping two DCPs would reach ~138G+ with almost no margin, so the guard's job
is to ensure only the newest DCP survives. Delete the unused teachers (MoGe /
LingBot-Depth / DINO, ~3.1G) before launch if `USE_ALIGN=0`.

## Env vars

| var | default | meaning |
|---|---|---|
| `SWANLAB_ENABLE` | `1` in launcher | wrap the writer |
| `SWANLAB_PROJECT` | `OpenLET` | SwanLab project |
| `SWANLAB_RUN_NAME` | `exp01_freeze_vl_full_action_<MMDD-HHMM>` | run name |
| `SWANLAB_MODE` | cloud if `SWANLAB_API_KEY`, else local | `cloud/local/disabled` |
| `SWANLAB_LOGDIR` | `$OUT/swanlog` | local-mode files |
| `WORK_ROOT` | parent of repo | data/config/output root |
| `CFG`, `OUT`, `NORM` | derived | explicit overrides |
| `CONDA_ENV` | `lingbotvla2` | conda env |
| `GLOBAL_BATCH_SIZE` | `1` | single-GPU batch; must equal micro × dp × accum |
| `MIN_FREE_GB` | `60` | refuse to start below this free space |
| `DISK_GUARD_FREE_GB` | `45` | prune oldest DCP below this free space |

## Logs

```
$OUT/
├── logs/train-<ts>.log       # full stdout
├── logs/train-<ts>.log.norm  # norm-stats phase
├── logs/cleanup.log          # DCP rotation
├── logs/disk_guard.log       # proactive free-space guard
├── runs/                     # TensorBoard events
├── swanlog/                  # SwanLab local mode
└── checkpoints/
    ├── global_step_20000/{model,optimizer,extra_state}/  # removed after 40k
    ├── global_step_20000/hf_ckpt/                        # kept
    ├── global_step_40000/{model,optimizer,extra_state}/  # newest DCP kept
    └── global_step_40000/hf_ckpt/
```

SwanLab metrics: `training/loss`, `training/vla_loss`,
`training/sequence_wise_loss`, `training/router_z_loss`,
`training/grad_norm`, `training/lr`, `training/expert_lr`, `steptime`,
`training/avg_lang_length`, `training/max_norm_batch`,
`moe_summary/load_cv`, `moe_*/layerXX`, `detailed_loss/*`, plus system metrics.

## Cloud note

The clone and the training machine must share the same layout. On the training
machine, copy this directory into the repo and run `apply_patch.py` once; the
launcher then resolves every path relative to the repo, so no absolute
`/root/...` path is baked in.
