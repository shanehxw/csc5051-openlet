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

## Logs

```
$OUT/
├── logs/train-<ts>.log       # full stdout
├── logs/train-<ts>.log.norm  # norm-stats phase
├── logs/cleanup.log          # DCP rotation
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
