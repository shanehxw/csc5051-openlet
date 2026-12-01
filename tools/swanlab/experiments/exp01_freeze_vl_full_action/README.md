# exp01 — freeze VL, fully train the action side

First experiment on branch `CSC5051--freeze-vl-full-action--20261201`.

Goal: freeze the entire VL backbone (vision tower **and** language model) and
train the action side end to end, so the gain of this run can be attributed to
the action branch alone instead of joint VL/action finetuning.

## What is frozen

| module | trainable | set by |
|---|---|---|
| `qwenvl.visual` (ViT) | no | `train_expert_only` (and `freeze_vision_encoder`) |
| `qwenvl.model` (language) | no | `train_expert_only` |
| action expert | yes | base `lr` |
| state projection / action head | yes | base `lr` |

Mechanism: `lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py:206`

```python
if self.config.train_expert_only:
    self.qwenvl.eval()
    for params in self.qwenvl.parameters():
        params.requires_grad = False
```

Because the whole `qwenvl` is frozen, `align_params` (VACO alignment) would only
add trainable non-action parameters, so it is removed by
`tools/swanlab/apply_config.py`.

## Run

```bash
export SWANLAB_API_KEY=...          # cloud mode; omit for local mode
bash tools/swanlab/experiments/exp01_freeze_vl_full_action/run.sh
```

The script does, in order:

1. `tools/swanlab/apply_patch.py` — idempotent SwanLab wire-in;
2. `tools/swanlab/apply_config.py --lr 1e-4 --save-steps 20000` — sets
   `train_expert_only`, `freeze_vision_encoder`, `lr`, drops `align_params`;
3. verifies the YAML really is in the frozen-VL state and aborts otherwise;
4. snapshots the patched YAML to `$OUT/config.snapshot.exp01.yaml`;
5. computes norm stats if missing, checks GPU + free space, then launches
   `train.sh` with a DCP rotation loop and a proactive disk guard.

Defaults:

| var | default |
|---|---|
| `CFG` | `$WORK_ROOT/configs/train/task1_parts_pick.yaml` |
| `OUT` | `$WORK_ROOT/outputs/task1_parts_pick`（必须等于 `train.output_dir`） |
| `SWANLAB_RUN_NAME` | `exp01_freeze_vl_full_action_<MMDD-HHMM>` |
| `LR` | `1.0e-4` |
| `SAVE_STEPS` | `20000` |
| `GLOBAL_BATCH_SIZE` | `1`（单卡；原 4 是 4 卡配置） |
| `CONDA_ENV` | `lingbotvla2` |
| `MIN_FREE_GB` | `60`（低于此值拒绝启动） |
| `DISK_GUARD_FREE_GB` | `45`（低于此值删最旧 DCP） |

## Results

| field | value |
|---|---|
| branch | `CSC5051--freeze-vl-full-action--20261201` |
| status | planned |
| swanlab run | _fill in_ |
| best step / loss | _fill in_ |
| baseline (`joint_finetune`) | _fill in_ |

Record the run URL and the checkpoint step here once training finishes; the
matching config is in `$OUT/config.snapshot.exp01.yaml`.

## Watch

Primary: `training/loss`, `training/vla_loss`.
Secondary: `training/sequence_wise_loss`, `training/grad_norm`, `training/lr`,
`steptime`.
