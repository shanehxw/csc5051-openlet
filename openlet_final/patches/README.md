# Code patches and merge helper

These files are snapshots of the changes made on top of the OpenLET/LeTools-Learning `lingbot-vla-v2` training stack. They are provided as exact references, not as a standalone training package.

| File | Purpose |
|---|---|
| `train_lingbotvla.py` | Patched training script containing both the episode-level validation-split changes and the vision-LoRA injection / optimizer grouping changes. |
| `optimizer.py` | Optimizer parameter-group support for per-name learning-rate overrides (Muon vs AdamW groups). |
| `split.py` | Episode-level absolute-frame-index train/validation subset helper. |
| `compute_norm_stats.py` | Norm-stat computation supporting the same train/validation split. |
| `merge_lora_export.py` | Streams PEFT-layout checkpoints, computes `W = W0 + (alpha/r) B A`, restores original parameter names, and optionally verifies the key set against a reference `hf_ckpt`. |
| `task1_parts_pick_lora.yaml`, `task1_parts_pick_lora_smoke.yaml` | Config snapshots co-located with the training code (identical to `configs/lora/`). |

The patched training script was developed against the LingBot-VLA 2.0 / LeTools-Learning stack with `r=8`, `alpha=16`, and LoRA targets `blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)`. The upstream submodule/code remains under the surrounding repository and is not duplicated here. Absolute paths in the config snapshots have been sanitized.
