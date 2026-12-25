# 1. Task, architecture, and adaptation design

## 1.1 Task contract

OpenLET Task 1 is a simulated three-cylinder pick-and-place task. At control step `t`, the policy receives

```
o_t = (I_head_t, I_wrist_t, s_t, p)
```

where the two RGB cameras are 640×480 at 10 Hz, `s_t` is 18-dimensional (7 right-arm joints + 11 SG100 hand joints), and `p = "Pick and Place"`. The policy predicts a 50-step normalized action chunk (`50 × 18`); the controller executes `h ∈ {25, 50}` steps before re-planning. The base is fixed, the head pitch is 20°, and an episode has a 700-step budget. Success requires all three cylinders to be placed and the source-bin conveyor step to be completed.

At 10 Hz a 700-step episode has a 70 s nominal clock; 25- and 50-step chunks span 2.5 s and 5.0 s. The remote-inference diagnostics in this archive violate that timing contract (Section 2 of `02_diagnostics_and_timing.md`).

## 1.2 Policy architecture

The policy follows the LingBot-VLA 2.0 recipe:

- Qwen3-VL-4B vision-language backbone (24-block ViT, DeepStack visual mergers);
- 36-layer, 32-expert mixture-of-experts action expert;
- flow-matching action head producing 50-step action chunks.

Parameter counts from the 40k checkpoint comparison:

| Component | Parameters (M) | Share | Role in the 10k adaptation |
|---|---:|---:|---|
| Language model | 4,022.5 | 64.6% | frozen |
| Action expert (32-expert MoE) | 1,786.7 | 28.7% | fully trained |
| ViT blocks | 302.3 | 4.9% | frozen base + 3.15 M LoRA |
| Visual mergers | 109.1 | 1.8% | fully trained |
| ViT other + remaining | 5.8 | 0.1% | frozen |
| **Total** | **6,226.4** | **100.0%** | 1,899.0 M trainable (30.5%) |

The 112.26 M new vision-side parameters are 1.8% of the full model; the remaining trainable parameters are the action expert.

## 1.3 What OpenLET-40k changed relative to the base model

Tensor comparison between the unadapted LET base and the 40k post-trained checkpoint:

| Module group | Max abs diff (LET vs 40k) |
|---|---:|
| `qwenvl.model.visual.*` | 0.0 |
| `qwenvl.model.language_model.*` | 0.0 |
| `qwen_expert.model.*` | 0.232 |

Thus 40k post-training left the vision-language backbone untouched and concentrated learning in the action side. This motivated a vision-side adaptation as a genuine intervention rather than a repetition of the original training.

## 1.4 Vision-side LoRA recipe

For a frozen linear weight `W0`, the adapted layer computes

```
h = W0 x + (alpha / r) * B A x
```

with `r = 8`, `alpha = 16`, dropout 0.05, and `B` initialized to zero. LoRA targets are the `qkv`, `proj`, `linear_fc1`, and `linear_fc2` layers inside all 24 ViT blocks (96 wrapped linear modules, 3.15 M trainable parameters).

The recipe also trains:

- all visual mergers, including `deepstack_merger_list` (109.1 M parameters);
- the full action expert (LR 5e-5; routed experts at 2.83×);
- no language-model weights.

The zero-initialized LoRA branch makes the adapted model functionally identical to the 40k checkpoint at step 0.

### Training configuration (10k run)

| Setting | Value |
|---|---|
| Initialization | 40k `hf_ckpt`, fresh optimizer, `enable_resume=false` |
| Precision / hardware | BF16 mixed precision, one 48 GB L40S |
| Batch | global 2, micro 1, gradient accumulation 2 |
| Steps | 10,000 |
| LoRA LR / optimizer | `1e-4`, AdamW |
| Merger LR / optimizer | `5e-5`, AdamW |
| Action-expert LR / optimizer | `5e-5`, Muon (routed experts 2.83×) |
| Weight decay / warmup / schedule | 0.01 / 3% / cosine to `1e-7` |
| Seed / LoRA dropout | 42 / 0.05 |
| Observed memory / step time | 42.1 GB / 48 GB; 4.06 s per optimizer step |

The final checkpoint is `global_step_10000` in PEFT-named DCP form (see `03_artifacts_and_reproduction.md`).

## 1.5 Flow-matching objective

For normalized target action chunk `x1`, noise `x0 ~ N(0, I)`, and `t ~ Uniform(0,1)`, let `xt = (1-t)x0 + t x1`. The primary loss is

```
L_FM = E[ || v_theta(xt, t, o_t, p) - (x1 - x0) ||_2^2 ].
```

The training objective adds the router z-loss (`1e-4`) and a sequence-wise term (`1e-3`). Validation logs both total and pure VLA flow-matching loss; the latter is the primary adaptation diagnostic.

## 1.6 Episode-level validation split

- Dataset: 500 episodes, 208,152 frames, 10 Hz, two cameras, 18-D state/action.
- Split: 450 train episodes (187,344 frames) / 50 validation episodes (20,808 frames), seed 42.
- Why episode-level: a 50-step action chunk and future-image targets make frame-level splitting leak.
- Implementation: absolute-frame-index `Subset`s built from episode boundaries (not the repository's incomplete `episodes=` filter). Train/validation frame sets are disjoint and cover all frames.
- Validation noise and flow-matching time use fixed seed 12345; 100 batches of size 1 at step 0 and every 1,000 steps.

Important caveat: the split was introduced after the 40k checkpoint had already trained on all 500 episodes. The 50 validation episodes are excluded from LoRA updates, but they are in-sample for the 40k base. The normalization file was not recomputed on the 450-episode subset.

## 1.7 Source files

- `configs/task1/*.yaml`, `configs/task1/norm_stats.json`: task-1 submission contract.
- `configs/lora/task1_parts_pick_lora.yaml`, `task1_parts_pick_lora_smoke.yaml`, `lingbotvla_cli.yaml`: LoRA training configuration.
- `patches/train_lingbotvla.py`, `optimizer.py`: LoRA injection + optimizer grouping changes.
- `patches/split.py`, `compute_norm_stats.py`: episode-level validation split and train-only norm-stat support.
- `patches/merge_lora_export.py`: streaming merge/export helper for PEFT-layout checkpoints.
