# OpenLET Task 1 final project archive

This directory is a curated, sanitized subset of the project workspace for the OpenLET Task 1 study. It excludes model weights, LoRA DCP shards, Docker images, the full simulator source tree, and raw multi-GB evaluation logs.

- **Report:** [`../report/CSC5051_Final_Report_Xingwei_Huang_226040574.pdf`](../report/CSC5051_Final_Report_Xingwei_Huang_226040574.pdf)
- **Top-level README:** [`../README.md`](../README.md)

## Directory layout

| Path | Description |
|---|---|
| `docs/01_architecture.md` | Task contract, policy architecture, parameter budget, 40k-vs-base tensor checks, LoRA design, validation split |
| `docs/02_diagnostics_and_timing.md` | Diagnostic rollouts, latency audit, LoRA loss result, limitations, next experiments |
| `docs/03_artifacts_and_reproduction.md` | Artifact status, excluded large assets, remote-eval pipeline, reproduction notes |
| `configs/task1/` | Task 1 submission configs: deploy, robot, train, norm stats |
| `configs/lora/` | LoRA training YAMLs and the full 10k CLI configuration |
| `patches/` | Snapshot of the patched training script, optimizer, data split, norm-stat script, and LoRA merge/export script |
| `eval/` | JPEG sidecar server/client and local task-1 client configs |
| `submission/` | Dockerfile, packaging script, self-check helper, launcher template, container hooks |
| `results/lora_10k/` | `val_metrics.jsonl` and `val_split.json` |
| `results/rollouts/` | Diagnostic episode CSVs and LET chunk-latency log |
| `results/frames/` | Head/wrist montages from the 40k and LET diagnostic episodes |
| `results/timing_summary.csv` | Derived timing audit table |
| `results/baseline_diagnostics.csv` | Derived rollout summary table |

## Key facts

- **Task 1 contract:** `Pick and Place`, right arm, SG100 11-DOF hand, 18-D state/action, head + right-wrist 640×480 cameras at 10 Hz, head pitch 20°, 700-step limit.
- **Backbone:** LingBot-VLA 2.0 recipe with Qwen3-VL-4B, 24-block ViT, DeepStack visual mergers, 36-layer 32-expert MoE action expert, flow-matching action chunks of length 50; 6,226.4 M parameters.
- **Diagnostic rollouts:** all 0/1 at 700 steps in 683.2–778.0 s; nominal duration at 10 Hz is 70 s.
- **LoRA validation:** VLA flow-matching loss 0.052841 → 0.035462 (−32.9%) at 10,000 steps; total loss 0.054382 → 0.036758 (−32.4%).
- **Artifact status:** 10k checkpoint is a PEFT-named DCP; it has not been merged/exported or rolled out in the simulator. No post-LoRA success rate is claimed.

## Sanitization

Operational paths and credentials were removed or replaced with generic placeholders. No SSH keys, passwords, API tokens, server endpoints, or personal email addresses are included. The original cloud host and private server details are intentionally not stored in this repository.

## Upstream code and licenses

The surrounding repository is a fork of LeTools-Learning; see [`../README_UPSTREAM.md`](../README_UPSTREAM.md) and [`../LICENSE`](../LICENSE). The scripts under `patches/` are snapshots intended to document the exact changes made for this project rather than standalone replacements for the upstream repositories.
