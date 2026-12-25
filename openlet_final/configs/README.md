# Configurations

- `task1/`: task-1 deployment contract. `deploy.yaml` and `robot.yaml` describe the simulator client (right arm, SG100, 640×480, 10 Hz, 700 steps, `Pick and Place`); `train.yaml` is the container training config; `norm_stats.json` holds action/state normalization statistics.
- `lora/task1_parts_pick_lora.yaml`: formal 10,000-step vision-LoRA training config (r=8, alpha=16, dropout=0.05, mergers trained, LLM frozen, action expert trained).
- `lora/task1_parts_pick_lora_smoke.yaml`: 20-step smoke-test variant.
- `lora/lingbotvla_cli.yaml`: full configuration recorded for the formal LoRA run.

Absolute paths in the LoRA configs have been replaced with `/path/to/openlet` and `/path/to/work`. Replace them with your local workspace paths before training. Model checkpoints, Qwen3-VL weights, and datasets are not included.
