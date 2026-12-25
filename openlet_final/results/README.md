# Results data

| File | Description |
|---|---|
| `baseline_diagnostics.csv` | Combined rollout summary for the three diagnostic episodes (seed 28, 700 steps). |
| `timing_summary.csv` | Nominal vs wall-clock duration, slowdown factor, action timestamp span, and LET chunk latency. 40k chunk latency is an approximate server-log summary (~3.5 s/chunk); LET values are from the client CSV. |
| `rollouts/episodes_h25.csv`, `episodes_h50.csv`, `episodes_let.csv` | Archived per-episode rollouts from the original eval client. |
| `rollouts/latency_chunks_let.csv` | End-to-end and inference latency per chunk for the LET baseline (53 chunks). |
| `lora_10k/val_metrics.jsonl` | Validation total loss and VLA flow-matching loss every 1,000 steps (100 fixed batches per evaluation). |
| `lora_10k/val_split.json` | 50 validation episodes held out from the 450 training episodes (seed 42). |
| `frames/` | Head/wrist camera montages for the 40k h=50 and zero-shot LET diagnostic episodes. |

`report/data/validation_metrics.csv` and `report/data/action_traces.csv` are the derived tables used to regenerate the report figures. No post-LoRA simulator rollout exists in this archive.
