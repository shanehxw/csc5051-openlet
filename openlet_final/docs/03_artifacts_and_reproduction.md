# 3. Artifacts, reproduction, and deployment notes

## 3.1 What is included and what is not

Included in this repository:

- final report PDF, LaTeX source, vector figures, and derived CSV data;
- task-1 submission configs (deploy, robot, train, norm stats);
- LoRA training configs and the 10k CLI config;
- patched training/optimizer/split/export scripts;
- remote eval sidecar and local client configs;
- Docker build/package/self-check scripts and container hooks;
- summary rollout CSVs, LET chunk-latency log, LoRA validation metrics, validation split, and camera montages;
- sanitized documentation explaining the design and evidence.

Not included (large or access-controlled):

- Qwen3-VL-4B-Instruct, KUAVO/LingBot base weights, and 40k/20k/10k checkpoint shards (each tens of GB);
- the full `kuavo-ros-opensource` simulator source and built ROS workspace;
- Docker image tar/zip (~15 GB each);
- full multi-GB ROS bags and raw eval logs;
- cloud hostnames, SSH keys/passwords, API tokens, and personal paths.

## 3.2 Checkpoint status

The formal 10k artifact is `global_step_10000` saved as a PEFT-named DCP (`base_layer`, `lora_A`, `lora_B`). It is not directly loadable by the deployment server. The merge/export script is provided at `patches/merge_lora_export.py`; at report time it had not been applied to the formal 10k artifact, and no post-LoRA simulator rollout had been run.

The merge script computes `W = W0 + (alpha / r) * (B @ A)` per LoRA-wrapped layer, restores original parameter names, drops LoRA tensors, rewrites the safetensors index, and can compare the resulting key set against a reference checkpoint (`--verify_against`). It streams one shard at a time to bound RAM.

## 3.3 Remote evaluation pipeline

The diagnostics used a cloud policy server reached through an SSH tunnel from the local MuJoCo simulator:

- Client: JPEG-encoded the two camera images before sending; request payload dropped from 7.37 MB (raw float32 tensors) to roughly 74–110 KB.
- Server: decoded JPEG observations, ran the policy, and returned action chunks.
- Cloud-local inference was measured around 0.76–0.89 s per chunk, with end-to-end latency around 1.1–2.5 s depending on tunnel conditions; the archived 40k server log summarizes about 3.5 s per chunk, and LET averaged 6.24 s with p95 14.85 s.
- The official submission runs the model inside the same container as the simulator, so remote diagnostics are not timing-equivalent to deployment.

Files: `eval/run_remote_eval.py`, `eval/serve_jpeg.py`, `eval/task1_client_*.yaml`, `eval/check_submission_docker.sh`.

## 3.4 Reproduction workflow (summary)

1. **Data:** obtain the OpenLET Task 1 LeRobot split (500 episodes, 208,152 frames, two cameras, 18-D state/action). Apply the episode-level split from `patches/split.py` (seed 42; 450 train / 50 validation).
2. **Base/teacher weights:** obtain Qwen3-VL-4B-Instruct (processor/tokenizer) and the OpenLET base/40k weights according to the challenge and model-owner terms.
3. **LoRA training:** apply the snapshot changes in `patches/` to the matching upstream `lingbot-vla-v2` code, then run with an adapted `configs/lora/task1_parts_pick_lora.yaml` (replace `/path/to/openlet` with your workspace).
4. **Validation:** `val_metrics.jsonl` is generated every 1,000 steps with 100 fixed batches (noise seed 12345). The archived record is in `results/lora_10k/val_metrics.jsonl`.
5. **Merge/export:** run `patches/merge_lora_export.py --src <hf_ckpt> --out <merged> --lora_r 8 --lora_alpha 16 --verify_against <40k_hf_ckpt>`.
6. **Closed-loop evaluation:** run the policy inside the official container with `configs/task1/deploy.yaml`, seed 28/42 as needed, and record success, steps, wall-clock, and chunk latency. Do not use remote-tunnel timing as a substitute for local deployment timing.

## 3.5 Environment notes

- Training: one 48 GB L40S, PyTorch 2.8.0 + CUDA 12.8, BF16, PEFT 0.15.2, `lingbotvla2` conda environment, seed 42.
- Report toolchain: TeX Live 2026 (pdfTeX 1.40.29), `latexmk`, `bibtex`; Python 3 with matplotlib for figure regeneration. PDF readback used `pypdf` via the `pdf-render` skill's `pdf_readback.py`.
- Original project paths in configs/scripts have been replaced with `/path/to/openlet`, `/path/to/work`, and `/path/to/home`. Adjust them to your machine before running.

## 3.6 Reporting boundaries

- Latency is the leading explanation for the 0/1 diagnostics, but no local-inference 40k control exists, so it is not a proven root cause.
- The 40k policy's 1–2 cm misses are a behavioral symptom recorded under a latency-bound loop.
- LoRA validation loss is a secondary optimization result; there is no post-LoRA simulator success measurement.
- Main report: 6 pages; total PDF: 8 pages including back matter, references, and appendix.
