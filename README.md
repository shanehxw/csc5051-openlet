# OpenLET Task 1 — CSC5051/CSC6052/MDS5110 Final Project

**Task-Aware but Timing-Mismatched: Diagnosing Remote Inference Latency in a Frozen-Vision VLA for Pick-and-Place**

Xingwei Huang (Student ID: 226040574), School of Science and Engineering, CUHK-Shenzhen.

- **Final report:** [`report/CSC5051_Final_Report_Xingwei_Huang_226040574.pdf`](report/CSC5051_Final_Report_Xingwei_Huang_226040574.pdf)
- **Report source:** [`report/report.tex`](report/report.tex)
- **Curated project archive:** [`openlet_final/`](openlet_final/)
- **Upstream framework README:** [`README_UPSTREAM.md`](README_UPSTREAM.md)

## Question

OpenLET Task 1 asks a simulated humanoid to pick three cylinders from a bin and place them into a target bin with a fixed 18-dimensional right-arm action space (`Pick and Place`, 640×480, 10 Hz, 700 steps, head + right-wrist cameras). We ask why a 40,000-step post-trained vision-language-action (VLA) policy, which visibly performs the task structure, still succeeds in 0 of 1 diagnostic episode: is the failure missing task knowledge, policy imprecision, or the remote-inference/local-simulation execution loop?

## Headline findings

1. **The leading explanation is a timing mismatch, not missing task knowledge.** The policy ran on a cloud L40S reached through an SSH tunnel while MuJoCo ran locally. A 700-step episode at 10 Hz has a 70 s nominal clock, but the archived episodes took **683–778 s** (9.8–11.1× slower). Remote chunks took **≈3.5 s** for OpenLET-40k and **6.24 s mean (p95 14.85 s, max 22.45 s)** for zero-shot LET. A 25-step chunk spans 2.5 s, so the 3.5 s response already exceeds the action horizon; in the async LET run the queue underruns by about 5 s per chunk, and in the sync 40k runs the policy loop blocks at every chunk boundary.
2. **The 40k policy is not task-ignorant.** Zero-shot LET does not attempt a grasp. OpenLET-40k reaches, closes, and withdraws about eight times per 700-step episode; the fingers close on empty space near the target. The observed 1–2 cm offset is therefore treated as a symptom of the latency-bound loop, not proof of a policy precision deficit.
3. **Secondary adaptation result.** Rank-8 LoRA on 24 vision-transformer blocks (3.15 M parameters), full training of the 109.1 M visual mergers, and continued action-expert training reduce validation VLA flow-matching loss from **0.05284 to 0.03546** over 10,000 steps (**−32.9%** relative; total loss 0.05438 → 0.03676, −32.4%).
4. **No closed-loop gain is claimed.** The 10k checkpoint is an unmerged PEFT-named DCP, no post-LoRA simulator rollout exists, and the 50 validation episodes were seen by the 40k base model (the split was introduced after base training). The latency explanation is a leading cause, not causally proven, because no local-in-container 40k control was run.

### Diagnostic rollouts (seed 28, one episode per condition)

| Policy | h | Success | Steps | Wall-clock (s) | Slowdown vs 70 s nominal | Reach–close cycles |
|---|---:|---:|---:|---:|---:|---:|
| LET (zero-shot) | 25 | 0/1 | 700 | 739.4 | 10.6× | 0 |
| OpenLET-40k | 25 | 0/1 | 700 | 778.0 | 11.1× | ≈8 |
| OpenLET-40k | 50 | 0/1 | 700 | 683.2 | 9.8× | ≈8 |

### LoRA validation record

| Step | Total loss | VLA flow loss |
|---:|---:|---:|
| 0 | 0.054382 | 0.052841 |
| 10,000 | 0.036758 | 0.035462 |

## Repository map

| Path | What it contains |
|---|---|
| `report/` | Final PDF, LaTeX source, figures, derived CSV data, figure regeneration script |
| `openlet_final/README.md` | Curated project archive: architecture, diagnostics, timing audit, artifact status |
| `openlet_final/docs/` | System design, diagnostics/timing analysis, reproduction/artifact notes |
| `openlet_final/configs/` | Task 1 submission configs and LoRA training configs (paths sanitized) |
| `openlet_final/patches/` | LoRA training patch, optimizer update, episode split, merge/export script |
| `openlet_final/eval/` | Remote eval sidecar, JPEG server, client configs, Docker precheck |
| `openlet_final/submission/` | Dockerfile, packaging/self-check scripts, launcher template |
| `openlet_final/results/` | Rollout CSVs, LET latency chunks, LoRA 10k validation metrics/split, camera montages |
| `tools/swanlab/` | SwanLab mirror, checkpoint verification, completion/disk monitoring used during training |
| `kuavo_*`, `configs/`, `third_party/` | Upstream LeTools-Learning framework code (see `README_UPSTREAM.md`) |

## Reproduce the report figures and PDF

Only the figure regeneration needs Python + matplotlib; building the PDF needs a LaTeX toolchain with `latexmk` and `bibtex`.

```bash
cd report
python -m pip install matplotlib
python -X utf8 scripts/make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

`make_figures.py` reads `report/data/action_traces.csv` and `report/data/validation_metrics.csv`; it does not need the original cloud logs. The PDF is 8 pages: 6 pages of main text plus references/statements and a one-page appendix.

## What is not in this repository

Model weights, LoRA DCP shards, Docker image tar/zip files, the full OpenLET simulator source, and raw multi-GB eval logs/videos are not committed. The archived report and `openlet_final/` keep the configs, patches, scripts, summary CSVs, loss records, and sanitized documentation needed to understand and rebuild the pipeline. Base checkpoints and data remain subject to the OpenLET challenge and model-owner access terms.

## Limitations

- Remote-inference/local-simulation latency is the leading explanation for the 0/1 rollouts, but no local-inference 40k control exists in the archive, so a residual policy or controller error cannot be excluded.
- The LoRA validation split is post hoc relative to the 40k base model; the loss reduction is an adaptation diagnostic, not a held-out generalization claim for 40k.
- LoRA, merger, and action-expert training happen together, so the 32.9% reduction is not attributable to LoRA alone.
- There is no post-LoRA simulator success measurement; the 10k DCP still needs merge/export and multi-seed evaluation.

## Credits and license

This repository is a fork of the upstream LeTools-Learning codebase and retains its `LICENSE`, `NOTICE`, and `README_UPSTREAM.md`. OpenLET task data, KUAVO-VLA checkpoints, and the Qwen3-VL backbone follow their respective organizers' and model owners' terms. The report was prepared for CSC5051/CSC6052/MDS5110 Natural Language Processing, Fall 2026.
