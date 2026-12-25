# 2. Diagnostics, timing audit, and LoRA validation

This document summarizes the evidence behind the report. Numbers are taken from the archived rollout CSVs, LET latency log, action-execution timestamps, and LoRA validation record.

## 2.1 Diagnostic rollouts

Protocol: simulator inside the official Linux environment, seed 28, 700-step budget, right arm, 20° head pitch, two cameras, one episode per condition. All inference ran on a cloud L40S through an SSH tunnel while the simulator ran locally.

| Policy | h | Success | Steps | Wall-clock (s) | × 70 s nominal | Reach–close cycles |
|---|---:|---:|---:|---:|---:|---:|
| LET (zero-shot, async) | 25 | 0/1 | 700 | 739.4 | 10.6× | 0 |
| OpenLET-40k (sync) | 25 | 0/1 | 700 | 778.0 | 11.1× | ≈ 8 |
| OpenLET-40k (sync) | 50 | 0/1 | 700 | 683.2 | 9.8× | ≈ 8 |

Behavioral evidence:

- **LET** does not attempt a grasp; the arm hovers in free space and the gripper stays in a non-task pattern. This indicates task behavior comes from post-training.
- **OpenLET-40k** reaches, closes, and withdraws roughly eight times; the fingers close around empty space next to the target cylinder. The observed miss is about 1–2 cm, but its cause is not attributed to the policy without a local-inference control.
- **h=50** was verified by a direct server response of shape `(50, 18)`; it reduces wall-clock time relative to h=25 but remains 9.8× slower than the 70 s nominal clock.

## 2.2 Timing audit (leading explanation)

A 700-step episode at 10 Hz has a 70 s nominal duration. The archived episodes took 683.2–778.0 s, or 9.8–11.1× nominal.

Remote latency measurements:

- 40k server: about 3.5 s per chunk (server log summary).
- LET: 53 chunk requests, mean 6.239 s, p95 14.851 s, max 22.452 s (`results/rollouts/latency_chunks_let.csv`).

Mechanism:

1. A 25-step chunk spans 2.5 s; a 3.5 s RPC already exceeds that action horizon. A 50-step chunk spans 5.0 s; a 3.5 s RPC consumes 70% of it before the next chunk can be requested.
2. LET used asynchronous prefetch at threshold 0.5. The client submits a new request when 12 actions (1.2 s at 10 Hz) remain, so a 6.24 s response underruns the queue by about 5.0 s per chunk.
3. The synchronous 40k runs block at every chunk boundary; timestamps of the 700 executed actions span 553–628 s, with multi-second gaps at chunk boundaries.
4. The simulator rate limiter returns immediately when a policy step is slower than 10 Hz, so the control cadence follows model-response arrival rather than a uniform 10 Hz clock.

Interpretation: the policy was not evaluated in the closed-loop 10 Hz regime it was trained for. Under this stop-and-go loop, a task-aware policy can close on empty space even when action semantics are right. The observed 1–2 cm offset is therefore best treated as a symptom of the latency-bound loop, not as proof of a policy precision deficit.

### What is still unproven

There is no local-in-container rollout of the same 40k checkpoint in the archive. A residual policy or controller error may remain once latency is removed. Remote-inference/local-simulation latency is therefore the **leading explanation**, not a causally proven root cause.

## 2.3 Other checks

- **Chunk truncation:** excluded as primary cause. h=25 and h=50 both use all 700 steps and produce the same qualitative eight-cycle failure.
- **Resolution:** a 4 cm cylinder spans about 86 px at 640×480 and about 34 px at 256×256 (roughly 1.2 mm/px), so a 1–2 cm error is 8–17 input pixels. Resizing is an unlikely primary cause.
- **Input/mapping checks:** prompt, camera keys, right-arm state/action layout, 20° head pitch, and SG100 mapping were verified before the adaptation run.
- **Tensor checks:** 40k post-training changed only action-expert tensors relative to LET (max abs diff 0.232; vision/language 0.0).

## 2.4 Secondary result: LoRA validation loss

The 10k adaptation run starts from the 40k `hf_ckpt` with zero-initialized LoRA branches, so step 0 is functionally identical to 40k.

| Step | Total loss | VLA flow loss |
|---:|---:|---:|
| 0 | 0.054382 | 0.052841 |
| 1,000 | 0.050568 | 0.049107 |
| 2,000 | 0.047944 | 0.046541 |
| 3,000 | 0.043364 | 0.041972 |
| 4,000 | 0.042341 | 0.040974 |
| 5,000 | 0.043053 | 0.041706 |
| 6,000 | 0.040564 | 0.039242 |
| 7,000 | 0.039711 | 0.038407 |
| 8,000 | 0.037897 | 0.036595 |
| 9,000 | 0.036749 | 0.035453 |
| 10,000 | 0.036758 | 0.035462 |

- VLA flow loss: 0.052841 → 0.035462, an absolute reduction of 0.01738 and **32.9% relative**.
- Total loss: 0.054382 → 0.036758, **32.4% relative**.
- The VLA loss falls at every logged interval except 4,000–5,000 (0.040974 → 0.041706), then plateaus near 10k.
- 10k is the latest checkpoint, not one selected by early stopping.

Interpretation and caveats:

- This measures fit to the 50 validation episodes after a combined LoRA + merger + action-expert update; it is a meaningful optimization result.
- It is **not** evidence of better success under a correctly timed closed loop.
- The split is post hoc relative to 40k, so the 40k step-0 value is in-sample for the base model.
- LoRA, mergers, and action expert were trained together; the reduction cannot be attributed to LoRA alone.
- The adapted checkpoint has not been merged or rolled out in the simulator.

## 2.5 Next experiments

1. Package 40k and the adapted checkpoint into the official in-container runtime; compare local vs remote inference at the same checkpoint, seed, and evaluator.
2. If local inference succeeds where the remote loop failed, treat the earlier failure as an evaluation-infrastructure artifact and rerun the accuracy analysis; otherwise separate policy error from controller kinematics using dataset-action replay.
3. Merge and export the 10k DCP, verify key compatibility with the 40k checkpoint, and evaluate five seeds of ten episodes.
4. Add LoRA-only, merger-only, and rank ablations with a fresh split and train-only normalization.
