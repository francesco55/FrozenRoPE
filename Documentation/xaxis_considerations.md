# Cost / efficiency x-axis: considerations

> **Note 2026-12-14:** RQ2/PoSE was cut, and `--gpu-type L40S` pinning (below) is no longer used.

> **Update 2026-12-03:** GPU-hours are not used as a figure axis after all, and jobs are no
> longer pinned to one GPU type (any Ampere+ GPU with >= 40 GB; 48 GB for full FT). The GPU-hours
> discussion below is kept for reference.

Companion to `1202ExperimentPlan.md` (2026-12-02). Question: what to put on the x-axis when
comparing retrieval (RULER / passkey) across methods that train very different numbers of
parameters (positional-only, LoRA, full fine-tuning).

## Recommendation

- **Main figure:** retrieval vs **trainable parameters** (log x), all arms trained on the same
  500 sequences; training-free baselines (none / PI / YaRN) as a horizontal reference.
- **Scaling figure:** retrieval vs **GPU-hours on one pinned GPU type** (or **training tokens**
  if pinning is impractical), one curve per arm, training budgets e.g. 125 / 250 / 500 / 1000 /
  2000 sequences.
- **Efficiency table:** peak training memory, checkpoint size, training context length,
  inference overhead at 16k, per arm.

## Why not training FLOPs (at fixed data)

Every method runs the full forward pass and backpropagates through every layer; even
positional-only training needs activation gradients through the whole network. Full fine-tuning
only adds the weight-gradient matmuls (and the optimizer step). With gradient checkpointing all
arms land within roughly **1.2-1.3x** of each other in FLOPs (estimate, not measured). At a fixed
500 sequences the figure would be a vertical stack of points, not a trade-off curve.

FLOPs are still fine on the scaling figure, but there FLOPs ~ (method constant) x tokens, with
the constant differing by at most ~1.3x, so tokens show the same curves without the accounting.

## Candidate axes

| Axis | Answers | Notes |
|---|---|---|
| **Trainable parameters** | How much of the model must change | Spans ~7 orders of magnitude (table below). Hardware-independent. Main figure. |
| **GPU-hours (pinned GPU)** | What it costs in practice | Captures optimizer / weight-gradient / memory overheads FLOPs miss. Only fair on one GPU type (see below). |
| **Training tokens** | How much long-context data is needed (sample efficiency) | Hardware-independent version of the scaling curve. |
| **Peak training memory** | Which GPU you need | Already logged (`peak_gpu_memory_gb` in `train_summary.json`). Bigger separation than FLOPs: AdamW states + weight grads for 1.48B params. |
| **Training context length** | Can you train on short data? (RQ2, PoSE) | PoSE at 4k: ~0.34 s/step vs ~2.1 s/step at 16k on L40S, ~6x cheaper. |
| **Checkpoint size** | Storage / serving many extended variants | ~73 KB (positional) vs ~3 GB (full FT). Proportional to trainable params: a table column, not a separate axis. |
| **Inference overhead at 16k** | Cost after training | Merged LoRA adds none; per-layer rotation and DaRoPE add a little. Measure once per arm. |
| Energy / dollars | — | GPU-hours x a constant; adds nothing. |

## Trainable parameters per arm (OLMo-2-0425-1B)

| Arm | Trainable params | Source |
|---|---|---|
| PosExt, shared frequencies | 64 | real-checkpoint count |
| PosExt, per-head frequencies + temperature | 16,896 | real-checkpoint count |
| DaRoPE (RQ3) | 524,544 | real-checkpoint count |
| LoRA Q/K, r = 8 | 1,048,576 (+ PosExt if combined) | computed |
| LoRA all linear layers, r = 8 | 6,029,312 | computed |
| Full fine-tuning | 1,484,916,736 (1.07B without embeddings) | training log |

## Training time: pin the GPU type

On SCC the GPU type changes step time by more than most method differences:

| Run | GPU | s/step at 16k | Source |
|---|---|---|---|
| PosExt only (16,896 params) | L40S | ~2.1 | RQ1 `train_summary.json` |
| PosExt only | A6000 / A40 | ~3.1 | RQ1 `train_summary.json` |
| Full fine-tuning (1.48B params) | RTX PRO 6000 Blackwell | ~1.35 | `logs/rq4_smoke_9046013.log` (branch `feat/rq4-full-ft`), 20-step smoke run |

Taken at face value, full fine-tuning looks *faster* than training 17k parameters, which is the
newer GPU, not the method. For GPU-hours:

- Pin one GPU type for every run that goes on the figure (`pipeline.sh ... --gpu-type L40S`).
- Use steady-state step time x steps; exclude in-training validation, checkpoint saving and
  queue time.

## Logging needed before the runs

`train_summary.json` records `gpu_name`, `peak_gpu_memory_gb` and parameter counts, but not:

- training wall time and steady-state s/step (excluding validation),
- tokens seen,
- training mode (positional / LoRA targets / full FT) and training context length,

so these should be added (then FLOPs and GPU-hours can be computed afterwards for any figure).
