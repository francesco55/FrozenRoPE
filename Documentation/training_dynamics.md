# Training dynamics: which runs are undertrained? (2026-12-03)

> **Full-FT caveat (2026-12-14):** the full-FT runs here (`xp_fft_*`, `xpt3_fft_*`) trained bf16 weights without fp32 master weights and are **invalid** (most weights never moved; CLAUDE.md step 9). Ignore the full-FT conclusions below until the `d1214_fft_yarn` rerun replaces them.

Data: every training run in the shared SCC checkout,
`/projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE/outputs/sweeps/`. That covers the RQ1 learned
sweeps (`temp_*`), the RQ2 PoSE sweeps (`pose_pos_temp_*`, `length_source: positions`) and the
experiment-plan arms (`xp_*`) and their tuned-init reruns (`xpt3_*`). Script: `scripts/analysis/training_dynamics.py` (usage in its docstring).

## Verdict

- **Undertrained:** the positional-only runs started from **init0** (a = 0, identity temperature),
  above all at lr 1e-2 and under PoSE. Their loss is still falling clearly when training ends.
- **Slightly undertrained:** the **LoRA-all** arms (yarn and pos) and **FFT-yarn**. Val NLL@16k is
  still dropping by about 0.001–0.004 per 100 steps at step 500.
- **Converged:** all positional-only runs started from YaRN (**inityarn**), plus **LoRA-qk-pos**,
  **FFT-pos** and the selected LoRA-qk-yarn run.
- **Limited by the LR, not by steps:** arms with learned temp_head positional parameters at
  lr 1e-2–3e-2. Val passkey@16k swings widely between rounds, and pos_only at lr 3e-2 gets *worse* NLL as it trains.

## Method

- The LR is **constant** in every run (no warmup or decay; `posext/train.py`). A curve that levels
  off is therefore a real plateau, not the schedule dropping.
- Train loss comes from the `step k/N loss=...` log lines (every 10 steps). Each step is one
  sequence from a different book, so single points are noisy. I compare windowed averages and the
  slope of a linear fit over the second half of training (per 100 steps, ± standard error). Runs
  within a sweep family use seed 0 and see the same data in the same order, so their windows can
  be compared with each other.
- In-training validation (`val_history.jsonl`, every 100 steps: val NLL@16k on 8 sequences,
  passkey@16k on 100 prompts) exists only for the `xp_*` runs. The RQ1/RQ2 verdicts rest on
  train loss alone.
- With 100 prompts, the passkey standard error is at most about 0.05, so swings of 0.3 or more
  between rounds are real.

## Positional-only, RQ1 (16k sequences, 500 steps)

| Run | Loss 1–50 | Loss 200–300 | Loss 400–500 | Slope / 100 (± se) | Selected |
|---|---|---|---|---|---|
| temp_head init0 lr1e-2 | 5.486 | 3.957 | 2.817 | **−0.504 ± 0.036** | |
| temp_head init0 lr3e-2 | 5.256 | 2.804 | 2.667 | −0.052 ± 0.018 | ✓ |
| temp_layer init0 lr1e-2 | 5.621 | 3.910 | 2.807 | **−0.438 ± 0.039** | |
| temp_layer init0 lr3e-2 | 5.358 | 2.706 | 2.583 | −0.043 ± 0.018 | ✓ |
| temp_shared init0 lr1e-2 | 5.688 | 2.876 | 2.646 | −0.060 ± 0.018 | |
| temp_shared init0 lr3e-2 | 5.361 | 2.624 | 2.602 | −0.003 ± 0.018 | ✓ |
| temp_head inityarn lr1e-2 | 2.706 | 2.505 | 2.506 | +0.003 ± 0.018 | ✓ |
| temp_head inityarn lr3e-2 | 2.669 | 2.552 | 2.580 | +0.008 ± 0.018 | |
| temp_layer inityarn lr1e-2 | 2.718 | 2.530 | 2.523 | +0.000 ± 0.018 | ✓ |
| temp_layer inityarn lr3e-2 | 2.686 | 2.578 | 2.563 | −0.009 ± 0.018 | |
| temp_shared inityarn lr1e-2 | 2.737 | 2.549 | 2.536 | −0.005 ± 0.018 | ✓ |
| temp_shared inityarn lr3e-2 | 2.695 | 2.561 | 2.558 | −0.002 ± 0.018 | |

The init0 head and layer runs at lr 1e-2 are far from converged. Even the selected lr 3e-2 runs
are still descending (about 2–3 standard errors) and end above the inityarn runs. Selected
temp_head runs, val NLL (all lengths): 2.745 (init0) vs 2.616 (inityarn). Part of the
"init0 < inityarn" gap is therefore an **optimisation gap**, not only a difference in where the
runs end up. temp_shared init0 at lr 3e-2 is the exception: it has converged, and it is also the
best RQ1 passkey@16k run (0.98).

## Positional-only, RQ2 PoSE (4k sequences, 2000 steps)

| Run | Loss 1–50 | Loss 800–1200 | Loss 1600–2000 | Slope / 100 (± se) | Selected |
|---|---|---|---|---|---|
| head init0 lr1e-2 | 5.377 | 3.534 | 2.753 | **−0.094 ± 0.007** | |
| head init0 lr3e-2 | 5.228 | 2.816 | 2.716 | −0.011 ± 0.004 | ✓ |
| layer init0 lr1e-2 | 5.440 | 3.344 | 2.780 | **−0.060 ± 0.008** | |
| layer init0 lr3e-2 | 5.232 | 2.818 | 2.747 | −0.001 ± 0.004 | ✓ |
| shared init0 lr1e-2 | 5.523 | 3.123 | 2.706 | **−0.044 ± 0.006** | ✓ |
| shared init0 lr3e-2 | 5.304 | 2.929 | 2.937 | −0.007 ± 0.009 | |
| head inityarn lr1e-2 | 2.594 | 2.614 | 2.597 | −0.002 ± 0.003 | ✓ |
| head inityarn lr3e-2 | 2.695 | 2.631 | 2.630 | +0.001 ± 0.003 | |
| layer inityarn lr1e-2 | 2.626 | 2.652 | 2.651 | −0.001 ± 0.004 | ✓ |
| layer inityarn lr3e-2 | 2.785 | 2.858 | 2.751 | +0.000 ± 0.004 | |
| shared inityarn lr1e-2 | 2.675 | 2.666 | 2.658 | −0.001 ± 0.004 | ✓ |
| shared inityarn lr3e-2 | 2.926 | 2.769 | 2.738 | −0.013 ± 0.007 | |

All three init0 arms at lr 1e-2 are still falling at step 2000, and the selected shared init0 run
is one of them. PoSE losses are on 4k sequences, so compare them only with each other, not with
the 16k tables. Every PoSE arm scores 0 on val passkey@16k. That is a separate question from
training length: more steps for init0 would close the NLL gap, but nothing here suggests they
would fix 16k retrieval.

## Experiment-plan arms (`xp_*`, 16k sequences, 500 steps)

Val NLL@16k and passkey@16k at steps 100 / 200 / 300 / 400 / 500 (in-training validation).

| Arm / run | Slope / 100 | Val NLL@16k | Val passkey@16k | Selected |
|---|---|---|---|---|
| pos_only lr1e-2 | +0.002 | 2.700 2.693 2.692 2.693 2.693 | 0.20 0.00 0.00 0.16 0.00 | ✓ |
| pos_only lr3e-2 | +0.012 | 2.706 2.712 2.714 2.724 **2.740** | 0.20 0.11 0.35 0.54 0.15 | |
| lora_qk_yarn lr1e-4 | −0.006 | 2.729 2.698 2.687 2.682 2.679 | 0.79 0.84 0.93 0.95 0.95 | |
| lora_qk_yarn lr3e-4 | −0.005 | 2.691 2.676 2.669 2.666 2.664 | 0.96 0.99 0.99 0.99 1.00 | ✓ |
| lora_qk_pos lr1e-4 | −0.002 | 2.685 2.670 2.667 2.665 2.664 | 0.63 0.01 0.27 0.17 0.72 | |
| lora_qk_pos lr3e-4 | −0.002 | 2.671 2.663 2.661 2.659 2.659 | 0.96 0.99 0.36 0.99 0.99 | ✓ |
| lora_all_yarn lr1e-4 | −0.025 | 2.690 2.672 2.667 2.663 2.661 | 0.91 0.98 0.99 1.00 1.00 | |
| lora_all_yarn lr3e-4 | −0.025 | 2.671 2.664 2.661 2.657 2.657 | 1.00 1.00 1.00 1.00 1.00 | ✓ |
| lora_all_pos lr1e-4 | −0.024 | 2.671 2.664 2.660 2.659 2.658 | 1.00 0.80 0.99 0.75 0.98 | ✓ |
| lora_all_pos lr3e-4 | −0.024 | 2.664 2.659 2.657 2.656 2.655 | 0.99 1.00 1.00 0.98 1.00 | |
| fft_yarn lr1e-5 | −0.006 | 2.733 2.712 2.703 2.697 2.693 | 0.82 0.83 0.87 0.88 0.87 | |
| fft_yarn lr3e-5 | −0.001 | 2.685 2.673 2.668 2.666 2.662 | 0.87 0.91 0.93 0.96 0.98 | ✓ |
| fft_pos backbone lr1e-5 | +0.005 | 2.678 2.669 2.668 2.671 2.668 | 0.32 0.25 0.00 0.36 0.00 | |
| fft_pos backbone lr3e-5 | +0.003 | 2.668 2.663 2.661 2.660 2.660 | 0.91 0.98 0.99 0.96 1.00 | ✓ |

The train-loss slope standard error is about 0.016–0.024 per 100 steps for these runs, so only
the LoRA-all slopes (about 1.5 standard errors) hint at a trend. Val NLL is the cleaner signal.

- **LoRA-all** (both inits) and **FFT-yarn** still improve at step 500. Each of these has at least
  one run, the selected one included, whose val NLL is still dropping about 0.002–0.004 per 100
  steps. A 1000-step run would likely gain a little NLL; passkey is already at its ceiling for
  most of these runs.
- **LoRA-qk-pos** and **FFT-pos** have levelled off.
- **pos_only** (temp_head, YaRN init, the same parameters as the `xp_*_pos` arms without LoRA/FT):
  NLL is flat at lr 1e-2 and **gets worse** at lr 3e-2 (2.706 → 2.740). Its passkey jumps around.
  More steps would not help.

## The positional LR is the bigger issue

Every arm that trains temp_head positional parameters at the default positional lr (1e-2; set by
`train.lr`, separate from `lora.lr` / `lr_backbone`) has a noisy passkey@16k:

- pos_only lr1e-2: 0.20 / 0 / 0 / 0.16 / 0
- FFT-pos (backbone lr 1e-5): 0.32 / 0.25 / 0 / 0.36 / 0
- LoRA-qk-pos lr1e-4: 0.63 / 0.01 / 0.27 / 0.17 / 0.72
- LoRA-all-pos lr1e-4 (selected): 1.00 / 0.80 / 0.99 / 0.75 / 0.98

The yarn-tuned LoRA and FFT arms, with no learned positional parameters, rise steadily instead.
A faster backbone or adapter LR (3e-4 / 3e-5) seems to cover for the noise. For the `_pos` arms,
the final checkpoint's passkey therefore depends partly on which step training happened to end on.

## Tuned-init reruns (`xpt3_*`, 2026-12-04)

The four `_pos` arms again, with two changes. The positional parameters now start from **tuned**
YaRN (factor 4, beta_fast 64, beta_slow 2, attention 1.2, i.e. `xp_base_yarn_tuned` at step 0)
instead of YaRN defaults, and the positional lr is lower (pos_only sweeps 1e-3 / 3e-3; the LoRA
and FFT arms use 3e-3). Everything else is as in `xp_*`. The two changes were made together, so
their effects cannot be separated.

| Arm / run | Slope / 100 | Val NLL@16k | Val passkey@16k | Selected |
|---|---|---|---|---|
| pos_only lr1e-3 | −0.005 | 2.742 2.713 2.702 2.695 2.691 | 0.79 0.80 0.00 0.11 0.01 | |
| pos_only lr3e-3 | −0.000 | 2.702 2.689 2.685 2.682 2.681 | 0.80 0.01 0.28 0.20 0.05 | ✓ |
| lora_qk_pos lr1e-4 | −0.003 | 2.681 2.667 2.661 2.659 2.658 | 0.99 0.79 1.00 0.91 0.79 | |
| lora_qk_pos lr3e-4 | −0.003 | 2.671 2.660 2.657 2.656 2.656 | 1.00 1.00 1.00 1.00 0.99 | ✓ |
| lora_all_pos lr1e-4 | −0.024 | 2.672 2.665 2.663 2.660 2.660 | 1.00 1.00 1.00 1.00 1.00 | ✓ |
| lora_all_pos lr3e-4 | −0.024 | 2.669 2.663 2.663 2.658 2.659 | 1.00 1.00 1.00 1.00 1.00 | |
| fft_pos backbone lr1e-5 | −0.000 | 2.678 2.666 2.663 2.660 2.658 | 0.05 0.79 0.70 0.78 1.00 | |
| fft_pos backbone lr3e-5 | +0.001 | 2.666 2.658 2.655 2.653 2.650 | 0.82 1.00 1.00 1.00 1.00 | ✓ |

Final grad norms are 1.0–1.6 in every run (first log lines: 8–20, against 11–125 in `xp_*_pos`).

- **No run overfits.** Val NLL falls or stays flat everywhere. With one epoch and no repeated
  books, the train-loss slope is measured on unseen data.
- **The passkey oscillations are gone** in the selected LoRA/FFT runs: about 1.00 from step 200 on,
  against e.g. 0.96 / 0.99 / 0.36 / 0.99 / 0.99 for lora_qk_pos and 1.00 / 0.80 / 0.99 / 0.75 / 0.98
  for lora_all_pos in `xp_*`. Of the lr sweeps, only the lower LoRA lr (qk 1e-4) still swings.
- **Converged:** lora_qk_pos lr3e-4 (last 100 steps: −0.0001 NLL). **Nearly converged:** pos_only lr3e-3.
- **Slightly undertrained:** lora_all_pos (train loss on fresh books still −0.024 per 100 steps, the
  same as in `xp_*`; val NLL flat on 8 sequences) and fft_pos lr3e-5 (val NLL still −0.003 per 100 steps).
- **pos_only loses 16k passkey while NLL improves.** It starts at tuned YaRN's passkey (0.79–0.80
  at step 100) and drops to about 0 by step 200 (lr 3e-3) or 300 (lr 1e-3). A lower lr only delays
  it. Test RULER@16k is nevertheless far above tuned YaRN (57.4 vs 23.9), so the next-token
  objective pulls the positional parameters away from what this one prompt format needs. That is an
  objective mismatch, not overfitting. 90% of its 16k passkey failures repeat the filler text.

Test results (RULER avg / @16k): pos_only 66.2 / 57.4 (xp: 58.5 / 43.1), lora_qk_pos 69.6 / 60.6
(xp: 67.1 / 57.3), lora_all_pos 71.0 / 62.4 (xp: 67.9 / 59.8), fft_pos 69.9 / 61.3 (xp: 66.0 / 58.5).
Each is now level with or above its `_yarn` twin (lora_qk 67.9 / 60.2, lora_all 70.6 / 63.2, fft 65.0 / 58.4).

## Suggested follow-ups (not run)

None of these depend on existing runs for cost comparisons, so they can be queued **without pinning
a GPU type** (default request: any Ampere+ GPU with >= 40 GB; `--gpu-memory 48G` for full FT).

1. **init0 RQ1/RQ2:** rerun the head and layer arms with more steps (e.g. 1500 at 16k) or report
   them as not converged. For a fair init0 vs inityarn comparison, the two need comparable convergence.
2. **Positional LR:** done in `xpt3_*` (above), together with the tuned-YaRN start. A cosine decay is
   still untried. For pos_only, picking the step-100 or step-200 snapshot keeps tuned YaRN's passkey
   with most of the NLL gain.
3. **LoRA-all / FFT-yarn:** optional 1000-step runs to measure the remaining NLL and RULER gain.
4. Selecting the last checkpoint is risky when passkey jumps around. The pipeline already writes `snapshots/step_<k>/`; selecting
   the best step on val passkey or RULER would be the cheap alternative to retraining.
