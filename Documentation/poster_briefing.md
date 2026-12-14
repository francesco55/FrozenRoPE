# Poster briefing (`Poster.pdf`)

Sources: `Poster.md`, `depth_analysis.md`, `training_dynamics.md`, `findings.md`, test JSONs of the final arms
(SCC `results/sweeps/{xp_*,xpt3_pos_only}`).

| Poster name | Sweep id | What it is |
|---|---|---|
| Base OLMo-2-1B | `xp_base_none` | stock RoPE |
| YaRN | `xp_base_yarn_tuned` | grid-tuned YaRN (factor 4, β_fast 64, β_slow 2, attn 1.2), training-free |
| AdaRoPE | `xpt3_pos_only` (lr 3e-3) | learned per-head band speeds + temperature, backbone frozen |
| LoRA on Q/K | `xp_lora_qk_yarn` | LoRA r=8 on W_Q, W_K + tuned YaRN |
| LoRA | `xp_lora_all_yarn` | LoRA r=8 on every linear + tuned YaRN |
| Full Fine Tuning | `xp_fft_yarn` | all weights + tuned YaRN |

## 1. The story (60 s)

1. OLMo-2-1B is trained on 4k. At 16k: RULER 73 → 0, PPL 13 → 425.
2. YaRN fixes 16k partly but hurts 4k (RULER 73 → 46); fine-tuning changes the weights.
3. Question: **what is the smallest set of parameters to train to extend context?**
4. AdaRoPE trains **16,896 numbers** (band speeds + per-head temperature); all 1.48B weights frozen.
5. RULER@16k: **23.9 → 57.4**, ~85% of LoRA-all's gain (63.2) with 0.3% of its parameters. Full FT: 58.4.
6. RULER@4k: **75.1** (base 72.8, YaRN 46.0), so YaRN's short-context loss is gone.
7. Misses mostly copy a real needle from the wrong place: YaRN over-copies the end, AdaRoPE the start.

## 2. Background

- **RoPE:** 128-dim head = 64 bands; band j rotates by `m·θ_j`, `θ_j = 500000^(-2j/128)`. Score depends on
  relative distance. Fast bands = local order, slow bands = long range.
- **Unseen angles:** bands 32–63 (wavelength > 4096) never complete a turn in pretraining; at 16k they reach
  new angles → collapse.
- **PI:** divide positions by 4; blurs fast bands. On OLMo-2: PPL ~110, RULER 0 everywhere (not on poster).
- **YaRN:** slows only slow bands (ramp between β_slow and β_fast), scales logits by 1.44. One formula for all
  heads and lengths → 4k also gets compressed positions.
- **Diluted attention:** 4× more keys spread the softmax. Frequencies alone: good PPL, RULER@16k ≈ 1; adding
  temperature: 53 (Nov RQ1). Frequencies fix *where*, temperature fixes *how sharply*.

## 3. Method

- **Band speeds:** `θ̂ = e^a·θ`, `a ∈ R^{16×16×64}` = 16,384.
- **Temperature (AdaScale):** queries scaled by `λ_h(L) = (1/T_h)·[ln(1 + max(L,4096)/4096)]^{γ_h}`,
  L = keys the query sees; 2 × 256 heads = 512.
- **Init = tuned YaRN** (exact at step 0). Beat a = 0 in Nov and converged in ~20 vs 150–250 steps. First run
  started from *default* YaRN (43.1); rerun from tuned YaRN + lower lr → 57.4.
- **Per head** beats per layer / shared (53.1 vs 35.6 / 36.2, Nov RQ1).
- **Cost:** gradients flow through all layers, so memory/time ≈ LoRA (~11.6 GB, ~0.3 GPU-h). The saving is
  trainable/stored params (KB file vs 3 GB).
- Details if asked: per-layer rotation computed in each attention layer; applied after QK-norm; positional
  params fp32 in a bf16 model; non-reentrant checkpointing required.

**Protocol (all arms):** 500 PG-19 chunks × 16k, one epoch, LM loss only (no retrieval training), AdamW,
constant lr. lr chosen on RULER val @16k (seed 1234, 100/task). Test: 8 NIAH tasks × 500 × 3 lengths
(seed 42), greedy, 128 tokens, exact match; RULER data + scoring, our inference (vLLM can't run our attention).

## 4. Results

| Model | Trainable | RULER 4k / 8k / **16k** | PPL 4k / 8k / 16k | Passkey@16k |
|---|---|---|---|---|
| Base | 0 | 72.8 / 0.0 / **0.0** | 13.4 / 109 / 425 | 0.00 |
| YaRN | 0 | 46.0 / 35.0 / **23.9** | 16.1 / 17.3 / 17.3 | 0.77 |
| **AdaRoPE** | **16.9K** | **75.1** / 66.0 / **57.4** | 13.8 / 13.4 / 12.4 | 0.06 ⚠ |
| LoRA Q/K | 1.05M | 75.6 / 67.8 / **60.2** | 13.5 / 13.2 / 12.2 | 0.99 |
| LoRA | 6.03M | 77.9 / 70.7 / **63.2** | 13.4 / 13.1 / 12.1 | 1.00 |
| Full FT | 1.48B | 72.7 / 64.1 / **58.4** | 13.5 / 13.1 / 12.2 | 0.99 |

- **Frontier:** YaRN → AdaRoPE → LoRA Q/K → LoRA; Full FT below it. *"0 → 17K params buys 33 points; the
  next 6M buy 6 more."*
- **Per task @16k (YaRN → AdaRoPE):** single_1 50 → 99.6, single_2 58 → 99, single_3 12 → 92, multikey_1
  30 → 64. multikey_2/3 ≈ 0 for both; multikey_2 is where LoRA wins (24 vs 0.4).
- **Examples (multikey_1):** #401, needle at 48%: YaRN gives the last needle (recency), trained models correct.
  #137, needle at 18%: AdaRoPE gives the first needle (primacy), YaRN correct.
  Pooled multikey_1–3 wrong copies: YaRN 120 from last 10% vs 65 from first; AdaRoPE 191 first vs 42 last
  (chance ≈ 10% each). Weak within multikey_1 alone (YaRN's top miss there is no number, 225/351): say
  "over-copies", not "fails mainly by copying".
- **Depth heatmap (multikey_1, ~50 prompts/cell, ±12–14 pts):**
  - 4k: U-shape for every model incl. base (100 / 58 / 97) = Lost in the Middle, a base trait.
  - YaRN below base at 4k; at 16k its middle collapses (6–11% at 50–70%).
  - 16k trained models strong at the end (AdaRoPE 89, LoRA 93–96); AdaRoPE weak at the start (42 / 36 vs ~70).

## 5. Q&A

- **"Isn't this the AdaRoPE paper?"** Same modules, and the paper also freezes the backbone. Ours: port to
  OLMo-2 (QK-norm, 4k → 16k), tuned-YaRN init, same-data comparison vs LoRA/FFT, failure + depth analyses.
- **"Saves compute?"** Not in training. Saves trainable/stored params; weights untouched, no forgetting.
- **"Passkey 6%?"** Temperature drifts flatter (T 0.69 → ~0.86); passkey breaks past T ≈ 0.78. Val passkey
  0.80 at step 100, ~0 by 200–300 while loss keeps falling: LM loss favours flatter attention (objective
  mismatch, not overfitting). 90% of failures continue the filler; RULER single_1 works (99.6) because its
  query repeats a unique key. LoRA/FFT drift too but W_Q/W_K compensate. Early stop (step 100–200): passkey
  0.78–0.79 for −1–2 RULER pts.
- **"Why is full FT ≤ LoRA?"** Bug: bf16 weights without fp32 master, only 16–20% of weights ever changed.
  Treat FFT as a lower bound.
- **"Robust?"** One seed. Rerun changed init and lr together, so the +14 can't be split. Depth cells ±12 pts.
- **"Why multikey?"** Single-needle tasks are at ceiling (≥ 92) for all trained models.
- **"Is AdaRoPE > base at 4k explained?"** Measured, mechanism not isolated (per-head re-tuning may undo
  part of YaRN's stretch).
- **"What did it learn?"** Per-head, mixed-sign band changes, concentrated in few heads, ~2× larger in slow
  bands; mean ≈ 0 (no global rescale).
- **"PoSE?"** RQ2 (Nov): 16k RULER ~0 for all six variants; temperature never sees 16k keys.
- **"DaRoPE?"** RQ3: implemented and tested, not run at scale (~525K params).
- **"HellaSwag/ARC/PIQA?"** Not run; short-context evidence is RULER@4k and PPL@4k (13.8 vs 13.4).

## 6. Fix before printing

1. Method box says "1.2B weights FROZEN"; should be **1.48B** (or 1.5B).
2. Delete hidden/off-page Canva text: "RoPE: positions as turning arrows", "Learned dials find the needle…",
   "Lower perplexity than YaRN", "Attention analysis: where does the model look?".
3. Examples mark the last needle at 100%; heatmap axis is 0–90 (bin starts). Same thing.
4. "Pick Best Run · RULER NIAH val" = val **@16k**.
5. Takeaway 2 "similar to LoRA and full FT": true at 3–6 pts behind; FFT caveat applies.
