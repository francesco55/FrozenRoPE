# Per-head attention: why pos-only fails passkey at 16k (2026-12-11)

Models: stock, tuned YaRN, and the selected `xpt3_*` runs pos-only (`rq4_pos_only_temp_head_yarn__lr3e-3`) and
LoRA QK + pos (`rq4_lora_temp_head_yarn__lr3e-4`) from the shared SCC checkout,
`/projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE/outputs/sweeps/`. Script: `posext/eval/head_attention.py`
(usage in its docstring), figures `scripts/analysis/plot_head_attention.py`; jobs `scripts/scc/head_attention.qsub` (SCC job 9210877) and
`scripts/scc/head_causal.qsub` (job 9211879). Results: `outputs/head_attention/`.

## Verdict

- **Pos-only finds the passkey but loses it in the late layers.** Its early retrieval head (L4H1) puts 62% of its
  attention on the key at 16k. The late heads that carry the key to the answer (L11H2, L11H5, L12H4, L12H11,
  L12H13) put 40–60% on it in YaRN and LoRA QK + pos but only 4–16% in pos-only. The correct first token ranks
  about 6th (median rank 5), and the model continues the repeated filler instead.
- **Every model uses the same retrieval heads.** Stock at 4k reads the needle with the same 8 heads in every task
  (L9H14, L8H1, L13H12, L12H3, L4H1, L8H13, L12H6, L9H4). The extended models reuse them; none forms new ones.
- **Stock at 16k fails at finding, not answering.** Needle attention ~0 on every head, near-uniform attention.
- **LoRA QK restores exactly the late heads** (L12H11 0.04 → 0.77, L12H4 0.10 → 0.73 vs pos-only).
- **The passkey/RULER split comes from the filler.** Passkey filler is one sentence repeated thousands of times, a
  strong pull to keep copying; RULER's essay filler is not. Pos-only is ~100% on single_1/2 at 16k with the same
  head pattern as LoRA.
- **The learned positional parameters do not single out the late heads.** All heads end up less sharp than the YaRN
  start in both runs; pos-only's late heads are only slightly flatter than LoRA's (λ@16k 1.11 vs 1.15).
  Causal tests are below.
- **Working conclusion (pending the causal tests): the remaining gap between pos-only and LoRA QK + pos comes from a
  handful of late-layer heads (L11–L13), not from the whole model.**

## Method

- One teacher-forced forward pass per prompt (prompt + gold answer). For the **answer rows** (last prompt token and
  every answer token but the last) we recompute each head's attention row from the same rotated, temperature-scaled
  queries and keys the kernel receives (the attention function is wrapped during the call; model code unchanged),
  and average over those rows:
  - **needle**: attention mass on the needle tokens (passkey: the key line; RULER: every occurrence of the gold value)
  - **entropy** of the row (nats; uniform ≈ 9.7 at 16k), **sink** (first 4 tokens), **local** (last 64 keys)
  - **argmax_needle**: share of rows whose most-attended key is a needle token
- Per sample also: greedy output (correct = gold string in the output), teacher-forced log-probability of the gold
  answer, rank of its first token among the next-token logits (0 = top).
- Data: passkey v2, seed 7 (not the val/test eval seeds), 5 depths × 10 prompts per length; RULER **validation**,
  the 6 single-answer NIAH tasks, 25 samples per task and length. RULER generates 48 new tokens (single_3 and
  multikey_3 answers are UUIDs; the first run, job 9206832, used 16 and is superseded).
- With 25 samples an accuracy has a 95% interval of up to about ±20 pts, so the per-task accuracies here locate
  effects but are not headline numbers (those are the test-split results, 500 per task). The head-level gaps
  above (0.04 vs 0.77, 2% vs 100%) are far outside that noise.
- **Retrieval heads**: the 8 heads with the highest needle mass in stock at 4k, pooled over passkey and RULER.

## Passkey at 16k

![Passkey needle maps](figures/head_attention/fig1_passkey_needle.png)

![LoRA minus pos-only](figures/head_attention/fig3_lora_minus_pos.png)

The difference map is almost all blue: pos-only attends to the key less than LoRA QK + pos nearly everywhere, and
the deficit is spread over layers 8–13, not only the 5 outlined heads. Layers 0–7 barely differ.

| Model | Accuracy | Needle mass, 8 retrieval heads | Gold first-token rank (median) | Typical output |
|---|---|---|---|---|
| Stock | 0% | 0.00 | 29 | filler |
| YaRN (tuned) | 90% | 0.55 | 0 | the key |
| Pos-only | **2%** | 0.41 | **5** | "green. The sun is yellow…" |
| LoRA QK + pos | 100% | 0.71 | 0 | the key |

Heads with the largest needle-mass deficit in pos-only:

| Head | YaRN | Pos-only | LoRA QK + pos |
|---|---|---|---|
| L12H4 | 0.61 | 0.10 | 0.73 |
| L12H11 | 0.44 | 0.04 | 0.77 |
| L12H13 | 0.45 | 0.07 | 0.60 |
| L11H5 | 0.41 | 0.05 | 0.29 |
| L11H2 | 0.49 | 0.16 | 0.63 |
| L6H6 | 0.79 | 0.35 | 0.68 |
| L13H12 | 0.79 | 0.43 | 0.71 |
| L13H14 | 0.81 | 0.47 | 0.76 |

Best head per layer is similar up to layer 4 (0.77 / 0.62 / 0.77) and diverges from layer 11 on. By depth, pos-only
fails even when the key is near the end (depth 0.7–1.0: best head 0.84–0.89 on the key, accuracy 0–10%).

## RULER at 16k (validation, 25 per task)

![RULER needle maps](figures/head_attention/fig2_ruler_needle.png)

| Task | Stock | YaRN (tuned) | Pos-only | LoRA QK + pos |
|---|---|---|---|---|
| single_1 | 0.00 | 0.48 | 1.00 | 0.96 |
| single_2 | 0.00 | 0.52 | 1.00 | 1.00 |
| single_3 | 0.00 | 0.08 | 0.88 | 0.96 |
| multikey_1 | 0.00 | 0.32 | 0.60 | 0.76 |
| multikey_2 | 0.00 | 0.00 | 0.00 | 0.00 |
| multikey_3 | 0.00 | 0.00 | 0.00 | 0.04 |

multikey_2/3 fail for every model: needle mass on the best head drops to 0.26–0.61 and is spread over the
distractor keys.

## Learned positional parameters of these heads

λ = AdaScale query scale at the given length (YaRN start: 1.44 everywhere); |Δa| = mean absolute change of the
log frequency scales from the YaRN start.

| | Pos-only | LoRA QK + pos |
|---|---|---|
| λ@16k, all heads (mean) | 1.17 | 1.19 |
| λ@16k, 5 late heads | 1.04–1.16 (mean 1.11) | 1.11–1.19 (mean 1.15) |
| λ@16k, 8 retrieval heads | 1.08–1.23 | 1.16–1.25 |
| \|Δa\| (mean) | 0.11 | 0.06 |

Both runs flatten every head relative to the YaRN start, and pos-only moves its frequencies about twice as far, evenly
over layers. Nothing here is specific to layers 11–13. LoRA can also change what the heads attend to (W_Q, W_K), which
the positional parameters cannot.

## Causal tests (job 9211879, pending)

Passkey at 16k, 50 prompts per variant.

| Variant | Model | Intervention | Expected if the late heads are the cause | Result |
|---|---|---|---|---|
| `lora_ko_late5` | LoRA QK + pos | silence L12H4, L12H11, L12H13, L11H5, L11H2 | passkey drops | |
| `lora_ko_ctrl5` | LoRA QK + pos | silence 5 non-needle heads in L11–12 | ~100% | |
| `lora_ko_late_all` | LoRA QK + pos | silence all 21 needle heads in L11–13 (mass > 0.25) | large drop | |
| `lora_ko_ctrl_all` | LoRA QK + pos | silence the 15 non-needle heads in L11–13 (mass < 0.05) | high | |
| `pos_reset_11_13` | Pos-only | positional params of layers 11–13 back to the YaRN start | passkey recovers | |
| `pos_reset_0_2` | Pos-only | same for layers 0–2 (control) | stays low | |
| `pos_reset_all` | Pos-only | all layers back to the YaRN start (= `yarn` mode) | ≈ YaRN (90%) | |

Silencing a head zeroes its slice of the `o_proj` input (tested equal to zeroing those `o_proj` columns).

## Suggested follow-ups (not run)

1. LoRA restricted to layers 11–13 on top of pos-only: do those layers alone close the passkey gap?
2. Re-run the diagnostic on the RULER test split with more samples for quotable per-head numbers.
3. multikey_2/3: which distractor keys the needle heads attend to.
