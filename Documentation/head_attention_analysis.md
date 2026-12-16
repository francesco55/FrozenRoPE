# Per-head attention: why pos-only fails passkey at 16k (2026-12-11)

Models: stock, tuned YaRN, and the selected `xpt3_*` runs pos-only (`rq4_pos_only_temp_head_yarn__lr3e-3`) and
LoRA QK + pos (`rq4_lora_temp_head_yarn__lr3e-4`) from the shared SCC checkout,
`/projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE/outputs/sweeps/`. Script: `posext/eval/head_attention.py`
(usage in its docstring), figures `scripts/analysis/plot_head_attention.py`; jobs `scripts/scc/head_attention.qsub` (SCC job 9210877) and
`scripts/scc/head_causal.qsub` (job 9211879). Results: `outputs/head_attention/`.

> **Full-FT caveat (2026-12-15):** the `xpt3_fft_pos` run used in the test-split table trained bf16 weights without
> fp32 master weights and is **invalid** (most backbone weights never moved; see `depth_analysis.md` on
> feature/depth-evaluation-metrics). Its row is kept for the record but not used in any conclusion here.

## Verdict

- **Pos-only finds the passkey but loses it in the late layers.** Its early retrieval head (L4H1) puts 62% of its
  attention on the key at 16k. The late heads that carry the key to the answer (L11H2, L11H5, L12H4, L12H11,
  L12H13) put 40–60% on it in YaRN and LoRA QK + pos but only 4–16% in pos-only. Pos-only gives the key digits a
  median probability of 0.008 (YaRN 0.23, LoRA QK + pos 0.61) and continues the repeated filler instead.
- **Every model uses the same retrieval heads.** Stock at 4k reads the needle with the same 8 heads in every task
  (L9H14, L8H1, L13H12, L12H3, L4H1, L8H13, L12H6, L9H4). The extended models reuse them; none forms new ones.
- **Stock at 16k fails at finding, not answering.** Needle attention ~0 on every head, near-uniform attention.
- **LoRA QK restores exactly the late heads** (L12H11 0.04 → 0.77, L12H4 0.10 → 0.73 vs pos-only).
- **The passkey/RULER split comes from the filler.** Passkey filler is one sentence repeated thousands of times, a
  strong pull to keep copying; RULER's essay filler is not. Pos-only is ~100% on single_1/2 at 16k with the same
  head pattern as LoRA.
- **The learned positional parameters do not single out the late heads.** All heads end up less sharp than the YaRN
  start in both runs; pos-only's late heads are only slightly flatter than LoRA's (λ@16k 1.11 vs 1.15).
- **The late needle heads are needed, as a group.** Silencing all 21 needle-reading heads in layers 11–13 takes
  LoRA QK + pos from 100% to 0% passkey@16k (key-digit log-prob −0.5 → −12.8); silencing the 15 other heads in the
  same layers leaves it at 96%. Silencing only the 5 heads with the biggest pos-only deficit does nothing (98%):
  the other late heads compensate.
- **Pos-only's late-layer positions are part of the cause, not all of it.** Putting the YaRN start values back into
  layers 11–13 only lifts pos-only from 2% to 20% (key-digit log-prob −4.8 → −3.4, about 40% of the way to YaRN);
  doing the same in layers 0–2 makes it worse (−7.7). All layers back to YaRN gives 76%.
- **Conclusion: the failure is located in the late needle heads (layers 8–13), but the fix is not.** Both LoRA
  arms (QK and all-linear) restore those heads, yet LoRA on early layers 0–5 repairs passkey as well as LoRA on late
  layers, and no layer subset matches LoRA on all layers. Early-layer LoRA works *by* restoring the late heads
  (0.08 → 0.39), and passkey@16k tracks late-head needle attention across every model tested. Positions explain
  part of the late-head loss.

## Method

- One teacher-forced forward pass per prompt (prompt + gold answer). For the **answer rows** (last prompt token and
  every answer token but the last) we recompute each head's attention row from the same rotated, temperature-scaled
  queries and keys the kernel receives (the attention function is wrapped during the call; model code unchanged),
  and average over those rows:
  - **needle**: attention mass on the needle tokens (passkey: the key line; RULER: every occurrence of the gold value)
  - **entropy** of the row (nats; uniform ≈ 9.7 at 16k), **sink** (first 4 tokens), **local** (last 64 keys)
  - **argmax_needle**: share of rows whose most-attended key is a needle token
- Per sample also: greedy output (correct = gold string in the output), teacher-forced log-probability of the gold
  answer per token, and the rank/log-prob of its first **content** token. The answer usually starts with a bare
  space token (" 41615" → " ", "416", "15"), so the first token says nothing about the key; tables below use the
  key digits (total minus the space). Runs before 2026-12-11 stored only the first-token rank, which is that space.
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

| Model | Accuracy | Needle mass, 8 retrieval heads | p(key digits), median | Typical output |
|---|---|---|---|---|
| Stock | 0% | 0.00 | ~0 (log −23.1) | filler |
| YaRN (tuned) | 90% | 0.55 | 0.23 (log −1.45) | the key |
| Pos-only | **2%** | 0.41 | **0.008** (log −4.78) | "green. The sun is yellow…" |
| LoRA QK + pos | 100% | 0.71 | 0.61 (log −0.49) | the key |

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

## Causal tests (job 9211879)

Passkey at 16k, 50 prompts per variant.

| Variant | Model | Intervention | Expected if the late heads are the cause | Passkey@16k | log p(key digits), median |
|---|---|---|---|---|---|
| (none) | LoRA QK + pos | – | – | 100% | −0.49 |
| `lora_ko_late5` | LoRA QK + pos | silence L12H4, L12H11, L12H13, L11H5, L11H2 | passkey drops | 98% | −1.06 |
| `lora_ko_ctrl5` | LoRA QK + pos | silence 5 non-needle heads in L11–12 | ~100% | 98% | −1.32 |
| `lora_ko_late_all` | LoRA QK + pos | silence all 21 needle heads in L11–13 (mass > 0.25) | large drop | **0%** | **−12.75** |
| `lora_ko_ctrl_all` | LoRA QK + pos | silence the 15 non-needle heads in L11–13 (mass < 0.05) | high | 96% | −0.80 |
| (none) | Pos-only | – | – | 2% | −4.78 |
| `pos_reset_11_13` | Pos-only | positional params of layers 11–13 back to the YaRN start | passkey recovers | **20%** | **−3.35** |
| `pos_reset_0_2` | Pos-only | same for layers 0–2 (control) | stays low | 0% | −7.73 |
| `pos_reset_all` | Pos-only | all layers back to the YaRN start (= `yarn` mode) | ≈ YaRN (90%) | 76% | −1.63 |

- With the 21 late needle heads silenced, LoRA QK + pos still starts the answer with a space but then writes " 1. 2."
  instead of the key: the late heads carry the key's content.
- `lora_ko_late5` ≈ `lora_ko_ctrl5`: five heads are not enough to break it; the late layers have redundant needle heads.
- `pos_reset_all` is mathematically `yarn` mode (tested exactly in float32) but gives 76% vs 90% here: in bf16 the
  two code paths round differently (query-only scaling vs scaled cos/sin), and greedy outputs flip on some of the
  50 prompts. Treat ±15 pts between these two as noise.
- 50 prompts per variant: 2% → 20% is 1 → 10 correct, a real change but not a precise size.

Silencing a head zeroes its slice of the `o_proj` input (tested equal to zeroing those `o_proj` columns).

## Test split, six models (job 9212029)

RULER test split, 100 per task and length; passkey seed 7, 20 prompts per depth. Needle mass at 16k, passkey.

| Model | Passkey@16k | log p(key digits), median | 5 late heads | Layers 8–13 (mean) | Layers 0–7 (mean) | RULER@16k (6 tasks) |
|---|---|---|---|---|---|---|
| Stock | 0% | −23.0 | 0.00 | 0.002 | 0.003 | 0.00 |
| YaRN (tuned) | 83% | −1.48 | 0.48 | 0.176 | 0.055 | 0.25 |
| Pos-only | **4%** | −4.96 | **0.08** | **0.086** | 0.040 | 0.59 |
| LoRA QK + pos | 100% | −0.58 | 0.60 | 0.219 | 0.052 | 0.61 |
| LoRA all + pos | 100% | −0.54 | 0.60 | 0.222 | 0.053 | 0.62 |
| Full FT + pos (invalid, see caveat) | 100% | −0.41 | 0.58 | 0.213 | 0.054 | 0.61 |

Confirms the validation picture with 4× the data, and generalizes it: both LoRA arms fix passkey
the same way, by restoring needle attention in layers 8–13; layers 0–7 are the same in every trained model.

## LoRA on a subset of layers (jobs 9211993, 9211994, 9212028)

Same recipe as LoRA QK + pos (xpt3) except `lora.layers`. In-training validation passkey@16k (100 prompts, val seed),
which swings by tens of points between rounds, so only the rough level is meaningful.

| LoRA QK on layers | step 100 | 200 | 300 | 400 | 500 | val NLL@16k (step 500) |
|---|---|---|---|---|---|---|
| 11–13 | 23% | 15% | 0% | 28% | 22% | 2.671 |
| 8–13 | 38% | 93% | 39% | 40% | 64% | 2.669 |
| 0–5 (control) | 52% | 1% | 24% | 74% | 74% | 2.663 |
| all 16 (xpt3, selected) | – | – | – | – | 99.8% | – |
| none (pos-only, xpt3) | – | – | – | – | 6.2% | – |

- **The early-layer control is as good as the late-layer runs.** The failure shows up in the late heads, but it can be
  repaired from early layers too (they produce what the late heads attend to). The fix is not specific to layers 8–13.
- **No subset reaches full LoRA QK.** Adapting all 16 layers is needed for ~100%.

### Head diagnostic on the layer-subset runs (job 9217335, test split)

| LoRA QK on layers | Passkey@16k | log p(key digits), median | 5 late heads | Layers 8–13 (mean) | Layers 0–7 (mean) | RULER@16k |
|---|---|---|---|---|---|---|
| none (pos-only) | 4% | −4.96 | 0.08 | 0.086 | 0.040 | 0.59 |
| 11–13 | 23% | −3.51 | 0.16 | 0.109 | 0.042 | 0.59 |
| 8–13 | 62% | −2.00 | 0.41 | 0.147 | 0.045 | 0.61 |
| 0–5 | 71% | −1.52 | 0.39 | 0.163 | 0.053 | 0.60 |
| all 16 | 100% | −0.58 | 0.60 | 0.219 | 0.052 | 0.61 |

- **LoRA on layers 0–5 restores the late heads without touching them** (late-head needle mass 0.08 → 0.39). The
  early layers feed what the late heads attend to.
- **Across all five, passkey@16k follows late-layer needle attention** (same order on every column), whichever
  layers were adapted. Late-head needle attention is the readout of the fix, not its location.
- RULER@16k is flat (0.59–0.61): the difference is passkey-specific, as in the main comparison.

## Suggested follow-ups (not run)

1. Full test evaluation (PPL, passkey 500/length, RULER 12k) for the layer-subset runs, if they go in the main table.
2. The `xp_*` "+ YaRN" arms (weights not group-readable yet).
3. multikey_2/3: which distractor keys the needle heads attend to.
