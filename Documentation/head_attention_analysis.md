# Per-head attention: why pos-only fails passkey at 16k (2026-12-11, updated 2026-12-16)

**Models:** stock, tuned YaRN, and two selected `xpt3_*` runs from
`/projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE/outputs/sweeps/`: pos-only
(`rq4_pos_only_temp_head_yarn__lr3e-3`) and LoRA QK + pos (`rq4_lora_temp_head_yarn__lr3e-4`).

**Code:** `posext/eval/head_attention.py` (usage in docstring), plots `scripts/analysis/plot_head_attention.py`,
head lists `posext/eval/head_sets.py` (by rule, see Method). Jobs: `scripts/scc/head_attention.qsub`, `head_causal.qsub`.

**Runs** (results under `outputs/head_attention/`; team copy `/projectnb/cs599b1/projects/FrozenRoPE/nnandini/head_attention/`):

| what | jobs | results |
|---|---|---|
| first run | 9210877, 9211879 (causal) | `./` |
| test split + distractor/copy stats, early pos-only checkpoints, layer-0–5 LoRA | 9255457, 9255459 | `test2/` |
| paired causal: temperature vs frequencies, 3 pos-only seeds, matched random knock-outs | 9263504, 9263684–9263686 | `causal2/`, `causal2_pos_s1/`, `causal2_pos_s2/` |
| "+ YaRN" arms, digit-only passkey needle, all models | 9263687, 9263688, 9263690 | `test3/` |
| frequency reset on validation (PPL, passkey, RULER), 3 pos-only seeds | 9273180–9273187, 9273808 | `outputs/reset_val/` |

Sections before "Test-split rerun" use the whole key line as the needle; where the verdict disagrees, the verdict wins.

> **Full-FT caveat (2026-12-15):** `xpt3_fft_pos` (test-split table) is **invalid**: bf16 weights without fp32
> master weights, so most backbone weights never moved (see `depth_analysis.md` on feature/depth-evaluation-metrics).
> Its row is kept for the record only.

## Verdict

- **The frequencies of layers 8–13 break passkey in pos-only, not the temperature.** On all three pos-only seeds,
  putting the temperature (τ, γ) back to the tuned-YaRN start leaves passkey@16k at 0–1%; putting the frequencies
  (`a`) back gives 71–73%, and only the frequencies of layers 8–13 gives 92–96%. No smaller block is enough
  (layers 8–10: 39–56%, 11–13: 5–52%, 0–7: 13–45%, 14–15: 0–4%). The "temperature drift" explanation does not hold
  for passkey.
- **The harmful frequencies only appear when trained together with the temperature.** Trained alone (temperature
  frozen at tuned YaRN, `d1215_freq_only`, `d1216_freq_only_s{1,2}`), the frequencies keep passkey@16k at 80–96%
  (3 seeds, test); trained alone, the temperature gives 58% (`d1215_temp_only`, 1 seed); both together (AdaRoPE) 2%.
- **The reset holds on validation and costs almost nothing.** Resetting the frequencies of layers 8–13 raises val
  passkey from 67–69% to 96–98% on all three seeds, with val PPL +0.1 at every length and val RULER unchanged
  (65.3–66.2 vs 65.3–66.6). Resetting the frequencies of every layer is worse: passkey 82–83%, PPL@16k 13.55 → 16.8,
  RULER 66 → 35–37. The learned frequencies outside layers 8–13 carry the PPL/RULER gain over YaRN.
- **The frequencies drift per head, not in one direction.** Averaged over heads, every band stays within ±5% of
  its start; single heads move ~7% (fast bands) to ~15% (slow bands) either way, growing steadily with training and
  the same on every seed (per-head correlation 0.78). Layers 8–13 do not move more than the others.
- **No single band range explains it; the slow bands matter most.** Resetting only bands 32–63 of layers 8–13 gives
  47–86% passkey@16k (3 seeds), bands 20–31 1–21%, bands 0–19 0–9%, all bands 92–96%. The slow bands barely change
  their angle over 16k (0.14 rad), so "drift adds up with distance" does not explain it. Why these small changes
  break the late heads is open.
- **Pos-only loses passkey during training; it is not broken from the start.** The step-100 and step-200 pos-only
  checkpoints score 76% and 79% passkey@16k with late-head needle mass 0.50 (YaRN 0.49); the final run (step 500)
  scores 4% with 0.10. RULER single-needle stays at 93–97% throughout.
- **Pos-only finds the key early and keeps pointing at it; the late layers lose the weight on it.** On the key
  digits, the early retrieval head L4H1 puts 0.32–0.33 of its attention in every non-stock model, pos-only included
  (0.63–0.86 on the whole key line). The copy head L13H12 lands on the digit being written in 0.98–1.00 of answer rows
  for all three pos-only seeds (LoRA and FFT 0.99–1.00). What drops is the late heads' mass on the digits (late gap 5:
  0.04–0.10 vs 0.43–0.49 for every LoRA and FFT arm).
- **Every backbone method restores the same late heads.** LoRA QK + YaRN, LoRA all + YaRN (seeds 1, 2) and valid
  FFT + YaRN (3 seeds) score 96–99% passkey@16k with late-gap-5 digit mass 0.43–0.49, like LoRA QK + pos (100%, 0.49).
  Layers 0–7 are the same in every trained model.
- **Layers 11–13 are needed as a block; the needle heads are not singled out.** In LoRA QK + pos, silencing the 21
  late needle heads gives 0% (key-digit log-prob −0.56 → −12.7), but silencing 21 random non-needle heads with the
  same count per layer also gives 0–2% (−7.8 to −8.1, 3 draws). The needle heads hurt more; both break it.
  Silencing the 5 late-gap heads alone does nothing (98%).
- **LoRA/FFT + YaRN make the late heads slightly more selective on multikey.** Selectivity (gold / (gold +
  distractor) mass, late gap 5) on multikey_1@16k: "+ YaRN" arms 0.53–0.56 (accuracy 68–74%) vs pos-only 0.46 (65%),
  LoRA + pos 0.49–0.50 (66–67%), YaRN 0.46 (31%). A small gain. multikey_2/3 fail for every model (≤ 37%),
  distractors take most of the mass.
- **Every model uses the same retrieval heads.** Stock at 4k reads the needle with the same 8 heads in every task
  (L9H14, L8H1, L13H12, L4H1, L12H3, L9H4, L12H6, L8H13; `head_sets.py` `retrieval_top8`). No extended model forms new ones.
- **Stock at 16k fails at finding, not answering.** Needle attention ~0 on every head, near-uniform attention.
- **Passkey breaks, RULER single-needle does not.** Pos-only is 96% on the three single-needle tasks at 16k with the
  same head pattern as LoRA, but 0–6% on passkey. One candidate is the filler (passkey repeats one sentence thousands
  of times, a pull to keep copying; RULER's essay filler does not); this is **not tested**.
- **Conclusion.** Training pos-only on PG-19 moves the frequencies of layers 8–13 away from what the late heads need
  to keep weight on the key; the early heads still find it. Restoring those frequencies (or stopping at step 100–200)
  recovers passkey, at no cost in val PPL or RULER; which property of the changed frequencies matters is open; LoRA and FFT avoid the loss through the weights, and LoRA on layers 0–5 alone also restores the
  late heads (0.08 → 0.39). Passkey@16k roughly tracks late-head needle attention across the models tested.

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
- **Head lists** (`python -m posext.eval.head_sets sets`, from the validation files above):
  - `retrieval_top8`: top 8 needle mass in stock at 4k; each file averaged over its tasks, then passkey and RULER
    averaged with equal weight. Same 8 heads as the list used since 2026-12-10.
  - `late_needle`: needle mass > 0.25 in layers 11–13 of LoRA QK + pos, passkey@16k. Same 21 heads as `LATE_ALL` in
    job 9211879.
  - `late_gap5`: top 5 in layers 11–13 by min over (LoRA QK + pos, YaRN) minus pos-only needle mass, passkey@16k:
    L12H4, L12H11, L12H13, L11H2, L13H4. Replaces the hand-picked "5 late heads" (L11H5 instead of L13H4) used in
    the tables before the test-split rerun; tables from that rerun on use `late_gap5`.
- **Added 2026-12-15** (test-split rerun): **distractor** = mass on the values of the other needle lines (RULER
  multikey; matched with `NEEDLE_RE`), **copy** = share of content answer rows whose most-attended key is a needle
  token equal to the token the row predicts (Wu et al. 2024 retrieval score, teacher forced; insensitive to the
  needle definition, since only the digit token itself can match), **selectivity** = needle / (needle + distractor).
  In these runs the passkey needle is still the whole key line; from 2026-12-16 it is the key digits only
  (`needle_line` keeps the line), with optional per-answer-row stats (`--row-stats`).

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

multikey_2/3 fail for every model: needle mass on the best head drops to 0.26–0.61. The distractor measurement in
the test-split rerun (below) confirms that the remaining mass goes to the distractor values.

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
- **Across all five, passkey@16k roughly tracks late-layer needle attention**, whichever layers were adapted (not
  exactly: layers 8–13 have more late-head mass than 0–5, 0.41 vs 0.39, but lower passkey, 62% vs 71%). Late-head needle attention is the readout of the fix, not its location.
- RULER@16k is flat (0.59–0.61): the difference is passkey-specific, as in the main comparison.

## Test-split rerun: early checkpoints, distractors, copy (jobs 9255457, 9255459)

Same settings as job 9212029 (RULER test, 100 per task and length; passkey seed 7, 20 per depth). New: the two
pos-only snapshots (`.../rq4_pos_only_temp_head_yarn__lr3e-3/snapshots/step_100`, `.../__lr1e-3/snapshots/step_200`),
LoRA on layers 0–5, and the distractor / copy stats. "Late gap 5" = `late_gap5`.

### Passkey at 16k

| Model | Passkey@16k | log p(key digits), median | Late gap 5, needle | Late gap 5, argmax on needle | Layers 8–13 | Layers 0–7 | Copy, L13H12 |
|---|---|---|---|---|---|---|---|
| Stock | 0% | −23.03 | 0.00 | 0.00 | 0.002 | 0.003 | 0.00 |
| YaRN (tuned) | 83% | −1.48 | 0.49 | 0.53 | 0.176 | 0.055 | 0.94 |
| Pos-only, step 100 (lr 3e-3) | 76% | −0.46 | 0.50 | 0.68 | 0.169 | 0.050 | 0.93 |
| Pos-only, step 200 (lr 1e-3) | 79% | −0.42 | 0.50 | 0.68 | 0.184 | 0.054 | 0.95 |
| **Pos-only, final (step 500)** | **4%** | **−4.96** | **0.10** | **0.33** | **0.086** | 0.040 | **0.97** |
| LoRA QK + pos | 100% | −0.58 | 0.64 | 0.78 | 0.219 | 0.052 | 0.99 |
| LoRA all + pos | 100% | −0.54 | 0.63 | 0.80 | 0.222 | 0.053 | 0.99 |
| LoRA QK on layers 0–5 + pos | 71% | −1.52 | 0.42 | 0.73 | 0.163 | 0.053 | 0.99 |

- The early checkpoints have YaRN-level late-head attention and passkey; the final run has lost both. Training
  moves the positional parameters away from what the late heads need (which parameters: job 9263504, running).
- In the final run the best copy head still lands on the right digit (0.97), but the late heads' mass on the key
  falls to 0.10 and their argmax lands on it in only 33% of rows (LoRA QK 78%).
- Stock, YaRN, pos-only final and LoRA QK + pos reproduce job 9212029 exactly (same prompts and code path).

### RULER at 16k

| Model | single (3 tasks) | multikey_1 | multikey_1 selectivity | multikey_2 | multikey_2 selectivity | multikey_3 | multikey_3 selectivity | 6-task avg |
|---|---|---|---|---|---|---|---|---|
| Stock | 0.00 | 0.00 | – | 0.00 | – | 0.00 | – | 0.00 |
| YaRN (tuned) | 0.39 | 0.31 | 0.46 | 0.01 | 0.02 | 0.00 | 0.07 | 0.25 |
| Pos-only, step 100 | 0.97 | 0.59 | 0.48 | 0.02 | 0.07 | 0.00 | 0.12 | 0.59 |
| Pos-only, step 200 | 0.93 | 0.58 | 0.51 | 0.01 | 0.05 | 0.00 | 0.10 | 0.56 |
| Pos-only, final | 0.96 | 0.65 | 0.46 | 0.01 | 0.02 | 0.00 | 0.06 | 0.59 |
| LoRA QK + pos | 0.99 | 0.66 | 0.49 | 0.02 | 0.06 | 0.00 | 0.15 | 0.61 |
| LoRA all + pos | 0.99 | 0.67 | 0.50 | 0.06 | 0.09 | 0.00 | 0.16 | 0.62 |
| LoRA QK on layers 0–5 + pos | 0.98 | 0.67 | 0.46 | 0.01 | 0.04 | 0.00 | 0.09 | 0.61 |

Selectivity = late gap 5 needle / (needle + distractor). Stock's multikey_1 entry (0.28) is omitted: both masses
are ~0.001.

- **multikey_1**: gold and distractor mass are about equal in every trained model (0.15–0.18 each), and selectivity
  is 0.46–0.51 with or without LoRA. The prediction "LoRA Q/K raises selectivity" is not supported by the "+ pos"
  LoRA arms; the "+ YaRN" arms (`d1214_lora_qk_yarn`) are not measured yet.
- **multikey_2/3**: distractors take 84–98% of the late heads' needle-plus-distractor mass; every model fails.
  These are raw mass ratios: multikey_2 has ~900 distractor values and multikey_3 ~260, against one gold value.
- The selectivity at the first content token's logit (gold − best distractor) is not computed yet.

## Temperature vs frequencies (jobs 9263504, 9263684, 9263685, 9263686)

Pos-only (tuned-YaRN init, lr 3e-3): seed 0 = `xpt3_pos_only/.../__lr3e-3`, seeds 1, 2 = `d1214_pos_only_s{1,2}`.
Chosen positional parameters reset to their initial values (`--reset-pos-params`), other parameters as trained.
Passkey@16k, the same 100 prompts for every variant (`--paired-seeds`, 20 per depth). Accuracy / median key-digit
log-prob.

| Reset to the tuned-YaRN start | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| nothing | 6% / −5.20 | 0% / −4.35 | 0% / −6.25 |
| temperature (τ, γ), all layers | 1% / −5.90 | 0% / −3.90 | 0% / −10.29 |
| temperature, layers 8–13 | 0% / −5.96 | 0% / −4.65 | 0% / −7.02 |
| **frequencies (`a`), all layers** | **73% / −1.83** | **71% / −1.77** | **73% / −1.64** |
| **frequencies, layers 8–13** | **96% / −1.49** | **96% / −1.15** | **92% / −1.69** |
| frequencies, layers 0–7 | 45% / −2.61 | 13% / −2.67 | 22% / −2.41 |
| frequencies, layers 8–10 | 50% / −2.91 | 56% / −2.05 | 39% / −2.30 |
| frequencies, layers 11–13 | 19% / −4.06 | 52% / −2.33 | 5% / −5.20 |
| frequencies, layers 14–15 | 4% / −5.61 | 4% / −3.90 | 0% / −6.23 |
| both, all layers (= tuned YaRN in fp32) | 77% / −1.56 | 77% / −1.56 | 77% / −1.56 |

- "Both" is identical across seeds: every seed starts from the same parameters. Tuned YaRN itself gives 78% on these
  prompts (`test3/yarn_tuned_passkey.json`).
- Resetting the frequencies of layers 8–13 beats resetting everything (92–96% vs 77%): the learned temperatures and
  the other layers' frequencies help once layers 8–13 are back.
- Resetting a block also changes what the later layers receive, so a block's effect is not its share of the damage.

## Frequency reset on validation (jobs 9273180–9273187, 9273808)

Same three pos-only seeds. Frequencies (`a`) reset to the tuned-YaRN start at eval time (`--reset-pos-params a
--reset-pos-layers ...`, any eval), nothing retrained. Validation split, the pipeline's settings: PG-19 val PPL
(50 sequences), val passkey (seed 0, 100 per cell, 1,500 prompts, 4k–16k), val RULER (8 NIAH tasks × 3 lengths,
100 each). Seed 0 "as trained" numbers are the run's stored `val_*.json`. Script: `scripts/scc/reset_val.qsub`.

| Seed | Variant | PPL 4k / 8k / 16k | Passkey | RULER avg | RULER 4k / 8k / 16k |
|---|---|---|---|---|---|
| 0 | as trained | 15.74 / 13.97 / 13.55 | 68.7% | 66.6 | 77.2 / 67.4 / 55.2 |
| 0 | **reset layers 8–13** | 15.84 / 14.07 / 13.65 | **97.6%** | 65.5 | 75.4 / 65.6 / 55.3 |
| 0 | reset all layers | 17.25 / 16.53 / 16.84 | 82.3% | 35.3 | 54.0 / 29.2 / 22.8 |
| 1 | as trained | 15.72 / 13.96 / 13.55 | 66.9% | 66.4 | 74.5 / 68.6 / 55.9 |
| 1 | **reset layers 8–13** | 15.83 / 14.07 / 13.65 | **97.9%** | 66.2 | 76.4 / 66.6 / 55.6 |
| 1 | reset all layers | 17.25 / 16.52 / 16.81 | 82.3% | 36.0 | 56.5 / 29.5 / 22.0 |
| 2 | as trained | 15.73 / 13.97 / 13.55 | 66.9% | 65.3 | 73.9 / 66.6 / 55.4 |
| 2 | **reset layers 8–13** | 15.82 / 14.06 / 13.64 | **96.3%** | 65.3 | 74.4 / 65.9 / 55.7 |
| 2 | reset all layers | 17.21 / 16.46 / 16.75 | 82.7% | 36.6 | 56.1 / 29.4 / 24.2 |

- The layer range was chosen on test prompts; on validation it gives the same gain, so it is not a test-set fit.
- Passkey here averages 4k–16k; the paired 16k-only numbers above (92–96%) are on test.
- Resetting all layers loses most of what pos-only gained over YaRN on PPL and RULER. Layers 8–13 are the only place
  where the learned frequencies cost more than they give.

## How the learned frequencies move

`a` ([16 layers × 16 heads × 64 bands]) minus its tuned-YaRN start, for the three seeds at steps 100, 200 and 500
(final), read from `positional.safetensors` and `snapshots/`. Angle change at distance n = |n · θ_yarn · (e^Δa − 1)|,
averaged over heads.

| | Step 100 | Step 200 | Step 500 |
|---|---|---|---|
| mean \|Δa\|, slow bands (32–63), layers 8–13 | 0.05 | 0.075 | 0.14 |
| angle change at 16k, bands 20–31 (YaRN wavelength 0.6k–14k), layers 8–13 | 1.8 rad | 2.5 rad | 4.0–4.2 rad |
| angle change at 16k, bands 32–63, layers 8–13 | 0.05 rad | 0.08 rad | 0.13–0.14 rad |
| passkey@16k (test, seed 0) | 76% | 79% | 4% |

(Ranges cover the three seeds; single values agree across seeds to the shown digit.)

- **No common direction.** The head-averaged change per band is within ±0.05 (a factor 0.95–1.06) on every seed:
  heads scatter both ways around the start.
- **Not noise.** The per-head changes in layers 8–13 correlate 0.78 between every pair of seeds: training pushes each
  head the same way each time.
- **Layers 8–13 are not special in how much they move.** Every layer group drifts about as much (slow bands
  0.13–0.16 at step 500). Layers 8–13 matter because the late heads that hold the key are there.
- **The angle change at 16k does not predict which bands matter.** The middle bands turn most (~4 rad at step 500),
  but resetting them alone gives 1–21%; the slow bands turn 0.14 rad and give 47–86% (band reset below, jobs
  9275073, 9275076, 9275077). The growing angle change does track the passkey drop over training (76–79% at steps
  100/200, 4% at 500), but that is a correlation, not the mechanism.
- **Candidate reason for the drift (not tested):** next-token loss on PG-19 is dominated by nearby tokens, so it
  barely constrains what the late heads need for long-range retrieval. Consistent with the reset costing only +0.1 PPL.

### Band reset (jobs 9275073, 9275076, 9275077)

Frequencies `a` of layers 8–13 reset to the tuned-YaRN start on the chosen bands only (`--reset-pos-bands`),
everything else as trained. Passkey@16k, the paired test prompts of "Temperature vs frequencies".

| Bands reset in layers 8–13 | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| all (0–63) | 96% | 96% | 92% |
| 0–19 (fast) | 9% | 0% | 1% |
| 20–31 (middle) | 21% | 19% | 1% |
| 32–63 (slow) | 47% | 86% | 64% |

## Knock-outs vs matched random heads (job 9263504)

LoRA QK + pos, passkey@16k, the same 100 prompts as above. Random draws: `--knockout-random-like` with the 21
`late_needle` heads (8 in layer 11, 8 in layer 12, 5 in layer 13), never a needle head. Layers 11 and 12 have only 8
other heads each, so every draw takes all of them; draws differ only in layer 13.

| Heads silenced | Passkey@16k | log p(key digits), median |
|---|---|---|
| none | 100% | −0.56 |
| 21 `late_needle` heads | 0% | −12.72 |
| 21 matched random heads, draw 0 / 1 / 2 | 2% / 1% / 0% | −7.75 / −8.07 / −8.10 |
| 5 `late_gap5` heads | 98% | −1.11 |

The 15-head control of job 9211879 (96%) silenced only heads with needle mass < 0.05; the matched control includes
heads with mass 0.05–0.25 and silences 6 more. Conclusion: the block is needed, the needle heads matter most.

## "+ YaRN" arms and digit needle (jobs 9263687, 9263688, 9263690)

Francesco's d1214 runs (`/projectnb/cs599b1/projects/FrozenRoPE/fdzeolla/FrozenRoPE/outputs/sweeps/`): LoRA QK +
YaRN and LoRA all + YaRN seeds 1, 2 (seed 0, `xp_*`, not readable), FFT + YaRN (selected lr 1e-5, fp32 master
weights) seeds 0–2. Passkey with the digit needle and paired prompts (seed 7, 20 per depth); RULER test, 100 per task.

### Passkey at 16k

| Model | Passkey@16k | log p(key digits), median | Late gap 5, digits | Late gap 5, line | Layers 8–13 | L4H1, digits / line | Copy, L13H12 |
|---|---|---|---|---|---|---|---|
| Stock | 0% | −23.77 | 0.00 | 0.00 | 0.001 | 0.00 / 0.00 | 0.00 |
| YaRN (tuned) | 78% | −1.54 | 0.34 | 0.48 | 0.113 | 0.33 / 0.77 | 0.92 |
| Pos-only, seed 0 / 1 / 2 | 6% / 0% / 0% | −5.20 / −4.35 / −6.23 | 0.06 / 0.10 / 0.04 | 0.10 / 0.18 / 0.08 | 0.045–0.063 | 0.32 / 0.63–0.70 | 0.98–1.00 |
| LoRA QK + pos | 100% | −0.56 | 0.49 | 0.64 | 0.137 | 0.33 / 0.77 | 0.99 |
| LoRA QK + YaRN, s1 / s2 | 99% / 99% | −0.39 / −0.39 | 0.49 / 0.48 | 0.64 / 0.63 | 0.157–0.159 | 0.33 / 0.80–0.81 | 1.00 |
| LoRA all + YaRN, s1 / s2 | 98% / 99% | −0.51 / −0.47 | 0.43 / 0.49 | 0.58 / 0.63 | 0.158–0.164 | 0.33 / 0.80–0.82 | 1.00 |
| FFT + YaRN, s0 / s1 / s2 | 99% / 99% / 96% | −0.51 / −0.38 / −0.81 | 0.47 / 0.46 / 0.44 | 0.58–0.61 | 0.159 | 0.33 / 0.85–0.86 | 0.99–1.00 |

These prompts differ from the earlier passkey tables (paired seeds), so YaRN reads 78% here vs 83% there.

### RULER at 16k

| Model | single (3 tasks) | multikey_1 | selectivity | multikey_2 | selectivity | multikey_3 | selectivity | 6-task avg |
|---|---|---|---|---|---|---|---|---|
| LoRA QK + YaRN, s1 | 0.97 | 0.73 | 0.56 | 0.07 | 0.12 | 0.02 | 0.23 | 0.62 |
| LoRA QK + YaRN, s2 | 0.96 | 0.71 | 0.55 | 0.19 | 0.14 | 0.02 | 0.23 | 0.63 |
| LoRA all + YaRN, s1 | 0.97 | 0.73 | 0.54 | 0.11 | 0.10 | 0.00 | 0.20 | 0.63 |
| LoRA all + YaRN, s2 | 0.99 | 0.72 | 0.53 | 0.37 | 0.14 | 0.01 | 0.24 | 0.68 |
| FFT + YaRN, s0 | 0.97 | 0.74 | 0.54 | 0.03 | 0.10 | 0.00 | 0.21 | 0.61 |
| FFT + YaRN, s1 | 0.97 | 0.72 | 0.55 | 0.14 | 0.14 | 0.00 | 0.25 | 0.63 |
| FFT + YaRN, s2 | 0.96 | 0.68 | 0.53 | 0.04 | 0.10 | 0.00 | 0.24 | 0.60 |

Compare with the test-split rerun table above (same RULER prompts and code): pos-only multikey_1 0.65, selectivity 0.46.

## Suggested follow-ups

Done since the last version:

- **Band reset (was item 2), jobs 9275073, 9275076, 9275077.** Resetting only bands 20–31 of layers 8–13 does
  **not** recover passkey@16k: 1–21% (3 seeds) vs 92–96% for all bands. Slow bands 32–63 give the most (47–86%),
  fast bands 0–19 0–9%. No band group is enough alone (table in "Band reset"). The angle-at-16k argument in "How the learned
  frequencies move" therefore does not explain which bands matter.
- **Multikey margin (was item 4), job 9274817.** Median log p(gold) − log p(best distractor) at the first answer token
  where they differ, @16k, test, 100 per task:

  | Model | multikey_1 margin (acc) | multikey_2 margin (acc) | multikey_3 margin (acc) |
  |---|---|---|---|
  | tuned YaRN | −0.06 (31%) | −3.28 (1%) | −4.30 (0%) |
  | pos-only | +0.94 (65%) | −2.23 (1%) | −4.39 (0%) |
  | LoRA QK + pos | +1.58 (65%) | −2.56 (2%) | −4.67 (0%) |
  | LoRA QK + YaRN (seed 1) | +2.52 (74%) | −2.08 (7%) | −4.15 (2%) |

  On multikey_1 every extended model prefers the gold value, LoRA QK + YaRN most. On multikey_2/3 every model
  prefers a distractor by a wide margin.

Not run:

1. Retrain pos-only with the frequencies of layers 8–13 frozen at the YaRN start (temperatures and other layers
   learned): does it keep passkey@16k and RULER? Compare with Francesco's temperature-only / frequency-only runs.
2. Why the frequencies of layers 8–13 break the late heads, now that the band split rules out a single band range:
   e.g. per-head reset (which heads), or the change in each late head's query–key score on the needle vs the band.
3. Report "pos-only, frequencies of layers 8–13 reset" as a post-hoc variant next to the AdaRoPE numbers (test split).
4. The filler explanation for passkey vs RULER single-needle (e.g. passkey with essay filler).
5. Seed 0 of the "+ YaRN" LoRA arms (`xp_*`, not readable).
