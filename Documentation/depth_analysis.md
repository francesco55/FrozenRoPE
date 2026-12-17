# Accuracy by needle depth (RULER + passkey)

> **Single seed (2026-12-16):** every number and figure in this file is from one training seed (seed 0). For the report, use the
> averages over three seeds of training instead:
> - multikey_1 by depth: `report/final/figures/fig_depth_multikey1.pdf` (script: `report/final/figures/make_figs.py`)
> - passkey by depth: `report/final/tables/passkey_depth.tex`
> - copied needles per seed (multikey_2 @16k): comments in `report/final/sections/results/failure_modes.tex`
> - raw files per seed, with the valid full FT and DaRoPE runs: `outputs/depth_analysis/{d1214,d1215}/ruler/` (seed 0 of the other arms: `xp/`, `xpt3/`)

> **Full-FT caveat (2026-12-14):** the full-FT runs here (`xp_fft_*`, `xpt3_fft_*`) trained bf16 weights without fp32 master weights and are **invalid** (most weights never moved; CLAUDE.md step 9). Ignore the full-FT conclusions below; the valid rerun is `d1214_fft_yarn` (see the note above).

Test-split results for all arms, from `outputs/depth_analysis/{xp,xpt3}/` (`test_ruler_depth_*.json`, `post_*.json`,
`passkey_depth_*.json`). Figures from `outputs/depth_analysis/csv/make_figs.py`, tables from `make_md.py`, both reading the CSVs written by
`export.py`, so regenerate rather than edit by hand.

**Models.** *+ pos*: learned positional parameters (tuned-YaRN init, `xpt3_*`) trained with the adapter/backbone.
*+ YaRN*: tuned YaRN kept fixed (`xp_*_yarn`). *Pos-only*: positional parameters only. *Default init*: the superseded
`xp_*_pos` arms.

**Depth** is the gold needle's position in tokens within the context, in tenths (column `0%` = first tenth, `90%` = last).
Six single-answer NIAH tasks x 500 prompts per length, so ~300 prompts per pooled cell (about ±5 pts) and ~50 per
task cell (about ±14 pts). The `mean` column is the unweighted mean of the ten bins (within ~1 pt of the reported overall accuracy). Passkey cells are 100 prompts (±10 pts at worst).

## Summary (16k)

1. **Every model's pooled RULER curve dips at the 10% bin, and the dip is not a depth effect.** All arms share the same
   test prompts, and that bin holds more multikey_2/3 needles, which every model fails at 16k. With the six tasks
   weighted equally, trained arms are flat by depth, with a slight rise in the last 20%.
2. **The depth signal at 16k is almost all in multikey_1.** single_1/2 are at ceiling and multikey_2/3 at floor for every
   trained arm.
3. **YaRN (tuned) is the only model that loses the middle of the context**: strong in the first 20%, then collapses.
4. **Failure kind differs more than failure depth.** *+ pos* arms give no value more often than their *+ YaRN* twins;
   *+ YaRN* arms more often copy a wrong needle.
5. **Wrong-needle copies show primacy in the *+ pos* arms**: 36–55% come from the first tenth vs ~11% chance.
   *+ YaRN* arms are milder (16–26%), and YaRN (tuned) and Full FT + YaRN over-copy the last tenth instead (42%, 32%).
6. **Passkey no longer separates the adapter/FT arms** (≈100% everywhere). Pos-only scores 0% at 16k at every depth by
   continuing the filler text, while scoring ≈100% on RULER single_1/2 at 16k: a generation failure, not a depth effect.

## 1. Compare models: RULER accuracy by depth

![RULER 16k heatmaps](figures/depth/fig1_ruler16k_heatmap.png)

![RULER 16k curves](figures/depth/fig2_ruler16k_curves.png)

The pooled dip at 10% comes from the task mix, not from depth: that bin holds more multikey_2/3 needles, which every model
fails.

![Task-mix artifact](figures/depth/fig3_task_mix.png)

**multikey_1** carries the depth signal. At 4k and 8k every model is U-shaped (strong at both ends, weak mid-context), a
base-model trait. At 16k the earliest end weakens and only the latest end stays strong (89–96% for trained models);
pos-only is weakest early (36–42% in the earliest 20%).

![multikey_1 heatmap](figures/depth/fig9_multikey1_heatmap.png)

<details><summary>Tables: task-balanced and pooled at 16k, task mix, multikey_1</summary>

**Each task weighted equally (mean of the six per-task accuracies in each bin)**

| model | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock RoPE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PI | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| YaRN (tuned) | 25 | 48 | 50 | 31 | 22 | 15 | 13 | 13 | 16 | 19 | 28 |
| Pos-only | 59 | 56 | 56 | 60 | 60 | 55 | 58 | 60 | 62 | 63 | 64 |
| LoRA QK + pos | 62 | 62 | 60 | 60 | 61 | 59 | 59 | 62 | 62 | 64 | 67 |
| LoRA all + pos | 63 | 64 | 63 | 63 | 61 | 57 | 62 | 61 | 64 | 66 | 70 |
| Full FT + pos | 62 | 62 | 59 | 62 | 60 | 57 | 59 | 61 | 63 | 65 | 68 |
| LoRA QK + YaRN | 63 | 65 | 63 | 62 | 64 | 61 | 62 | 60 | 59 | 62 | 68 |
| LoRA all + YaRN | 66 | 67 | 63 | 65 | 66 | 64 | 64 | 65 | 66 | 68 | 73 |
| Full FT + YaRN | 60 | 62 | 61 | 62 | 61 | 57 | 59 | 58 | 59 | 60 | 63 |

**Pooled**

| model | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock RoPE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PI | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| YaRN (tuned) | 25 | 49 | 44 | 32 | 23 | 16 | 13 | 11 | 16 | 20 | 25 |
| Pos-only | 59 | 59 | 48 | 62 | 57 | 61 | 60 | 55 | 61 | 62 | 63 |
| LoRA QK + pos | 61 | 66 | 52 | 62 | 58 | 65 | 62 | 57 | 61 | 62 | 66 |
| LoRA all + pos | 63 | 68 | 54 | 65 | 59 | 64 | 64 | 56 | 63 | 65 | 69 |
| Full FT + pos | 61 | 66 | 51 | 65 | 58 | 63 | 62 | 56 | 63 | 64 | 67 |
| LoRA QK + YaRN | 62 | 68 | 55 | 65 | 62 | 65 | 65 | 55 | 58 | 60 | 67 |
| LoRA all + YaRN | 66 | 69 | 55 | 68 | 63 | 69 | 66 | 61 | 65 | 67 | 72 |
| Full FT + YaRN | 60 | 66 | 53 | 65 | 59 | 62 | 62 | 54 | 59 | 59 | 61 |

**Task mix**

| | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| multikey_2/3 share of needles | 29 | 43 | 30 | 36 | 27 | 31 | 39 | 32 | 35 | 35 |

**multikey_1 only (the task that carries the depth signal)**

| model | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YaRN (tuned) | 30 | 50 | 48 | 62 | 22 | 20 | 6 | 7 | 11 | 19 | 53 |
| Pos-only | 63 | 42 | 36 | 65 | 65 | 57 | 57 | 65 | 71 | 83 | 89 |
| LoRA QK + pos | 67 | 60 | 58 | 63 | 63 | 61 | 55 | 72 | 71 | 79 | 91 |
| LoRA all + pos | 73 | 71 | 76 | 79 | 61 | 50 | 66 | 67 | 74 | 87 | 96 |
| Full FT + pos | 70 | 60 | 58 | 76 | 67 | 59 | 60 | 67 | 77 | 87 | 91 |
| LoRA QK + YaRN | 73 | 71 | 70 | 83 | 69 | 64 | 74 | 60 | 62 | 81 | 96 |
| LoRA all + YaRN | 72 | 71 | 70 | 86 | 65 | 59 | 64 | 63 | 69 | 81 | 93 |
| Full FT + YaRN | 72 | 69 | 64 | 84 | 67 | 61 | 74 | 65 | 69 | 74 | 91 |

</details>

<details><summary>Tables: each task weighted equally at 8k and 4k; default-init runs at 16k</summary>

**8k**

| model | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock RoPE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PI | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| YaRN (tuned) | 37 | 62 | 51 | 53 | 50 | 36 | 30 | 22 | 16 | 19 | 29 |
| Pos-only | 64 | 72 | 64 | 63 | 62 | 61 | 64 | 62 | 63 | 61 | 72 |
| LoRA QK + pos | 68 | 79 | 65 | 66 | 61 | 65 | 67 | 63 | 68 | 71 | 78 |
| LoRA all + pos | 70 | 79 | 69 | 68 | 64 | 66 | 67 | 67 | 69 | 72 | 79 |
| Full FT + pos | 68 | 80 | 69 | 69 | 61 | 62 | 68 | 66 | 66 | 65 | 76 |
| LoRA QK + YaRN | 67 | 80 | 62 | 64 | 64 | 61 | 63 | 65 | 66 | 68 | 77 |
| LoRA all + YaRN | 70 | 82 | 66 | 66 | 65 | 61 | 67 | 66 | 68 | 73 | 82 |
| Full FT + YaRN | 63 | 74 | 60 | 64 | 62 | 58 | 62 | 58 | 59 | 65 | 71 |

**4k**

| model | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock RoPE | 72 | 76 | 67 | 62 | 64 | 65 | 70 | 73 | 79 | 79 | 84 |
| PI | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| YaRN (tuned) | 45 | 52 | 37 | 45 | 47 | 45 | 42 | 42 | 45 | 44 | 47 |
| Pos-only | 72 | 84 | 74 | 72 | 70 | 64 | 64 | 68 | 69 | 73 | 79 |
| LoRA QK + pos | 75 | 86 | 76 | 70 | 70 | 71 | 68 | 72 | 74 | 76 | 87 |
| LoRA all + pos | 76 | 84 | 77 | 75 | 72 | 70 | 70 | 74 | 74 | 80 | 84 |
| Full FT + pos | 76 | 88 | 81 | 75 | 74 | 71 | 67 | 71 | 72 | 78 | 84 |
| LoRA QK + YaRN | 73 | 84 | 77 | 69 | 66 | 65 | 67 | 64 | 73 | 82 | 86 |
| LoRA all + YaRN | 78 | 85 | 79 | 75 | 73 | 71 | 71 | 76 | 78 | 83 | 88 |
| Full FT + YaRN | 72 | 78 | 75 | 70 | 66 | 64 | 66 | 70 | 72 | 77 | 84 |

**Default-init runs, 16k**

| model | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pos-only (default init) | 42 | 29 | 26 | 25 | 36 | 40 | 50 | 55 | 58 | 56 | 46 |
| LoRA QK + pos (default init) | 58 | 58 | 57 | 59 | 57 | 59 | 54 | 55 | 54 | 64 | 61 |
| LoRA all + pos (default init) | 60 | 63 | 58 | 59 | 57 | 60 | 54 | 58 | 60 | 64 | 68 |
| Full FT + pos (default init) | 59 | 58 | 52 | 57 | 56 | 61 | 60 | 56 | 61 | 65 | 65 |

</details>

## 2. One model: accuracy by task and depth (16k)

single_1/2 sit at ceiling and multikey_2/3 at floor for every trained arm; multikey_1 rises toward the end of the context.
YaRN (tuned) loses the middle on every single-needle task.

![Per-task heatmaps](figures/depth/fig4_per_task.png)

<details><summary>Tables: per task, every trained arm</summary>

**YaRN (tuned)**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 51 | 100 | 96 | 51 | 55 | 27 | 29 | 21 | 47 | 47 | 35 |
| single_2 | 59 | 95 | 100 | 70 | 55 | 44 | 39 | 46 | 37 | 40 | 61 |
| single_3 | 12 | 36 | 58 | 4 | 0 | 0 | 2 | 2 | 0 | 6 | 16 |
| multikey_1 | 30 | 50 | 48 | 62 | 22 | 20 | 6 | 7 | 11 | 19 | 53 |
| multikey_2 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| multikey_3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Pos-only**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 100 | 100 | 100 | 100 | 96 | 100 | 100 | 100 | 100 | 100 | 100 |
| single_2 | 99 | 95 | 100 | 100 | 100 | 100 | 96 | 100 | 100 | 100 | 100 |
| single_3 | 93 | 92 | 97 | 94 | 100 | 75 | 93 | 93 | 100 | 94 | 95 |
| multikey_1 | 63 | 42 | 36 | 65 | 65 | 57 | 57 | 65 | 71 | 83 | 89 |
| multikey_2 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| multikey_3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**LoRA QK + pos**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 99 | 100 | 100 | 100 | 100 | 98 | 100 | 98 | 100 | 100 | 96 |
| single_2 | 100 | 100 | 100 | 100 | 100 | 97 | 100 | 100 | 100 | 100 | 100 |
| single_3 | 98 | 98 | 100 | 94 | 100 | 90 | 100 | 100 | 100 | 100 | 98 |
| multikey_1 | 67 | 60 | 58 | 63 | 63 | 61 | 55 | 72 | 71 | 79 | 91 |
| multikey_2 | 4 | 16 | 0 | 0 | 2 | 8 | 0 | 2 | 0 | 2 | 12 |
| multikey_3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4 |

**LoRA all + pos**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| single_2 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| single_3 | 99 | 98 | 100 | 96 | 100 | 93 | 100 | 100 | 100 | 100 | 100 |
| multikey_1 | 73 | 71 | 76 | 79 | 61 | 50 | 66 | 67 | 74 | 87 | 96 |
| multikey_2 | 7 | 16 | 2 | 2 | 7 | 0 | 4 | 0 | 8 | 12 | 22 |
| multikey_3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |

**Full FT + pos**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 100 | 100 | 100 | 100 |
| single_2 | 100 | 100 | 100 | 100 | 98 | 100 | 100 | 100 | 100 | 100 | 100 |
| single_3 | 97 | 98 | 97 | 99 | 97 | 85 | 98 | 100 | 100 | 100 | 100 |
| multikey_1 | 70 | 60 | 58 | 76 | 67 | 59 | 60 | 67 | 77 | 87 | 91 |
| multikey_2 | 3 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 14 |
| multikey_3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |

**LoRA QK + YaRN**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 97 | 100 | 100 | 100 | 100 | 100 | 95 | 94 | 96 | 91 | 98 |
| single_2 | 99 | 100 | 100 | 100 | 98 | 100 | 96 | 97 | 100 | 100 | 100 |
| single_3 | 92 | 94 | 100 | 84 | 97 | 76 | 91 | 98 | 93 | 94 | 98 |
| multikey_1 | 73 | 71 | 70 | 83 | 69 | 64 | 74 | 60 | 62 | 81 | 96 |
| multikey_2 | 13 | 27 | 10 | 6 | 22 | 25 | 15 | 7 | 2 | 4 | 14 |
| multikey_3 | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 0 | 2 |

**LoRA all + YaRN**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98 |
| single_2 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| single_3 | 98 | 98 | 100 | 96 | 100 | 93 | 96 | 100 | 100 | 100 | 100 |
| multikey_1 | 72 | 71 | 70 | 86 | 65 | 59 | 64 | 63 | 69 | 81 | 93 |
| multikey_2 | 25 | 30 | 8 | 10 | 26 | 30 | 23 | 27 | 27 | 27 | 40 |
| multikey_3 | 1 | 0 | 2 | 0 | 2 | 2 | 0 | 2 | 0 | 0 | 6 |

**Full FT + YaRN**

| task | mean | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single_1 | 99 | 98 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 100 | 98 |
| single_2 | 99 | 98 | 100 | 100 | 100 | 100 | 96 | 100 | 100 | 100 | 100 |
| single_3 | 86 | 91 | 97 | 87 | 94 | 76 | 84 | 82 | 88 | 85 | 79 |
| multikey_1 | 72 | 69 | 64 | 84 | 67 | 61 | 74 | 65 | 69 | 74 | 91 |
| multikey_2 | 5 | 19 | 4 | 2 | 6 | 5 | 2 | 4 | 0 | 0 | 8 |
| multikey_3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |

</details>

## 3. What the wrong answers are

Kinds (from `post_*.json`, folded from nine fine kinds): **Wrong needle** = a distractor's value; **Echoed a key** =
repeats the query key or another needle's key; **Other number** = a value in no needle; **Near miss** = gold value with a
digit dropped/added/changed, or a fragment of it; **No value** = no number (other text, needle sentence without value,
copied haystack). Cells are % of that model's wrong answers.

![Error mix](figures/depth/fig5_error_mix.png)

![Error rate by depth](figures/depth/fig6_error_by_depth.png)

<details><summary>Tables: 16k (incl. default-init runs)</summary>

| model | n wrong | Wrong needle | Echoed a key | Other number | Near miss | No value |
|---|---|---|---|---|---|---|
| Stock RoPE | 3000 | 0 | 0 | 0 | 0 | 100 |
| PI | 3000 | 0 | 0 | 0 | 3 | 97 |
| YaRN (tuned) | 2248 | 13 | 5 | 4 | 24 | 54 |
| Pos-only | 1226 | 28 | 8 | 19 | 3 | 42 |
| LoRA QK + pos | 1162 | 30 | 9 | 17 | 3 | 41 |
| LoRA all + pos | 1111 | 37 | 15 | 18 | 2 | 29 |
| Full FT + pos | 1149 | 31 | 17 | 11 | 1 | 40 |
| LoRA QK + YaRN | 1133 | 39 | 14 | 18 | 4 | 25 |
| LoRA all + YaRN | 1024 | 47 | 15 | 23 | 2 | 14 |
| Full FT + YaRN | 1196 | 30 | 19 | 14 | 4 | 33 |
| Pos-only (default init) | 1749 | 13 | 5 | 10 | 7 | 66 |
| LoRA QK + pos (default init) | 1266 | 35 | 15 | 18 | 2 | 30 |
| LoRA all + pos (default init) | 1199 | 25 | 11 | 14 | 2 | 47 |
| Full FT + pos (default init) | 1223 | 29 | 14 | 12 | 3 | 42 |

</details>

<details><summary>Tables: 8k and 4k</summary>

**8k**

| model | n wrong | Wrong needle | Echoed a key | Other number | Near miss | No value |
|---|---|---|---|---|---|---|
| Stock RoPE | 3000 | 0 | 0 | 0 | 0 | 100 |
| PI | 3000 | 0 | 0 | 0 | 12 | 88 |
| YaRN (tuned) | 1904 | 20 | 1 | 6 | 16 | 57 |
| Pos-only | 1079 | 44 | 20 | 15 | 3 | 18 |
| LoRA QK + pos | 957 | 54 | 20 | 12 | 2 | 12 |
| LoRA all + pos | 906 | 42 | 32 | 9 | 1 | 17 |
| Full FT + pos | 955 | 47 | 27 | 10 | 1 | 15 |
| LoRA QK + YaRN | 1002 | 40 | 22 | 14 | 3 | 20 |
| LoRA all + YaRN | 917 | 50 | 24 | 13 | 1 | 12 |
| Full FT + YaRN | 1109 | 38 | 23 | 10 | 3 | 26 |

**4k**

| model | n wrong | Wrong needle | Echoed a key | Other number | Near miss | No value |
|---|---|---|---|---|---|---|
| Stock RoPE | 837 | 44 | 28 | 11 | 2 | 15 |
| PI | 3000 | 0 | 0 | 0 | 13 | 87 |
| YaRN (tuned) | 1648 | 22 | 5 | 8 | 7 | 57 |
| Pos-only | 852 | 47 | 27 | 12 | 3 | 12 |
| LoRA QK + pos | 744 | 62 | 16 | 12 | 3 | 6 |
| LoRA all + pos | 716 | 59 | 21 | 11 | 2 | 6 |
| Full FT + pos | 721 | 63 | 22 | 9 | 1 | 4 |
| LoRA QK + YaRN | 792 | 50 | 18 | 20 | 4 | 9 |
| LoRA all + YaRN | 657 | 58 | 26 | 10 | 2 | 3 |
| Full FT + YaRN | 831 | 42 | 31 | 16 | 3 | 8 |

</details>

<details><summary>Tables: error rate by depth split by kind, every trained arm (16k, % of prompts in the bin)</summary>

**YaRN (tuned)**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 51 | 56 | 68 | 77 | 84 | 87 | 89 | 84 | 80 | 75 |
| Wrong needle | 8 | 9 | 10 | 14 | 8 | 9 | 12 | 12 | 10 | 7 |
| Echoed a key | 3 | 7 | 2 | 4 | 2 | 2 | 4 | 3 | 5 | 4 |
| Other number | 2 | 5 | 2 | 2 | 1 | 3 | 2 | 3 | 3 | 5 |
| Near miss | 6 | 3 | 16 | 17 | 23 | 25 | 26 | 21 | 26 | 16 |
| No value | 31 | 31 | 37 | 40 | 50 | 47 | 45 | 44 | 37 | 42 |

**Pos-only**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 41 | 52 | 38 | 43 | 39 | 40 | 45 | 39 | 38 | 37 |
| Wrong needle | 15 | 19 | 12 | 12 | 9 | 10 | 12 | 11 | 8 | 8 |
| Echoed a key | 3 | 7 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 6 |
| Other number | 8 | 8 | 7 | 5 | 8 | 6 | 8 | 6 | 10 | 10 |
| Near miss | 2 | 1 | 2 | 1 | 2 | 2 | 0 | 0 | 0 | 0 |
| No value | 13 | 16 | 14 | 22 | 18 | 19 | 22 | 19 | 18 | 14 |

**LoRA QK + pos**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 34 | 48 | 38 | 42 | 35 | 38 | 43 | 39 | 38 | 34 |
| Wrong needle | 11 | 17 | 15 | 18 | 7 | 10 | 11 | 10 | 11 | 7 |
| Echoed a key | 2 | 3 | 2 | 2 | 4 | 3 | 5 | 3 | 5 | 5 |
| Other number | 7 | 9 | 6 | 6 | 5 | 8 | 6 | 9 | 5 | 6 |
| Near miss | 1 | 0 | 2 | 1 | 4 | 0 | 1 | 0 | 0 | 1 |
| No value | 13 | 18 | 13 | 14 | 16 | 17 | 20 | 17 | 17 | 16 |

**LoRA all + pos**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 32 | 46 | 35 | 41 | 36 | 36 | 44 | 37 | 35 | 31 |
| Wrong needle | 11 | 18 | 14 | 21 | 14 | 12 | 15 | 13 | 11 | 9 |
| Echoed a key | 3 | 7 | 3 | 3 | 3 | 7 | 7 | 6 | 6 | 11 |
| Other number | 9 | 9 | 5 | 6 | 4 | 7 | 8 | 7 | 7 | 4 |
| Near miss | 1 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 1 |
| No value | 8 | 11 | 11 | 11 | 13 | 11 | 13 | 10 | 11 | 6 |

**Full FT + pos**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 34 | 49 | 35 | 42 | 37 | 38 | 44 | 37 | 36 | 33 |
| Wrong needle | 14 | 17 | 13 | 16 | 11 | 11 | 12 | 10 | 11 | 6 |
| Echoed a key | 5 | 8 | 5 | 4 | 4 | 7 | 7 | 6 | 6 | 12 |
| Other number | 4 | 8 | 2 | 5 | 5 | 3 | 5 | 5 | 3 | 1 |
| Near miss | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 |
| No value | 10 | 15 | 14 | 17 | 16 | 16 | 19 | 16 | 16 | 14 |

**LoRA QK + YaRN**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 32 | 45 | 35 | 38 | 35 | 35 | 45 | 42 | 40 | 33 |
| Wrong needle | 9 | 15 | 15 | 16 | 12 | 15 | 19 | 19 | 15 | 12 |
| Echoed a key | 4 | 7 | 5 | 5 | 6 | 5 | 6 | 4 | 3 | 9 |
| Other number | 8 | 11 | 5 | 5 | 6 | 5 | 7 | 8 | 6 | 5 |
| Near miss | 1 | 0 | 2 | 1 | 2 | 2 | 3 | 1 | 3 | 1 |
| No value | 9 | 11 | 9 | 11 | 8 | 8 | 10 | 10 | 13 | 7 |

**LoRA all + YaRN**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 31 | 45 | 32 | 37 | 31 | 34 | 39 | 35 | 33 | 28 |
| Wrong needle | 11 | 17 | 15 | 16 | 14 | 18 | 21 | 18 | 18 | 14 |
| Echoed a key | 3 | 6 | 3 | 5 | 5 | 4 | 5 | 6 | 5 | 9 |
| Other number | 11 | 15 | 8 | 8 | 6 | 8 | 7 | 6 | 7 | 3 |
| Near miss | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 |
| No value | 6 | 7 | 5 | 6 | 5 | 3 | 5 | 5 | 3 | 2 |

**Full FT + YaRN**

| kind | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| **error rate** | 34 | 47 | 35 | 41 | 38 | 38 | 46 | 41 | 41 | 39 |
| Wrong needle | 10 | 15 | 11 | 14 | 13 | 10 | 15 | 12 | 10 | 11 |
| Echoed a key | 5 | 11 | 7 | 8 | 7 | 8 | 8 | 7 | 6 | 8 |
| Other number | 4 | 7 | 4 | 8 | 4 | 4 | 7 | 6 | 9 | 4 |
| Near miss | 3 | 0 | 1 | 0 | 2 | 2 | 1 | 1 | 2 | 4 |
| No value | 13 | 15 | 13 | 12 | 11 | 14 | 15 | 14 | 13 | 12 |

</details>

## 4. Which wrong needle gets copied

Among wrong-needle answers: % whose copied distractor sits in the first / last tenth of the context, against the share
expected from a uniform pick among the distractors present (chance). Models with fewer than 20 copies are left out.

![Copy primacy](figures/depth/fig7_copy_primacy.png)

<details><summary>Tables: 16k, 8k, 4k, and the full depth breakdown at 16k</summary>

**16k**

| model | copies | first 10% | chance | last 10% | chance |
|---|---|---|---|---|---|
| YaRN (tuned) | 295 | 18 | 11 | 42 | 12 |
| Pos-only | 346 | 55 | 9 | 12 | 11 |
| LoRA QK + pos | 348 | 36 | 11 | 11 | 10 |
| LoRA all + pos | 413 | 39 | 11 | 12 | 10 |
| Full FT + pos | 361 | 44 | 11 | 16 | 11 |
| LoRA QK + YaRN | 437 | 25 | 11 | 18 | 10 |
| LoRA all + YaRN | 480 | 16 | 11 | 18 | 10 |
| Full FT + YaRN | 362 | 26 | 10 | 32 | 11 |
| Pos-only (default init) | 236 | 36 | 10 | 11 | 9 |
| LoRA QK + pos (default init) | 438 | 45 | 12 | 11 | 10 |
| LoRA all + pos (default init) | 304 | 33 | 13 | 20 | 10 |
| Full FT + pos (default init) | 353 | 47 | 11 | 16 | 11 |


**8k**

| model | copies | first 10% | chance | last 10% | chance |
|---|---|---|---|---|---|
| YaRN (tuned) | 388 | 36 | 10 | 12 | 11 |
| Pos-only | 475 | 29 | 12 | 21 | 10 |
| LoRA QK + pos | 522 | 43 | 11 | 11 | 11 |
| LoRA all + pos | 378 | 28 | 11 | 16 | 11 |
| Full FT + pos | 446 | 38 | 12 | 13 | 10 |
| LoRA QK + YaRN | 405 | 37 | 11 | 13 | 11 |
| LoRA all + YaRN | 460 | 37 | 11 | 13 | 10 |
| Full FT + YaRN | 419 | 39 | 12 | 14 | 10 |

**4k**

| model | copies | first 10% | chance | last 10% | chance |
|---|---|---|---|---|---|
| Stock RoPE | 371 | 17 | 12 | 12 | 11 |
| YaRN (tuned) | 368 | 21 | 10 | 6 | 11 |
| Pos-only | 399 | 27 | 11 | 19 | 10 |
| LoRA QK + pos | 466 | 38 | 10 | 8 | 10 |
| LoRA all + pos | 426 | 51 | 10 | 7 | 10 |
| Full FT + pos | 457 | 47 | 10 | 7 | 10 |
| LoRA QK + YaRN | 394 | 31 | 10 | 8 | 10 |
| LoRA all + YaRN | 382 | 38 | 10 | 7 | 10 |
| Full FT + YaRN | 347 | 28 | 10 | 9 | 11 |

**16k, % of copies per bin (chance in brackets)**

| model | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| YaRN (tuned) | 18 (11) | 9 (9) | 13 (13) | 4 (8) | 6 (9) | 1 (9) | 0 (9) | 3 (10) | 2 (9) | 42 (12) |
| Pos-only | 55 (9) | 3 (9) | 4 (11) | 5 (10) | 6 (11) | 2 (9) | 3 (10) | 6 (12) | 4 (9) | 12 (11) |
| LoRA QK + pos | 36 (11) | 7 (10) | 7 (11) | 7 (10) | 7 (10) | 4 (9) | 7 (10) | 7 (11) | 7 (8) | 11 (10) |
| LoRA all + pos | 39 (11) | 6 (10) | 7 (11) | 5 (9) | 5 (9) | 4 (9) | 8 (10) | 7 (11) | 7 (9) | 12 (10) |
| Full FT + pos | 44 (11) | 5 (10) | 5 (11) | 5 (9) | 4 (10) | 1 (9) | 3 (10) | 8 (11) | 9 (8) | 16 (11) |
| LoRA QK + YaRN | 25 (11) | 4 (10) | 6 (11) | 10 (10) | 8 (10) | 7 (9) | 6 (10) | 8 (11) | 7 (9) | 18 (10) |
| LoRA all + YaRN | 16 (11) | 6 (10) | 8 (11) | 11 (10) | 7 (10) | 6 (9) | 10 (10) | 10 (10) | 8 (9) | 18 (10) |
| Full FT + YaRN | 26 (10) | 6 (10) | 8 (12) | 8 (9) | 4 (10) | 4 (9) | 4 (10) | 4 (11) | 4 (9) | 32 (11) |

</details>

## 5. Passkey by length and depth

![Passkey heatmap](figures/depth/fig8_passkey.png)

<details><summary>Tables: accuracy, and wrong answers by kind</summary>

Accuracy %, columns `length@depth` (depth 0 = start, 1 = end).

| model | 4k@0 | 4k@0.25 | 4k@0.5 | 4k@0.75 | 4k@1 | 8k@0 | 8k@0.25 | 8k@0.5 | 8k@0.75 | 8k@1 | 16k@0 | 16k@0.25 | 16k@0.5 | 16k@0.75 | 16k@1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock RoPE | 100 | 100 | 100 | 100 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PI | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| YaRN (tuned) | 100 | 99 | 100 | 100 | 94 | 100 | 100 | 69 | 46 | 64 | 95 | 77 | 76 | 45 | 94 |
| Pos-only | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 0 | 0 | 30 | 0 |
| LoRA QK + pos | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 |
| LoRA all + pos | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Full FT + pos | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| LoRA QK + YaRN | 99 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 99 | 100 | 97 | 100 |
| LoRA all + YaRN | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Full FT + YaRN | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 100 | 95 | 100 |
| Pos-only (default init) | 100 | 100 | 100 | 100 | 100 | 97 | 100 | 100 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| LoRA QK + pos (default init) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 97 | 100 | 100 | 100 | 100 |
| LoRA all + pos (default init) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 | 100 | 99 | 100 | 83 |
| Full FT + pos (default init) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

Wrong answers by kind (counts over the five depths; only rows with wrong answers):

| model | length | n wrong | Near miss | Other number | Filler | Other text |
|---|---|---|---|---|---|---|
| Stock RoPE | 8k | 500 | 0 | 0 | 498 | 2 |
| Stock RoPE | 16k | 500 | 0 | 0 | 500 | 0 |
| PI | 4k | 500 | 436 | 3 | 61 | 0 |
| PI | 8k | 500 | 447 | 3 | 50 | 0 |
| PI | 16k | 500 | 286 | 114 | 100 | 0 |
| YaRN (tuned) | 4k | 7 | 7 | 0 | 0 | 0 |
| YaRN (tuned) | 8k | 121 | 121 | 0 | 0 | 0 |
| YaRN (tuned) | 16k | 113 | 106 | 1 | 0 | 6 |
| Pos-only | 16k | 470 | 6 | 39 | 425 | 0 |
| LoRA QK + pos | 16k | 1 | 0 | 1 | 0 | 0 |
| LoRA QK + YaRN | 4k | 1 | 1 | 0 | 0 | 0 |
| LoRA QK + YaRN | 16k | 6 | 6 | 0 | 0 | 0 |
| Full FT + YaRN | 16k | 7 | 7 | 0 | 0 | 0 |
| Pos-only (default init) | 8k | 3 | 3 | 0 | 0 | 0 |
| Pos-only (default init) | 16k | 500 | 0 | 1 | 499 | 0 |
| LoRA QK + pos (default init) | 16k | 3 | 1 | 2 | 0 | 0 |
| LoRA all + pos (default init) | 16k | 19 | 12 | 7 | 0 | 0 |

</details>

- YaRN (tuned) fails from 8k on, worst at depth 0.75, almost always by a near miss.
- Pos-only (both inits) fails at 16k at every depth by continuing the filler text.
- Stock RoPE fails from 8k on by continuing the filler; PI fails even at 4k, mostly with near misses (key fragments).
