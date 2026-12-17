# Experiment findings (living summary)

> **Outdated (frozen 2026-12-01).** Not updated since: no xp/xpt3 results, tuned-init reruns, DaRoPE or the full-FT fix. RQ2/PoSE items are historical (cut). The `rq4_fft_*` runs in section 8 are invalid (bf16, no fp32 master weights). Current: `next_steps_plan.md`, `depth_analysis.md`, `poster_briefing.md`. Midway result JSONs moved to `results/midway/`. **2026-12-17:** `results/midway/` and `results/sweeps/` are no longer in the repo; same paths under `projects/FrozenRoPE/results_archive/` on SCC.

**Last updated:** 2026-12-01  
**Model:** `allenai/OLMo-2-0425-1B` (native L = 4096, target L' = 16384)  
**Cluster:** BU SCC  
**Purpose:** one place for every test result we trust, with caveats and open gaps. Detailed write-ups stay in the linked per-sweep docs; raw JSON under `results/` and (on SCC) `results/sweeps/`.

Canonical **passkey** numbers below use the **standard prompt**, 50 prompts per (length � depth) cell (`test_passkey_v2_n50_*.json`), unless noted. Midway Table 1 (`report/midway/results_table.tex`) matches these.

| Detailed report | Scope |
|---|---|
| [`rq1_experiment.md`](rq1_experiment.md) | First under-trained freq-only sweep |
| [`rq1_followup_results.md`](rq1_followup_results.md) | Freq-only at proper lr (3e-2), RULER |
| [`rq1_temp_results.md`](rq1_temp_results.md) | Freq + AdaScale temperature |
| This file �3 | PoSE (`length_source: positions`) |
| This file �4 | RQ4 LoRA (SCC, 2026-12-01) |

---

## 0. Shared protocol

- Backbone frozen; train only positional params (and LoRA adapters when enabled).
- Train: PG-19 train chunks, next-token CE, AdamW, no weight decay, seed 0, bf16 + SDPA.
- **Test** (winner only): PG-19 test PPL (seed 0), passkey seed 1, RULER seed 42 / 500 samples � 8 NIAH tasks.
- Training-free baselines: stock (`none`), PI �4, YaRN default, YaRN grid-tuned.
- Selection historically used **val PPL@16k** for RQ1 temp sweeps. After Gradescope feedback, pipeline default is **val passkey@16k** (`--metric passkey`; RQ4 overnight uses this). Combined NLL+passkey remains available via `--metric combined`.

---

## 1. RQ1 � frequencies only (`learned_freq`, from `a = 0`)

**Setup.** 500 steps � 16k sequences; lr 3e-2 (1e-3 under-trained; see follow-up report).  
**Sources:** `results/midway/test_{ppl,passkey}_rq1f_learned_freq_*_lr3e-2.json`, `results/midway/ruler_rq1f_*_test.json`.

| Model | PPL 4k / 8k / 16k | PK@16k | RULER 4k / 8k / 16k |
|---|---|---|---|
| Shared | 21.82 / 23.87 / 22.52 | 0% | 12.2 / 4.7 / 0.2 |
| Per layer | **19.99 / 21.33 / 19.48** | 0% | 39.3 / 21.9 / 1.3 |
| Per head | 20.74 / 21.77 / 19.73 | 0% | 5.8 / 0.8 / 0.0 |
| YaRN tuned | 19.95 / 22.87 / 21.38 | 80% | 45.7 / 35.4 / 24.0 |
| Stock | 16.41 / 124.6 / 430.3 | 0% | 72.8 / 0.0 / 0.0 |

### Findings

1. **PPL win, retrieval loss.** Per-layer frequencies beat tuned YaRN on test PPL@16k (~9% lower) but collapse on 16k passkey (0%) and RULER (1.3).
2. **Failure is not distance.** At 16k, 0% at every depth including depth 1.0 (key immediately before the question). Models stop answering; they do not merely lose far keys.
3. **Temperature is necessary for RULER.** Same recipe with AdaScale temperature lifts 16k RULER from ~1 to 33�53 (next section). Frequencies-only is the ablation that shows this.
4. **Per-head from scratch hurts native context** (RULER@4k 5.8 vs stock 72.8).

---

## 2. RQ1 � frequencies + temperature (`learned_freq_temp`)

**Setup.** AdaScale temp; granularities � {init 0, YaRN}; lr chosen by **val PPL@16k** from {1e-2, 3e-2}; 500 � 16k.  
**Sources:** `results/sweeps/temp_*`, [`rq1_temp_results.md`](rq1_temp_results.md). Midway Table 1.

| Model | LR | PPL 4k / 8k / 16k | PK all (PK@16k) | RULER avg (4k / 8k / 16k) |
|---|---|---|---|---|
| Head, YaRN init | 1e-2 | 17.01 / **17.41** / **15.09** | 66.7% (0%) | **61.95** (69.8 / **62.9** / **53.1**) |
| Layer, YaRN init | 1e-2 | 17.19 / 17.65 / 15.31 | 68.0% (4%) | 48.09 (58.6 / 50.1 / 35.6) |
| Shared, YaRN init | 1e-2 | 17.32 / 17.76 / 15.43 | **92.7% (80%)** | 48.86 (61.4 / 49.0 / 36.2) |
| Layer, init 0 | 3e-2 | 17.90 / 18.43 / 16.05 | 60.0% (1%) | 45.65 (59.9 / 43.7 / 33.3) |
| Shared, init 0 | 3e-2 | 18.10 / 18.68 / 16.23 | 92.4% (**81%**) | 48.96 (61.0 / 49.1 / 36.8) |
| Head, init 0 | 3e-2 | 18.73 / 19.40 / 17.20 | 53.2% (0%) | 17.25 (24.5 / 21.3 / 5.9) |
| YaRN tuned | � | 19.95 / 22.87 / 21.38 | 83.3% (80%) | 35.01 (45.7 / 35.4 / 24.0) |
| YaRN default | � | 27.11 / 40.14 / 41.67 | 26.8% (1%) | 5.39 (8.3 / 6.6 / 1.2) |
| PI �4 | � | 109.1 / 118.6 / 110.9 | 0% (0%) | 0.0 |
| Stock | � | **16.41** / 124.6 / 430.3 | 33.3% (0%) | 24.28 (**72.8** / 0 / 0) |

### Findings

1. **Every learned+temp model beats tuned YaRN on test PPL@16k** (15.1�17.2 vs 21.4) with only hundreds�16k positional params.
2. **YaRN init wins every granularity** on PPL; converges in ~20 steps vs 150�250 from zero.
3. **Best overall for RULER: per-head from YaRN** � 53.1 at 16k vs 24.0 tuned YaRN; near-stock at 4k (69.8 vs 72.8).
4. **Passkey ? RULER.** Shared models (~80% PK@16k) match tuned YaRN on passkey but trail on RULER. Per-head YaRN is best on RULER and **0% on PK@16k** (misses far needles; stronger on UUID / multi-value NIAH).
5. **Per-head from zero is the weak cell** (RULER 17); needs more steps or better init.
6. **Short-context tax:** PPL@4k 17.0�18.7 vs stock 16.4 (same order as tuned YaRN).
7. **Selection on PPL alone** can prefer a model that is weak on passkey (head YaRN). Later RQ4 defaults flip the weight toward passkey.

---

## 3. RQ2 � PoSE (4k text, position skipping to 16k)

**Setup.** `learned_freq_temp`, `temp.length_source: positions`, 2000 steps on 4k chunks with PoSE ids; same granularities � inits; winners from lr sweep.  
**Current PoSE implementation:** contiguous text + skipped **positions** (not PoSE-paper text-skip). GitHub #5 / branch work for text-skip is separate WIP.  
**Sources:** `results/sweeps/pose_pos_temp_*`.

| Model | PPL 4k / 8k / 16k | PK all (PK@16k) | RULER 4k / 8k / 16k |
|---|---|---|---|
| Shared, YaRN | 17.11 / 17.69 / 17.56 | 64.5% (0%) | 72.1 / 56.7 / **0.1** |
| Layer, YaRN | 17.26 / 17.81 / 18.57 | 66.4% (0%) | 65.8 / 47.5 / 0.0 |
| Head, YaRN | 17.11 / 17.63 / **16.51** | 61.7% (0%) | 59.1 / 43.1 / 1.1 |
| Shared, init 0 | 17.33 / 17.99 / 20.45 | 64.7% (0%) | 70.3 / 39.0 / 0.0 |
| Layer, init 0 | 18.33 / 19.02 / 21.50 | 61.3% (0%) | 44.3 / 36.8 / 0.0 |
| Head, init 0 | 18.39 / 19.23 / 19.26 | 65.2% (0%) | 50.5 / 28.4 / 0.05 |
| Long-ctx head YaRN (RQ1) | 17.01 / 17.41 / 15.09 | 66.7% (0%) | 69.8 / 62.9 / **53.1** |

### Findings

1. **PoSE does not transfer 16k retrieval.** RULER@16k ? 0�1 and PK@16k = 0 for all six cells, despite decent 4k/8k RULER (often competitive with long-context training at 4k).
2. **PPL@16k is worse than long-context training** (best PoSE head YaRN 16.5 vs long-ctx 15.1; shared/layer worse still).
3. **Init 0 vs YaRN under PoSE:** YaRN init still helps PPL somewhat; neither saves 16k retrieval. Midway caption: �PoSE from a=0 behaves the same as PoSE from YaRN� on the headline metrics that matter (16k collapse).
4. **Interpretation.** Training never sees 16k *keys* (only 4k tokens with stretched positions). That matches the CLAUDE.md warning about AdaScale under PoSE: position-based L gives a mismatched length signal.

---

## 4. RQ4 � LoRA on W_Q / W_K + joint ? (SCC, 2026-12-01)

**Goal (Gradescope):** close the remaining gap after positional-only training; prioritize RQ4.  
**Setup.** Base = best midway positional recipe: `learned_freq_temp` / **head** / **YaRN init** / AdaScale. **Jointly** train ? and LoRA (r=8, ?=16, dropout 0.05, targets `q_proj`/`k_proj`) from YaRN init � **not** loading a prior ? checkpoint. One epoch: 500 � 16k. Sweep `train.lr ? {1e-2, 3e-2}` � `lora.lr ? {1e-4, 3e-4}`. Selection: **val passkey@16k**. Pipeline: `--no-ruler` (RULER data not ready on that account).  
**Config:** `configs/rq4/lora_temp_head_yarn.yaml`  
**Sweep dir (SCC):** `outputs/sweeps/rq4_lora_head`  
**Artifacts (SCC only until rsynced):** `results/sweeps/rq4_lora_head/test_{ppl,passkey}_*.json`  
**Control not run yet:** `configs/rq4/pos_only_temp_head_yarn.yaml` (same ? recipe, no LoRA) under the new selection rule.

### Validation ranking (all four variants finished)

| Rank | Overrides | Val PPL@16k | Val PK@16k | Combined score |
|---|---|---:|---:|---:|
| 1 (winner) | train.lr=1e-2, lora.lr=1e-4 | 13.35 | **100%** | 1.07 |
| 2 | train.lr=3e-2, lora.lr=3e-4 | 13.54 | 98% | 0.26 |
| 3 | train.lr=3e-2, lora.lr=1e-4 | 13.68 | 96% | ?0.48 |
| 4 | train.lr=1e-2, lora.lr=3e-4 | **13.29** | 92% | ?0.86 |

Note: lowest val PPL was *not* selected � passkey weight correctly preferred perfect 16k passkey.

### Test (winner only)

| Metric | 4k | 8k | 16k |
|---|---:|---:|---:|
| PPL | 16.60 | 16.96 | **14.70** |
| Passkey | 100% | 100% | **100%** |
| RULER | � | � | **not run** (`--no-ruler`) |

Wall clock: train array submitted ~2026-11-30 23:46; test artifacts written ~2026-12-01 01:22�01:24.

### Comparison to midway Table 1 (same positional recipe family)

| Method | PPL 4k / 8k / 16k | PK@16k | RULER@16k |
|---|---|---|---|
| Stock | 16.4 / 124.6 / 430.3 | 0% | 0.0 |
| YaRN tuned | 19.9 / 22.9 / 21.4 | 80% | 24.0 |
| Head + temp, YaRN (RQ1, ? only) | **17.0 / 17.4 / 15.1** | 0% | **53.1** |
| Shared + temp, init 0 (best PK among ?-only) | 18.1 / 18.7 / 16.2 | 81% | 36.8 |
| **Head + temp + LoRA (RQ4 winner)** | 16.6 / 17.0 / **14.7** | **100%** | **TBD** |

### Findings

1. **Joint ?+LoRA improves PPL@16k** vs ?-only head YaRN (14.7 vs 15.1) and vs tuned YaRN (21.4), with a milder 4k tax (16.6 ? stock 16.4).
2. **Passkey saturates (100% at all lengths).** That is a ceiling, not a proof of general retrieval � midway already showed passkey and RULER can disagree (head YaRN: 0% PK / 53 RULER).
3. **Cannot claim RQ4 closed the RULER gap yet** � RULER skipped. Next mandatory eval for this winner.
4. **Need the pos-only control** under the same passkey@16k selection and one-epoch recipe before attributing gains to LoRA vs �retrain ? with passkey-heavy selection.�
5. **Recipe note vs RQ1 head YaRN:** RQ1 selected on val PPL only and got 0% PK@16k; RQ4 selected on passkey-heavy score and got 100%. Part of the passkey jump may be selection / joint training, not adapters alone.

---

## 5. Cross-cutting takeaways

| Claim | Evidence |
|---|---|
| Learned frequencies help fluency beyond L | Freq-only and +temp both beat tuned YaRN on PPL@16k |
| Temperature is required for long-context NIAH | Freq-only RULER@16k ? 0�1; +temp up to 53 |
| YaRN init is the right start for ? | Wins PPL at every granularity; identity at step 0 when temp also YaRN-scaled |
| Passkey is a weak sole success metric | Head YaRN best RULER, worst PK@16k among strong models; LoRA hits 100% PK without RULER |
| PoSE (position-skip, contiguous text) fails 16k retrieval | All six PoSE cells ~0 RULER/PK at 16k |
| Grid-tuned YaRN >> default YaRN | Val PPL@16k 18.9 vs 35.8; test RULER 24 vs 1.2 |
| PI �4 is not a usable baseline here | PPL ~110, PK 0, RULER 0 |

---

## 6. Open gaps / next measurements

- [ ] **RULER on RQ4 LoRA winner** (and merge JSON into `results/sweeps/rq4_lora_head/`).
- [ ] **Pos-only control** (`pos_only_temp_head_yarn`) with same selection weights � isolates LoRA.
- [ ] **RQ4 overnight grid (queued 2026-12-01)** — see section 8; fill tables when jobs finish.
- [ ] **Rsync** SCC `rq4_lora_head` results into the repo so numbers are reproducible offline.
- [ ] **PoSE-as-intended** (text skip, GitHub #5) � current PoSE numbers are position-skip only.
- [ ] **RQ2 `length_source: tokens` vs `positions`** comparison (CLAUDE.md requires both).
- [ ] **Short-context lm-eval** (HellaSwag / ARC-E / PIQA) for best ? and LoRA models.
- [ ] **Multi-seed** � all headline numbers are seed 0 train / fixed eval seeds.
- [ ] **FA2 + PoSE GPU regression** still unchecked on SCC.

---

## 8. RQ4 overnight grid (queued)

Same protocol as section 4: one epoch (500 x 16k), selection passkey@16k, `--no-ruler`
until RULER data is ready. LoRA Q/K + positional (`rq4_lora_head`) already finished (section 4).

| Sweep name | Config | What trains | Sweep |
|---|---|---|---|
| `rq4_lora_qk_yarn` | `configs/rq4/lora_qk_yarn_tuned.yaml` | LoRA Q/K + tuned YaRN | `lora.lr=1e-4,3e-4` |
| `rq4_lora_all_pi` | `configs/rq4/lora_all_pi.yaml` | LoRA all-linear + PI x4 | `lora.lr=1e-4,3e-4` |
| `rq4_fft_yarn` | `configs/rq4/fft_yarn_tuned.yaml` | Full FT + tuned YaRN | `train.lr=1e-5,3e-5,1e-4` |
| `rq4_fft_pos` | `configs/rq4/fft_temp_head_yarn.yaml` | Full FT + head freq/temp (YaRN init) | `train.lr_backbone=1e-5,3e-5` |
| *(done)* `rq4_lora_head` | `configs/rq4/lora_temp_head_yarn.yaml` | LoRA Q/K + head freq/temp | see section 4 |

Status on SCC: `uv run python -m posext.pipeline status outputs/sweeps/<name>`.


## 7. Where the numbers live

```
results/sweeps/rq1_{none,pi,yarn_default,yarn_tuned}/
results/sweeps/temp_{shared,layer,head}_{init0,inityarn}/
results/sweeps/pose_pos_temp_{shared,layer,head}_{init0,inityarn}/
results/midway/test_*_rq1f_learned_freq_*          # freq-only follow-up
results/midway/ruler_rq1f_*_test.json
# SCC (not yet in this clone):
#   results/sweeps/rq4_lora_head/test_{ppl,passkey}_*.json
#   outputs/sweeps/rq4_lora_head/selection.json
```

When a new sweep finishes: append a dated subsection here, link the JSON paths, and update �5��6. Do not silently overwrite prior tables � add a �superseded by �� note if a re-test changes a published number (e.g. passkey v1 ? v2).
