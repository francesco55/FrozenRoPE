# Next steps plan

**Question:** what is the most parameter-efficient way to extend a model's context?
Current comparison (same data, frozen OLMo-2-1B, 4k → 16k): YaRN (0) → AdaRoPE (16.9K) → LoRA Q/K (1.05M)
→ LoRA (6.03M) → full FT (1.48B). The steps below add one point to that comparison, make it reliable and
explain it. PoSE is cut: it changes training cost, not the parameter count (RQ2 already gave RULER@16k ≈ 0).

## Contributions

Not ours (say so in the report): AdaRoPE's per-head frequencies and temperature, training on a frozen
backbone, and finding retrieval heads (all in the AdaRoPE paper). DaRoPE as a method is also not ours.

| # | Contribution | Status | What would make it hold |
|---|---|---|---|
| 1 | **A fair accuracy-vs-trainable-parameters comparison for context extension:** 0 → 17K → ~525K → 1M → 6M → 1.5B parameters, same data, same model, same selection rule. Prior work compares methods under different data and training budgets. | Runs done: every arm has 3 seeds (step 4). LoRA's lead over LoRA Q/K and full FT is within its seed spread. | Full fine-tuning becomes a valid top end, and the gaps hold up across 3 seeds. |
| 2 | **DaRoPE added to an existing pretrained model.** It has only been trained from scratch so far, and this gives a point between AdaRoPE and LoRA Q/K. | 4L and PI prior: no extension. On tuned YaRN (`darope_temp_yarn`): works, test RULER@16k 42.0 ± 0.8 (3 seeds), between YaRN (23.9) and AdaRoPE (57.0). No gain on multikey_2, so the hypothesis is not supported (step 1). | Any clear result counts, including a negative one. The proposal's hypothesis: it helps with distractors (multikey_2), where AdaRoPE fails. |
| 3 | **Where extension with positional parameters alone stops working.** | Done (step 2). Two limits: retrieval among many similar keys (multikey_2), and passkey, which fails because of the frequencies of layers 8-13 and is repaired by resetting them. | Open: why those frequencies weaken attention to the key, and whether a better positional setting exists for multikey_2. |
| 4 | **Failure analysis:** which wrong needle each method copies (YaRN copies from the end, AdaRoPE from the start), accuracy by needle position, and AdaRoPE's passkey collapse. | Done. Passkey collapse confirmed on 3 seeds. **The controls contradict "temperature drift causes it":** it needs frequencies and temperature trained together (step 1). The rest is single seed. | Recheck with the new seeds (step 4). |

Supporting evidence, not contributions on their own: AdaRoPE is better than base at 4k (74.9 vs 72.8, 3 seeds) while
YaRN loses short context; the MMLU forgetting check (step 5); the negative results for PoSE (RULER@16k ≈ 0)
and for frequency-only training without any sharpening (a = 0 start; from tuned YaRN it works, see the controls in step 1).

**Framing:** a small set of positional parameters gets most of the way to LoRA, and we show where and why the
rest needs the weights to change. Contributions 1 and 3 carry that sentence, 2 is a new point in the
comparison, and 4 is the evidence for it. **Risk:** if the head analysis doesn't confirm the hypothesis,
contribution 3 becomes a description of the heads rather than an explanation; contributions 1, 2 and 4 hold
whatever it shows.

## Steps

All runs finished (2026-12-16). This file is now a record; the results used in the report are in `results/paper/`.

**Where runs go (2026-12-14):** queued from `/projectnb/cs599b1/projects/FrozenRoPE/fdzeolla/FrozenRoPE`
(inside the shared folder, team ACLs, separate from the `xp_*` / `xpt3_*` runs in the shared checkout), one
sweep per arm named with the date it was queued: `PREFIX=d1214` → `d1214_darope_4L`, `d1214_fft_yarn`,
`d1214_pos_only_s1`, ... Keep the same prefix when resubmitting a killed sweep (a new prefix starts over).

Same protocol for every arm: 500 × 16k PG-19, one epoch, lr picked on RULER val @16k, test on RULER (8 NIAH
tasks) + passkey + PPL at 4k/8k/16k.

**Learning rates swept** (seed 0, from each sweep's `plan.json` / `selection.json`; seeds 1-2 run only the selected lr):

| Step | Arm (sweep) | lrs swept → val RULER@16k | Selected |
|---|---|---|---|
| 1 | DaRoPE 4L (`d1214_darope_4L`) | 3e-4, 1e-3, 3e-3 → 0.0 each | 3e-4 |
| 1 | DaRoPE 4L + temp (`d1214_darope_temp_4L`) | 3e-4, 1e-3, 3e-3 → 0.0 each | 3e-4 |
| 1 | DaRoPE PI prior (`d1215_darope_pi`) | 1e-4, 3e-4, 1e-3 → 0.0 each | 1e-4 |
| 1 | DaRoPE PI prior + temp (`d1215_darope_temp_pi`) | 1e-4 → 0.3, 3e-4 → 0.3, 1e-3 → 0.0 | 3e-4 |
| 1 | DaRoPE on tuned YaRN + temp (`d1215_darope_temp_yarn`, `..._lr1e-5`) | 1e-5 → 38.5, 3e-5 → 43.2, 1e-4 → 37.7, 3e-4 → 30.9 | 3e-5 |
| 3 | Full FT (`d1214_fft_yarn`) | 3e-6 → 55.1, 1e-5 → 59.4, 3e-5 → 58.5, 1e-4 → 49.6 | 1e-5 |
| 4 | AdaRoPE, tuned-YaRN init (`xpt3_pos_only`) | 1e-3 → 55.1, 3e-3 → 55.2 | 3e-3 (top edge) |
| 4 | LoRA Q/K (`xp_lora_qk_yarn`) | 1e-4 → 54.6, 3e-4 → 59.8 | 3e-4 (top edge) |
| 4 | LoRA, all layers (`xp_lora_all_yarn`) | 1e-4 → 57.6, 3e-4 → 61.7 | 3e-4 (top edge) |

`darope_init` and `darope_pi_init` are untrained, so they have no lr. Earlier AdaRoPE run `xp_pos_only`: 1e-2 → 42.5, 3e-2 → 35.1.
Invalid bf16 full FT `xp_fft_yarn`: 1e-5 → 51.2, 3e-5 → 56.9.
**Caveat for the report:** grids are uneven. Full FT got 4 lrs; AdaRoPE and both LoRA arms got 2 and selected the higher one, so a
higher LoRA lr (e.g. 1e-3) might do better. That would raise LoRA, so it does not threaten "full FT does not beat LoRA".

## 1. DaRoPE (~525K params, between AdaRoPE and LoRA Q/K)

Proposal RQ3: never applied to a pretrained model before.

**Differences from the paper (Lévy et al. 2026), to state in the report:**
- **Temperature is our change.** The paper's DaRoPE has no temperature or attention scaling. Its 16k
  evidence is mostly perplexity, and on RULER/BABILong "neither method dominates" (vs HoPE). We run
  both: `darope` as published, and `darope + temp` as our variant.
- **Frozen, pretrained backbone is our setting.** The paper trains DaRoPE from scratch, so the whole model
  learns the coordinate. We add it to frozen OLMo-2 and train only w, α (+ temperature).
  This is why our main setting uses coordinate length 4L = 16384: with the paper's native L, the
  coordinate past 4k gets almost no gradient (~25,000× less than mid-window at init), so a frozen
  model can only clamp it there. With 4L it starts as stock RoPE and learns a content-aware
  interpolation.

- [x] Code (2026-12-14): `darope_temp` mode + `darope.length`. Let `darope` take the AdaScale temperature (it is a separate mode now, without temperature).
  Without one it will probably fail like frequency-only training did (RULER@16k ≈ 1 vs 53).
  Identity test at init (w = 0, α = 1, temperature at the tuned-YaRN start).
- [x] Configs (`configs/rq3/`), all 4L unless named: `darope_4L` (no temperature) and `darope_temp_4L`,
  lr 3e-4/1e-3/3e-3; alternatives at darope_temp_4L's selected lr: native L (`darope_temp_native`),
  τ = 1 start (`darope_temp_4L_tau1`, **dropped 2026-12-15**). Main arms finished 2026-12-15 (`d1214_darope_*`, both selected lr 3e-4); `darope_temp_native` not queued.
- [x] **4L result (2026-12-15):** no extension. Passkey@16k 0 in all six runs, val PPL@16k ≥ 62, and PPL@4k rises
  with lr (31 / 97 / 257; with temperature 37 / 100 / 319). Test RULER 4k / 8k / 16k: 0.3 / 0 / 0 (`darope_4L`),
  1.4 / 0 / 0 (`darope_temp_4L`). α stays ≈ 1; only w moves, so w·x̃ jitters slow-band coordinates, inside 4k too.
  Why: a [0, 4L] coordinate puts slow bands at unseen angles (the paper's bound exists to avoid this), and
  L·σ(α·logit p) cannot compress positions uniformly (endpoints pinned; α < 1 stretches early positions).
  Untrained native-L clamp (`darope_init`): val PPL 15.3 / 61.7 / 191 at 4k / 8k / 16k, test RULER 72.7 / 0 / 0.
- [x] **PI-prior DaRoPE (finished 2026-12-15): no extension.** `darope.prior_length` P; `darope_pi` and `darope_temp_pi`
  (L = 4096, P = 16384: bounded like the paper, init = PI ×4 on slow bands), lr 1e-4/3e-4/1e-3, plus
  `darope_pi_init` (untrained). Sweeps: `d1215_darope_pi`, `d1215_darope_temp_pi`, `d1215_darope_pi_init`.
  The code matches the paper, but the init is broken (val PPL@4k 153, 186 with temperature): slow bands ×1/4 next to
  stock fast bands is a 4x frequency jump, and training only partly repairs it. One seed, no more planned.
  **Test** `darope_temp_pi` (lr 3e-4): RULER 4k / 8k / 16k 19.0 / 11.8 / 0.2, PPL 18.3 / 19.3 / 18.7, passkey 0.71 / 0 / 0.
  `darope_pi` (lr 1e-4): val RULER 3.5 / 1.4 / 0.0; test PPL 19.2 / 20.7 / 21.3, passkey 0.40 / 0.18 / 0. Its RULER test was
  dropped on purpose (val 0.0 @16k at every lr). `darope_pi_init`: val RULER 0 at every length, RULER test dropped too.
- [x] **DaRoPE on top of tuned YaRN (`darope_temp_yarn`): works, below AdaRoPE (finished 2026-12-16).** `darope.fast_bands: yarn`
  puts YaRN's fixed ramp on the fast bands, so the untrained model is tuned YaRN. Validation, seed 0:

  | lr | RULER 4k / 8k / 16k | PPL 4k / 8k / 16k | Passkey 4k / 8k / 16k |
  |---|---|---|---|
  | 1e-5 (own sweep, `..._lr1e-5`) | 62.4 / 52.0 / 38.5 | 16.8 / 14.8 / 14.4 | 1.00 / 0.84 / 0.90 |
  | **3e-5** | 63.5 / 57.2 / **43.2** | 16.6 / 14.7 / 14.3 | 1.00 / 0.92 / 0.94 |
  | 1e-4 | 64.0 / 55.2 / 37.7 | 16.5 / 14.7 / 14.3 | 1.00 / 0.93 / 0.76 |
  | 3e-4 | 57.8 / 49.9 / 30.9 | 17.0 / 15.7 / 15.3 | 0.88 / 0.64 / 0.86 |
  | Tuned YaRN (its start) | 48.7 / 37.1 / 24.1 | 18.4 / 18.0 / 18.9 | 0.99 / 0.75 / 0.79 |
  | AdaRoPE (lr 3e-3) | 77.2 / 67.4 / 55.2 | 15.7 / 14.0 / 13.5 | 1.00 / 1.00 / 0.06 |

  **Test, 3 seeds** (`d1215_darope_temp_yarn`, `..._s1`, `..._s2`): RULER 63.6 ± 0.6 / 55.5 ± 0.7 / 42.0 ± 0.8 at 4k / 8k / 16k
  (@16k by seed 42.9 / 41.3 / 41.8), average 53.7 ± 0.7, PPL 14.5 / 14.1 / 13.1, passkey 1.00 / 0.93 / 0.92.
- [x] **Temperature-only and frequency-only controls (finished 2026-12-16, seed 0, AdaRoPE's lr 3e-3, no sweep).** Test:

  | Trained (tuned-YaRN start) | RULER 4k / 8k / 16k | PPL@16k | Passkey@16k |
  |---|---|---|---|
  | Nothing (tuned YaRN) | 46.0 / 35.0 / 23.9 | 17.3 | 0.77 |
  | Temperature only, 512 (`d1215_temp_only`) | 67.3 / 35.3 / 30.2 | 13.3 | 0.58 |
  | Frequencies only, 16,384 (`d1215_freq_only`) | 61.6 / 48.5 / 49.5 | 13.1 | 0.80 |
  | Both = AdaRoPE, 16,896 (3 seeds) | 74.9 / 66.3 / 57.0 | 12.4 | 0.02 |

  - DaRoPE's gain is not just its temperature: 42.0 vs 30.2 at 16k. But frequencies alone beat DaRoPE with 1/32 of the parameters.
  - Frequencies give most of AdaRoPE's 16k gain; the temperature helps mainly at 4k.
  - Passkey collapses only when both are trained. Temperature-only reaches the same mean τ (0.86) without collapsing.
  - Saved parameters checked: the frozen half did not change. The logged trainable count says 16,896 for both; use 512 and 16,384.
- [x] Baseline config: DaRoPE at init (native L), no training (`darope_init`, train.steps = 0). Finished 2026-12-15 (`d1214_darope_init`).
- [x] Check against the proposal's hypothesis: does it help where AdaRoPE loses (multikey_2 @16k)? **No.** Test, 3 seeds: DaRoPE
  1.7 ± 0.5, AdaRoPE 0.5 ± 0.1, LoRA Q/K 13.4 ± 5.0. 4L and PI prior cannot answer it (they fail the easy needles too).

## 2. Head analysis (done 2026-12-16)

Code and full write-up (`Documentation/head_attention_analysis.md`): branch `feature/head-attention-analysis`. Data on SCC:
`projects/FrozenRoPE/nnandini/{head_attention,reset_val}`. Used in report section 5.2 and Appendix A.

- [x] **Passkey.** Putting the frequencies of layers 8-13 back to tuned YaRN, without retraining, raises AdaRoPE's test passkey@16k from 2%
  to 92% (3 seeds) and costs 0.8 points of RULER@16k (`d1216_reset_s{0,1,2}`, `results/paper/reset_layers_8_13/`). Resetting the
  temperatures leaves it at 0-1%. No smaller block of layers or bands is enough on every seed.
- [x] **Frequencies alone do not collapse:** passkey@16k 80 / 83 / 96% (`d1215_freq_only`, `d1216_freq_only_s{1,2}`).
- [x] **multikey_2.** Heads in layers 11-13 favor the right needle over any single wrong one, but the wrong needles together take 84-98% of
  their attention, in YaRN, AdaRoPE and AdaRoPE with LoRA.
- [ ] Open: why the learned frequencies weaken attention to the key.

## 3. Full fine-tuning fix

The old full-FT arm (`xp_fft_yarn`) trained bf16 weights without fp32 master weights, so only 16–20% of weights ever
changed. It is not a valid top of the comparison yet.

- [x] Rerun with fp32 master weights + bf16 autocast (ported 2026-12-14 into `train.full_ft`), as a new sweep
  `d1214_fft_yarn` (not `xp_fft_yarn`: the pipeline would treat that sweep as finished or refuse the new plan). Code done;
  finished 2026-12-15, lr 1e-5 selected. Test RULER avg / @16k, 3 seeds: 67.3 ± 1.0 / 59.9 ± 1.2 (step 4). **It does not beat LoRA.**
- [ ] **Dropped for the report (2026-12-16; it only concerns the poster and older docs).** Compare old (bf16, invalid) vs new (fp32-master) full FT directly: `xp_fft_yarn` vs
  `d1214_fft_yarn`, same protocol: test RULER (avg + per task/length), passkey, PPL; selected lr; training/val
  curves; share of weights that moved vs base. Says how much the bug cost and whether the old FFT conclusions
  hold (since removed from training_dynamics.md and depth_analysis.md; the poster still has them). Needs the old `results/` JSONs and logs (kept, step 4
  below) and, for the weight-movement part, one old selected `full.safetensors` (keep it until this is done).
- [x] **lr grid 3e-6 / 1e-5 / 3e-5 / 1e-4** (was 1e-5 / 3e-5; queued 2026-12-14). Two arguments pull opposite
  ways. Upward: the bf16 bug froze large weights but gave small ones full updates, and 3e-5 won at the top edge
  every time. Downward: real updates at batch 1 (16k tokens/step, much noisier than the 2e-5 used by
  YaRN/PoSE/LongLoRA at large batch), constant lr and no warmup may forget at 3e-5. Extend to 3e-4 if 1e-4 wins.
  **Val RULER avg / @16k:** 3e-6 63.8 / 55.1, **1e-5 67.7 / 59.4**, 3e-5 66.5 / 58.5, 1e-4 54.6 / 49.6,
  so no 3e-4 run. 1e-5 vs 3e-5 is close (0.9 pts @16k).
  Training is cheap (bf16 run: 19 min on an L40S), so each point costs mostly validation RULER.
  `--train-hours 4` (was 10).
- [x] **Check that weights move (2026-12-16): passed on all 3 seeds of the selected lr.** 100% of attention, MLP and output-head weights
  differ from the base model (93% of all weights; embeddings 49%, likely tokens absent from the training text). After rounding to bf16, the
  precision used for evaluation, 73-75% of attention and MLP weights still differ (66% of all). Relative change 0.6% (attention, MLP).
- [ ] `fft_pos` is optional (not in the trimmed set); if run, it uses xpt3's tuned-YaRN init + pos lr 3e-3.

**Disk (fp32 full FT, per variant ≈ 18 GB):** `full.safetensors` ≈ 6 GB (fp32, was 3 GB in bf16) and
`train_state.pt` ≈ 12 GB (fp32 Adam moments, was 6 GB). One 4-lr sweep ≈ 72 GB, each seed run ≈ 18 GB.
Class project quota 5 TB, ~1.16 TB free on 2026-12-14 (shared with the whole class). Clear in this order:
1. **After a sweep's train stage** (`pipeline status` shows every variant trained): delete every
   `runs/*/train_state.pt`. It is only for resuming; the pipeline skips training when `train_summary.json`
   exists, so a resubmit does not retrain. Saves ~12 GB per variant.
2. **After `select` + test + RULER merge**: delete `full.safetensors` of the non-selected variants (their val
   JSONs stay). Keep the selected variant's `full.safetensors` until MMLU (step 5) and the head analysis are done.
3. **Same for FFT seed runs** after their test: `train_state.pt` right away, `full.safetensors` after MMLU.
4. **Old invalid bf16 FFT sweeps** (shared checkout): `xp_fft_yarn` (17 GB, adithyad's files, so they delete),
   `xp_fft_pos` (adithyad), `xpt3_fft_pos` (ours) → delete `runs/*/{full.safetensors,train_state.pt}`, keep
   `results/` JSONs and `logs/` (old-vs-new comparison, step 3). Keep `xp_fft_yarn`'s selected `full.safetensors`
   until that comparison has measured weight movement. `xpt_*` (empty, cancelled) can go entirely.
5. **Smoke leftovers**: `outputs/smoke_fft32/`, `outputs/sweeps/smoke1214_*`, `results/sweeps/smoke1214_*`;
   scratch `students/fdzeolla/FrozenRoPE_rulercheck/` (7.1 GB) and `FrozenRoPE_valcheck/`.
LoRA / positional-only / DaRoPE runs are MBs, no clearing needed.

## 4. More seeds

All five trained arms have 3 seeds (2026-12-16).

- [x] Seeds 1 and 2 at the selected lr for AdaRoPE, LoRA Q/K, LoRA, full FT (after the fix) and DaRoPE.
  YaRN is training-free: no extra seeds. One sweep per arm and seed (`<prefix>_<arm>_s<seed>`, seed arms in
  `queue_experiment_plan.sh`), no lr sweep and **no RULER validation** (one variant, nothing to select).
  Done: `pos_only`, `lora_qk_yarn`, `lora_all_yarn`, `fft_yarn`, `darope_temp_yarn`, s1 + s2 each.
  Settings: `pos_only` (= `xpt3_pos_only`, lr 3e-3, tuned-YaRN init), `lora_qk_yarn` (3e-4), `lora_all_yarn`
  (3e-4; first queued at 1e-4 by mistake, requeued 2026-12-15). `fft_yarn` (1e-5, confirmed by
  `selection.json`), `darope_temp_yarn` (3e-5).
  DaRoPE: no seeds for the 4L and PI-prior arms (no extension).
  Seed 0 of these arms (except `fft_yarn`) ran on the 2026-12-03 code (adithyad's tree); seeds 1-2 on the current code (changes
  since touch DaRoPE and full FT only). Say so in the report.
- [ ] Report mean ± spread, and recheck the claims that depend on small gaps. Test RULER, 3 seeds (mean ± sample std):

  | Arm | Average | @16k | @16k by seed (0 / 1 / 2) |
  |---|---|---|---|
  | AdaRoPE | 66.0 ± 0.6 | 57.0 ± 0.5 | 57.4 / 57.1 / 56.4 |
  | DaRoPE on tuned YaRN | 53.7 ± 0.7 | 42.0 ± 0.8 | 42.9 / 41.3 / 41.8 |
  | LoRA Q/K | 67.8 ± 0.9 | 60.3 ± 0.8 | 60.2 / 59.5 / 61.2 |
  | LoRA (all layers) | 70.5 ± 2.7 | 62.6 ± 2.9 | 63.2 / 59.5 / 65.2 |
  | Full FT | 67.3 ± 1.0 | 59.9 ± 1.2 | 60.0 / 61.1 / 58.6 |

  AdaRoPE vs LoRA Q/K do not overlap. LoRA has the best mean but the largest spread, so its lead over LoRA Q/K is not secure.
  multikey_2 @16k by seed: AdaRoPE 0.4 / 0.4 / 0.6, DaRoPE 1.2 / 1.6 / 2.2, LoRA Q/K 12.4 / 9.0 / 18.8, LoRA 24.0 / 8.4 / 35.8,
  full FT 5.8 / 16.6 / 6.2. AdaRoPE passkey@16k: 0.06 / 0.01 / 0.01.
  **AdaRoPE stopped at step 100** (`d1214_pos_only_s{1,2}_snap_s100`, seed 0 in the shared checkout; test, seeds 0 / 1 / 2): RULER@16k
  56.1 / 56.5 / 56.8, passkey@16k 0.78 / 0.29 / 0.79. RULER is nearly all there, but early stopping saves passkey on 2 of 3 seeds only.

## 5. MMLU (forgetting check)

A check of our "frozen weights = no forgetting" claim, not a result in itself.

- [x] Code (2026-12-14): `posext/eval/shortctx.py` + `bash scripts/scc/pipeline.sh shortctx <sweeps>`
  (MMLU 5-shot cloze `mmlu_continuation`, `acc_norm`; HellaSwag/ARC-E/PIQA 0-shot in the same job).
- [x] Run on base (`none`), LoRA, FFT and 1-2 positional arms (best AdaRoPE, yarn). For positional-only
  arms PPL@4k + RULER@4k already cover short context (weights frozen); MMLU matters mainly for RQ4.
  Done 2026-12-16 (acc_norm; trained arms are means of two seeds; ARC-Easy per seed in brackets):

  | | MMLU | HellaSwag | ARC-Easy | PIQA |
  |---|---|---|---|---|
  | Base | 40.1 | 68.4 | 73.6 | 76.0 |
  | Tuned YaRN | 39.2 | 69.1 | 71.6 | 75.7 |
  | AdaRoPE (s1, s2) | 39.9 | 68.8 | 72.7 (72.6 / 72.8) | 75.9 |
  | DaRoPE on tuned YaRN (s0, s1) | 39.5 | 69.1 | 71.9 (72.0 / 71.8) | 75.7 |
  | LoRA Q/K (s1, s2) | 39.5 | 68.8 | 70.0 (70.0 / 70.0) | 75.4 |
  | LoRA (s1, s2) | 39.8 | 68.5 | 70.8 (69.7 / 71.8) | 75.3 |
  | Full FT (s0, s1) | 39.5 | 68.3 | 70.6 (70.5 / 70.7) | 75.5 |

  MMLU, HellaSwag and PIQA barely change. ARC-Easy drops about 3 points for the arms that train weights and 1 for AdaRoPE, the only
  sign of forgetting. Tuned YaRN alone already loses 2, so do not credit the whole drop to weight training.
  **Failed:** `xpt3_pos_only`, `xpt3_lora_qk_pos`, `xpt3_lora_all_pos`. `load_trained` refuses runs saved before
  `darope.length` existed (strict config check). AdaRoPE uses `d1214_pos_only_s1` instead.
- [x] HellaSwag / ARC-E / PIQA (promised in the proposal): run in the same jobs, table above.
