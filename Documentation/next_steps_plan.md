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
| 1 | **A fair accuracy-vs-trainable-parameters comparison for context extension:** 0 → 17K → ~525K → 1M → 6M → 1.5B parameters, same data, same model, same selection rule. Prior work compares methods under different data and training budgets. | Mostly done. AdaRoPE and LoRA Q/K have 3 seeds; LoRA, full FT and PI-prior DaRoPE running (steps 1, 3, 4). | Full fine-tuning becomes a valid top end, and the gaps hold up across 3 seeds. |
| 2 | **DaRoPE added to an existing pretrained model.** It has only been trained from scratch so far, and this gives a point between AdaRoPE and LoRA Q/K. | 4L: negative result. PI prior: broken start, validation finishing. On tuned YaRN (`darope_temp_yarn`): queued (step 1). | Any clear result counts, including a negative one. The proposal's hypothesis: it helps with distractors (multikey_2), where AdaRoPE fails. |
| 3 | **Where extension with positional parameters alone stops working, and why:** a head-level explanation of what still needs W_Q/W_K to change. | Planned (step 2; hypothesis is still a TODO) | The heads AdaRoPE changes overlap with the retrieval heads, and only LoRA Q/K sharpens their attention on the needle. |
| 4 | **Failure analysis:** which wrong needle each method copies (YaRN copies from the end, AdaRoPE from the start), accuracy by needle position, and AdaRoPE's passkey collapse traced to temperature drift that the LM loss favours. | Done. Passkey collapse confirmed on 3 seeds; the rest is single seed. | Recheck with the new seeds (step 4). |

Supporting evidence, not contributions on their own: AdaRoPE is better than base at 4k (75.1 vs 72.8) while
YaRN loses short context; the MMLU forgetting check (step 5); the negative results for PoSE (RULER@16k ≈ 0)
and for frequency-only training without temperature.

**Framing:** a small set of positional parameters gets most of the way to LoRA, and we show where and why the
rest needs the weights to change. Contributions 1 and 3 carry that sentence, 2 is a new point in the
comparison, and 4 is the evidence for it. **Risk:** if the head analysis doesn't confirm the hypothesis,
contribution 3 becomes a description of the heads rather than an explanation; contributions 1, 2 and 4 hold
whatever it shows.

## Steps

Run status below as of 2026-12-15 17:00.

**Where runs go (2026-12-14):** queued from `/projectnb/cs599b1/projects/FrozenRoPE/fdzeolla/FrozenRoPE`
(inside the shared folder, team ACLs, separate from the `xp_*` / `xpt3_*` runs in the shared checkout), one
sweep per arm named with the date it was queued: `PREFIX=d1214` → `d1214_darope_4L`, `d1214_fft_yarn`,
`d1214_pos_only_s1`, ... Keep the same prefix when resubmitting a killed sweep (a new prefix starts over).

Same protocol for every arm: 500 × 16k PG-19, one epoch, lr picked on RULER val @16k, test on RULER (8 NIAH
tasks) + passkey + PPL at 4k/8k/16k.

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
- [ ] **PI-prior DaRoPE (trained 2026-12-15, RULER validation running):** `darope.prior_length` P; `darope_pi` and `darope_temp_pi`
  (L = 4096, P = 16384: bounded like the paper, init = PI ×4 on slow bands), lr 1e-4/3e-4/1e-3, plus
  `darope_pi_init` (untrained). Sweeps: `d1215_darope_pi`, `d1215_darope_temp_pi`, `d1215_darope_pi_init`.
  Review 2026-12-15: the code matches the paper, but the init is broken (val PPL@4k 153, 186 with temperature):
  slow bands ×1/4 next to stock fast bands is a 4x frequency jump. Training mostly repairs it (best: 20.2 / 18.7 at
  4k / 16k vs AdaRoPE 15.7 / 13.5). Lowest lr (1e-4) had the best val PPL. No extra seeds for these arms.
  Val RULER 4k / 8k / 16k so far: `darope_temp_pi` at 3e-4 21.0 / 11.8 / 0.3, untrained 0 / 0 / 0; other lrs running.
  Test RULER: `darope_pi_init` killed 2026-12-15 (val RULER 0 at every length, no test RULER numbers); `darope_pi` on hold
  (job 9245995, `qrls 9245995` to release); `darope_temp_pi` runs to the end as the "no ramp" comparison.
- [ ] **DaRoPE on top of tuned YaRN (`darope_temp_yarn`, queued 2026-12-15 16:59, train job 9253014):** `darope.fast_bands: yarn`
  puts YaRN's fixed ramp on the fast bands, so the untrained model is tuned YaRN (val PPL@4k 17.2). lr 3e-5/1e-4/3e-4
  (add 1e-5 if 3e-5 wins). Baseline: `yarn_tuned`; compare with AdaRoPE. Sweep: `d1215_darope_temp_yarn`.
- [x] Baseline config: DaRoPE at init (native L), no training (`darope_init`, train.steps = 0). Finished 2026-12-15 (`d1214_darope_init`).
- [ ] Check against the proposal's hypothesis: does it help where AdaRoPE loses (multikey_2 @16k: 0.4 vs LoRA 24)?
  4L: no (0). PI prior and `darope_temp_yarn`: pending.

## 2. Head analysis

- [ ] **TODO: write the hypothesis.** Candidate (proposal RQ4): changing positions alone cannot teach a head
  to pick one key out of 16k, so retrieval needs W_Q/W_K to change.
- [ ] Find the retrieval heads in the base model (method of Wu et al. 2024, as in AdaRoPE).
- [ ] Do the heads AdaRoPE changed most (per-head Δa, temperature) overlap with the retrieval heads?
- [ ] Attention on the gold needle vs distractors in those heads: base / YaRN / AdaRoPE / LoRA Q/K / DaRoPE.
- Scope: test one hypothesis, not a survey of what heads do. AdaRoPE already identifies retrieval heads; ours
  compares across methods trained on the same data.

## 3. Full fine-tuning fix

The old full-FT arm (`xp_fft_yarn`) trained bf16 weights without fp32 master weights, so only 16–20% of weights ever
changed. It is not a valid top of the comparison yet.

- [ ] Rerun with fp32 master weights + bf16 autocast (ported 2026-12-14 into `train.full_ft`), as a new sweep
  `d1214_fft_yarn` (not `xp_fft_yarn`: the pipeline would treat that sweep as finished or refuse the new plan). Code done;
  all 4 lrs trained 2026-12-15, 3 of 4 validated; selection ~17:30, then test and MMLU start on their own.
- [ ] **Compare old (bf16, invalid) vs new (fp32-master) full FT directly:** `xp_fft_yarn` vs
  `d1214_fft_yarn`, same protocol: test RULER (avg + per task/length), passkey, PPL; selected lr; training/val
  curves; share of weights that moved vs base. Says how much the bug cost and whether the old FFT conclusions
  (training_dynamics.md, depth_analysis.md, poster) hold. Needs the old `results/` JSONs and logs (kept, step 4
  below) and, for the weight-movement part, one old selected `full.safetensors` (keep it until this is done).
- [ ] **lr grid 3e-6 / 1e-5 / 3e-5 / 1e-4** (was 1e-5 / 3e-5; queued 2026-12-14). Two arguments pull opposite
  ways. Upward: the bf16 bug froze large weights but gave small ones full updates, and 3e-5 won at the top edge
  every time. Downward: real updates at batch 1 (16k tokens/step, much noisier than the 2e-5 used by
  YaRN/PoSE/LongLoRA at large batch), constant lr and no warmup may forget at 3e-5. Extend to 3e-4 if 1e-4 wins.
  **Val RULER avg / @16k:** 3e-6 63.8 / 55.1, **1e-5 67.7 / 59.4**, 3e-5 66.5 / 58.5. 1e-4 still running but far behind
  (4k 62.2, 8k 52.1; val PPL@16k 17.0 vs 13.4), so no 3e-4 run. 1e-5 vs 3e-5 is close (0.9 pts @16k).
  Training is cheap (bf16 run: 19 min on an L40S), so each point costs mostly validation RULER.
  `--train-hours 4` (was 10).
- [ ] Check that weights move (diff vs base) before trusting the numbers (`logs/smoke_fft32.sh` does this for
  the smoke run, passed 2026-12-15: 100% of linear weights moved; repeat on the selected variant).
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

AdaRoPE and LoRA Q/K have 3 seeds; every other trained arm still has one.

- [ ] Seeds 1 and 2 at the selected lr for AdaRoPE, LoRA Q/K, LoRA, full FT (after the fix) and DaRoPE.
  YaRN is training-free: no extra seeds. One sweep per arm and seed (`<prefix>_<arm>_s<seed>`, seed arms in
  `queue_experiment_plan.sh`), no lr sweep and **no RULER validation** (one variant, nothing to select).
  Done (2026-12-15): `pos_only` and `lora_qk_yarn`, s1 + s2. `lora_all_yarn` s1 + s2: trained, tests running or
  queued. `fft_yarn` s1 + s2: queued 16:51 at 1e-5, before the official selection; check that
  `d1214_fft_yarn/selection.json` picks 1e-5, otherwise rerun them.
  Settings: `pos_only` (= `xpt3_pos_only`, lr 3e-3, tuned-YaRN init), `lora_qk_yarn` (3e-4), `lora_all_yarn`
  (3e-4; first queued at 1e-4 by mistake, requeued 2026-12-15). `fft_yarn` (1e-5).
  DaRoPE: no seeds for the 4L and PI-prior arms (no extension).
  Seed 0 of these arms (except `fft_yarn`) ran on the 2026-12-03 code (adithyad's tree); seeds 1-2 on the current code (changes
  since touch DaRoPE and full FT only). Say so in the report.
- [ ] Report mean ± spread, and recheck the claims that depend on small gaps. AdaRoPE vs LoRA Q/K, 3 seeds (mean ± std),
  test RULER @16k: 57.0 ± 0.5 vs 60.3 ± 0.8 (no overlap); average over lengths: 66.0 ± 0.6 vs 67.8 ± 0.9.
  multikey_2 @16k: 0.4 / 0.4 / 0.6 vs 12.4 / 9.0 / 18.8. AdaRoPE passkey@16k: 0.06 / 0.01 / 0.01.

## 5. MMLU (forgetting check)

A check of our "frozen weights = no forgetting" claim, not a result in itself.

- [x] Code (2026-12-14): `posext/eval/shortctx.py` + `bash scripts/scc/pipeline.sh shortctx <sweeps>`
  (MMLU 5-shot cloze `mmlu_continuation`, `acc_norm`; HellaSwag/ARC-E/PIQA 0-shot in the same job).
- [ ] Run on base (`none`), LoRA, FFT and 1-2 positional arms (best AdaRoPE, yarn). For positional-only
  arms PPL@4k + RULER@4k already cover short context (weights frozen); MMLU matters mainly for RQ4.
  Done 2026-12-15 (MMLU acc_norm): base 40.1, yarn_tuned 39.2, LoRA Q/K (seed 1) 39.6. Queued: LoRA (seed 1) and
  FFT (seed 0, waits for select).
  **Failed:** `xpt3_pos_only`, `xpt3_lora_qk_pos`, `xpt3_lora_all_pos`. `load_trained` refuses runs saved before
  `darope.length` existed (strict config check). For AdaRoPE, `d1214_pos_only_s1` can be used instead.
- [ ] HellaSwag / ARC-E / PIQA (promised in the proposal): run in the same jobs, same status.
