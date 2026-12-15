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
| 1 | **A fair accuracy-vs-trainable-parameters comparison for context extension:** 0 → 17K → ~525K → 1M → 6M → 1.5B parameters, same data, same model, same selection rule. Prior work compares methods under different data and training budgets. | Mostly done. Needs DaRoPE, the full fine-tuning fix and more seeds (steps 1, 3, 4). | Full fine-tuning becomes a valid top end, and the gaps hold up across 3 seeds. |
| 2 | **DaRoPE added to an existing pretrained model.** It has only been trained from scratch so far, and this gives a point between AdaRoPE and LoRA Q/K. | Planned (step 1) | Any clear result counts, including a negative one. The proposal's hypothesis: it helps with distractors (multikey_2), where AdaRoPE fails. |
| 3 | **Where extension with positional parameters alone stops working, and why:** a head-level explanation of what still needs W_Q/W_K to change. | Planned (step 2; hypothesis is still a TODO) | The heads AdaRoPE changes overlap with the retrieval heads, and only LoRA Q/K sharpens their attention on the needle. |
| 4 | **Failure analysis:** which wrong needle each method copies (YaRN copies from the end, AdaRoPE from the start), accuracy by needle position, and AdaRoPE's passkey collapse traced to temperature drift that the LM loss favours. | Done. Single seed. | Recheck with the new seeds (step 4). |

Supporting evidence, not contributions on their own: AdaRoPE is better than base at 4k (75.1 vs 72.8) while
YaRN loses short context; the MMLU forgetting check (step 5); the negative results for PoSE (RULER@16k ≈ 0)
and for frequency-only training without temperature.

**Framing:** a small set of positional parameters gets most of the way to LoRA, and we show where and why the
rest needs the weights to change. Contributions 1 and 3 carry that sentence, 2 is a new point in the
comparison, and 4 is the evidence for it. **Risk:** if the head analysis doesn't confirm the hypothesis,
contribution 3 becomes a description of the heads rather than an explanation; contributions 1, 2 and 4 hold
whatever it shows.

## Steps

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
  τ = 1 start (`darope_temp_4L_tau1`, **dropped 2026-12-15**). Main arms queued 2026-12-14 (`d1214_darope_*`); alternatives wait for `DAROPE_TEMP_LR`.
- [x] **4L result (2026-12-15):** no extension. Passkey@16k 0 in all six runs, val PPL@16k ≥ 78, and PPL@4k rises
  with lr (30 / 100 / 290). α stays ≈ 1; only w moves, so w·x̃ jitters slow-band coordinates, inside 4k too.
  Why: a [0, 4L] coordinate puts slow bands at unseen angles (the paper's bound exists to avoid this), and
  L·σ(α·logit p) cannot compress positions uniformly (endpoints pinned; α < 1 stretches early positions).
  Untrained native-L clamp (`darope_init`): val PPL 15.3 / 61.7 / 191 at 4k / 8k / 16k.
- [ ] **PI-prior DaRoPE (code 2026-12-15, not queued):** `darope.prior_length` P; `darope_pi` and `darope_temp_pi`
  (L = 4096, P = 16384: bounded like the paper, init = PI ×4 on slow bands), lr 1e-4/3e-4/1e-3, plus
  `darope_pi_init` (untrained). Queue: `PREFIX=d1215 ONLY=d1215_darope_pi,d1215_darope_temp_pi,d1215_darope_pi_init`.
- [x] Baseline config: DaRoPE at init (native L), no training (`darope_init`, train.steps = 0). Queued 2026-12-14 (`d1214_darope_init`).
- [ ] Check against the proposal's hypothesis: does it help where AdaRoPE loses (multikey_2 @16k: 0.4 vs LoRA 24)?

## 2. Head analysis

- [ ] **TODO: write the hypothesis.** Candidate (proposal RQ4): changing positions alone cannot teach a head
  to pick one key out of 16k, so retrieval needs W_Q/W_K to change.
- [ ] Find the retrieval heads in the base model (method of Wu et al. 2024, as in AdaRoPE).
- [ ] Do the heads AdaRoPE changed most (per-head Δa, temperature) overlap with the retrieval heads?
- [ ] Attention on the gold needle vs distractors in those heads: base / YaRN / AdaRoPE / LoRA Q/K / DaRoPE.
- Scope: test one hypothesis, not a survey of what heads do. AdaRoPE already identifies retrieval heads; ours
  compares across methods trained on the same data.

## 3. Full fine-tuning fix

The current full-FT arm trains bf16 weights without fp32 master weights, so only 16–20% of weights ever
changed. It is not a valid top of the comparison yet.

- [x] Rerun with fp32 master weights + bf16 autocast (ported 2026-12-14 into `train.full_ft`), as a new sweep
  `d1214_fft_yarn` (not `xp_fft_yarn`: the pipeline would treat that sweep as finished or refuse the new plan). Queued 2026-12-14.
- [ ] **Compare old (bf16, invalid) vs new (fp32-master) full FT directly:** `xp_fft_yarn` vs
  `d1214_fft_yarn`, same protocol: test RULER (avg + per task/length), passkey, PPL; selected lr; training/val
  curves; share of weights that moved vs base. Says how much the bug cost and whether the old FFT conclusions
  (training_dynamics.md, depth_analysis.md, poster) hold. Needs the old `results/` JSONs and logs (kept, step 4
  below) and, for the weight-movement part, one old selected `full.safetensors` (keep it until this is done).
- [ ] **lr grid 3e-6 / 1e-5 / 3e-5 / 1e-4** (was 1e-5 / 3e-5; queued 2026-12-14). Two arguments pull opposite
  ways. Upward: the bf16 bug froze large weights but gave small ones full updates, and 3e-5 won at the top edge
  every time. Downward: real updates at batch 1 (16k tokens/step, much noisier than the 2e-5 used by
  YaRN/PoSE/LongLoRA at large batch), constant lr and no warmup may forget at 3e-5. Extend to 3e-4 if 1e-4 wins.
  Training is cheap (bf16 run: 19 min on an L40S), so each point costs mostly validation RULER.
  `--train-hours 4` (was 10).
- [ ] Check that weights move (diff vs base) before trusting the numbers (`logs/smoke_fft32.sh` does this for
  the smoke run; repeat on the selected variant).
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

Every headline number is from one seed.

- [ ] Seeds 1 and 2 at the selected lr for AdaRoPE, LoRA Q/K, LoRA, full FT (after the fix) and DaRoPE.
  YaRN is training-free: no extra seeds. One sweep per arm and seed (`<prefix>_<arm>_s<seed>`, seed arms in
  `queue_experiment_plan.sh`), no lr sweep and **no RULER validation** (one variant, nothing to select).
  Ready now: `pos_only` (= `xpt3_pos_only`, lr 3e-3, tuned-YaRN init), `lora_qk_yarn` (3e-4), `lora_all_yarn`
  (3e-4; first queued at 1e-4 by mistake, requeued 2026-12-15). FFT and DaRoPE wait for their selected lr (`FFT_LR`, `DAROPE_LR`, `DAROPE_TEMP_LR`).
  Seed 0 of these arms ran on the 2026-12-03 code (adithyad's tree); seeds 1-2 on the current code (changes
  since touch DaRoPE and full FT only). Say so in the report.
- [ ] Report mean ± spread, and recheck the claims that depend on small gaps (AdaRoPE vs LoRA Q/K at 16k).

## 5. MMLU (forgetting check)

A check of our "frozen weights = no forgetting" claim, not a result in itself.

- [x] Code (2026-12-14): `posext/eval/shortctx.py` + `bash scripts/scc/pipeline.sh shortctx <sweeps>`
  (MMLU 5-shot cloze `mmlu_continuation`, `acc_norm`; HellaSwag/ARC-E/PIQA 0-shot in the same job).
- [ ] Run on base (`none`), LoRA, FFT and 1-2 positional arms (best AdaRoPE, yarn). For positional-only
  arms PPL@4k + RULER@4k already cover short context (weights frozen); MMLU matters mainly for RQ4.
- [ ] Optional, same call: HellaSwag / ARC-E / PIQA (promised in the proposal, never run).
