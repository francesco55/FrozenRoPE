# CLAUDE.md — Learned RoPE parameters for context extension (CS599 B1 project)

Read this file and `Documentation/Learning RoPE Parameters for Context Extension.pdf` (the proposal)
before writing code. Reference papers are in `Documentation/papers/`.
The proposal states the research questions; this file states the engineering decisions.

## Project in one paragraph

We extend a **frozen** pretrained LM (OLMo-2-0425-1B, native context L = 4096) to
L' = 16384 by training **only positional parameters** inside RoPE, and compare against
training-free baselines (Position Interpolation, YaRN default and grid-tuned).
RQ1: learned frequency scales (+ per-head temperature) at three granularities.
RQ2: same parameters learned from 4k sequences only, using PoSE position skipping.
**(RQ2 was cut, `Documentation/next_steps_plan.md`; its code and tests stay. RQ2 notes below are historical.)**
RQ3: DaRoPE-style learned slow-band coordinates retrofitted onto the frozen model.
RQ4: add LoRA on W_Q/W_K, then full fine-tuning, to locate the remaining gap.

Team of 3. Compute: Boston University SCC (SGE scheduler, A100/L40S-class GPUs).

## Current phase (2026-12-17)

All experiments are finished and the final report (`report/final/`) is written. What is left is repo cleanup
and merging branches. `Documentation/next_steps_plan.md` is the record of the last experiment rounds.

- **Report names:** AdaRoPE = `learned_freq_temp`, per head, AdaScale, started at tuned YaRN
  (`configs/rq4/pos_only_temp_head_yarn.yaml` + `${TUNED_INIT}` in `queue_experiment_plan.sh`, lr 3e-3). DaRoPE = `darope_temp`
  started at tuned YaRN (`configs/rq3/darope_temp_yarn.yaml`, lr 3e-5). LoRA Q/K, LoRA and full fine-tuning keep tuned YaRN fixed.
- **Frequency-only / temperature-only controls** have no config of their own: they are the AdaRoPE config with the other half's
  gradient clipped to 0 (`train.clip_temp=0` / `train.clip_freq=0`).
- **Results:** `results/paper/` holds only the runs the report uses (`TABLES.md`, `sources.csv`), built and checked by
  `scripts/analysis/paper_results.py` (`--check`). Everything else is on SCC. New pipeline runs write to
  `results/sweeps/` (gitignored). **Never delete anything on SCC.**

## Status and implementation notes

Update this list as steps land.

- [x] 1. uv env (Python 3.11): `pyproject.toml`, `uv.lock`, `requirements.txt` exported via
  `uv export`. Pin verified on the real checkpoint: `uv run python scripts/check_env.py`.
- [x] 2. `posext/models/olmo2_posext.py` + `positional.py`, all seven modes.
- [x] 3. Tests: `uv run pytest` (521 tests collected, 12 opt-in skips, CPU).
  - `tests/test_identity.py`: identity for every mode (default/contiguous/gapped positions,
    lengths 1..L, beyond L, SDPA, KV-cache generation, from_pretrained).
  - `tests/test_positional.py`: slow-band mask, yarn/pi vs stock, config guards, shapes at
    OLMo-2 size, fp32 values, save/reload, gradients, DaRoPE saturation, AdaScale.
  - `tests/test_behavior.py`: trained-like (non-identity) parameters: cached decoding = full
    forward beyond L, exact equivalences (shared a = -ln 4 == PI, constant temperature ==
    doubled scaling, exact AdaScale values), per-layer/per-head isolation and gradients,
    non-reentrant checkpointing, bf16 rotation precision, and the PoSE masking regression.
  - Real checkpoint, opt-in: `POSEXT_REAL_CKPT=1 uv run pytest -m real` (~1 min CPU).
  - FA2 + PoSE GPU test: moot since RQ2 was cut.
- [x] 4. `posext/models/build.py`: `load_model` (checks model facts for OLMo-2-1B),
  `freeze_backbone`, `count_parameters` / `log_parameter_counts`,
  `enable_gradient_checkpointing` (non-reentrant), `save_positional` / `load_positional` /
  `load_trained`. A run is saved as `positional.safetensors` + `positional_config.json`
  (base model, posext config, extras), kilobytes not GBs; loading is strict (config, keys
  and shapes must match). Tests: `tests/test_build.py`; real-checkpoint counts 64 / 16,896 /
  524,544 in `test_real_checkpoint.py`.
- [x] 5. `posext/data/`: `pg19.py` (`load_pg19_chunks(split, seq_len, max_sequences=...,
  max_chunks_per_book=..., seed=...)`: shuffled books, non-overlapping chunks within one book,
  tail dropped, cached), `pose.py` (`pose_position_ids`), `collate.py` (`Collator` for the
  `long` / `pose` regimes; always passes labels and an all-ones attention mask). Tests:
  `tests/test_data.py` (offline fakes) + opt-in real data: `POSEXT_NETWORK=1 uv run pytest -m network`.
- [x] 6. `posext/train.py` + `posext/config.py` + `posext/loss.py` (chunked CE) +
  `configs/rq1/*.yaml` + `configs/smoke.yaml`. Resume via
  `train_state.pt`; per-group grad clip for freq vs temperature.
- [x] 7. `posext/eval/ppl.py`, `passkey.py`, `shortctx.py` (lm-eval), `ruler.py`
  (`setup` / `prepare` / `run` / `score`; RULER's data + scoring, our inference; see notes).
  Shared loading + greedy generation: `posext/eval/common.py`. Tests: `tests/test_ruler.py`.
  - Short-context retention (2026-12-14, `shortctx.py`): MMLU 5-shot in cloze form
    (`mmlu_continuation`; letter form is near chance at 1B) + HellaSwag/ARC-E/PIQA 0-shot, headline
    `acc_norm`, group scores recomputed size-weighted (lm-eval's MMLU group aggregates `acc` only).
    In-memory model via `load_eval_model` + lm-eval `HFLM` (LoRA/FFT/training-free, no export),
    `max_length` 4096. Pipeline: `pipeline.sh shortctx <sweeps>` (one job per sweep, selected
    variant, datasets fetched on the login node, jobs offline) -> `test_shortctx_<v>.json`.
    A forgetting check (mainly RQ4), not context extension. Tests: `test_shortctx.py`, `test_pipeline.py`.
  - RULER speedups (2026-12-02, opt-in, README "Faster RULER"): `--max-batch-tokens` (left-padded,
    length-sorted batches; `greedy_generate_batch` switches AdaScale to `positions` during the
    call, because `cache_position` counts pads; exact vs batch 1 in fp32 for every mode, tested).
    bf16 check done (next bullet): accurate but not faster, so off. `--max-new-tokens` is a protocol change (team decision; 64
    costs <= 0.6 pts on 8-task averages of cached runs). Prediction `.meta.json` now carries a
    model fingerprint + token budget (older files accepted once). Pipeline:
    `--ruler-max-batch-tokens`, `--ruler-max-new-tokens`, `--ruler-split-tasks` (length x task array).
  - Batching checked in bf16 on SCC (2026-12-02, jobs 9074796/97): scores equal within noise, **no
    speedup** (1,237 vs 1,260 s per 1,200 samples), so it stays off. bf16 greedy decoding is not
    string-reproducible even at batch 1 (~57-61% identical predictions between runs): compare
    RULER runs by score, never by exact predictions. Fingerprint hashes every top-level
    `*.safetensors` of a run (RQ4 LoRA / full-FT weights), positional-only fingerprints unchanged.
  - Pipeline additions (2026-12-02): `--ruler-val` (RULER validation,
    2,400 samples, per variant in the variant job) + `--metric ruler` (val RULER avg @16k),
    `--test-ppl-max-sequences`; `train_summary.json` `cost` block (GPU-hours over resumes,
    steady s/step, tokens, mode, trainable params, GPU); `env.sh` `POSEXT_SHARED_ROOT` (auto in
    `projects/FrozenRoPE/`), `.qsub` default root = submitting checkout;
    `scripts/scc/queue_experiment_plan.sh` (all arms);
    `posext/tradeoff.py` (retrieval vs trainable params / GPU-hours table + plot). Tests:
    `test_pipeline.py`, `test_train.py`, `test_ruler.py`, `test_tradeoff.py`.
  - RULER depth analysis (2026-12-03, `posext/eval/ruler_depth.py`, README "RULER by depth"):
    accuracy by gold-needle depth (Wilson CIs) + wrong-answer kinds (distractor copy with source
    depth / needle offset vs a uniform-random-distractor baseline, query/needle key repeats,
    hallucinated, no value). Single-answer NIAH tasks only; depth in tokens within the context
    (agrees with RULER's `token_position_answer` within 0.5 pts). Written by `ruler_merge` as
    `test_ruler_depth_<v>.json`; backfill `pipeline ruler_depth <sweeps>`. Tests: `test_ruler_depth.py`.
  - Passkey depth analysis (2026-12-03, `posext/eval/passkey_depth.py`, README "Passkey by depth"):
    from saved `test_passkey_*.json` details, accuracy by length x depth (Wilson CIs), share of wrong
    answers per cell, and wrong-answer kinds (near miss: dropped/added/substituted digit or key
    fragment; other number; filler incl. broken filler; other text). All-correct models are skipped.
    Not a pipeline stage. Tests: `test_passkey_depth.py`.
- [x] 8. `posext/baselines/yarn_grid.py` (val PPL @16k + val passkey → combined z-score).
- [x] 9. `scripts/scc/{train,eval,yarn_grid}.qsub` (ready to use, for one-off jobs) + README run instructions.
  RQ4 LoRA: `posext/rq4.py` + `configs/rq4/` (peft on W_Q/W_K; `uv sync --extra lora`).
  Full backbone FT (`train.full_ft`): **fp32 master weights + autocast to `dtype`** (2026-12-14,
  ported from `feat/rq4-full-ft`; `train.master_dtype` / `autocast_context`). Before this, AdamW
  updated bf16 weights directly and steps were rounded away for |w| > lr·2^8 (only 7-20% of linear
  weights moved): FFT runs without `"master_dtype": "float32"` in `positional_config.json` are
  invalid; `load_trained` refuses them (override: `POSEXT_ALLOW_INVALID_FFT=1`, e.g. for the old-vs-new
  comparison). `full.safetensors` is now fp32 (~6 GB). Tests: `tests/test_full_ft.py`.
  - Overnight pipeline: `scripts/scc/pipeline.sh <config> --sweep key=v1,v2` (`posext/pipeline.py`,
    `scripts/scc/sweep_stage.qsub`): train array -> val PPL/passkey -> select -> test PPL/passkey +
    RULER (array, one job per length) -> merge, chained with `-hold_jid`. Baselines (none/pi/yarn)
    use the same call (no training; eval flags checked against the config). Tests:
    `tests/test_pipeline.py`. README has the smoke-run recipe.
  - Training curves: `uv run --with matplotlib python -m posext.plot_training outputs/sweeps/<...>`
    (`posext/plot_training.py`, parses the `step k/N loss=...` log lines; matplotlib not a dependency).
    Tests: `tests/test_plot_training.py` (plot test runs only with `--with matplotlib`).
  - In-training validation (2026-11-30): `val:` config section (`posext/config.py` `ValConfig`,
    off by default; on in the learned RQ1 configs: every 100 steps, val NLL @4k/16k on 8 seqs,
    val passkey @16k, 30 prompts; measured 28-30 s/round on an L40S, SCC job 9042021, 2026-11-30,
    no extra GPU memory). `train.py` writes `val_history.jsonl` (on resume, rounds after
    the checkpoint step are dropped), `snapshots/step_<k>/`, `val step k/N ...` log lines; plotted
    as `validation.png`. `run_validation` restores train mode and the RNG (`fork_rng`): the eval
    DataLoader draws from the global RNG and would otherwise reshuffle training data (tested).
    Learned RQ1 configs are one epoch (`max_sequences` = `steps` = 500). Sweep selection ranks on
    passkey at 16k (`plan.selection.passkey_length`; older plans keep all-length passkey).
    **Selection default:** val passkey@16k (`--metric passkey`). Combined NLL+passkey z-score
    remains available via `--metric combined` (weights still configurable).
    Why: val PPL did not predict 16k passkey in the RQ1 sweeps (best-NLL run: 0.14 at 16k; two
    runs 0.04 NLL apart: 0.10 vs 0.98), and repeating 100 chunks x5 showed no memorization.
    Tests: `tests/test_train.py`.

Notes for the remaining steps:
- **All positional parameters live in one module, `model.model.posext`** (`PositionalEncoding`).
  Freeze everything else; save/load only `posext.*`. Attention layers reach it through a
  plain attribute (`_posext`), not a submodule, so it is registered once.
- **Positional params stay float32, values exact,** even when the model is bf16:
  `PositionalEncoding._apply` keeps the original fp32 tensors and restores them after `.to()`
  (casting to bf16 and back would report float32 but lose precision; tests check values),
  and `post_init` sets `_keep_in_fp32_modules_strict = ["posext"]` for
  `from_pretrained(dtype=bf16)` (the non-strict list only covers fp16). It is set per
  instance and only when posext has parameters, because HF rejects listed modules that own
  none (modes `none`/`pi`/`yarn`).
- **Gradient checkpointing must use `use_reentrant=False`.** With a frozen backbone the layer
  inputs don't require grad, so reentrant checkpointing gives `posext` no gradients, silently.
- **Identity tolerances (fp32):** all modes exact except DaRoPE, ~3e-7 on the tiny model and
  ~2e-4 on the real model (logits ~25), from the 0.5 position offset. `darope.eps` must be
  < 0.5/L (enforced in code).
- **Stock YaRN cross-check:** `Olmo2Config` rejects `rope_scaling` with keys beyond
  `type`/`factor`; set `config.rope_scaling = {...}` after construction. Our `yarn` and `pi`
  modes match stock YaRN / linear scaling exactly.
- **Per-head modes assume no GQA** (true for OLMo-2-1B; code raises otherwise).
- **Gapped `position_ids` and packed-sequence detection (fixed in the model).** In
  transformers 4.57.1, when there is no `attention_mask` and no KV cache (e.g. training, where
  gradient checkpointing turns the cache off), mask creation treats every jump in
  `position_ids` as the start of a new packed sequence, for every attention backend. PoSE
  chunks would then be masked off from each other. `Olmo2PosExtModel.forward` therefore
  defaults to an all-ones `attention_mask` in that case (we never pack sequences). Regression
  tests in `tests/test_behavior.py` fail without this. Stock OLMo-2 has the same behaviour, so
  compare against stock with an explicit all-ones mask when the cache is off.
- **FlashAttention-2** has a separate packed-sequence path keyed on `position_ids` (new
  sequence at every position 0, batch size 1). PoSE ids start at 0 exactly once, so it should
  be fine, and with the all-ones mask FA2 may take its masked path instead. Unverified
  (only matters for PoSE, i.e. RQ2, which was cut).
- **PG-19 source: the `emozilla/pg19` Parquet mirror** (`deepmind/pg19` needs a loading
  script that `datasets` >= 4 refuses to run). Validation (50) and test (100) are complete and
  checked on load; train has 13,684 of 28,602 books (plenty for positional-only training).
  `load_pg19_texts` passes `data_files` for the one split it needs: a plain `load_dataset`
  downloads and converts every split (~18 GB on disk even for the 20 MB test split).
- **Data cache:** chunks are cached as `.pt` files under `$POSEXT_DATA_CACHE` (default
  `./data_cache`, gitignored), keyed by split, length, counts, seed, tokenizer and dataset.
  On SCC, set `POSEXT_DATA_CACHE` and `HF_HOME` to `/projectnb/<project>/...` (home quota).
- **PoSE vs the original:** with 2 chunks we match PoSE's sampling (first piece length uniform
  in [1, ceil(n/2)], skip uniform in [0, L' - n]). PoSE also takes the second piece's *text*
  from later in the document; per this file we keep the text contiguous and only skip
  positions. Revisit if RQ2 results look off.
- **Collator randomness:** PoSE positions come from the collator's own seeded generator; use
  `num_workers=0` (or one collator per worker with distinct seeds).
- The copied model file keeps upstream style (ruff per-file ignores in `pyproject.toml`) so it
  diffs cleanly against transformers 4.57.1's `modeling_olmo2.py`.
- **RULER = RULER's data and scoring, our inference.** RULER (pinned `RULER_COMMIT` in
  `posext/eval/ruler.py`, Apache 2.0) generates the data with its own `prepare.py` (`base`
  template, OLMo-2 HF tokenizer, default task configs); prompts are `input + answer_prefix`,
  greedy, `tokens_to_generate` from RULER (128 for NIAH), batch size 1; scoring is RULER's
  `string_match_all` (copied, attributed). We don't use RULER's inference: the paper's vLLM
  can't run our patched attention, and its HF backend needs a full export per run (no
  training-free modes), loads via `trust_remote_code` + FA2 with a silent fallback, and its
  `evaluate.py` imports NeMo. Validation seed 1234 / 100 samples, test seed 42 (RULER's
  default) / 500 samples (the paper's count). Data: `$POSEXT_DATA_CACHE/ruler/<tokenizer>/`;
  each file has a `.meta.json` (commit, seed, count) that is checked on load, because RULER's
  `prepare.py` keeps any existing file with the right line count and swallows task-script
  errors. `run` is resumable (resubmit after wall time). SCC: `ruler_setup.sh` on a login
  node (internet, ~2 min), `ruler_prepare.qsub` (CPU), `ruler.qsub` (GPU).

## Repository layout

```
posext/
  models/olmo2_posext.py      # copy of transformers' modeling_olmo2.py + our changes
  models/positional.py        # learned-frequency, temperature, DaRoPE modules
  models/build.py             # load pretrained weights, set mode, freeze backbone, save / load runs
  data/                       # pg19.py (chunks), collate.py, pose.py (PoSE, unused since RQ2 was cut)
  config.py  loss.py  train.py  # YAML config, chunked CE, training (positional, LoRA, full FT)
  rq4.py                      # LoRA
  pipeline.py                 # SCC sweeps: train -> select -> test -> RULER -> merge
  eval/                       # ppl, passkey, ruler, shortctx; passkey_depth, ruler_depth
  baselines/yarn_grid.py      # grid search over YaRN settings on a validation split
  tradeoff.py  plot_training.py  plot_positional.py  # tables and plots
configs/                      # one YAML per experiment (rq1, rq3, rq4, baselines; archive/ = old follow-up runs)
scripts/scc/                  # pipeline.sh, queue_experiment_plan.sh, qsub templates
scripts/analysis/             # paper_results.py, training_dynamics.py
results/paper/                # the report's results
report/                       # midway/ and final/ LaTeX
tests/
Documentation/                # proposal, guides, analyses; papers/ holds reference papers
```

## Model facts (verify against the loaded config at runtime; assert them in code)

- `allenai/OLMo-2-0425-1B`: 16 layers, hidden size 2048, 16 query heads and 16 KV heads
  (full multi-head attention, no GQA), head dim 128 (64 rotary bands), RoPE base 500,000,
  max position 4096.
- Band j has θ_j = base^(-2j/head_dim). **Slow bands** are those with wavelength
  2π/θ_j > L. With these settings that is bands 32–63 (half). Compute the mask in code;
  don't hard-code it.
- OLMo-2 applies **QK-norm** (RMSNorm on query and key projections) **before** RoPE.
  Keep that order: our rotation goes after the norm, exactly where stock RoPE is applied.
- OLMo-2 uses **reordered norm** (normalization on the outputs of attention/MLP), so the
  hidden state entering attention is the un-normalized residual stream. Relevant to DaRoPE.

## Key architectural change

In stock Hugging Face OLMo-2, one rotary module computes `cos`/`sin` once per forward
and every layer reuses them. Per-layer and per-head frequencies break this, so each
attention layer must compute its own rotation from **its own parameters and the
`position_ids`**. Implement this inside the attention forward of the copied model file.
Keep using the stock attention backend (SDPA / FlashAttention) after rotation.

Always derive angles from `position_ids` passed into the model (needed for PoSE), never
from `arange(seq_len)`.

## Positional modes (one config field: `pos.mode`)

| mode | what changes | trainable params |
|---|---|---|
| `none` | stock RoPE | 0 |
| `pi` | positions divided by factor s | 0 |
| `yarn` | YaRN frequency ramp + attention factor (settings from config) | 0 |
| `learned_freq` | θ̂ = exp(a)·θ, a init 0; `granularity` ∈ {shared, layer, head} | a |
| `learned_freq_temp` | as above + per-head temperature (`temp.form`: `constant` or `adascale`) | a + temperature params |
| `darope` | slow bands use a learned coordinate (below); fast bands stock | w_h, α_h |
| `darope_temp` | `darope` + per-head temperature (`temp.*`, as above); our variant, not in the paper | w_h, α_h + temperature params |

Parameter shapes: shared `a ∈ R^{64}`; layer `R^{16×64}`; head `R^{16×16×64}`.
Temperature: applied by scaling each head's **queries only** before attention (keys,
values and the attention kernel unchanged). Two forms, selected by `temp.form`:
- `constant`: one `log_tau ∈ R^{16}` per layer, init 0; scale = exp(log_tau_h).
- `adascale` (proposed default, see "Proposed choices"): AdaRoPE's length-dependent form,
  scale λ_h(L) = (1/T_h) · [ln(1 + max(L, L_ref)/L_ref)]^{γ_h}, with learned T_h and γ_h per
  head and `L_ref` a config hyperparameter (`temp.ref_len`, default L = 4096).
  **L is per query, not the whole sequence length** (as in AdaRoPE): the query at index i
  attends causally to i + 1 keys, so L_i = i + 1. A whole-sequence L would make a token's
  output depend on text after it (non-causal) and break KV-cache generation.
  Because of the `max(L, L_ref)`, λ is constant up to L_ref and only varies beyond it.
  Initialize T_h = 1 and γ_h = 0, which gives λ_h = 1 at every length, so the identity
  test still holds. This matches AdaRoPE's initialization.

  **`temp.length_source`: `tokens` | `positions`** (default `tokens`) chooses what i is:
  the token's index in the input (= the number of keys it really attends to) or its
  position id. The two are identical everywhere except PoSE training, so RQ1 training
  and all evaluation are unaffected. Under PoSE they diverge: with 4096 tokens split as
  indices 0–2047 → positions 0–2047 and indices 2048–4095 → positions 10000–12047, the token
  at index 3000 has L = 3001 under `tokens` (below L_ref, λ flat) but L ≈ 10951 under
  `positions` (λ grows as if at ~11k, although only 3001 keys are present).
  Consequence for RQ2: with `tokens`, L never exceeds 4096 during PoSE training, so the
  growth term is the constant ln 2 and λ_h = (ln 2)^{γ_h} / T_h. γ_h still gets a gradient,
  but only as a **second constant scale, redundant with T_h** (its gradient is an exact
  multiple of T_h's; tested in `test_positional.py`). It learns nothing about length, yet
  whatever value it drifts to sets how λ grows at real 16k lengths during evaluation. The
  drift has a fixed direction: because ln(ln 2) < 0, wanting sharper attention in training
  pushes γ_h negative, which then makes attention at 16k *flatter* than at 4k
  (λ(16k)/λ(4k) = (ln 5 / ln 2)^{γ_h} < 1), the opposite of what dilution needs. That makes "temperatures cannot
  be learned from short sequences" largely true by construction, not an empirical finding.
  With `positions`, γ_h does get a length-dependent gradient, but from a mismatched
  signal (16k-like positions, 4k-key softmax); whether it transfers to real 16k inputs is
  the actual test. **Run RQ2 with both settings and report the difference**: `tokens` as
  the by-construction baseline, `positions` as the real test of the hypothesis.
  (Minor: in batched generation with left padding, the token index counts pad tokens;
  `positions` is correct there. Evaluation should use batch size 1 or `positions`.)

Optional field `pos.init_from_yarn: bool` (default false) initializes `a` from YaRN's
frequencies (settings from `pos.yarn`) instead of 0, to compare against AdaRoPE's initialization.
For `learned_freq_temp` it also starts the temperature at YaRN's attention scaling
(team decision 2026-11-12): YaRN multiplies cos/sin by f, i.e. logits by f², so
`log_tau = ln f²` (constant) or `tau = 1/f²`, `gamma = 0` (AdaScale), and the model equals
`yarn` mode exactly at step 0 (tested). `learned_freq` has no temperature, so there it sets
the frequencies only.

### DaRoPE coordinate

For each layer and head, on slow bands only, replace position m with
`c_h(x_m) = L · sigmoid(w_hᵀ x̃_m + α_h · β_m)`, `β_m = logit((m + 0.5) / L)`,
where `(m + 0.5) / L` is clipped to `[ε, 1 − ε]` so positions ≥ L saturate.
Angle on slow band j becomes `c_h(x_m) · θ_j`; queries and keys use the coordinate of
their own token. Init `w_h = 0`, `α_h = 1` so that inside L the coordinate equals m + 0.5
(the constant offset cancels in relative angles). `x̃_m` is the attention input hidden
state; because OLMo-2's residual stream is un-normalized, apply a parameter-free RMS
normalization to x before the projection (make this a config flag, default on).
Parameters per head: 2048 + 1, ≈ 525k total.

`darope.length` (default None = native L) sets the L of the coordinate. With 4L = 16384,
positions up to 16k stay distinct and the model equals stock RoPE at init up to 16k (the
"learned interpolation" reading); with native L, everything past 4k saturates on slow bands
("clamp + content"). For `darope_temp`, `init_from_yarn` sets only the temperature (YaRN's f²);
the coordinate stays at its DaRoPE init. `train.steps: 0` saves the initial parameters, so
untrained DaRoPE runs through the normal pipeline (`configs/rq3/darope_init.yaml`).
**Final RQ3 result (2026-12-16): the report uses `darope_temp_yarn`** (`prior_length` 4L, `fast_bands: yarn`, f² temperature; lr 3e-5,
3 seeds). Test RULER@16k 42.0 ± 0.8 (tuned YaRN 23.9, AdaRoPE 57.0), PPL@16k 13.1, passkey@16k 92%. The variants below failed
and are in the report's appendix only. How we got there:
RQ3 arms (2026-12-14): 4L was first the main setting. On a frozen backbone the
native-L coordinate barely trains past 4k (dc/d(w·x̃) ≈ 0.04 there vs ~1000 mid-window at α = 1),
so it reduces to a clamp. Swept over lr 3e-4/1e-3/3e-3: `darope_4L` and `darope_temp_4L` (f² init).
Alternatives (not ablations) at darope_temp_4L's selected lr only (`DAROPE_TEMP_LR` in
`scripts/scc/queue_experiment_plan.sh`): `darope_temp_native` (native L). `darope_init` (native L) is the untrained baseline.
**4L result (2026-12-15, d1214):** the 4L arms do not extend context (passkey@16k 0, val PPL@16k
>= 62, PPL@4k 31-319 rising with lr). α stays ≈ 1 (Adam moves it at most lr·steps); only w moves,
and w·x̃ jitters each token's slow-band coordinate (also inside 4k). A coordinate spanning [0, 4L]
puts slow bands at unseen angles (what the paper's bound avoids), and σ(α·logit p) cannot express
a uniform compression (endpoints fixed; α < 1 stretches early positions). `darope_temp_4L_tau1` was
dropped. **`darope.prior_length` P** (default None = L): β = logit((m + 0.5)/P). `darope_pi` /
`darope_temp_pi` use L = 4096, P = 16384: the coordinate stays in the trained range (the paper's
bound) and starts at (m + 0.5)/4 = PI ×4 on slow bands, fast bands stock. Swept lr 1e-4/3e-4/1e-3;
`darope_pi_init` is its untrained baseline. `prior_length` is left out of the saved config when
None, so earlier runs still load.
**`darope.fast_bands`** (`stock` default | `yarn`, fixed, not trained; left out of the saved config when
`stock`): the PI-prior arms start with a 4x frequency jump at band 31/32 (val PPL@4k 153-186 untrained),
which a frozen model cannot absorb and training only partly repairs. `yarn` uses YaRN's ramp (`pos.yarn`) on
the fast bands, so `darope_temp_yarn` equals tuned YaRN at init (PPL@4k 17.2; baseline = `yarn_tuned`).
Code requires YaRN to scale every slow band by L/P. Swept lr 1e-5/3e-5/1e-4/3e-4.

## Freezing

`requires_grad=False` on every original parameter; only positional parameters train.
Gradients still flow through all layers, so activation memory ≈ full fine-tuning:
use bf16, gradient checkpointing, and FlashAttention/SDPA. Log the trainable-parameter
count at startup and store it with results.

## Data

- **PG-19** (Hugging Face `pg19` or equivalent mirror): train split for training,
  validation split for YaRN grid search and hyperparameter choices, test split only for
  final numbers. Tokenize with the OLMo-2 tokenizer; chunk books into non-overlapping
  sequences of length 4096 / 8192 / 16384.
- **PoSE** (`data/pose.py`): given a 4096-token chunk and target length L', split into
  `n_chunks` (default 2) contiguous pieces with random lengths; first piece starts at
  position 0; each later piece gets a random skip so positions are increasing and the
  last position < L'. Resample per example. Return `position_ids` only — text unchanged.

## Training (`train.py`)

- Objective: next-token cross-entropy on long text (or PoSE-positioned short text).
  Retrieval tasks are **never** used for training.
- Config fields: model, `pos.*`, data regime (`long` | `pose`), target length,
  number of sequences, optimizer (AdamW on positional params only, no weight decay,
  separate gradient clipping), lr, steps, seed, output dir.
- Positional parameters can be finicky: keep them in float32 even if the model runs in bf16.
- Save only the positional parameters plus the config, not the full model (LoRA runs add the adapters, full FT the fp32 weights).
- LoRA adapters take the model's dtype, so they train in bf16 (the report's LoRA runs did), unlike the positional parameters.

## Evaluation

- `eval/ppl.py`: PG-19 test perplexity at 4k, 8k, 16k.
- `eval/passkey.py`: synthetic passkey retrieval (repeated filler text with a random
  5-digit key at controlled depths), accuracy over lengths 4k–16k and depths 0–100%.
  Generate validation and test prompts with different seeds.
- `eval/ruler.py`: NVIDIA RULER (Hsieh et al., 2024) at 4k/8k/16k. Default tasks: the 8
  needle-in-a-haystack variants (team decision 2026-11-11); variable tracking (`vt`) and the
  other RULER tasks are available via `--tasks`.
- `eval/shortctx.py`: MMLU, HellaSwag, ARC-Easy, PIQA via `lm-evaluation-harness`.
- RQ3 extra probe: key–value recall with many competing pairs (not implemented; dropped).
- All results are written as JSON keyed by config name and seed.

## Baselines

- Untouched model (`none`), `pi`, `yarn` default, `yarn` grid-tuned.
- `baselines/yarn_grid.py`: grid over `factor` {4, 6, 8}, `beta_fast` {8, 16, 32, 64},
  `beta_slow` {0.5, 1, 2}, `attention_factor` {1.0, 1.1, 1.2, 1.3}; score on the PG-19
  **validation** split + validation passkey prompts with one fixed combined score.
- DaRoPE at initialization (no training) is itself a baseline for RQ3.

## Testing (required)

- `tests/test_identity.py`: for modes `learned_freq` (all granularities, a = 0),
  `learned_freq_temp` (log τ = 0) and `darope` (w = 0, α = 1), logits must match the stock
  Hugging Face OLMo-2 on random inputs of length ≤ 4096 (tolerance appropriate to dtype;
  run in float32 for the test). Also test with non-contiguous `position_ids`.
- Test that only positional parameters have `requires_grad=True`.
- Test the PoSE generator: increasing positions, first = 0, max < L', correct length.
- Test the slow-band mask against the formula.
- Tests must run on CPU with a tiny randomly initialized OLMo-2 config, plus one
  optional GPU test with the real checkpoint.

## SCC

`scripts/scc/*.qsub` are filled in (project `cs599b1`, `gpu_c=8.0`, `gpu_memory`, no GPU-type
pin: GPU-hours are not a figure axis). Experiments go through `scripts/scc/pipeline.sh` /
`queue_experiment_plan.sh` (README). Check flags against BU SCC documentation rather than guessing.

## Conventions

- Python 3.10+, type hints, small functions, no notebooks in the main package.
- Every experiment is reproducible from its YAML config + seed.
- Log to Weights & Biases (team project) with a `--no-wandb` flag.
- Attribute any code copied from other repos (transformers, PoSE, YaRN) in file
  headers and check their licenses.

## Proposed choices (follow by default, but evaluate as we go)

These are the team's current suggestions, not settled decisions. Implement them as the
default, keep the alternative available behind a config flag or a clearly isolated
change, and flag in the README or PR description if something argues against them.

- **Pin `transformers==4.57.1`.** This is the version AdaRoPE's code requires, so copying
  `modeling_olmo2.py` from it makes porting AdaRoPE's modules straightforward. Before
  committing, confirm that this version's OLMo-2 implementation loads
  `allenai/OLMo-2-0425-1B` correctly and works with our evaluation tools; if it doesn't,
  propose a different pin and explain why.
- **Use AdaRoPE's length-dependent temperature (AdaScale) as the default `temp.form`.**
  It makes the RQ1 comparison with AdaRoPE faithful. Keep `constant` as a simpler
  alternative; we will compare the two empirically and may switch.

## Things to verify (don't assume)

- That the proposed `transformers` pin (above) works for OLMo-2, our tests and evaluation tools.
- Whether stock `transformers` YaRN `rope_scaling` works for OLMo-2 (useful as a
  cross-check for our own `yarn` mode).
- Released code (as of early Nov 2026):
  - **AdaRoPE:** `github.com/Outsider565/AdaRoPE` (Apache 2.0). `src/adarope/modules.py` holds
    AdaFreq and AdaScale; `modeling_adarope.py` is a Llama implementation only. Port the
    modules into our OLMo-2 attention rather than using their model class; attribute in
    file headers. The repo is early (single commit) and has no context-extension training
    code, so its training setup is not available to copy.
  - **LeRoPE, DaRoPE:** no public code found; implement from the papers. Re-check before
    the RQ3 runs.
- Reference repos worth reading: `dwzhu-pku/PoSE` (position skipping, training loop),
  `jquesnelle/yarn` (PI/YaRN, passkey and perplexity scripts), NVIDIA `RULER`.
