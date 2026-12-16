# Handoff: hands-off SCC runs for the experiment plan

> **Outdated (superseded 2026-12-14).** Handoff finished; branches, the shared-checkout path, FFT sizes (now fp32: 6 / 12 GB) and test counts are out of date. Section 3 (shared folder) is still referenced by `scripts/scc/env.sh`. Kept as a record; do not act on it. Current plan: `next_steps_plan.md`.

Status as of 2026-12-02 (updated late 2026-12-02: code items 1-5 and 7 landed, uncommitted, on
`feature/ruler-eval-efficiency`; batching check read; next steps in section 9). Goal: the owners of `feature/rq4-lora` (adithyad, nnandini) can queue
training -> validation -> selection -> test for every arm of `1202ExperimentPlan.md` on SCC with
one command per arm (or one queue script), and collect results without manual steps.

Related docs: `1202ExperimentPlan.md` (the plan), `xaxis_considerations.md` (figure axes),
README "Overnight pipeline" and "Faster RULER".

Legend: **[done]**, **[pending]** (needs work), **[team]** (needs a team decision).

---

## 1. What exists today

- **Pipeline** (`posext/pipeline.py`, `scripts/scc/pipeline.sh`): one call queues
  train array (one task per hyperparameter variant) -> validation PPL + passkey -> `select` ->
  test PPL + passkey -> RULER test array -> merge, chained with `-hold_jid`. Resubmitting the same
  command resumes (training from `train_state.pt`, RULER from its prediction files).
  Training-free baselines (none / PI / YaRN) use the same call.
- **RULER data on SCC [done]** (`/projectnb/cs599b1/students/fdzeolla/posext_data/ruler/allenai--OLMo-2-0425-1B/`):
  - validation: 100 per task per length x 8 NIAH tasks x {4k, 8k, 16k} = **2,400** (seed 1234)
  - test: 500 per task per length = **12,000** (seed 42, RULER's default)
  - validation and test share **no prompts** (checked at every length).
- **RULER speedups [done, branch `feature/ruler-eval-efficiency`, uncommitted]:**
  - `--max-batch-tokens` / pipeline `--ruler-max-batch-tokens`: batched decoding (left padding,
    length-sorted, halves the batch on OOM). Token-identical to batch size 1 in fp32 for every
    positional mode (tests). **Measured in bf16: same scores, no speedup** (section 2), so it
    stays off.
  - `--ruler-split-tasks`: one RULER job per length x task (24) instead of per length (3).
  - Prediction caches carry a model fingerprint + token budget (no silent reuse of old predictions).
  - `ruler compare`: agreement between two prediction dirs.
  - Token budget stays at RULER's **128** (team decision 2026-12-02); `--max-new-tokens` exists
    but is not used.
- **RQ4 code** lives on two branches (not merged): `feature/rq4-lora` (LoRA via peft, plus a
  `full_ft: true` mode) and `feat/rq4-full-ft` (a second full fine-tuning implementation via
  `train.backbone=full`). Neither branch contains checkpoints in git; committed results point to
  runs in a teammate's checkout (`/projectnb/cs599b1/students/nnandini/final-project/FrozenRoPE`,
  not verified).

## 2. Verification (finished 2026-12-02)

| Check | Jobs | Pass criterion | Status |
|---|---|---|---|
| Batched RULER vs batch size 1 (bf16, GPU) | 9074796 (`temp_head_inityarn`), 9074797 (`yarn_tuned`) | batched vs fresh batch-1 agreement about as high as fresh vs cached; no systematic score drop; s/sample and peak memory from the logs | **[done: accurate, little or no speedup]** (table below) |
| Pipeline smoke test with `--ruler-split-tasks --ruler-max-batch-tokens 65536` | 9074798-802 (`smoke_rulercheck`) | 24 RULER array tasks run; merge reports `complete=True`; no tracebacks | **[done: passed]** all stages exit 0, no tracebacks; 24 cells merged, `complete=True` (RULER avg 32.24) |

Batching results (50 samples per task x 8 NIAH x 3 lengths = 1,200 per run):

| | `temp_head_inityarn` (L40S) | `yarn_tuned` (RTX PRO 6000) |
|---|---|---|
| 8-task avg, batch 1 -> 65k budget | 61.75 -> 61.58 (4k / 8k / 16k: -0.06 / -0.06 / -0.37) | |
| mean / max cell score delta vs fresh batch 1: 65k, 131k | -0.17 / 4.0, +0.10 / 2.0 | -0.02 / 3.0, -0.38 / 4.0 |
| identical predictions, batched vs fresh batch 1: 65k, 131k | 87.8%, 86.7% | 60.5%, 60.8% |
| identical predictions, fresh vs cached batch 1 | 92.1% (mean delta -0.04, max 2.5) | 57.2% (mean delta +0.19, max 6.0) |
| wall time for 1,200 samples: batch 1 / 65k / 131k | 1,260 / 1,237 / 1,246 s (1.0x) | 1,194 / 890 / 825 s (1.34x / 1.45x) |
| peak GPU memory at 16k: batch 1 / 65k / 131k | 6.1 / 18.7 / ~32 GB | 6.1 / 17.7 / 32.3 GB |

(One sample = 2 points on a 50-sample cell, so max deltas of 2-6 are 1-3 samples.)

Reading: the "~98% identical" expectation was wrong: bf16 greedy decoding is not
string-reproducible even at batch size 1 (57-92%), so only scores can be compared, and those agree
within noise. Batching saves nothing on the L40S and 25-30% on the RTX PRO 6000, almost all of it
at 4k / 8k; at 16k (most of the cost) ~1.0x (likely: a batch decodes until its slowest row hits
128 tokens, while batch 1 stops each prompt at EOS; 16k prefill is compute-bound anyway).
**Decision proposed: keep batch size 1** (pipeline default unchanged; the queue script passes
no budget). `--ruler-split-tasks` stays: same GPU-hours, shorter wall-clock.

Both run from the scratch copy `/projectnb/cs599b1/students/fdzeolla/FrozenRoPE_rulercheck/`
(outputs in `outputs/check/<model>/` and `outputs/sweeps/smoke_rulercheck/`).

## 3. Shared SCC folder

`/projectnb/cs599b1/projects/FrozenRoPE` **[done: created and permissions set]**

| Who | Access |
|---|---|
| fdzeolla, adithyad, nnandini | read / write / delete, inherited by everything created inside (default ACLs) |
| class (group `cs599b1`) | read-only |
| everyone else | none |

(`ls -l` shows the group as `rws`: that is the ACL mask, the group entry itself is `r-x`.)

### Target layout [done]

```
/projectnb/cs599b1/projects/FrozenRoPE/
  FrozenRoPE/     one shared checkout; runs start here; outputs/ results/ logs/ inside
  posext_data/    PG-19 chunks + RULER data (553 MB)
  RULER/          pinned RULER checkout + essays (4 MB)
  nltk_data/      (64 MB)
  uv_python/      Python used by the venv (89 MB; the venv points to it by absolute path)
  hf_home/        model + dataset cache (23 GB; optional, saves teammates the download)
```

Stays per person (in `students/$USER`): `uv_cache`, `tmp`, triton / cuda / torch caches, wandb.
Not moved: the scratch folders `FrozenRoPE_rulercheck/`, `FrozenRoPE_valcheck/` (delete them).

### Migration status (2026-12-02, late)

| Step | Status |
|---|---|
| `posext_data/`, `RULER/`, `nltk_data/`, `uv_python/` copied | **done**, file counts and bytes match the originals |
| `hf_home/` (23 GB) | **done**, byte count matches; tokenizer loads offline from it |
| Shared checkout `FrozenRoPE/` | **done** on `main` (a3453e7); `core.sharedRepository group`; `origin` = GitHub. `git fetch` / `git pull` work from SCC (fdzeolla's SCC SSH key is on GitHub, 2026-12-02); teammates need their own key to fetch there. The versioning teammate switches it to the combined branch |
| `outputs/` (85 MB), `results/` copied | **done**; every results file also in `main` was identical |
| venv (`uv sync --frozen --all-extras`, copy mode: no hardlinks into a personal cache) | **done** (extras eval, lora, ruler) |
| ACLs reapplied, group set to `cs599b1` (1,402 items were in group `medaihack`) | **done** |
| Checks from the shared checkout: `pytest` (323 passed on `main`), pipeline `--dry-run` ("RULER test data: ready"), RULER validation + test data ready | **done** |
| Each teammate: `git config --global --add safe.directory ...` | pending (teammates) |
| Delete originals in `students/fdzeolla` | after the smoke test (section 2) |

**Until the branch with this work is checked out there,** the checkout's `env.sh` (from `main`)
still uses `students/$USER` paths; the shared data is found only via
`export POSEXT_DATA_CACHE=/projectnb/cs599b1/projects/FrozenRoPE/posext_data POSEXT_RULER_ROOT=/projectnb/cs599b1/projects/FrozenRoPE/RULER`.

### Migration steps

1. Wait until the verification jobs (section 2) finish: they read the current paths.
2. Copy (not move) into the shared folder, e.g.
   `rsync -a /projectnb/cs599b1/students/fdzeolla/posext_data/ /projectnb/cs599b1/projects/FrozenRoPE/posext_data/`
   (same for RULER, nltk_data, uv_python, optionally hf_home).
3. Shared checkout: `git clone` into `projects/FrozenRoPE/FrozenRoPE`, check out the agreed
   branch, `git config core.sharedRepository group`; copy `outputs/` and `results/` from
   `students/fdzeolla/FrozenRoPE/`; rebuild the venv with `uv sync` (do not copy `.venv`: it
   contains absolute paths).
4. Reapply permissions after copying (copying resets them and shrinks the ACL mask):
   ```bash
   R=/projectnb/cs599b1/projects/FrozenRoPE
   find $R -user $USER -exec setfacl -m u:fdzeolla:rwX,u:nnandini:rwX,u:adithyad:rwX {} +
   ```
   Each teammate runs the same line for files they copy in themselves.
5. Each teammate once: `git config --global --add safe.directory /projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE`.
6. Verify: CPU tests in the shared checkout (`uv run pytest -q`), a pipeline `--dry-run`, and
   `ruler_test_ready` (the pipeline prints "RULER test data: ready").
7. Only then delete the originals in `students/fdzeolla`.

## 4. Code changes before handoff

| # | Item | Owner | Status |
|---|---|---|---|
| 1 | Make batching the pipeline default once section 2 passes | fdzeolla | **[done: not adopted]** no speedup measured; default stays batch size 1 |
| 2 | RULER **validation** stage per variant (2,400 samples, end of training) + `--metric ruler` selection | fdzeolla | **[done]** `--ruler-val` (runs in the variant job after val PPL / passkey; resumable; `runs/<v>/val_ruler.json`), `--metric ruler` (val RULER avg @16k, implies `--ruler-val`; ties -> lower NLL), `ruler_val_prepare` job if the data is missing, +2 h default wall time, `status` column. Also `--test-ppl-max-sequences` (test PPL 500 per length while validation keeps 50) |
| 3 | Model fingerprint also hashes `lora.safetensors` / `full.safetensors` | fdzeolla | **[done]** hashes every top-level `*.safetensors` (covers `lora`, `full` and feat/rq4-full-ft's `backbone`); positional-only fingerprints unchanged, so cached predictions stay valid |
| 4 | Log training wall time, steady-state s/step, tokens seen, mode, training context length in `train_summary.json` | fdzeolla | **[done]** `cost` block: `gpu_hours` / `train_seconds` (optimizer steps only, summed over resumes via `train_state.pt`; null if resumed from an older checkpoint), `steady_s_per_step` (median after 5 warm-up steps), `tokens_seen`, `mode`, `regime`, `seq_len`, `target_len`, `trainable_parameters`, `gpu_name` |
| 5 | Shared-folder support | fdzeolla | **[done]** `env.sh`: `POSEXT_SHARED_ROOT` (auto when the checkout is in `projects/FrozenRoPE/`): code, data, RULER, nltk, uv_python, and `hf_home` if copied; caches / wandb / tmp stay per person. `.qsub` files default to the submitting checkout (`$SGE_O_WORKDIR`); the pipeline forwards the variable |
| 6 | Combine this branch with the RQ4 code; choose **one** full fine-tuning implementation (`feature/rq4-lora` vs `feat/rq4-full-ft`) | teammate handling versioning (not us) | [team]. Input: `feature/rq4-lora` loads the backbone in bf16 and saves bf16 (`full.safetensors`); `feat/rq4-full-ft` keeps fp32 master weights under autocast (`backbone.safetensors`), noting that lr ~1e-5 updates are below bf16 resolution. Check which one the FFT results came from |
| 7 | One queue script for all arms + baselines | fdzeolla (script), owners (arm list) | **[done, arm list open]** `scripts/scc/queue_experiment_plan.sh` (section 7). Needs the RQ4 code and configs in the checkout that runs it (item 6) |

## 5. Experiment-plan decisions

| Topic | Status | Proposal / decision |
|---|---|---|
| RULER token budget | decided | keep 128 |
| RULER batching + per-task split | checked 2026-12-02 (section 2) | split: yes; batching: off (same scores, 1.0-1.45x) |
| Positional scheme for LoRA / full-FT arms ("YaRN or PI") | **left to the implementer** | evidence so far: tuned YaRN RULER@16k 24 vs PI 0; one scheme for all arms keeps the 3 x 2 comparison |
| PosExt variant(s): alone and inside the combined arms | **left to the implementer** | evidence so far: `temp_head` with YaRN init has the best RULER@16k (53) |
| Selection metric | queue default `ruler` (the plan validates on 2,400 RULER) | `METRIC=` overrides; `feature/rq4-lora` defaults to passkey@16k |
| In-training passkey | **decided** (2026-12-02) | 16k only, 100 prompts (20 per depth); 500 per length once at the end (val and test) |
| Test PPL 500 per length | ok | PG-19 test has 555 / 1,154 / 2,358 chunks at 16k / 8k / 4k (100 books: report spread by book) |
| Short-context eval (HellaSwag / ARC / PIQA) | [team] | add for each arm's selected model (forgetting under LoRA / full FT) |
| Seeds | [team] | second seed only for arms that end up close |
| Retrain old configs | needed | `configs/archive/rq1_followup/` uses 100 chunks x 5 epochs; retrain from the 1-epoch, 500-sequence configs |
| Figures | **decided** (2026-12-02) | main: retrieval vs trainable parameters; efficiency table. **Update 2026-12-03:** GPU-hours dropped as an axis, so jobs are no longer pinned to one GPU type (any Ampere+ >= 40 GB; 48 GB for full FT); GPU-hours and tokens are still logged. The plan's "training FLOPs" axis is not used: at a fixed data budget every arm costs about the same per token (backward through the whole model in all arms; full FT adds only the weight gradients, ~1.5x), so FLOPs barely separate the arms. `posext.tradeoff` builds the table and both panels |

## 6. Cost estimate (rough)

Measured RULER rate at batch size 1: ~1.05 s/sample averaged over 4k / 8k / 16k (1,260 s per
1,200 samples, job 9074796). Per arm: test RULER 12,000 samples ~3.5 GPU-h; validation RULER
2,400 samples ~0.7 GPU-h per variant. 7 arms x 2 learning rates + 3 baselines = 17 variants,
10 winners: RULER ~12 h (validation) + ~35 h (test), passkey 500 per length on validation and
test ~5-8 h, training ~10-20 h (full FT dominates; not measured yet) -> **~60-75 GPU-hours**.
(The earlier ~30 h assumed batching would pay off; it doesn't.) The training-budget sweep for the
scaling figure multiplies the training share. Full fine-tuning needs >= 48 GB GPUs (the FFT smoke
run used an RTX PRO 6000, 96 GB); GPU type is not pinned (GPU-hours are not a figure axis since
2026-12-03; step time differs ~1.5x across SCC GPU types, so don't compare GPU-hours across runs).

## 7. Runbook for the owners (once sections 3-4 are done)

Short version for teammates: `Documentation/archive/running_jobs.md`.

```bash
cd /projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE
# 1. edit the ARMS list in the script (YaRN vs PI, PosExt variants, lr grids, sweep keys)
bash scripts/scc/queue_experiment_plan.sh --dry-run   # checks configs, prints qsub commands
bash scripts/scc/queue_experiment_plan.sh             # queues every arm + baselines (any GPU that fits)
ONLY=xp_lora_qk_yarn bash scripts/scc/queue_experiment_plan.sh   # one arm
uv run python -m posext.pipeline status outputs/sweeps/xp_*           # progress, results
uv run --with matplotlib python -m posext.tradeoff outputs/sweeps/xp_* --plot   # table + figure
```

Protocol the script applies to every arm: train 500 x 16k, 1 epoch (from the config; check it);
in-training passkey @16k, 100 prompts; validation PG-19 PPL (50 per length), passkey 500 per
length, RULER 2,400; selection on val RULER @16k; test PPL 500 per length, passkey 500 per
length, RULER 12,000 (24 array tasks, batch size 1). It refuses to queue while a listed config
is missing (two LoRA-all arms are placeholders `TODO_*.yaml`).

- A job killed at its wall time: rerun the same command; it resumes and skips finished work.
- Results: `results/sweeps/<name>/test_{ppl,passkey,ruler}_<variant>.json`; RULER predictions in
  `outputs/sweeps/<name>/ruler_test/<variant>/`.
- A different plan under an existing sweep name is refused: use a new `--name` (or `PREFIX=`).
- `feature/rq4-lora`'s `queue_rq4_overnight.sh` runs `uv sync --extra lora`, which uninstalls the
  other extras (lm-eval, RULER's nltk etc.) from the venv; the new script uses `uv sync --inexact`.
- If RULER data were missing, every sweep would queue its own prepare job writing the same files;
  the data is ready on SCC, so this does not happen, but don't delete `posext_data/ruler/`.

### Where the experiment-plan outputs live (checked 2026-12-03)

All 10 arms finished 2026-12-03 (`xp_pos_only`, `xp_lora_{qk,all}_{yarn,pos}`, `xp_fft_{yarn,pos}`,
`xp_base_{none,pi,yarn_tuned}`). Everything is **inside the repo checkout**
`R=/projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE`, not in the base project folder (which only
holds the shared caches: `posext_data/`, `hf_home/`, `RULER/`, `nltk_data/`, `uv_python/`).

| what | path (relative to `$R`) | git |
|---|---|---|
| test results (PPL, passkey, RULER) | `results/sweeps/xp_<arm>/test_{ppl,passkey,ruler}_<variant>.json` | **not ignored** (untracked, committable) |
| job logs | `outputs/sweeps/xp_<arm>/logs/` | ignored |
| plan, selection | `outputs/sweeps/xp_<arm>/{plan,selection}.json` | ignored |
| run dir per variant (both lrs) | `outputs/sweeps/xp_<arm>/runs/<variant>/` | ignored |
| positional params | `.../runs/<variant>/positional.safetensors` + `positional_config.json` | ignored |
| LoRA weights | `.../runs/<variant>/lora.safetensors` + `lora_config.json` (12 MB) | ignored |
| FFT weights | `.../runs/<variant>/full.safetensors` (3 GB) | ignored |
| resume state | `.../runs/<variant>/train_state.pt` (6 GB for FFT) | ignored |
| val metrics, cost | `.../runs/<variant>/{val_ppl,val_passkey,val_ruler}.json`, `train_summary.json`, `val_history.jsonl` | ignored |
| RULER test predictions | `outputs/sweeps/xp_<arm>/ruler_test/<variant>/<length>/<task>.jsonl` | ignored |
| tradeoff table | `outputs/plots/tradeoff/tradeoff.{md,csv,json}` | ignored |

Disk: the FFT arms use 17 GB each, mostly `train_state.pt`. Delete those once no resume is needed.

## 8. Cleanup after handoff

- `rm -rf /projectnb/cs599b1/students/fdzeolla/FrozenRoPE_rulercheck` (7.1 GB, scratch, incl. a venv)
- `rm -rf /projectnb/cs599b1/students/fdzeolla/FrozenRoPE_valcheck` (scratch from 2026-11-30)
- originals in `students/fdzeolla` once the shared copy is verified (section 3, step 7)

## 9. Next steps (in order)

1. ~~Verification jobs~~ done (section 2): batching not adopted, smoke test passed.
2. **Sync this branch to SCC** (user; nothing has been copied) and run the CPU tests there:
   `uv run pytest -q` (361 passed, 12 skipped locally).
3. **Shared folder migration** (section 3, steps 2-7). env.sh picks the shared paths up
   automatically once the checkout is in `projects/FrozenRoPE/`.
4. **Teammate handling versioning: item 6** (combine with the RQ4 code, one FFT implementation;
   we don't merge). Notes for them: small conflicts expected in `posext/train.py`
   (`save_train_checkpoint`) and `posext/pipeline.py` (`METRICS`, selection); the RQ4 `trainable`
   rule (LoRA / full FT with a training-free pos mode) must be kept. The shared checkout should
   be on the combined branch.
5. **Implementer:** fill the ARMS list (YaRN vs PI, PosExt variants, lr grids; write the two
   LoRA-all configs), check every arm config is 500 x 16k one epoch, then a `--dry-run`, then a
   one-arm smoke:
   `PREFIX=smoke ONLY=smoke_<arm> bash scripts/scc/queue_experiment_plan.sh --sweep train.steps=20 --ruler-max-samples 5`.
6. Queue everything; read results with `posext.tradeoff`.
7. Cleanup (section 8).

