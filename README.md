# FrozenRoPE

How Much of Context Extension Is Positional? Learning RoPE Parameters on a Frozen Language Model.

Extend **OLMo-2-0425-1B** from 4k to 16k by training only RoPE parameters on a frozen backbone, and compare against PI / YaRN.

Engineering rules and status: [`CLAUDE.md`](CLAUDE.md). Current plan: [`Documentation/next_steps_plan.md`](Documentation/next_steps_plan.md).
**Results of the final report: [`results/`](results/README.md)**, with every table recomputed in [`TABLES.md`](results/paper/TABLES.md).
Old status notes and superseded docs: `Documentation/archive/`, or marked *Outdated* at the top.

## Setup

```bash
uv sync --all-extras          # Python 3.11 + pinned deps
uv run pytest                 # CPU suite (~seconds)
uv run python scripts/check_env.py   # optional: real checkpoint pin check
```

On SCC, **never install into `$HOME`** (≈10 GB quota). Source the env file so venv,
uv cache, HF weights, and PG-19 all live under projectnb. Since 2026-12-14 each teammate runs
from their own checkout in the shared project, `/projectnb/cs599b1/projects/FrozenRoPE/$USER/FrozenRoPE`
(see "Shared folder" below); caches stay in `/projectnb/cs599b1/students/$USER`
(override with `POSEXT_STUDENT_ROOT` / `POSEXT_ROOT`, passed to `qsub` with `-v`).

```bash
cd /projectnb/cs599b1/projects/FrozenRoPE/$USER/FrozenRoPE
source scripts/scc/env.sh          # redirects every cache off $HOME
bash scripts/scc/setup.sh          # uv sync into projectnb .venv
TMPDIR=/tmp uv run pytest          # tests on SCC: env.sh puts TMPDIR on projectnb (NFS), where
                                   # 6 save/reload tests fail to delete their temp dirs
```

## RQ1 at a glance

| Config | Train? | What |
|---|---|---|
| `configs/rq1/none.yaml` | no | stock RoPE |
| `configs/rq1/pi.yaml` | no | Position Interpolation |
| `configs/rq1/yarn_default.yaml` | no | YaRN paper defaults |
| `configs/rq1/yarn_tuned.yaml` | no | best from YaRN grid |
| `configs/rq1/learned_freq_{shared,layer,head}.yaml` | yes | learned `a` |
| `configs/rq1/learned_freq_temp_*.yaml` | yes | learned `a` + AdaScale temp |

RQ3 (DaRoPE): `configs/rq3/` (`darope_4L`, `darope_temp_4L`: 4L coordinate, cannot interpolate;
`darope_pi`, `darope_temp_pi`: coordinate bounded at 4k with a 16k prior, PI on slow bands at init;
`darope_temp_native` alternative; `darope_init`, `darope_pi_init` untrained). RQ4: `configs/rq4/` (positional only,
LoRA Q/K, LoRA all-linear, full FT). **Full FT trains fp32 master weights since 2026-12-14; full-FT
runs from before then (bf16 weights) are invalid** and refuse to load (set `POSEXT_ALLOW_INVALID_FFT=1` to load one anyway). RQ2 (PoSE) was cut (`Documentation/next_steps_plan.md`);
its code stays. Old RQ1 follow-up configs: `configs/archive/rq1_followup/`.

### Local vs SCC

- **Local (e.g. Mac M4 16 GB):** use `configs/smoke.yaml` and short eval lengths only. Full 16k training/eval will OOM or be impractically slow without a datacenter GPU.
- **SCC (A100 / L40S):** all real RQ1 runs -- YaRN grid, 16k training, PPL / passkey / RULER / short-context.

### Smoke (local)

```bash
uv run python -m posext.train --config configs/smoke.yaml --device cpu --no-wandb
```

### SCC training

```bash
mkdir -p logs
qsub -v CONFIG=configs/rq1/learned_freq_head.yaml scripts/scc/train.qsub
```

The `.qsub` scripts are ready to use (project `cs599b1`, no GPU-type pin). Real experiments go through the pipeline below; these are for one-off jobs.

### YaRN grid (validation) -> fill `yarn_tuned.yaml`

```bash
qsub scripts/scc/yarn_grid.qsub
# then copy outputs/yarn_grid/best.json yarn.* fields into configs/rq1/yarn_tuned.yaml
```

### Evaluation

```bash
# Trained run
uv run python -m posext.eval.ppl --run outputs/rq1_learned_freq_head --split test --out results/ppl.json
uv run python -m posext.eval.passkey --run outputs/rq1_learned_freq_head --seed 1 --out results/passkey.json

# Training-free baseline
uv run python -m posext.eval.ppl --pos-mode yarn --factor 4 --split test
uv run python -m posext.eval.passkey --pos-mode yarn --factor 4 --seed 1

# Short-context retention: MMLU 5-shot (cloze form) + HellaSwag / ARC-E / PIQA 0-shot, at 4k
# (needs --extra eval; LoRA runs also --extra lora). Same model flags as ppl/passkey, no export.
uv run python -m posext.eval.shortctx --download-only        # fetch datasets (login node)
uv run python -m posext.eval.shortctx --pos-mode none --out results/shortctx_none.json
uv run python -m posext.eval.shortctx --run outputs/rq1_learned_freq_head --tasks mmlu_continuation:5 --out ...
```

MMLU is a forgetting check, not context extension (prompts ~1k tokens). It uses
`mmlu_continuation` (OLMo 2's cloze form for small models; the A/B/C/D letter form is near chance
at 1B) and reports `acc_norm` (length-normalized, OLMES) with `acc` kept; group scores are
size-weighted over the 57 subjects. Re-running with the same `--out` adds only missing tasks.

### RULER (8 needle-in-a-haystack tasks at 4k / 8k / 16k)

RULER's own scripts generate the data and its metric scores the answers; inference runs
through our loaders, so trained runs and training-free modes work the same way. Validation
uses 100 samples per task per length (seed 1234), test uses 500 (seed 42).

```bash
# Local
uv run python -m posext.eval.ruler setup                        # internet: RULER + essays + nltk
uv run python -m posext.eval.ruler prepare --split validation   # CPU, ~1 min per length
uv run python -m posext.eval.ruler run --run outputs/rq1_learned_freq_head --split validation
uv run python -m posext.eval.ruler run --pos-mode yarn --factor 4 --split validation
uv run python -m posext.eval.ruler score --pred-dir outputs/ruler/<tag>/validation

# SCC: setup on a login node (needs internet), generation and inference as batch jobs
bash scripts/scc/ruler_setup.sh
qsub -v SPLIT=validation scripts/scc/ruler_prepare.qsub
qsub -v RUN_DIR=outputs/rq1_learned_freq_head,SPLIT=validation scripts/scc/ruler.qsub
qsub -v POS_MODE=none,SPLIT=validation scripts/scc/ruler.qsub
```

Results: `results/ruler_<tag>_<split>.json` (score per task and length, averages over tasks,
`complete` flag); per-sample predictions in `outputs/ruler/<tag>/<split>/`. `run` resumes
where it stopped, so a job that hits its wall time can be resubmitted unchanged. Use
`--max-samples N` for a quick check and `--tasks vt,...` for other RULER tasks.

**RULER by depth (`posext/eval/ruler_depth.py`, CPU, no model).** Two distributions from saved
predictions, for the single-answer NIAH tasks (`niah_single_*`, `niah_multikey_*`):
1. accuracy by depth of the correct needle (10 bins, Wilson 95% intervals);
2. what each wrong answer is: `distractor` (another needle's value; source depth, needle-order
   offset), `query_key` / `needle_key` (repeats a key; multikey_3 has UUID keys),
   `other_context`, `hallucinated` (right shape, not in the prompt), `no_value`. Distractor copies
   are binned by source depth next to the bins expected if the model picked a distractor
   uniformly at random (`source_uniform_expected`).

Depth = first token of the needle / context length in tokens (RULER's preamble and question
excluded); it matches RULER's own `token_position_answer` within 0.5 points. Predictions are joined
to the data on `index` and must carry the data file's sha256.

```bash
uv run python -m posext.eval.ruler_depth analyze --pred-dir outputs/sweeps/<s>/ruler_test/<setting> \
    --out results/sweeps/<s>/test_ruler_depth_<setting>.json [--samples-out <per-sample>.jsonl]
uv run python -m posext.eval.ruler_depth compare results/sweeps/*/test_ruler_depth_*.json --length 16384
uv run --with matplotlib python -m posext.eval.ruler_depth plot results/sweeps/*/test_ruler_depth_*.json --out depth.png
uv run python -m posext.pipeline ruler_depth outputs/sweeps/*     # backfill finished sweeps
```
The pipeline's `ruler_merge` stage writes `test_ruler_depth_<setting>.json` automatically, and
`pipeline status` shows it. ~50 s per model and length on one CPU (tokenizing the prompts).

**Passkey by depth (`posext/eval/passkey_depth.py`, CPU, no model).** From the per-prompt details
in `test_passkey_*.json`: accuracy by length x depth (Wilson 95% intervals), where the wrong answers
fall, and what they are (`near_miss` = the key with a digit dropped/added/changed or a 2+-digit
fragment of it, `other_number`, `filler` = repeated haystack text, `other_text`). Models with no
wrong answers are listed but not analysed.

```bash
uv run python -m posext.eval.passkey_depth analyze results/sweeps/*/test_passkey_*.json --out-dir results/depth/passkey
```

**Faster RULER (opt-in).** Cost is decoding, not prefill: 128 greedy tokens per sample at
batch size 1, and 67% of answers run to the cap. Measured on the 16 cached test runs, at
batch size 1 one model's test split takes ~5.5 GPU-h.

- `--max-batch-tokens N` (pipeline: `--ruler-max-batch-tokens N`): length-sorted, left-padded
  batches of at most N prompt + new tokens (65536 = 4 x 16k / 8 x 8k / 16 x 4k; halves the
  batch on OOM). Positions come from the attention mask, and AdaScale reads them instead of
  token indices (identical without padding). The tokens are exactly batch-1's in fp32 for
  every mode (tests). **Checked in bf16 on SCC (2026-12-02, jobs 9074796/97): same scores, no
  speedup** (1,200 samples: 1,260 s at batch 1, 1,237 s at 65536; at 16k a batched sample is
  slower), so it stays off. Two batch-1 runs of the same model share only ~57-61% identical
  predictions in bf16 (scores within ~0.4 pts on 8-task averages), so compare scores, not
  strings. To re-check another model:
  `ruler run ... --max-batch-tokens 65536 --pred-dir outputs/ruler_batchcheck/<tag>` then
  `ruler compare --ref outputs/sweeps/<sweep>/ruler_test/<variant> --new outputs/ruler_batchcheck/<tag>`
  (exact-match rate and score delta per task).
- `--max-new-tokens 64` (pipeline: `--ruler-max-new-tokens 64`): **departs from RULER's protocol;
  team decision.** Re-scoring the cached predictions truncated to 64 tokens moves the 8-task
  average by at most -0.6 pts (typically -0.1 to -0.2; always a loss, never a gain). Single
  tasks move by up to -2.8. 32 tokens costs up to 18 pts on one task, and a newline stop up
  to 20 pts (`niah_single_1`), so neither is used. The budget is recorded in the prediction
  metadata, so files with different budgets are never mixed.
- `--ruler-split-tasks` (pipeline): one array task per length x task (24) instead of per
  length (3). Same GPU-hours (plus one model load each), shorter wall-clock when GPUs are free.
- Prediction caches record a model fingerprint (hashes of `positional.safetensors` +
  `positional_config.json` and of any other top-level `*.safetensors` of the run, i.e. RQ4's
  LoRA / full fine-tuning weights; or base model + pos dict) and the token budget. A retrained run
  under the same name is refused instead of silently resumed. Older files without a
  fingerprint are accepted once with a warning.

### Overnight pipeline: sweep -> select on validation -> test (one call)

Run on an SCC **login node**. It queues every job at once; each waits for the ones it needs
(`-hold_jid`), so you can submit and walk away.

```bash
bash scripts/scc/pipeline.sh configs/rq1/learned_freq_head.yaml --sweep train.lr=1e-3,1e-2,3e-2
# grid: repeat --sweep (e.g. --sweep pos.temp.form=adascale,constant); --dry-run prints the plan only
bash scripts/scc/pipeline.sh configs/rq1/yarn_tuned.yaml          # baselines (none/pi/yarn): same call, no training
uv run python -m posext.pipeline status outputs/sweeps/<name>     # check progress / results
```

| # | Job | Runs | Waits for |
|---|---|---|---|
| 0 | `rulervalprep` (CPU) | generate RULER **validation** data; only with `--ruler-val` and if missing | — |
| 1 | `train` (GPU array, one task per setting) | train (skipped for baselines), then PG-19 **validation** PPL and passkey (seed 0); with `--ruler-val`, RULER **validation** (2,400 samples) | (0) |
| 2 | `rulerprep` (CPU) | generate RULER **test** data; only submitted if missing | — |
| 3 | `select` (CPU) | rank settings on validation, write `selection.json` | 1 |
| 4 | `test` (GPU) | PG-19 **test** PPL + passkey (seed 1), winner only | 3 |
| 5 | `ruler` (GPU array, one task per length) | RULER **test** (8 NIAH tasks) at 4k / 8k / 16k in parallel, winner only | 3 (+ 2) |
| 6 | `rulermerge` (CPU) | combine the lengths into one RULER result | 5 |

- **Selection:** **val passkey at 16k** by default (`--metric passkey`). 4k / 8k passkey is near
  100% for most runs and would dilute the score; sweeps submitted before 2026-11-30 keep
  all-length passkey if their plan has no `passkey_length`. Alternatives: `--metric ppl` (val
  NLL@16k), `--metric combined` (weighted z-score of NLL + passkey; `--nll-weight` /
  `--passkey-weight`, default 0.25 / 0.75), or `--metric ruler` (RULER validation average at
  16k; implies `--ruler-val`, which runs RULER's validation split on every setting after
  training: `runs/<setting>/val_ruler.json`; ties go to lower NLL). The overnight experiment
  plan (`scripts/scc/queue_experiment_plan.sh`) uses `--metric ruler`. Test data is used only
  by the winner. Sweep hyperparameters, not seeds. `selection.json` stores NLL, passkey, and
  RULER (when run) for every variant, so finished sweeps can be re-ranked.
- **Validation during training** (`val:` in the learned RQ1 configs): every `val.every` = 100
  steps and at the last step, PG-19 validation NLL at 4k and 16k (8 sequences) and validation
  passkey at 16k (30 prompts), ~30 s per round at 16k. Each round goes to the log
  (`val step k/N ...`), `runs/<setting>/val_history.jsonl`, W&B (`val/*`) when enabled (SCC jobs
  pass `--no-wandb`, so there it is the log and the history file), and
  `runs/<setting>/snapshots/step_<k>/` (positional params, kilobytes) so any step can be
  re-evaluated later with `--run .../snapshots/step_<k>`. It does not change training (RNG is
  restored, tested). The full validation above still runs on the final checkpoint.
- **One epoch:** the learned RQ1 configs train on `max_sequences` = `steps` (500 distinct chunks,
  each seen once). If you sweep `train.steps`, sweep `data.max_sequences` with it.
  `configs/archive/rq1_followup/` are records of the earlier runs (100 chunks x 5 epochs, no `val:`).
  (RQ2 was cut; a PoSE sweep would add `--sweep data.regime=pose --sweep data.seq_len=4096`.)
- **Where things go:** `outputs/sweeps/<name>/` (plan, generated configs, `runs/<setting>/`,
  `selection.json`, `logs/`); test results in `results/sweeps/<name>/test_{ppl,passkey,ruler,ruler_depth}_<setting>.json`.
- **Safe to re-run:** the same command with the same `--name` resubmits and skips finished
  work (training resumes, RULER resumes). A different sweep under an existing name is refused.
  Sweeps submitted before 2026-11-30 count as different (the plan gained `selection.passkey_length`):
  resubmit under a new `--name`; `status`, `select` and `retest` still work on the old ones.
- **Failures:** a setting that crashes is listed as missing and selection uses the others. If
  nothing finishes validation, `select` fails and so do 4 and 5.
- **Baselines** (`none`, `pi`, `yarn` configs) go through the same jobs with the same eval
  settings, loaded with `--pos-mode` flags instead of a trained run; a setting those flags
  can't express is refused at submit time.
- **Typical times** (one model): train + validate ~20 min; test PPL + passkey ~5 min; RULER
  test ~3 h at 16k (2.3–2.9 s/sample), much less at 4k / 8k (answers stop early); RULER test
  data generation ~20 min per length, once.
- **More test prompts later:** `bash scripts/scc/pipeline.sh retest outputs/sweeps/* --passkey-n-per-cell 50`
- **Short-context retention (MMLU etc.):** `bash scripts/scc/pipeline.sh shortctx outputs/sweeps/<a> outputs/sweeps/<b>`
  (one GPU job per sweep on its selected variant, waits for `select`; fetches the datasets on the
  login node first, jobs run offline; `--tasks mmlu_continuation:5` for MMLU only). Result:
  `results/sweeps/<name>/test_shortctx_<variant>.json`, shown by `status`.
  Sweeps of another checkout (e.g. the shared one's `xp_*`) can be passed by path: their relative
  plan paths resolve against that checkout, and the result is written there, next to the sweep's other results.
  re-runs test passkey (seed 1) on each sweep's selected model and writes
  `test_passkey_n50_<setting>.json` next to the original; sweeps still running wait for their
  selection. `status` shows the extra result.
- **Options:** `--name`, `--gpu-type A100` (optional pin; by default any Ampere+ GPU with
  `--gpu-memory` (40G) or more, since GPU-hours are not a figure axis; full FT: `--gpu-memory 48G`), `--max-concurrent N`, `--no-ruler`, `--train-hours` (6, or 1
  for baselines), `--test-hours 4`, `--ruler-hours 12` (per RULER array task),
  `--ruler-max-batch-tokens`, `--ruler-max-new-tokens`, `--ruler-split-tasks` (see "Faster RULER"),
  `--ruler-val`, `--test-ppl-max-sequences 500` (test PPL count, if different from validation's).
  All: `uv run python -m posext.pipeline submit --help`.
- **Training cost:** `runs/<setting>/train_summary.json` has a `cost` block: GPU-hours of
  optimizer steps over all resumes (validation rounds and loading excluded), steady-state s/step,
  tokens seen, mode, regime, sequence / target length, trainable parameters, GPU name.

**Experiment plan (all arms at once):** `scripts/scc/queue_experiment_plan.sh` queues the arms of
`Documentation/next_steps_plan.md` (positional only, LoRA, full FT, DaRoPE, seed arms) plus the
baselines with one protocol (RULER validation selection, passkey 500 per length, test PPL 500 per
length, in-training passkey at 16k only). Set `PREFIX` to the queue date (e.g. `PREFIX=d1214`);
the variables are documented at the top of the script. Jobs are not pinned to a GPU type. Then the table behind the figures:

```bash
bash scripts/scc/queue_experiment_plan.sh --dry-run
uv run --with matplotlib python -m posext.tradeoff outputs/sweeps/d1214_* --plot   # outputs/plots/tradeoff/
```

`posext.tradeoff` writes one row per arm: selected setting, trainable parameters, GPU-hours
(selected run and whole sweep; other GPU types flagged), test RULER / passkey / PPL, and every
RULER task at every length (`ruler:<task>@<L>`). The y axis is `--metric` (default `ruler@16384`;
also `ruler_avg`, `passkey@16384`, `ruler:niah_multikey_2@16384`), or the mean over a task/length
subset with `--tasks 'niah_single_*' --lengths 16384` (names or globs; omitted = all). The
dashed line is the best score reached with at most that many trainable parameters. `--gpu-hours` adds a
second panel against training GPU-hours. Use `--name`
to keep several figures side by side.

**Shared folder:** with the checkout anywhere under `/projectnb/cs599b1/projects/FrozenRoPE/` (normally `<user>/FrozenRoPE`),
`env.sh` takes code, data, RULER, nltk, the uv Python (and `hf_home/` if copied) from
`/projectnb/cs599b1/projects/FrozenRoPE`; caches, wandb and tmp stay in `students/$USER`. Set
`POSEXT_SHARED_ROOT` to override (empty = student layout). Hand-submitted `.qsub` jobs run in the
checkout they were submitted from.

**Training curves.** Loss and gradient norm from the training logs (W&B is off in SCC jobs);
matplotlib comes from `uv run --with`, so it is not a project dependency:

```bash
uv run --with matplotlib python -m posext.plot_training outputs/sweeps/temp_*            # panel per sweep
uv run --with matplotlib python -m posext.plot_training logs/train_<job>.log ...         # train.qsub logs
```

Writes `outputs/plots/<name>/`: `loss.png`, `grad_norm.png`, `compare.png` (each sweep's selected
setting), `validation.png` + `val_curves.csv` (in-training val NLL = val loss, and passkey vs step),
`train_val.png` (train loss + val NLL overlay), `test.png` (held-out test PPL / passkey bars when
`results/sweeps/<name>/test_*.json` exist), `curves.csv` and `summary.md`.
Run it on SCC, or copy the sweeps' `logs/` + `results/` JSON files locally first (no checkpoints needed).

```bash
# All sweeps of one queue date once they finish:
uv run --with matplotlib python -m posext.plot_training outputs/sweeps/d1214_* --name d1214
```

**Testing the pipeline before a real overnight run.** Each tier catches what the previous one can't:

1. **Unit tests (laptop, seconds):** `uv run pytest tests/test_pipeline.py`. Covers the plan,
   selection, job chaining and skip logic, with qsub and the GPU stages faked.
2. **Dry run (SCC login node, seconds):** add `--dry-run`. Checks the config and sweep keys,
   SCC paths and RULER data status, and prints the exact qsub commands. Submits nothing.
3. **Smoke run (SCC, a few GPU-minutes plus queue time):** every real job and dependency on a tiny budget:

   ```bash
   bash scripts/scc/pipeline.sh configs/rq1/learned_freq_shared.yaml --name smoke_pipeline \
     --sweep train.lr=1e-2,3e-2 --sweep train.steps=20 \
     --ppl-max-sequences 2 --passkey-n-per-cell 1 \
     --ruler-tasks niah_single_1 --ruler-lengths 4096 --ruler-max-samples 20 \
     --train-hours 1 --test-hours 1 --ruler-hours 1
   ```

   It works if, once `qstat -u $USER` is empty:
   - `status outputs/sweeps/smoke_pipeline` shows both settings trained with val numbers, one
     marked selected, and test PPL / passkey / RULER filled in (`complete=True`).
   - For a baseline, run the same check with `configs/rq1/pi.yaml --name smoke_baseline` and the
     same eval flags (no `--sweep`). Use `--ruler-lengths 4096,8192` so the length array has more than one task.
   - `grep -l Traceback outputs/sweeps/smoke_pipeline/logs/*` prints nothing.
   - Re-running the identical command finishes in minutes, with logs saying "Already trained"
     and no new results (proves resubmission is safe).
   - Optional failure check: `qdel <train job id>.1` (task 1 only) while it runs; `select` should list
     that setting as missing and still pick the other.

   Smoke numbers are meaningless (20 steps, tiny evals); delete `outputs/sweeps/smoke_*`
   and `results/sweeps/smoke_*` afterwards. `--ruler-max-samples` is for smoke runs only.

## Layout

```
posext/           # model, data, train, eval, baselines
configs/          # rq1/, rq3/, rq4/ (one YAML per cell), archive/ (old runs)
scripts/scc/      # qsub scripts, pipeline, queue script
tests/            # identity + plumbing tests (CPU)
results/paper/    # results behind the final report (index: results/README.md)
Documentation/    # proposal, plans, analyses, papers; archive/ = superseded
```
