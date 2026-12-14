# Running jobs on SCC

> **Archived 2026-12-14.** Superseded: full FT now trains fp32 master weights (the bf16 path below is invalid), checkouts are per user (`projects/FrozenRoPE/<user>/FrozenRoPE`), sweeps use dated prefixes (`d1214_*`). See README and `next_steps_plan.md`.

## Before you start (state as of 2026-12-02)

- **Goal:** `1202ExperimentPlan.md`: 7 arms (PosExt only; LoRA Q/K, LoRA all-linear and full FT,
  each with YaRN/PI or with PosExt) + baselines (none, PI, tuned YaRN), same data for all (500 x 16k,
  one epoch). Status and background: `handoff.md`.
- **Decided:** figures plot test retrieval vs **trainable parameters**, not FLOPs. GPU-hours are
  **not** a figure axis (2026-12-03), so jobs are **not pinned to a GPU type**: any Ampere+ GPU
  with >= 40 GB (48 GB for full FT) is fine. GPU-hours are still logged in `train_summary.json`. Selection on validation RULER @16k (2,400 samples).
  In-training passkey @16k only (100 prompts); passkey 500 per length and test PPL 500 per length
  at the end. RULER keeps its 128-token budget, batch size 1 (batching was measured: no speedup).
- **Decided for this queue:** YaRN (grid-tuned) for the training-free RoPE arms; PosExt =
  per-head freq+temp from YaRN init (`learned_freq_temp` / `head` / AdaScale). Full FT is the
  bf16 backbone path from `feature/rq4-lora` (not the fp32-master `feat/rq4-full-ft` branch).
  LoRA all-linear configs: `lora_all_yarn_tuned.yaml`, `lora_all_temp_head_yarn.yaml`.
- **Code:** use `feature/rq4-ruler-plan` in the shared checkout (RULER-efficiency queue + RQ4
  LoRA/FFT). Before any job:
  `export POSEXT_DATA_CACHE=/projectnb/cs599b1/projects/FrozenRoPE/posext_data POSEXT_RULER_ROOT=/projectnb/cs599b1/projects/FrozenRoPE/RULER`.
- **Cost:** about 60-75 GPU-hours for every arm (2 learning rates each) + baselines; most of it is
  RULER (about 3.5 GPU-h test + 0.7 GPU-h validation per model).

Everything runs from the shared checkout, on an SCC **login node** (`ssh scc1.bu.edu`).

```bash
cd /projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE
```

## Once per person

```bash
git config --global --add safe.directory /projectnb/cs599b1/projects/FrozenRoPE/FrozenRoPE
```

To `git pull` / switch branches there, add an SSH key made on SCC to your GitHub account
(`ssh-keygen -t ed25519`, paste `~/.ssh/id_ed25519.pub` into GitHub → Settings → SSH keys, test
with `ssh -T git@github.com`). Don't pull or switch branches while jobs from the checkout are
queued: each job reads the code when it starts.

The venv, data, RULER and model cache are already in the shared folder; `scripts/scc/env.sh`
finds them by itself. Do **not** run a plain `uv sync --extra <x>`: it uninstalls the other
extras from the shared venv. If you must add one, use `uv sync --inexact --extra <x>`.

## Run the experiment plan

1. Pick the arms: edit the `ARMS` list at the top of `scripts/scc/queue_experiment_plan.sh`
   (config, learning rates). Each config must train on 500 x 16k sequences, one epoch.
2. Check, then submit. Jobs take any GPU that fits (Ampere+, >= 40 GB; the full-FT arms ask for
   48 GB via `--gpu-memory 48G`). `GPU_TYPE=<type>` pins one type if ever needed (`qgpus` lists them):

```bash
bash scripts/scc/queue_experiment_plan.sh --dry-run    # checks configs, prints jobs
bash scripts/scc/queue_experiment_plan.sh              # submits all arms + baselines
ONLY=xp_lora_qk_yarn bash scripts/scc/queue_experiment_plan.sh   # one arm
```

New config or arm? Smoke it first (20 steps, 5 RULER samples, separate names):

```bash
PREFIX=smoke ONLY=smoke_lora_qk_yarn bash scripts/scc/queue_experiment_plan.sh \
    --sweep train.steps=20 --ruler-max-samples 5
```

## Single sweep (outside the plan)

```bash
bash scripts/scc/pipeline.sh <config.yaml> --sweep train.lr=1e-3,3e-3 --name <name> \
    --metric ruler --ruler-split-tasks --dry-run    # drop --dry-run to submit
```

## Watch and collect

```bash
qstat -u $USER                                                      # queued / running jobs
uv run python -m posext.pipeline status outputs/sweeps/xp_*         # per-arm progress + results
uv run --with matplotlib python -m posext.tradeoff outputs/sweeps/xp_* --plot   # table + figure
```

- Logs: `outputs/sweeps/<name>/logs/`. Test results: `results/sweeps/<name>/test_{ppl,passkey,ruler}_<variant>.json`.
- Figure and table: `outputs/plots/tradeoff/`.

## When something goes wrong

- **Job killed at wall time / node failure:** rerun the exact same command. Training resumes from
  its checkpoint, RULER from its predictions, finished stages are skipped.
- **Changed an arm's config or grid:** the old name is refused; use a new `PREFIX=` (or `--name`).
- **A variant crashed:** selection uses the others (listed as missing in `status`); read its log.
- **Cancel:** `qdel <job id>` (or `qdel -u $USER` for everything).
