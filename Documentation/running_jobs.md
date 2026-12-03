# Running jobs on SCC

## Before you start (state as of 2026-12-02)

- **Goal:** `1202ExperimentPlan.md`: 7 arms (PosExt only; LoRA Q/K, LoRA all-linear and full FT,
  each with YaRN/PI or with PosExt) + baselines (none, PI, tuned YaRN), same data for all (500 x 16k,
  one epoch). Status and background: `handoff.md`.
- **Decided:** figures plot test retrieval vs **trainable parameters** (main) and vs **GPU-hours**
  on one pinned GPU type (scaling), not FLOPs. Selection on validation RULER @16k (2,400 samples).
  In-training passkey @16k only (100 prompts); passkey 500 per length and test PPL 500 per length
  at the end. RULER keeps its 128-token budget, batch size 1 (batching was measured: no speedup).
- **Yours to decide:** YaRN or PI for the LoRA / full-FT arms (one scheme for all), which PosExt
  variant(s), learning-rate grids, and one full fine-tuning implementation (`feature/rq4-lora`
  trains the backbone in bf16; `feat/rq4-full-ft` keeps fp32 master weights). The two LoRA
  all-linear configs don't exist yet (`TODO_*.yaml` in the queue script).
- **Code:** the queue script, RULER validation, cost logging and shared-folder support are on
  `feature/ruler-eval-efficiency`; the LoRA / full-FT code is on the RQ4 branches. The shared
  checkout needs a branch with both. Until then it runs `main`, so before any job there:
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
2. Check, then submit. `GPU_TYPE` pins every job to one GPU type (full fine-tuning needs >= 48 GB;
   `qgpus` lists the types):

```bash
GPU_TYPE=<type> bash scripts/scc/queue_experiment_plan.sh --dry-run    # checks configs, prints jobs
GPU_TYPE=<type> bash scripts/scc/queue_experiment_plan.sh              # submits all arms + baselines
ONLY=xp_lora_qk_yarn GPU_TYPE=<type> bash scripts/scc/queue_experiment_plan.sh   # one arm
```

New config or arm? Smoke it first (20 steps, 5 RULER samples, separate names):

```bash
PREFIX=smoke ONLY=smoke_lora_qk_yarn GPU_TYPE=<type> bash scripts/scc/queue_experiment_plan.sh \
    --sweep train.steps=20 --ruler-max-samples 5
```

## Single sweep (outside the plan)

```bash
bash scripts/scc/pipeline.sh <config.yaml> --sweep train.lr=1e-3,3e-3 --name <name> \
    --gpu-type <type> --metric ruler --ruler-split-tasks --dry-run    # drop --dry-run to submit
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
