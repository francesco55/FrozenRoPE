# Parameter-Efficient Context Extension

Code and results for our CS599 final paper. We extend [OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B)
from 4k to 16k tokens and ask how many parameters, and which ones, need to be trained. The smallest method, AdaRoPE, freezes
every pretrained weight and trains 17 thousand parameters inside the rotary position embedding (RoPE).

| Method | Trained parameters | RULER at 16k (%) | Perplexity at 16k | Passkey at 16k (%) |
|---|---|---|---|---|
| Base model | 0 | 0.0 | 425.2 | 0 |
| YaRN, tuned | 0 | 23.9 | 17.3 | 77 |
| **AdaRoPE** | 16.9K | 57.0 | 12.4 | 2 |
| DaRoPE | 525K | 42.0 | 13.1 | 92 |
| LoRA Q/K | 1.05M | 60.3 | 12.2 | 99 |
| LoRA | 6.03M | 62.6 | 12.1 | 100 |
| Full fine-tuning | 1.48B | 59.9 | 12.2 | 99 |

Trained methods are averaged over three seeds. All tables: [`results/paper/TABLES.md`](results/paper/TABLES.md).

**Contents:** [Setup](#setup) · [Data](#data) · [Repository map](#repository-map) · [Replicate one run](#replicate-one-run) ·
[Replicate the paper](#replicate-the-paper) · [BU SCC](#running-on-the-bu-scc)

## Setup

You need [uv](https://docs.astral.sh/uv/) and git. uv installs Python 3.11 and the pinned packages.

```bash
git clone https://github.com/francesco55/FrozenRoPE.git
cd FrozenRoPE
uv sync --all-extras
uv run pytest                         # CPU, under a minute; a few tests are opt-in and skipped
```

To check the real model as well (downloads about 6 GB):

```bash
uv run python scripts/check_env.py                                                     # loads OLMo-2 and generates text
uv run python -m posext.train --config configs/smoke.yaml --device cpu --no-wandb      # 2 training steps on short text
```

**Hardware.** The tests and the table and figure scripts run on a laptop. Training and evaluation at 16k tokens need an NVIDIA GPU
with bf16 support: our jobs request at least 40 GB of memory, or 48 GB for full fine-tuning.

## Data

| Data | Used for | How to get it |
|---|---|---|
| OLMo-2-0425-1B | the model | downloads on first use |
| PG-19 (`emozilla/pg19`) | training, perplexity | downloads on first use |
| Passkey prompts | passkey accuracy | generated on the fly from a seed |
| RULER, 8 needle-in-a-haystack tasks | retrieval accuracy | the commands below |
| MMLU, HellaSwag, ARC-Easy, PIQA | short-context accuracy | download on first use |

```bash
uv run python -m posext.eval.ruler setup                        # needs internet: RULER code, essays, tokenizer
uv run python -m posext.eval.ruler prepare --split validation   # 100 prompts per task and length
uv run python -m posext.eval.ruler prepare --split test         # 500 prompts per task and length; about an hour on CPU
```

Prepared data goes to `data_cache/` (set `POSEXT_DATA_CACHE` to move it). Models and datasets go to the usual Hugging Face cache
(`HF_HOME`).

## Repository map

```
posext/                  the Python package
  models/                OLMo-2 with our rotary changes (olmo2_posext.py), the learned
                         positional parameters (positional.py), loading and saving (build.py)
  data/                  PG-19 chunks and training batches
  train.py, config.py    training, and the YAML config it reads
  rq4.py, longlora.py    LoRA and LongLoRA
  eval/                  ppl, passkey, ruler, shortctx; error analysis by needle depth
                         (ruler_depth, passkey_depth); per-head attention (head_attention, head_sets)
  baselines/             YaRN grid search
  pipeline.py            train -> validate -> select -> test, as cluster jobs
configs/                 one YAML per experiment
  rq1/                   training-free baselines; learned frequencies and temperature
  rq3/                   DaRoPE
  rq4/                   AdaRoPE, LoRA, LongLoRA, full fine-tuning
  archive/               early runs, kept for the record
results/paper/           every result in the paper, with the exact config of each trained run
scripts/analysis/        rebuilds the paper's tables; plots
scripts/scc/             job scripts for the BU cluster
report/final/            LaTeX source of the paper
tests/                   CPU tests
Documentation/           proposal, reference papers, analysis notes
```

Good places to start reading: [`Documentation/positional_parameters.md`](Documentation/positional_parameters.md) explains the
learned parameters, and [`results/README.md`](results/README.md) describes the result files. [`CLAUDE.md`](CLAUDE.md) records the
engineering decisions in detail.

**Names.** The code uses some older names for the paper's methods:

| Paper | Config | Results | Name in job scripts |
|---|---|---|---|
| Base model | `rq1/none.yaml` | `main/base` | `base_none` |
| YaRN, tuned | `rq1/yarn_tuned.yaml` | `main/yarn_tuned` | `base_yarn_tuned` |
| AdaRoPE | `rq4/pos_only_temp_head_yarn.yaml` | `main/adarope` | `pos_only` |
| DaRoPE | `rq3/darope_temp_yarn.yaml` | `main/darope` | `darope_temp_yarn` |
| LoRA Q/K | `rq4/lora_qk_yarn_tuned.yaml` | `main/lora_qk` | `lora_qk_yarn` |
| LoRA | `rq4/lora_all_yarn_tuned.yaml` | `main/lora_all` | `lora_all_yarn` |
| Full fine-tuning | `rq4/fft_yarn_tuned.yaml` | `main/fft` | `fft_yarn` |
| LongLoRA | `rq4/longlora_yarn_tuned.yaml` | `longlora` | – |

> [!IMPORTANT]
> The files in `configs/` are starting points for the learning-rate sweeps, so they do not always hold the final settings. The
> AdaRoPE one, for example, starts from default YaRN at a higher learning rate. To reproduce a number, use the `config.yaml` saved
> next to it in `results/paper/`.

## Replicate one run

This trains AdaRoPE (seed 0) and runs the paper's test evaluations. It works on any machine with a suitable GPU. For another
trained method or seed, change the config path.

```bash
RUN=outputs/adarope_seed0

# Train: 500 steps, about 20 minutes on an L40S
uv run python -m posext.train --config results/paper/main/adarope/seed0/config.yaml --output-dir $RUN --no-wandb

# Test
uv run python -m posext.eval.ppl      --run $RUN --split test --max-sequences 500 --out $RUN/ppl.json
uv run python -m posext.eval.passkey  --run $RUN --seed 1 --n-per-cell 100 --out $RUN/passkey.json
uv run python -m posext.eval.ruler run --run $RUN --split test --out $RUN/ruler.json    # several GPU-hours
uv run python -m posext.eval.shortctx --run $RUN --out $RUN/short_context.json
```

- If RULER is interrupted, run the same command again and it continues. For a quick look, add `--max-samples 20`.
- If training is interrupted, add `--resume`.
- The baselines need no training. Replace `--run $RUN` with one of these, and choose another `--out` path:
  - base model: `--pos-mode none`
  - tuned YaRN: `--pos-mode yarn --factor 4 --beta-fast 64 --beta-slow 2 --attention-factor 1.2`
- Compare your output with the files of the same name in `results/paper/main/adarope/seed0/`. Expect small differences: bf16
  generation is not exactly repeatable, so compare scores, not individual answers.

## Replicate the paper

### Tables and figures from the saved results

No GPU needed:

```bash
uv run python scripts/analysis/paper_results.py                        # all result tables -> results/paper/TABLES.md
uv run --with matplotlib python report/final/figures/make_figs.py      # Figures 1-3
cd report/final && latexmk -pdf main.tex                               # the paper (needs LaTeX)
```

### Experiments

Each trained run below can be repeated as in [Replicate one run](#replicate-one-run), using the `config.yaml` in its folder under
`results/paper/`. Table and figure numbers are those of the final paper.

| In the paper | Folder | Notes |
|---|---|---|
| Tables 2 and 4–8, Figures 1–3: main comparison | `main/` | 3 seeds per trained method |
| Table 3: each half of AdaRoPE alone | `controls/` | AdaRoPE with the other half's gradient clipped to 0 (`train.clip_temp: 0` or `train.clip_freq: 0`) |
| Section 5.1: LongLoRA | `longlora/` | 1 seed |
| Table 9: AdaRoPE stopped early | `early_stop/` | evaluate `$RUN/snapshots/step_100` of an AdaRoPE run |
| Table 10: frequencies of layers 8–13 reset | `reset_layers_8_13/` | evaluate an AdaRoPE run with the reset flags below |
| Table 11: ablations | `ablations/` | preliminary protocol: 100 training sequences instead of 500, so not comparable to Table 2 |
| Table 12: DaRoPE versions | `darope_variants/` | 1 seed; `main/darope` is the last row |
| Appendix D: YaRN tuning | – | `uv run python -m posext.baselines.yarn_grid --device cuda --out-dir outputs/yarn_grid` |

**Reset (Table 10).** Add these flags to the `ppl`, `passkey` and `ruler run` commands. Nothing is retrained. Choose new
`--out` paths so you keep the original run's results.

```bash
--reset-pos-params a --reset-pos-layers 8,9,10,11,12,13
```

**Error analysis (Figure 3, Tables 7 and 8).** This reads the saved predictions, so it needs no GPU:

```bash
uv run python -m posext.eval.ruler_depth analyze --pred-dir outputs/ruler/adarope_seed0/test --out $RUN/ruler_by_depth.json
uv run python -m posext.eval.passkey_depth analyze $RUN/passkey.json --out-dir $RUN/passkey_depth
```

**Attention per head (Section 5.2, Appendix A).** This measures how much each head attends to the passkey digits or RULER needles:

```bash
uv run python -m posext.eval.head_attention run --run $RUN --task passkey --lengths 16384 --n-per-cell 20 \
    --paired-seeds --row-stats --out outputs/head_attention/adarope_passkey.json
uv run python -m posext.eval.head_attention run --run $RUN --task niah_multikey_2 --lengths 16384 --n 100 --split test \
    --max-new-tokens 48 --out outputs/head_attention/adarope_multikey.json
uv run python -m posext.eval.head_attention summarize outputs/head_attention/*.json
```

The small LoRA runs in Appendix A (LoRA on a few layers, together with AdaRoPE) train directly from `configs/rq4/lora_qk_L*.yaml`.
Method and findings: [`Documentation/head_attention_analysis.md`](Documentation/head_attention_analysis.md).

## Running on the BU SCC

We ran everything on Boston University's Shared Computing Cluster. The scripts in `scripts/scc/` queue training, validation,
selection and testing as dependent jobs. They assume our project, `cs599b1`. For another project, change `#$ -P cs599b1` in the
`.qsub` files and the paths at the top of `env.sh`. On another cluster, use the commands above instead.

**Set up once, on a login node,** from a checkout under `/projectnb` (the home quota is too small):

```bash
source scripts/scc/env.sh             # puts every cache on /projectnb; run this in each new shell
bash scripts/scc/setup.sh             # installs uv and the packages
bash scripts/scc/ruler_setup.sh       # downloads RULER; the jobs generate its prompts when needed
```

**One run from its saved config:**

```bash
bash scripts/scc/pipeline.sh results/paper/main/adarope/seed1/config.yaml --name repro_adarope_s1 \
    --passkey-n-per-cell 100 --test-ppl-max-sequences 500 --ruler-split-tasks
```

Add `--dry-run` to see the jobs without submitting them, and `--gpu-memory 48G` for full fine-tuning.

**The main comparison from scratch,** including the learning-rate sweeps. `PREFIX` names this batch of runs:

```bash
export PREFIX=repro

# Seed 0: sweep learning rates, select on RULER validation, test the winner; plus the two baselines
for arm in base_none base_yarn_tuned pos_only darope_temp_yarn lora_qk_yarn lora_all_yarn fft_yarn; do
  ONLY=${PREFIX}_${arm} bash scripts/scc/queue_experiment_plan.sh
done

# Seeds 1 and 2, at the selected learning rates
export FFT_LR=1e-5 DAROPE_TEMP_YARN_LR=3e-5
for arm in pos_only darope_temp_yarn lora_qk_yarn lora_all_yarn fft_yarn; do
  ONLY=${PREFIX}_${arm}_s1,${PREFIX}_${arm}_s2 bash scripts/scc/queue_experiment_plan.sh
done
```

The script's header lists its other runs, such as the controls (`freq_only`, `temp_only`) and the DaRoPE versions. Use `--dry-run`
first: this is a large batch, and testing one model on RULER alone takes about 5 GPU-hours.

**Afterwards:**

```bash
uv run python -m posext.pipeline status outputs/sweeps/${PREFIX}_*            # progress and scores
bash scripts/scc/pipeline.sh shortctx outputs/sweeps/${PREFIX}_pos_only       # short-context benchmarks
```

Trained models are in `outputs/sweeps/<name>/runs/` and test results in `results/sweeps/<name>/`; git ignores both. If a job fails
or runs out of time, submit the same command again: finished work is skipped and the rest resumes.

To try the whole chain cheaply first, add a tiny budget. The scores will be meaningless:

```bash
bash scripts/scc/pipeline.sh configs/rq1/learned_freq_shared.yaml --name smoke_test --sweep train.steps=20 \
    --ppl-max-sequences 2 --passkey-n-per-cell 1 --ruler-tasks niah_single_1 --ruler-lengths 4096 --ruler-max-samples 20
```

## Authors and license

Adithya Darshan Nayak, Nandini Narvekar and Francesco Zeolla, Boston University.

Released under the [Apache 2.0 license](LICENSE). The model code is adapted from Hugging Face
[transformers](https://github.com/huggingface/transformers) 4.57.1, and the RULER data and scoring come from
[NVIDIA RULER](https://github.com/NVIDIA/RULER). Code adapted from other projects is credited in the file headers.
