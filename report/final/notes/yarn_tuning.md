# How YaRN was tuned

Source for `sections/experiments/baselines.tex` and the YaRN grid item in
`sections/appendix/implementation.tex`. Written 2026-12-15.

**In short:** one training-free grid search on the frozen base model, scored on validation data.
The winning settings were reused unchanged everywhere; YaRN was never re-tuned per method.

## Search

Code: `posext/baselines/yarn_grid.py` (seed 0), winner recorded 2026-11-10.

| | |
|---|---|
| Grid (144 settings) | factor {4, 6, 8} x beta_fast {8, 16, 32, 64} x beta_slow {0.5, 1, 2} x attention factor {1.0, 1.1, 1.2, 1.3} |
| Perplexity | PG-19 validation, 20 chunks of 16k tokens |
| Passkey | 12 validation prompts: lengths 4k and 16k, depths 0 / 50 / 100%, 2 per cell |
| Score | 0.5 z(-NLL at 16k) + 0.5 z(passkey accuracy over both lengths), z-scored over the grid |
| Cost | about 50 minutes on one A100 |

(Sample counts are the script defaults, which `scripts/scc/yarn_grid.qsub` uses.)

| Setting | factor | beta_fast | beta_slow | attention factor |
|---|---|---|---|---|
| Default | 4 | 32 | 1 | 0.1 ln 4 + 1 = 1.14 |
| **Tuned** | **4** | **64** | **2** | **1.2** |

Winner on validation: PPL at 16k 20.1; passkey 100% at 4k, 83% (5 of 6) at 16k.
The attention factor multiplies cos and sin, so 1.2 scales attention logits by 1.44.

## Where the tuned settings are used

- **Tuned YaRN baseline:** directly (`configs/rq1/yarn_tuned.yaml`).
- **LoRA / full fine-tuning, `_yarn` arms:** positions fixed at tuned YaRN, weights train.
- **Learned frequencies + temperature** (`xpt3_*`, `d1214` `pos_only` seeds): the starting point;
  the model equals tuned YaRN at step 0. The older `xp_*_pos` runs started from *default* YaRN,
  so do not use them as the headline comparison.
- **DaRoPE + temperature:** only the initial temperature (1.2^2 = 1.44), not the frequencies.
- **Original RQ1 configs:** not used (they start from stock RoPE).

## Caveats

1. Only six passkey prompts at 16k: one prompt moves that accuracy by 17 points.
2. The search predates two passkey changes: the 2026-11-11 fix (generated tokens all reused the
   last prompt position) and the 2026-11-12 switch to the standard prompt. No rerun was found.
3. The winner is at the edge of the grid for factor, beta_fast and beta_slow, so better settings
   may lie outside it.
4. RULER, the main retrieval metric, was not part of the score.

Tuned YaRN still held up on the larger test set: 77% passkey at 16k, against about 1% for the
default. Write "grid-tuned", not "optimal".

Not checked: the full 144-row results (`outputs/yarn_grid/grid_results.json`, not found locally),
so the margin over the runner-up is unknown.
