# Experiment Plan

> **Outdated (superseded 2026-12-14).** Arm list replaced by `next_steps_plan.md` and `scripts/scc/queue_experiment_plan.sh` (no PoSE arm, adds DaRoPE and seeds). Kept as a record; do not act on it. Current plan: `next_steps_plan.md`.

Some of these have been trained in the correct data setting, others not. Some have been trained in the correct data setting but we did not do validation with RULER or testing with it. In the end we want the following.

YaRN below means YaRN or PI
Runs: 
- Train our positional extension only variations 
- Q/K LoRA w/ YaRN
- Q/K LoRA w/ PosExt
- FFT w/ YaRN
- FFT w/ PoSExt
- LoRA all linears w/ YaRN
- LoRA all linears w/ PosExt

Test & Validation for PK are currently 150 examples - 50 per length
- Switch to 500 per length validation

RULER: 4k per length, 12k in total
- Can do a smaller subset for validation
    - 2400 for validation

For each Model:
Train:
- Same 500 unique data points
Validate:
- 2400 RULER validation set (probably just at the end of training not over time)
    - Maybe want to do 500 per context length passkey tracked during training to see no overfitting?
Test:
- PPL 500 per length
- PassKey 500 per length
- RULER - same 12k test set as before

The end product is a graph with training cost on x axis, and a retrieval metric on y axis for each model to show the tradeoff.
- we can scale compute later to see how each approach scales on these tasks. 
- sounds like FLOPs won't show much of a comparison