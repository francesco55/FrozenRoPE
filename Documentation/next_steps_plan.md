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

- [ ] Code: let `darope` take the AdaScale temperature (it is a separate mode now, without temperature).
  Without one it will probably fail like frequency-only training did (RULER@16k ≈ 1 vs 53).
  Identity test at init (w = 0, α = 1, temperature at the tuned-YaRN start).
- [ ] Configs: `darope` alone (no temperature) and `darope + temp`; lr sweep.
- [ ] Baseline: DaRoPE at init, no training (eval only).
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

- [ ] Rerun with fp32 master weights + bf16 autocast (the `feat/rq4-full-ft` implementation). Same lr grid.
- [ ] Check that weights move (diff vs base) before trusting the numbers.

## 4. More seeds

Every headline number is from one seed.

- [ ] Seeds 1 and 2 at the selected lr for AdaRoPE, LoRA Q/K, LoRA, full FT (after the fix) and DaRoPE.
  YaRN is training-free: no extra seeds.
- [ ] Report mean ± spread, and recheck the claims that depend on small gaps (AdaRoPE vs LoRA Q/K at 16k).

## 5. MMLU (forgetting check)

A check of our "frozen weights = no forgetting" claim, not a result in itself.

- [ ] MMLU via lm-eval for every final arm + base (add the task to `posext/eval/shortctx.py`).
- [ ] Optional, same call: HellaSwag / ARC-E / PIQA (promised in the proposal, never run).
