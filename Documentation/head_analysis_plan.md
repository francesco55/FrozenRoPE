# Head analysis plan

Written 2026-12-15. Status: **planned, nothing implemented.** Expands step 2 of `next_steps_plan.md` (contribution 3).

## Hypothesis

> Positional parameters repair how much a retrieval head attends to the needle, but picking the right needle among
> lookalikes needs W_Q/W_K to change.

**Why we expect it.** For fixed inputs, temperature scales all of a head's logits equally: it sharpens attention but
cannot change which token ranks first. Frequencies can change the ranking, but only through position, not through key
content. Test RULER @16k fits this: AdaRoPE is near ceiling on single_1/2 but scores 0.4 / 0.4 / 0.6 on multikey_2
(3 seeds), where LoRA Q/K scores 12.4 / 9.0 / 18.8.

**Scope.** Test this one claim, not a survey of all 256 heads. Finding retrieval heads is not our contribution
(Wu et al. 2024; AdaRoPE does it too); comparing them across methods trained on the same data is.

## Setup

- **Models:** base, tuned YaRN, AdaRoPE, LoRA Q/K. Full FT if the `d1214_fft_yarn` rerun is ready. DaRoPE later.
- **Lengths:** 4k (base works, so head roles are defined there) and 16k (base fails).
- **Prompts:** identical for every model, gold answer teacher-forced. Choose heads on validation, report on test.

| Task | What it isolates |
|---|---|
| niah_single_1 | finding the needle (AdaRoPE succeeds) |
| niah_multikey_1 | mixed results: compare correct and wrong prompts within one model |
| niah_multikey_2 | choosing among distractors (AdaRoPE fails, LoRA Q/K partly succeeds) |
| passkey | AdaRoPE continues the filler text at 16k despite solving single_1 |

## Measures

All are per head, at the **answer positions**: the tokens whose next-token prediction is a gold value token.

| Measure | Definition |
|---|---|
| Retrieval score | share of answer positions where the top-attended token is the gold token being copied |
| Needle mass | attention summed over the gold value tokens |
| Selectivity | gold mass / (gold mass + mass on all distractor values) |
| Logit margin | max pre-softmax logit on the gold value - max on any distractor value |
| Role scores | induction, previous-token and first-token (sink) attention; entropy |

Selectivity and margin need distractors, so they apply to the multikey tasks only. For single_1 and passkey, take the
margin against the best non-needle token.

## Steps

### 1. Find the retrieval heads (base, 4k)
Rank heads by retrieval score. Keep the top ~10, plus random heads from the same layers as a control.

### 2. Check whether heads keep their role (every model, 4k and 16k)
Spearman correlation of each role score with base@4k, and overlap of the top 10 retrieval heads.
High overlap: the method *restores* existing heads. Low overlap: it *recruits* new ones.

### 3. Explain the failures (main result)
Needle mass, selectivity and margin for the retrieval heads. Compare correct with wrong prompts within each model, and
the same prompt across models.

| Pattern | Failure type |
|---|---|
| low needle mass, positive margin | **dilution:** gold beats the distractors, but attention is too spread out |
| negative margin | **confusion:** the head prefers a wrong needle |
| high mass and margin, wrong answer | **downstream:** found it, did not output it (our guess for passkey) |

**Prediction (multikey_2 @16k):** relative to YaRN, AdaRoPE raises mass but not margin; LoRA Q/K raises both.
Compare margins by sign or by selectivity as well as size: temperature rescales the logits, so margin size alone is
not comparable across models.

### 4. Did training change the retrieval heads? (no GPU)
Per-head change from the tuned-YaRN start: ‖Δa‖ and Δtemperature for AdaRoPE, ‖ΔW_Q‖ and ‖ΔW_K‖ for LoRA Q/K.
Correlate with the step 1 retrieval score.

### 5. Test causality
Attention alone does not show that a head matters.
- **Transplant:** put AdaRoPE's parameters into tuned YaRN for *only* the top 10 heads (control: 10 random heads). The
  backbone is identical, so the swap is clean. If it recovers most of the gain, those heads explain the extension.
- **Ablate:** the top 10 vs 10 random heads, and measure the accuracy drop.

## Report outputs

1. **Main figure:** needle mass vs logit margin, multikey_2 @16k, one panel per model, coloured by correct/wrong.
2. **Table:** role correlation, top-10 overlap, transplant and ablation accuracy.
3. **Optional:** one attention example per failure type, chosen after the numbers.

## Implementation and cost

- **Never build full attention maps:** 16 heads x 16k x 16k in fp32 is ~17 GB per layer. Compute only the rows of the
  answer positions, from the rotated (and temperature-scaled) queries and keys in the attention forward of
  `posext/models/olmo2_posext.py`. SDPA does not return weights.
- **Reuse:** needle and distractor locations from `posext/eval/ruler_depth.py` (`parse_needles`).
- **GPU (steps 1-3):** 100 prompts x 4 tasks x 4 models x 2 lengths = 3,200 forward passes. RULER takes ~1 s per sample
  *with* generation, so this should be under 1 GPU-hour. Step 5 needs generation and is extra.
- **Priority** (report due 2026-12-17): 1 -> 3 -> 4 -> transplant. Cut step 2 and the ablation first.

## If the hypothesis fails

If AdaRoPE's margin is already positive on multikey_2, the problem is dilution or downstream, not Q/K matching. That is
still reportable, but contribution 3 must be reworded as a description of the heads.

## Caveats

- Attention is evidence, not proof: only step 5 supports causal wording.
- One backbone (OLMo-2-1B) and one seed per model, unless repeated on the seed 1-2 runs.
- Teacher forcing shows what a head does on the correct continuation, not along the model's own wrong generation.
- Base @16k is a failure reference, not a role reference.
