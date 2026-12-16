# Head analysis: branch review and next steps

2026-12-15. Reviews Nandini's `origin/feature/head-attention-analysis` (`f856230`) against `head_analysis_plan.md`. Where
they differ, **this file is the current plan.** Raw results on SCC were not readable. "Local check" = stock OLMo-2 @4k,
10 passkey prompts: a reason to recheck @16k, not a result for the report.

## Verdict

**Build on the branch to support other head analysis**

| | Branch | `head_analysis_plan.md` |
|---|---|---|
| Question | Why does pos-only (AdaRoPE) solve RULER but fail passkey? | Does picking the right needle among lookalikes need W_Q/W_K to change? |
| Status | run; answered in part | not implemented; the branch does not cover it |
| Missing | attention on the wrong needles | layer-by-layer view; ablating more than 10 heads |

Keep the two apart in the report: passkey is something training *lost* (tuned YaRN gets 83-90%), multikey is what
positions may *not be able* to do.

## What holds (passkey @16k)

- Late heads lose the needle in pos-only: mean mass of 5 late heads 0.08, vs 0.48 YaRN and 0.60 LoRA Q/K.
- Late needle heads are necessary: silencing 21 of them takes LoRA Q/K from 100% to 0%. Local check agrees.
- The fix is not local to them: LoRA on layers 0-5 alone gives 71% and restores part of their attention.

## Fixes

**Before using it in the report**
- [ ] **F1 Early heads "find the key" is doubtful.** The score counts the whole key sentence, averaged over all answer
  tokens. See the example below.
- [ ] **F2 Invalid model.** "Full FT + pos" (`xpt3_fft_pos`) has the bf16 bug. Use `d1214_fft_yarn` or drop the row.
- [ ] **F3 Wrong claim.** Passkey does not follow late-layer attention in the "same order on every column": LoRA on layers
  8-13 has more late-head mass than 0-5 (0.41 vs 0.39) but lower passkey (62% vs 71%). Say "roughly tracks".
- [ ] **F4 Causal table is not paired.** Baselines and interventions share no 16k keys (different `--lengths`).
- [ ] **F5 Knockout control too weak.** 15 control heads vs 21. Local check: silencing 21 *random* heads in the same layers
  also hurts (log p of the digits -0.3 -> -4.3, vs -12.1 for the needle heads).
- [ ] **F6 Untested claims.** "The split comes from the filler" and "multikey attention is spread over the distractors":
  test or reword.

**Code**
- [ ] **F7 After merging, `xpt3_pos_only` does not load** (nor should the other `xpt3_*` runs): the loader refuses configs
  saved before `darope.length`.
- [ ] **F8 Head lists and averages cannot be regenerated** from committed code (8 retrieval heads, 21 late heads, λ table).

### Example for F1

Key 25721; bold = what counts as the needle today:

> ...The grass is green. **The pass key is 25721. Remember it. 25721 is the pass key.** The sky is blue... What is the
> pass key? The pass key is ___

A head looking at "The pass key is" scores as "found the key" without reading the number. Head L4H1 (local check):

| Must produce | How hard | Attention on sentence | Attention on digits |
|---|---|---|---|
| " " (space) | trivial | 60% | 0% |
| "257" | **the real test** | 84% | **1%** |
| "21" | easy: copy what follows "257" | 99% | 99% |

The branch's average (~81%) looks like success, but the head barely looks at the number when it matters.

## Next steps

- [ ] **1. Resolve versioning** (no conflicts, tests pass), with F7, F2 and F3 fixed. Ask Nandini to share `outputs/head_attention/`.
- [ ] **2. Redo passkey @16k:** digits only, per answer token, same prompts for every variant, 21-head control matched per
  layer (F1, F4, F5).
- [ ] **3. Find what broke passkey:** in pos-only, reset only the temperature (`tau`, `gamma`), then only the frequencies
  (`a`), to the YaRN start. If frequencies are the cause, our temperature-drift claim (`depth_analysis.md`, poster) is wrong.
- [ ] **4. Multikey_1/2 @16k** (YaRN, pos-only, LoRA Q/K; >= 100 prompts per task): add attention on the distractor values,
  **selectivity** = gold / (gold + distractors), and the sign of the gold - best distractor logit, at the first content token.
  Prediction: pos-only raises needle mass but not selectivity; LoRA Q/K raises both.

Skip for now: training only the retrieval heads (early layers matter too), and temperature from entropy (it does not
show whether attention is on the *right* token).

## What the report can say

| Claim | Status |
|---|---|
| Pos-only has less needle attention in late heads on passkey | supported (one seed) |
| Late needle heads are necessary for passkey | supported; needs the matched control |
| Pos-only's early heads find the key | open (step 2) |
| Temperature drift causes the passkey failure | open (unlikely) (step 3) |
| Multi-needle retrieval needs W_Q/W_K changes | open (step 4) |
| Full fine-tuning restores the same heads | not supported (F2) |
