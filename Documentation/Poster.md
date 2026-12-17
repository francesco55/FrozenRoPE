# Poster

Here is the current rough version of the poster:

Layer top to bottom:

1. (in three panels) motivation, problem intro, why its hard, our evaluations

2. (one panel) example of a RULER prompt and response from diff models

3. ![alt text](image-1.png)

4. (in two panels) ![alt text](image-2.png) with descriptive text on the right hand side

5. Next Steps (maybe Takeaways as well) - looser in format

---

## Part 1: Motivation, problem, approach, evaluation

### 1. Why does it matter?

- LLMs are trained on a fixed window. OLMo-2-1B reads **4k tokens**; used naively beyond it,
  it collapses (RULER 73 at 4k → **0** at 16k; perplexity 16 → 430).
- Training-free fixes like **YaRN** extend the window but **degrade short context**:
  RULER at 4k drops 73 → **46** on our OLMo-2 (LLaMA 8B: 82 → 76 at 8k; AdaRoPE).
- Training to extend the window is expensive: fully fine-tuning a 7B model to **4×** its context length (4k → 16k) takes **16 h on 8× A100** (LongLoRA).
- Fine-tuning weights risks **forgetting** what the model already knows. AdaRoPE leaves every
  weight frozen.
- **What is the most parameter efficient way to extend a model's context?**

### 2. Why is it hard?

- **Unseen angles:** RoPE encodes position as rotations. The slow bands never complete a
  turn in 4k tokens, so at 16k they reach angles the model never saw.
- **Fixed rules fall short:** PI squeezes every band and blurs nearby positions: answers come
  out with digits dropped or swapped (RULER@16k: 0). YaRN applies one hand-set rule to every
  head.
- **Diluted attention:** 4× more tokens compete for attention, so the relevant one gets less.
  Fixing frequencies alone keeps text fluent but retrieval collapses (~1 vs 53 with temperature).

### 3. What are the methods?

| Method | What it does | Params |
|---|---|---|
| YaRN (tuned) | slows the slow bands by a hand-set formula; same for every head | 0 |
| **AdaRoPE** | learns band speeds and temperatures separately for each head | **16.9K** |
| LoRA on Q/K | adapts the query/key weights on top of YaRN | 1.05M |
| LoRA (all linears) | adapts every layer's weights on top of YaRN | 6.03M |
| Full fine-tuning | retrains every weight on top of YaRN | 1.48B |

What we learn, starting from tuned YaRN:
- **Band speed:** how fast each head's positional "arrows" turn, so 16k positions land on
  familiar angles while fast bands keep local detail.
- **Temperature:** sharpens each head's attention as the context grows; unchanged up to 4k.

### 4. How do we evaluate?

- **Train:** 500 PG-19 sequences × 16k tokens, next-word prediction only. Same data for every method.
- **Change:** only the method's trainable parameters; the rest stays frozen.
- **Validate:** RULER validation set at 16k to pick the learning rate.
- **Test:** RULER (8 needle-in-a-haystack tasks, 12,000 prompts at 4k/8k/16k), passkey retrieval,
  PG-19 perplexity. Results shown at 16k.
- **Regression check:** the same test metrics at 4k, tracked against the base model.

---

## Part 1: poster copy (final length)

Short versions of the bullets above, at the length they can take on the poster.
★ = key point, gets a full sentence; everything else stays a few words.

### Why does it matter?

- **Fixed length:** trained on 4k; breaks beyond (RULER: 73 → 0 at 16k)
- **YaRN:** training-free, but hurts short context (RULER@4k: 73 → 46)
- **Fine-tuning is costly:** 7B, 4× context = 16 h on 8× A100 (LongLoRA)
- **Forgetting:** updating weights risks losing what the model knows
- ★ **What is the most parameter-efficient way to extend a model's context?**

### Why is it hard?

- ★ **Unseen angles:** beyond 4k, slow RoPE bands rotate to angles the model never saw.
- **Fixed rules:** PI blurs nearby positions; YaRN uses one rule for every head
- ★ **Diluted attention:** 4× more tokens dilute attention on the one that matters.
  Frequencies alone: RULER@16k ≈ 1. Add temperature: 53.

### What are the methods?

| Method | What it does | Params |
|---|---|---|
| YaRN | slows the slow bands by a hand-set formula; same for every head | 0 |
| **AdaRoPE** | learns band speeds and temperatures separately for each head | **16.9K** |
| LoRA Q/K | adapts query/key weights (+ YaRN) | 1.05M |
| LoRA | adapts every layer (+ YaRN) | 6.03M |
| Full FT | retrains all weights (+ YaRN) | 1.48B |

- 🎛️ **Band speed:** re-tunes each head's rotation for 16k
- 🌡️ **Temperature:** sharpens attention as context grows
- ★ **AdaRoPE starts at tuned YaRN and learns 16.9K numbers; every model weight stays frozen.**

### How do we evaluate?

- **Train:** 500 × 16k PG-19 sequences, next-word loss
- **Validate:** RULER @16k → pick learning rate
- **Test:** RULER (8 needle tasks), passkey, perplexity
- **Regression:** same metrics at 4k vs base model
- ★ **Same data, same selection for every method; only the trainable parameters change.**

---

## Part 2: RULER example panel (layer 2)

All examples are real RULER **test** prompts at **16k** (seed 42), with greedy outputs of
YaRN (tuned) and AdaRoPE (`xpt3_pos_only`, lr 3e-3). Needle positions are in tokens
(% of context, 0 = start, 100 = just before the question), same axis as the heatmap.
Prompts are shortened: `[…]` = Paul Graham essay filler (the haystack).

### What a RULER-NIAH prompt looks like (multikey_1)

```
A special magic number is hidden within the following text. Make sure to memorize it.
I will quiz you about the number afterwards.
[… ~7,000 tokens of essays …]
  48%  One of the special magic numbers for dashing-refusal is: 5688532.     ← asked for
[…]
  51%  One of the special magic numbers for malicious-vector is: 3063211.    ← distractor
[…]
  79%  One of the special magic numbers for noiseless-dynasty is: 4537478.   ← distractor
[…]
 100%  One of the special magic numbers for hilarious-stot is: 2505169.      ← distractor
What is the special magic number for dashing-refusal mentioned in the provided text?
The special magic number for dashing-refusal mentioned in the provided text is
```

| Model | Answer | |
|---|---|---|
| YaRN | 2505169 | ✗ copies the **last** needle, right before the question |
| **AdaRoPE** | **5688532** | ✓ |

(multikey_1 test #401. LoRA Q/K, LoRA, full FT: all ✓.)

### Example 2: AdaRoPE copies the first needle (multikey_1)

```
[instruction]
   0%  One of the special magic numbers for spurious-ethyl is: 4794852.      ← distractor
[…]
  18%  One of the special magic numbers for boring-grip is: 3226333.         ← asked for
[…]  51%  real-lamb: 8466983   […]  65%  faithful-whip: 8999489   […]
What is the special magic number for boring-grip mentioned in the provided text?
```

| Model | Answer | |
|---|---|---|
| **YaRN** | **3226333** | ✓ |
| AdaRoPE | 4794852 | ✗ copies the **first** needle, at the very start |

(multikey_1 test #137. LoRA Q/K and full FT trained together with AdaRoPE (`_pos` arms) make the
same mistake; LoRA all (`_pos`) and the `_yarn` arms answer correctly.)

### Optional third example: exact match is strict (single_3, UUID)

```
  58%  One of the special magic uuids for festive-cacao is: 2ce3d822-d080-42b8-96c5-6fe7aa604892.
```
YaRN: `2ce3d822-d080-42b8-96c5` ✗ (truncated) · AdaRoPE: full UUID ✓ (single_3 test #380).
At 16k YaRN gets single_3 right in 12% of prompts, AdaRoPE in 92%.

### Poster copy (final length)

- **RULER-NIAH:** hide "magic numbers" in 16k tokens of essays, then ask for one. 8 variants:
  1 needle → several look-alike needles (multikey) → many keys/values at once.
- ★ **Exact match only: one wrong digit = wrong.**
- Example 1: needle at 48% → **YaRN** answers with the needle right before the question;
  **AdaRoPE** ✓.
- Example 2: needle at 18% → **AdaRoPE** answers with the needle at the very start; **YaRN** ✓.
- ★ **Wrong answers are rarely made up: they are real needles from the wrong place.
  YaRN over-copies the end of the text, AdaRoPE the start.**

### Numbers behind it (16k test, 500 prompts per task)

| Task | What changes | YaRN | AdaRoPE |
|---|---|---|---|
| single_1 | 1 number in repeated filler ("The grass is green…") | 50 | 99.6 |
| single_2 | 1 number in essays | 58 | 99 |
| single_3 | 1 UUID in essays | 12 | 92 |
| multikey_1 | 1 asked + 3 distractor numbers | 30 | 64 |
| multikey_2 | haystack made only of number needles | 0.4 | 0.4 |
| multikey_3 | haystack made only of UUID needles | 0 | 0 |

Which needle the wrong answer copies (multikey_1–3 pooled, wrong answers that copy a needle):
YaRN 120 from the last 10% vs 65 from the first 10%; AdaRoPE 191 from the first 10% vs 42 from
the last 10% (~10% of needles sit in each tenth).

**Caveats for the text:**
- Within **multikey_1 alone** the copy-position effect is weak: AdaRoPE copies from the first 10%
  in only 5 of 182 misses, YaRN from the last 10% in 22 of 351. The primacy/recency split is
  driven by multikey_2/3 (haystacks full of needles). Example 2 is the **only** multikey_1 prompt
  where YaRN is right and AdaRoPE copies a first-10% needle. Example 1-type cases: 8.
- YaRN's most common multikey_1 miss is **no needle value at all** (225 of 351), e.g. answering
  `?` or `mentioned in the provided text.` — the mid-context dip on the heatmap is mostly this.
- So say "over-copies", not "fails mainly by copying".

---

## Next steps (poster copy)

- *(Historical: PoSE was cut 2026-12-14, see next_steps_plan.md.)* **PoSE:** train on cheap 4k text whose positions are relabeled to span 16k.
- **DaRoPE:** slow-band positions from token content stay in trained range; ~525K parameters, between AdaRoPE and LoRA.
- **Attention analysis:** see where heads attend at 16k to explain retrieval hits and misses.
