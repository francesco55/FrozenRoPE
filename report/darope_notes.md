# DaRoPE: notes for the final paper

As of 2026-12-16. All runs finished. `darope_temp_yarn`: lr 3e-5, 3 test seeds. Numbers marked validation stay out of the test tables.

## Takeaway

- **DaRoPE extends a frozen model only from a working long-context start, and still trails AdaRoPE** with 31x the parameters.
- What each version starts as decides what happens:
  - **4L:** starts as the original model; training destroys its 4k retrieval. RULER@16k 0.
  - **PI prior:** starts broken; training only partly repairs it. RULER@16k 0.2.
  - **On tuned YaRN (`darope_temp_yarn`):** starts as a working 16k model; training improves it. Test RULER@16k 23.9 -> 42.0 ± 0.8
    (AdaRoPE 57.0 ± 0.5).
- **Where it goes:** `darope_temp_yarn` has replaced the 4L row in the main table (3-seed test results), with one or two sentences in the
  main results; 4L and PI prior go in Appendix C as evidence that the start matters.
- **Do not claim** "DaRoPE does not work on frozen models": this version contradicts it.
- **The gain is not just the temperature:** training only the temperature reaches 30.2 at 16k (one seed), 12 points below.
- **But AdaRoPE's frequencies alone reach 49.5**, above DaRoPE, with 1/32 of its parameters.
- **No distractor benefit:** multikey_2 @16k is 1.7 ± 0.5 on test.

## Evidence

**4L, test set** (lr 3e-4, one seed; before training it equals the base model)

| | RULER 4k / 8k / 16k | PPL 4k / 8k / 16k |
|---|---|---|
| Base model | 72.8 / 0 / 0 | 13.4 / 109.3 / 425.2 |
| DaRoPE (4L) | 0.3 / 0 / 0 | 28.5 / 35.2 / 61.5 |
| DaRoPE (4L) + temp. | 1.4 / 0 / 0 | 33.4 / 40.2 / 64.7 |

**On tuned YaRN (`darope_temp_yarn`), test set**

| | Params | RULER 4k / 8k / 16k | PPL 4k / 8k / 16k | Passkey 4k / 8k / 16k (%) |
|---|---|---|---|---|
| Tuned YaRN (its start) | 0 | 46.0 / 35.0 / 23.9 | 16.1 / 17.3 / 17.3 | 98.6 / 75.8 / 77.4 |
| Temperature only (1 seed) | 512 | 67.3 / 35.3 / 30.2 | 14.5 / 14.3 / 13.3 | 96.8 / 78.8 / 58.0 |
| **DaRoPE + temp. (3 seeds)** | 525K | 63.6 ± 0.6 / 55.5 ± 0.7 / **42.0 ± 0.8** | 14.5 / 14.1 / 13.1 | 99.9 / 92.5 / 91.7 |
| Frequencies only (1 seed) | 16.4K | 61.6 / 48.5 / 49.5 | 14.6 / 14.2 / 13.1 | 99.6 / 99.8 / 80.2 |
| AdaRoPE (3 seeds) | 16.9K | 74.9 ± 1.0 / 66.3 ± 0.6 / 57.0 ± 0.5 | 13.8 / 13.4 / 12.4 | 99.9 / 100 / 2.5 |

multikey_2 at 4k / 8k / 16k (test): DaRoPE 27.3 / 11.0 / 1.7, temperature only 47.0 / 15.4 / 1.0, frequencies only 17.2 / 11.8 / 1.4,
YaRN 25.0 / 8.6 / 0.4, AdaRoPE 45.3 / 19.7 / 0.5.

**Same model, validation set** (one seed)

| | RULER 4k / 8k / 16k | PPL 4k / 8k / 16k | Passkey 4k / 8k / 16k (%) |
|---|---|---|---|
| lr 1e-5 | 62.4 / 52.0 / 38.5 | 16.8 / 14.8 / 14.4 | 100 / 84.0 / 89.8 |
| **lr 3e-5 (selected)** | 63.5 / 57.2 / **43.2** | 16.6 / 14.7 / 14.3 | 100 / 92.4 / 94.2 |
| lr 1e-4 | 64.0 / 55.2 / 37.7 | 16.5 / 14.7 / 14.3 | 99.8 / 92.8 / 75.6 |
| lr 3e-4 | 57.8 / 49.9 / 30.9 | 17.0 / 15.7 / 15.3 | 88.2 / 64.2 / 86.4 |
| Tuned YaRN (its start) | 48.7 / 37.1 / 24.1 | 18.4 / 18.0 / 18.9 | 99.0 / 74.6 / 78.6 |
| AdaRoPE (lr 3e-3) | 77.2 / 67.4 / 55.2 | 15.7 / 14.0 / 13.5 | 100 / 100 / 6.2 |

multikey_2 on validation looked better at 16k (DaRoPE 6, YaRN 0, AdaRoPE 0; 100 prompts): the test set did not confirm it.

**PI prior, test set** (one seed)

| | RULER 4k / 8k / 16k | PPL 4k / 8k / 16k | Passkey 4k / 8k / 16k (%) |
|---|---|---|---|
| No temp., lr 1e-4 | not run (val 0.0 at 16k) | 19.2 / 20.7 / 21.3 | 40.4 / 17.6 / 0 |
| + temp., lr 3e-4 | 19.0 / 11.8 / 0.2 | 18.3 / 19.3 / 18.7 | 71.2 / 0 / 0 |

**PI prior, validation set** (one seed; do not mix with the test table)

| | PPL 4k / 8k / 16k | Passkey 4k / 8k / 16k (%) | RULER 4k / 8k / 16k |
|---|---|---|---|
| Untrained, no temp. | 152.7 / 222.9 / 299.2 | 0 / 0 / 0 | 0 / 0 / 0 |
| No temp., lr 1e-4 | 21.8 / 21.1 / 22.2 | 42.0 / 16.0 / 0 | 3.5 / 1.4 / 0.0 |
| + temp., lr 1e-4 | 20.2 / 18.7 / 18.7 | 55.2 / 19.6 / 0.4 | 14.6 / 9.0 / 0.3 |
| + temp., lr 3e-4 | 20.7 / 19.8 / 19.9 | 71.8 / 0.8 / 0 | 21.0 / 11.8 / 0.3 |

**Untrained PPL at 4k** (3 validation chunks, run locally: a diagnostic, not a result)

| | No temp. | f = 1.2 |
|---|---|---|
| Original model | 14.3 | |
| PI prior (slow bands /4, fast bands unchanged) | 162.4 | 185.7 |
| Same + default YaRN ramp on the fast bands | 43.5 | 23.4 |
| Same + tuned YaRN ramp | | 17.2 |

## What we can say

1. **More trained parameters do not guarantee a better result.** DaRoPE trains 525K, 31x AdaRoPE's 16.9K, and its best version is 15 points behind at 16k (test). Supports the trade-off section.
2. **Keeping angles in the trained range is not enough.** The PI prior does this and still fails at 16k.
3. **Neighbouring bands must agree about distance.** Same slow bands, no temperature: adding YaRN's ramp cuts untrained PPL@4k from 162 to 43.
4. **Lower perplexity does not mean retrieval.** 4L cuts 16k PPL from 425 to 62 and loses nearly all RULER@4k.
5. **Temperature does not rescue 4L or the PI prior.** It lowers PI-prior PPL@16k (22.2 to 18.7 at lr 1e-4), not 16k retrieval.
6. **The start matters.** The PI prior and `darope_temp_yarn` train the same parameters and differ only in the fixed fast bands:
   test RULER@16k 0.2 vs 42.0. (Each at its own selected lr.)
7. **DaRoPE's coordinate adds something beyond the temperature:** 42.0 vs 30.2 at 16k for temperature only (one seed, lr 3e-3 vs 3e-5).
8. **It keeps passkey,** where AdaRoPE collapses: 92% vs 2% at 16k.
9. **No distractor benefit.** multikey_2 @16k 1.7 ± 0.5 vs 0.5 ± 0.1 (AdaRoPE) and 13.4 ± 5.0 (LoRA Q/K). The proposal's hypothesis is not supported.

## What we cannot say

1. **How much of the 12 points over temperature-only comes from content.** DaRoPE trains both w (content) and α (a position-only
   weight), and the control has one seed and another learning rate.
2. **That 4L and the PI prior fail on distractors specifically.** They fail the easy needles too.
3. **That the positional prior is unimportant because alpha barely moved.** Alpha shares w's learning rate; at 3e-4 over 500 steps it can move only about 0.15.
4. **That the content term is just noise.** In the PI-prior run at lr 1e-4 it moves a typical token by about 47 positions, but replacing it with a per-head average raises PPL@4k from 20 to 88 (2 chunks).
5. **Anything against the original paper.** It trains from scratch, with a different start and a warmup + cosine schedule.

## Edits to the current draft

Done 2026-12-16: main table row, `tables/darope.tex` rows, multikey_2 answer, alpha's learning-rate reason, controls table
(`tables/freq_temp_controls.tex`), one factual paragraph on the starting point, limitations TODO.

Still open:
1. `appendix/darope.tex`: expand "The starting point matters" with the text below.
2. `methods/darope.tex`: past tense; add the 4L, PI-prior and tuned-YaRN versions, the temperature, and the differences from the paper.
3. `limitations.tex`: one seed for 4L, PI prior and the controls; constant learning rate, 500 steps, shared rate for w and alpha.

## What the outcome means

Between YaRN (23.9) and AdaRoPE (57.0): the start was a large part of the problem, but content positions do not justify 31x the parameters.

## Suggested text

**Main results, one sentence**

> More trained parameters do not guarantee a better result: DaRoPE trains 31 times more parameters than AdaRoPE. With a trained temperature it extends context only when it starts from tuned YaRN, and it still trails AdaRoPE at 16k (42.0 against 57.0; Appendix C).

**Appendix C, replacing the explanation in the 4L paragraph**

> The prior weight $\alpha_h$ stays close to its initial value, partly because it shares a learning rate with $w_h$ and can move only about 0.15 in 500 steps. The content term therefore causes most of the change. It shifts each token's slow-band position, including inside the first 4k tokens, where the frozen model expects exact positions. A coordinate that reaches 16k also produces slow-band angles the model never saw in pretraining. We did not separate these two causes.

**Appendix C, new paragraph**

> **Keeping positions in range is not enough.** We also bounded the coordinate by $L$ and compressed positions by four on the slow bands, so that their angles stay within the pretraining range up to 16k. This version starts broken: the slow bands are compressed but the neighbouring fast bands are not, so they disagree about distance. Before training, validation perplexity at 4k is 153 without a temperature. Training lowers it to 22, or 20 with a temperature, but neither version retrieves the passkey at 16k (at most 0.4%). The two designs fail from opposite sides: the $4L$ coordinate starts as the original model and training destroys its short-context retrieval, while the bounded one starts broken and is only partly repaired. Starting the same model from tuned YaRN instead, which changes only the fixed fast bands, raises RULER at 16k from 0.2 to 42.0. On a frozen model the starting point matters, not only the number of trained parameters.

**Appendix C, the proposal's hypothesis**

> We expected content-dependent positions to help when many distractors are present (multikey\_2), where AdaRoPE fails. The $4L$ and bounded versions cannot test this, because they also fail the retrieval tasks without distractors. Starting from tuned YaRN, DaRoPE reaches 1.7 on multikey\_2 at 16k, against 0.5 for AdaRoPE, so we find no such benefit.
