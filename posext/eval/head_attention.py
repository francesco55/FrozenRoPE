"""Per-head attention diagnostics: which heads look at the needle, and does the model use them?

For each prompt (passkey or single-answer RULER NIAH) we append the gold answer (teacher forcing)
and run one full forward pass. For the *answer rows* (the last prompt token and every answer token
except the last, i.e. the rows that predict the answer tokens) we record, per layer and head:

- `needle`:  attention mass on the needle tokens (the key's digit tokens for passkey, the gold value
             for RULER)
- `needle_line`: passkey only, mass on the whole key line (what `needle` meant before 2026-12-16)
- `sink`:    mass on the first `--sink-tokens` tokens
- `local`:   mass on the `--local-tokens` keys right before the query row
- `entropy`: entropy of the attention row (nats); log(n_keys) is the uniform maximum
- `argmax_needle`: share of answer rows whose most-attended key is a needle token

averaged over the answer rows. With `--row-stats` the needle / distractor / argmax stats are also
stored per answer row for the late layers (`--row-layers`), so e.g. the row writing "416" can be told
apart from the row writing "15" (an averaged stat mixes them). Per sample we also store the greedy prediction (correct or not), the
teacher-forced log-probability of the gold answer, and the rank of its first token, so "the heads
find the needle but the answer is not produced" can be told apart from "nothing finds the needle".
For RULER multikey, `distractor_margin` = log p(gold) - log p(best distractor value) at the answer
token where the two first differ (usually the first content token): > 0 means the gold value wins.

The rows are computed from the same rotated (and temperature-scaled) queries and keys the model
uses: the attention function is wrapped for the duration of the call (`record_attention`), the
model code is unchanged. Only the answer rows are materialized (H x rows x T), never T x T.

Usage (GPU, one model per call; trained run or training-free mode, same flags as the other evals):
    python -m posext.eval.head_attention run --run outputs/sweeps/<...>/<variant> \
        --task passkey --lengths 16384 --n 50 --out outputs/head_attention/pos_only.json
    python -m posext.eval.head_attention run --pos-mode none --task niah_single_1 --lengths 4096 ...
    python -m posext.eval.head_attention summarize outputs/head_attention/*.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from posext.eval.common import add_model_args, greedy_generate, load_eval_model, model_source
from posext.models.build import reset_positional

logger = logging.getLogger("posext.eval.head_attention")

STATS = ("needle", "needle_line", "sink", "local", "entropy", "argmax_needle", "distractor", "argmax_distractor", "copy")
NEEDLE_RE = re.compile(r"One of the special magic \w+ for (\S+) is: ([^\s.]+(?:\.\d+)?)")
SINGLE_ANSWER_TASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
)


@dataclass
class Probe:
    """One prompt with its needle span(s) and gold answer tokens."""

    task: str
    length: int
    depth: float               # needle centre / prompt length
    prompt_ids: list[int]
    answer_ids: list[int]      # gold continuation (teacher forced)
    needle_mask: list[bool]    # per prompt token
    gold: str                  # what scoring looks for in the generation
    index: int
    answer_text_tokens: list[str] = field(default_factory=list)  # decoded answer tokens (whitespace check)
    distractor_mask: list[bool] = field(default_factory=list)  # per prompt token: other needles' values (RULER)
    line_mask: list[bool] = field(default_factory=list)  # per prompt token: whole key line (passkey)
    distractor_answers: list[list[int]] = field(default_factory=list)  # answer ids of each other value (RULER)


# ----------------------------------------------------------------------------------------
# Recording attention rows.


class _Recorder:
    """Collects per-layer statistics of the selected query rows during one forward pass."""

    def __init__(
        self,
        rows: torch.Tensor,
        needle: torch.Tensor,
        sink_tokens: int,
        local_tokens: int,
        *,
        distractor: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        content: torch.Tensor | None = None,
        line: torch.Tensor | None = None,
        row_layers: tuple[int, ...] = (),
    ):
        self.rows = rows                  # (R,) query indices
        self.needle = needle              # (T,) bool
        self.distractor = distractor if distractor is not None else torch.zeros_like(needle)
        self.line = line if line is not None else torch.zeros_like(needle)
        self.row_layers = set(row_layers)
        self.row_stats: dict[int, dict[str, torch.Tensor]] = {}  # layer -> stat -> (H, R)
        self.ids = ids                    # (T,) token ids (for the copy score)
        self.targets = targets            # (R,) token each row predicts
        self.content = content            # (R,) bool: row predicts a non-whitespace token
        self.sink_tokens = sink_tokens
        self.local_tokens = local_tokens
        self.stats: dict[int, dict[str, torch.Tensor]] = {}  # layer -> stat -> (H,)
        self.probs: dict[int, torch.Tensor] = {}             # layer -> (H, R, T), only if keep_probs
        self.keep_probs = False

    @torch.no_grad()
    def __call__(self, layer: int, q: torch.Tensor, k: torch.Tensor, scaling: float) -> None:
        # q, k: (1, H, T, D) rotated (+ temperature on q), exactly what the kernel receives.
        if q.shape[0] != 1:
            raise ValueError("head_attention records batch size 1 only")
        qr = q[0, :, self.rows].float()                       # (H, R, D)
        kk = k[0].float()                                     # (H, T, D)
        if kk.shape[0] != qr.shape[0]:
            raise ValueError("GQA not supported (OLMo-2-1B has none)")
        T = kk.shape[1]
        scores = torch.einsum("hrd,htd->hrt", qr, kk) * scaling
        keys = torch.arange(T, device=q.device)
        causal = keys[None, :] > self.rows[:, None]            # (R, T)
        scores = scores.masked_fill(causal[None], float("-inf"))
        p = torch.softmax(scores, dim=-1)                       # (H, R, T)
        if self.keep_probs:
            self.probs[layer] = p.cpu()
        needle = self.needle.to(q.device)
        distractor = self.distractor.to(q.device)
        line = self.line.to(q.device)
        sink = keys < self.sink_tokens
        local = (keys[None, :] <= self.rows[:, None]) & (keys[None, :] > self.rows[:, None] - self.local_tokens)
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)       # (H, R)
        top = p.argmax(-1)                                       # (H, R)
        needle_rows = (p * needle).sum(-1)                      # (H, R)
        distractor_rows = (p * distractor).sum(-1)
        self.stats[layer] = {
            "needle": needle_rows.mean(-1).cpu(),
            "needle_line": (p * line).sum(-1).mean(-1).cpu(),
            "sink": (p * sink).sum(-1).mean(-1).cpu(),
            "local": (p * local[None]).sum(-1).mean(-1).cpu(),
            "entropy": ent.mean(-1).cpu(),
            "argmax_needle": needle[top].float().mean(-1).cpu(),
            "distractor": distractor_rows.mean(-1).cpu(),
            "argmax_distractor": distractor[top].float().mean(-1).cpu(),
            "copy": self._copy(top, needle),
        }
        if layer in self.row_layers:
            self.row_stats[layer] = {
                "needle": needle_rows.cpu(),
                "distractor": distractor_rows.cpu(),
                "argmax_needle": needle[top].float().cpu(),
                "argmax_distractor": distractor[top].float().cpu(),
            }

    def _copy(self, top: torch.Tensor, needle: torch.Tensor) -> torch.Tensor:
        """Retrieval-head copy score (Wu et al. 2024), teacher forced: share of content answer rows whose
        most-attended key is a needle token equal to the token the row predicts."""
        H = top.shape[0]
        if self.ids is None or self.targets is None:
            return torch.zeros(H)
        ids, tg = self.ids.to(top.device), self.targets.to(top.device)
        hit = needle[top] & (ids[top] == tg[None, :])                     # (H, R)
        c = self.content.to(top.device) if self.content is not None else torch.ones_like(tg, dtype=torch.bool)
        if not bool(c.any()):
            return torch.zeros(H)
        return hit[:, c].float().mean(-1).cpu()


@contextmanager
def record_attention(model, recorder: _Recorder) -> Iterator[None]:
    """Wrap the model's attention function so every layer reports its rows to `recorder`.

    Overrides the registry entry for the model's backend (looked up per call by the attention
    layer; for eager, the module-level function), so the model code is untouched, masks are
    built as usual, and the original function still produces the output.
    """
    from posext.models import olmo2_posext

    impl = model.config._attn_implementation
    if impl == "eager":  # the layer calls the module-level function directly
        original = olmo2_posext.eager_attention_forward
    else:
        original = ALL_ATTENTION_FUNCTIONS[impl]

    def wrapped(module, query, key, value, attention_mask, *args, **kwargs):
        recorder(module.layer_idx, query, key, kwargs.get("scaling", module.scaling))
        return original(module, query, key, value, attention_mask, *args, **kwargs)

    local = ALL_ATTENTION_FUNCTIONS._local_mapping
    had, prev = impl in local, local.get(impl)
    try:
        if impl == "eager":
            olmo2_posext.eager_attention_forward = wrapped
        else:
            local[impl] = wrapped
        yield
    finally:
        if impl == "eager":
            olmo2_posext.eager_attention_forward = original
        elif had:
            local[impl] = prev
        else:
            local.pop(impl, None)


def _base(model):
    """Unwrap a peft model (RQ4 LoRA runs) to the Olmo2PosExtForCausalLM."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


@torch.no_grad()
def probe_heads(
    model, probe: Probe, *, sink_tokens: int = 4, local_tokens: int = 64, keep_probs: bool = False,
    row_layers: tuple[int, ...] = (),
) -> dict[str, Any]:
    """One teacher-forced forward pass; per-head stats (L x H lists) + gold-answer likelihood."""
    base = _base(model)
    device = next(base.parameters()).device
    ids = probe.prompt_ids + probe.answer_ids
    T, P = len(ids), len(probe.prompt_ids)
    rows = torch.arange(P - 1, T - 1, device=device)          # rows predicting the answer tokens
    needle = torch.tensor(probe.needle_mask + [False] * len(probe.answer_ids), device=device)
    pad = [False] * len(probe.answer_ids)
    distractor = torch.tensor((probe.distractor_mask or [False] * P) + pad, device=device)
    line = torch.tensor((probe.line_mask or [False] * P) + pad, device=device)
    content = torch.tensor(
        [bool(t.strip()) for t in probe.answer_text_tokens] if probe.answer_text_tokens else [True] * len(probe.answer_ids),
        device=device,
    )
    rec = _Recorder(
        rows, needle, sink_tokens, local_tokens, distractor=distractor,
        ids=torch.tensor(ids, device=device), targets=torch.tensor(probe.answer_ids, device=device), content=content,
        line=line, row_layers=row_layers,
    )
    rec.keep_probs = keep_probs
    x = torch.tensor([ids], device=device)
    with record_attention(base, rec):
        hidden = base.model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            position_ids=torch.arange(T, device=device)[None],
            use_cache=False,
        ).last_hidden_state
    logits = base.lm_head(hidden[0, rows]).float()            # (R, V)
    logp = torch.log_softmax(logits, -1)
    gold = torch.tensor(probe.answer_ids, device=device)
    tok_lp = logp.gather(-1, gold[:, None])[:, 0]
    first_rank = int((logp[0] > logp[0, gold[0]]).sum().item())
    # The first answer token is often a bare space (" 41615" -> " ", "416", "15"), so also
    # report the first content token: the first one that is not only whitespace.
    c = next((i for i, t in enumerate(probe.answer_text_tokens) if t.strip()), 0)
    content_rank = int((logp[c] > logp[c, gold[c]]).sum().item())
    n_layers = len(rec.stats)
    out = {
        "gold_logprob": float(tok_lp.sum()),
        "gold_first_logprob": float(tok_lp[0]),
        "gold_first_rank": first_rank,
        "gold_content_rank": content_rank,
        "gold_content_logprob": float(tok_lp[c]),
        "gold_token_logprobs": tok_lp.tolist(),
        "heads": {s: [rec.stats[layer][s].tolist() for layer in range(n_layers)] for s in STATS},
    }
    if rec.row_stats:
        layers = sorted(rec.row_stats)
        out["rows"] = {
            "layers": layers,
            "tokens": list(probe.answer_text_tokens),   # row r predicts answer token r
            "content": content.tolist(),
            **{st: [[[round(float(x), 4) for x in h] for h in rec.row_stats[layer][st].tolist()] for layer in layers]
               for st in ("needle", "distractor", "argmax_needle", "argmax_distractor")},
        }
    if probe.distractor_answers:
        out.update(distractor_margin(logp, probe.answer_ids, probe.distractor_answers))
    if keep_probs:
        out["_probs"] = rec.probs
    return out


def distractor_margin(logp: torch.Tensor, gold: list[int], distractors: list[list[int]]) -> dict[str, Any]:
    """Gold vs best distractor, teacher forced.

    Each distractor value is compared at the first answer token where its tokens differ from the gold
    answer's (usually the first content token, after the shared leading space): there both share the
    prefix, so the row's log-probs of the two tokens compete directly. Margin = log p(gold token) -
    log p(distractor token) at that row (= the logit difference). `distractor_margin` is the minimum
    over distractors: > 0 means the gold value beats every distractor at its branching point.
    Distractors equal to a prefix of the gold answer (or longer) never branch and are skipped.
    """
    best, best_i, best_row = math.inf, -1, -1
    for i, d in enumerate(distractors):
        r = next((j for j, (g, t) in enumerate(zip(gold, d)) if g != t), None)
        if r is None:
            continue
        m = float(logp[r, gold[r]] - logp[r, d[r]])
        if m < best:
            best, best_i, best_row = m, i, r
    if best_i < 0:
        return {}
    return {"distractor_margin": best, "distractor_margin_row": best_row, "distractor_margin_index": best_i,
            "distractor_count": len(distractors)}


# ----------------------------------------------------------------------------------------
# Building probes.


def _find_sub(seq: list[int], sub: list[int]) -> int:
    for i in range(len(seq) - len(sub) + 1):
        if seq[i : i + len(sub)] == sub:
            return i
    return -1


def key_digit_mask(tokenizer, line: str, key: str) -> list[bool]:
    """Per token of `line` (tokenized without special tokens): whether it covers a character of
    any occurrence of `key`. The v2 key line holds the key twice ("... is K. ... K is ...")."""
    enc = tokenizer(line, add_special_tokens=False, return_offsets_mapping=True)
    spans, start = [], line.find(key)
    while start >= 0:
        spans.append((start, start + len(key)))
        start = line.find(key, start + 1)
    return [b > a and any(a < e and b > s for s, e in spans) for a, b in enc["offset_mapping"]]


def passkey_probes(
    tokenizer, lengths: tuple[int, ...], depths: tuple[float, ...], n_per_cell: int, seed: int,
    *, paired: bool = False,
) -> list[Probe]:
    """v2 passkey prompts. The needle is the key's digit tokens (both occurrences in the key line);
    `line_mask` keeps the whole key line. `paired` = per-length key streams (see
    `generate_passkey_prompts(per_length_seed=...)`), so runs with different `lengths` share prompts."""
    from posext.eval.passkey import STANDARD_KEY, generate_passkey_prompts

    probes = []
    for i, p in enumerate(generate_passkey_prompts(
        tokenizer, lengths=lengths, depths=depths, n_per_cell=n_per_cell, seed=seed, prompt_version="v2",
        per_length_seed=paired,
    )):
        line = "\n" + STANDARD_KEY.format(key=p.key) + "\n"
        key_ids = tokenizer(line, add_special_tokens=False)["input_ids"]
        start = _find_sub(p.input_ids, key_ids)
        if start < 0:
            raise RuntimeError("key line not found in passkey prompt")
        digits = key_digit_mask(tokenizer, line, p.key)
        if not any(digits):
            raise RuntimeError(f"key {p.key} not found in its key line")
        T = len(p.input_ids)
        line_mask = [start <= j < start + len(key_ids) for j in range(T)]
        mask = [False] * T
        for j, d in enumerate(digits):
            mask[start + j] = d
        answer = tokenizer(" " + p.key, add_special_tokens=False)["input_ids"]
        centre = (start + len(key_ids) / 2) / T
        probes.append(Probe("passkey", p.length, centre, list(p.input_ids), answer, mask, p.key, i,
                            [tokenizer.decode([t]) for t in answer], line_mask=line_mask))
    return probes


def ruler_probe(tokenizer, row: dict[str, Any], task: str, length: int) -> Probe | None:
    """A single-answer RULER sample; the needle is every occurrence of the gold value in the input.

    Tokenized exactly as `ruler.run_ruler` does (`input + answer_prefix`, default special tokens).
    Returns None if the value does not occur in the input text (should not happen for NIAH).
    """
    if len(row["outputs"]) != 1:
        return None
    gold = row["outputs"][0]
    text = row["input"] + row.get("answer_prefix", "")
    enc = tokenizer(text, return_offsets_mapping=True)
    spans, start = [], row["input"].find(gold)
    while start >= 0:
        spans.append((start, start + len(gold)))
        start = row["input"].find(gold, start + 1)
    if not spans:
        return None
    offsets = enc["offset_mapping"]
    mask = [any(a < e and b > s for s, e in spans) and b > a for a, b in offsets]
    # Distractors: the values of every other needle line ("... for KEY is: VALUE") in the input.
    dmatches = [m for m in NEEDLE_RE.finditer(row["input"]) if m.group(2) != gold]
    dspans = [m.span(2) for m in dmatches]
    dvalues = list(dict.fromkeys(m.group(2) for m in dmatches))
    dmask = [any(a < e and b > s for s, e in dspans) and b > a for a, b in offsets]
    idx = [j for j, m in enumerate(mask) if m]
    answer = tokenizer(" " + gold, add_special_tokens=False)["input_ids"]
    n = len(enc["input_ids"])
    depth = (sum(idx) / len(idx)) / n
    return Probe(task, length, depth, list(enc["input_ids"]), answer, mask, gold, int(row["index"]),
                 [tokenizer.decode([t]) for t in answer], dmask,
                 distractor_answers=[tokenizer(" " + v, add_special_tokens=False)["input_ids"] for v in dvalues])


def ruler_probes(tokenizer, tasks: tuple[str, ...], lengths: tuple[int, ...], n: int, split: str) -> list[Probe]:
    from posext.eval.ruler import default_data_root, load_ruler_data

    root = default_data_root(tokenizer.name_or_path)
    probes = []
    for L in lengths:
        for task in tasks:
            rows, _ = load_ruler_data(root, task, L, split)
            for row in rows[:n]:
                p = ruler_probe(tokenizer, row, task, L)
                if p is not None:
                    probes.append(p)
    return probes


# ----------------------------------------------------------------------------------------
# Interventions (causal tests): silence heads, or reset some layers' positional parameters.


def parse_heads(spec: str) -> list[tuple[int, int]]:
    """'L12H4,L11H2' -> [(12, 4), (11, 2)]."""
    out = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        layer, head = item.upper().lstrip("L").split("H")
        out.append((int(layer), int(head)))
    return out


def random_like_heads(
    reference: list[tuple[int, int]], n_heads: int, seed: int, exclude: list[tuple[int, int]] | None = None
) -> list[tuple[int, int]]:
    """Random heads with the same number per layer as `reference`, none of them in `exclude`
    (default: `reference` itself). The matched control for a knock-out of `reference`."""
    excluded = set(reference if exclude is None else exclude)
    counts: dict[int, int] = {}
    for layer, _ in reference:
        counts[layer] = counts.get(layer, 0) + 1
    gen = torch.Generator().manual_seed(seed)
    out = []
    for layer in sorted(counts):
        pool = [h for h in range(n_heads) if (layer, h) not in excluded]
        if len(pool) < counts[layer]:
            raise ValueError(f"layer {layer}: {counts[layer]} random heads asked, only {len(pool)} not excluded")
        pick = torch.randperm(len(pool), generator=gen)[: counts[layer]]
        out += [(layer, pool[i]) for i in sorted(pick.tolist())]
    return out


def format_heads(heads: list[tuple[int, int]]) -> str:
    return ",".join(f"L{layer}H{head}" for layer, head in heads)


def knockout_heads(model, heads: list[tuple[int, int]]) -> list[Any]:
    """Zero the chosen heads' outputs (their slice of o_proj's input). Returns the hook handles."""
    base = _base(model)
    layers = base.model.layers
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)
    handles = []
    for layer, hs in by_layer.items():
        attn = layers[layer].self_attn
        d = attn.head_dim

        def pre(_module, inputs, hs=hs, d=d):
            x = inputs[0].clone()
            for h in hs:
                x[..., h * d : (h + 1) * d] = 0
            return (x, *inputs[1:])

        handles.append(attn.o_proj.register_forward_pre_hook(pre))
    return handles


def reset_positional_layers(model, layers: list[int], params: list[str] | None = None) -> None:
    """Kept for callers of the earlier name; see `posext.models.build.reset_positional`."""
    reset_positional(model, layers, params)


# ----------------------------------------------------------------------------------------
# Run + summarize.


def run(args: argparse.Namespace) -> dict[str, Any]:
    model = load_eval_model(args)
    if args.knockout and args.knockout_random_like:
        raise ValueError("--knockout and --knockout-random-like are exclusive")
    knocked = parse_heads(args.knockout) if args.knockout else []
    if args.knockout_random_like:
        n_heads = _base(model).config.num_attention_heads
        knocked = random_like_heads(parse_heads(args.knockout_random_like), n_heads, args.knockout_seed)
        args.knockout = format_heads(knocked)
    if knocked:
        knockout_heads(model, knocked)
        logger.info("knocked out %s", args.knockout)
    if args.run is None and args.attn != "sdpa":
        logger.warning("attn=%s", args.attn)
    tok = AutoTokenizer.from_pretrained(args.model)
    lengths = tuple(args.lengths)
    if args.task == "passkey":
        probes = passkey_probes(tok, lengths, tuple(args.depths), args.n_per_cell, args.seed, paired=args.paired_seeds)
    else:
        tasks = SINGLE_ANSWER_TASKS if args.task == "ruler" else tuple(args.task.split(","))
        probes = ruler_probes(tok, tasks, lengths, args.n, args.split)
    logger.info("%d probes", len(probes))
    row_layers = tuple(args.row_layers) if args.row_stats else ()
    samples = []
    for i, p in enumerate(probes):
        gen = greedy_generate(model, p.prompt_ids, max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
        text = tok.decode(gen, skip_special_tokens=True)
        stats = probe_heads(model, p, sink_tokens=args.sink_tokens, local_tokens=args.local_tokens,
                            row_layers=row_layers)
        samples.append({
            "task": p.task, "length": p.length, "depth": p.depth, "index": p.index,
            "prompt_tokens": len(p.prompt_ids), "needle_tokens": sum(p.needle_mask),
            "gold": p.gold, "generation": text, "correct": p.gold in text, **stats,
        })
        if (i + 1) % 10 == 0:
            acc = sum(s["correct"] for s in samples) / len(samples)
            logger.info("%d/%d done, acc %.2f", i + 1, len(probes), acc)
    return {
        "model": model_source(args),
        "knockout": args.knockout,
        "knockout_random_like": args.knockout_random_like,
        "knockout_seed": args.knockout_seed if args.knockout_random_like else None,
        "paired_seeds": args.paired_seeds,
        "row_layers": list(row_layers),
        "reset_pos_layers": args.reset_pos_layers,
        "reset_pos_params": args.reset_pos_params,
        "reset_pos_bands": args.reset_pos_bands,
        "task": args.task,
        "split": args.split,
        "seed": args.seed,
        "sink_tokens": args.sink_tokens,
        "local_tokens": args.local_tokens,
        "samples": samples,
        "summary": summarize_samples(samples),
    }


def _mean(mats: list[list[list[float]]]) -> list[list[float]]:
    t = torch.tensor(mats)
    return t.mean(0).tolist()


def summarize_samples(samples: list[dict[str, Any]], top_k: int = 10) -> dict[str, Any]:
    """Per (task, length): accuracy, mean head maps (all / correct / wrong), top needle heads."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for s in samples:
        groups.setdefault((s["task"], s["length"]), []).append(s)
    out = {}
    for (task, L), ss in sorted(groups.items()):
        entry: dict[str, Any] = {"n": len(ss), "accuracy": sum(s["correct"] for s in ss) / len(ss)}
        for name, sub in (("all", ss), ("correct", [s for s in ss if s["correct"]]),
                          ("wrong", [s for s in ss if not s["correct"]])):
            if sub:
                entry[name] = {st: _mean([s["heads"][st] for s in sub]) for st in STATS if st in sub[0]["heads"]}
                entry[name]["gold_first_rank_median"] = float(
                    torch.tensor([s["gold_first_rank"] for s in sub]).float().median())
                if all("gold_content_rank" in s for s in sub):
                    entry[name]["gold_content_rank_median"] = float(
                        torch.tensor([s["gold_content_rank"] for s in sub]).float().median())
                entry[name]["gold_logprob_mean"] = sum(s["gold_logprob"] for s in sub) / len(sub)
                margins = [s["distractor_margin"] for s in sub if "distractor_margin" in s]
                if margins:
                    entry[name]["distractor_margin_median"] = float(torch.tensor(margins).median())
                    entry[name]["distractor_margin_positive"] = sum(m > 0 for m in margins) / len(margins)
        needle = torch.tensor(entry["all"]["needle"])
        vals, flat = needle.flatten().topk(min(top_k, needle.numel()))
        H = needle.shape[1]
        entry["top_needle_heads"] = [
            {"layer": int(f) // H, "head": int(f) % H, "needle": float(v)} for v, f in zip(vals, flat)
        ]
        entry["uniform_entropy"] = math.log(sum(s["prompt_tokens"] for s in ss) / len(ss))
        out[f"{task}@{L}"] = entry
    return out


def _print_summary(name: str, result: dict[str, Any]) -> None:
    print(f"\n== {name}")
    for key, e in result["summary"].items():
        a = e["all"]
        needle = torch.tensor(a["needle"])
        print(f"{key}: n={e['n']} acc={e['accuracy']:.2f}  max-head needle={needle.max():.3f}  "
              f"mean entropy={torch.tensor(a['entropy']).mean():.2f} (uniform {e['uniform_entropy']:.2f})  "
              f"gold content-token rank median={a.get('gold_content_rank_median', float('nan')):.0f}")
        if "distractor_margin_median" in a:
            print(f"   gold - best distractor (log p at branching token): median={a['distractor_margin_median']:.2f}  "
                  f"gold ahead in {a['distractor_margin_positive']:.0%}")
        top = ", ".join(f"L{h['layer']}H{h['head']}={h['needle']:.2f}" for h in e["top_needle_heads"][:5])
        print(f"   top needle heads: {top}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    add_model_args(r)
    r.add_argument("--task", default="passkey",
                   help="passkey | ruler (6 single-answer NIAH tasks) | comma list of RULER tasks")
    r.add_argument("--lengths", type=int, nargs="+", default=[16384])
    r.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    r.add_argument("--n-per-cell", type=int, default=10, help="passkey prompts per (length, depth)")
    r.add_argument("--n", type=int, default=50, help="RULER samples per (length, task)")
    r.add_argument("--split", default="validation", choices=["validation", "test"])
    r.add_argument("--seed", type=int, default=7, help="passkey seed (not the val/test eval seeds)")
    r.add_argument("--max-new-tokens", type=int, default=16)
    r.add_argument("--sink-tokens", type=int, default=4)
    r.add_argument("--local-tokens", type=int, default=64)
    r.add_argument("--knockout", default="", help="heads to silence, e.g. L12H4,L11H2")
    r.add_argument("--knockout-random-like", default="",
                   help="silence random heads, same count per layer as this list and none of its heads "
                        "(matched control for --knockout of the same list)")
    r.add_argument("--knockout-seed", type=int, default=0, help="draw for --knockout-random-like")
    r.add_argument("--paired-seeds", action="store_true",
                   help="passkey: one key stream per length, so runs with different --lengths share prompts")
    r.add_argument("--row-stats", action="store_true", help="also store needle/distractor stats per answer row")
    r.add_argument("--row-layers", type=int, nargs="+", default=list(range(8, 16)),
                   help="layers kept for --row-stats")
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("files", type=Path, nargs="+")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    if args.cmd == "run":
        result = run(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result))
        _print_summary(str(args.out), result)
    else:
        for f in args.files:
            _print_summary(str(f), json.loads(f.read_text()))


if __name__ == "__main__":
    main()
