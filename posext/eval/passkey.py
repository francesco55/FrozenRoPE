"""Synthetic passkey retrieval (Landmark Attention / Mohtashami & Jaggi style).

    uv run python -m posext.eval.passkey --run outputs/rq1_learned_freq_head
    uv run python -m posext.eval.passkey --pos-mode yarn --split validation

Prompt versions (`--prompt`, recorded in the results as `prompt_version`):
- v2 (default): the standard prompt of Landmark Attention (github.com/epfml/landmark-attention,
  Apache 2.0), as reused by the YaRN and LongLoRA passkey scripts: task description, filler
  "The grass is green. ... There and back again.", the key line, more filler and the question,
  one part per line. Kept from v1: 5-digit keys, a fixed depth grid, exact token lengths. The
  prompt is `length - max_new_tokens` tokens, so the answer is generated inside `length`.
- v1: the original version of this file (no task description, different filler ending, parts
  joined without newlines, prompt exactly `length` tokens). Results before 2026-11-12 used v1.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from posext.eval.common import (
    add_model_args,
    greedy_generate,
    load_eval_model,
    model_source,
    reset_spec,
)

logger = logging.getLogger("posext.eval.passkey")

FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. Soft and "
    "warm like summer days. "
)
KEY_TEMPLATE = "The pass key is {key}. Remember it. {key} is the pass key. "
QUERY = "What is the pass key? The pass key is"

# v2: the standard passkey prompt (Landmark Attention's `generate_prompt`, see module docstring).
TASK_DESCRIPTION = (
    "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. "
    "I will quiz you about the important information there."
)
STANDARD_FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
STANDARD_KEY = "The pass key is {key}. Remember it. {key} is the pass key."
PROMPT_VERSIONS = ("v1", "v2")
DEFAULT_PROMPT = "v2"


@dataclass(frozen=True)
class PasskeyPrompt:
    """One retrieval prompt at a controlled length and depth."""

    input_ids: list[int]
    key: str
    length: int
    depth: float  # 0 = beginning, 1 = just before the query


def _repeat_to_token_budget(tokenizer, text: str, n_tokens: int) -> list[int]:
    """Repeat `text` until we have at least n_tokens, then truncate."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("filler text tokenized to empty")
    out: list[int] = []
    while len(out) < n_tokens:
        out.extend(ids)
    return out[:n_tokens]


def generate_passkey_prompts(
    tokenizer,
    *,
    lengths: tuple[int, ...] = (4096, 8192, 16384),
    depths: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    n_per_cell: int = 5,
    seed: int = 0,
    prompt_version: str = DEFAULT_PROMPT,
    answer_room: int = 16,
    per_length_seed: bool = False,
) -> list[PasskeyPrompt]:
    """Build prompts: (task description) + filler + key sentence at `depth` + filler + query.

    Validation and test must use different seeds (CLAUDE.md). Keys and depths depend only on the
    seed, so v1 and v2 prompts with the same seed ask for the same keys at the same depths.
    v2 prompts are `length - answer_room` tokens long; v1 prompts are exactly `length`.

    By default one random stream runs through all lengths, so the keys at 16k depend on which
    lengths come before it. With `per_length_seed` each length draws from its own stream
    (`_length_rng`): the 16k prompts are then the same whether or not 4k is also asked for, so
    runs with different `lengths` can be paired prompt by prompt. Off by default because it
    changes the keys of existing evaluations.
    """
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"prompt_version must be one of {PROMPT_VERSIONS}, got {prompt_version!r}")
    if prompt_version == "v2":
        return _standard_prompts(tokenizer, lengths, depths, n_per_cell, seed, answer_room, per_length_seed)
    rng = torch.Generator().manual_seed(seed)
    query_ids = tokenizer(QUERY, add_special_tokens=False)["input_ids"]
    prompts: list[PasskeyPrompt] = []
    for length in lengths:
        if per_length_seed:
            rng = _length_rng(seed, length)
        for depth in depths:
            for _ in range(n_per_cell):
                key = f"{int(torch.randint(0, 100_000, (1,), generator=rng).item()):05d}"
                key_ids = tokenizer(KEY_TEMPLATE.format(key=key), add_special_tokens=False)["input_ids"]
                # Leave room for key + query inside `length`.
                budget = length - len(key_ids) - len(query_ids)
                if budget < 2:
                    raise ValueError(f"length {length} too short for key+query")
                prefix_len = int(budget * depth)
                suffix_len = budget - prefix_len
                prefix = _repeat_to_token_budget(tokenizer, FILLER, prefix_len)
                suffix = _repeat_to_token_budget(tokenizer, FILLER, suffix_len)
                input_ids = prefix + key_ids + suffix + query_ids
                assert len(input_ids) == length, (len(input_ids), length)
                prompts.append(PasskeyPrompt(input_ids, key, length, depth))
    return prompts


def _length_rng(seed: int, length: int) -> torch.Generator:
    """The random stream for one length when `per_length_seed` is on."""
    return torch.Generator().manual_seed(seed * 1_000_003 + length)


def _standard_prompts(
    tokenizer, lengths: tuple[int, ...], depths: tuple[float, ...], n_per_cell: int, seed: int, answer_room: int,
    per_length_seed: bool = False,
) -> list[PasskeyPrompt]:
    """v2: task description, filler, key line, filler, question; one part per line."""
    rng = torch.Generator().manual_seed(seed)  # same key draws as v1 for the same seed

    def enc(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    task_ids = enc(TASK_DESCRIPTION + "\n")
    query_ids = enc("\n" + QUERY)
    prompts: list[PasskeyPrompt] = []
    for length in lengths:
        if per_length_seed:
            rng = _length_rng(seed, length)
        prompt_len = length - answer_room
        for depth in depths:
            for _ in range(n_per_cell):
                key = f"{int(torch.randint(0, 100_000, (1,), generator=rng).item()):05d}"
                key_ids = enc("\n" + STANDARD_KEY.format(key=key) + "\n")
                budget = prompt_len - len(task_ids) - len(key_ids) - len(query_ids)
                if budget < 2:
                    raise ValueError(f"length {length} too short for task description, key and query")
                prefix_len = int(budget * depth)
                prefix = _repeat_to_token_budget(tokenizer, STANDARD_FILLER, prefix_len)
                suffix = _repeat_to_token_budget(tokenizer, STANDARD_FILLER, budget - prefix_len)
                input_ids = task_ids + prefix + key_ids + suffix + query_ids
                assert len(input_ids) == prompt_len, (len(input_ids), prompt_len)
                prompts.append(PasskeyPrompt(input_ids, key, length, depth))
    return prompts


@torch.no_grad()
def answer_passkey(model, tokenizer, prompt: PasskeyPrompt, *, max_new_tokens: int = 16) -> str:
    """Greedy-generate a short continuation and return the decoded text."""
    new_tokens = greedy_generate(
        model, prompt.input_ids, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def key_in_text(key: str, text: str) -> bool:
    """Whether the 5-digit key appears as a whole number in the generation."""
    return re.search(rf"\b{re.escape(key)}\b", text) is not None


def evaluate_passkey(
    model,
    tokenizer,
    prompts: list[PasskeyPrompt] | None = None,
    *,
    lengths: tuple[int, ...] = (4096, 8192, 16384),
    depths: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    n_per_cell: int = 5,
    seed: int = 0,
    max_new_tokens: int = 16,
    prompt_version: str = DEFAULT_PROMPT,
) -> dict[str, Any]:
    """Accuracy overall and broken down by length and depth."""
    if prompts is None:
        prompts = generate_passkey_prompts(
            tokenizer, lengths=lengths, depths=depths, n_per_cell=n_per_cell, seed=seed,
            prompt_version=prompt_version, answer_room=max_new_tokens,
        )
    model.eval()
    rows = []
    correct = 0
    for i, prompt in enumerate(prompts):
        text = answer_passkey(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        ok = key_in_text(prompt.key, text)
        correct += int(ok)
        rows.append(
            {
                **{k: v for k, v in asdict(prompt).items() if k != "input_ids"},
                "ok": ok,
                "generation": text[:200],
            }
        )
        if (i + 1) % 10 == 0:
            logger.info("passkey %d/%d  running acc=%.2f", i + 1, len(prompts), correct / (i + 1))

    by_length: dict[str, list[bool]] = {}
    by_depth: dict[str, list[bool]] = {}
    for row in rows:
        by_length.setdefault(str(row["length"]), []).append(row["ok"])
        by_depth.setdefault(str(row["depth"]), []).append(row["ok"])

    def _acc(vals: list[bool]) -> float:
        return sum(vals) / max(len(vals), 1)

    return {
        "seed": seed,
        "prompt_version": prompt_version,
        "n": len(rows),
        "accuracy": _acc([r["ok"] for r in rows]),
        "by_length": {k: _acc(v) for k, v in by_length.items()},
        "by_depth": {k: _acc(v) for k, v in by_depth.items()},
        "details": rows,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    add_model_args(p)  # --run / --pos-mode / --model / --device / --attn / YaRN-PI settings
    p.add_argument("--lengths", default="4096,8192,16384")
    p.add_argument("--depths", default="0,0.25,0.5,0.75,1")
    p.add_argument("--n-per-cell", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="Use a different seed for validation vs test")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, choices=PROMPT_VERSIONS,
                   help="v2 = standard Landmark-Attention prompt (default); v1 = original (before 2026-11-12)")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_eval_model(args)
    lengths = tuple(int(x) for x in args.lengths.split(",") if x)
    depths = tuple(float(x) for x in args.depths.split(",") if x)
    results = evaluate_passkey(
        model,
        tokenizer,
        lengths=lengths,
        depths=depths,
        n_per_cell=args.n_per_cell,
        seed=args.seed,
        prompt_version=args.prompt,
    )
    results["source"] = model_source(args) if reset_spec(args) else (str(args.run) if args.run else {"pos_mode": args.pos_mode})
    # Details are large; keep them only in the file.
    summary = {k: v for k, v in results.items() if k != "details"}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
