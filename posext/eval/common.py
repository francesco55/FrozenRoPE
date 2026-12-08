"""Shared evaluation helpers: model loading from CLI flags and greedy generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from posext.models import load_model, load_trained
from posext.models.build import DEFAULT_MODEL
from posext.models.positional import PosConfig


def add_model_args(p: argparse.ArgumentParser) -> None:
    """Flags selecting a trained run (`--run`) or a training-free positional mode."""
    p.add_argument("--run", type=Path, default=None, help="Trained run dir (positional.safetensors)")
    p.add_argument("--pos-mode", default="none", choices=["none", "pi", "yarn"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default=None)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--factor", type=float, default=4.0)
    p.add_argument("--beta-fast", type=float, default=32.0)
    p.add_argument("--beta-slow", type=float, default=1.0)
    p.add_argument("--attention-factor", type=float, default=None)


def pos_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """The `pos` dict for a training-free mode (validated)."""
    pos: dict[str, Any] = {"mode": args.pos_mode}
    if args.pos_mode == "pi":
        pos["pi_factor"] = args.factor
    if args.pos_mode == "yarn":
        pos["yarn"] = {
            "factor": args.factor,
            "beta_fast": args.beta_fast,
            "beta_slow": args.beta_slow,
            "attention_factor": args.attention_factor,
        }
    PosConfig.from_dict(pos)
    return pos


def model_source(args: argparse.Namespace) -> str | dict[str, Any]:
    """What was evaluated, for result JSONs."""
    return str(args.run) if args.run else pos_from_args(args)


def _file_sha256(path: Path) -> str:
    """SHA-256 of a file, streamed (full fine-tuning weights are a few GB)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def model_fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    """Identifies the evaluated model's weights, for prediction caches.

    A trained run is identified by the hashes of its saved weight files (a retrained run under
    the same name gets a new fingerprint); a training-free mode by base model + pos dict.
    Hashed: the positional files, plus every other `*.safetensors` file at the top of the run
    dir: RQ4's `lora.safetensors` and full fine-tuning weights (`full.safetensors` on
    feature/rq4-lora, `backbone.safetensors` on feat/rq4-full-ft). Positional-only runs keep
    their old fingerprint, so existing prediction caches stay valid.
    """
    if args.run:
        from posext.models.build import CONFIG_FILE, WEIGHTS_FILE

        run = Path(args.run)
        names = [WEIGHTS_FILE, CONFIG_FILE] + sorted(
            p.name for p in run.glob("*.safetensors") if p.name != WEIGHTS_FILE
        )
        return {"sha256": {name: _file_sha256(run / name) for name in names}}
    return {"base_model": args.model, "pos": json.loads(json.dumps(pos_from_args(args)))}


def load_eval_model(args: argparse.Namespace):
    """Load from a trained run dir, or the base model in a training-free pos mode (bf16)."""
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.run:
        model = load_trained(args.run, device=device, attn_implementation=args.attn)
    else:
        model = load_model(
            args.model,
            pos=pos_from_args(args),
            device=device,
            attn_implementation=args.attn,
            dtype=torch.bfloat16,
        )
    model.eval()
    return model


@torch.no_grad()
def greedy_generate(
    model, input_ids: list[int], *, max_new_tokens: int, pad_token_id: int
) -> list[int]:
    """Greedy KV-cached continuation of one prompt (batch size 1). Returns the new token ids.

    No explicit position_ids: generate() never extends a passed tensor, so every new token
    would reuse the last prompt position. Without it, positions come from the attention mask
    and keep counting (0..n-1 for the prompt, then n, n+1, ...). Batch size 1 also keeps
    AdaScale's `tokens` length source exact (no left padding).
    """
    device = next(model.parameters()).device
    ids = torch.tensor([input_ids], device=device)
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_token_id,
    )
    return out[0, ids.shape[1] :].tolist()


@contextmanager
def positions_as_length_source(model) -> Iterator[None]:
    """Temporarily make AdaScale read the query length from position ids instead of token indices.

    Needed for left-padded batches: the token index (`cache_position`) counts pad tokens, while
    generate() derives position_ids from the attention mask (cumsum - 1), i.e. the token's index
    in its own unpadded prompt. With contiguous positions from 0 (every evaluation) the two
    sources are identical at batch size 1, so this changes nothing but the padding offset.
    """
    posext = getattr(getattr(model, "model", None), "posext", None)
    pos = getattr(posext, "pos", None)
    if pos is None or pos.mode != "learned_freq_temp" or pos.temp.form != "adascale":
        yield
        return
    old = pos.temp.length_source
    pos.temp.length_source = "positions"
    try:
        yield
    finally:
        pos.temp.length_source = old


def _eos_ids(model, pad_token_id: int) -> set[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        return set()
    return set(eos) if isinstance(eos, (list, tuple)) else {int(eos)}


@torch.no_grad()
def greedy_generate_batch(
    model, prompts: list[list[int]], *, max_new_tokens: int, pad_token_id: int
) -> list[list[int]]:
    """Greedy KV-cached continuation of several prompts at once (left padding).

    Returns, per prompt, the same token ids as `greedy_generate` up to floating-point effects
    of padding (masked attention kernels): positions come from the attention mask, so every
    prompt sees positions 0..n-1 regardless of padding, AdaScale uses `positions` (see
    `positions_as_length_source`), and each output is cut after its first EOS (finished rows
    are padded by generate(), batch size 1 stops there).
    """
    if len(prompts) == 1:
        return [greedy_generate(model, prompts[0], max_new_tokens=max_new_tokens, pad_token_id=pad_token_id)]
    device = next(model.parameters()).device
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, width - len(p) :] = torch.tensor(p, dtype=torch.long)
        mask[i, width - len(p) :] = 1
    with positions_as_length_source(model):
        out = model.generate(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_token_id,
        )
    eos = _eos_ids(model, pad_token_id)
    results = []
    for row in out[:, width:].tolist():
        cut = next((j + 1 for j, t in enumerate(row) if t in eos), len(row))
        results.append(row[:cut])
    return results
