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
    p.add_argument("--reset-pos-layers", default="",
                   help="trained run only: layers whose positional params go back to init (YaRN for YaRN-init "
                        "runs), e.g. 8,9,10,11,12,13; all layers if only --reset-pos-params is given")
    p.add_argument("--reset-pos-params", default="",
                   help="trained run only: reset only these positional params, e.g. a (frequencies) or tau,gamma")
    p.add_argument("--reset-pos-bands", default="",
                   help="trained run only, with --reset-pos-params a: reset only these rotary bands (0..63), "
                        "e.g. 20-31 or 20,21,22")


def _int_list(text: str) -> list[int]:
    """'8,9,10' or '20-31' (or a mix) -> sorted unique ints."""
    out: set[int] = set()
    for part in (x.strip() for x in text.split(",")):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        out.update(range(int(lo), int(hi) + 1) if sep else [int(lo)])
    return sorted(out)


def reset_spec(args: argparse.Namespace) -> dict[str, Any] | None:
    """The positional reset asked for by --reset-pos-layers / --reset-pos-params, or None."""
    layers = [int(x) for x in getattr(args, "reset_pos_layers", "").split(",") if x.strip()]
    params = [x.strip() for x in getattr(args, "reset_pos_params", "").split(",") if x.strip()]
    bands = _int_list(getattr(args, "reset_pos_bands", ""))
    if not layers and not params and not bands:
        return None
    spec: dict[str, Any] = {"params": params or "all", "layers": layers or "all"}
    if bands:  # only when given, so earlier fingerprints and tags stay the same
        spec["bands"] = bands
    return spec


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
    """What was evaluated, for result JSONs. A reset run is a dict, so it can't pass for the run."""
    spec = reset_spec(args)
    if spec is not None:
        return {"run": str(args.run), "reset_pos": spec}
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
        fp: dict[str, Any] = {"sha256": {name: _file_sha256(run / name) for name in names}}
        spec = reset_spec(args)
        if spec is not None:
            fp["reset_pos"] = spec  # a reset model must not resume the trained model's predictions
        return fp
    return {"base_model": args.model, "pos": json.loads(json.dumps(pos_from_args(args)))}


def load_eval_model(args: argparse.Namespace):
    """Load from a trained run dir, or the base model in a training-free pos mode (bf16)."""
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.run:
        model = load_trained(args.run, device=device, attn_implementation=args.attn)
        spec = reset_spec(args)
        if spec is not None:
            from posext.models.build import reset_positional

            reset_positional(
                model,
                None if spec["layers"] == "all" else spec["layers"],
                None if spec["params"] == "all" else spec["params"],
                spec.get("bands"),
            )
    else:
        if reset_spec(args) is not None:
            raise ValueError("--reset-pos-* needs a trained run (--run)")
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
    if pos is None or not pos.has_temp or pos.temp.form != "adascale":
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
