"""Build a ready-to-train posext model: load weights, set the positional mode, freeze the backbone.

Typical use:

    model = load_model("allenai/OLMo-2-0425-1B", pos={"mode": "learned_freq", "granularity": "head"})
    freeze_backbone(model)
    enable_gradient_checkpointing(model)
    log_parameter_counts(model)
    ...train...
    save_positional(model, "outputs/run1")            # kilobytes, not a full model copy

    model = load_trained("outputs/run1")               # base weights + trained positional params
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

from .olmo2_posext import Olmo2PosExtConfig, Olmo2PosExtForCausalLM
from .positional import PosConfig

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "allenai/OLMo-2-0425-1B"

# CLAUDE.md, "Model facts". Checked at load time for the default checkpoint.
MODEL_FACTS: dict[str, Any] = {
    "num_hidden_layers": 16,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "head_dim": 128,
    "rope_theta": 500_000,
    "max_position_embeddings": 4096,
}

POSITIONAL_PREFIX = "model.posext."
WEIGHTS_FILE = "positional.safetensors"
FULL_WEIGHTS_FILE = "full.safetensors"  # RQ4 full fine-tuning: non-posext, non-LoRA backbone
ALLOW_INVALID_FFT_ENV = "POSEXT_ALLOW_INVALID_FFT"  # "1": load full-FT runs without fp32 master weights
CONFIG_FILE = "positional_config.json"
FORMAT_VERSION = 1

# Keys of the stock config dict that must not be forwarded to Olmo2PosExtConfig.
_DROP_CONFIG_KEYS = ("architectures", "auto_map", "model_type", "transformers_version", "_name_or_path")


# ---- loading -------------------------------------------------------------------------


def assert_model_facts(config: Any, expected: dict[str, Any] = MODEL_FACTS) -> None:
    """Raise if the loaded config differs from the model facts in CLAUDE.md."""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    actual = {k: head_dim if k == "head_dim" else getattr(config, k) for k in expected}
    wrong = {k: (actual[k], v) for k, v in expected.items() if actual[k] != v}
    if wrong:
        details = ", ".join(f"{k}: got {got}, expected {want}" for k, (got, want) in wrong.items())
        raise ValueError(f"Checkpoint does not match CLAUDE.md model facts: {details}")


def load_model(
    name_or_path: str = DEFAULT_MODEL,
    pos: dict[str, Any] | PosConfig | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
    device: str | torch.device | None = None,
    check_facts: bool | None = None,
) -> Olmo2PosExtForCausalLM:
    """Load a stock OLMo-2 checkpoint into the posext model with the given positional config.

    Positional parameters start at identity (the model equals stock OLMo-2) and stay float32
    whatever `dtype` the backbone uses. `check_facts=None` checks the CLAUDE.md model facts
    only for the default checkpoint.
    """
    pos_dict = pos.to_dict() if isinstance(pos, PosConfig) else dict(pos or {})
    stock = AutoConfig.from_pretrained(name_or_path)
    if check_facts or (check_facts is None and name_or_path == DEFAULT_MODEL):
        assert_model_facts(stock)
    base = {k: v for k, v in stock.to_dict().items() if k not in _DROP_CONFIG_KEYS}
    config = Olmo2PosExtConfig(**base, posext=pos_dict)
    model = Olmo2PosExtForCausalLM.from_pretrained(
        name_or_path, config=config, dtype=dtype, attn_implementation=attn_implementation
    )
    if device is not None:
        model = model.to(device)
    logger.info("Loaded %s with posext mode=%s", name_or_path, config.posext["mode"])
    return model


# ---- freezing and counting -----------------------------------------------------------


def is_positional(name: str) -> bool:
    """Whether a parameter name (from model.named_parameters()) is a positional parameter."""
    return name.startswith(POSITIONAL_PREFIX) or ".posext." in name


def is_lora(name: str) -> bool:
    """Whether a parameter name is a LoRA adapter weight (RQ4)."""
    return "lora_" in name


def freeze_backbone(
    model: torch.nn.Module, *, train_lora: bool = False, full_ft: bool = False
) -> list[str]:
    """Choose which parameters train; returns their names.

    Default: positional only. With `train_lora`, also LoRA adapters. With `full_ft`, every
    parameter (RQ4 full backbone fine-tuning). `full_ft` and `train_lora` must not both be set.
    """
    if full_ft and train_lora:
        raise ValueError("full_ft and train_lora are mutually exclusive")
    trainable = []
    for name, param in model.named_parameters():
        if full_ft:
            keep = True
        else:
            keep = is_positional(name) or (train_lora and is_lora(name))
        param.requires_grad_(keep)
        if keep:
            trainable.append(name)
    return trainable


def count_parameters(model: torch.nn.Module) -> dict[str, Any]:
    """Trainable and total parameter counts, plus per-tensor trainable counts (store with results)."""
    params = list(model.named_parameters())
    trainable = {n: p.numel() for n, p in params if p.requires_grad}
    return {
        "trainable": sum(trainable.values()),
        "total": sum(p.numel() for _, p in params),
        "trainable_tensors": trainable,
    }


def log_parameter_counts(model: torch.nn.Module) -> dict[str, Any]:
    """Log the trainable-parameter count at startup (CLAUDE.md, "Freezing") and return it."""
    counts = count_parameters(model)
    logger.info(
        "Trainable parameters: %s of %s (%.6f%%) in %s",
        f"{counts['trainable']:,}",
        f"{counts['total']:,}",
        100 * counts["trainable"] / max(counts["total"], 1),
        list(counts["trainable_tensors"]) or "none",
    )
    return counts


def enable_gradient_checkpointing(model: Olmo2PosExtForCausalLM) -> None:
    """Checkpoint activations with use_reentrant=False.

    With a frozen backbone the layer inputs don't require grad, so the reentrant variant would
    silently give the positional parameters no gradient.
    """
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False


# ---- saving and loading trained positional parameters --------------------------------


def share_with_group(path: str | Path) -> None:
    """Add group read/write to a saved weight file.

    safetensors creates files as mode 600 whatever the umask, which also masks out the shared
    SCC folder's ACLs, so teammates could not load the weights.
    """
    path = Path(path)
    path.chmod(path.stat().st_mode | 0o060)


def save_full(model: Olmo2PosExtForCausalLM, out_dir: str | Path) -> Path:
    """Save backbone weights (everything except posext and LoRA) for RQ4 full fine-tuning.

    Keeps each tensor's training dtype: float32 master weights for `train.full_ft` (~6 GB, so a
    resume continues from the exact weights; eval casts to its own dtype on load), bf16 in runs
    from before that fix (~3 GB). Posext stays in `positional.safetensors` (fp32).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {
        name: param.detach().to("cpu").contiguous()
        for name, param in model.named_parameters()
        if not is_positional(name) and not is_lora(name)
    }
    if not tensors:
        raise RuntimeError("save_full found no backbone parameters")
    save_file(tensors, out / FULL_WEIGHTS_FILE)
    share_with_group(out / FULL_WEIGHTS_FILE)
    return out


@torch.no_grad()
def load_full(model: Olmo2PosExtForCausalLM, run_dir: str | Path) -> None:
    """Load backbone weights written by save_full (strict on keys and shapes)."""
    path = Path(run_dir) / FULL_WEIGHTS_FILE
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = load_file(path)
    params = {
        n: p for n, p in model.named_parameters() if not is_positional(n) and not is_lora(n)
    }
    missing, unexpected = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
    if missing or unexpected:
        raise ValueError(f"Full weights mismatch: missing={missing[:5]}..., unexpected={unexpected[:5]}...")
    for name, param in params.items():
        if tuple(saved[name].shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: saved {tuple(saved[name].shape)}, model {tuple(param.shape)}")
        param.copy_(saved[name].to(dtype=param.dtype))


def save_positional(model: Olmo2PosExtForCausalLM, out_dir: str | Path, extra: dict[str, Any] | None = None) -> Path:
    """Save positional parameters (+ LoRA / full backbone when those RQ4 modes are on).

    Always writes `positional.safetensors` (may be empty for yarn/pi) and
    `positional_config.json`. With LoRA, also `lora.safetensors`. With `extra["full_ft"]`,
    also `full.safetensors` (backbone).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {n: p.detach().to("cpu", torch.float32).contiguous() for n, p in model.posext.named_parameters()}
    save_file(tensors, out / WEIGHTS_FILE)
    share_with_group(out / WEIGHTS_FILE)
    meta = {
        "format_version": FORMAT_VERSION,
        "base_model": model.config._name_or_path,
        "posext": model.config.posext,
        **(extra or {}),
    }
    (out / CONFIG_FILE).write_text(json.dumps(meta, indent=2))
    lora_cfg = (extra or {}).get("lora")
    if lora_cfg and lora_cfg.get("enabled"):
        from posext.rq4 import LoraSettings, save_lora

        save_lora(model, out, LoraSettings(**lora_cfg))
    if (extra or {}).get("full_ft"):
        save_full(model, out)
    return out


def read_positional_config(run_dir: str | Path) -> dict[str, Any]:
    """Read the metadata written by save_positional."""
    meta = json.loads((Path(run_dir) / CONFIG_FILE).read_text())
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported positional format version: {meta.get('format_version')}")
    return meta


def _canonical_posext(d: dict[str, Any]) -> dict[str, Any]:
    """A posext config dict in canonical form, for comparing saved and model configs.

    Optional fields added after runs were saved (e.g. `darope.length`) are missing from older
    `positional_config.json` files and stored as null in others; parsing both sides through
    `PosConfig` fills the defaults, so those compare equal while real differences still raise.
    """
    return PosConfig.from_dict(d).to_dict()


@torch.no_grad()
def load_positional(model: Olmo2PosExtForCausalLM, run_dir: str | Path) -> None:
    """Load trained positional parameters into `model`, strictly.

    Raises if the saved positional config differs from the model's, or if any parameter is
    missing, unexpected or has the wrong shape, so a broken run can never load silently as the
    untrained (identity) model.
    """
    meta = read_positional_config(run_dir)
    saved_pos, model_pos = _canonical_posext(meta["posext"]), _canonical_posext(model.config.posext)
    if saved_pos != model_pos:
        diff = {
            k: (saved_pos.get(k), model_pos.get(k))
            for k in set(saved_pos) | set(model_pos)
            if saved_pos.get(k) != model_pos.get(k)
        }
        raise ValueError(f"Saved posext config differs from the model's (saved, model): {diff}")
    saved = load_file(Path(run_dir) / WEIGHTS_FILE)
    params = dict(model.posext.named_parameters())
    missing, unexpected = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
    if missing or unexpected:
        raise ValueError(f"Positional weights mismatch: missing={missing}, unexpected={unexpected}")
    for name, param in params.items():
        if saved[name].shape != param.shape:
            raise ValueError(f"Shape mismatch for {name}: saved {tuple(saved[name].shape)}, model {tuple(param.shape)}")
        param.copy_(saved[name])  # in place: keeps float32 and the Parameter object


def check_full_ft_precision(meta: dict[str, Any], run_dir: str | Path, *, allow_invalid: bool = False) -> None:
    """Refuse a full-FT run trained without fp32 master weights.

    Before 2026-12-14, full FT updated bf16 weights directly and most AdamW steps were rounded away
    (CLAUDE.md, step 9); those runs have no `"master_dtype": "float32"` in positional_config.json.
    `allow_invalid` or POSEXT_ALLOW_INVALID_FFT=1 loads them anyway (with a warning), e.g. for the
    old-vs-new full-FT comparison.
    """
    if meta.get("master_dtype") == "float32":
        return
    msg = (
        f"{run_dir} is a full-FT run without fp32 master weights "
        f"(master_dtype={meta.get('master_dtype')!r}): trained before the 2026-12-14 fix, invalid."
    )
    if allow_invalid or os.environ.get(ALLOW_INVALID_FFT_ENV) == "1":
        logger.warning("%s Loading anyway.", msg)
        return
    raise ValueError(f"{msg} Set {ALLOW_INVALID_FFT_ENV}=1 (or allow_invalid_full_ft=True) to load it anyway.")


def load_trained(
    run_dir: str | Path,
    *,
    base_model: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
    device: str | torch.device | None = None,
    allow_invalid_full_ft: bool = False,
) -> Olmo2PosExtForCausalLM:
    """Rebuild a trained model: base + positional (+ LoRA and/or full backbone if present).

    Full-FT runs without fp32 master weights are refused (`check_full_ft_precision`).
    """
    meta = read_positional_config(run_dir)
    is_full_ft = (Path(run_dir) / FULL_WEIGHTS_FILE).is_file() or bool(meta.get("full_ft"))
    if is_full_ft:
        check_full_ft_precision(meta, run_dir, allow_invalid=allow_invalid_full_ft)
    model = load_model(
        base_model or meta["base_model"],
        meta["posext"],
        dtype=dtype,
        attn_implementation=attn_implementation,
        device=device,
    )
    load_positional(model, run_dir)
    if is_full_ft:
        load_full(model, run_dir)
    from posext.longlora import load_longlora
    from posext.rq4 import load_lora

    load_lora(model, run_dir)
    load_longlora(model, run_dir)  # no-op unless the run trained LongLoRA embedding / norms
    return model


@torch.no_grad()
def reset_positional(
    model, layers: list[int] | None = None, params: list[str] | None = None, bands: list[int] | None = None
) -> None:
    """Put some learned positional parameters back to their initial values, in place.

    For a run trained from `init_from_yarn` the initial values are YaRN's (frequencies + attention
    scaling), so with every parameter and layer reset the model is `yarn` mode exactly (fp32).
    `layers` = layer indices (None = all); `params` = parameter names, e.g. ["tau", "gamma"]
    (temperature only) or ["a"] (frequencies only); None = all. Only per-layer parameters
    (first dim = n_layers) can be reset by layer. `bands` = rotary band indices (None = all); only
    parameters with a band dimension (last dim = head_dim / 2, i.e. the frequencies `a`) can be reset by
    band, so with bands every selected parameter must have one. Accepts a peft-wrapped model (RQ4 LoRA runs).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    pe = base.model.posext
    names = dict(pe.named_parameters())
    if params is not None:
        unknown = sorted(set(params) - set(names))
        if unknown:
            raise ValueError(f"no positional parameter(s) {unknown}; this run has {sorted(names)}")
    saved = {k: v.detach().clone() for k, v in names.items()}
    pe.reset_parameters()
    fresh = {k: v.detach().clone() for k, v in pe.named_parameters()}
    for k, v in pe.named_parameters():
        v.copy_(saved[k])
    layers = list(range(pe.n_layers)) if layers is None else layers
    n_bands = pe.inv_freq.shape[-1]
    if bands is not None:
        bad = [j for j in bands if not 0 <= j < n_bands]
        if bad:
            raise ValueError(f"band(s) {bad} out of range 0..{n_bands - 1}")
    for k, v in pe.named_parameters():
        if params is not None and k not in params:
            continue
        if v.shape[0] != pe.n_layers:
            raise ValueError(f"posext.{k} is not per layer (shape {tuple(v.shape)}); cannot reset by layer")
        if bands is not None and v.shape[-1] != n_bands:
            raise ValueError(f"posext.{k} has no band dimension (shape {tuple(v.shape)}); cannot reset by band")
        for layer in layers:
            if bands is None:
                v[layer] = fresh[k][layer]
            else:
                v[layer][..., bands] = fresh[k][layer][..., bands]
