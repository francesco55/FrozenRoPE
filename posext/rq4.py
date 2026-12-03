"""RQ4: LoRA on W_Q/W_K (then full fine-tuning) to locate the remaining gap.

LoRA is optional (`uv sync --extra lora`). Adapters are injected in-place with peft so the
model stays an `Olmo2PosExtForCausalLM` (chunked CE, `model.posext`, and `generate` keep working).
Adapters are saved next to the positional checkpoint as `lora.safetensors` + `lora_config.json`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

LORA_WEIGHTS = "lora.safetensors"
LORA_CONFIG = "lora_config.json"
EMBED_NORM_WEIGHTS = "embed_norm.safetensors"  # LongLoRA: trained input embedding + norm weights
DEFAULT_TARGETS = ("q_proj", "k_proj")
# All transformer linear layers (attention + MLP). Used for "LoRA on all weights" RQ4 cells.
ALL_LINEAR_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class LoraSettings:
    """LoRA hyperparameters (YAML: `lora:`)."""

    enabled: bool = False
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGETS))
    lr: float | None = None  # None -> train.lr (set a smaller value in RQ4 configs)
    clip: float | None = None  # per-group grad clip for LoRA params; None -> with global clip
    # LongLoRA (Chen et al., 2024): also train the input embedding and every norm weight. They
    # share the LoRA optimizer group (lr, clip). Saved as embed_norm.safetensors.
    train_embed_norm: bool = False

    def __post_init__(self) -> None:
        """Validate ranges."""
        if self.r < 1:
            raise ValueError(f"lora.r must be >= 1, got {self.r}")
        if self.alpha < 1:
            raise ValueError(f"lora.alpha must be >= 1, got {self.alpha}")
        if self.dropout < 0 or self.dropout >= 1:
            raise ValueError(f"lora.dropout must be in [0, 1), got {self.dropout}")
        if not self.target_modules:
            raise ValueError("lora.target_modules must be non-empty")
        self.target_modules = [str(m) for m in self.target_modules]


def is_lora_param(name: str) -> bool:
    """Whether a `named_parameters()` name is a LoRA adapter weight."""
    return "lora_" in name


def require_peft():
    """Import peft or raise a clear install hint."""
    try:
        import peft
        from peft import LoraConfig, inject_adapter_in_model
        from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "LoRA requires peft. Install with: uv sync --extra lora"
        ) from exc
    return peft, LoraConfig, inject_adapter_in_model, get_peft_model_state_dict, set_peft_model_state_dict


def has_lora(model: torch.nn.Module) -> bool:
    """True if any LoRA parameters are already present on the model."""
    return any(is_lora_param(n) for n, _ in model.named_parameters())


def apply_lora(model: torch.nn.Module, settings: LoraSettings) -> torch.nn.Module:
    """Inject LoRA into `target_modules` in place; returns the same model object.

    No-op if disabled. Idempotent if adapters are already present (e.g. after resume).
    """
    if not settings.enabled:
        return model
    if has_lora(model):
        return model
    _, LoraConfig, inject_adapter_in_model, _, _ = require_peft()
    config = LoraConfig(
        r=settings.r,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(settings.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    inject_adapter_in_model(config, model)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if is_lora_param(n))
    logger.info(
        "Injected LoRA r=%d alpha=%d on %s (%s adapter params)",
        settings.r,
        settings.alpha,
        settings.target_modules,
        f"{n_lora:,}",
    )
    return model


def save_lora(model: torch.nn.Module, out_dir: str | Path, settings: LoraSettings) -> Path | None:
    """Save LoRA adapter weights + config; no-op if LoRA is disabled or absent."""
    if not settings.enabled:
        return None
    _, _, _, get_peft_model_state_dict, _ = require_peft()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(model)
    if not state:
        raise RuntimeError("lora.enabled but no LoRA parameters found on the model")
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in state.items()}
    save_file(tensors, out / LORA_WEIGHTS)
    if settings.train_embed_norm:
        save_embed_norm(model, out)
    (out / LORA_CONFIG).write_text(json.dumps(asdict(settings), indent=2))
    return out


def _embed_norm_params(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    from posext.models.build import is_embed_norm

    return {n: p for n, p in model.named_parameters() if is_embed_norm(n)}


def save_embed_norm(model: torch.nn.Module, out_dir: str | Path) -> Path:
    """Save the input embedding and norm weights (LongLoRA) in their training dtype."""
    params = _embed_norm_params(model)
    if not params:
        raise RuntimeError("train_embed_norm but the model has no embedding / norm parameters")
    path = Path(out_dir) / EMBED_NORM_WEIGHTS
    save_file({n: p.detach().to("cpu").contiguous() for n, p in params.items()}, path)
    return path


@torch.no_grad()
def load_embed_norm(model: torch.nn.Module, run_dir: str | Path) -> None:
    """Load embed_norm.safetensors strictly (same names and shapes), casting to the model dtype."""
    path = Path(run_dir) / EMBED_NORM_WEIGHTS
    if not path.is_file():
        raise FileNotFoundError(f"{run_dir} was trained with lora.train_embed_norm but has no {EMBED_NORM_WEIGHTS}")
    saved, params = load_file(path), _embed_norm_params(model)
    missing, unexpected = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
    if missing or unexpected:
        raise ValueError(f"Embed/norm weights mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    for name, param in params.items():
        if tuple(saved[name].shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: saved {tuple(saved[name].shape)}, model {tuple(param.shape)}")
        param.copy_(saved[name].to(param.dtype))


def load_lora_weights(model: torch.nn.Module, run_dir: str | Path) -> None:
    """Copy saved adapter tensors (and LongLoRA embed/norm weights, if saved) into the model."""
    _, _, _, _, set_peft_model_state_dict = require_peft()
    saved = load_file(Path(run_dir) / LORA_WEIGHTS)
    set_peft_model_state_dict(model, saved)
    cfg_path = Path(run_dir) / LORA_CONFIG
    if cfg_path.is_file() and json.loads(cfg_path.read_text()).get("train_embed_norm"):
        load_embed_norm(model, run_dir)


def load_lora(model: torch.nn.Module, run_dir: str | Path) -> torch.nn.Module:
    """Inject adapters from a run dir if needed, then load weights (no-op if no lora files)."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / LORA_CONFIG
    if not cfg_path.is_file():
        return model
    settings = LoraSettings(**json.loads(cfg_path.read_text()))
    settings.enabled = True
    apply_lora(model, settings)
    load_lora_weights(model, run_dir)
    logger.info("Loaded LoRA adapters from %s", run_dir)
    return model


def run_rq4(*_args, **_kwargs):  # noqa: ANN001, ANN002
    """Use `posext.train` with configs under `configs/rq4/` (LoRA or `train.full_ft`)."""
    raise NotImplementedError(
        "RQ4 runs through posext.train with configs/rq4/*.yaml "
        "(lora.enabled: true, or train.full_ft: true)."
    )
