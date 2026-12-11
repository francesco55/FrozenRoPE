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
    layers: list[int] | None = None  # decoder layers to adapt (peft layers_to_transform); None -> all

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
        if self.layers is not None:
            if not self.layers or any(int(x) < 0 for x in self.layers):
                raise ValueError(f"lora.layers must be a non-empty list of layer indices >= 0, got {self.layers}")
            self.layers = sorted({int(x) for x in self.layers})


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
        **({"layers_to_transform": list(settings.layers), "layers_pattern": "layers"} if settings.layers else {}),
    )
    inject_adapter_in_model(config, model)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if is_lora_param(n))
    logger.info(
        "Injected LoRA r=%d alpha=%d on %s, layers %s (%s adapter params)",
        settings.r,
        settings.alpha,
        settings.target_modules,
        settings.layers or "all",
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
    (out / LORA_CONFIG).write_text(json.dumps(asdict(settings), indent=2))
    return out


def load_lora_weights(model: torch.nn.Module, run_dir: str | Path) -> None:
    """Copy saved adapter tensors into an already-injected model."""
    _, _, _, _, set_peft_model_state_dict = require_peft()
    saved = load_file(Path(run_dir) / LORA_WEIGHTS)
    set_peft_model_state_dict(model, saved)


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
