"""RQ4 LongLoRA (Chen et al., ICLR 2024) on top of the RQ4 LoRA code (posext/rq4.py, unchanged).

LongLoRA = LoRA (the `lora:` config section, as every LoRA arm) plus two parts, set in their own
`longlora:` config section so the LoRA code and configs stay untouched:

- `train_embed_norm`: also train the input embedding and every norm weight. They join the LoRA
  optimizer group (lora.lr, clip_lora). Saved as `embed_norm.safetensors` + `longlora_config.json`
  next to the adapters; `load_trained` loads them (strict: a run that trained them must have them).
- `s2_attn_group`: shifted sparse attention during training only (posext/models/s2attn.py).
  Evaluation and generation always use full attention.

Both are off by default; with `longlora:` absent nothing changes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from posext.models.build import is_lora, is_positional
from posext.models.s2attn import set_s2_attn

logger = logging.getLogger(__name__)

EMBED_NORM_WEIGHTS = "embed_norm.safetensors"
LONGLORA_CONFIG = "longlora_config.json"


@dataclass
class LongLoraSettings:
    """LongLoRA additions to LoRA (YAML: `longlora:`)."""

    train_embed_norm: bool = False
    s2_attn_group: int | None = None  # tokens per attention group in training (LongLoRA: seq_len / 4)

    @property
    def enabled(self) -> bool:
        """Whether any LongLoRA part is on."""
        return self.train_embed_norm or self.s2_attn_group is not None

    def validate(self, *, lora_enabled: bool, seq_len: int, snapshots: bool) -> None:
        """Raise on settings that cannot work together."""
        if self.enabled and not lora_enabled:
            raise ValueError("longlora: needs lora.enabled: true (LongLoRA is LoRA plus extras)")
        g = self.s2_attn_group
        if g is not None and (g < 2 or g % 2 or seq_len % g):
            raise ValueError(f"longlora.s2_attn_group must be even and divide data.seq_len={seq_len}, got {g}")
        if self.train_embed_norm and snapshots:
            raise ValueError("longlora.train_embed_norm needs val.snapshots: false (snapshots skip the embedding)")


def is_embed_norm(name: str) -> bool:
    """Input embedding or any RMSNorm weight.

    OLMo-2: `model.embed_tokens`, per layer `q_norm`, `k_norm`, `post_attention_layernorm`,
    `post_feedforward_layernorm`, and the final `model.norm`. Not `lm_head` (untied in OLMo-2;
    LongLoRA opens only the input embedding).
    """
    if is_lora(name) or is_positional(name):
        return False
    module = name.rsplit(".", 1)[0]
    return module.endswith("embed_tokens") or module.rsplit(".", 1)[-1].endswith("norm")


def _embed_norm_params(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in model.named_parameters() if is_embed_norm(n)}


def prepare_longlora(model: torch.nn.Module, settings: LongLoraSettings) -> list[str]:
    """After freeze_backbone: unfreeze embedding + norms and turn S2-Attn on, as configured.

    Returns the names of the parameters it made trainable.
    """
    opened = []
    if settings.train_embed_norm:
        for name, param in _embed_norm_params(model).items():
            param.requires_grad_(True)
            opened.append(name)
        logger.info("LongLoRA: training the input embedding and %d norm weights", len(opened) - 1)
    if settings.s2_attn_group is not None:
        set_s2_attn(model, settings.s2_attn_group)
        logger.info("LongLoRA: S2-Attn in training, group size %d tokens", settings.s2_attn_group)
    return opened


def save_longlora(model: torch.nn.Module, out_dir: str | Path, settings: LongLoraSettings) -> None:
    """Write longlora_config.json, and embed_norm.safetensors when those weights train. No-op if off."""
    if not settings.enabled:
        return
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if settings.train_embed_norm:
        params = _embed_norm_params(model)
        save_file({n: p.detach().to("cpu").contiguous() for n, p in params.items()}, out / EMBED_NORM_WEIGHTS)
    (out / LONGLORA_CONFIG).write_text(json.dumps(asdict(settings), indent=2))


@torch.no_grad()
def load_embed_norm(model: torch.nn.Module, run_dir: str | Path) -> None:
    """Load embed_norm.safetensors strictly (same names and shapes), casting to the model dtype."""
    path = Path(run_dir) / EMBED_NORM_WEIGHTS
    if not path.is_file():
        raise FileNotFoundError(f"{run_dir} was trained with longlora.train_embed_norm but has no {EMBED_NORM_WEIGHTS}")
    saved, params = load_file(path), _embed_norm_params(model)
    missing, unexpected = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
    if missing or unexpected:
        raise ValueError(f"Embed/norm weights mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    for name, param in params.items():
        if tuple(saved[name].shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: saved {tuple(saved[name].shape)}, model {tuple(param.shape)}")
        param.copy_(saved[name].to(param.dtype))


def load_longlora(model: torch.nn.Module, run_dir: str | Path) -> None:
    """Load a run's LongLoRA weights if it has any (no-op for every other run)."""
    cfg_path = Path(run_dir) / LONGLORA_CONFIG
    if not cfg_path.is_file():
        return
    settings = LongLoraSettings(**json.loads(cfg_path.read_text()))
    if settings.train_embed_norm:
        load_embed_norm(model, run_dir)
        logger.info("Loaded LongLoRA embedding/norm weights from %s", run_dir)
