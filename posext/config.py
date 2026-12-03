"""Load and validate experiment YAML configs for training and evaluation."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from posext.models.build import DEFAULT_MODEL
from posext.models.positional import PosConfig
from posext.rq4 import LoraSettings


def _from_dict(cls: type, d: dict[str, Any] | None) -> Any:
    """Build a dataclass from a dict, rejecting unknown keys so config typos fail loudly."""
    d = dict(d or {})
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class DataConfig:
    """PG-19 / PoSE data settings."""

    regime: str = "long"  # long | pose
    split: str = "train"
    seq_len: int = 16384  # token length of each chunk (4096 under pose)
    target_len: int = 16384  # L' for position ids
    max_sequences: int | None = 100
    max_chunks_per_book: int | None = 1
    n_chunks: int = 2  # pose only
    num_workers: int = 0

    def __post_init__(self) -> None:
        """Validate regime and lengths."""
        if self.regime not in ("long", "pose"):
            raise ValueError(f"data.regime must be 'long' or 'pose', got {self.regime!r}")
        if self.seq_len < 2 or self.target_len < self.seq_len:
            raise ValueError(
                f"need 2 <= seq_len <= target_len, got seq_len={self.seq_len}, target_len={self.target_len}"
            )


@dataclass
class TrainHyperParams:
    """Optimizer / loop settings for positional-only training (and RQ4 LoRA / full FT)."""

    steps: int = 500
    batch_size: int = 1
    lr: float = 1e-3
    lr_backbone: float | None = None  # RQ4 full FT: backbone LR (None -> train.lr)
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    grad_clip: float = 1.0  # global clip; ignored for a group if a per-group clip is set
    clip_freq: float | None = None  # clip only frequency-scale params (a)
    clip_temp: float | None = None  # clip only temperature params
    clip_lora: float | None = None  # clip only LoRA params (RQ4)
    clip_backbone: float | None = None  # clip only backbone params (RQ4 full FT)
    full_ft: bool = False  # RQ4: train every parameter (mutually exclusive with lora)
    # Mixed precision: every trainable weight (LoRA, LongLoRA embed/norm, full_ft backbone) is kept
    # in float32 and the forward runs under bf16/fp16 autocast. Without it, trainable weights stay
    # in `dtype`, and in bf16 updates smaller than ~1/256 of a weight (lr ~1e-5) round away.
    mixed_precision: bool = False
    # LongLoRA shifted sparse attention during training: group size in tokens (LongLoRA: seq_len/4),
    # None = full attention. Evaluation always uses full attention.
    s2_attn_group: int | None = None
    logit_chunk_size: int = 2048  # vocab CE in chunks to fit 16k in memory
    log_every: int = 10
    save_every: int = 100
    seed: int = 0


@dataclass
class ValConfig:
    """Validation during training (PG-19 validation PPL + validation passkey), every `every` steps.

    Kept small on purpose (~30 s per round at 16k): it tracks the trend. The pipeline's full
    validation (val_ppl.json / val_passkey.json) still runs once on the final checkpoint.
    """

    every: int = 0  # optimizer steps between rounds; 0 = off. The last step is always validated.
    at_start: bool = False  # also validate the untrained model (step 0)
    snapshots: bool = True  # save the positional params of each round under snapshots/step_<k>/
    ppl_lengths: list[int] = field(default_factory=lambda: [4096, 16384])
    ppl_max_sequences: int = 8
    ppl_seed: int = 0  # same chunk order as posext.eval.ppl (seed 0)
    passkey_lengths: list[int] = field(default_factory=lambda: [16384])
    passkey_depths: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    passkey_n_per_cell: int = 6  # prompts per (length, depth); 0 = no passkey
    passkey_seed: int = 0  # validation seed (the test passkey seed is 1)
    passkey_prompt: str = "v2"

    def __post_init__(self) -> None:
        """Validate ranges."""
        if self.every < 0:
            raise ValueError(f"val.every must be >= 0, got {self.every}")
        if self.ppl_max_sequences < 1 or self.passkey_n_per_cell < 0:
            raise ValueError("val.ppl_max_sequences must be >= 1 and val.passkey_n_per_cell >= 0")
        if self.passkey_prompt not in ("v1", "v2"):
            raise ValueError(f"val.passkey_prompt must be 'v1' or 'v2', got {self.passkey_prompt!r}")
        self.ppl_lengths = [int(x) for x in self.ppl_lengths]
        self.passkey_lengths = [int(x) for x in self.passkey_lengths]
        self.passkey_depths = [float(x) for x in self.passkey_depths]

    @property
    def enabled(self) -> bool:
        """Whether any validation runs during training."""
        return self.every > 0 and bool(self.ppl_lengths or (self.passkey_lengths and self.passkey_n_per_cell))


@dataclass
class WandbConfig:
    """Optional Weights & Biases logging."""

    enabled: bool = True
    project: str = "frozenrope"
    entity: str | None = None
    run_name: str | None = None


@dataclass
class ExperimentConfig:
    """One reproducible experiment (YAML file)."""

    name: str
    pos: dict[str, Any] = field(default_factory=dict)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainHyperParams = field(default_factory=TrainHyperParams)
    model: str = DEFAULT_MODEL
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    output_dir: str = "outputs/run"
    wandb: WandbConfig = field(default_factory=WandbConfig)
    val: ValConfig = field(default_factory=ValConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    seed: int | None = None  # if set, overrides train.seed

    def __post_init__(self) -> None:
        """Normalize nested configs and seeds."""
        if isinstance(self.data, dict):
            self.data = _from_dict(DataConfig, self.data)
        if isinstance(self.train, dict):
            t = dict(self.train)
            if "betas" in t and isinstance(t["betas"], list):
                t["betas"] = tuple(t["betas"])
            self.train = _from_dict(TrainHyperParams, t)
        if isinstance(self.wandb, dict):
            self.wandb = _from_dict(WandbConfig, self.wandb)
        if isinstance(self.val, dict):
            self.val = _from_dict(ValConfig, self.val)
        if isinstance(self.lora, dict):
            self.lora = _from_dict(LoraSettings, self.lora)
        if self.seed is not None:
            self.train.seed = self.seed
        if self.train.full_ft and self.lora.enabled:
            raise ValueError("train.full_ft and lora.enabled are mutually exclusive")
        g = self.train.s2_attn_group
        if g is not None and (g < 2 or g % 2 or self.data.seq_len % g):
            raise ValueError(f"train.s2_attn_group must be even and divide data.seq_len={self.data.seq_len}, got {g}")
        if self.train.mixed_precision and self.dtype == "float16":
            raise ValueError("train.mixed_precision supports bfloat16 only (float16 would need loss scaling)")
        if self.lora.train_embed_norm and not self.lora.enabled:
            raise ValueError("lora.train_embed_norm needs lora.enabled: true")
        # Validate pos early so typos fail before downloading weights.
        PosConfig.from_dict(self.pos)

    def to_dict(self) -> dict[str, Any]:
        """JSON/YAML-serializable dict (stores with results)."""
        return {
            "name": self.name,
            "model": self.model,
            "dtype": self.dtype,
            "attn_implementation": self.attn_implementation,
            "output_dir": self.output_dir,
            "pos": dict(self.pos),
            "data": asdict(self.data),
            "train": asdict(self.train),
            "wandb": asdict(self.wandb),
            "val": asdict(self.val),
            "lora": asdict(self.lora),
            "seed": self.train.seed,
        }


def config_from_dict(raw: dict[str, Any], *, default_name: str | None = None) -> ExperimentConfig:
    """Validate a raw config mapping (as loaded from YAML); unknown keys are rejected."""
    raw = copy.deepcopy(raw)
    if "name" not in raw and default_name is not None:
        raw["name"] = default_name
    return _from_dict(ExperimentConfig, raw)


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """The YAML mapping of an experiment config, unvalidated."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a mapping, got {type(raw)}")  # noqa: TRY004
    return raw


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment YAML; unknown top-level keys are rejected."""
    path = Path(path)
    return config_from_dict(load_raw_config(path), default_name=path.stem)
