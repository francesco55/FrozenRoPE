"""RQ4 full fine-tuning precision: fp32 master weights + autocast (fix ported from feat/rq4-full-ft).

The first FFT runs updated bf16 weights directly with AdamW. An Adam step is ~lr per element, and
bf16 rounds it away whenever |w| > lr * 2^8, so at lr 3e-5 only ~20% of linear weights ever moved.
These tests pin the fix on the tiny OLMo-2 (CPU autocast in bf16) and show the old path's failure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from posext import train as tr
from posext.config import config_from_dict
from posext.models.build import FULL_WEIGHTS_FILE, load_trained, read_positional_config
from tests.conftest import make_posext
from tests.test_train import offline  # noqa: F401 (pytest fixture)

LR_BACKBONE = 1e-5  # threshold lr * 2^8 = 2.6e-3, well inside the tiny model's N(0, 0.02) weights


def fft_cfg(out_dir: Path, *, dtype: str = "bfloat16", steps: int = 2) -> Any:
    """Tiny full-FT config: fixed YaRN positions, backbone at a realistic small lr."""
    return config_from_dict(
        {
            "name": "tiny_fft",
            "dtype": dtype,
            "attn_implementation": "eager",
            "pos": {"mode": "yarn", "yarn": {"factor": 4.0}},
            "data": {"regime": "long", "seq_len": 32, "target_len": 32, "max_sequences": 4},
            "train": {
                "steps": steps,
                "lr": LR_BACKBONE,
                "full_ft": True,
                "batch_size": 2,
                "log_every": 1,
                "save_every": steps,
                "logit_chunk_size": 64,
            },
            "output_dir": str(out_dir),
            "wandb": {"enabled": False},
        }
    )


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, offline: dict[str, torch.Tensor]):  # noqa: F811
    """Like `offline`, but the loader honours `dtype` (as the real load_model does); keeps the model."""
    models: list[torch.nn.Module] = []

    def load(name, *, pos, dtype, attn_implementation, device):
        models.append(make_posext(pos, offline).to(device=device, dtype=dtype))
        return models[-1]

    monkeypatch.setattr(tr, "load_model", load)
    return models


def linear_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Attention + MLP projection weights: every element gets a nonzero gradient each step."""
    return {
        n: p.detach().float()
        for n, p in model.named_parameters()
        if "layers." in n and n.endswith("proj.weight")
    }


def fraction_changed(model: torch.nn.Module, base: dict[str, torch.Tensor]) -> float:
    """Share of linear-weight elements that differ from the base weights (rounded to bf16, as loaded)."""
    after = linear_weights(model)
    changed = sum(int((after[n] != base[n].to(torch.bfloat16).float()).sum()) for n in after)
    return changed / sum(v.numel() for v in after.values())


def test_bf16_full_ft_keeps_fp32_master_weights(tmp_path: Path, built, offline) -> None:  # noqa: F811
    tr.train(fft_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    model = built[0]
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    saved = load_file(tmp_path / FULL_WEIGHTS_FILE)
    assert {t.dtype for t in saved.values()} == {
        torch.float32
    }  # resume continues from exact weights
    assert read_positional_config(tmp_path)["master_dtype"] == "float32"
    assert '"master_dtype": "float32"' in (tmp_path / "train_summary.json").read_text()


def test_small_lr_moves_nearly_every_weight(tmp_path: Path, built, offline) -> None:  # noqa: F811
    """The check from the plan: after training, (almost) every linear weight differs from the base."""
    tr.train(fft_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    assert fraction_changed(built[0], offline) > 0.99


def test_pure_bf16_update_loses_most_steps(tmp_path: Path, built, offline, monkeypatch) -> None:  # noqa: F811
    """Regression witness: the old path (bf16 weights, no master copy) leaves most weights frozen."""
    monkeypatch.setattr(tr, "master_dtype", lambda cfg: torch.bfloat16)
    tr.train(fft_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    assert built[0].model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    assert fraction_changed(built[0], offline) < 0.5


def test_autocast_only_for_full_ft() -> None:
    cpu = torch.device("cpu")
    full = fft_cfg(Path("unused"))
    assert tr.master_dtype(full) == torch.float32
    assert isinstance(tr.autocast_context(full, cpu), torch.autocast)
    assert not isinstance(
        tr.autocast_context(fft_cfg(Path("unused"), dtype="float32"), cpu), torch.autocast
    )
    frozen = config_from_dict({"name": "f", "dtype": "bfloat16", "pos": {"mode": "learned_freq"}})
    assert tr.master_dtype(frozen) == torch.bfloat16  # positional-only runs unchanged
    assert not isinstance(tr.autocast_context(frozen, cpu), torch.autocast)


def test_fp32_run_reloads_into_bf16_eval_model(tmp_path: Path, built, offline, monkeypatch) -> None:  # noqa: F811
    """Eval loads in bf16: the fp32 full.safetensors is cast on load."""
    from posext.models import build

    tr.train(fft_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    monkeypatch.setattr(
        build, "load_model", lambda name, pos, *, dtype, **_: make_posext(pos, offline).to(dtype)
    )
    loaded = load_trained(tmp_path, dtype=torch.bfloat16)
    key = "model.layers.0.self_attn.q_proj.weight"
    expected = dict(built[0].named_parameters())[key].detach().to(torch.bfloat16)
    assert torch.equal(dict(loaded.named_parameters())[key], expected)


def test_load_trained_refuses_full_ft_without_fp32_master(tmp_path: Path, monkeypatch) -> None:
    """Old full-FT runs (no master_dtype float32) are invalid: refused unless explicitly allowed."""
    from posext.models import build

    meta = {"format_version": build.FORMAT_VERSION, "base_model": "x", "posext": {}, "full_ft": True}
    (tmp_path / build.CONFIG_FILE).write_text(json.dumps(meta))
    monkeypatch.delenv(build.ALLOW_INVALID_FFT_ENV, raising=False)
    with pytest.raises(ValueError, match="without fp32 master weights"):
        build.load_trained(tmp_path)  # refused before any model is loaded
    for bad in ({**meta, "master_dtype": "bfloat16"}, meta):
        with pytest.raises(ValueError):
            build.check_full_ft_precision(bad, tmp_path)
        build.check_full_ft_precision(bad, tmp_path, allow_invalid=True)  # warns, no error
    monkeypatch.setenv(build.ALLOW_INVALID_FFT_ENV, "1")
    build.check_full_ft_precision(meta, tmp_path)
    build.check_full_ft_precision({**meta, "master_dtype": "float32"}, tmp_path)
