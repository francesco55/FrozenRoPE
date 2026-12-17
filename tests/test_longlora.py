"""CPU tests for RQ4 LongLoRA (posext/longlora.py): trainable embedding + norms on top of LoRA."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from posext.config import config_from_dict, load_config
from posext.longlora import (
    EMBED_NORM_WEIGHTS,
    LongLoraSettings,
    is_embed_norm,
    load_longlora,
    prepare_longlora,
    save_longlora,
)
from posext.models.build import freeze_backbone, is_lora
from posext.rq4 import LoraSettings, apply_lora
from posext.train import build_optimizer, forward_loss
from tests.conftest import TINY, make_posext
from tests.test_train import offline  # noqa: F401 (pytest fixture)

peft = pytest.importorskip("peft")

ROOT = Path(__file__).resolve().parents[1]
POS = {"mode": "yarn", "yarn": {"factor": 4.0}}
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
LORA = {"enabled": True, "r": 4, "alpha": 8, "target_modules": ATTN, "lr": 2e-4}


def longlora_model(base: dict[str, torch.Tensor] | None = None, embed_norm: bool = True):
    model = make_posext(POS, base)
    apply_lora(model, LoraSettings(**LORA))
    freeze_backbone(model, train_lora=True)
    prepare_longlora(model, LongLoraSettings(train_embed_norm=embed_norm))
    return model


def batch(n: int = 16) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.randint(0, TINY["vocab_size"], (1, n)),
        "labels": torch.randint(0, TINY["vocab_size"], (1, n)),
        "attention_mask": torch.ones(1, n, dtype=torch.long),
        "position_ids": torch.arange(n).unsqueeze(0),
    }


def cfg_dict(tmp: Path | None = None, **longlora) -> dict:
    return {
        "name": "tiny_longlora", "attn_implementation": "eager", "pos": POS,
        "data": {"regime": "long", "seq_len": 32, "target_len": 32, "max_sequences": 4},
        "train": {"steps": 2, "lr": 1e-2, "log_every": 1, "save_every": 2, "logit_chunk_size": 64},
        "lora": LORA, "longlora": {"train_embed_norm": True, **longlora},
        "output_dir": str(tmp or "outputs/x"), "wandb": {"enabled": False},
    }


def test_embed_norm_names() -> None:
    names = [n for n, _ in make_posext(POS).named_parameters()]
    picked = {n for n in names if is_embed_norm(n)}
    # embedding + final norm + 4 norms per layer (q_norm, k_norm, post-attention, post-feedforward)
    assert len(picked) == 2 + 4 * TINY["num_hidden_layers"]
    assert "model.embed_tokens.weight" in picked and "model.norm.weight" in picked
    assert not any("lm_head" in n or "proj" in n or "mlp" in n for n in picked)


def test_trainable_set() -> None:
    model = longlora_model()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {n for n, _ in model.named_parameters() if is_lora(n) or is_embed_norm(n)}


def test_off_is_plain_lora() -> None:
    model = longlora_model(embed_norm=False)
    assert not any(p.requires_grad for n, p in model.named_parameters() if is_embed_norm(n))
    assert all(m.s2_group is None for m in model.modules() if hasattr(m, "s2_group"))


def test_embed_norm_in_lora_optimizer_group() -> None:
    model = longlora_model()
    opt = build_optimizer(model, config_from_dict(cfg_dict()))
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == LORA["lr"]
    in_group = {id(p) for p in opt.param_groups[0]["params"]}
    assert all(id(p) in in_group for n, p in model.named_parameters() if is_embed_norm(n))


def test_gradients_reach_embedding_norms_and_adapters() -> None:
    model = longlora_model().train()
    forward_loss(model, batch(), chunk_size=8).backward()
    for n, p in model.named_parameters():
        if p.requires_grad and "lora_A" not in n:  # lora_A has zero grad while lora_B is still 0
            assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_save_load_roundtrip(tmp_path: Path) -> None:
    base = {k: v.clone() for k, v in make_posext(POS).state_dict().items()}
    model = longlora_model(base)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    save_longlora(model, tmp_path, LongLoraSettings(train_embed_norm=True))
    assert (tmp_path / EMBED_NORM_WEIGHTS).is_file()
    loaded = make_posext(POS, base)
    load_longlora(loaded, tmp_path)
    for n, p in loaded.named_parameters():
        if is_embed_norm(n):
            assert torch.equal(p, dict(model.named_parameters())[n]), n


def test_missing_embed_norm_file_fails(tmp_path: Path) -> None:
    save_longlora(longlora_model(), tmp_path, LongLoraSettings(train_embed_norm=True))
    (tmp_path / EMBED_NORM_WEIGHTS).unlink()
    with pytest.raises(FileNotFoundError):
        load_longlora(make_posext(POS), tmp_path)


def test_other_runs_unaffected(tmp_path: Path) -> None:
    """No longlora: section: nothing saved, nothing loaded, config dict unchanged."""
    save_longlora(make_posext(POS), tmp_path, LongLoraSettings())
    assert not list(tmp_path.iterdir())
    load_longlora(make_posext(POS), tmp_path)  # no-op
    assert "longlora" not in config_from_dict({"name": "x"}).to_dict()


def test_config_guards() -> None:
    no_lora = {**cfg_dict(), "lora": {"enabled": False}}
    with pytest.raises(ValueError, match="lora.enabled"):
        config_from_dict(no_lora)
    with pytest.raises(ValueError, match="snapshots"):
        config_from_dict({**cfg_dict(), "val": {"every": 10, "snapshots": True}})
    for bad in (7, 12):
        with pytest.raises(ValueError, match="s2_attn_group"):
            config_from_dict(cfg_dict(s2_attn_group=bad))
    with pytest.raises(ValueError, match="Unknown"):
        config_from_dict(cfg_dict(typo=1))


def test_train_end_to_end_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline) -> None:  # noqa: F811
    """posext.train with LongLoRA, then load_trained (what every eval uses) rebuilds the model."""
    from posext import train as tr
    from posext.models import build

    built = []
    original = tr.prepare_longlora
    monkeypatch.setattr(tr, "prepare_longlora", lambda m, s: built.append(m) or original(m, s))
    cfg = config_from_dict(cfg_dict(tmp_path, s2_attn_group=8))
    tr.train(cfg, device=torch.device("cpu"), no_wandb=True)
    model = built[0].eval()
    assert not torch.equal(model.model.embed_tokens.weight, offline["model.embed_tokens.weight"])

    monkeypatch.setattr(build, "load_model", lambda name, pos, **kw: make_posext(pos, offline))
    loaded = build.load_trained(tmp_path, dtype=torch.float32).eval()
    ids = torch.randint(0, TINY["vocab_size"], (1, 24))
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids).logits, model(ids).logits, rtol=0, atol=0)


def test_longlora_config_matches_lora_arm() -> None:
    """configs/rq4/longlora_yarn_tuned.yaml = the team's LoRA arm settings + the longlora: section."""
    cfg = load_config(ROOT / "configs/rq4/longlora_yarn_tuned.yaml")
    ref = load_config(ROOT / "configs/rq4/lora_qk_yarn_tuned.yaml")
    assert cfg.longlora.train_embed_norm and cfg.longlora.s2_attn_group == cfg.data.seq_len // 4
    assert sorted(cfg.lora.target_modules) == sorted(ATTN)
    for section in ("pos", "data", "train", "val", "dtype"):
        assert getattr(cfg, section) == getattr(ref, section), section
    for key in ("enabled", "r", "alpha", "dropout", "lr", "clip"):
        assert getattr(cfg.lora, key) == getattr(ref.lora, key), key
