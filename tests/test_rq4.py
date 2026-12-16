"""CPU tests for RQ4 LoRA: inject, freeze, train a step, save/load adapters."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from posext.config import config_from_dict, load_config
from posext.models.build import count_parameters, freeze_backbone, is_lora, load_trained, save_positional
from posext.rq4 import LoraSettings, apply_lora, has_lora, load_lora, save_lora
from posext.train import build_optimizer, clip_gradients, forward_loss
from tests.conftest import TINY, make_posext

peft = pytest.importorskip("peft")


def _lora_model(pos: dict | None = None):
    model = make_posext(pos or {"mode": "learned_freq", "granularity": "shared"})
    apply_lora(model, LoraSettings(enabled=True, r=4, alpha=8, dropout=0.0, target_modules=["q_proj", "k_proj"]))
    freeze_backbone(model, train_lora=True)
    return model


def test_apply_lora_trains_adapters_and_posext() -> None:
    model = _lora_model()
    assert has_lora(model)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any(is_lora(n) for n in names)
    assert any("posext" in n for n in names)
    assert all(is_lora(n) or "posext" in n for n in names)
    # Base projection weights stay frozen; only lora_A / lora_B train.
    base_proj = [
        n for n, p in model.named_parameters()
        if ("q_proj" in n or "k_proj" in n) and "lora_" not in n
    ]
    assert base_proj and all(not dict(model.named_parameters())[n].requires_grad for n in base_proj)


def test_lora_save_load_roundtrip(tmp_path: Path) -> None:
    model = _lora_model({"mode": "learned_freq_temp", "granularity": "shared", "temp": {"form": "constant"}})
    with torch.no_grad():
        for n, p in model.named_parameters():
            if is_lora(n):
                p.add_(0.1)
            if n.endswith("posext.a") or n.endswith("posext.log_tau"):
                p.add_(0.2)
    settings = LoraSettings(enabled=True, r=4, alpha=8, target_modules=["q_proj", "k_proj"])
    save_positional(
        model,
        tmp_path,
        extra={"lora": settings.__dict__ | {"target_modules": list(settings.target_modules)}},
    )
    assert (tmp_path / "lora.safetensors").is_file()
    assert (tmp_path / "lora_config.json").is_file()
    assert (tmp_path / "lora.safetensors").stat().st_mode & 0o060 == 0o060  # readable by teammates

    loaded = make_posext({"mode": "learned_freq_temp", "granularity": "shared", "temp": {"form": "constant"}})
    from posext.models.build import load_positional

    load_positional(loaded, tmp_path)
    load_lora(loaded, tmp_path)
    freeze_backbone(loaded, train_lora=True)
    for n, p in model.named_parameters():
        if not (is_lora(n) or "posext" in n):
            continue
        q = dict(loaded.named_parameters())[n]
        assert torch.allclose(p, q), n


def test_lora_optimizer_separate_lr() -> None:
    model = _lora_model()
    cfg = config_from_dict({
        "name": "t",
        "pos": {"mode": "learned_freq", "granularity": "shared"},
        "train": {"lr": 1e-2, "clip_freq": 1.0, "clip_lora": 1.0},
        "lora": {"enabled": True, "r": 4, "alpha": 8, "lr": 1e-4, "target_modules": ["q_proj", "k_proj"]},
    })
    # Re-apply settings from cfg (model already has adapters).
    opt = build_optimizer(model, cfg)
    assert len(opt.param_groups) == 2
    lrs = sorted(g["lr"] for g in opt.param_groups)
    assert lrs == pytest.approx([1e-4, 1e-2])


def test_lora_forward_and_grad() -> None:
    model = _lora_model().train()
    cfg = config_from_dict({
        "name": "t",
        "pos": {"mode": "learned_freq", "granularity": "shared"},
        "train": {"lr": 1e-2, "grad_clip": 1.0},
        "lora": {"enabled": True, "r": 4, "alpha": 8, "lr": 1e-4},
    })
    opt = build_optimizer(model, cfg)
    batch = {
        "input_ids": torch.randint(0, TINY["vocab_size"], (1, 16)),
        "labels": torch.randint(0, TINY["vocab_size"], (1, 16)),
        "attention_mask": torch.ones(1, 16, dtype=torch.long),
        "position_ids": torch.arange(16).unsqueeze(0),
    }
    loss = forward_loss(model, batch, chunk_size=8)
    loss.backward()
    clip_gradients(model, cfg)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if is_lora(n))
    opt.step()


def test_rq4_configs_load() -> None:
    root = Path(__file__).resolve().parents[1]
    lora = load_config(root / "configs/rq4/lora_temp_head_yarn.yaml")
    ctrl = load_config(root / "configs/rq4/pos_only_temp_head_yarn.yaml")
    assert lora.lora.enabled and lora.data.max_sequences == lora.train.steps == 500
    assert lora.lora.lr == 1e-4 and lora.train.lr == 1e-2
    assert not ctrl.lora.enabled
    yarn = load_config(root / "configs/rq4/lora_qk_yarn_tuned.yaml")
    assert yarn.lora.enabled and yarn.pos["mode"] == "yarn" and yarn.lora.target_modules == ["q_proj", "k_proj"]
    all_pi = load_config(root / "configs/rq4/lora_all_pi.yaml")
    assert all_pi.pos["mode"] == "pi" and "v_proj" in all_pi.lora.target_modules
    fft_y = load_config(root / "configs/rq4/fft_yarn_tuned.yaml")
    assert fft_y.train.full_ft and not fft_y.lora.enabled
    fft_p = load_config(root / "configs/rq4/fft_temp_head_yarn.yaml")
    assert fft_p.train.full_ft and fft_p.train.lr_backbone == 1e-5
    with pytest.raises(ValueError, match="mutually exclusive"):
        config_from_dict({
            "name": "bad",
            "pos": {"mode": "yarn"},
            "train": {"full_ft": True, "steps": 1},
            "lora": {"enabled": True, "r": 4, "alpha": 8},
        })


def test_full_ft_unfreezes_backbone_and_saves(tmp_path: Path) -> None:
    from posext.models.build import FULL_WEIGHTS_FILE, load_full, load_positional, save_positional

    model = make_posext({"mode": "yarn"})
    freeze_backbone(model, full_ft=True)
    assert all(p.requires_grad for _, p in model.named_parameters())
    key = "model.layers.0.self_attn.q_proj.weight"
    with torch.no_grad():
        dict(model.named_parameters())[key].add_(0.5)
    save_positional(model, tmp_path, extra={"full_ft": True})
    assert (tmp_path / FULL_WEIGHTS_FILE).is_file()
    # Tiny models have no HF repo id; round-trip via load_full on a fresh copy.
    loaded = make_posext({"mode": "yarn"})
    load_positional(loaded, tmp_path)
    load_full(loaded, tmp_path)
    assert torch.allclose(dict(model.named_parameters())[key], dict(loaded.named_parameters())[key])


def test_lora_on_training_free_mode_is_trainable_in_pipeline(tmp_path: Path) -> None:
    from posext import pipeline as pl

    base = {
        "name": "rq4_lora_yarn",
        "pos": {"mode": "yarn", "yarn": {"factor": 4.0, "beta_fast": 64.0, "beta_slow": 2.0, "attention_factor": 1.2}},
        "train": {"steps": 10, "lr": 1e-4},
        "lora": {"enabled": True, "r": 4, "alpha": 8, "lr": 1e-4, "target_modules": ["q_proj", "k_proj"]},
        "data": {"regime": "long", "seq_len": 128, "target_len": 128, "max_sequences": 2},
    }
    (v,), _ = pl.expand_variants(base, [], tmp_path)
    assert v.trainable and v.model_args == ["--run", v.run_dir]


def test_lora_all_linear_targets() -> None:
    from posext.rq4 import ALL_LINEAR_TARGETS

    model = make_posext({"mode": "pi", "pi_factor": 4.0})
    apply_lora(
        model,
        LoraSettings(enabled=True, r=4, alpha=8, target_modules=list(ALL_LINEAR_TARGETS)),
    )
    freeze_backbone(model, train_lora=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any("v_proj" in n and "lora_" in n for n in trainable)
    assert any("down_proj" in n and "lora_" in n for n in trainable)
    assert all(is_lora(n) for n in trainable)  # pi has no posext params


def test_lora_layers_restricts_adapters(tmp_path: Path) -> None:
    pos = {"mode": "learned_freq_temp", "granularity": "shared", "temp": {"form": "constant"}}
    model = make_posext(pos)
    settings = LoraSettings(enabled=True, r=4, alpha=8, target_modules=["q_proj", "k_proj"], layers=[2, 1, 2])
    assert settings.layers == [1, 2]
    apply_lora(model, settings)
    lora_names = [n for n, _ in model.named_parameters() if is_lora(n)]
    layers = {int(n.split("layers.")[1].split(".")[0]) for n in lora_names}
    assert layers == {1, 2}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if is_lora(n):
                p.add_(0.1)
    save_lora(model, tmp_path, settings)
    loaded = make_posext(pos)
    load_lora(loaded, tmp_path)
    got = {n for n, _ in loaded.named_parameters() if is_lora(n)}
    assert got == set(lora_names)
    for n in lora_names:
        assert torch.equal(dict(loaded.named_parameters())[n], dict(model.named_parameters())[n])
    with pytest.raises(ValueError, match="lora.layers"):
        LoraSettings(layers=[])


def test_head_attention_lora_layer_configs_load() -> None:
    root = Path(__file__).resolve().parents[1]
    for tag, layers in (("11_13", [11, 12, 13]), ("8_13", [8, 9, 10, 11, 12, 13]), ("0_5", [0, 1, 2, 3, 4, 5])):
        cfg = load_config(root / f"configs/rq4/lora_qk_L{tag}_temp_head_yarn.yaml")
        assert cfg.lora.layers == layers and cfg.lora.lr == 3e-4 and cfg.train.lr == 3e-3
        assert cfg.pos["yarn"]["attention_factor"] == 1.2
