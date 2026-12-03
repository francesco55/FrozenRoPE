"""CPU tests for LongLoRA's trainable embedding + norms (lora.train_embed_norm) on the tiny OLMo-2."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from posext.config import config_from_dict
from posext.models.build import (
    freeze_backbone,
    is_embed_norm,
    is_lora,
    load_positional,
    save_positional,
)
from posext.rq4 import EMBED_NORM_WEIGHTS, LoraSettings, apply_lora, load_lora
from posext.train import build_optimizer, forward_loss
from tests.conftest import TINY, make_posext
from tests.test_train import offline  # noqa: F401 (pytest fixture)

peft = pytest.importorskip("peft")

POS = {"mode": "yarn", "yarn": {"factor": 4.0}}
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]


def settings(**kw) -> LoraSettings:
    return LoraSettings(**{"enabled": True, "r": 4, "alpha": 8, "target_modules": ATTN, "train_embed_norm": True, **kw})


def longlora_model(base: dict[str, torch.Tensor] | None = None, **kw):
    model = make_posext(POS, base)
    s = settings(**kw)
    apply_lora(model, s)
    freeze_backbone(model, train_lora=True, train_embed_norm=s.train_embed_norm)
    return model


def batch(n: int = 16) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.randint(0, TINY["vocab_size"], (1, n)),
        "labels": torch.randint(0, TINY["vocab_size"], (1, n)),
        "attention_mask": torch.ones(1, n, dtype=torch.long),
        "position_ids": torch.arange(n).unsqueeze(0),
    }


def test_embed_norm_names() -> None:
    names = [n for n, _ in make_posext(POS).named_parameters()]
    picked = {n for n in names if is_embed_norm(n)}
    layers = TINY["num_hidden_layers"]
    # embedding + final norm + 4 norms per layer (q_norm, k_norm, post-attention, post-feedforward)
    assert len(picked) == 2 + 4 * layers
    assert "model.embed_tokens.weight" in picked and "model.norm.weight" in picked
    assert not any("lm_head" in n or "proj" in n or "mlp" in n for n in picked)


def test_trainable_set() -> None:
    model = longlora_model()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {n for n, _ in model.named_parameters() if is_lora(n) or is_embed_norm(n)}
    assert any(is_lora(n) for n in trainable) and "model.embed_tokens.weight" in trainable


def test_off_by_default_is_plain_lora() -> None:
    model = longlora_model(train_embed_norm=False)
    assert not any(p.requires_grad for n, p in model.named_parameters() if is_embed_norm(n))


def test_embed_norm_in_lora_optimizer_group() -> None:
    model = longlora_model()
    cfg = config_from_dict({"name": "t", "pos": POS, "train": {"lr": 1e-2},
                            "lora": settings(lr=2e-5).__dict__})
    opt = build_optimizer(model, cfg)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == 2e-5
    in_group = {id(p) for p in opt.param_groups[0]["params"]}
    assert all(id(p) in in_group for n, p in model.named_parameters() if is_embed_norm(n))


def test_gradients_reach_embedding_norms_and_adapters() -> None:
    model = longlora_model().train()
    forward_loss(model, batch(), chunk_size=8).backward()
    for n, p in model.named_parameters():
        if p.requires_grad and "lora_A" not in n:  # lora_A has zero grad while lora_B is still 0
            assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_save_load_roundtrip(tmp_path: Path) -> None:
    """Base checkpoint + saved adapters + saved embed/norm rebuilds the trained model exactly."""
    base = {k: v.clone() for k, v in make_posext(POS).state_dict().items()}
    model = longlora_model(base)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    s = settings()
    save_positional(model, tmp_path, extra={"lora": s.__dict__})
    assert (tmp_path / EMBED_NORM_WEIGHTS).is_file()

    loaded = make_posext(POS, base)
    load_positional(loaded, tmp_path)
    load_lora(loaded, tmp_path)
    ids = torch.randint(0, TINY["vocab_size"], (1, 24))
    with torch.no_grad():
        torch.testing.assert_close(loaded.eval()(ids).logits, model.eval()(ids).logits, rtol=0, atol=0)


def test_missing_embed_norm_file_fails(tmp_path: Path) -> None:
    model = longlora_model()
    save_positional(model, tmp_path, extra={"lora": settings().__dict__})
    (tmp_path / EMBED_NORM_WEIGHTS).unlink()
    loaded = make_posext(POS)
    with pytest.raises(FileNotFoundError):
        load_lora(loaded, tmp_path)


def test_config_guards() -> None:
    with pytest.raises(ValueError, match="train_embed_norm"):
        config_from_dict({"name": "x", "lora": {"enabled": False, "train_embed_norm": True}})
    with pytest.raises(ValueError, match="train_embed_norm"):
        freeze_backbone(make_posext(POS), train_embed_norm=True)


# ---- mixed precision (train.mixed_precision): fp32 trainable weights, bf16 compute ----------


def adam_step_changes(mixed: bool, lr: float = 1e-5) -> float:
    """Fraction of embedding entries that move after one AdamW step on a bf16 LongLoRA model."""
    from posext.train import autocast_context, upcast_trainable

    torch.manual_seed(0)
    model = longlora_model().to(torch.bfloat16).train()
    cfg = config_from_dict({"name": "t", "pos": POS, "dtype": "bfloat16",
                            "train": {"mixed_precision": mixed}, "lora": settings(lr=lr).__dict__})
    if mixed:
        upcast_trainable(model)
    emb = model.model.embed_tokens.weight
    before = emb.detach().clone()
    opt = build_optimizer(model, cfg)
    with autocast_context(cfg, torch.device("cpu")):
        forward_loss(model, batch(), chunk_size=8).backward()
    opt.step()
    moved = emb.detach() != before
    rows = emb.grad.abs().sum(-1) > 0  # only looked-up rows get a gradient
    return float(moved[rows].float().mean())


def test_mixed_precision_keeps_small_updates() -> None:
    """lr 1e-5 (LongLoRA's): updates survive in fp32 master weights, mostly round away in bf16."""
    assert adam_step_changes(mixed=True) > 0.99
    assert adam_step_changes(mixed=False) < 0.2


def test_upcast_only_trainable() -> None:
    from posext.train import upcast_trainable

    model = longlora_model().to(torch.bfloat16)
    upcast_trainable(model)
    for n, p in model.named_parameters():
        assert p.dtype == (torch.float32 if p.requires_grad else torch.bfloat16), n


def test_mixed_precision_train_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline) -> None:  # noqa: F811
    """End to end on CPU: bf16 model, fp32 trainable weights, autocast; the reload matches."""
    from posext import train as tr
    from posext.models import build

    def load_in_dtype(name, *, pos, dtype, attn_implementation, device):
        return make_posext(pos, offline).to(device=device, dtype=dtype)

    monkeypatch.setattr(tr, "load_model", load_in_dtype)
    built = []
    original = tr.apply_lora
    monkeypatch.setattr(tr, "apply_lora", lambda m, s: built.append(m) or original(m, s))
    cfg = config_from_dict({
        "name": "tiny_longlora", "dtype": "bfloat16", "attn_implementation": "eager", "pos": POS,
        "data": {"regime": "long", "seq_len": 32, "target_len": 32, "max_sequences": 4},
        "train": {"steps": 3, "mixed_precision": True, "log_every": 1, "save_every": 3, "logit_chunk_size": 64},
        "lora": settings(lr=1e-3).__dict__, "output_dir": str(tmp_path), "wandb": {"enabled": False},
    })
    tr.train(cfg, device=torch.device("cpu"), no_wandb=True)
    model = built[0]
    assert {p.dtype for p in model.parameters() if p.requires_grad} == {torch.float32}
    assert model.model.layers[0].mlp.up_proj.weight.dtype == torch.bfloat16
    assert not torch.equal(model.model.embed_tokens.weight.detach().bfloat16(), offline["model.embed_tokens.weight"].bfloat16())

    monkeypatch.setattr(build, "load_model", lambda name, pos, **kw: make_posext(pos, offline).to(kw["dtype"]))
    from posext.models.build import load_trained

    loaded = load_trained(tmp_path, dtype=torch.bfloat16).eval()
    assert loaded.model.embed_tokens.weight.dtype == torch.bfloat16
    torch.testing.assert_close(loaded.model.embed_tokens.weight, model.model.embed_tokens.weight.detach().bfloat16())


def test_mixed_precision_rejects_fp16() -> None:
    with pytest.raises(ValueError, match="mixed_precision"):
        config_from_dict({"name": "x", "dtype": "float16", "train": {"mixed_precision": True}})


def test_longlora_config() -> None:
    """configs/rq4/longlora_yarn_tuned.yaml: LongLoRA settings, same data budget as the LoRA arms."""
    from posext.config import load_config

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/rq4/longlora_yarn_tuned.yaml")
    ref = load_config(root / "configs/rq4/lora_qk_yarn_tuned.yaml")
    assert cfg.lora.enabled and cfg.lora.train_embed_norm and cfg.lora.r == 8
    assert sorted(cfg.lora.target_modules) == sorted(ATTN)
    assert cfg.train.mixed_precision and cfg.train.s2_attn_group == cfg.data.seq_len // 4
    assert cfg.pos == ref.pos and cfg.data == ref.data
    assert (cfg.train.steps, cfg.train.batch_size) == (ref.train.steps, ref.train.batch_size)
    assert not cfg.val.snapshots
