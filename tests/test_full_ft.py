"""CPU tests for RQ4 full fine-tuning (train.backbone=full) on the tiny OLMo-2.

Checks that `full` really trains the backbone, that `frozen` is unchanged, that a full run
saves and reloads (load_trained, the path every eval script uses) to the same model, and the
config guards. Uses the offline fixture from test_train (tiny model, fake PG-19 and tokenizer).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from posext import train as tr
from posext.config import config_from_dict
from posext.models import build
from posext.models.build import BACKBONE_FILE, is_positional, load_trained
from posext.pipeline import expand_variants
from tests.conftest import make_posext
from tests.test_train import offline  # noqa: F401 (pytest fixture)

ROOT = Path(__file__).resolve().parents[1]


def full_cfg(out_dir: Path, *, pos: dict[str, Any] | None = None, steps: int = 3, **train: Any):
    """Tiny full-fine-tuning config: 4 chunks of 32 tokens, no in-training validation."""
    return config_from_dict({
        "name": "tiny_full",
        "dtype": train.pop("dtype", "float32"),
        "attn_implementation": "eager",
        "pos": pos or {"mode": "learned_freq", "granularity": "head"},
        "data": {"regime": "long", "seq_len": 32, "target_len": 32, "max_sequences": 4},
        "train": {"steps": steps, "lr": 3e-2, "backbone": "full", "backbone_lr": 1e-3,
                  "log_every": 1, "save_every": steps, "logit_chunk_size": 64, **train},
        "output_dir": str(out_dir),
        "wandb": {"enabled": False},
    })


def backbone_of(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone().float() for n, p in model.named_parameters() if not is_positional(n)}


@pytest.fixture
def capture_model(monkeypatch: pytest.MonkeyPatch, offline: dict[str, torch.Tensor]):  # noqa: F811
    """Keep a handle on the model train() builds."""
    built: list[torch.nn.Module] = []
    fake = tr.load_model

    def load(*args, **kwargs):
        built.append(fake(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(tr, "load_model", load)
    return built


def test_full_trains_every_backbone_weight(tmp_path: Path, capture_model, offline) -> None:  # noqa: F811
    tr.train(full_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    model = capture_model[0]
    assert all(p.requires_grad for p in model.parameters())
    after = backbone_of(model)
    changed = [n for n, v in after.items() if not torch.equal(v, offline[n].float())]
    assert set(changed) == set(after), f"unchanged: {sorted(set(after) - set(changed))[:5]}"


def test_frozen_default_leaves_backbone_unchanged(tmp_path: Path, capture_model, offline) -> None:  # noqa: F811
    cfg = full_cfg(tmp_path, backbone="frozen")
    assert config_from_dict({"name": "x"}).train.backbone == "frozen"  # the default
    tr.train(cfg, device=torch.device("cpu"), no_wandb=True)
    model = capture_model[0]
    for n, v in backbone_of(model).items():
        assert torch.equal(v, offline[n].float()), n
    assert not (tmp_path / BACKBONE_FILE).exists()


def test_full_run_reloads_identically(tmp_path: Path, capture_model, monkeypatch, offline) -> None:  # noqa: F811
    """load_trained (used by ppl / passkey / ruler / export via --run) rebuilds the trained model."""
    tr.train(full_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    trained = capture_model[0].eval()
    assert (tmp_path / BACKBONE_FILE).is_file()
    monkeypatch.setattr(build, "load_model", lambda name, pos, **kw: make_posext(pos, offline))
    loaded = load_trained(tmp_path, dtype=torch.float32).eval()
    ids = torch.randint(0, 200, (1, 48))
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids).logits, trained(ids).logits, rtol=0, atol=0)


def test_full_meta_without_weights_fails_loudly(tmp_path: Path, capture_model, monkeypatch, offline) -> None:  # noqa: F811
    tr.train(full_cfg(tmp_path), device=torch.device("cpu"), no_wandb=True)
    (tmp_path / BACKBONE_FILE).unlink()
    monkeypatch.setattr(build, "load_model", lambda name, pos, **kw: make_posext(pos, offline))
    with pytest.raises(FileNotFoundError):
        load_trained(tmp_path, dtype=torch.float32)


def test_full_with_fixed_yarn_positions(tmp_path: Path, capture_model, offline) -> None:  # noqa: F811
    """Variant A: training-free pos mode (no positional params), only the backbone trains."""
    pos = {"mode": "yarn", "yarn": {"factor": 4.0, "beta_fast": 64.0, "beta_slow": 2.0, "attention_factor": 1.2}}
    tr.train(full_cfg(tmp_path, pos=pos), device=torch.device("cpu"), no_wandb=True)
    model = capture_model[0]
    assert not list(model.model.posext.parameters())
    assert any(not torch.equal(v, offline[n].float()) for n, v in backbone_of(model).items())


def test_bf16_full_keeps_fp32_master_weights(tmp_path: Path, capture_model) -> None:
    """dtype=bfloat16 under backbone=full means bf16 compute (autocast), float32 weights."""
    tr.train(full_cfg(tmp_path, dtype="bfloat16"), device=torch.device("cpu"), no_wandb=True)
    model = capture_model[0]
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_optimizer_groups_and_warmup(tmp_path: Path, offline) -> None:  # noqa: F811
    cfg = full_cfg(tmp_path, warmup_steps=4, backbone_weight_decay=0.1)
    model = make_posext(cfg.pos, offline)
    build.set_trainable(model, "full")
    opt = tr.build_optimizer(model, cfg)
    assert [g["lr"] for g in opt.param_groups] == [3e-2, 1e-3]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.0, 0.1]
    sched = tr.build_scheduler(opt, cfg)
    lrs = []
    for _ in range(6):
        lrs.append(opt.param_groups[1]["lr"])
        opt.step()
        sched.step()
    assert lrs == pytest.approx([2.5e-4, 5e-4, 7.5e-4, 1e-3, 1e-3, 1e-3])


def test_frozen_optimizer_unchanged(offline) -> None:  # noqa: F811
    """Frozen runs: one group, positional params only, lr = train.lr, no warmup (as before RQ4)."""
    cfg = config_from_dict({"name": "x", "pos": {"mode": "learned_freq", "granularity": "head"}})
    model = make_posext(cfg.pos, offline)
    build.set_trainable(model, "frozen")
    opt = tr.build_optimizer(model, cfg)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == cfg.train.lr
    assert tr.build_scheduler(opt, cfg).get_last_lr() == [cfg.train.lr]


def test_resume_restores_backbone(tmp_path: Path, capture_model) -> None:
    tr.train(full_cfg(tmp_path, steps=2), device=torch.device("cpu"), no_wandb=True)
    saved = backbone_of(capture_model[0])
    cfg = full_cfg(tmp_path, steps=2)
    tr.train(cfg, device=torch.device("cpu"), no_wandb=True, resume=True)  # already at step 2: no steps
    for n, v in backbone_of(capture_model[1]).items():
        assert torch.equal(v, saved[n]), n


def test_config_guards() -> None:
    with pytest.raises(ValueError, match="backbone"):
        config_from_dict({"name": "x", "train": {"backbone": "lora"}})
    with pytest.raises(ValueError, match="snapshots"):
        config_from_dict({"name": "x", "train": {"backbone": "full"}, "val": {"every": 10}})
    config_from_dict({"name": "x", "train": {"backbone": "full"}, "val": {"every": 10, "snapshots": False}})


def test_pipeline_trains_full_with_training_free_pos(tmp_path: Path) -> None:
    """A yarn-mode config with backbone=full is a training run, not an eval-only baseline."""
    base = {"name": "a", "pos": {"mode": "yarn"}, "train": {"backbone": "full", "steps": 5}}
    (variant,), _ = expand_variants(base, [], tmp_path)
    assert variant.trainable and variant.model_args == ["--run", variant.run_dir]


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "rq4").glob("full_ft*.yaml")), ids=lambda p: p.name)
def test_rq4_configs_match_rq1_data(path: Path) -> None:
    """RQ4 configs: full backbone, same data budget as the one-epoch RQ1 configs, no snapshots."""
    from posext.config import load_config

    cfg, rq1 = load_config(path), load_config(ROOT / "configs" / "rq1" / "learned_freq_temp_head.yaml")
    assert cfg.train.backbone == "full" and not cfg.val.snapshots
    for key in ("regime", "split", "seq_len", "target_len", "max_sequences", "max_chunks_per_book"):
        assert getattr(cfg.data, key) == getattr(rq1.data, key), key
    assert (cfg.train.steps, cfg.train.batch_size) == (rq1.train.steps, rq1.train.batch_size)


def test_summary_times_training_steps_only(tmp_path: Path, capture_model, monkeypatch) -> None:
    """seconds_per_step counts optimizer steps only, not validation or checkpoint saving."""
    slow_save = tr.save_train_checkpoint

    def save(*args, **kwargs):
        import time as _t

        _t.sleep(0.5)
        return slow_save(*args, **kwargs)

    monkeypatch.setattr(tr, "save_train_checkpoint", save)
    tr.train(full_cfg(tmp_path, steps=2, save_every=1), device=torch.device("cpu"), no_wandb=True)
    import json

    summary = json.loads((tmp_path / "train_summary.json").read_text())
    assert 0 < summary["train_seconds"] < summary["seconds"] - 0.9
    assert summary["seconds_per_step"] == pytest.approx(summary["train_seconds"] / 2)
