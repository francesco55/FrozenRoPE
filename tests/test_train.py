"""CPU tests for posext.train: in-training validation, snapshots, resume, and the RQ1 configs.

The real model, PG-19 and the OLMo-2 tokenizer are replaced by the tiny OLMo-2 from conftest,
random token chunks and a character-level tokenizer, so these run offline in seconds.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from posext import train as tr
from posext.config import ValConfig, config_from_dict, load_config
from posext.models.build import WEIGHTS_FILE, load_positional
from tests.conftest import TINY, make_posext

ROOT = Path(__file__).resolve().parents[1]
TRAINING_FREE = ("none", "pi", "yarn")


class CharTokenizer:
    """Character-level stand-in for the OLMo-2 tokenizer (ids < the tiny vocab)."""

    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [1 + ord(c) % (TINY["vocab_size"] - 1) for c in text]}

    @staticmethod
    def decode(ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(int(i)) for i in ids)


def fake_chunks(split: str, seq_len: int, *, max_sequences: int | None = None, seed: int = 0, **_: Any) -> torch.Tensor:
    """Deterministic random token chunks per (split, length, seed)."""
    g = torch.Generator().manual_seed(zlib.crc32(f"{split}/{seq_len}/{seed}".encode()))
    return torch.randint(0, TINY["vocab_size"], (max_sequences or 4, seq_len), generator=g)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> dict[str, torch.Tensor]:
    """Tiny model, fake PG-19 and tokenizer inside posext.train; returns the fixed backbone weights.

    Every loaded model shares one random backbone (as every real run shares OLMo-2's weights),
    so a fresh model + a snapshot reproduces the trained model exactly.
    """
    backbone = {k: v for k, v in make_posext({"mode": "none"}).state_dict().items() if not k.startswith("model.posext.")}

    def fake_load_model(name, *, pos, dtype, attn_implementation, device):
        return make_posext(pos, backbone).to(device)

    monkeypatch.setattr(tr, "load_model", fake_load_model)
    monkeypatch.setattr(tr, "load_pg19_chunks", fake_chunks)
    monkeypatch.setattr(tr.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: CharTokenizer()))
    return backbone


def make_cfg(out_dir: Path, *, steps: int = 5, val: dict[str, Any] | None = None, save_every: int = 2):
    """Tiny training config: 4 chunks of 32 tokens, learned per-head frequencies."""
    val = {
        "every": 2,
        "ppl_lengths": [32, 64],
        "ppl_max_sequences": 2,
        "passkey_lengths": [128],
        "passkey_depths": [0.0, 1.0],
        "passkey_n_per_cell": 1,
        "passkey_prompt": "v1",  # v2's task description alone is longer than 128 characters
        **(val or {}),
    }
    return config_from_dict({
        "name": "tiny",
        "dtype": "float32",
        "attn_implementation": "eager",
        "pos": {"mode": "learned_freq", "granularity": "head"},
        "data": {"regime": "long", "seq_len": 32, "target_len": 32, "max_sequences": 4},
        "train": {"steps": steps, "lr": 3e-2, "log_every": 1, "save_every": save_every, "logit_chunk_size": 64},
        "output_dir": str(out_dir),
        "wandb": {"enabled": False},
        "val": val,
    })


def history_steps(out_dir: Path) -> list[int]:
    return [r["step"] for r in tr.read_val_history(out_dir)]


def test_validation_rounds_history_and_snapshots(tmp_path: Path, offline: None) -> None:
    """Rounds at step 0 (at_start), every 2 steps, and the last step; each is logged and snapshotted."""
    out = tr.train(make_cfg(tmp_path / "run", val={"at_start": True}), device=torch.device("cpu"), no_wandb=True)
    assert history_steps(out) == [0, 2, 4, 5]
    record = tr.read_val_history(out)[-1]
    assert set(record) >= {"step", "seconds", "nll@32", "ppl@32", "nll@64", "ppl@64", "passkey", "passkey@128"}
    assert 0.0 <= record["passkey"] <= 1.0 and record["ppl@64"] > 1.0
    for step in (0, 2, 4, 5):
        snap = out / tr.SNAPSHOT_DIR / f"step_{step}"
        assert (snap / WEIGHTS_FILE).is_file()
        assert json.loads((snap / "positional_config.json").read_text())["validation"]["step"] == step
    # The last snapshot is the final model; the untrained one is the identity (a = 0).
    final = load_file(out / WEIGHTS_FILE)
    assert torch.equal(load_file(out / tr.SNAPSHOT_DIR / "step_5" / WEIGHTS_FILE)["a"], final["a"])
    assert not load_file(out / tr.SNAPSHOT_DIR / "step_0" / WEIGHTS_FILE)["a"].any()
    # A snapshot loads like a run dir (strict: config, keys and shapes), so eval `--run` works on it.
    fresh = make_posext({"mode": "learned_freq", "granularity": "head"})
    load_positional(fresh, out / tr.SNAPSHOT_DIR / "step_2")
    assert torch.equal(fresh.posext.a.detach(), load_file(out / tr.SNAPSHOT_DIR / "step_2" / WEIGHTS_FILE)["a"])
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["validation"]["rounds"] == 4 and summary["validation"]["last"]["step"] == 5
    assert summary["epochs"] == pytest.approx(5 / 4)
    assert json.loads((out / "positional_config.json").read_text())["validation"]["step"] == 5


def test_validation_does_not_change_training(tmp_path: Path, offline: None) -> None:
    """Same seed, with and without validation every step: identical trained parameters.

    Regression guard: the eval DataLoader draws from the global RNG, which would reshuffle the
    training data at the next epoch boundary (12 steps over 4 chunks cross two; checked to fail
    without torch.random.fork_rng in run_validation).
    """
    plain = tr.train(make_cfg(tmp_path / "plain", steps=12, val={"every": 0}), device=torch.device("cpu"), no_wandb=True)
    validated = tr.train(make_cfg(tmp_path / "val", steps=12, val={"every": 1}), device=torch.device("cpu"), no_wandb=True)
    assert not (plain / tr.VAL_HISTORY).exists() and not (plain / tr.SNAPSHOT_DIR).exists()
    assert history_steps(validated) == list(range(1, 13))
    a, b = load_file(plain / WEIGHTS_FILE)["a"], load_file(validated / WEIGHTS_FILE)["a"]
    assert a.any() and torch.equal(a, b)


def test_zero_steps_saves_initial_parameters(tmp_path: Path, offline: None) -> None:
    """train.steps=0 saves the positional parameters at init (DaRoPE-at-init baseline)."""
    cfg = make_cfg(tmp_path / "run", steps=0, val={"every": 0})
    cfg.pos = {"mode": "darope_temp", "init_from_yarn": True, "darope": {"eps": 1e-4}}
    out = tr.train(cfg, device=torch.device("cpu"), no_wandb=True)
    saved = load_file(str(Path(out) / WEIGHTS_FILE))
    init = {k.removeprefix("model.posext."): v for k, v in make_posext(cfg.pos).state_dict().items()
            if k.startswith("model.posext.")}
    assert saved.keys() == init.keys() and all(torch.equal(saved[k], init[k]) for k in init)


def test_run_validation_restores_mode(tmp_path: Path, offline: None) -> None:
    """The eval helpers call model.eval(); training must continue in train mode (and eval stays eval)."""
    cfg = make_cfg(tmp_path)
    data = tr.build_validation(cfg)
    assert data is not None and set(data.ppl_chunks) == {32, 64} and len(data.passkey_prompts) == 2
    model = make_posext(cfg.pos)
    for mode in (True, False):
        model.train(mode)
        tr.run_validation(model, data, cfg, step=1)
        assert model.training is mode
        assert all(m.training is mode for m in model.modules())


def test_resume_keeps_history_up_to_checkpoint(tmp_path: Path, offline: None) -> None:
    """Rounds after the checkpoint step (job killed before the next save) are dropped and redone."""
    out = tr.train(make_cfg(tmp_path / "run", steps=4), device=torch.device("cpu"), no_wandb=True)
    assert history_steps(out) == [2, 4]
    with (out / tr.VAL_HISTORY).open("a") as f:
        f.write(json.dumps({"step": 5, "seconds": 0.0}) + "\n")  # validated after the step-4 checkpoint
    tr.train(make_cfg(out, steps=6), device=torch.device("cpu"), no_wandb=True, resume=True)
    assert history_steps(out) == [2, 4, 6]
    # A fresh (non-resumed) run in the same directory starts a new history.
    tr.train(make_cfg(out, steps=2), device=torch.device("cpu"), no_wandb=True)
    assert history_steps(out) == [2]


def test_cost_summary_in_train_summary(tmp_path: Path, offline: None) -> None:
    """train_summary.json carries the cost block (handoff item 4); train_seconds adds up over a resume."""
    out = tr.train(make_cfg(tmp_path / "run", steps=4, val={"every": 0}), device=torch.device("cpu"), no_wandb=True)
    cost = json.loads((out / "train_summary.json").read_text())["cost"]
    assert cost["mode"] == "learned_freq" and cost["regime"] == "long"
    assert (cost["seq_len"], cost["target_len"], cost["batch_size"], cost["steps"]) == (32, 32, 1, 4)
    assert cost["tokens_per_step"] == 32 and cost["tokens_seen"] == 4 * 32
    assert cost["trainable_parameters"] > 0 and cost["resumed_from_step"] == 0
    assert cost["train_seconds"] > 0 and cost["gpu_hours"] == pytest.approx(cost["train_seconds"] / 3600, abs=1e-4)
    assert cost["steady_s_per_step"] > 0 and cost["steps_timed"] == 4 and cost["gpu_name"] is None
    first = torch.load(out / tr.CHECKPOINT_NAME)["train_seconds"]
    assert first == pytest.approx(cost["train_seconds"], abs=0.01)

    tr.train(make_cfg(out, steps=6, val={"every": 0}), device=torch.device("cpu"), no_wandb=True, resume=True)
    cost = json.loads((out / "train_summary.json").read_text())["cost"]
    assert cost["resumed_from_step"] == 4 and cost["tokens_seen"] == 6 * 32
    assert cost["train_seconds"] > first

    # A checkpoint from before cost logging: the total is unknown, not silently partial.
    state = torch.load(out / tr.CHECKPOINT_NAME)
    del state["train_seconds"]
    torch.save(state, out / tr.CHECKPOINT_NAME)
    tr.train(make_cfg(out, steps=7, val={"every": 0}), device=torch.device("cpu"), no_wandb=True, resume=True)
    cost = json.loads((out / "train_summary.json").read_text())["cost"]
    assert cost["train_seconds"] is None and cost["gpu_hours"] is None and cost["steady_s_per_step"] > 0


def test_cost_summary_skips_warmup_steps() -> None:
    cfg = config_from_dict({"name": "x", "pos": {"mode": "learned_freq", "granularity": "shared"}})
    times = [9.0] * tr.WARMUP_STEPS_UNTIMED + [1.0] * 20
    cost = tr.cost_summary(cfg, {"trainable": 64}, step_times=times, train_seconds=65.0, start_step=0, gpu_name="X")
    assert cost["steady_s_per_step"] == 1.0 and cost["steps_timed"] == 20
    short = tr.cost_summary(cfg, {}, step_times=[3.0, 1.0], train_seconds=None, start_step=0, gpu_name=None)
    assert short["steady_s_per_step"] == 2.0 and short["gpu_hours"] is None


def test_validation_off_by_default() -> None:
    cfg = config_from_dict({"name": "x", "pos": {"mode": "learned_freq", "granularity": "shared"}})
    assert not cfg.val.enabled and tr.build_validation(cfg) is None
    assert cfg.to_dict()["val"]["every"] == 0


def test_val_config_validation() -> None:
    with pytest.raises(ValueError, match="Unknown ValConfig keys"):
        config_from_dict({"name": "x", "val": {"evry": 10}})
    with pytest.raises(ValueError, match="val.every"):
        ValConfig(every=-1)
    with pytest.raises(ValueError, match="passkey_prompt"):
        ValConfig(passkey_prompt="v3")
    assert not ValConfig(every=10, ppl_lengths=[], passkey_n_per_cell=0).enabled
    # Round-trips through to_dict (stored with every run).
    cfg = config_from_dict({"name": "x", "val": {"every": 50, "passkey_depths": [0, 1]}})
    again = config_from_dict(cfg.to_dict())
    assert again.val == cfg.val and again.val.passkey_depths == [0.0, 1.0]


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "rq1").glob("*.yaml")), ids=lambda p: p.stem)
def test_rq1_learned_configs_one_epoch_with_validation(path: Path) -> None:
    """Learned RQ1 configs see each training chunk once and validate during training."""
    cfg = load_config(path)
    if cfg.pos.get("mode", "none") in TRAINING_FREE:
        return
    assert cfg.data.max_sequences == cfg.train.steps * cfg.train.batch_size
    assert cfg.val.enabled and cfg.val.ppl_lengths == [4096, 16384] and cfg.val.passkey_lengths == [16384]


class FakeWandb:
    """Records wb.log calls (stands in for a wandb run)."""

    def __init__(self) -> None:
        self.logged: list[tuple[int, dict[str, Any]]] = []
        self.summary: dict[str, Any] = {}

    def log(self, data: dict[str, Any], step: int) -> None:
        self.logged.append((step, dict(data)))

    def finish(self) -> None:
        pass


def test_validation_logged_to_wandb_and_log_file(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each round reaches W&B (val/* at the right step) and the log (`val step k/N`, as plot_training parses)."""
    wb = FakeWandb()
    monkeypatch.setattr(tr, "maybe_init_wandb", lambda cfg, disabled: wb)
    caplog.set_level("INFO", logger="posext.train")
    out = tr.train(make_cfg(tmp_path / "run", steps=4), device=torch.device("cpu"), no_wandb=False)
    val_logs = [(s, d) for s, d in wb.logged if any(k.startswith("val/") for k in d)]
    assert [s for s, _ in val_logs] == [2, 4]
    for (step, d), rec in zip(val_logs, tr.read_val_history(out)):
        assert "val/step" not in d and d["val/nll@64"] == rec["nll@64"] and d["val/passkey@128"] == rec["passkey@128"]
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("val step")]
    assert [ln.split()[2] for ln in lines] == ["2/4", "4/4"]
    # Same `key=value` text that test_plot_training.test_parse_validation_lines parses.
    for ln, rec in zip(lines, tr.read_val_history(out)):
        assert tr._format_val(rec) in ln


def test_snapshot_reevaluation_reproduces_round(tmp_path: Path, offline: dict[str, torch.Tensor]) -> None:
    """Loading snapshots/step_k into a fresh model and re-running validation gives the logged numbers.

    This is what makes later re-evaluation of intermediate steps valid: the snapshot holds the
    parameters that were validated, not later ones.
    """
    cfg = make_cfg(tmp_path / "run", steps=4)
    out = tr.train(cfg, device=torch.device("cpu"), no_wandb=True)
    snaps = {s: load_file(out / tr.SNAPSHOT_DIR / f"step_{s}" / WEIGHTS_FILE)["a"] for s in (2, 4)}
    assert not torch.equal(snaps[2], snaps[4])  # each round captured its own parameters
    data = tr.build_validation(cfg)
    for rec in tr.read_val_history(out):
        fresh = make_posext(cfg.pos, offline)
        load_positional(fresh, out / tr.SNAPSHOT_DIR / f"step_{rec['step']}")
        again = tr.run_validation(fresh, data, cfg, step=rec["step"])
        for key in ("nll@32", "nll@64", "passkey", "passkey@128"):
            assert again[key] == pytest.approx(rec[key], rel=1e-5), key


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "rq1").glob("learned_*.yaml")), ids=lambda p: p.stem)
def test_rq1_validation_settings(path: Path) -> None:
    """The documented round: every 100 steps, PPL on 8 sequences at 4k/16k, 30 passkey prompts at 16k."""
    val = load_config(path).val
    assert val.every == 100 and val.ppl_max_sequences == 8 and val.snapshots
    assert len(val.passkey_lengths) * len(val.passkey_depths) * val.passkey_n_per_cell == 30
    assert val.passkey_seed == 0  # validation prompts, never the test seed
