"""posext.plot_positional: the start values it rebuilds must equal the model's own init."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from posext.models.build import load_model, save_positional
from posext.models.positional import rope_inv_freq
from posext.plot_positional import angle_change, band_stats, find_runs, load_run, start_angle

from .conftest import TINY

YARN = {"factor": 4.0, "beta_fast": 64.0, "beta_slow": 2.0, "attention_factor": 1.2}
CASES = {
    "temp-head-yarn": {
        "mode": "learned_freq_temp",
        "granularity": "head",
        "init_from_yarn": True,
        "yarn": YARN,
    },
    "freq-layer-yarn": {
        "mode": "learned_freq",
        "granularity": "layer",
        "init_from_yarn": True,
        "yarn": YARN,
    },
    "freq-shared": {"mode": "learned_freq", "granularity": "shared"},
    "temp-head-stock": {"mode": "learned_freq_temp", "granularity": "head"},
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("stock")
    Olmo2ForCausalLM(Olmo2Config(**TINY)).save_pretrained(path)
    return str(path)


def _save(checkpoint: str, pos: dict, out: Path, noise: float = 0.0) -> torch.nn.Module:
    model = load_model(checkpoint, pos, dtype=torch.float32, attn_implementation="eager")
    if noise:
        with torch.no_grad():
            model.posext.a.add_(noise)
    save_positional(model, out)
    return model


@pytest.mark.parametrize("name", list(CASES))
def test_untrained_run_has_zero_delta(checkpoint: str, tmp_path: Path, name: str) -> None:
    _save(checkpoint, CASES[name], tmp_path)
    run = load_run(tmp_path, base=TINY["rope_theta"])
    assert run is not None
    torch.testing.assert_close(run.delta, torch.zeros_like(run.delta), atol=1e-6, rtol=0)
    if run.tau is not None:
        torch.testing.assert_close(run.tau, torch.full_like(run.tau, run.tau0), atol=1e-6, rtol=0)
        expected = 1 / 1.2**2 if CASES[name].get("init_from_yarn") else 1.0
        assert run.tau0 == pytest.approx(expected)


def test_delta_is_the_change_from_init(checkpoint: str, tmp_path: Path) -> None:
    _save(checkpoint, CASES["temp-head-yarn"], tmp_path, noise=0.25)
    run = load_run(tmp_path, base=TINY["rope_theta"])
    torch.testing.assert_close(run.delta, torch.full_like(run.delta, 0.25), atol=1e-5, rtol=0)
    stats = band_stats(run)
    assert len(stats) == run.a.shape[-1]
    assert all(r["median"] == pytest.approx(0.25, abs=1e-5) for r in stats)


def test_modes_without_frequencies_are_skipped(checkpoint: str, tmp_path: Path) -> None:
    _save(checkpoint, {"mode": "yarn", "yarn": YARN}, tmp_path)
    assert load_run(tmp_path, base=TINY["rope_theta"]) is None


def test_find_runs_reads_sweeps_selection_and_snapshots(checkpoint: str, tmp_path: Path) -> None:
    sweep = tmp_path / "sw"
    for name in ("cfg__lr1", "cfg__lr2"):
        run_dir = sweep / "runs" / name
        _save(checkpoint, CASES["freq-shared"], run_dir)
        _save(checkpoint, CASES["freq-shared"], run_dir / "snapshots" / "step_100")
    (sweep / "selection.json").write_text(json.dumps({"best": {"name": "cfg__lr2"}}))

    runs = find_runs([sweep])
    assert [r.label for r in runs] == ["sw/lr1", "sw/lr2"]
    assert [r.selected for r in runs] == [False, True]
    assert [s.step for s in runs[1].snapshots] == [100]

    only = find_runs([sweep], selected_only=True)
    assert [r.label for r in only] == ["sw/lr2"]


def test_angle_change_matches_hand_computation(checkpoint: str, tmp_path: Path) -> None:
    _save(checkpoint, CASES["temp-head-yarn"], tmp_path, noise=0.25)
    base = TINY["rope_theta"]
    run = load_run(tmp_path, base=base)
    theta = rope_inv_freq(2 * run.a.shape[-1], base).double()
    start = 1000 * theta * run.a0.double().exp()
    torch.testing.assert_close(start_angle(run, 1000, base=base), start)
    # every head moved by the same delta_a = 0.25, so the angle grows by a factor e^0.25
    expected = (start * (math.exp(0.25) - 1)).expand_as(run.a)
    torch.testing.assert_close(angle_change(run, 1000, base=base), expected, rtol=1e-5, atol=1e-9)


def test_untrained_run_has_zero_angle_change(checkpoint: str, tmp_path: Path) -> None:
    _save(checkpoint, CASES["temp-head-yarn"], tmp_path)
    run = load_run(tmp_path, base=TINY["rope_theta"])
    assert float(angle_change(run, 16384, base=TINY["rope_theta"]).abs().max()) < 1e-3
