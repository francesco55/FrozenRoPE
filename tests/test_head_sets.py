"""Tests for posext/eval/head_sets.py: head lists by rule and the temperature table (F8)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from posext.eval import head_sets as hs
from posext.models.build import save_positional
from tests.conftest import make_posext


def _write(path: Path, entries: dict[str, torch.Tensor]) -> Path:
    path.write_text(json.dumps({"summary": {k: {"all": {"needle": v.tolist()}} for k, v in entries.items()}}))
    return path


def test_top_heads_order_and_layer_filter():
    m = torch.zeros(4, 3)
    m[1, 2], m[3, 0], m[2, 1] = 0.9, 0.8, 0.5
    assert hs.top_heads(m, 2) == [(1, 2), (3, 0)]
    assert hs.top_heads(m, 1, layers=[2, 3]) == [(3, 0)]


def test_retrieval_heads_weight_files_equally(tmp_path: Path):
    a, b = torch.zeros(2, 2), torch.zeros(2, 2)
    a[0, 0] = 1.0                                 # file 1, task 1 only
    b[1, 1] = 0.8                                 # file 2 (one task)
    f1 = _write(tmp_path / "r.json", {"t1@4096": a, "t2@4096": torch.zeros(2, 2), "t1@16384": torch.ones(2, 2)})
    f2 = _write(tmp_path / "p.json", {"passkey@4096": b})
    # per-file task mean: file 1 -> 0.5 at (0,0); file 2 -> 0.8 at (1,1); 16k entries ignored
    assert hs.retrieval_heads([f1, f2], 4096, 1) == [(1, 1)]


def test_late_sets():
    ref = torch.zeros(4, 3)
    ref[2, 0], ref[2, 1], ref[0, 0] = 0.3, 0.2, 0.9
    assert hs.late_needle_heads(ref, [2, 3], 0.25) == [(2, 0)]
    broken = torch.zeros(4, 3)
    f1, f2 = torch.zeros(4, 3), torch.zeros(4, 3)
    f1[3, 1], f2[3, 1] = 0.9, 0.1               # only one fix restores (3, 1)
    f1[2, 2], f2[2, 2] = 0.4, 0.4               # both restore (2, 2)
    assert hs.late_gap_heads([f1, f2], broken, [2, 3], 1) == [(2, 2)]


def test_sets_cli_round_trip(tmp_path: Path):
    m = torch.rand(16, 16)
    f = _write(tmp_path / "x.json", {"passkey@4096": m, "passkey@16384": m})
    out = tmp_path / "sets.json"
    hs.main(["sets", "--retrieval", str(f), "--reference", str(f), "--fixed", str(f), "--broken", str(f),
             "--out", str(out)])
    sets = json.loads(out.read_text())["sets"]
    assert set(sets) == {"retrieval_top8", "late_needle", "late_gap5"} and len(sets["retrieval_top8"].split(",")) == 8
    assert hs.get_set(out, "late_needle") == sets["late_needle"]


def test_lambda_table_init_and_trained(tmp_path: Path, monkeypatch):
    """lambda = (1/tau) ln(1 + max(L, ref)/ref)^gamma, read through the model's own code."""
    model = make_posext({"mode": "learned_freq_temp", "granularity": "head"})
    pe = model.model.posext
    with torch.no_grad():
        pe.tau.fill_(2.0)
        pe.gamma.fill_(1.0)
        pe.a.fill_(0.1)
    save_positional(model, tmp_path)
    # the tiny model is not OLMo-2 size: build its encodings at the tiny size instead
    from posext.models.positional import PosConfig, PositionalEncoding

    def tiny(run_dir):
        cfg = PosConfig.from_dict(json.loads((Path(run_dir) / "positional_config.json").read_text())["posext"])
        kw = {"n_layers": pe.n_layers, "n_heads": pe.n_heads, "n_kv_heads": pe.n_heads, "head_dim": pe.head_dim,
              "hidden_size": pe.hidden_size, "rope_base": pe.rope_base, "native_len": pe.native_len}
        init, trained = PositionalEncoding(cfg, **kw), PositionalEncoding(cfg, **kw)
        init.reset_parameters()
        trained.load_state_dict(pe.state_dict(), strict=False)
        return trained, init

    monkeypatch.setattr(hs, "_positional", tiny)
    ref, L = pe.ref_len, 4 * pe.ref_len
    rows = hs.lambda_table({"r": tmp_path}, {"s": [(0, 0)]}, [ref, L])
    init, trained = rows
    assert init["params"] == "init" and abs(init[f"lambda@{L} all"] - 1.0) < 1e-6
    expect = torch.log1p(torch.tensor(L / ref)).item() / 2.0
    assert abs(trained[f"lambda@{L} all"] - expect) < 1e-5 and abs(trained[f"lambda@{L} s"] - expect) < 1e-5
    assert abs(trained["mean |a - a_init|"] - 0.1) < 1e-6
