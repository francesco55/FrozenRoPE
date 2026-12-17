"""scripts/scc/queue_reset_test.py: the reset copy of a run changes only the chosen layers' frequencies."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from posext.models.positional import PosConfig, PositionalEncoding

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/scc/queue_reset_test.py"
spec = importlib.util.spec_from_file_location("queue_reset_test", SCRIPT)
qr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qr)


def test_reset_frequencies(tmp_path):
    pos = PosConfig.from_dict({
        "mode": "learned_freq_temp", "granularity": "head", "init_from_yarn": True,
        "yarn": {"factor": 4.0, "beta_fast": 64.0, "beta_slow": 2.0, "attention_factor": 1.2},
    })
    init = PositionalEncoding(pos, **qr.OLMO2_1B)
    init.reset_parameters()
    start = {k: v.detach().clone() for k, v in init.named_parameters()}
    trained = {k: v + 0.1 for k, v in start.items()}
    save_file(trained, tmp_path / qr.WEIGHTS_FILE)
    saved = pos.to_dict()
    del saved["darope"]["length"]  # as in runs saved before the field existed (xpt3_*)
    (tmp_path / qr.CONFIG_FILE).write_text(json.dumps({"format_version": 1, "posext": saved, "validation": {}}))

    layers = list(range(8, 14))
    out, meta = qr.reset_frequencies(tmp_path, layers)
    others = [i for i in range(16) if i not in layers]
    assert torch.equal(out["a"][layers], start["a"][layers])
    assert torch.equal(out["a"][others], trained["a"][others])
    assert torch.equal(out["tau"], trained["tau"]) and torch.equal(out["gamma"], trained["gamma"])
    assert meta["posext"] == pos.to_dict() and "validation" not in meta
    assert meta["reset_pos"]["layers"] == layers
