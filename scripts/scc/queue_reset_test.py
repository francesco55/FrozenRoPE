"""Queue the test evals (PPL, passkey, RULER) of a trained run with some learned frequencies reset.

For each `<name>=<run dir>`, copies the run's positional parameters with the frequencies `a` of the
chosen layers put back to their initial values (tuned YaRN for AdaRoPE), saves that as a normal run dir
`outputs/sweeps/<name>/runs/<variant>`, and queues only the test stages on it. Nothing is trained and the
source run is not touched. Same reset as `--reset-pos-params a --reset-pos-layers ...` on
feature/head-attention-analysis. Eval settings come from the plan of `--template`.
Run on an SCC login node, from the checkout that should own the new sweeps:

    source scripts/scc/env.sh
    uv run python scripts/scc/queue_reset_test.py --template outputs/sweeps/d1214_pos_only_s1 \\
        d1216_reset_s1=outputs/sweeps/d1214_pos_only_s1/runs/rq4_pos_only_temp_head_yarn --dry-run
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

from queue_snapshot_test import add_queue_args, queue_test_stages

from posext.models.build import CONFIG_FILE, WEIGHTS_FILE, read_positional_config, share_with_group
from posext.models.positional import PosConfig, PositionalEncoding
from posext.pipeline import load_plan

# OLMo-2-1B (CLAUDE.md "Model facts"; load_model asserts them again when the run is evaluated).
OLMO2_1B = {"n_layers": 16, "n_heads": 16, "n_kv_heads": 16, "head_dim": 128, "hidden_size": 2048,
            "rope_base": 500_000.0, "native_len": 4096}


def reset_frequencies(run_dir: Path, layers: list[int]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """(tensors, metadata) of the run with `a` of `layers` at its initial values."""
    meta = read_positional_config(run_dir)
    pos = PosConfig.from_dict(meta["posext"])
    tensors = load_file(run_dir / WEIGHTS_FILE)
    init = PositionalEncoding(pos, **OLMO2_1B)
    init.reset_parameters()
    a0 = init.a.detach()
    if tensors["a"].shape != a0.shape or a0.shape[0] != OLMO2_1B["n_layers"]:
        raise SystemExit(f"{run_dir}: expected per-layer frequencies {tuple(a0.shape)}, got {tuple(tensors['a'].shape)}")
    tensors["a"][layers] = a0[layers]
    # Through PosConfig: runs saved before a config field existed (xpt3_*) get its default and load strictly.
    meta = {**meta, "posext": pos.to_dict(), "reset_pos": {"source": str(run_dir), "params": ["a"], "layers": layers}}
    meta.pop("validation", None)  # measured before the reset
    return tensors, meta


def reset_plan(name: str, source: Path, layers: list[int], template: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(plan, selection) of the test-only sweep for one reset run."""
    tag = f"{layers[0]}_{layers[-1]}"
    variant_name = f"{source.name}__reset_a_L{tag}"
    run_dir = f"outputs/sweeps/{name}/runs/{variant_name}"
    variant = {"index": 1, "name": variant_name, "overrides": {}, "run_dir": run_dir, "trainable": False,
               "model_args": ["--run", run_dir]}
    note = f"frequencies of layers {layers} reset to init in {source}; no training"
    plan = copy.deepcopy(template)
    plan.update(name=name, sweep_dir=f"outputs/sweeps/{name}", results_dir=f"results/sweeps/{name}",
                variants=[variant], jobs={}, note=note)
    plan["eval"]["ruler_val"] = False
    return plan, {"sweep": name, "metric": "none", "best": variant, "note": note}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", help="<new sweep name>=<trained run dir>")
    p.add_argument("--template", type=Path, required=True, help="sweep whose eval settings are used")
    p.add_argument("--layers", default="8-13", help="first-last, inclusive")
    add_queue_args(p)
    args = p.parse_args()
    first, last = (int(x) for x in args.layers.split("-"))
    layers = list(range(first, last + 1))
    template = load_plan(args.template)
    for item in args.runs:
        name, source = item.split("=", 1)
        plan, selection = reset_plan(name, Path(source), layers, template)
        tensors, meta = reset_frequencies(Path(source), layers)
        out = Path(selection["best"]["run_dir"])
        if not args.dry_run:
            if Path(plan["sweep_dir"]).exists():
                raise SystemExit(f"{plan['sweep_dir']} already exists: not queued again")
            out.mkdir(parents=True)
            save_file(tensors, out / WEIGHTS_FILE)
            (out / CONFIG_FILE).write_text(json.dumps(meta, indent=2))
            share_with_group(out / WEIGHTS_FILE)
        queue_test_stages(plan, selection, args)


if __name__ == "__main__":
    main()
