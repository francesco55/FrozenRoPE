"""CPU tests for posext.tradeoff (retrieval vs training cost, one row per sweep)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from posext import tradeoff as to


def _sweep(root: Path, name: str, variants: dict[str, dict | None], best: str, *,
           ruler16: float | None = None, complete: bool = True) -> Path:
    """A finished (or partly finished) sweep as the pipeline lays it out. variants: name -> train summary."""
    sweep_dir = root / "outputs" / "sweeps" / name
    results = root / "results" / "sweeps" / name
    plan_variants = []
    for i, (vname, summary) in enumerate(variants.items(), start=1):
        run_dir = sweep_dir / "runs" / vname
        run_dir.mkdir(parents=True)
        if summary is not None:
            (run_dir / "train_summary.json").write_text(json.dumps(summary))
        plan_variants.append({"index": i, "name": vname, "run_dir": str(run_dir)})
    (sweep_dir / "plan.json").write_text(json.dumps({"name": name, "results_dir": str(results),
                                                    "variants": plan_variants}))
    (sweep_dir / "selection.json").write_text(json.dumps({
        "metric": "ruler",
        "best": {"name": best, "run_dir": str(sweep_dir / "runs" / best), "ruler_select": 40.0}}))
    results.mkdir(parents=True)
    if ruler16 is not None:
        (results / f"test_ruler_{best}.json").write_text(json.dumps(
            {"avg": ruler16 + 10, "avg_by_length": {"4096": ruler16 + 20, "16384": ruler16}, "complete": complete}))
    (results / f"test_passkey_{best}.json").write_text(json.dumps({"by_length": {"16384": 0.5}}))
    return sweep_dir


def _summary(params: int, hours: float | None, gpu: str = "NVIDIA L40S", seconds: float = 7200.0) -> dict:
    cost = {"trainable_parameters": params, "gpu_hours": hours, "gpu_name": gpu, "tokens_seen": 500 * 16384}
    return {"seconds": seconds, "gpu_name": gpu, "parameter_counts": {"trainable": params}, "cost": cost}


def test_rows_costs_and_flags(tmp_path: Path) -> None:
    lora = _sweep(tmp_path, "xp_lora", {"lora_a": _summary(1_000_000, 1.5), "lora_b": _summary(1_000_000, 2.0)},
                  "lora_b", ruler16=45.0)
    base = _sweep(tmp_path, "xp_base", {"rq1_none": None}, "rq1_none", ruler16=10.0)
    old = _sweep(tmp_path, "xp_old", {"o": {"seconds": 3600.0, "gpu_name": "NVIDIA A100",
                                            "parameter_counts": {"trainable": 17_000}}}, "o",
                 ruler16=30.0, complete=False)
    rows = [to.sweep_row(d) for d in (lora, base, old)]
    r_lora, r_base, r_old = rows
    assert r_lora["variant"] == "lora_b" and r_lora["gpu_hours"] == 2.0 and r_lora["sweep_gpu_hours"] == 3.5
    assert r_lora["trainable_parameters"] == 1_000_000 and r_lora["ruler@16384"] == 45.0
    assert r_lora["missing"] == ["test PPL"] and r_lora["passkey@16384"] == 0.5
    assert r_base["trainable_parameters"] == 0 and r_base["gpu_hours"] == 0.0
    assert r_base["cost_source"] == "training-free"
    # Summary from before cost logging: job seconds, marked approximate; partial RULER is flagged.
    assert r_old["gpu_hours"] == 1.0 and r_old["cost_source"] == "approx"
    assert "test RULER (incomplete)" in r_old["missing"]

    assert to.flag_gpu_mismatch(rows) == "NVIDIA L40S"
    assert r_old["other_gpu"] and not r_lora["other_gpu"] and not r_base["other_gpu"]
    table = to.markdown(rows, "ruler@16384", "NVIDIA L40S")
    lines = [ln for ln in table.splitlines() if ln.startswith("| xp_")]
    assert [ln.split("|")[1].strip() for ln in lines] == ["xp_lora", "xp_old", "xp_base"]  # best first
    assert "~1.00*" in lines[1] and "1,000,000" in lines[0]


def test_unselected_sweep_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    done = _sweep(tmp_path, "xp_a", {"a": _summary(64, 0.5)}, "a", ruler16=20.0)
    pending = tmp_path / "outputs" / "sweeps" / "xp_b"
    pending.mkdir(parents=True)
    (pending / "plan.json").write_text(json.dumps({"name": "xp_b", "results_dir": "r", "variants": []}))
    assert to.sweep_row(pending)["missing"] == ["selection"]
    out = tmp_path / "plots"
    to.main([str(done), str(pending), "--out", str(out)])
    assert "xp_a" in capsys.readouterr().out
    rows = list(csv.DictReader((out / "tradeoff.csv").open()))
    assert [r["sweep"] for r in rows] == ["xp_a", "xp_b"] and rows[1]["missing"] == "selection"
    assert json.loads((out / "tradeoff.json").read_text())[0]["ruler@16384"] == 20.0


def test_plot_writes_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    rows = [{"sweep": "a", "trainable_parameters": 0, "gpu_hours": 0.0, "ruler@16384": 10.0, "missing": []},
            {"sweep": "b", "trainable_parameters": 10**6, "gpu_hours": 2.0, "ruler@16384": 40.0, "missing": []}]
    assert to.plot(rows, "ruler@16384", tmp_path).is_file()
