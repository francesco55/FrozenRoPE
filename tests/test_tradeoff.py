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
    assert to.plot(rows, "ruler@16384", tmp_path, gpu_hours=True).is_file()
    for xticks in to.XTICKS:
        path = to.plot(rows, "ruler@16384", tmp_path, xticks=xticks, label_params=True, filename=f"{xticks}.png")
        assert path == tmp_path / f"{xticks}.png" and path.is_file()
    assert to.plot(rows, "ruler@16384", tmp_path, labels={"b": "LoRA"}, filename="named.png").is_file()
    assert to.plot(rows, "ruler@16384", tmp_path, title="T", ylabel="Y", filename="titled.png").is_file()
    assert to.plot(rows, "ruler@16384", tmp_path, label_params=True, label_pct=False, filename="nopct.png").is_file()
    assert to.parse_args(["x", "--label-params", "--no-label-pct"]).label_pct is False
    with pytest.raises(ValueError, match="xticks"):
        to.plot(rows, "ruler@16384", tmp_path, xticks="linear")


def test_human_count_and_pct() -> None:
    assert [to.human_count(n) for n in (0, 64, 16_896, 1_048_576, 6_029_312, to.OLMO2_1B_PARAMS)] == \
        ["0", "64", "16.9K", "1.05M", "6.03M", "1.48B"]
    assert [to.human_pct(n / to.OLMO2_1B_PARAMS) for n in (0, 16_896, 1_048_576, to.OLMO2_1B_PARAMS)] == \
        ["0%", "0.0011%", "0.071%", "100%"]
    args = to.parse_args(["x", "--xticks", "values_pct", "--label-params", "--plot-name", "p.png"])
    assert (args.xticks, args.label_params, args.plot_name, args.total_params) == \
        ("values_pct", True, "p.png", to.OLMO2_1B_PARAMS)


def test_ruler_task_subsets(tmp_path: Path) -> None:
    rows = [{"sweep": "a", "missing": [], "ruler:niah_single_1@4096": 100.0, "ruler:niah_single_1@16384": 60.0,
             "ruler:niah_multikey_2@4096": 50.0, "ruler:niah_multikey_2@16384": 0.0},
            {"sweep": "b", "missing": [], "ruler:niah_single_1@4096": 90.0}]  # incomplete
    assert to.ruler_subset(rows, None, None) == "ruler@all"
    assert rows[0]["ruler@all"] == 52.5 and rows[1]["ruler@all"] is None
    name = to.ruler_subset(rows, ["niah_single_*"], ["16384"])
    assert name == "ruler[niah_single_1]@16384" and rows[0][name] == 60.0
    assert to.ruler_subset(rows, None, ["4096"]) == "ruler@4096"  # all tasks: same name as RULER's own column
    with pytest.raises(SystemExit):
        to.ruler_subset(rows, ["vt"], None)


def test_cli_task_flags(tmp_path: Path) -> None:
    sweep = _sweep(tmp_path, "xp_t", {"v": _summary(16_896, 0.3)}, "v", ruler16=40.0)
    results = tmp_path / "results" / "sweeps" / "xp_t" / "test_ruler_v.json"
    data = json.loads(results.read_text())
    data["scores"] = {"16384": {"niah_single_1": 80.0, "niah_multikey_3": 0.0}}
    results.write_text(json.dumps(data))
    out = tmp_path / "plots"
    to.main([str(sweep), "--tasks", "niah_single_1,niah_multikey_3", "--lengths", "16384", "--out", str(out)])
    assert "| 40.00 |" in (out / "tradeoff.md").read_text()
    row = json.loads((out / "tradeoff.json").read_text())[0]
    assert row["ruler:niah_single_1@16384"] == 80.0 and row["ruler@16384"] == 40.0


def test_frontier() -> None:
    assert to.frontier([(0, 24.0), (0, 0.0), (1e4, 43.0), (1e6, 60.0), (1e6, 57.0), (6e6, 63.0), (1e9, 58.0)]) == (
        [0, 1e4, 1e6, 6e6], [24.0, 43.0, 60.0, 63.0])


def test_parse_labels() -> None:
    assert to.parse_labels(["xp_fft_yarn=Full Fine Tuning", "a=b=c"]) == {"xp_fft_yarn": "Full Fine Tuning", "a": "b=c"}
    assert to.parse_args(["x", "--label", "a=A", "--label", "b=B"]).label == ["a=A", "b=B"]
    for bad in ("no_equals", "=name", "sweep="):
        with pytest.raises(SystemExit, match="SWEEP=NAME"):
            to.parse_labels([bad])


def test_segment_hits_box() -> None:
    from types import SimpleNamespace

    box = SimpleNamespace(x0=0.0, y0=0.0, x1=10.0, y1=10.0)
    assert to._segment_hits_box((-5, 5), (15, 5), box)  # crosses
    assert to._segment_hits_box((2, 2), (3, 3), box)  # inside
    assert not to._segment_hits_box((-5, -5), (-1, 20), box)  # passes left of it
    assert not to._segment_hits_box((11, 0), (20, 10), box)
    assert to._segment_hits_box((-5, 0), (5, 20), box)  # diagonal through a corner region
