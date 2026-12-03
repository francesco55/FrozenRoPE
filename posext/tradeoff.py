"""Retrieval vs training cost, one row per arm (sweep): the table behind the experiment-plan figures.

    uv run python -m posext.tradeoff outputs/sweeps/xp_*                       # table + CSV/JSON
    uv run --with matplotlib python -m posext.tradeoff outputs/sweeps/xp_* --plot

For each sweep (an arm of Documentation/1202ExperimentPlan.md, or a training-free baseline) it
reads the selected variant (`selection.json`), its training cost (`train_summary.json`, `cost`
block) and its test results (`results/sweeps/<name>/test_{ppl,passkey,ruler}_<variant>.json`).

Axes (Documentation/handoff.md, decided 2026-12-02):
  - main figure: test retrieval vs trainable parameters (log scale; training-free = 0, drawn at
    the left edge);
  - scaling figure: test retrieval vs GPU-hours of the selected run's training. GPU-hours only
    compare within one GPU type: rows whose `gpu_name` differs from the most common one are
    flagged, and runs whose summary predates the cost block use the total job seconds
    (training + in-training validation; flagged `approx`).
Sweep cost (all variants, the price of the hyperparameter search) is reported next to it.

Writes to outputs/plots/<name>/ (gitignored; change with --out): tradeoff.md, tradeoff.csv,
tradeoff.json and, with --plot, tradeoff.png. Incomplete sweeps are listed with what is missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e6e5df"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def run_cost(run_dir: Path) -> dict[str, Any]:
    """Trainable parameters and GPU-hours of one run (zeros for training-free variants)."""
    summary = _read_json(Path(run_dir) / "train_summary.json")
    if summary is None:
        return {"trainable_parameters": 0, "gpu_hours": 0.0, "gpu_name": None, "tokens_seen": 0,
                "cost_source": "training-free"}
    cost = summary.get("cost") or {}
    counts = summary.get("parameter_counts") or {}
    hours, source = cost.get("gpu_hours"), "cost"
    if hours is None:  # summary from before cost logging (or resumed from such a checkpoint)
        hours, source = (summary.get("seconds") or 0.0) / 3600, "approx"
    return {
        "trainable_parameters": cost.get("trainable_parameters", counts.get("trainable")),
        "gpu_hours": hours,
        "gpu_name": cost.get("gpu_name", summary.get("gpu_name")),
        "tokens_seen": cost.get("tokens_seen"),
        "steady_s_per_step": cost.get("steady_s_per_step"),
        "cost_source": source,
    }


def sweep_row(sweep_dir: Path) -> dict[str, Any]:
    """One row: the selected variant's cost and test results (missing parts listed in `missing`)."""
    sweep_dir = Path(sweep_dir)
    plan = _read_json(sweep_dir / "plan.json")
    if plan is None:
        raise SystemExit(f"{sweep_dir}: no plan.json (not a pipeline sweep)")
    row: dict[str, Any] = {"sweep": plan["name"], "missing": []}
    sel = _read_json(sweep_dir / "selection.json")
    if sel is None:
        row["missing"].append("selection")
        return row
    best = sel["best"]
    row.update(variant=best["name"], selected_on=sel["metric"], val_ruler_select=best.get("ruler_select"))
    row.update(run_cost(Path(best["run_dir"])))
    row["sweep_gpu_hours"] = sum(run_cost(Path(v["run_dir"]))["gpu_hours"] for v in plan["variants"])
    row["n_variants"] = len(plan["variants"])

    results = Path(plan["results_dir"])
    ruler = _read_json(results / f"test_ruler_{best['name']}.json")
    if ruler is None or not ruler.get("complete"):
        row["missing"].append("test RULER" if ruler is None else "test RULER (incomplete)")
    if ruler is not None:
        row["ruler_avg"] = ruler.get("avg")
        for length, value in (ruler.get("avg_by_length") or {}).items():
            row[f"ruler@{length}"] = value
    passkey = _read_json(results / f"test_passkey_{best['name']}.json")
    if passkey is None:
        row["missing"].append("test passkey")
    else:
        for length, value in (passkey.get("by_length") or {}).items():
            row[f"passkey@{length}"] = value
    ppl = _read_json(results / f"test_ppl_{best['name']}.json")
    if ppl is None:
        row["missing"].append("test PPL")
    else:
        for length, stats in (ppl.get("lengths") or {}).items():
            row[f"ppl@{length}"] = stats.get("ppl")
    return row


def flag_gpu_mismatch(rows: list[dict[str, Any]]) -> str | None:
    """Mark trained rows not on the most common GPU type; returns that type."""
    names = Counter(r["gpu_name"] for r in rows if r.get("gpu_name"))
    if not names:
        return None
    main = names.most_common(1)[0][0]
    for r in rows:
        r["other_gpu"] = bool(r.get("gpu_name")) and r["gpu_name"] != main
    return main


def _fmt(value: Any, spec: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return format(value, spec)


def markdown(rows: list[dict[str, Any]], metric: str, gpu: str | None) -> str:
    """Compact table: one line per arm, best retrieval first."""
    title = (f"Test {metric} vs training cost (GPU-hours on {gpu or '-'}; * = other GPU type, "
             "~ = approximate, includes in-training validation)")
    lines = [title, "",
             f"| arm | variant | trainable params | GPU-h (selected) | GPU-h (sweep) | {metric} | RULER avg | missing |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in sorted(rows, key=lambda r: -(r.get(metric) if r.get(metric) is not None else -1)):
        hours = _fmt(r.get("gpu_hours"), ".2f")
        if r.get("cost_source") == "approx":
            hours = "~" + hours
        if r.get("other_gpu"):
            hours += "*"
        lines.append(
            f"| {r['sweep']} | {r.get('variant', '-')} | {_fmt(r.get('trainable_parameters'), ',')} | {hours} | "
            f"{_fmt(r.get('sweep_gpu_hours'), '.2f')} | {_fmt(r.get(metric), '.2f')} | "
            f"{_fmt(r.get('ruler_avg'), '.2f')} | {', '.join(r['missing']) or ''} |"
        )
    return "\n".join(lines) + "\n"


def plot(rows: list[dict[str, Any]], metric: str, out: Path) -> Path:
    """Two panels: metric vs trainable parameters (symlog), metric vs GPU-hours."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # matplotlib is not a project dependency
        raise SystemExit("plotting needs matplotlib: uv run --with matplotlib python -m posext.tradeoff ...") from exc
    pts = [r for r in rows if r.get(metric) is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, key, xlabel in ((axes[0], "trainable_parameters", "trainable parameters"),
                            (axes[1], "gpu_hours", "training GPU-hours (selected run)")):
        for i, r in enumerate(pts):
            x = r.get(key) or 0
            ax.scatter([x], [r[metric]], s=46, color=PALETTE[i % len(PALETTE)], zorder=3,
                       marker="D" if not r.get("trainable_parameters") else "o", edgecolors="white",
                       linewidths=0.8)
            ax.annotate(r["sweep"], (x, r[metric]), textcoords="offset points", xytext=(6, 4), fontsize=8,
                        color=INK)
        if key == "trainable_parameters":
            ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel(f"test {metric}", color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.suptitle("Retrieval vs training cost (diamonds: training-free)", color=INK, fontsize=11)
    path = out / "tradeoff.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep_dirs", nargs="+", type=Path, help="outputs/sweeps/<name> (globs are fine)")
    p.add_argument("--metric", default="ruler@16384",
                   help="column on the y axis, e.g. ruler@16384, ruler_avg, passkey@16384")
    p.add_argument("--name", default="tradeoff")
    p.add_argument("--out", type=Path, default=None, help="default outputs/plots/<name>")
    p.add_argument("--plot", action="store_true", help="also write tradeoff.png (needs matplotlib)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = [sweep_row(d) for d in args.sweep_dirs if (Path(d) / "plan.json").is_file()]
    if not rows:
        raise SystemExit("no sweep directories with a plan.json given")
    gpu = flag_gpu_mismatch(rows)
    out = args.out or Path("outputs/plots") / args.name
    out.mkdir(parents=True, exist_ok=True)
    table = markdown(rows, args.metric, gpu)
    (out / "tradeoff.md").write_text(table)
    (out / "tradeoff.json").write_text(json.dumps(rows, indent=2))
    keys = sorted({k for r in rows for k in r if k != "missing"}, key=lambda k: (k not in ("sweep", "variant"), k))
    with (out / "tradeoff.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["missing"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r.get(k) for k in keys}, "missing": "; ".join(r["missing"])})
    print(table)
    if args.plot:
        print(f"plot: {plot(rows, args.metric, out)}")
    print(f"written: {out}/tradeoff.{{md,csv,json}}")


if __name__ == "__main__":
    main()
