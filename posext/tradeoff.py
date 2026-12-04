"""Retrieval vs training cost, one row per arm (sweep): the table behind the experiment-plan figures.

    uv run python -m posext.tradeoff outputs/sweeps/xp_*                       # table + CSV/JSON
    uv run --with matplotlib python -m posext.tradeoff outputs/sweeps/xp_* --plot

Y axis (`--metric`, test results of the selected variant): `ruler@16384` (default), `ruler_avg`,
`passkey@16384`, one task `ruler:niah_multikey_2@16384`, or an average over a task/length subset:
`--tasks 'niah_single_*' --lengths 16384` (names or globs; either flag alone means all of the other).
The plot has trainable parameters on x; `--gpu-hours` adds the GPU-hours panel.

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
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948",
           "#8c564b", "#17a2b8", "#7f7f7f", "#b5bd00"]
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
        for length, tasks in (ruler.get("scores") or {}).items():
            for task, value in tasks.items():
                row[f"ruler:{task}@{length}"] = value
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


def ruler_subset(rows: list[dict[str, Any]], tasks: list[str] | None, lengths: list[str] | None) -> str:
    """Add a column with the mean test RULER score over the chosen tasks x lengths; returns its name.

    `tasks` are names or globs (`niah_single_*`), `lengths` e.g. ["16384"]; None means all. The mean is
    unweighted over task-length cells, as RULER's own average (all tasks, all lengths = `ruler_avg`).
    A row missing any chosen cell gets None.
    """
    cells = sorted({k for r in rows for k in r if k.startswith("ruler:")})
    chosen = [c for c in cells
              if (tasks is None or any(fnmatch(c[len("ruler:"):].rsplit("@", 1)[0], t) for t in tasks))
              and (lengths is None or c.rsplit("@", 1)[1] in lengths)]
    if not chosen:
        raise SystemExit(f"no RULER task/length matches --tasks {tasks} --lengths {lengths}; have: {cells}")
    task_names = sorted({c[len("ruler:"):].rsplit("@", 1)[0] for c in chosen})
    all_tasks = sorted({c[len("ruler:"):].rsplit("@", 1)[0] for c in cells})
    name = "ruler"
    if task_names != all_tasks:
        name += "[" + ",".join(task_names) + "]"
    name += "@" + ("+".join(sorted({c.rsplit("@", 1)[1] for c in chosen}, key=int)) if lengths else "all")
    for r in rows:
        values = [r.get(c) for c in chosen]
        r[name] = None if any(v is None for v in values) else sum(values) / len(values)
    return name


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


def plot(rows: list[dict[str, Any]], metric: str, out: Path, gpu_hours: bool = False) -> Path:
    """Metric vs trainable parameters (symlog); with `gpu_hours`, a second panel vs GPU-hours."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # matplotlib is not a project dependency
        raise SystemExit("plotting needs matplotlib: uv run --with matplotlib python -m posext.tradeoff ...") from exc
    pts = [r for r in rows if r.get(metric) is not None]
    colors = {r["sweep"]: PALETTE[i % len(PALETTE)] for i, r in enumerate(sorted(pts, key=lambda r: r["sweep"]))}
    panels = [("trainable_parameters", "trainable parameters")]
    if gpu_hours:
        panels.append(("gpu_hours", "training GPU-hours (selected run)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.6), constrained_layout=True,
                             squeeze=False)
    for ax, (key, xlabel) in zip(axes[0], panels, strict=True):
        xy = [(r.get(key) or 0, r[metric], r) for r in pts]
        if key == "trainable_parameters":
            ax.set_xscale("symlog", linthresh=10)
            fx, fy = frontier([(x, y) for x, y, _ in xy])
            ax.plot(fx, fy, color=MUTED, linewidth=1.2, linestyle="--", zorder=2, label="best so far")
            ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=MUTED)
        for x, y, r in xy:
            ax.scatter([x], [y], s=46, color=colors[r["sweep"]], zorder=3,
                       marker="D" if not r.get("trainable_parameters") else "o", edgecolors="white",
                       linewidths=0.8)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel(f"test {metric}", color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
        _label_points(ax, fig, xy)
    title = "Retrieval vs training cost" if gpu_hours else "Retrieval vs trainable parameters"
    fig.suptitle(f"{title} (diamonds: training-free)", color=INK, fontsize=11)
    path = out / "tradeoff.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def frontier(points: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """Best y reached with at most x (upper envelope, by increasing x)."""
    xs, ys, best = [], [], -math.inf
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            xs.append(x)
            ys.append(y)
            best = y
    return xs, ys


def _label_points(ax: Any, fig: Any, xy: list[tuple[float, float, dict[str, Any]]]) -> None:
    """Name each point; points at the same spot share one label, colliding labels are pushed down."""
    groups: dict[tuple[float, float], list[str]] = {}
    for x, y, r in xy:
        groups.setdefault((x, y), []).append(r["sweep"])
    fig.canvas.draw()
    to_px = ax.transData.transform
    placed: list[tuple[float, float]] = []  # label anchors in pixels
    step, width = 12.0, 150.0
    for (x, y), names in sorted(groups.items(), key=lambda g: -g[0][1]):
        px, py = to_px((x, y))
        ty = py + 5
        while any(abs(px - qx) < width and abs(ty - qy) < step for qx, qy in placed):
            ty -= step
        placed.append((px, ty))
        moved = ty < py - 1
        ax.annotate(" / ".join(sorted(names)), (x, y), xytext=(6, (ty - py) * 72 / fig.dpi),
                    textcoords="offset points", fontsize=8, color=INK, va="center",
                    arrowprops={"arrowstyle": "-", "color": GRID, "linewidth": 0.8} if moved else None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep_dirs", nargs="+", type=Path, help="outputs/sweeps/<name> (globs are fine)")
    p.add_argument("--metric", default="ruler@16384",
                   help="column on the y axis, e.g. ruler@16384, ruler_avg, passkey@16384, "
                        "ruler:niah_single_1@16384 (ignored with --tasks/--lengths)")
    p.add_argument("--tasks", default=None,
                   help="comma-separated RULER tasks or globs to average, e.g. 'niah_single_*' (default all)")
    p.add_argument("--lengths", default=None,
                   help="comma-separated lengths to average, e.g. 16384 or 8192,16384 (default all)")
    p.add_argument("--name", default="tradeoff")
    p.add_argument("--out", type=Path, default=None, help="default outputs/plots/<name>")
    p.add_argument("--plot", action="store_true", help="also write tradeoff.png (needs matplotlib)")
    p.add_argument("--gpu-hours", action="store_true", help="add a second panel: metric vs GPU-hours")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = [sweep_row(d) for d in args.sweep_dirs if (Path(d) / "plan.json").is_file()]
    if not rows:
        raise SystemExit("no sweep directories with a plan.json given")
    gpu = flag_gpu_mismatch(rows)
    if args.tasks or args.lengths:
        args.metric = ruler_subset(rows, args.tasks.split(",") if args.tasks else None,
                                   args.lengths.split(",") if args.lengths else None)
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
        print(f"plot: {plot(rows, args.metric, out, gpu_hours=args.gpu_hours)}")
    print(f"written: {out}/tradeoff.{{md,csv,json}}")


if __name__ == "__main__":
    main()
