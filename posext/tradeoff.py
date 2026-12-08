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
import itertools
import json
import math
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948",
           "#8c564b", "#17a2b8", "#7f7f7f", "#b5bd00"]
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e6e5df"
OLMO2_1B_PARAMS = 1_484_916_736  # every parameter of allenai/OLMo-2-0425-1B (= the full fine-tuning count)
XTICKS = ("decades", "values", "values_pct")


def human_count(n: float) -> str:
    """16896 -> '16.9K', 1048576 -> '1.05M', 1484916736 -> '1.48B' (3 significant digits)."""
    if n == 0:
        return "0"
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{n / div:.3g}{suffix}"
    return f"{n:g}"


def human_pct(frac: float) -> str:
    """Share of the model as a percentage with 2 significant digits: 0.0011%, 0.071%, 100%."""
    if frac == 0:
        return "0%"
    return f"{frac * 100:.2g}%" if frac < 0.995 else "100%"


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


def plot(rows: list[dict[str, Any]], metric: str, out: Path, gpu_hours: bool = False, xticks: str = "decades",
         label_params: bool = False, total_params: int = OLMO2_1B_PARAMS, filename: str = "tradeoff.png",
         label_pct: bool = True,
         labels: dict[str, str] | None = None, title: str | None = None, ylabel: str | None = None,
         frontier_label: str = "Pareto frontier") -> Path:
    """Metric vs trainable parameters (symlog); with `gpu_hours`, a second panel vs GPU-hours.

    `xticks` (parameter axis): `decades` (powers of ten), `values` (one tick per plotted count, e.g.
    16.9K / 1.05M / 1.48B, decades kept as faint gridlines) or `values_pct` (as `values`, plus a top
    axis with each count as a share of `total_params`). `label_params` appends the count and (unless
    `label_pct` is false) the share to
    each point's name. `labels` maps sweep names to the names drawn (unlisted sweeps keep theirs).
    `title` / `ylabel` replace the defaults; with a custom title the diamond key moves to the legend.
    The dashed line joins the models with the best metric among all with at most as many trainable
    parameters (Pareto frontier); labels are placed off it, off the points and off each other."""
    if xticks not in XTICKS:
        raise ValueError(f"xticks must be one of {XTICKS}, got {xticks!r}")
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
        line: tuple[list[float], list[float]] | None = None
        if key == "trainable_parameters":
            ax.set_xscale("symlog", linthresh=10)
            line = frontier([(x, y) for x, y, _ in xy])
            ax.plot(*line, color=MUTED, linewidth=1.2, linestyle="--", zorder=2, label=frontier_label)
            if title and any(not r.get("trainable_parameters") for r in pts):
                ax.scatter([], [], s=30, marker="D", color=MUTED, edgecolors="white", label="training-free")
            ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=MUTED)
        for x, y, r in xy:
            ax.scatter([x], [y], s=46, color=colors[r["sweep"]], zorder=3,
                       marker="D" if not r.get("trainable_parameters") else "o", edgecolors="white",
                       linewidths=0.8)
        ax.margins(y=0.1)  # headroom for labels of the top points
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel(ylabel or f"test {metric}", color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
        if key == "trainable_parameters" and xticks != "decades":
            _value_ticks(ax, sorted({x for x, _, _ in xy}), total_params if xticks == "values_pct" else None)
        _label_points(ax, fig, xy, total_params if label_params and key == "trainable_parameters" else None,
                      labels or {}, line, label_pct)
    if title is None:
        title = "Retrieval vs training cost" if gpu_hours else "Retrieval vs trainable parameters"
        title += " (diamonds: training-free)"
    fig.suptitle(title, color=INK, fontsize=11)
    path = out / filename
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


def _value_ticks(ax: Any, values: list[float], total: int | None) -> None:
    """Major ticks at the plotted counts (human-readable); decades become unlabeled minor gridlines.

    With `total`, a top axis repeats the ticks as a share of the model's parameters."""
    from matplotlib.ticker import FixedLocator, NullFormatter

    lo, hi = ax.get_xlim()
    decades = [0.0] + [10.0**k for k in range(1, 12) if lo <= 10.0**k <= hi]
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.set_xticklabels([human_count(v) for v in values])
    ax.xaxis.set_minor_locator(FixedLocator([d for d in decades if d not in values]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="minor", axis="x", color=GRID, linewidth=0.5, linestyle=":")
    ax.set_xlim(lo, hi)
    _split_close_ticks(ax, values)
    if total:  # a twin axis, not secondary_xaxis: the latter does not inherit the symlog scale
        top = ax.twiny()
        top.set_xscale("symlog", linthresh=10)
        top.set_xlim(lo, hi)
        shown = [v for v in values if v]  # 0 % is the training-free diamond, already labeled 0 below
        top.xaxis.set_major_locator(FixedLocator(shown))
        top.set_xticklabels([human_pct(v / total) for v in shown])
        top.xaxis.set_minor_locator(FixedLocator([]))
        top.set_xlabel(f"share of the model's {human_count(total)} parameters", color=MUTED)
        top.tick_params(colors=MUTED)
        for side in ("left", "right"):
            top.spines[side].set_visible(False)
        top.spines["top"].set_color(MUTED)
        _split_close_ticks(top, shown)


def _split_close_ticks(ax: Any, values: list[float], min_px: float = 70.0) -> None:
    """Two ticks closer than `min_px`: right-align the left label, left-align the right one."""
    px = [ax.transData.transform((v, 0))[0] for v in values]
    labels = ax.get_xticklabels()
    for i in range(len(values) - 1):
        if px[i + 1] - px[i] < min_px:
            labels[i].set_horizontalalignment("right")
            labels[i + 1].set_horizontalalignment("left")


# label positions tried in order: (dx, dy) in points from the marker, horizontal / vertical alignment
_LABEL_SPOTS = [(7, 0, "left", "center"), (7, -6, "left", "top"), (7, 6, "left", "bottom"),
                (-7, 0, "right", "center"), (-7, 6, "right", "bottom"), (-7, -6, "right", "top"),
                (0, 9, "center", "bottom"), (0, -9, "center", "top"), (7, -16, "left", "top"), (-7, 16, "right", "bottom")]


def _segment_hits_box(p: tuple[float, float], q: tuple[float, float], box: Any) -> bool:
    """Whether the pixel segment p-q crosses the (padded) box: Liang-Barsky clipping."""
    (x0, y0), (x1, y1) = p, q
    t0, t1, dx, dy = 0.0, 1.0, x1 - x0, y1 - y0
    for d, lo in ((-dx, x0 - box.x0), (dx, box.x1 - x0), (-dy, y0 - box.y0), (dy, box.y1 - y0)):
        if d == 0:
            if lo < 0:
                return False
            continue
        t = lo / d
        if d < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def _label_points(ax: Any, fig: Any, xy: list[tuple[float, float, dict[str, Any]]],
                  total_params: int | None = None, labels: dict[str, str] | None = None,
                  line: tuple[list[float], list[float]] | None = None, label_pct: bool = True) -> None:
    """Name each point (points at the same spot share one label), at the first of `_LABEL_SPOTS` whose
    text box stays inside the axes and clear of `line`, the markers and the labels placed so far.

    With `total_params`, trained points also show their count and share, e.g. 'arm (16.9K, 0.0011%)',
    or only the count without `label_pct`, e.g. 'arm (16.9K)'."""
    from matplotlib.transforms import Bbox

    groups: dict[tuple[float, float], list[str]] = {}
    for x, y, r in xy:
        name = (labels or {}).get(r["sweep"], r["sweep"])
        if total_params and x:
            share = f", {human_pct(x / total_params)}" if label_pct else ""
            name = f"{name} ({human_count(x)}{share})"
        groups.setdefault((x, y), []).append(name)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    segs = [] if line is None else [tuple(to_px(p)) for p in zip(*line, strict=True)]
    segs = list(itertools.pairwise(segs))
    r_px = 6 * fig.dpi / 72  # marker half-size
    markers = {g: Bbox.from_extents(px - r_px, py - r_px, px + r_px, py + r_px) for g, (px, py) in
               zip(groups, map(to_px, groups), strict=True)}
    frame = ax.bbox  # stay inside the plot area (clear of the axes and a top axis)
    # each label's box at each spot, and its clashes with things that do not move (line, markers, axes)
    keys = sorted(groups, key=lambda g: -g[1])
    anns, boxes, fixed = {}, {}, {}
    for g in keys:
        ann = ax.annotate(" / ".join(sorted(groups[g])), g, xytext=(0, 0), textcoords="offset points",
                          fontsize=8, color=INK)
        ann.set_in_layout(False)  # labels stay inside the axes; they must not shrink them
        anns[g], boxes[g], fixed[g] = ann, [], []
        others = [b for h, b in markers.items() if h != g]  # the offsets already clear its own marker
        for dx, dy, ha, va in _LABEL_SPOTS:
            ann.set_position((dx, dy))
            ann.set_horizontalalignment(ha)
            ann.set_verticalalignment(va)
            box = ann.get_window_extent(renderer).padded(2)
            boxes[g].append(box)
            fixed[g].append(sum(_segment_hits_box(p, q, box) for p, q in segs) + sum(box.overlaps(b) for b in others)
                            + (not (frame.x0 <= box.x0 and box.x1 <= frame.x1
                                    and frame.y0 <= box.y0 and box.y1 <= frame.y1)))

    def greedy(order: tuple[Any, ...]) -> tuple[tuple[int, int], dict[Any, int]]:
        """Each label in turn takes its first spot with the fewest clashes; score = (clashes, spot ranks)."""
        chosen: dict[Any, int] = {}
        total = rank = 0
        for g in order:
            cost = [fixed[g][i] + sum(boxes[g][i].overlaps(boxes[h][j]) for h, j in chosen.items())
                    for i in range(len(_LABEL_SPOTS))]
            chosen[g] = min(range(len(cost)), key=lambda i: (cost[i], i))
            total, rank = total + cost[chosen[g]], rank + chosen[g]
        return (total, rank), chosen

    # few labels: try every placement order (the first label placed can block a later one)
    orders = itertools.permutations(keys) if len(keys) <= 6 else [tuple(keys)]
    _, chosen = min((greedy(o) for o in orders), key=lambda r: r[0])
    for g, i in chosen.items():
        dx, dy, ha, va = _LABEL_SPOTS[i]
        anns[g].set_position((dx, dy))
        anns[g].set_horizontalalignment(ha)
        anns[g].set_verticalalignment(va)


def parse_labels(items: list[str]) -> dict[str, str]:
    """['xp_fft_yarn=Full Fine Tuning', ...] -> {'xp_fft_yarn': 'Full Fine Tuning', ...}."""
    out = {}
    for item in items:
        sweep, sep, name = item.partition("=")
        if not sep or not sweep or not name:
            raise SystemExit(f"--label expects SWEEP=NAME, got {item!r}")
        out[sweep] = name
    return out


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
    p.add_argument("--xticks", choices=XTICKS, default="decades",
                   help="parameter-axis ticks: powers of ten, the plotted counts (16.9K, 1.05M, ...), "
                        "or the counts plus a top axis with the share of the model")
    p.add_argument("--label-params", action="store_true",
                   help="append each point's parameter count and share of the model to its label")
    p.add_argument("--no-label-pct", dest="label_pct", action="store_false",
                   help="with --label-params, show the parameter count only (no share of the model)")
    p.add_argument("--total-params", type=int, default=OLMO2_1B_PARAMS,
                   help="model size for the shares (default OLMo-2-0425-1B)")
    p.add_argument("--plot-name", default="tradeoff.png", help="file name of the plot inside --out")
    p.add_argument("--title", default=None, help="figure title (default: 'Retrieval vs trainable parameters ...')")
    p.add_argument("--ylabel", default=None, help="y-axis label (default: 'test <metric>')")
    p.add_argument("--label", action="append", default=[], metavar="SWEEP=NAME",
                   help="name drawn for a sweep in the plot (repeatable); tables keep the sweep names")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    labels = parse_labels(args.label)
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
        png = plot(rows, args.metric, out, gpu_hours=args.gpu_hours, xticks=args.xticks,
                   label_params=args.label_params, total_params=args.total_params, filename=args.plot_name,
                   labels=labels, title=args.title, ylabel=args.ylabel, label_pct=args.label_pct)
        print(f"plot: {png}")
    print(f"written: {out}/tradeoff.{{md,csv,json}}")


if __name__ == "__main__":
    main()
