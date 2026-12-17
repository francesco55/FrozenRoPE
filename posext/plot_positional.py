"""Which RoPE bands (and temperatures) moved during training, and by how much.

    # every run of some sweeps (copied from SCC, e.g. outputs/positional_params/xpt3_*)
    uv run --with matplotlib python -m posext.plot_positional outputs/positional_params/xpt3_*
    # selected runs only, custom output dir
    uv run --with matplotlib python -m posext.plot_positional outputs/sweeps/xpt3_* --selected --out outputs/plots/bands

Each argument is a run dir (holding positional.safetensors + positional_config.json) or a sweep
dir (its runs/*). The starting point is rebuilt from the run's config: with `init_from_yarn` the
YaRN frequencies and tau = 1 / f^2, otherwise a = 0 and tau = 1. Plotted is the change
delta_a = a - a0 (natural log of the frequency ratio: +0.69 = twice as fast as the start,
-0.69 = half as fast, i.e. more interpolated).

Writes to --out (default outputs/plots/positional/, gitignored):
  bands.png        delta_a per band: median over all layer x head rows, 10-90% and min-max ranges,
                   one panel per run; YaRN ramp and slow bands (wavelength > L) marked
  bands_compare.png the medians of all runs on one axis
  layer_band.png   heatmap layer x band of delta_a (mean over heads), one panel per run
  head_band_<run>.png  16 heatmaps (one per layer) of head x band delta_a for one run
  tau.png          heatmap layer x head of log2(tau0 / tau): < 0 = flatter attention than the start
  trajectory.png   runs with snapshots/step_k: median |delta_a| per band and tau mean by step
  angle.png        what delta_a does at distance d (--distance, default 16384): the change of the
                   rotation angle d * (theta_learned - theta_start) in radians, |.| on a log scale
                   (median and 10-90% over layer x head), with the start angle d * theta_start and
                   pi (half a turn) for reference; one panel per run
  angle_compare.png the angle-change medians of all runs on one axis
  stretch.png      where the bands END UP, in absolute terms: stretch factor = learned wavelength /
                   stock wavelength = exp(-a) (1 = stock RoPE, YaRN factor = fully interpolated),
                   median over layer x head per run; one panel per starting point (runs grouped by
                   a0), every start drawn on every panel, arms in the same color on every panel.
                   Answers whether runs from different inits move toward each other.
  bands.csv        run, band, stock / start wavelength, a0, delta_a mean / median / p10 / p90 / min / max /
                   mean |.|, start angle and |angle change| (median / p10 / p90 / max) at --distance

delta_a and the angle change answer different questions. delta_a is the relative change of a
band's speed; the angle change is its effect on relative positions d tokens apart. The same
delta_a moves a fast band (wavelength 6) by hundreds of radians at 16k but a slow band
(wavelength 10M) by a fraction of a degree, so a large delta_a in a slow band can be harmless.

Only `learned_freq` / `learned_freq_temp` runs have frequencies (`a`); other modes are skipped.
Model facts (RoPE base) come from posext.models.build.MODEL_FACTS; head_dim from the shape of a.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from posext.models.build import MODEL_FACTS
from posext.models.positional import (
    YarnConfig,
    rope_inv_freq,
    slow_band_mask,
    yarn_attention_factor,
    yarn_inv_freq,
)

# Reference categorical palette (dataviz skill, slots in fixed order) and its diverging pair.
SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
DIVERGING = ("#257de0", "#efefef", "#ec4647")  # blue (< 0) - gray - red (> 0)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


@dataclass
class RunParams:
    """Learned positional parameters of one run (or snapshot) and its starting values."""

    label: str
    path: Path
    a: torch.Tensor  # (layers, heads, bands) after expanding shared / per-layer granularity
    a0: torch.Tensor  # (bands,)
    tau: torch.Tensor | None = None  # (layers, heads), AdaScale
    tau0: float | None = None
    gamma: torch.Tensor | None = None
    native_len: int = 4096
    yarn: YarnConfig | None = None
    step: int | None = None
    selected: bool = False
    snapshots: list[RunParams] = field(default_factory=list)

    @property
    def delta(self) -> torch.Tensor:
        return self.a - self.a0


def start_values(
    posext_cfg: dict[str, Any], n_bands: int, base: float
) -> tuple[torch.Tensor, float, YarnConfig | None]:
    """(a0, tau0, yarn config) the run started from (see PositionalEncoding.reset_parameters)."""
    head_dim, native = 2 * n_bands, int(posext_cfg["native_len"])
    if not posext_cfg.get("init_from_yarn"):
        return torch.zeros(n_bands), 1.0, None
    yc = posext_cfg["yarn"]
    yarn = YarnConfig(
        factor=yc["factor"],
        beta_fast=yc["beta_fast"],
        beta_slow=yc["beta_slow"],
        attention_factor=yc.get("attention_factor"),
        truncate=yc.get("truncate", True),
    )
    a0 = (yarn_inv_freq(head_dim, base, native, yarn) / rope_inv_freq(head_dim, base)).log()
    return a0, 1.0 / yarn_attention_factor(yarn) ** 2, yarn


def _expand_a(a: torch.Tensor, n_layers: int, n_heads: int) -> torch.Tensor:
    """Shared (F,) / layer (Ly, F) / head (Ly, H, F) -> (Ly, H, F)."""
    if a.dim() == 1:
        return a.expand(n_layers, n_heads, -1).clone()
    if a.dim() == 2:
        return a[:, None, :].expand(-1, n_heads, -1).clone()
    return a.clone()


def load_run(
    path: Path, label: str | None = None, base: float = float(MODEL_FACTS["rope_theta"])
) -> RunParams | None:
    """Load one run / snapshot dir; None if it has no learned frequencies."""
    from safetensors.torch import load_file

    cfg = json.loads((path / "positional_config.json").read_text())
    params = {
        k.removeprefix("model.posext."): v.float()
        for k, v in load_file(str(path / "positional.safetensors")).items()
    }
    if "a" not in params:
        return None
    pc = cfg["posext"]
    n_layers, n_heads = (
        int(MODEL_FACTS["num_hidden_layers"]),
        int(MODEL_FACTS["num_attention_heads"]),
    )
    tau = params.get("tau")
    if tau is not None:
        n_layers, n_heads = tau.shape
    a = _expand_a(params["a"], n_layers, n_heads)
    a0, tau0, yarn = start_values(pc, a.shape[-1], base)
    return RunParams(
        label=label or path.name,
        path=path,
        a=a,
        a0=a0,
        tau=tau,
        tau0=tau0 if tau is not None else None,
        gamma=params.get("gamma"),
        native_len=int(pc["native_len"]),
        yarn=yarn,
        step=cfg.get("step"),
    )


def _selected_name(sweep_dir: Path) -> str | None:
    sel = sweep_dir / "selection.json"
    if not sel.is_file():
        return None
    return json.loads(sel.read_text()).get("best", {}).get("name")


def find_runs(paths: list[Path], selected_only: bool = False) -> list[RunParams]:
    """Runs from run dirs and sweep dirs (runs/*), with their snapshots, in argument order."""
    runs: list[RunParams] = []
    for p in paths:
        if (p / "positional.safetensors").is_file():
            candidates = [(p, p.name, None)]
        else:
            best = _selected_name(p)
            candidates = [
                (r, f"{p.name}/{r.name.split('__', 1)[-1]}", best)
                for r in sorted((p / "runs").glob("*"))
                if (r / "positional.safetensors").is_file()
            ]
        for run_dir, label, best in candidates:
            is_best = best is not None and run_dir.name == best
            if selected_only and best is not None and not is_best:
                continue
            run = load_run(run_dir, label)
            if run is None:
                continue
            run.selected = is_best
            for snap in sorted(
                (run_dir / "snapshots").glob("step_*"), key=lambda s: int(s.name.split("_")[1])
            ):
                if (snap / "positional.safetensors").is_file():
                    s = load_run(snap, f"{label}@{snap.name}")
                    if s is not None:
                        s.step = int(snap.name.split("_")[1])
                        run.snapshots.append(s)
            runs.append(run)
    return runs


DEFAULT_DISTANCE = 16384


def _stock_inv_freq(n_bands: int, base: float | None = None) -> torch.Tensor:
    base = float(MODEL_FACTS["rope_theta"]) if base is None else base
    return rope_inv_freq(2 * n_bands, base).double()


def start_angle(
    run: RunParams, distance: int = DEFAULT_DISTANCE, base: float | None = None
) -> torch.Tensor:
    """(bands,) rotation angle in radians that each band makes over `distance` tokens at the start."""
    return distance * _stock_inv_freq(run.a.shape[-1], base) * run.a0.double().exp()


def angle_change(
    run: RunParams, distance: int = DEFAULT_DISTANCE, base: float | None = None
) -> torch.Tensor:
    """(layers, heads, bands) signed change of the rotation angle over `distance` tokens, in radians:
    distance * theta_stock * (exp(a) - exp(a0)). Positive = the band turns further than at the start."""
    stock = _stock_inv_freq(run.a.shape[-1], base)
    return distance * stock * (run.a.double().exp() - run.a0.double().exp())


def band_stats(run: RunParams, distance: int = DEFAULT_DISTANCE) -> list[dict[str, Any]]:
    """Per band: start / stock wavelength, the distribution of delta_a over layer x head, and the
    start angle and |angle change| at `distance` tokens."""
    d = run.delta.reshape(-1, run.delta.shape[-1])
    q = torch.quantile(d, torch.tensor([0.1, 0.5, 0.9]), dim=0)
    head_dim = 2 * d.shape[-1]
    stock = rope_inv_freq(head_dim, float(MODEL_FACTS["rope_theta"]))
    phi0 = start_angle(run, distance)
    dphi = angle_change(run, distance).abs().reshape(-1, d.shape[-1])
    qphi = torch.quantile(dphi, torch.tensor([0.1, 0.5, 0.9], dtype=dphi.dtype), dim=0)
    rows = []
    for j in range(d.shape[-1]):
        rows.append(
            {
                "run": run.label,
                "band": j,
                "wavelength_stock": 2 * math.pi / float(stock[j]),
                "wavelength_start": 2 * math.pi / float(stock[j] * math.exp(float(run.a0[j]))),
                "a0": float(run.a0[j]),
                "mean": float(d[:, j].mean()),
                "median": float(q[1, j]),
                "p10": float(q[0, j]),
                "p90": float(q[2, j]),
                "min": float(d[:, j].min()),
                "max": float(d[:, j].max()),
                "mean_abs": float(d[:, j].abs().mean()),
                "distance": distance,
                "start_angle_rad": float(phi0[j]),
                "dangle_abs_median_rad": float(qphi[1, j]),
                "dangle_abs_p10_rad": float(qphi[0, j]),
                "dangle_abs_p90_rad": float(qphi[2, j]),
                "dangle_abs_max_rad": float(dphi[:, j].max()),
            }
        )
    return rows


def yarn_ramp(run: RunParams) -> tuple[int, int] | None:
    """(first, last) band index of YaRN's ramp (start-frequency blend), from a0."""
    if run.yarn is None:
        return None
    lo = -math.log(run.yarn.factor)
    inside = [j for j in range(len(run.a0)) if lo + 1e-6 < float(run.a0[j]) < -1e-6]
    return (inside[0], inside[-1]) if inside else None


# --------------------------------------------------------------------------------------
# Plotting


def _style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "lines.linewidth": 2,
        }
    )


def _diverging(plt: Any) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("posext_div", DIVERGING)


def _mark_bands(ax: Any, run: RunParams) -> None:
    """Shade YaRN's ramp, dash the slow-band boundary (wavelength > L)."""
    head_dim = 2 * run.a.shape[-1]
    slow = slow_band_mask(rope_inv_freq(head_dim, float(MODEL_FACTS["rope_theta"])), run.native_len)
    first_slow = int(slow.nonzero()[0]) if slow.any() else None
    ramp = yarn_ramp(run)
    if ramp:
        ax.axvspan(ramp[0] - 0.5, ramp[1] + 0.5, color="#f2f2f2", zorder=0, lw=0)
    if first_slow is not None:
        ax.axvline(first_slow - 0.5, color=MUTED, lw=1, ls="--", zorder=1)


def _wavelength_axis(ax: Any, n_bands: int) -> None:
    """Top axis: stock wavelength in tokens at a few bands."""
    stock = rope_inv_freq(2 * n_bands, float(MODEL_FACTS["rope_theta"]))
    top = ax.secondary_xaxis("top")
    ticks = [0, 16, 24, 32, 40, 48, 63]
    top.set_xticks(ticks)

    def fmt(x: float) -> str:
        return (
            f"{x / 1000:.0f}k" if x >= 10_000 else (f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}")
        )

    top.set_xticklabels([fmt(2 * math.pi / float(stock[t])) for t in ticks])
    top.tick_params(colors=MUTED, labelsize=7, length=0)
    top.spines["top"].set_visible(False)


def plot_bands(runs: list[RunParams], out: Path, plt: Any) -> None:
    n = len(runs)
    cols = min(2, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(6.2 * cols, 3.0 * rows), sharey=True, squeeze=False
    )
    for i, run in enumerate(runs):
        ax = axes[i // cols][i % cols]
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        st = band_stats(run)
        x = [r["band"] for r in st]
        _mark_bands(ax, run)
        ax.fill_between(
            x,
            [r["min"] for r in st],
            [r["max"] for r in st],
            color=color,
            alpha=0.12,
            lw=0,
            label="min-max (all layer x head)",
        )
        ax.fill_between(
            x,
            [r["p10"] for r in st],
            [r["p90"] for r in st],
            color=color,
            alpha=0.3,
            lw=0,
            label="10-90%",
        )
        ax.plot(x, [r["median"] for r in st], color=color, label="median")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(run.label + ("  (selected)" if run.selected else ""), loc="left")
        ax.set_xlim(-0.5, len(x) - 0.5)
        _wavelength_axis(ax, len(x))
        if i % cols == 0:
            ax.set_ylabel("delta a = ln(freq / start freq)")
        if i // cols == rows - 1:
            ax.set_xlabel("band j (fast -> slow)")
        if i == 0:
            ax.legend(loc="lower left", fontsize=7, frameon=False)
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].set_visible(False)
    fig.suptitle(
        "Change of each RoPE band from its start  (> 0 faster, < 0 slower / more interpolated)\n"
        "top axis: stock wavelength in tokens;  gray: YaRN ramp;  dashed: wavelength > L (slow bands)",
        x=0.01,
        ha="left",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "bands.png", dpi=150)
    plt.close(fig)


def plot_bands_compare(runs: list[RunParams], out: Path, plt: Any) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _mark_bands(ax, runs[0])
    for i, run in enumerate(runs):
        st = band_stats(run)
        ax.plot(
            [r["band"] for r in st],
            [r["median"] for r in st],
            color=SERIES_COLORS[i % len(SERIES_COLORS)],
            label=run.label,
        )
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(-0.5, runs[0].a.shape[-1] - 0.5)
    _wavelength_axis(ax, runs[0].a.shape[-1])
    ax.set_xlabel("band j (fast -> slow)")
    ax.set_ylabel("median delta a")
    ax.set_title("Median change per band (over layer x head)", loc="left")
    ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out / "bands_compare.png", dpi=150)
    plt.close(fig)


def _angle_refs(ax: Any, run: RunParams, distance: int) -> None:
    """Start angle (dashed) and pi (dotted) as references on a log-|angle| axis."""
    bands = range(run.a.shape[-1])
    ax.plot(
        bands,
        start_angle(run, distance).numpy(),
        color=MUTED,
        lw=1.2,
        ls="--",
        label=f"start angle over {distance} tokens",
    )
    ax.axhline(math.pi, color=INK, lw=0.9, ls=":", label="pi (half a turn)")


def _angle_axes(ax: Any, run: RunParams) -> None:
    ax.set_yscale("log")
    ax.set_xlim(-0.5, run.a.shape[-1] - 0.5)
    _wavelength_axis(ax, run.a.shape[-1])


def plot_angle(
    runs: list[RunParams], out: Path, plt: Any, distance: int = DEFAULT_DISTANCE
) -> None:
    n = len(runs)
    cols = min(2, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(6.2 * cols, 3.2 * rows), sharey=True, squeeze=False
    )
    for i, run in enumerate(runs):
        ax = axes[i // cols][i % cols]
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        st = band_stats(run, distance)
        x = [r["band"] for r in st]
        _mark_bands(ax, run)
        ax.fill_between(
            x,
            [r["dangle_abs_p10_rad"] for r in st],
            [r["dangle_abs_p90_rad"] for r in st],
            color=color,
            alpha=0.3,
            lw=0,
            label="10-90% (layer x head)",
        )
        ax.plot(
            x, [r["dangle_abs_median_rad"] for r in st], color=color, label="median |angle change|"
        )
        _angle_refs(ax, run, distance)
        _angle_axes(ax, run)
        ax.set_title(run.label + ("  (selected)" if run.selected else ""), loc="left")
        if i % cols == 0:
            ax.set_ylabel(f"|angle change| at {distance} tokens (rad)")
        if i // cols == rows - 1:
            ax.set_xlabel("band j (fast -> slow)")
        if i == 0:
            ax.legend(loc="lower left", fontsize=7, frameon=False)
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].set_visible(False)
    fig.suptitle(
        f"How far each band's rotation over {distance} tokens moved from the start (radians, log scale)\n"
        "above pi: that band's phase at this distance is effectively re-randomized; "
        "top axis: stock wavelength in tokens; gray: YaRN ramp; dashed vertical: wavelength > L",
        x=0.01,
        ha="left",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "angle.png", dpi=150)
    plt.close(fig)


def plot_angle_compare(
    runs: list[RunParams], out: Path, plt: Any, distance: int = DEFAULT_DISTANCE
) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    _mark_bands(ax, runs[0])
    for i, run in enumerate(runs):
        st = band_stats(run, distance)
        ax.plot(
            [r["band"] for r in st],
            [r["dangle_abs_median_rad"] for r in st],
            color=SERIES_COLORS[i % len(SERIES_COLORS)],
            label=run.label,
        )
    _angle_refs(ax, runs[0], distance)
    _angle_axes(ax, runs[0])
    ax.set_xlabel("band j (fast -> slow)")
    ax.set_ylabel("median |angle change| (rad)")
    ax.set_title(
        f"Median change of the rotation angle at {distance} tokens (over layer x head)", loc="left"
    )
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "angle_compare.png", dpi=150)
    plt.close(fig)


def arm_key(label: str) -> str:
    """Arm of a run label for consistent colors across inits: 'xpt3_lora_qk_pos/lr3e-4' -> 'lora_qk_pos'."""
    sweep = label.split("/", 1)[0]
    return sweep.split("_", 1)[1] if "_" in sweep else sweep


def start_name(run: RunParams) -> str:
    if run.yarn is None:
        return "stock RoPE start"
    y = run.yarn
    att = "formula" if y.attention_factor is None else f"{y.attention_factor:g}"
    return f"YaRN start: factor {y.factor:g}, beta_fast {y.beta_fast:g}, beta_slow {y.beta_slow:g}, attn {att}"


def plot_stretch(runs: list[RunParams], out: Path, plt: Any) -> None:
    from matplotlib.ticker import NullFormatter

    groups: dict[tuple[float, ...], list[RunParams]] = {}
    for run in runs:
        groups.setdefault(tuple(round(float(v), 4) for v in run.a0), []).append(run)
    starts = [g[0] for g in groups.values()]
    arms = list(dict.fromkeys(arm_key(r.label) for r in runs))
    color = {a: SERIES_COLORS[i % len(SERIES_COLORS)] for i, a in enumerate(arms)}
    start_styles = ["--", ":", "-."]
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n, 3.9), sharey=True, squeeze=False)
    for g, members in enumerate(groups.values()):
        ax = axes[0][g]
        _mark_bands(ax, members[0])
        bands = range(members[0].a.shape[-1])
        for k, st in enumerate(starts):
            ax.plot(
                bands,
                (-st.a0).exp().numpy(),
                color=MUTED if st is not members[0] else INK,
                lw=1.1,
                ls=start_styles[k % len(start_styles)],
                label=start_name(st),
            )
        for run in members:
            stretch = (-run.a).exp().reshape(-1, run.a.shape[-1])
            q = torch.quantile(stretch, torch.tensor([0.1, 0.5, 0.9]), dim=0)
            c = color[arm_key(run.label)]
            ax.fill_between(bands, q[0].numpy(), q[2].numpy(), color=c, alpha=0.12, lw=0)
            ax.plot(bands, q[1].numpy(), color=c, lw=1.8, label=run.label)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 4, 8])
        ax.set_yticklabels(["0.5", "1 (stock)", "2", "4", "8"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(-0.5, members[0].a.shape[-1] - 0.5)
        _wavelength_axis(ax, members[0].a.shape[-1])
        ax.set_title(f"runs from: {start_name(members[0])}", loc="left", fontsize=8)
        ax.set_xlabel("band j (fast -> slow)")
        if g == 0:
            ax.set_ylabel("stretch = wavelength / stock wavelength")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.suptitle(
        "Where each band ends up (median over layer x head, shaded 10-90%)\n"
        "black line = this panel's start, gray = the other start(s)",
        x=0.01,
        ha="left",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(out / "stretch.png", dpi=150)
    plt.close(fig)


def _heat(ax: Any, data: torch.Tensor, vmax: float, cmap: Any) -> Any:
    return ax.imshow(
        data.numpy(), aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest"
    )


def plot_layer_band(runs: list[RunParams], out: Path, plt: Any) -> None:
    mats = [r.delta.mean(dim=1) for r in runs]
    vmax = max(float(m.abs().max()) for m in mats) or 1.0
    cmap = _diverging(plt)
    cols = min(2, len(runs))
    rows = math.ceil(len(runs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 2.9 * rows), squeeze=False)
    for i, (run, m) in enumerate(zip(runs, mats)):
        ax = axes[i // cols][i % cols]
        im = _heat(ax, m, vmax, cmap)
        ax.grid(False)
        ax.set_title(run.label, loc="left")
        ax.set_ylabel("layer")
        ax.set_xlabel("band j (fast -> slow)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="delta a (mean over heads)")
    for k in range(len(runs), rows * cols):
        axes[k // cols][k % cols].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "layer_band.png", dpi=150)
    plt.close(fig)


def plot_head_band(run: RunParams, out: Path, plt: Any) -> Path:
    d = run.delta
    vmax = float(d.abs().max()) or 1.0
    cmap = _diverging(plt)
    n_layers = d.shape[0]
    cols = 4
    rows = math.ceil(n_layers / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.4 * cols, 1.9 * rows), sharex=True, sharey=True, squeeze=False
    )
    im = None
    for layer in range(n_layers):
        ax = axes[layer // cols][layer % cols]
        im = _heat(ax, d[layer], vmax, cmap)
        ax.grid(False)
        ax.set_title(f"layer {layer}", loc="left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("band")
    for row in axes:
        row[0].set_ylabel("head")
    fig.suptitle(f"{run.label}: delta a per head and band", x=0.01, ha="left")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="delta a")
    path = out / f"head_band_{run.label.replace('/', '_')}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_tau(runs: list[RunParams], out: Path, plt: Any) -> None:
    with_tau = [r for r in runs if r.tau is not None]
    if not with_tau:
        return
    mats = [torch.log2(torch.tensor(r.tau0) / r.tau) for r in with_tau]
    vmax = max(float(m.abs().max()) for m in mats) or 1.0
    cmap = _diverging(plt)
    cols = min(4, len(with_tau))
    rows = math.ceil(len(with_tau) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.2 * rows), squeeze=False)
    for i, (run, m) in enumerate(zip(with_tau, mats)):
        ax = axes[i // cols][i % cols]
        im = _heat(ax, m, vmax, cmap)
        ax.grid(False)
        ax.set_title(
            f"{run.label}\nmean tau {float(run.tau.mean()):.3f} (start {run.tau0:.3f})",
            loc="left",
            fontsize=8,
        )
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
    for k in range(len(with_tau), rows * cols):
        axes[k // cols][k % cols].set_visible(False)
    fig.colorbar(
        im, ax=axes, fraction=0.02, pad=0.01, label="log2(tau0 / tau): < 0 flatter, > 0 sharper"
    )
    fig.savefig(out / "tau.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(runs: list[RunParams], out: Path, plt: Any) -> None:
    with_snaps = [r for r in runs if r.snapshots]
    if not with_snaps:
        return
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("posext_seq", ["#bcd7f5", "#0b3f7a"])
    fig, axes = plt.subplots(
        len(with_snaps),
        2,
        figsize=(11, 2.8 * len(with_snaps)),
        squeeze=False,
        gridspec_kw={"width_ratios": [3, 1]},
    )
    for i, run in enumerate(with_snaps):
        ax, ax2 = axes[i]
        snaps = run.snapshots
        _mark_bands(ax, run)
        for k, s in enumerate(snaps):
            med = s.delta.abs().reshape(-1, s.delta.shape[-1]).median(dim=0).values
            ax.plot(range(len(med)), med.numpy(), color=ramp(k / max(1, len(snaps) - 1)), lw=1.6)
        ax.set_title(
            f"{run.label}   (light -> dark: step {snaps[0].step} -> {snaps[-1].step})", loc="left"
        )
        ax.set_ylabel("median |delta a|")
        ax.set_xlim(-0.5, run.a.shape[-1] - 0.5)
        if snaps[0].tau is not None:
            steps = [s.step for s in snaps]
            ax2.plot(
                steps,
                [float(s.tau.mean()) for s in snaps],
                color=SERIES_COLORS[0],
                marker="o",
                ms=4,
            )
            ax2.axhline(run.tau0, color=MUTED, lw=1, ls="--")
            ax2.set_title("tau mean (dashed: start)", loc="left", fontsize=8)
            ax2.set_xlabel("step")
        else:
            ax2.set_visible(False)
    axes[-1][0].set_xlabel("band j (fast -> slow)")
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=150)
    plt.close(fig)


def write_csv(runs: list[RunParams], out: Path, distance: int = DEFAULT_DISTANCE) -> Path:
    rows = [r for run in runs for r in band_stats(run, distance)]
    path = out / "bands.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def summary(runs: list[RunParams]) -> str:
    """One line per run: overall movement, most-moved bands, tau."""
    lines = []
    for run in runs:
        d = run.delta
        per_band = d.abs().reshape(-1, d.shape[-1]).mean(dim=0)
        top = torch.topk(per_band, 5).indices.tolist()
        tau = (
            f"  tau mean {float(run.tau.mean()):.3f} (start {run.tau0:.3f})"
            if run.tau is not None
            else ""
        )
        lines.append(
            f"{run.label:55s} mean|da| {float(d.abs().mean()):.3f}  max|da| {float(d.abs().max()):.3f}"
            f"  most-moved bands {top}{tau}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("paths", nargs="+", type=Path, help="run dirs or sweep dirs (runs/*)")
    p.add_argument("--selected", action="store_true", help="only each sweep's selected run")
    p.add_argument("--out", type=Path, default=Path("outputs/plots/positional"))
    p.add_argument(
        "--distance",
        type=int,
        default=DEFAULT_DISTANCE,
        help="token distance for the angle-change plots (default 16384)",
    )
    p.add_argument(
        "--no-head-band", action="store_true", help="skip the per-run head x band figures"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs = find_runs(args.paths, selected_only=args.selected)
    if not runs:
        raise SystemExit("no runs with learned frequencies found")
    args.out.mkdir(parents=True, exist_ok=True)
    print(summary(runs))
    print(f"wrote {write_csv(runs, args.out, args.distance)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    plot_bands(runs, args.out, plt)
    plot_bands_compare(runs, args.out, plt)
    plot_layer_band(runs, args.out, plt)
    plot_tau(runs, args.out, plt)
    plot_trajectory(runs, args.out, plt)
    plot_angle(runs, args.out, plt, args.distance)
    plot_angle_compare(runs, args.out, plt, args.distance)
    plot_stretch(runs, args.out, plt)
    if not args.no_head_band:
        for run in runs:
            plot_head_band(run, args.out, plt)
    print(f"plots in {args.out}/")


if __name__ == "__main__":
    main()
