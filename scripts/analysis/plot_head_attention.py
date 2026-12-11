"""Figures for Documentation/head_attention_analysis.md: per-head needle attention maps.

Reads the JSONs written by `python -m posext.eval.head_attention run` (outputs/head_attention/<model>_<task>.json).

    uv run --with matplotlib python scripts/analysis/plot_head_attention.py \
        --in outputs/head_attention --out Documentation/figures/head_attention

Writes:
  fig1_passkey_needle.png  16x16 needle-mass maps, passkey: stock@4k, then every model @16k
  fig2_ruler_needle.png    same for the 6 single-answer RULER NIAH tasks pooled
  fig3_lora_minus_pos.png  LoRA QK + pos minus pos-only, passkey@16k (blue = LoRA attends more)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

MODELS = [("stock", "Stock RoPE"), ("yarn_tuned", "YaRN (tuned)"), ("pos_only", "Pos-only"), ("lora_qk_pos", "LoRA QK + pos")]
LATE5 = [(12, 4), (12, 11), (12, 13), (11, 5), (11, 2)]
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#b8282a", "#ec4647", "#f5b3b3", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"])
INK, MUTED = "#222222", "#6b6b6b"


def needle_map(path: Path, length: int) -> tuple[np.ndarray, int, float]:
    """Mean needle mass per (layer, head) over samples at `length`; also n and accuracy."""
    ss = [s for s in json.loads(path.read_text())["samples"] if s["length"] == length]
    m = np.array([s["heads"]["needle"] for s in ss]).mean(0)
    return m, len(ss), sum(s["correct"] for s in ss) / len(ss)


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_yticks([0, 5, 10, 15])
    ax.tick_params(labelsize=7, colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def _outline(ax, heads, color=INK) -> None:
    for layer, head in heads:
        ax.add_patch(plt.Rectangle((head - 0.5, layer - 0.5), 1, 1, fill=False, ec=color, lw=1.2))


def maps_figure(inp: Path, task: str, out: Path, title: str) -> None:
    panels = [("stock", "Stock RoPE @4k", 4096)] + [(k, f"{n} @16k", 16384) for k, n in MODELS]
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 3.2), constrained_layout=True)
    for ax, (key, name, L) in zip(axes, panels):
        m, n, acc = needle_map(inp / f"{key}_{task}.json", L)
        im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        _style(ax, f"{name}\nacc {acc:.0%} (n={n})")
        _outline(ax, LATE5)
        ax.set_xlabel("head", fontsize=8, color=MUTED)
    axes[0].set_ylabel("layer (0 = first)", fontsize=8, color=MUTED)
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("attention mass on needle", fontsize=8, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle(title + "   (outlined: the 5 late heads pos-only loses)", fontsize=10, color=INK)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def diff_figure(inp: Path, out: Path) -> None:
    lora, _, _ = needle_map(inp / "lora_qk_pos_passkey.json", 16384)
    pos, _, _ = needle_map(inp / "pos_only_passkey.json", 16384)
    d = lora - pos
    lim = float(np.abs(d).max())
    fig, ax = plt.subplots(figsize=(4.6, 4), constrained_layout=True)
    im = ax.imshow(d, cmap=DIV, vmin=-lim, vmax=lim, interpolation="nearest")
    _style(ax, "Passkey @16k: needle mass, LoRA QK + pos minus pos-only")
    _outline(ax, LATE5)
    ax.set_xlabel("head", fontsize=8, color=MUTED)
    ax.set_ylabel("layer (0 = first)", fontsize=8, color=MUTED)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("blue: LoRA attends more   red: pos-only attends more", fontsize=7, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", type=Path, default=Path("outputs/head_attention"))
    p.add_argument("--out", type=Path, default=Path("Documentation/figures/head_attention"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    maps_figure(a.inp, "passkey", a.out / "fig1_passkey_needle.png", "Passkey: attention on the key line per head")
    maps_figure(a.inp, "ruler", a.out / "fig2_ruler_needle.png",
                "RULER single-answer NIAH (6 tasks pooled, validation): attention on the gold value per head")
    diff_figure(a.inp, a.out / "fig3_lora_minus_pos.png")
    print("wrote", *sorted(x.name for x in a.out.glob("fig*.png")))


if __name__ == "__main__":
    main()
