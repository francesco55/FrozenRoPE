"""Figures for sections/results (fig_tradeoff.pdf, fig_depth_multikey1.pdf, fig_passkey_training.pdf)
and for sections/appendix/ablations.tex (fig_ruler_length.pdf, fig_ablation_16k.pdf).

From the repo root: uv run --with matplotlib python report/final/figures/make_figs.py
Leaves out the bf16 full fine-tuning runs (xp_fft_*, xpt3_fft_*), which are invalid (CLAUDE.md, step 9).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).parent
DEPTH = OUT.parents[2] / "outputs/depth_analysis"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})

# (name, trainable parameters, RULER@16k per seed, label offset in points, label alignment).
# Test values from results/sweeps/<sweep>/test_ruler_*.json: seed 0 xp_base_*, xpt3_pos_only, xp_lora_*_yarn,
# d1214_fft_yarn, d1215_darope_temp_yarn; seeds 1-2 d1214_*_s{1,2}, d1215_darope_temp_yarn_s{1,2}.
POINTS = [
    ("Base", 0, [0.0], (7, 4), "left"),
    ("YaRN", 0, [23.92], (7, -2), "left"),
    ("AdaRoPE", 16_896, [57.41, 57.11, 56.42], (0, 8), "center"),
    ("DaRoPE", 525_056, [42.94, 41.31, 41.75], (0, 8), "center"),
    ("LoRA Q/K", 1_048_576, [60.19, 59.54, 61.15], (-4, 8), "center"),
    ("LoRA", 6_029_312, [63.18, 59.46, 65.18], (2, 11), "center"),
    ("Full FT", 1_484_916_736, [59.99, 61.08, 58.61], (0, 8), "center"),
]


def tradeoff() -> None:
    fig, ax = plt.subplots(figsize=(3.03, 2.1))
    zero = 1.5e3  # where "0 parameters" is drawn on the log axis
    for name, params, seeds, offset, align in POINTS:
        x, y = params or zero, sum(seeds) / len(seeds)
        if len(seeds) > 1:
            ax.plot([x, x], [min(seeds), max(seeds)], color=BLUE, lw=1.2, zorder=2)
        ax.plot(x, y, "o", color=BLUE, ms=5.5, mec="white", mew=0.8, zorder=3, clip_on=False)
        ax.annotate(name, (x, y), xytext=offset, textcoords="offset points", ha=align)
    ax.set_xscale("log")
    ax.set_xlim(8e2, 4e9)
    ax.set_xticks([zero, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9], ["0", "10K", "100K", "1M", "10M", "100M", "1B"])
    ax.minorticks_off()
    ax.set_ylim(0, 75)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("RULER at 16k (%)")
    fig.savefig(OUT / "fig_tradeoff.pdf", bbox_inches="tight", pad_inches=0.02)


# Depth files per model; several files = seeds, averaged (every seed sees the same prompts).
MODELS = {
    "Base": ["xp/ruler/test_ruler_depth_xp_base_none"],
    "YaRN": ["xp/ruler/test_ruler_depth_xp_base_yarn_tuned"],
    "AdaRoPE": ["xpt3/ruler/test_ruler_depth_xpt3_pos_only", "d1214/ruler/test_ruler_depth_d1214_pos_only_s1",
                "d1214/ruler/test_ruler_depth_d1214_pos_only_s2"],
    "DaRoPE": ["d1215/ruler/test_ruler_depth_d1215_darope_temp_yarn", "d1215/ruler/test_ruler_depth_d1215_darope_temp_yarn_s1",
               "d1215/ruler/test_ruler_depth_d1215_darope_temp_yarn_s2"],
    "LoRA Q/K": ["xp/ruler/test_ruler_depth_xp_lora_qk_yarn", "d1214/ruler/test_ruler_depth_d1214_lora_qk_yarn_s1",
                 "d1214/ruler/test_ruler_depth_d1214_lora_qk_yarn_s2"],
    "LoRA": ["xp/ruler/test_ruler_depth_xp_lora_all_yarn", "d1214/ruler/test_ruler_depth_d1214_lora_all_yarn_s1",
             "d1214/ruler/test_ruler_depth_d1214_lora_all_yarn_s2"],
    "Full FT": ["d1214/ruler/test_ruler_depth_d1214_fft_yarn", "d1214/ruler/test_ruler_depth_d1214_fft_yarn_s1",
                "d1214/ruler/test_ruler_depth_d1214_fft_yarn_s2"],
}


def depth_acc(files: list[str], length: str) -> list[float]:
    runs = [json.loads((DEPTH / f"{f}.json").read_text())["by_length"][length]["tasks"]["niah_multikey_1"]["accuracy"]["acc"] for f in files]
    return [sum(v) / len(v) for v in zip(*runs)]


def depth() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.03, 3.2), sharex=True, gridspec_kw={"hspace": 0.28})
    for ax, length, title in zip(axes, ("4096", "16384"), ("4k", "16k")):
        grid = [depth_acc(files, length) for files in MODELS.values()]
        ax.imshow(grid, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=6.5, color="white" if value >= 55 else INK)
        ax.set_yticks(range(len(MODELS)), list(MODELS))
        ax.set_xticks(range(10), [str(10 * b) for b in range(10)])
        ax.tick_params(length=0, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=7.5, pad=3)
        print(title, {m: [round(v) for v in row] for m, row in zip(MODELS, grid)})
    axes[1].set_xlabel("Needle position (% of context)")
    fig.savefig(OUT / "fig_depth_multikey1.pdf", bbox_inches="tight", pad_inches=0.02)


# Validation passkey@16k (%) at steps 100-500, from runs/<selected>/val_history.jsonl of the sweeps named above.
STEPS = [100, 200, 300, 400, 500]
ADAROPE_PASSKEY = [[80, 1, 28, 20, 5], [27, 17, 19, 23, 0], [77, 48, 7, 13, 0]]  # seeds 0, 1, 2
LORA_QK_PASSKEY = [[96, 99, 99, 99, 100], [95, 99, 100, 100, 100], [96, 98, 99, 100, 100]]


def passkey_training() -> None:
    fig, ax = plt.subplots(figsize=(3.03, 1.75))
    mean = [sum(v) / len(v) for v in zip(*LORA_QK_PASSKEY)]
    ax.plot(STEPS, mean, "-s", color=MUTED, lw=1.5, ms=4, mec="white", mew=0.6, label="LoRA Q/K", clip_on=False)
    for seed, (values, style, marker) in enumerate(zip(ADAROPE_PASSKEY, ("-", "--", ":"), "o^D")):
        ax.plot(STEPS, values, style, marker=marker, color=BLUE, lw=1.5, ms=4.5, mec="white", mew=0.6, label=f"AdaRoPE, seed {seed}", clip_on=False)
    ax.set_ylim(0, 105)
    ax.set_xticks(STEPS)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Passkey at 16k (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.66), handlelength=2.6)
    fig.savefig(OUT / "fig_passkey_training.pdf", bbox_inches="tight", pad_inches=0.02)


# Preliminary runs: RULER averages (%) copied from tables/ablation_results.tex.
ORANGE, GREEN = "#eb6834", "#1baf7a"
TUNED_YARN_16K = 24.0
RULER_BY_LENGTH = [  # label, 4k / 8k / 16k, color, line style, marker
    ("Original", [72.8, 0.0, 0.0], "#8a8a84", ":", "o"),
    ("Tuned YaRN", [45.7, 35.4, TUNED_YARN_16K], INK, "--", "s"),
    ("Freq. only (layer)", [39.3, 21.9, 1.3], BLUE, "-", "o"),
    ("+ temp. (layer, $a=0$)", [59.9, 43.7, 33.3], ORANGE, "-", "^"),
    ("+ temp. (head, YaRN start)", [69.8, 62.9, 53.1], GREEN, "-", "D"),
]
RULER_16K = [  # label, shared / per layer / per head, color
    ("Freq. only ($a=0$)", [0.2, 1.3, 0.0], BLUE),
    ("+ temp. ($a=0$)", [36.8, 33.3, 5.9], ORANGE),
    ("+ temp. (YaRN start)", [36.2, 35.6, 53.1], GREEN),
]


def ruler_length() -> None:
    fig, ax = plt.subplots(figsize=(3.03, 2.5))
    for label, values, color, style, marker in RULER_BY_LENGTH:
        ax.plot([4, 8, 16], values, style, marker=marker, color=color, lw=1.5, ms=4.5, mec="white", mew=0.6, label=label, clip_on=False)
    ax.set_xticks([4, 8, 16], ["4k", "8k", "16k"])
    ax.set_ylim(0, 80)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Context length")
    ax.set_ylabel("RULER average (%)")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.2), handlelength=2.6)
    fig.savefig(OUT / "fig_ruler_length.pdf", bbox_inches="tight", pad_inches=0.02)


def ablation_16k() -> None:
    fig, ax = plt.subplots(figsize=(3.03, 2.1))
    width = 0.26
    for k, (label, values, color) in enumerate(RULER_16K):
        xs = [i + (k - 1) * width for i in range(3)]
        ax.bar(xs, values, width * 0.92, color=color, label=label)
        for x, value in zip(xs, values):
            ax.text(x, value + 1, f"{value:.1f}", ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.axhline(TUNED_YARN_16K, color=INK, lw=1, ls="--", label="Tuned YaRN")
    ax.set_xticks(range(3), ["Shared\n(64)", "Per layer\n(1,024)", "Per head\n(16,384)"])
    ax.set_ylim(0, 75)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("RULER at 16k (%)")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    fig.savefig(OUT / "fig_ablation_16k.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    ruler_length()
    ablation_16k()
    tradeoff()
    depth()
    passkey_training()
