"""Summarize training dynamics per run of the pipeline sweeps.

Reads `<root>/<sweep>/logs/sw-train-*` (lines `step k/N loss=... grad_norm=...`) and
`<root>/<sweep>/runs/<run>/val_history.jsonl`, and prints, per run:
windowed train loss (steps 1-50, 40-60 % and 80-100 % of training), the slope of a linear fit
of train loss over the second half (per 100 steps, with standard error), mean grad norm of the
first / last 5 log lines, and the in-training val NLL@16k / passkey@16k trajectory.

Usage (on a copy of the sweeps; only logs, val_history.jsonl and selection.json are needed):
    rsync -a --include='*/' --include='val_history.jsonl' --include='selection.json' \
        --include='sw-train-*' --exclude='*' --prune-empty-dirs scc:<checkout>/outputs/sweeps/ sweeps/
    uv run python scripts/analysis/training_dynamics.py sweeps

Documented in Documentation/training_dynamics.md.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np

STEP_RE = re.compile(r"step (\d+)/(\d+)\s+loss=([\d.]+).*?grad_norm=([\d.]+)")
RUN_RE = re.compile(r"outputs/sweeps/[^/\s]+/runs/([^/\s]+)")


def parse_logs(root: str) -> dict[tuple[str, str], dict[int, tuple[float, float, int]]]:
    """(sweep, run) -> {step: (loss, grad_norm, total_steps)}; later lines win (resumes)."""
    runs: dict[tuple[str, str], dict[int, tuple[float, float, int]]] = {}
    for path in sorted(glob.glob(f"{root}/*/logs/sw-train-*")):
        with open(path, errors="ignore") as fh:
            text = fh.read()
        m = RUN_RE.search(text)
        name = m.group(1) if m else os.path.basename(path)
        sweep = path.split("/")[-3]
        steps: dict[int, tuple[float, float, int]] = {}
        for line in text.splitlines():
            if "val step" in line:
                continue
            mm = STEP_RE.search(line)
            if mm:
                steps[int(mm[1])] = (float(mm[3]), float(mm[4]), int(mm[2]))
        if steps:
            runs.setdefault((sweep, name), {}).update(steps)
    return runs


def late_slope(steps: np.ndarray, loss: np.ndarray, start: int) -> tuple[float, float]:
    """Slope (per step) and its standard error of a linear fit for steps >= start."""
    mask = steps >= start
    x, y = steps[mask].astype(float), loss[mask]
    if len(x) <= 3:
        return float("nan"), float("nan")
    design = np.vstack([x, np.ones_like(x)]).T
    coef, res, _, _ = np.linalg.lstsq(design, y, rcond=None)
    se = np.sqrt(res[0] / (len(x) - 2) / ((x - x.mean()) ** 2).sum()) if len(res) else 0.0
    return float(coef[0]), float(se)


def main(root: str) -> None:
    print(
        f"{'sweep/run':66s} N     L[1-50] L[mid] L[end]  slope/100 (2nd half) ± se   gn_first gn_last"
    )
    for (sweep, name), d in sorted(parse_logs(root).items()):
        st = np.array(sorted(d))
        loss = np.array([d[k][0] for k in st])
        gn = np.array([d[k][1] for k in st])
        n = d[st[-1]][2]

        def window(a: float, b: float, st: np.ndarray = st, loss: np.ndarray = loss) -> float:
            return float(loss[(st >= a) & (st <= b)].mean())

        slope, se = late_slope(st, loss, n // 2)
        print(
            f"{sweep + '/' + name:66s} {n:<5d} {window(1, 50):7.3f} {window(0.4 * n, 0.6 * n):6.3f} "
            f"{window(0.8 * n, n):6.3f}  {slope * 100:+.4f} ± {se * 100:.4f}        "
            f"{gn[:5].mean():7.2f} {gn[-5:].mean():7.3f}"
        )
    print()
    for path in sorted(glob.glob(f"{root}/*/runs/*/val_history.jsonl")):
        with open(path) as fh:
            rows = [json.loads(line) for line in fh]
        label = path.split("/")[-4] + "/" + path.split("/")[-2]
        nll = " ".join(f"{r['nll@16384']:.4f}" for r in rows)
        pk = " ".join(f"{r['passkey@16384']:.2f}" for r in rows)
        print(f"{label:66s} nll@16k: {nll} | passkey@16k: {pk}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/sweeps")
