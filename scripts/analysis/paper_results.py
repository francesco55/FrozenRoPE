"""Recompute the final report's result tables from results/paper/ and write results/paper/TABLES.md and summary.csv.

    uv run python scripts/analysis/paper_results.py            # rewrite both files
    uv run python scripts/analysis/paper_results.py --check    # fail if they are out of date

Trained methods: mean over seeds (sample standard deviation for RULER). Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

ROOT = Path(__file__).resolve().parents[2] / "results/paper"
LENGTHS = ("4096", "8192", "16384")
TASKS = ("single_1", "single_2", "single_3", "multikey_1", "multikey_2", "multikey_3", "multivalue", "multiquery")
SHORT = ("mmlu_continuation", "hellaswag", "arc_easy", "piqa")
MAIN = {"Base model": "main/base", "YaRN, tuned": "main/yarn_tuned", "AdaRoPE": "main/adarope", "DaRoPE": "main/darope",
        "LoRA Q/K": "main/lora_qk", "LoRA": "main/lora_all", "Full fine-tuning": "main/fft"}
CONTROLS = {"None (YaRN)": "main/yarn_tuned", "Temperature only": "controls/temperature_only",
            "Frequencies only": "controls/frequencies_only", "Both (AdaRoPE)": "main/adarope"}
DAROPE = {"Base model": "main/base", "L, untrained": "darope_variants/native_L_untrained", "4L": "darope_variants/4L",
          "4L + temp.": "darope_variants/4L_temp", "PI prior": "darope_variants/pi_prior",
          "PI prior + temp.": "darope_variants/pi_prior_temp", "From YaRN + temp.": "main/darope"}
ABLATIONS = {"Base model": "ablations/base", "PI (x4)": "ablations/pi", "YaRN, default": "ablations/yarn_default",
             "YaRN, tuned": "ablations/yarn_tuned"} | {
    f"{label}, {g}": f"ablations/{d}/{g}"
    for label, d in (("Frequencies only from a=0", "freq_from_zero"), ("Freq. + temp. from a=0", "freq_temp_from_zero"),
                     ("Freq. + temp. from YaRN", "freq_temp_from_yarn"))
    for g in ("shared", "layer", "head")}


def load(run: Path, name: str) -> dict[str, Any] | None:
    path = run / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def runs(method: str) -> list[Path]:
    """The seed folders of a method, or the folder itself for single runs."""
    return sorted((ROOT / method).glob("seed*")) or [ROOT / method]


def metrics(run: Path) -> dict[str, float]:
    """Flat {metric: value} of one run; accuracies in %."""
    out: dict[str, float] = {}
    if ruler := load(run, "ruler"):
        for n in LENGTHS:
            scores = [ruler["scores"][n][f"niah_{t}"] for t in TASKS]
            out[f"ruler@{n}"] = mean(scores)
            out |= {f"{t}@{n}": s for t, s in zip(TASKS, scores)}
    if ppl := load(run, "ppl"):
        out |= {f"ppl@{n}": ppl["lengths"][n]["ppl"] for n in LENGTHS}
    if passkey := load(run, "passkey"):
        out |= {f"passkey@{n}": 100 * passkey["by_length"][n] for n in LENGTHS}
        for n in LENGTHS:
            for d in (0.0, 0.25, 0.5, 0.75, 1.0):
                ok = [x["ok"] for x in passkey["details"] if str(x["length"]) == n and x["depth"] == d]
                out[f"passkey@{n}/depth{d:g}"] = 100 * mean(ok)
    if short := load(run, "short_context"):
        out |= {t: 100 * short["tasks"][t]["acc_norm"] for t in SHORT}
    if (depth := load(run, "ruler_by_depth")) is not None:
        errors = depth["by_length"]["16384"]["tasks"]["niah_multikey_2"]["errors"]
        out |= {f"multikey_2 {k}": v for k, v in errors["kinds"].items()}
        out["multikey_2 first tenth"] = errors["distractor"]["first_bin_share"]["pct"]
    return out


def cell(method: str, key: str, digits: int = 1, spread: bool = False) -> str:
    values = [m[key] for r in runs(method) if key in (m := metrics(r))]
    if not values:
        return "--"
    text = f"{mean(values):.{digits}f}"
    return f"{text} ± {stdev(values):.1f}" if spread and len(values) > 1 else text


def table(title: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def result_rows(methods: dict[str, str], spread: bool = False) -> list[list[str]]:
    return [[name, *(cell(m, f"ruler@{n}", spread=spread) for n in LENGTHS), *(cell(m, f"ppl@{n}") for n in LENGTHS),
             cell(m, "passkey@16384", 0)] for name, m in methods.items()]


def error_rows() -> list[list[str]]:
    rows = []
    for name, m in list(MAIN.items())[1:]:
        ms = [metrics(r) for r in runs(m)]
        kinds = [sum(x[f"multikey_2 {k}"] for x in ms) / (5 * len(ms)) for k in ("distractor", "hallucinated", "no_value")]
        first = [x["multikey_2 first tenth"] for x in ms]
        rows.append([name, cell(m, "multikey_2@16384"), *(f"{k:.1f}" for k in kinds),
                     f"{min(first):.0f}" if len(first) == 1 else f"{min(first):.0f}-{max(first):.0f}"])
    return rows


def tables_md() -> str:
    header = ["Method", "RULER 4k", "8k", "16k", "PPL 4k", "8k", "16k", "Passkey 16k"]
    seeds = {f"Seed {k}, {label}": f"{d}/seed{k}" for k in range(3) for label, d in
             (("step 100", "early_stop"), ("final", "main/adarope"), ("layers 8-13 reset", "reset_layers_8_13"))}
    parts = [
        ("# Result tables of the final report\n\nGenerated by `scripts/analysis/paper_results.py`; do not edit. "
         "RULER and passkey in %. One row = mean over seeds.\n"),
        table("Main results (tab:main)", header, result_rows(MAIN, spread=True)),
        table("Training each half of AdaRoPE alone (tab:freq-temp)", header, result_rows(CONTROLS)),
        *(table(f"RULER by task at {int(n) // 1024}k (tab:per-task, tab:per-task-full)", ["Method", *TASKS],
                [[name, *(cell(m, f"{t}@{n}", spread=True) for t in TASKS)] for name, m in MAIN.items()]) for n in LENGTHS),
        table("Answers on multikey_2 at 16k (tab:error-kinds)",
              ["Method", "Correct", "Wrong needle", "Other number", "No number", "Wrong needles from first tenth"], error_rows()),
        table("Passkey by depth at 16k (tab:passkey-depth)", ["Method", "0", ".25", ".5", ".75", "1"],
              [[name, *(cell(m, f"passkey@16384/depth{d}", 0) for d in ("0", "0.25", "0.5", "0.75", "1"))] for name, m in MAIN.items()]),
        table("AdaRoPE: early stopping and frequency reset (tab:early-stop, tab:reset)", header, result_rows(seeds)),
        table("DaRoPE versions (tab:darope)", header, result_rows(DAROPE)),
        table("Short-context accuracy (tab:short)", ["Method", "MMLU", "HellaSwag", "ARC-Easy", "PIQA"],
              [[name, *(cell(m, t) for t in SHORT)] for name, m in MAIN.items()]),
        table("Ablations, preliminary protocol (tab:ablation); not comparable to the main results", header, result_rows(ABLATIONS)),
        table("LongLoRA (section 5.1)", header, result_rows({"LongLoRA": "longlora"})),
    ]
    return "\n".join(parts)


def summary_csv() -> str:
    """One row per run."""
    keys = [f"{k}@{n}" for k in ("ruler", "ppl", "passkey") for n in LENGTHS] + [f"{t}@{n}" for n in LENGTHS for t in TASKS] + list(SHORT)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["run", *keys])
    for run in sorted({p.parent for p in ROOT.rglob("*.json")}):
        if m := metrics(run):
            writer.writerow([run.relative_to(ROOT), *(f"{m[k]:.2f}" if k in m else "" for k in keys)])
    return out.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="compare with the saved files instead of writing them")
    args = p.parse_args()
    for path, text in ((ROOT / "TABLES.md", tables_md()), (ROOT / "summary.csv", summary_csv())):
        if args.check:
            if path.read_text() != text:
                raise SystemExit(f"{path} is out of date: run scripts/analysis/paper_results.py")
        else:
            path.write_text(text)


if __name__ == "__main__":
    main()
