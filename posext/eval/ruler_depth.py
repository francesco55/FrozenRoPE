"""Depth analysis of RULER needle-in-a-haystack predictions (no model, no GPU).

Two distributions per model, task and length, computed from files that already exist (the
RULER data file and our prediction file, joined on `index`):

1. **Accuracy by needle depth.** Where the correct needle sits in the context vs whether the
   model retrieved it. Per depth bin: n, correct, accuracy (%), Wilson 95% interval.
2. **What wrong answers are.** Each wrong prediction is classified by the first value it
   contains:
   - `distractor`: the value of another needle in the prompt (only possible in tasks with more
     than one needle: niah_multikey_1/2/3). We record that needle's depth, its offset from the
     correct needle in needle order (+1 = the next needle) and in depth.
   - `query_key` / `needle_key`: a needle *key* of the right shape, i.e. the model repeats the
     key it was asked about, or another needle's key (only where keys look like values:
     niah_multikey_3, UUID keys and values).
   - `other_context`: a value of the right shape (7-digit number / UUID) that occurs in the
     prompt but is not a needle value or key.
   - `hallucinated`: a value of the right shape that does not occur in the prompt.
   - `no_value`: nothing of the right shape (repetition, prose, empty).
   - `unmatched`: no distractor found and the answer type has no fixed shape (word values).
   Distractor copies are binned by source depth and compared against the bins expected if the
   model picked one of the prompt's distractor needles uniformly at random
   (`uniform_expected`, same total), so a recency or primacy bias shows up as observed >
   expected in the last / first bin.

Definitions (fixed, so numbers are comparable across runs):
- Needles are parsed from the prompt with RULER's needle template
  ("One of the special magic {type} for {key} is: {value}."); the correct needle is the one whose
  value is the gold answer (it must occur exactly once).
- Depth = position of the needle's first token within the context, divided by the context
  length in tokens. The context is the text between RULER's preamble ("... afterwards.\\n") and
  the final question ("\\nWhat ..."); both are excluded. Tokens come from the data's tokenizer
  (offset mapping), or characters with `depth_unit="chars"` (tests, quick looks).
- Correct = RULER's own score (`string_match_all` on `postprocess_pred`) is 100. Only
  single-answer tasks are analysed (niah_single_*, niah_multikey_*); multi-answer samples
  (niah_multivalue, niah_multiquery) are counted under `skipped.multi_answer`.
- Bins are equal-width over [0, 1]; the last bin includes 1.
- The prediction file must have been made from exactly this data file (sha256 recorded in the
  prediction metadata); a mismatch is an error.

Pooled numbers combine all analysed tasks at a length. Every task places its needles at
(roughly) uniform depths, so pooling does not change the depth mix, but per-task blocks are
kept for anything finer.

Usage:
    uv run python -m posext.eval.ruler_depth analyze --pred-dir outputs/sweeps/<s>/ruler_test/<v> \\
        --out results/sweeps/<s>/test_ruler_depth_<v>.json [--samples-out depth_samples.jsonl]
    uv run python -m posext.eval.ruler_depth compare a.json b.json [--length 16384]
    uv run --with matplotlib python -m posext.eval.ruler_depth plot a.json b.json --out depth.png
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from posext.eval import ruler
from posext.utils import read_json

logger = logging.getLogger("posext.eval.ruler_depth")

VERSION = 1
SINGLE_ANSWER_TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
)
DEFAULT_BINS = 10
ERROR_KINDS = ("distractor", "query_key", "needle_key", "other_context", "hallucinated", "no_value", "unmatched")

# RULER niah.py: needle = "One of the special magic {type_needle_v} for {key} is: {value}."
NEEDLE_RE = re.compile(
    r"One of the special magic (?:numbers|uuids|words) for (?P<key>[^\n]+?) is: (?P<value>[^\s]+?)\.(?=\s|$)"
)
# RULER constants.py niah template: "... I will quiz you about the {type} afterwards.\n{context}\nWhat ..."
CONTEXT_START = "afterwards.\n"
CONTEXT_END = "\nWhat "
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


# ----------------------------------------------------------------------------------------
# Parsing and depth.


@dataclass(frozen=True)
class Needle:
    key: str
    value: str
    start: int  # character offset of the needle sentence in the prompt


def parse_needles(text: str) -> list[Needle]:
    """All needles in a RULER NIAH prompt, in order of appearance."""
    return [Needle(m["key"], m["value"], m.start()) for m in NEEDLE_RE.finditer(text)]


def context_span(text: str) -> tuple[int, int] | None:
    """Character span of the haystack (RULER preamble and question excluded), or None."""
    a = text.find(CONTEXT_START)
    b = text.rfind(CONTEXT_END)
    if a < 0 or b < 0 or b <= a:
        return None
    return a + len(CONTEXT_START), b


class DepthMeter:
    """Maps character offsets of one prompt to depth in [0, 1] within its context."""

    def __init__(self, text: str, span: tuple[int, int], tokenizer: Any | None = None) -> None:
        self.starts: list[int] | None = None
        if tokenizer is not None:
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            self.starts = [s for s, _ in enc["offset_mapping"]]
        self.lo = self._unit(span[0])
        # End: first token starting at or after the end of the context (one past its last token).
        self.hi = span[1] if self.starts is None else bisect.bisect_left(self.starts, span[1])

    def _unit(self, char: int) -> int:
        if self.starts is None:
            return char
        return max(bisect.bisect_right(self.starts, char) - 1, 0)  # token containing `char`

    def depth(self, char: int) -> float:
        width = max(self.hi - self.lo, 1)
        return min(max((self._unit(char) - self.lo) / width, 0.0), 1.0)


def bin_of(depth: float, bins: int) -> int:
    return min(int(depth * bins), bins - 1)


def value_pattern(gold: str) -> re.Pattern[str] | None:
    """Regex for values of the gold answer's type, or None when the type has no fixed shape."""
    if UUID_RE.fullmatch(gold):
        return UUID_RE
    if gold.isdigit():
        return re.compile(rf"(?<!\d)\d{{{len(gold)}}}(?!\d)")
    return None


def _find_value(text: str, value: str) -> int:
    """First case-insensitive occurrence of `value` not inside a longer alphanumeric run."""
    m = re.search(rf"(?<![0-9A-Za-z]){re.escape(value)}(?![0-9A-Za-z])", text, re.IGNORECASE)
    return m.start() if m else -1


# ----------------------------------------------------------------------------------------
# Per sample.


def analyze_sample(
    data_row: dict[str, Any],
    pred_row: dict[str, Any],
    *,
    tokenizer: Any | None = None,
    bins: int = DEFAULT_BINS,
) -> dict[str, Any]:
    """One prediction: gold depth, correctness, and (if wrong) what the answer was.

    Returns {"skip": reason} for samples outside the analysis (multi-answer, unparseable).
    """
    text, outputs = data_row["input"], data_row["outputs"]
    if len(outputs) != 1:
        return {"skip": "multi_answer"}
    gold = outputs[0]
    span = context_span(text)
    if span is None:
        return {"skip": "no_context_bounds"}
    needles = parse_needles(text)
    gold_ids = [i for i, n in enumerate(needles) if n.value == gold]
    if len(gold_ids) != 1:
        return {"skip": "no_gold_needle"}
    g = gold_ids[0]
    meter = DepthMeter(text, span, tokenizer)
    pred = ruler.postprocess_pred(pred_row["pred"])
    score = ruler.string_match_all([pred], [outputs])
    depths = [meter.depth(n.start) for n in needles]
    others = [i for i in range(len(needles)) if i != g]
    rec: dict[str, Any] = {
        "index": data_row["index"],
        "correct": score == 100.0,
        "gold_depth": depths[g],
        "gold_rank": g,
        "n_needles": len(needles),
        # Depth bins of this prompt's distractor needles (for the uniform-choice baseline).
        "distractor_bins": [0] * bins,
    }
    for i in others:
        rec["distractor_bins"][bin_of(depths[i], bins)] += 1
    if rec["correct"]:
        return rec

    # Earliest value-like thing in the prediction decides what the model answered.
    events: list[tuple[int, str, int | None, str]] = []
    values = {needles[i].value.lower(): i for i in others}
    for v, i in values.items():
        pos = _find_value(pred, v)
        if pos >= 0:
            events.append((pos, "distractor", i, needles[i].value))
    shape = value_pattern(gold)
    if shape is not None:
        keys = {n.key.lower() for n in needles}
        for m in shape.finditer(pred):
            got = m.group().lower()
            if got in values:
                continue
            if got == needles[g].key.lower():
                where = "query_key"
            elif got in keys:
                where = "needle_key"
            else:
                where = "other_context" if _find_value(text, m.group()) >= 0 else "hallucinated"
            events.append((m.start(), where, None, m.group()))
            break
    if not events:
        rec["error"] = {"kind": "no_value" if shape is not None else "unmatched"}
        return rec
    _, kind, src, value = min(events, key=lambda e: (e[0], e[1] != "distractor"))
    err: dict[str, Any] = {"kind": kind, "value": value}
    if src is not None:
        err.update({"source_depth": depths[src], "rank_offset": src - g, "depth_offset": depths[src] - depths[g]})
    rec["error"] = err
    return rec


# ----------------------------------------------------------------------------------------
# Aggregation.


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson score interval for k successes in n, in percent."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(100 * max(centre - half, 0.0), 2), round(100 * min(centre + half, 1.0), 2)


def rate(k: int, n: int) -> dict[str, Any]:
    """k of n as a percentage with its Wilson 95% interval."""
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 2) if n else None, "ci_low": lo, "ci_high": hi}


def summarize(samples: Sequence[dict[str, Any]], bins: int = DEFAULT_BINS) -> dict[str, Any]:
    """Accuracy by gold depth and the error breakdown for a set of analysed samples."""
    n_bin, k_bin = [0] * bins, [0] * bins
    for s in samples:
        b = bin_of(s["gold_depth"], bins)
        n_bin[b] += 1
        k_bin[b] += s["correct"]
    by_bin = [rate(k, n) for k, n in zip(k_bin, n_bin)]
    accuracy = {
        "overall": rate(sum(k_bin), sum(n_bin)),
        "n": n_bin,
        "correct": k_bin,
        "acc": [r["pct"] for r in by_bin],
        "ci_low": [r["ci_low"] for r in by_bin],
        "ci_high": [r["ci_high"] for r in by_bin],
    }

    wrong = [s for s in samples if not s["correct"]]
    kinds = Counter(s["error"]["kind"] for s in wrong)
    # Distractor statistics only over prompts that contain distractors.
    wrong_d = [s for s in wrong if s["n_needles"] > 1]
    copies = [s for s in wrong_d if s["error"]["kind"] == "distractor"]
    observed, expected = [0] * bins, [0.0] * bins
    for s in copies:
        observed[bin_of(s["error"]["source_depth"], bins)] += 1
        total = sum(s["distractor_bins"])
        for b, c in enumerate(s["distractor_bins"]):
            expected[b] += c / total
    offsets = Counter(s["error"]["rank_offset"] for s in copies)
    d_off = sorted(s["error"]["depth_offset"] for s in copies)
    n_copy = len(copies)
    errors = {
        "n_wrong": len(wrong),
        "kinds": {k: kinds.get(k, 0) for k in ERROR_KINDS},
        "kinds_pct": {k: round(100 * kinds.get(k, 0) / len(wrong), 2) if wrong else None for k in ERROR_KINDS},
        "distractor": {
            "n_wrong_with_distractors": len(wrong_d),
            "copy_rate": rate(n_copy, len(wrong_d)),
            "source_observed": observed,
            "source_uniform_expected": [round(x, 3) for x in expected],
            "first_bin_share": rate(observed[0], n_copy),
            "first_bin_expected_pct": round(100 * expected[0] / n_copy, 2) if n_copy else None,
            "last_bin_share": rate(observed[-1], n_copy),
            "last_bin_expected_pct": round(100 * expected[-1] / n_copy, 2) if n_copy else None,
            "adjacent_share": rate(sum(v for k, v in offsets.items() if abs(k) == 1), n_copy),
            "rank_offset": {str(k): offsets[k] for k in sorted(offsets)},
            "depth_offset_quartiles": (
                [round(x, 4) for x in statistics.quantiles(d_off, n=4, method="inclusive")]
                if len(d_off) >= 2 else ([round(d_off[0], 4)] * 3 if d_off else None)
            ),
        },
    }
    return {"n": len(samples), "accuracy": accuracy, "errors": errors}


# ----------------------------------------------------------------------------------------
# Whole prediction directory.


def analyze_predictions(
    pred_dir: Path,
    *,
    data_root: Path | None = None,
    tokenizer: Any | None = None,
    depth_unit: str = "tokens",
    tasks: Iterable[str] = SINGLE_ANSWER_TASKS,
    lengths: Iterable[int] = ruler.DEFAULT_LENGTHS,
    bins: int = DEFAULT_BINS,
    samples_out: Path | None = None,
) -> dict[str, Any]:
    """Depth analysis of every (length, task) prediction file in `pred_dir`.

    `data_root` defaults to the data cache of the tokenizer recorded in the predictions. With
    `depth_unit="tokens"` and no `tokenizer`, that tokenizer is loaded with AutoTokenizer.
    Missing prediction files are reported under `missing` (and `complete` is false).
    """
    if depth_unit not in ("tokens", "chars"):
        raise ValueError(f"depth_unit must be 'tokens' or 'chars', not {depth_unit!r}")
    tasks, lengths = tuple(tasks), tuple(lengths)
    by_length: dict[str, Any] = {}
    missing: list[str] = []
    skipped: Counter[str] = Counter()
    complete = True
    meta_seen: dict[str, set[Any]] = {"split": set(), "tokenizer": set(), "ruler_commit": set()}
    sample_lines: list[str] = []
    for length in lengths:
        pooled: list[dict[str, Any]] = []
        per_task: dict[str, Any] = {}
        for task in tasks:
            pf = ruler._pred_file(pred_dir, length, task)
            pmeta = read_json(ruler._meta_path(pf))
            if pmeta is None or not pf.exists():
                missing.append(f"{task}@{length}")
                complete = False
                continue
            for k, seen in meta_seen.items():
                seen.add(pmeta.get(k))
            tok_name = pmeta["tokenizer"]
            root = data_root or ruler.default_data_root(tok_name)
            rows, dmeta = ruler.load_ruler_data(root, task, length, pmeta["split"])
            if pmeta.get("data_sha256") and pmeta["data_sha256"] != dmeta["data_sha256"]:
                raise RuntimeError(f"{pf} was made from different data than {ruler.data_file(root, length, task, pmeta['split'])}")
            if not pmeta.get("data_sha256"):
                logger.warning("%s has no data checksum; joining on index only", pf)
            if depth_unit == "tokens" and tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(tok_name)
            data = {r["index"]: r for r in rows}
            preds = {r["index"]: r for r in ruler.read_jsonl(pf)}  # dedupe on index
            if len(preds) < pmeta.get("n_expected", len(preds)):
                complete = False
            samples = []
            for i in sorted(preds):
                if i not in data or data[i]["outputs"] != preds[i]["outputs"]:
                    raise RuntimeError(f"{pf}: sample {i} does not match the data file")
                rec = analyze_sample(data[i], preds[i], tokenizer=tokenizer if depth_unit == "tokens" else None,
                                     bins=bins)
                if "skip" in rec:
                    skipped[rec["skip"]] += 1
                    continue
                samples.append(rec)
                if samples_out is not None:
                    sample_lines.append(json.dumps({"length": length, "task": task, **rec}))
            if samples:
                per_task[task] = summarize(samples, bins)
                pooled += samples
        if pooled:
            by_length[str(length)] = {"pooled": summarize(pooled, bins), "tasks": per_task}

    if samples_out is not None:
        Path(samples_out).parent.mkdir(parents=True, exist_ok=True)
        Path(samples_out).write_text("".join(line + "\n" for line in sample_lines))

    def one(k: str) -> Any:
        vals = sorted(v for v in meta_seen[k] if v is not None)
        return vals[0] if len(vals) == 1 else vals

    return {
        "benchmark": "ruler_depth",
        "version": VERSION,
        "pred_dir": str(pred_dir),
        "split": one("split"),
        "tokenizer": one("tokenizer"),
        "ruler_commit": one("ruler_commit"),
        "depth_unit": depth_unit,
        "bins": bins,
        "tasks": list(tasks),
        "lengths": list(lengths),
        "headline": headline(by_length),
        "by_length": by_length,
        "skipped": dict(skipped),
        "missing": missing,
        "complete": complete,
    }


def headline(by_length: dict[str, Any]) -> dict[str, Any]:
    """Compact per-length numbers for tables and tracking (pooled over tasks)."""
    out = {}
    for L, block in by_length.items():
        p = block["pooled"]
        d = p["errors"]["distractor"]
        out[L] = {
            "acc": p["accuracy"]["overall"]["pct"],
            "acc_by_depth": p["accuracy"]["acc"],
            "n_wrong": p["errors"]["n_wrong"],
            "error_kinds_pct": p["errors"]["kinds_pct"],
            "distractor_copy_pct": d["copy_rate"]["pct"],
            "copy_last_bin_pct": d["last_bin_share"]["pct"],
            "copy_last_bin_expected_pct": d["last_bin_expected_pct"],
            "copy_adjacent_pct": d["adjacent_share"]["pct"],
        }
    return out


# ----------------------------------------------------------------------------------------
# Comparison table and plot.


def _label(res: dict[str, Any], path: Path) -> str:
    return res.get("tag") or path.stem.removeprefix("test_ruler_depth_")


def compare_table(results: Sequence[tuple[str, dict[str, Any]]], length: str) -> str:
    """Markdown table: accuracy by depth bin and error kinds, one row per model."""
    bins = results[0][1]["bins"]
    edges = [f"{round(100 * b / bins)}" for b in range(bins)]
    head = "| model | acc | " + " | ".join(f"{e}%" for e in edges) + " |"
    lines = [f"Accuracy by needle depth @ {length} (%, pooled single-answer NIAH tasks)", "", head,
             "|" + "---|" * (bins + 2)]
    for name, res in results:
        h = res["headline"].get(length)
        if h is None:
            lines.append(f"| {name} | - |" + " - |" * bins)
            continue
        cells = " | ".join("-" if a is None else f"{a:.0f}" for a in h["acc_by_depth"])
        lines.append(f"| {name} | {h['acc']:.1f} | {cells} |")
    lines += ["", f"Wrong answers @ {length} (% of wrong; copy stats over prompts with distractors)", "",
              ("| model | n wrong | distractor | repeats query key | other key | other ctx | halluc. | no value "
               "| copy from last bin (chance) | adjacent needle |"),
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, res in results:
        h = res["headline"].get(length)
        if h is None:
            continue
        k = h["error_kinds_pct"]

        def f(x: float | None) -> str:
            return "-" if x is None else f"{x:.0f}"

        lines.append(
            f"| {name} | {h['n_wrong']} | {f(k['distractor'])} | {f(k.get('query_key'))} | {f(k.get('needle_key'))} | "
            f"{f(k['other_context'])} | {f(k['hallucinated'])} | "
            f"{f(k['no_value'])} | {f(h['copy_last_bin_pct'])} ({f(h['copy_last_bin_expected_pct'])}) | "
            f"{f(h['copy_adjacent_pct'])} |"
        )
    return "\n".join(lines)


def plot(results: Sequence[tuple[str, dict[str, Any]]], out: Path) -> Path:
    """Per length: accuracy by depth (with Wilson bands) and distractor-copy source vs chance."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths = sorted({L for _, r in results for L in r["by_length"]}, key=int)
    fig, axes = plt.subplots(2, len(lengths), figsize=(4.2 * len(lengths), 7), squeeze=False)
    for j, L in enumerate(lengths):
        ax_a, ax_c = axes[0][j], axes[1][j]
        for name, res in results:
            block = res["by_length"].get(L)
            if block is None:
                continue
            bins = res["bins"]
            x = [(b + 0.5) / bins * 100 for b in range(bins)]
            acc = block["pooled"]["accuracy"]
            y = [float("nan") if a is None else a for a in acc["acc"]]
            line, = ax_a.plot(x, y, marker="o", label=name)
            lo = [float("nan") if a is None else a for a in acc["ci_low"]]
            hi = [float("nan") if a is None else a for a in acc["ci_high"]]
            ax_a.fill_between(x, lo, hi, alpha=0.15, color=line.get_color())
            d = block["pooled"]["errors"]["distractor"]
            n = sum(d["source_observed"])
            if n:
                ax_c.plot(x, [100 * o / n for o in d["source_observed"]], marker="o", color=line.get_color(),
                          label=f"{name} (n={n})")
                ax_c.plot(x, [100 * e / n for e in d["source_uniform_expected"]], ls=":", color=line.get_color())
        ax_a.set(title=f"{L}: accuracy by needle depth", xlabel="needle depth (%)", ylabel="accuracy (%)", ylim=(0, 100))
        ax_c.set(title=f"{L}: depth of copied distractor\n(dotted = uniform random distractor)",
                 xlabel="copied needle depth (%)", ylabel="% of distractor copies")
        ax_a.legend(fontsize=7)
        ax_c.legend(fontsize=7)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    return out


# ----------------------------------------------------------------------------------------
# CLI.


def _load(paths: Sequence[Path]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for p in paths:
        res = json.loads(Path(p).read_text())
        if res.get("benchmark") != "ruler_depth":
            raise SystemExit(f"{p} is not a ruler_depth result")
        out.append((_label(res, Path(p)), res))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("analyze", help="depth analysis of one prediction dir")
    sp.add_argument("--pred-dir", type=Path, required=True)
    sp.add_argument("--data-root", type=Path, default=None, help="default $POSEXT_DATA_CACHE/ruler/<tokenizer>")
    sp.add_argument("--tasks", default=",".join(SINGLE_ANSWER_TASKS))
    sp.add_argument("--lengths", default=",".join(map(str, ruler.DEFAULT_LENGTHS)))
    sp.add_argument("--bins", type=int, default=DEFAULT_BINS)
    sp.add_argument("--depth-unit", default="tokens", choices=("tokens", "chars"))
    sp.add_argument("--tag", default=None, help="model name stored in the result (tables, plots)")
    sp.add_argument("--out", type=Path, default=None)
    sp.add_argument("--samples-out", type=Path, default=None, help="per-sample jsonl")
    sp = sub.add_parser("compare", help="markdown table of several results")
    sp.add_argument("results", nargs="+", type=Path)
    sp.add_argument("--length", default=None, help="default: every length")
    sp = sub.add_parser("plot", help="plot several results (needs matplotlib)")
    sp.add_argument("results", nargs="+", type=Path)
    sp.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.cmd == "analyze":
        res = analyze_predictions(
            args.pred_dir, data_root=args.data_root, depth_unit=args.depth_unit,
            tasks=ruler._csv(args.tasks), lengths=ruler._lengths(args.lengths), bins=args.bins,
            samples_out=args.samples_out,
        )
        res["tag"] = args.tag or Path(args.pred_dir).name
        print(json.dumps(res["headline"], indent=2))
        if args.out:
            ruler._write_json(args.out, res)
            logger.info("Wrote %s", args.out)
    elif args.cmd == "compare":
        results = _load(args.results)
        lengths = [args.length] if args.length else sorted({L for _, r in results for L in r["headline"]}, key=int)
        print("\n\n".join(compare_table(results, L) for L in lengths))
    else:
        print(plot(_load(args.results), args.out))


if __name__ == "__main__":
    main()
