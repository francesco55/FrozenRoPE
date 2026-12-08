"""Depth analysis of passkey results (no model, no GPU): reads `test_passkey_*.json` details.

Per model: accuracy by length x depth (Wilson 95% intervals), where the failures fall (share
of all wrong answers per length / depth cell), and what each wrong answer is. The passkey prompt
has a single key and no numbers in the filler, so a wrong answer cannot copy a distractor; it is
classified by the first digit run in the generation:

- `near_miss`: a digit run within edit distance 2 of the key (not equal to it), with a subtype:
  `dropped_digit` (the key minus one digit), `added_digit` (the key plus one digit),
  `substituted` (same length, one digit differs), `fragment` (2+ consecutive digits of the key,
  more than 2 digits missing: "24" for 70124), `other` (distance 2).
- `other_number`: a digit run farther from the key.
- `filler`: no digits, and the generation repeats the haystack filler ("The grass is green ...",
  including broken pieces of it such as ". There. There. The.").
- `other_text`: no digits, no filler (prose, empty, repetition of the question ...).

Generations are the first 200 characters of a 16-token greedy answer, as saved by passkey.py.

Models with no wrong answers are reported as `all_correct` and not analysed further (`--all`
keeps them in the tables).

Usage:
    uv run python -m posext.eval.passkey_depth analyze results/sweeps/*/test_passkey_*.json \\
        --out-dir results/depth/passkey [--all]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from posext.eval.ruler_depth import wilson

VERSION = 1
KINDS = ("near_miss", "other_number", "filler", "other_text")
NEAR_SUBTYPES = ("dropped_digit", "added_digit", "substituted", "fragment", "other")
DIGITS_RE = re.compile(r"\d+")
# Words of both prompt versions' filler (passkey.FILLER / STANDARD_FILLER).
FILLER_RE = re.compile(
    r"grass is green|sky is blue|sun is yellow|here we go|there and back again|summer days|soft and warm"
    r"|\b(?:grass|green|sky|blue|sun|yellow)\b"
    r"|^\W*(?:the\W+)?there\W+there\b",  # broken "There and back again" (". There. There. The.")
    re.IGNORECASE,
)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def classify(key: str, generation: str) -> dict[str, Any]:
    """Kind of a wrong passkey answer (see module docstring)."""
    m = DIGITS_RE.search(generation)
    if m is None:
        return {"kind": "filler" if FILLER_RE.search(generation) else "other_text"}
    got = m.group()
    d = edit_distance(got, key)
    if got == key:  # key glued to letters ("a23456"): not a whole-number match
        return {"kind": "near_miss", "subtype": "other", "value": got}
    if key in got:  # key glued to more digits ("123456" for "23456")
        return {"kind": "near_miss", "subtype": "added_digit", "value": got}
    if d > 2:
        if len(got) >= 2 and got in key:  # part of the key ("24" for 70124)
            return {"kind": "near_miss", "subtype": "fragment", "value": got}
        return {"kind": "other_number", "value": got}
    if d == 1 and len(got) == len(key) - 1:
        sub = "dropped_digit"
    elif d == 1 and len(got) == len(key) + 1:
        sub = "added_digit"
    elif d == 1:
        sub = "substituted"
    else:
        sub = "other"
    return {"kind": "near_miss", "subtype": sub, "value": got}


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 2) if n else None, "ci_low": lo, "ci_high": hi}


def analyze(result: dict[str, Any], *, max_examples: int = 3) -> dict[str, Any]:
    """Depth analysis of one passkey result dict (needs `details`)."""
    rows = result.get("details")
    if not rows:
        raise ValueError("passkey result has no per-prompt `details`")
    lengths = sorted({r["length"] for r in rows})
    depths = sorted({r["depth"] for r in rows})
    wrong = [r for r in rows if not r["ok"]]
    n_wrong = len(wrong)
    out: dict[str, Any] = {
        "benchmark": "passkey_depth",
        "version": VERSION,
        "seed": result.get("seed"),
        "prompt_version": result.get("prompt_version"),
        "n": len(rows),
        "accuracy": _rate(len(rows) - n_wrong, len(rows)),
        "n_wrong": n_wrong,
        "status": "all_correct" if n_wrong == 0 else ("all_wrong" if n_wrong == len(rows) else "mixed"),
        "lengths": lengths,
        "depths": depths,
    }
    classified = [(r, classify(r["key"], r["generation"])) for r in wrong]

    def kinds_of(sel: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, int]:
        c = Counter(e["kind"] for _, e in sel)
        return {k: c.get(k, 0) for k in KINDS}

    cells = []
    for L in lengths:
        for dp in depths:
            cell = [r for r in rows if r["length"] == L and r["depth"] == dp]
            cw = [(r, e) for r, e in classified if r["length"] == L and r["depth"] == dp]
            k = len(cell) - len(cw)
            cells.append({
                "length": L, "depth": dp, **_rate(k, len(cell)),
                "n_wrong": len(cw),
                "share_of_wrong_pct": round(100 * len(cw) / n_wrong, 2) if n_wrong else None,
                "status": "all_correct" if not cw else ("all_wrong" if k == 0 else "mixed"),
                "kinds": kinds_of(cw),
            })
    out["cells"] = cells

    def margin(field: str, values: list[Any]) -> dict[str, Any]:
        res = {}
        for v in values:
            cell = [r for r in rows if r[field] == v]
            cw = [(r, e) for r, e in classified if r[field] == v]
            res[str(v)] = {**_rate(len(cell) - len(cw), len(cell)), "n_wrong": len(cw),
                           "share_of_wrong_pct": round(100 * len(cw) / n_wrong, 2) if n_wrong else None,
                           "kinds": kinds_of(cw)}
        return res

    out["by_length"] = margin("length", lengths)
    out["by_depth"] = margin("depth", depths)
    kinds = kinds_of(classified)
    subs = Counter(e["subtype"] for _, e in classified if e["kind"] == "near_miss")
    out["errors"] = {
        "kinds": kinds,
        "kinds_pct": {k: round(100 * v / n_wrong, 2) if n_wrong else None for k, v in kinds.items()},
        "near_miss_subtypes": {s: subs.get(s, 0) for s in NEAR_SUBTYPES},
        "examples": {
            k: [{"length": r["length"], "depth": r["depth"], "key": r["key"], "generation": r["generation"][:80]}
                for r, e in classified if e["kind"] == k][:max_examples]
            for k in KINDS
        },
    }
    return out


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.0f}"


def report(results: list[tuple[str, dict[str, Any]]]) -> str:
    """Markdown: accuracy grid, failure location and wrong-answer kinds per model."""
    lines = ["# Passkey depth analysis", ""]
    skipped = [n for n, r in results if r["status"] == "all_correct"]
    if skipped:
        lines += [f"All correct (not analysed): {', '.join(skipped)}", ""]
    rows = [(n, r) for n, r in results if r["status"] != "all_correct"]
    if not rows:
        return "\n".join(lines)
    lines += ["## Wrong-answer kinds (% of wrong)", "",
              ("| model | status | acc % | n wrong | near miss | other number | filler | other text "
              "| near-miss subtypes (drop/add/subst/fragment/other) |"),
              "|---|---|---|---|---|---|---|---|---|"]
    for n, r in rows:
        k, s = r["errors"]["kinds_pct"], r["errors"]["near_miss_subtypes"]
        lines.append(f"| {n} | {r['status']} | {r['accuracy']['pct']:.1f} | {r['n_wrong']} | {_fmt(k['near_miss'])} | "
                     f"{_fmt(k['other_number'])} | {_fmt(k['filler'])} | {_fmt(k['other_text'])} | "
                     f"{s['dropped_digit']}/{s['added_digit']}/{s['substituted']}/{s['fragment']}/{s['other']} |")
    for n, r in rows:
        depths = r["depths"]
        lines += ["", f"## {n} ({r['status']}, {r['n_wrong']} wrong of {r['n']})", "",
                  ("Accuracy % [95% CI] by length x depth; then wrong count and its kinds "
                  "(near miss / other number / filler / other text)."), "",
                  "| length | " + " | ".join(f"depth {d:g}" for d in depths) + " | all depths |",
                  "|---|" + "---|" * (len(depths) + 1)]
        for L in r["lengths"]:
            cells = [c for c in r["cells"] if c["length"] == L]
            m = r["by_length"][str(L)]
            fmt = [f"{c['pct']:.0f} [{c['ci_low']:.0f}-{c['ci_high']:.0f}]" for c in cells]
            lines.append(f"| {L} | " + " | ".join(fmt) + f" | {m['pct']:.0f} |")
        lines += ["", "| length | " + " | ".join(f"depth {d:g}" for d in depths) + " | share of wrong |",
                  "|---|" + "---|" * (len(depths) + 1)]
        for L in r["lengths"]:
            cells = [c for c in r["cells"] if c["length"] == L]
            fmt = []
            for c in cells:
                kk = c["kinds"]
                fmt.append(f"{c['n_wrong']} ({kk['near_miss']}/{kk['other_number']}/{kk['filler']}/{kk['other_text']})"
                           if c["n_wrong"] else "0")
            lines.append(f"| {L} | " + " | ".join(fmt) + f" | {_fmt(r['by_length'][str(L)]['share_of_wrong_pct'])}% |")
        lines.append("| share of wrong | " + " | ".join(
            f"{_fmt(r['by_depth'][str(d)]['share_of_wrong_pct'])}%" for d in depths) + " | 100% |")
        ex = r["errors"]["examples"]
        for kind in KINDS:
            for e in ex[kind][:2]:
                gen = e["generation"].replace("\n", "\\n").replace("|", "/")
                lines.append(f"\n- {kind} @ {e['length']}, depth {e['depth']:g}: key {e['key']} -> `{gen}`")
    return "\n".join(lines) + "\n"


def model_name(path: Path) -> str:
    """`results/sweeps/<sweep>/test_passkey_<variant>.json` -> `<sweep>`."""
    return path.parent.name


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("analyze")
    sp.add_argument("results", nargs="+", type=Path)
    sp.add_argument("--out-dir", type=Path, required=True)
    sp.add_argument("--all", action="store_true", help="keep all-correct models in the report")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for path in args.results:
        res = analyze(json.loads(path.read_text()))
        res["source"] = str(path)
        name = model_name(path)
        (args.out_dir / f"passkey_depth_{name}.json").write_text(json.dumps(res, indent=2))
        if res["status"] != "all_correct" or args.all:
            done.append((name, res))
        else:
            done.append((name, {"status": "all_correct"}))
    text = report(done)
    (args.out_dir / "passkey_depth.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
