"""Short-context retention: MMLU (+ HellaSwag, ARC-Easy, PIQA) via lm-evaluation-harness.

A forgetting check at native length (prompts are ~1k tokens, inside L = 4096), not a
context-extension result: frozen positional-only arms keep their knowledge by construction,
so this matters mostly for RQ4 (LoRA, full fine-tuning), where PG-19 PPL@4k cannot see
knowledge loss (it is the training domain) and RULER@4k does not test knowledge.

Format: MMLU in cloze form (`mmlu_continuation`: "Question: ...\\nAnswer: <choice text>"), the
form OLMo 2 uses for small models (the A/B/C/D letter form sits near chance at 1B). Headline
metric `acc_norm` (length-normalized log-likelihood, OLMES's "char" normalization for these
four tasks); `acc` is kept too. lm-eval's MMLU group aggregates `acc` only, so group scores
are recomputed here as size-weighted means over the subtasks (same weighting as lm-eval).

The model is passed to lm-eval as an in-memory object loaded like every other eval
(`posext.eval.common.load_eval_model`: positional, LoRA and full fine-tuning runs, or a
training-free `--pos-mode`), so no full-model export is needed.

    uv sync --extra eval   (RQ4 LoRA runs: uv sync --extra eval --extra lora)
    uv run python -m posext.eval.shortctx --download-only               # login node: fetch datasets
    uv run python -m posext.eval.shortctx --pos-mode none --out results/shortctx_none.json
    uv run python -m posext.eval.shortctx --run outputs/sweeps/<s>/runs/<v> --out ...
    uv run python -m posext.eval.shortctx --pos-mode none --tasks mmlu_continuation:5 --limit 2  # smoke

Re-running with the same `--out` adds only the tasks it does not have yet (same model only).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

from posext.eval.common import add_model_args, load_eval_model, model_source

logger = logging.getLogger("posext.eval.shortctx")

# name:num_fewshot. MMLU 5-shot is the standard setting (YaRN / Open LLM Leaderboard, OLMES);
# the other three at lm-eval's default 0-shot.
TASKS = ("mmlu_continuation:5", "hellaswag:0", "arc_easy:0", "piqa:0")
HEADLINE_METRIC = "acc_norm"
METRICS = ("acc", "acc_norm")
# Native context: every prompt here fits; truncation (if ever) happens at the same length for all arms.
MAX_LENGTH = 4096


def parse_task_specs(spec: str) -> list[tuple[str, int | None]]:
    """'mmlu_continuation:5,piqa' -> [('mmlu_continuation', 5), ('piqa', None)] (None: lm-eval default).

    `+` also separates (the pipeline passes tasks through `qsub -v`, where commas are not allowed).
    """
    out: list[tuple[str, int | None]] = []
    for item in (s.strip() for s in spec.replace("+", ",").split(",")):
        if not item:
            continue
        name, _, shots = item.partition(":")
        out.append((name, int(shots) if shots else None))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"task listed twice: {spec!r}")
    return out


def _leaves(task: str, group_subtasks: dict[str, list[str]]) -> list[str]:
    """Leaf tasks under `task` (itself if it is not a group)."""
    if task not in group_subtasks:
        return [task]
    return [leaf for sub in group_subtasks[task] for leaf in _leaves(sub, group_subtasks)]


def summarize(results: dict[str, Any], task: str) -> dict[str, Any]:
    """Scores of one requested task (or group) from lm-eval's `simple_evaluate` output.

    Groups: size-weighted mean over leaf subtasks for each metric, stderr pooled as
    sqrt(sum n_i^2 se_i^2) / N; also one entry per direct subgroup (MMLU's 4 categories).
    """
    per_task = results.get("results", {})
    group_subtasks = results.get("group_subtasks", {})
    n_samples = results.get("n-samples", {})

    def pooled(leaves: list[str]) -> dict[str, Any]:
        sizes = {t: int(n_samples.get(t, {}).get("effective", 0)) for t in leaves}
        total = sum(sizes.values())
        row: dict[str, Any] = {"n": total}
        for m in METRICS:
            vals = [(per_task[t].get(f"{m},none"), per_task[t].get(f"{m}_stderr,none"), sizes[t])
                    for t in leaves if t in per_task]
            if not vals or total == 0 or any(v is None for v, _, _ in vals):
                continue
            row[m] = sum(v * n for v, _, n in vals) / total
            ses = [se for _, se, _ in vals]
            if all(isinstance(se, (int, float)) for se in ses):
                row[f"{m}_stderr"] = math.sqrt(sum((n * se) ** 2 for (_, se, n) in vals)) / total
        return row

    out = pooled(_leaves(task, group_subtasks))
    if task in group_subtasks:
        subs = {s: pooled(_leaves(s, group_subtasks)) for s in group_subtasks[task] if s in group_subtasks}
        if subs:
            out["subgroups"] = subs
        out["n_subtasks"] = len(_leaves(task, group_subtasks))
    return out


def build_lm(model: Any, tokenizer: Any, *, batch_size: int | str, max_length: int = MAX_LENGTH) -> Any:
    """lm-eval HFLM around an already-loaded model."""
    from lm_eval.models.huggingface import HFLM

    return HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, max_length=max_length)


def evaluate_tasks(lm: Any, specs: list[tuple[str, int | None]], *, limit: int | None = None,
                   evaluate: Any = None) -> dict[str, dict[str, Any]]:
    """Run each task (one `simple_evaluate` call per distinct shot count) and summarize."""
    if evaluate is None:
        from lm_eval import evaluator

        evaluate = evaluator.simple_evaluate
    by_shots: dict[int | None, list[str]] = {}
    for name, shots in specs:
        by_shots.setdefault(shots, []).append(name)
    scores: dict[str, dict[str, Any]] = {}
    for shots, names in by_shots.items():
        logger.info("lm-eval: %s (num_fewshot=%s, limit=%s)", names, shots, limit)
        res = evaluate(model=lm, tasks=names, num_fewshot=shots, limit=limit, log_samples=False)
        for name in names:
            scores[name] = {**summarize(res, name), "num_fewshot": shots}
            if name not in res.get("results", {}) and name not in res.get("group_subtasks", {}):
                raise RuntimeError(f"lm-eval returned no result for {name}")
    return scores


def download_tasks(specs: list[tuple[str, int | None]]) -> None:
    """Fetch the task datasets into the HF cache (run on a login node with internet)."""
    from lm_eval.tasks import TaskManager, get_task_dict

    get_task_dict([name for name, _ in specs], TaskManager())
    logger.info("Datasets cached for %s", [name for name, _ in specs])


def tokenizer_name(args: argparse.Namespace) -> str:
    """The base model's tokenizer (a run's `positional_config.json` names its base model)."""
    if args.run:
        from posext.models.build import read_positional_config

        return read_positional_config(args.run)["base_model"]
    return args.model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    p.add_argument("--tasks", default=",".join(TASKS), help="comma list of task[:num_fewshot]")
    p.add_argument("--batch-size", default="16", help="int, or lm-eval's 'auto'")
    p.add_argument("--max-length", type=int, default=MAX_LENGTH)
    p.add_argument("--limit", type=int, default=None, help="examples per (sub)task: smoke runs only")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--download-only", action="store_true", help="fetch datasets, evaluate nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, evaluate: Any = None, load: Any = None) -> dict[str, Any] | None:
    """Entry point (`evaluate` / `load` are injectable for tests)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    specs = parse_task_specs(args.tasks)
    if args.download_only:
        download_tasks(specs)
        return None

    source = model_source(args)
    previous: dict[str, Any] = {}
    if args.out and args.out.is_file():
        previous = json.loads(args.out.read_text())
        if previous.get("source") != source:
            raise SystemExit(f"{args.out} holds results for {previous.get('source')!r}, not {source!r}")
        if previous.get("limit") != args.limit or previous.get("max_length") != args.max_length:
            raise SystemExit(f"{args.out} was written with other limit/max_length: use another --out")
    done = previous.get("tasks", {})
    todo = [(n, s) for n, s in specs if not (n in done and done[n].get("num_fewshot") == s)]
    if not todo:
        logger.info("All tasks already in %s", args.out)
        return previous

    if load is None:
        from transformers import AutoTokenizer

        model = load_eval_model(args)
        lm = build_lm(model, AutoTokenizer.from_pretrained(tokenizer_name(args)),
                      batch_size=int(args.batch_size) if args.batch_size.isdigit() else args.batch_size,
                      max_length=args.max_length)
    else:
        lm = load(args)
    scores = evaluate_tasks(lm, todo, limit=args.limit, evaluate=evaluate)

    try:
        from importlib.metadata import version

        lm_eval_version = version("lm-eval")
    except Exception:  # noqa: BLE001
        lm_eval_version = None
    results = {
        "source": source,
        "tasks": {**done, **scores},
        "headline_metric": HEADLINE_METRIC,
        "max_length": args.max_length,
        "limit": args.limit,
        "lm_eval_version": lm_eval_version,
    }
    for name, row in scores.items():
        m = row.get(HEADLINE_METRIC, row.get("acc"))
        logger.info("%s (%s-shot): %s=%.4f  n=%d", name, row["num_fewshot"], HEADLINE_METRIC, m, row["n"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2))
        tmp.replace(args.out)
    print(json.dumps({k: {m: v.get(m) for m in (*METRICS, "n")} for k, v in results["tasks"].items()}, indent=2))
    return results


if __name__ == "__main__":
    main()
