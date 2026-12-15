"""Short-context retention eval (posext.eval.shortctx): task specs, group pooling, resume/merge.

lm-eval itself is faked (its output layout: `results`, `group_subtasks`, `n-samples`), so these
run offline on CPU. A real end-to-end run: `--pos-mode none --tasks mmlu_continuation:5 --limit 2`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from posext.eval import shortctx as sc


def test_parse_task_specs() -> None:
    assert sc.parse_task_specs("mmlu_continuation:5,piqa") == [("mmlu_continuation", 5), ("piqa", None)]
    assert sc.parse_task_specs("a:0+b:5") == [("a", 0), ("b", 5)]  # pipeline form (qsub -v)
    assert sc.parse_task_specs(",".join(sc.TASKS))[0] == ("mmlu_continuation", 5)
    with pytest.raises(ValueError):
        sc.parse_task_specs("piqa:0,piqa:5")


def _fake_mmlu() -> dict:
    """Two categories, three leaf subjects; lm-eval's own group rows carry acc only."""
    leaf = {
        "s1": (0.50, 0.60, 100), "s2": (0.30, 0.40, 300),  # stem
        "h1": (0.70, 0.80, 200),  # humanities
    }
    results = {t: {"acc,none": a, "acc_stderr,none": 0.01, "acc_norm,none": an,
                   "acc_norm_stderr,none": 0.02, "alias": t} for t, (a, an, _) in leaf.items()}
    results["mmlu_continuation"] = {"acc,none": 0.0, "alias": "mmlu"}  # ignored: recomputed
    return {
        "results": results,
        "group_subtasks": {"mmlu_continuation": ["stem", "humanities"], "stem": ["s1", "s2"], "humanities": ["h1"]},
        "n-samples": {t: {"original": n, "effective": n} for t, (_, _, n) in leaf.items()},
    }


def test_summarize_group_pools_by_size() -> None:
    row = sc.summarize(_fake_mmlu(), "mmlu_continuation")
    assert row["n"] == 600 and row["n_subtasks"] == 3
    assert row["acc"] == pytest.approx((0.5 * 100 + 0.3 * 300 + 0.7 * 200) / 600)
    assert row["acc_norm"] == pytest.approx((0.6 * 100 + 0.4 * 300 + 0.8 * 200) / 600)
    assert row["acc_norm_stderr"] == pytest.approx(math.sqrt((100**2 + 300**2 + 200**2) * 0.02**2) / 600)
    assert row["subgroups"]["stem"]["acc"] == pytest.approx(0.35) and row["subgroups"]["stem"]["n"] == 400
    assert row["subgroups"]["humanities"]["acc_norm"] == pytest.approx(0.8)


def test_summarize_plain_task() -> None:
    res = {"results": {"piqa": {"acc,none": 0.7, "acc_stderr,none": 0.01, "acc_norm,none": 0.72,
                                "acc_norm_stderr,none": 0.01}},
           "n-samples": {"piqa": {"original": 1838, "effective": 1838}}}
    row = sc.summarize(res, "piqa")
    assert row == {"n": 1838, "acc": 0.7, "acc_stderr": 0.01, "acc_norm": 0.72, "acc_norm_stderr": 0.01}


def _fake_evaluate(calls: list):
    def evaluate(*, model, tasks, num_fewshot, limit, log_samples):
        calls.append((tuple(tasks), num_fewshot))
        res = {"results": {}, "group_subtasks": {}, "n-samples": {}}
        for t in tasks:
            if t == "mmlu_continuation":
                fake = _fake_mmlu()
                for k, part in res.items():
                    part.update(fake[k])
            else:
                res["results"][t] = {"acc,none": 0.6, "acc_stderr,none": 0.01,
                                     "acc_norm,none": 0.65, "acc_norm_stderr,none": 0.01}
                res["n-samples"][t] = {"original": 10, "effective": 10}
        return res
    return evaluate


def test_main_groups_by_shots_and_merges(tmp_path: Path) -> None:
    out = tmp_path / "sc.json"
    calls: list = []
    loads: list = []
    argv = ["--pos-mode", "none", "--tasks", "mmlu_continuation:5,piqa:0,arc_easy:0", "--out", str(out)]
    res = sc.main(argv, evaluate=_fake_evaluate(calls), load=lambda a: loads.append(a) or object())
    assert sorted(calls) == [(("mmlu_continuation",), 5), (("piqa", "arc_easy"), 0)]
    saved = json.loads(out.read_text())
    assert saved == res and saved["source"] == {"mode": "none"} and saved["headline_metric"] == "acc_norm"
    assert saved["tasks"]["mmlu_continuation"]["num_fewshot"] == 5
    assert saved["tasks"]["mmlu_continuation"]["acc_norm"] == pytest.approx(340 / 600)
    # Same model, more tasks: only the missing one runs; the earlier ones are kept.
    calls.clear()
    sc.main([*argv[:2], "--tasks", "piqa:0,hellaswag:0", "--out", str(out)],
            evaluate=_fake_evaluate(calls), load=lambda a: object())
    assert calls == [(("hellaswag",), 0)]
    assert set(json.loads(out.read_text())["tasks"]) == {"mmlu_continuation", "piqa", "arc_easy", "hellaswag"}
    # Nothing missing: no model load at all.
    loads.clear()
    sc.main(argv, evaluate=_fake_evaluate(calls), load=lambda a: loads.append(a) or object())
    assert loads == []
    # A different shot count is a different result: re-run.
    calls.clear()
    sc.main([*argv[:2], "--tasks", "piqa:5", "--out", str(out)], evaluate=_fake_evaluate(calls), load=lambda a: object())
    assert calls == [(("piqa",), 5)]


def test_main_refuses_other_model_or_limit(tmp_path: Path) -> None:
    out = tmp_path / "sc.json"
    sc.main(["--pos-mode", "none", "--tasks", "piqa:0", "--out", str(out)],
            evaluate=_fake_evaluate([]), load=lambda a: object())
    with pytest.raises(SystemExit, match="holds results"):
        sc.main(["--pos-mode", "pi", "--tasks", "arc_easy:0", "--out", str(out)],
                evaluate=_fake_evaluate([]), load=lambda a: object())
    with pytest.raises(SystemExit, match="limit"):
        sc.main(["--pos-mode", "none", "--tasks", "arc_easy:0", "--limit", "2", "--out", str(out)],
                evaluate=_fake_evaluate([]), load=lambda a: object())


def test_missing_task_result_raises() -> None:
    def evaluate(**kw):
        return {"results": {}, "group_subtasks": {}, "n-samples": {}}

    with pytest.raises(RuntimeError, match="no result"):
        sc.evaluate_tasks(object(), [("piqa", 0)], evaluate=evaluate)
