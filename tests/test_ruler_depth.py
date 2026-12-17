"""RULER depth analysis (posext/eval/ruler_depth.py): parsing, depth, error kinds, aggregation, files."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from posext.eval import ruler
from posext.eval import ruler_depth as rd

PRE = "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the number afterwards.\n"


def needle(key: str, value: str) -> str:
    return f"One of the special magic numbers for {key} is: {value}."


def prompt(lines: list[str], key: str = "k-gold") -> str:
    return PRE + "\n".join(lines) + f"\nWhat is the special magic number for {key} mentioned in the provided text?"


FILL = "The grass is green."


def haystack(n: int, needles: dict[int, str]) -> list[str]:
    """n lines of filler with needles at the given line numbers."""
    return [needles.get(i, FILL) for i in range(n)]


class WordTokenizer:
    """Whitespace tokenizer with HF-style offset mapping."""

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


def row(text: str, outputs: list[str], index: int = 0) -> dict:
    return {"index": index, "input": text, "outputs": outputs, "length": 100}


def pred(text: str, outputs: list[str], index: int = 0) -> dict:
    return {"index": index, "pred": text, "outputs": outputs}


# ------------------------------------------------------------------------- parsing and depth


def test_parse_needles_and_context() -> None:
    text = prompt(haystack(4, {1: needle("k-gold", "1234567"), 3: needle("a-b", "7654321")}))
    ns = rd.parse_needles(text)
    assert [(n.key, n.value) for n in ns] == [("k-gold", "1234567"), ("a-b", "7654321")]
    a, b = rd.context_span(text)
    assert text[a:].startswith(FILL) and text[b:].startswith("\nWhat is")
    uuid = "448aaa9e-66b2-4c5b-90c1-87fcce177b4e"
    assert rd.parse_needles(f"One of the special magic uuids for {uuid} is: {uuid}.\n")[0].value == uuid
    assert rd.context_span("no template here") is None


@pytest.mark.parametrize("unit", ["chars", "tokens"])
def test_gold_depth_is_relative_to_context(unit: str) -> None:
    # Needle at line 5 of 10 lines; preamble and question excluded from the denominator.
    lines = haystack(10, {5: needle("k-gold", "1234567")})
    text = prompt(lines)
    tok = WordTokenizer() if unit == "tokens" else None
    rec = rd.analyze_sample(row(text, ["1234567"]), pred(" 1234567.", ["1234567"]), tokenizer=tok)
    assert rec["correct"] is True
    if unit == "chars":
        expected = len("\n".join(lines[:5]) + "\n") / len("\n".join(lines))
    else:
        n_words = [len(x.split()) for x in lines]
        expected = sum(n_words[:5]) / sum(n_words)
    assert rec["gold_depth"] == pytest.approx(expected)
    # First and last line map to the ends.
    first = rd.analyze_sample(row(prompt(haystack(10, {0: needle("k-gold", "1234567")})), ["1234567"]),
                              pred("1234567", ["1234567"]), tokenizer=tok)
    assert first["gold_depth"] == 0.0
    assert rd.bin_of(1.0, 10) == 9 and rd.bin_of(0.0, 10) == 0 and rd.bin_of(0.35, 10) == 3


# ------------------------------------------------------------------------- error kinds


def _multi(pred_text: str, extra: str = "") -> dict:
    lines = haystack(10, {2: needle("k-x", "1111111"), 4: needle("k-gold", "1234567"),
                          5: needle("k-y", "2222222"), 9: needle("k-z", "3333333")})
    if extra:
        lines[7] = extra
    text = prompt(lines)
    return rd.analyze_sample(row(text, ["1234567"]), pred(pred_text, ["1234567"]))


def test_distractor_copy_records_source() -> None:
    rec = _multi(" 2222222.")
    assert rec["correct"] is False and rec["n_needles"] == 4 and rec["gold_rank"] == 1
    err = rec["error"]
    assert err["kind"] == "distractor" and err["value"] == "2222222" and err["rank_offset"] == 1
    assert err["depth_offset"] > 0 and err["source_depth"] > rec["gold_depth"]
    assert sum(rec["distractor_bins"]) == 3
    assert _multi(" 1111111")["error"]["rank_offset"] == -1
    assert _multi("3333333")["error"]["rank_offset"] == 2


def test_first_value_in_prediction_decides() -> None:
    assert _multi(" 3333333, or maybe 2222222")["error"]["value"] == "3333333"
    assert _multi(" 9999999 then 2222222")["error"]["kind"] == "hallucinated"


def test_other_context_hallucinated_no_value() -> None:
    assert _multi(" 5555555", extra="Call 5555555 now.")["error"]["kind"] == "other_context"
    assert _multi(" 9999999")["error"] == {"kind": "hallucinated", "value": "9999999"}
    assert _multi(" the number of the number")["error"] == {"kind": "no_value"}
    # A longer digit run is not a copy of a 7-digit value, and not value-shaped.
    assert _multi(" 22222220")["error"]["kind"] == "no_value"
    # Truncated copy of the gold: wrong, but not a value of the right shape.
    assert _multi(" 12345")["error"]["kind"] == "no_value"


def test_uuid_and_word_values() -> None:
    g, d = "448aaa9e-66b2-4c5b-90c1-87fcce177b4e", "7fd255ee-ac48-4366-a8bd-80d7cb881c32"
    lines = [f"One of the special magic uuids for k-gold is: {g}.", f"One of the special magic uuids for k2 is: {d}."]
    text = prompt(lines)
    assert rd.analyze_sample(row(text, [g]), pred(f": {d.upper()}.", [g]))["error"]["kind"] == "distractor"
    assert rd.analyze_sample(row(text, [g]), pred(f": {g}.", [g]))["correct"] is True
    # multikey_3: keys are UUIDs too; repeating a key is its own error kind.
    q, k2 = "703e957f-35ab-4466-b557-8b00f166cdcf", "cbb02a8b-d908-4121-91a7-ba2011b461e9"
    keyed = prompt([f"One of the special magic uuids for {q} is: {g}.", f"One of the special magic uuids for {k2} is: {d}."],
                   key=q)
    assert rd.analyze_sample(row(keyed, [g]), pred(f": {q}.", [g]))["error"]["kind"] == "query_key"
    assert rd.analyze_sample(row(keyed, [g]), pred(f": {k2}.", [g]))["error"]["kind"] == "needle_key"
    assert rd.analyze_sample(row(keyed, [g]), pred(f": {d}.", [g]))["error"]["kind"] == "distractor"
    hall = "00000000-0000-0000-0000-000000000000"
    assert rd.analyze_sample(row(text, [g]), pred(hall, [g]))["error"]["kind"] == "hallucinated"
    words = prompt(["One of the special magic words for k-gold is: apple.", "One of the special magic words for b is: pear."])
    assert rd.analyze_sample(row(words, ["apple"]), pred("pear", ["apple"]))["error"]["kind"] == "distractor"
    assert rd.analyze_sample(row(words, ["apple"]), pred("plum", ["apple"]))["error"]["kind"] == "unmatched"


def test_skips() -> None:
    text = prompt(haystack(3, {1: needle("k-gold", "1234567")}))
    assert rd.analyze_sample(row(text, ["1", "2"]), pred("x", ["1", "2"])) == {"skip": "multi_answer"}
    assert rd.analyze_sample(row(text, ["7777777"]), pred("x", ["7777777"])) == {"skip": "no_gold_needle"}
    assert rd.analyze_sample(row("plain text", ["1"]), pred("x", ["1"])) == {"skip": "no_context_bounds"}


# ------------------------------------------------------------------------- aggregation


def test_wilson_reference_values() -> None:
    assert rd.wilson(0, 10) == (0.0, 27.75)
    assert rd.wilson(5, 10) == (23.66, 76.34)
    assert rd.wilson(10, 10) == (72.25, 100.0)
    assert rd.wilson(0, 0) == (None, None)


def test_summarize() -> None:
    recs = [_multi(" 1234567"), _multi(" 2222222"), _multi(" 3333333"), _multi(" nothing"), _multi(" 9999999")]
    s = rd.summarize(recs, bins=10)
    acc = s["accuracy"]
    assert s["n"] == 5 and acc["overall"]["k"] == 1 and sum(acc["n"]) == 5
    gold_bin = rd.bin_of(recs[0]["gold_depth"], 10)
    assert acc["n"][gold_bin] == 5 and acc["acc"][gold_bin] == 20.0
    assert all(a is None for i, a in enumerate(acc["acc"]) if i != gold_bin)
    e = s["errors"]
    assert e["n_wrong"] == 4 and e["kinds"]["distractor"] == 2 and e["kinds"]["no_value"] == 1
    assert e["kinds"]["hallucinated"] == 1 and e["kinds_pct"]["distractor"] == 50.0
    d = e["distractor"]
    assert d["copy_rate"]["k"] == 2 and d["copy_rate"]["n"] == 4
    assert sum(d["source_observed"]) == 2 and sum(d["source_uniform_expected"]) == pytest.approx(2, abs=0.01)
    for r in recs[1:3]:  # each copy lands in the bin of its source needle
        assert d["source_observed"][rd.bin_of(r["error"]["source_depth"], 10)] >= 1
    # Uniform baseline: each copy spreads 1/3 over the prompt's 3 distractor needles' bins.
    bins_d = recs[1]["distractor_bins"]
    assert d["source_uniform_expected"] == [pytest.approx(2 * c / 3, abs=1e-3) for c in bins_d]
    last = d["source_observed"][-1]
    assert d["last_bin_share"]["k"] == last and d["last_bin_expected_pct"] == pytest.approx(100 * bins_d[-1] / 3, abs=0.01)
    assert d["rank_offset"] == {"1": 1, "2": 1} and d["adjacent_share"]["k"] == 1


def test_single_needle_prompts_have_no_copy_denominator() -> None:
    text = prompt(haystack(4, {2: needle("k-gold", "1234567")}))
    s = rd.summarize([rd.analyze_sample(row(text, ["1234567"]), pred("9999999", ["1234567"]))])
    assert s["errors"]["kinds"]["hallucinated"] == 1
    assert s["errors"]["distractor"]["copy_rate"] == {"k": 0, "n": 0, "pct": None, "ci_low": None, "ci_high": None}


# ------------------------------------------------------------------------- files


def _write_cell(data_root: Path, pred_dir: Path, task: str, length: int, rows: list[dict], preds: list[str],
                split: str = "test") -> None:
    df = ruler.data_file(data_root, length, task, split)
    df.parent.mkdir(parents=True, exist_ok=True)
    df.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"seed": ruler.SPLIT_SEEDS[split], "split": split, "length": length, "num_samples": len(rows),
            "tokenizer": "fake/tok", "ruler_commit": ruler.RULER_COMMIT, "task": task}
    ruler._write_json(ruler._meta_path(df), meta)
    pf = ruler._pred_file(pred_dir, length, task)
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text("".join(json.dumps({"index": r["index"], "pred": p, "outputs": r["outputs"]}) + "\n"
                          for r, p in zip(rows, preds)))
    ruler._write_json(ruler._meta_path(pf), {**meta, "data_sha256": ruler._sha256(df), "n_expected": len(rows)})


def _rows(n: int) -> list[dict]:
    out = []
    for i in range(n):
        lines = haystack(10, {i % 10: needle("k-gold", "1234567"), (i + 5) % 10: needle("k-d", "7654321")})
        out.append(row(prompt(lines), ["1234567"], index=i))
    return out


def test_analyze_predictions_end_to_end(tmp_path: Path) -> None:
    data_root, pred_dir = tmp_path / "data", tmp_path / "pred"
    rows = _rows(10)
    preds = ["1234567" if i < 5 else "7654321" for i in range(10)]
    _write_cell(data_root, pred_dir, "niah_multikey_1", 4096, rows, preds)
    multi = [{**row(prompt([needle("k", "1"), needle("k", "2")]), ["1", "2"]), "index": 0}]
    _write_cell(data_root, pred_dir, "niah_multivalue", 4096, multi, ["1 2"])
    res = rd.analyze_predictions(pred_dir, data_root=data_root, depth_unit="chars",
                                 tasks=("niah_multikey_1", "niah_multivalue", "niah_single_1"), lengths=(4096,),
                                 samples_out=tmp_path / "s.jsonl")
    assert res["benchmark"] == "ruler_depth" and res["split"] == "test" and res["tokenizer"] == "fake/tok"
    assert res["skipped"] == {"multi_answer": 1}
    assert res["missing"] == ["niah_single_1@4096"] and res["complete"] is False
    p = res["by_length"]["4096"]["pooled"]
    assert p["n"] == 10 and p["accuracy"]["overall"]["pct"] == 50.0
    # Gold needle on line i (correct for i < 5): shallow bins all right, deep bins all wrong.
    seen = [a for a in p["accuracy"]["acc"] if a is not None]
    assert seen == sorted(seen, reverse=True) and set(seen) == {0.0, 100.0}
    assert p["errors"]["kinds"]["distractor"] == 5
    h = res["headline"]["4096"]
    assert h["acc"] == 50.0 and h["distractor_copy_pct"] == 100.0
    lines = (tmp_path / "s.jsonl").read_text().splitlines()
    assert len(lines) == 10 and json.loads(lines[0])["task"] == "niah_multikey_1"
    # Table renders for several models.
    res["tag"] = "m1"
    path = tmp_path / "test_ruler_depth_m1.json"
    path.write_text(json.dumps(res))
    table = rd.compare_table(rd._load([path, path]), "4096")
    assert table.count("| m1 | 50.0 |") == 2


def test_analyze_rejects_mismatched_data(tmp_path: Path) -> None:
    data_root, pred_dir = tmp_path / "data", tmp_path / "pred"
    rows = _rows(3)
    _write_cell(data_root, pred_dir, "niah_single_2", 4096, rows, ["x"] * 3)
    df = ruler.data_file(data_root, 4096, "niah_single_2", "test")
    df.write_text(df.read_text().replace("k-d", "k-e"))  # data regenerated after predicting
    with pytest.raises(RuntimeError, match="different data"):
        rd.analyze_predictions(pred_dir, data_root=data_root, depth_unit="chars",
                               tasks=("niah_single_2",), lengths=(4096,))
    with pytest.raises(ValueError):
        rd.analyze_predictions(pred_dir, depth_unit="bytes")


def test_cli_compare(tmp_path: Path, capsys) -> None:
    data_root, pred_dir = tmp_path / "data", tmp_path / "pred"
    _write_cell(data_root, pred_dir, "niah_multikey_2", 8192, _rows(4), ["1234567"] * 4)
    out = tmp_path / "r.json"
    rd.main(["analyze", "--pred-dir", str(pred_dir), "--data-root", str(data_root), "--depth-unit", "chars",
             "--tasks", "niah_multikey_2", "--lengths", "8192", "--tag", "mine", "--out", str(out)])
    assert json.loads(out.read_text())["tag"] == "mine"
    capsys.readouterr()
    rd.main(["compare", str(out)])
    assert "| mine | 100.0 |" in capsys.readouterr().out
