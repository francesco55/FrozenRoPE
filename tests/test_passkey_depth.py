"""Tests for posext/eval/passkey_depth.py (offline, synthetic results)."""

from __future__ import annotations

import json

import pytest

from posext.eval import passkey_depth as pd


@pytest.mark.parametrize(
    ("gen", "kind", "sub"),
    [
        (" 0899. Remember it.", "near_miss", "dropped_digit"),   # key 10899
        (" 108999 is", "near_miss", "added_digit"),
        (" 10898.", "near_miss", "substituted"),
        (" 10x899", "near_miss", "fragment"),                    # "10": part of the key
        (" 99. 99.", "near_miss", "fragment"),
        (" 1. 2. 3.", "other_number", None),                     # single digit: not a fragment
        (". There. There. The. There.", "filler", None),
        (" the There. There.", "filler", None),
        (" 55555.", "other_number", None),
        (" yellow. There and back again.", "filler", None),
        (" What is the pass key?", "other_text", None),
        ("", "other_text", None),
    ],
)
def test_classify(gen, kind, sub):
    e = pd.classify("10899", gen)
    assert e["kind"] == kind
    assert e.get("subtype") == sub


def test_glued_key():
    assert pd.classify("10899", " a10899b")["kind"] == "near_miss"


def test_edit_distance():
    assert pd.edit_distance("10899", "0899") == 1
    assert pd.edit_distance("abc", "abc") == 0
    assert pd.edit_distance("", "abc") == 3


def _result(rows):
    return {"seed": 1, "prompt_version": "v2", "details": rows}


def _row(L, d, ok, gen="", key="12345"):
    return {"key": key, "length": L, "depth": d, "ok": ok, "generation": gen}


def test_analyze_cells_and_shares():
    rows = [_row(4096, 0.0, True, " 12345")] * 3 + [_row(4096, 0.5, False, " 1234.")] \
        + [_row(16384, 0.0, False, " sun is yellow")] * 2 + [_row(16384, 0.5, False, " 99999")]
    res = pd.analyze(_result(rows))
    assert res["status"] == "mixed" and res["n_wrong"] == 4
    cell = {(c["length"], c["depth"]): c for c in res["cells"]}
    assert cell[(4096, 0.0)]["status"] == "all_correct"
    assert cell[(16384, 0.0)]["status"] == "all_wrong"
    assert cell[(16384, 0.0)]["share_of_wrong_pct"] == 50.0
    assert res["by_length"]["16384"]["share_of_wrong_pct"] == 75.0
    assert res["errors"]["kinds"] == {"near_miss": 1, "other_number": 1, "filler": 2, "other_text": 0}
    assert res["errors"]["near_miss_subtypes"]["dropped_digit"] == 1
    assert sum(c["share_of_wrong_pct"] for c in res["cells"] if c["n_wrong"]) == pytest.approx(100)


def test_status_all_correct_and_all_wrong():
    assert pd.analyze(_result([_row(4096, 0.0, True, " 12345")]))["status"] == "all_correct"
    assert pd.analyze(_result([_row(4096, 0.0, False, " x")]))["status"] == "all_wrong"


def test_no_details_raises():
    with pytest.raises(ValueError):
        pd.analyze({"details": []})


def test_cli_skips_all_correct(tmp_path):
    good = tmp_path / "sweeps" / "a_good"
    bad = tmp_path / "sweeps" / "b_bad"
    for d in (good, bad):
        d.mkdir(parents=True)
    (good / "test_passkey_v.json").write_text(json.dumps(_result([_row(4096, 0.0, True, " 12345")])))
    (bad / "test_passkey_v.json").write_text(json.dumps(_result([_row(4096, 0.0, False, " sky is blue")])))
    out = tmp_path / "out"
    pd.main(["analyze", str(good / "test_passkey_v.json"), str(bad / "test_passkey_v.json"), "--out-dir", str(out)])
    md = (out / "passkey_depth.md").read_text()
    assert "All correct (not analysed): a_good" in md
    assert "## b_bad" in md
    assert (out / "passkey_depth_a_good.json").exists()
