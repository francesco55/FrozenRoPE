"""Tests for posext/eval/head_attention.py (tiny model, CPU)."""

from __future__ import annotations

import torch

from posext.eval import head_attention as ha
from tests.conftest import make_posext, random_ids


def _probe(T=40, ans=3, needle=(10, 13)):
    ids = random_ids(1, T + ans)[0].tolist()
    mask = [needle[0] <= j < needle[1] for j in range(T)]
    return ha.Probe("passkey", T, 0.3, ids[:T], ids[T:], mask, "x", 0)


def _reference_rows(model, probe):
    ids = torch.tensor([probe.prompt_ids + probe.answer_ids])
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_attentions=True)
    P, T = len(probe.prompt_ids), ids.shape[1]
    return [a[0, :, P - 1 : T - 1].float() for a in out.attentions]


def test_rows_match_eager_attention():
    model = make_posext({"mode": "learned_freq_temp", "granularity": "head", "temp": {"form": "constant"}})
    with torch.no_grad():  # non-identity params: temperature and frequencies matter
        for p in model.model.posext.parameters():
            p.normal_(0, 0.3)
    probe = _probe()
    res = ha.probe_heads(model, probe, keep_probs=True)
    ref = _reference_rows(model, probe)
    for layer, r in enumerate(ref):
        torch.testing.assert_close(res["_probs"][layer], r, atol=1e-5, rtol=1e-4)
        needle = torch.tensor(probe.needle_mask + [False] * len(probe.answer_ids))
        expect = (r * needle).sum(-1).mean(-1)
        torch.testing.assert_close(torch.tensor(res["heads"]["needle"][layer]), expect, atol=1e-5, rtol=1e-4)


def test_stats_shapes_and_ranges():
    model = make_posext({})
    res = ha.probe_heads(model, _probe(), sink_tokens=2, local_tokens=5)
    for st in ha.STATS:
        m = torch.tensor(res["heads"][st])
        assert m.shape == (3, 4)
        if st != "entropy":
            assert ((m >= 0) & (m <= 1 + 1e-6)).all()
    assert res["gold_first_rank"] >= 0 and res["gold_logprob"] < 0


def test_recording_does_not_change_output_or_leak():
    model = make_posext({})
    ids = random_ids(1, 30)
    before = model(input_ids=ids).logits
    ha.probe_heads(model, _probe())
    from posext.models import olmo2_posext

    assert olmo2_posext.eager_attention_forward.__name__ == "eager_attention_forward"
    torch.testing.assert_close(model(input_ids=ids).logits, before)


def test_sdpa_backend_recorded_and_restored():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model = make_posext({}, attn_implementation="sdpa")
    res = ha.probe_heads(model, _probe())
    assert len(res["heads"]["needle"]) == 3
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping


def test_summary_and_top_heads():
    model = make_posext({})
    s = ha.probe_heads(model, _probe())
    samples = [{**s, "task": "passkey", "length": 40, "correct": c, "prompt_tokens": 40} for c in (True, False)]
    out = ha.summarize_samples(samples, top_k=3)["passkey@40"]
    assert out["accuracy"] == 0.5 and len(out["top_needle_heads"]) == 3
    assert {"all", "correct", "wrong"} <= out.keys()


class _Tok:
    """Character-level fake tokenizer with offsets."""

    name_or_path = "fake"

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        ids = [ord(c) % 256 for c in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_ruler_probe_marks_gold_value():
    row = {"index": 3, "input": "aaa The magic number is: 4242. bbb", "answer_prefix": " Answer:", "outputs": ["4242"]}
    p = ha.ruler_probe(_Tok(), row, "niah_single_1", 4096)
    marked = "".join(c for c, m in zip(row["input"], p.needle_mask) if m)
    assert marked == "4242" and p.answer_ids == _Tok()(" 4242")["input_ids"]
    assert ha.ruler_probe(_Tok(), {**row, "outputs": ["a", "b"]}, "t", 1) is None


def test_parse_heads():
    assert ha.parse_heads("L12H4, l1h0,") == [(12, 4), (1, 0)]


def test_knockout_equals_zeroed_o_proj_columns():
    model = make_posext({})
    ids = random_ids(1, 20)
    ref = make_posext({}, state_dict=model.state_dict())
    d = ref.model.layers[1].self_attn.head_dim
    with torch.no_grad():
        ref.model.layers[1].self_attn.o_proj.weight[:, 2 * d : 3 * d] = 0
    handles = ha.knockout_heads(model, [(1, 2)])
    torch.testing.assert_close(model(input_ids=ids).logits, ref(input_ids=ids).logits)
    for h in handles:
        h.remove()
    assert not torch.allclose(model(input_ids=ids).logits, ref(input_ids=ids).logits)


def test_reset_positional_layers():
    pos = {"mode": "learned_freq_temp", "granularity": "head", "init_from_yarn": True,
           "yarn": {"factor": 4.0}, "temp": {"form": "adascale"}}
    model = make_posext(pos)
    pe = model.model.posext
    init = {k: v.detach().clone() for k, v in pe.named_parameters()}
    with torch.no_grad():
        for p in pe.parameters():
            p.add_(0.5)
    trained = {k: v.detach().clone() for k, v in pe.named_parameters()}
    ha.reset_positional_layers(model, [1])
    for k, v in pe.named_parameters():
        torch.testing.assert_close(v[1], init[k][1])
        torch.testing.assert_close(v[0], trained[k][0])
        torch.testing.assert_close(v[2], trained[k][2])


def test_content_rank_skips_whitespace_token():
    model = make_posext({})
    p = _probe(ans=3)
    p.answer_text_tokens = [" ", "416", "15"]
    res = ha.probe_heads(model, p)
    assert res["gold_content_logprob"] == res["gold_token_logprobs"][1]
    assert len(res["gold_token_logprobs"]) == 3
    p.answer_text_tokens = []  # unknown text: falls back to the first token
    res = ha.probe_heads(model, p)
    assert res["gold_content_logprob"] == res["gold_token_logprobs"][0]


def test_distractor_and_copy_stats():
    model = make_posext({})
    p = _probe(T=40, ans=3, needle=(10, 13))
    p.distractor_mask = [20 <= j < 23 for j in range(40)]
    res = ha.probe_heads(model, p, keep_probs=True)
    ids = torch.tensor(p.prompt_ids + p.answer_ids)
    for layer, probs in res["_probs"].items():
        dmask = torch.tensor(p.distractor_mask + [False] * 3)
        expect = (probs * dmask).sum(-1).mean(-1)
        torch.testing.assert_close(torch.tensor(res["heads"]["distractor"][layer]), expect, atol=1e-5, rtol=1e-4)
        nmask = torch.tensor(p.needle_mask + [False] * 3)
        top = probs.argmax(-1)
        hit = nmask[top] & (ids[top] == torch.tensor(p.answer_ids)[None, :])
        torch.testing.assert_close(torch.tensor(res["heads"]["copy"][layer]), hit.float().mean(-1))


def test_copy_score_is_one_when_head_attends_to_matching_needle_token():
    rec = ha._Recorder(torch.tensor([3, 4]), torch.tensor([False, True, True, False, False, False]), 1, 2,
                       ids=torch.tensor([9, 7, 8, 5, 7, 8]), targets=torch.tensor([7, 8]),
                       content=torch.tensor([True, True]))
    top = torch.tensor([[1, 2], [0, 3]])   # head 0 copies 7 then 8 from the needle; head 1 never does
    torch.testing.assert_close(rec._copy(top, rec.needle), torch.tensor([1.0, 0.0]))


def test_ruler_probe_marks_distractors():
    text = ("x One of the special magic numbers for a-b is: 1111. y "
            "One of the special magic numbers for c-d is: 2222. z")
    row = {"index": 0, "input": text, "answer_prefix": "", "outputs": ["2222"]}
    p = ha.ruler_probe(_Tok(), row, "niah_multikey_1", 4096)
    marked = "".join(c for c, m in zip(text, p.distractor_mask) if m)
    assert marked == "1111"


# ---- digit needle, per-row stats, paired prompts, matched control


def _olmo_tok():
    import pytest
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", local_files_only=True)
    except OSError:
        pytest.skip("OLMo-2 tokenizer not cached")


def test_key_digit_mask_marks_both_key_occurrences():
    line = "\nThe pass key is 41615. Remember it. 41615 is the pass key.\n"
    mask = ha.key_digit_mask(_Tok(), line, "41615")
    assert "".join(c for c, m in zip(line, mask) if m) == "4161541615"


def test_passkey_probe_needle_is_digits_inside_key_line():
    tok = _olmo_tok()
    for p in ha.passkey_probes(tok, (256,), (0.0, 0.5, 1.0), 2, seed=3):
        needle = [t for t, m in zip(p.prompt_ids, p.needle_mask) if m]
        assert tok.decode(needle).replace(" ", "") == p.gold * 2          # digits only, both occurrences
        assert all(line for m, line in zip(p.needle_mask, p.line_mask) if m)  # inside the key line
        assert sum(p.line_mask) > sum(p.needle_mask)
        assert "pass key" in tok.decode([t for t, m in zip(p.prompt_ids, p.line_mask) if m])


def test_paired_seeds_give_same_prompts_regardless_of_other_lengths():
    tok = _olmo_tok()

    def at_256(lengths, paired):
        return [(p.gold, p.prompt_ids) for p in ha.passkey_probes(tok, lengths, (0.0, 1.0), 2, 7, paired=paired)
                if p.length == 256]

    assert at_256((256,), True) == at_256((128, 256), True)
    assert at_256((256,), False) != at_256((128, 256), False)  # the old behaviour (F4)


def test_paired_seeds_off_keeps_existing_prompts():
    tok = _olmo_tok()
    from posext.eval.passkey import generate_passkey_prompts

    old = generate_passkey_prompts(tok, lengths=(128, 256), depths=(0.0, 1.0), n_per_cell=2, seed=7, prompt_version="v2")
    new = ha.passkey_probes(tok, (128, 256), (0.0, 1.0), 2, 7)
    assert [p.key for p in old] == [p.gold for p in new]


def test_random_like_heads_matches_counts_and_excludes_reference():
    ref = ha.parse_heads("L11H0,L11H2,L11H3,L12H4,L13H1")
    a = ha.random_like_heads(ref, 16, seed=0)
    assert sorted(layer for layer, _ in a) == [11, 11, 11, 12, 13]
    assert not set(a) & set(ref) and len(set(a)) == len(a)
    assert a == ha.random_like_heads(ref, 16, seed=0)
    assert any(ha.random_like_heads(ref, 16, seed=s) != a for s in range(1, 5))
    import pytest

    with pytest.raises(ValueError, match="layer 11"):
        ha.random_like_heads([(11, h) for h in range(9)], 16, seed=0)  # 9 asked, 7 left


def test_row_stats_average_to_head_stats_and_line_stat():
    model = make_posext({})
    probe = _probe(T=40, ans=4, needle=(12, 14))
    probe.line_mask = [10 <= j < 16 for j in range(40)]
    res = ha.probe_heads(model, probe, row_layers=(1, 2))
    rows = res["rows"]
    assert rows["layers"] == [1, 2] and len(rows["needle"]) == 2
    for i, layer in enumerate(rows["layers"]):
        per_row = torch.tensor(rows["needle"][i])                            # (H, R)
        assert per_row.shape == (4, 4)
        torch.testing.assert_close(per_row.mean(-1), torch.tensor(res["heads"]["needle"][layer]), atol=1e-4, rtol=0)
    line, needle = torch.tensor(res["heads"]["needle_line"]), torch.tensor(res["heads"]["needle"])
    assert (line >= needle - 1e-6).all() and (line > needle).any()  # line contains the needle
    assert "rows" not in ha.probe_heads(model, probe)                # off by default


def test_cli_defaults_keep_old_behaviour():
    a = ha.parse_args(["run", "--out", "x.json"])
    assert not a.paired_seeds and not a.row_stats and a.knockout_random_like == ""
    assert a.row_layers == list(range(8, 16))


def test_reset_only_some_params():
    """Step 5: reset temperature only or frequencies only; the other kind keeps its trained values."""
    import pytest

    pos = {"mode": "learned_freq_temp", "granularity": "head", "init_from_yarn": True,
           "yarn": {"factor": 4.0}, "temp": {"form": "adascale"}}
    model = make_posext(pos)
    pe = model.model.posext
    init = {k: v.detach().clone() for k, v in pe.named_parameters()}
    with torch.no_grad():
        for p in pe.parameters():
            p.add_(0.5)
    trained = {k: v.detach().clone() for k, v in pe.named_parameters()}
    ha.reset_positional_layers(model, [0, 1, 2], ["tau", "gamma"])
    torch.testing.assert_close(pe.tau, init["tau"])
    torch.testing.assert_close(pe.gamma, init["gamma"])
    torch.testing.assert_close(pe.a, trained["a"])
    ha.reset_positional_layers(model, [0, 1, 2], ["a"])
    torch.testing.assert_close(pe.a, init["a"])  # now both kinds reset
    with pytest.raises(ValueError, match="log_tau"):
        ha.reset_positional_layers(model, [0], ["log_tau"])


def test_reset_temp_and_freq_together_equals_yarn():
    """Resetting tau, gamma and a in every layer gives yarn mode exactly (fp32): the reference variant."""
    pos = {"mode": "learned_freq_temp", "granularity": "head", "init_from_yarn": True,
           "yarn": {"factor": 4.0}, "temp": {"form": "adascale"}}
    model = make_posext(pos)
    yarn = make_posext({"mode": "yarn", "yarn": {"factor": 4.0}})
    yarn.load_state_dict({k: v for k, v in model.state_dict().items() if "posext" not in k}, strict=False)
    with torch.no_grad():
        for p in model.model.posext.parameters():
            p.add_(0.3)
    n = model.config.num_hidden_layers
    ha.reset_positional_layers(model, list(range(n)), ["tau", "gamma"])
    ha.reset_positional_layers(model, list(range(n)), ["a"])
    ids = random_ids(1, 30)
    torch.testing.assert_close(model(input_ids=ids).logits, yarn(input_ids=ids).logits, atol=1e-5, rtol=1e-5)


# ---- multikey: gold - best distractor at the branching answer token


def test_distractor_margin_compares_at_branching_token():
    logp = torch.log_softmax(torch.randn(3, 20), -1)
    gold = [1, 5, 7]
    # d0 branches at row 1 (token 6), d1 at row 2 (token 9), d2 is a prefix of gold (skipped)
    out = ha.distractor_margin(logp, gold, [[1, 6, 2], [1, 5, 9], [1, 5]])
    m0 = float(logp[1, 5] - logp[1, 6])
    m1 = float(logp[2, 7] - logp[2, 9])
    assert out["distractor_margin"] == min(m0, m1)
    assert out["distractor_margin_row"] == (1 if m0 < m1 else 2)
    assert out["distractor_count"] == 3
    assert ha.distractor_margin(logp, gold, [[1, 5]]) == {}


def test_ruler_probe_margin_in_probe_heads():
    text = ("x One of the special magic numbers for a-b is: 1111. y "
            "One of the special magic numbers for c-d is: 2222. z "
            "One of the special magic numbers for e-f is: 1111. w")
    row = {"index": 0, "input": text, "answer_prefix": "", "outputs": ["2222"]}
    p = ha.ruler_probe(_Tok(), row, "niah_multikey_1", 4096)
    assert len(p.distractor_answers) == 1   # duplicate values counted once
    res = ha.probe_heads(make_posext({}), p)
    assert res["distractor_margin_row"] == 1   # " 2222" vs " 1111": shared space, branch at the first digit
    summ = ha.summarize_samples([{**res, "task": "t", "length": 1, "correct": True, "prompt_tokens": 10}])
    assert "distractor_margin_median" in summ["t@1"]["all"]


def test_reset_only_some_bands():
    """Reset only bands 20-31 of `a` in chosen layers; other bands, layers and the temperature keep trained values."""
    import pytest

    from posext.models.build import reset_positional

    pos = {"mode": "learned_freq_temp", "granularity": "head", "init_from_yarn": True,
           "yarn": {"factor": 4.0}, "temp": {"form": "adascale"}}
    model = make_posext(pos)
    pe = model.model.posext
    n_bands = pe.a.shape[-1]
    bands = [j for j in range(n_bands) if n_bands // 4 <= j < n_bands // 2]
    other = [j for j in range(n_bands) if j not in bands]
    init = {k: v.detach().clone() for k, v in pe.named_parameters()}
    with torch.no_grad():
        for p in pe.parameters():
            p.add_(0.5)
    trained = {k: v.detach().clone() for k, v in pe.named_parameters()}
    reset_positional(model, [1], ["a"], bands)
    torch.testing.assert_close(pe.a[1][..., bands], init["a"][1][..., bands])
    torch.testing.assert_close(pe.a[1][..., other], trained["a"][1][..., other])
    torch.testing.assert_close(pe.a[0], trained["a"][0])
    torch.testing.assert_close(pe.tau, trained["tau"])
    with pytest.raises(ValueError, match="no band dimension"):
        reset_positional(model, [1], ["tau"], bands)
    with pytest.raises(ValueError, match="out of range"):
        reset_positional(model, [1], ["a"], [n_bands])
