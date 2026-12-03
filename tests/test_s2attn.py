"""CPU tests for LongLoRA's shifted sparse attention (S2-Attn, posext/models/s2attn.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from posext.config import config_from_dict
from posext.models.s2attn import s2_attention, s2_mask, set_s2_attn
from tests.conftest import TINY, make_posext

POS = {"mode": "yarn", "yarn": {"factor": 4.0}}


def qkv(b: int = 2, h: int = 4, t: int = 32, d: int = 8):
    g = torch.Generator().manual_seed(0)
    return [torch.randn(b, h, t, d, generator=g, dtype=torch.float64) for _ in range(3)]


def reference(q, k, v, group: int, scale: float) -> torch.Tensor:
    """Dense attention with the explicit S2 mask; returns (B, T, H, D)."""
    mask = s2_mask(q.shape[2], q.shape[1], group)
    scores = (q @ k.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask, float("-inf"))
    return (scores.softmax(-1) @ v).transpose(1, 2)


@pytest.mark.parametrize(("t", "group"), [(32, 8), (32, 16), (32, 32), (48, 4), (16, 2)])
def test_matches_masked_reference(t: int, group: int) -> None:
    q, k, v = qkv(t=t)
    torch.testing.assert_close(s2_attention(q, k, v, group, 0.3), reference(q, k, v, group, 0.3))


def test_mask_shape_of_groups() -> None:
    """Plain heads: blocks [0,8),[8,16). Shifted heads: [0,4),[4,12),[12,16). Causal everywhere."""
    m = s2_mask(16, 2, 8)
    plain, shifted = m[0], m[1]
    assert plain[7, 0] and not plain[8, 7] and plain[15, 8]
    assert shifted[3, 0] and not shifted[4, 3] and shifted[11, 4] and not shifted[12, 11] and shifted[15, 12]
    assert not (m & ~torch.tril(torch.ones(16, 16, dtype=torch.bool))).any()  # never a future key


def test_naive_roll_would_leak() -> None:
    """LongLoRA's two-line roll puts the first tokens in a group after the last ones; ours doesn't."""
    t, group = 16, 8
    order = torch.arange(t).roll(-group // 2)  # shifted heads' token order in the naive version
    last_group = order[-group:]
    assert last_group.tolist() == [12, 13, 14, 15, 0, 1, 2, 3]  # token 0 would see tokens 12-15
    assert not s2_mask(t, 2, group)[1][0:4, 12:16].any()


def test_input_checks() -> None:
    q, k, v = qkv(t=32)
    for bad in (3, 12, 64):  # odd, not dividing, longer than the sequence
        with pytest.raises(ValueError, match="group"):
            s2_attention(q, k, v, bad, 1.0)
    q3, k3, v3 = qkv(h=3)
    with pytest.raises(ValueError, match="heads"):
        s2_attention(q3, k3, v3, 8, 1.0)


# ---- inside the model ------------------------------------------------------------------


def model_with_s2(group: int = 8):
    torch.manual_seed(0)
    model = make_posext(POS)
    assert set_s2_attn(model, group) == TINY["num_hidden_layers"]
    return model


def test_no_future_leak_through_the_model() -> None:
    """In training mode with S2-Attn, changing later tokens never changes earlier logits."""
    model = model_with_s2().train()
    ids = torch.randint(0, TINY["vocab_size"], (1, 32))
    changed = ids.clone()
    changed[0, 20:] = (changed[0, 20:] + 1) % TINY["vocab_size"]
    with torch.no_grad():
        a, b = model(ids, use_cache=False).logits, model(changed, use_cache=False).logits
    torch.testing.assert_close(a[0, :20], b[0, :20], rtol=0, atol=0)
    assert not torch.allclose(a[0, 20:], b[0, 20:])


def test_training_mode_differs_eval_mode_is_full_attention() -> None:
    model = model_with_s2()
    plain = make_posext(POS, model.state_dict())
    ids = torch.randint(0, TINY["vocab_size"], (2, 32))
    with torch.no_grad():
        full = plain.eval()(ids).logits
        torch.testing.assert_close(model.eval()(ids).logits, full, rtol=0, atol=0)
        assert not torch.allclose(model.train()(ids).logits, full, atol=1e-4)
        set_s2_attn(model, None)
        torch.testing.assert_close(model.train()(ids).logits, plain.train()(ids).logits, rtol=0, atol=0)


def test_generation_unaffected() -> None:
    """KV-cache decoding never uses S2-Attn, even if the model is left in training mode."""
    model = model_with_s2()
    plain = make_posext(POS, model.state_dict())
    ids = torch.randint(0, TINY["vocab_size"], (1, 16))
    kw = {"max_new_tokens": 6, "do_sample": False, "pad_token_id": 0}
    assert torch.equal(model.eval().generate(ids, **kw), plain.eval().generate(ids, **kw))


def test_sdpa_backend_same_as_eager() -> None:
    torch.manual_seed(0)
    eager = make_posext(POS)
    sdpa = make_posext(POS, eager.state_dict(), attn_implementation="sdpa")
    for m in (eager, sdpa):
        set_s2_attn(m, 8)
        m.train()
    ids = torch.randint(0, TINY["vocab_size"], (1, 32))
    with torch.no_grad():
        torch.testing.assert_close(eager(ids).logits, sdpa(ids).logits, rtol=1e-5, atol=1e-5)


def test_gradients_flow() -> None:
    model = model_with_s2().train()
    ids = torch.randint(0, TINY["vocab_size"], (1, 32))
    model(ids, labels=ids).loss.backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if "q_proj" in n or "embed" in n)


def test_config_guard() -> None:
    base = {"name": "x", "data": {"seq_len": 32, "target_len": 32}}
    config_from_dict({**base, "train": {"s2_attn_group": 8}})
    for bad in (7, 12):
        with pytest.raises(ValueError, match="s2_attn_group"):
            config_from_dict({**base, "train": {"s2_attn_group": bad}})


def test_train_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline) -> None:  # noqa: F811
    """posext.train with LongLoRA settings: S2-Attn on during the steps, off for validation."""
    pytest.importorskip("peft")
    from posext import train as tr

    calls = {"s2": 0}
    import posext.models.olmo2_posext as mod

    original = mod.s2_attention

    def counting(*a, **k):
        calls["s2"] += 1
        return original(*a, **k)

    monkeypatch.setattr(mod, "s2_attention", counting)
    cfg = config_from_dict({
        "name": "tiny_longlora_s2", "dtype": "float32", "attn_implementation": "sdpa", "pos": POS,
        "data": {"regime": "long", "seq_len": 32, "target_len": 32, "max_sequences": 4},
        "train": {"steps": 2, "s2_attn_group": 8, "log_every": 1, "save_every": 2, "logit_chunk_size": 64},
        "lora": {"enabled": True, "r": 4, "alpha": 8, "lr": 1e-3, "train_embed_norm": True,
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "val": {"every": 2, "ppl_lengths": [32], "ppl_max_sequences": 1, "passkey_n_per_cell": 0, "snapshots": False},
        "output_dir": str(tmp_path), "wandb": {"enabled": False},
    })
    tr.train(cfg, device=torch.device("cpu"), no_wandb=True)
    # 2 steps x 3 layers, forward + checkpoint recompute; validation adds none.
    assert calls["s2"] == 2 * TINY["num_hidden_layers"] * 2
    assert (tmp_path / "train_summary.json").is_file()


from tests.test_train import offline  # noqa: F401 (pytest fixture)
