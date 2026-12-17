"""Shifted sparse attention (S2-Attn) from LongLoRA, for training only, without future leakage.

Reference: Chen et al., "LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models",
ICLR 2024 (Section 3.2, Algorithm 1). Re-implemented here (no code copied).

The sequence of N tokens is split into groups of G tokens and attention is computed inside each
group. Half of the heads use groups shifted by G/2, so information flows between groups.

Leakage fix. LongLoRA's two-line version rolls the shifted heads by G/2. Its last group then
holds the last G/2 tokens followed by the first G/2 tokens, and with a causal mask the first
tokens of the sequence attend to its last ones (future tokens). The paper notes this and fixes it
with an extra mask ("variant 2", Appendix B.3). Without the wrap-around, the shifted groups in
original token order are simply [0, G/2), [G/2, 3G/2), ..., [N - G/2, N): two half-size groups
at the ends and full groups in between, each causal. That is what we compute, so no token ever
sees a later one.

Positions are untouched: queries and keys arrive already rotated with their true positions.
Evaluation uses full attention (the caller only uses this in training mode).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _grouped_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: int, scale: float) -> torch.Tensor:
    """Causal attention inside consecutive groups of `group` tokens. Inputs (B, H, T, D), T % group == 0."""
    b, h, t, d = q.shape
    n = t // group

    def split(x: torch.Tensor) -> torch.Tensor:  # (B, H, T, D) -> (B * n, H, group, D)
        return x.reshape(b, h, n, group, d).transpose(1, 2).reshape(b * n, h, group, d)

    out = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True, scale=scale)
    return out.reshape(b, n, h, group, d).transpose(1, 2).reshape(b, h, t, d)


def _shifted(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: int, scale: float) -> torch.Tensor:
    """Groups shifted by group/2: [0, g/2), [g/2, 3g/2), ..., [T - g/2, T); each causal."""
    half, t = group // 2, q.shape[2]
    out = torch.empty_like(q)
    if t > group:
        mid = slice(half, t - half)
        out[:, :, mid] = _grouped_causal(q[:, :, mid], k[:, :, mid], v[:, :, mid], group, scale)
    # The two end pieces (first and last g/2 tokens) are independent causal groups of size g/2.
    ends = [slice(0, half), slice(t - half, t)]
    q2, k2, v2 = (torch.cat([x[:, :, s] for s in ends], dim=0) for x in (q, k, v))
    o2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, scale=scale)
    b = q.shape[0]
    out[:, :, ends[0]], out[:, :, ends[1]] = o2[:b], o2[b:]
    return out


def s2_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, group: int, scale: float
) -> torch.Tensor:
    """S2-Attn over (B, H, T, D) tensors; returns (B, T, H, D) like the HF attention backends.

    Heads [0, H/2) use plain groups, heads [H/2, H) the shifted groups. T must be a multiple of
    `group` and `group` even.
    """
    _, h, t, _ = query.shape
    if group < 2 or group % 2 or t % group:
        raise ValueError(f"S2-Attn needs an even group size dividing the length, got group={group}, length={t}")
    if h % 2:
        raise ValueError(f"S2-Attn splits heads in two halves; got {h} heads")
    if key.shape[1] != h:
        raise ValueError("S2-Attn expects as many key/value heads as query heads (no GQA)")
    half = h // 2
    out = torch.cat(
        [
            _grouped_causal(query[:, :half], key[:, :half], value[:, :half], group, scale),
            _shifted(query[:, half:], key[:, half:], value[:, half:], group, scale),
        ],
        dim=1,
    )
    return out.transpose(1, 2).contiguous()


def s2_attention_interface(module, query, key, value, attention_mask, scaling: float, **_kwargs):
    """Same signature as the HF attention backends, so the model swaps it in during training.

    The causal mask is built in; `attention_mask` is ignored (training batches are never padded).
    """
    return s2_attention(query, key, value, module.s2_group, scaling), None


def s2_mask(length: int, n_heads: int, group: int) -> torch.Tensor:
    """Boolean (H, T, T) mask of which key each query may see under S2-Attn (True = attend).

    Reference for tests: causal and in the same group, with groups shifted by group/2 for the
    second half of the heads.
    """
    i = torch.arange(length)
    causal = i[None, :] <= i[:, None]
    plain = (i[:, None] // group) == (i[None, :] // group)
    shift = group // 2
    shifted = ((i[:, None] + shift) // group) == ((i[None, :] + shift) // group)
    half = n_heads // 2
    return torch.stack([causal & (plain if hd < half else shifted) for hd in range(n_heads)])


def set_s2_attn(model: torch.nn.Module, group: int | None) -> int:
    """Turn S2-Attn on (group size in tokens) or off (None) for every attention layer.

    Only applies while the model is in training mode; eval and generation use full attention.
    Returns the number of layers changed.
    """
    n = 0
    for module in model.modules():
        if hasattr(module, "s2_group"):
            module.s2_group = group
            n += 1
    if n == 0:
        raise ValueError("model has no posext attention layers (s2_group attribute)")
    return n
