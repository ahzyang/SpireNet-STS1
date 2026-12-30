"""Opt-in BMM attention for the short, masked Spire1 sequences on ROCm."""

import math

import torch
from torch.nn import functional as F


def attention(q, k, v, mask):
    """Use BF16 matrix products with an FP32 softmax, retaining the key mask.

    Spire1.encode always prepends the global and player tokens, so there is
    no empty key set. This is specific to that encoder, not a general SDPA.
    No synchronizing shape queries or device-side mask checks during capture.
    """
    if q.dtype != torch.bfloat16:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    b, heads, length, width = q.shape
    if mask.dtype != torch.bool or mask.shape != (b, 1, 1, length):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    # Fold the batch and head axes once per projection. Keep both BMM inputs
    # in the native projection dtype, including during autocast backward.
    scores = torch.bmm(q.flatten(0, 1), k.flatten(0, 1).transpose(1, 2))
    scores = scores.view(b, heads, length, length)
    scores.mul_(1.0 / math.sqrt(width)).masked_fill_(~mask, -torch.inf)
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)
    out = torch.bmm(weights.flatten(0, 1), v.flatten(0, 1))
    return out.view(b, heads, length, width)


def enable(net):
    """Install after cloning the actor, before capturing graphs. No state keys."""
    if net.size not in ("19m-ref", "4m-ref", "4m", "19m-plus1", "19m-plus3"):
        raise ValueError("Expected an S49 student or teacher")
    for block in net.blocks:
        block.amd_attention = attention
    return len(net.blocks)
