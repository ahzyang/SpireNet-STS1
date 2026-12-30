"""Fixed-capacity, variable-length BF16 attention for the single-card actor.

The host already counts public entities. A captured graph is selected only
when both the per-row limit and the total capacity suffice. Surplus slots form
independent dummy sequences, never keys for a real observation.
"""

import torch
import torch.nn.functional as F


def packing(active, budget):
    n, width = active.shape
    size = n * budget
    counts = active.sum(1, dtype=torch.int32)
    starts = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    pos = torch.arange(size, device=active.device, dtype=torch.int32)
    owner = torch.searchsorted(starts[1:], pos, right=True).clamp_max_(n - 1)
    flat = owner * width + pos - starts.index_select(0, owner)
    flat = torch.where(pos < starts[-1], flat, 0)
    # Fixed shape even when no slack is needed. Flash attention allows empty sequences.
    extra = torch.arange(128, size + 128, 128, device=active.device, dtype=torch.int32)
    cu = torch.cat((starts, (starts[-1] + extra).clamp_max_(size)))
    unpack = starts[:-1, None].long() + torch.arange(width, device=active.device)
    return flat, owner, cu, torch.where(active, unpack, 0)


def packed_forward(net, x, active, cond, budget):
    from torch.nn.attention.varlen import varlen_attn
    from .solo_norm import film_norm

    if torch.is_grad_enabled() or not x.is_cuda or not torch.is_autocast_enabled("cuda"):
        raise RuntimeError("packed attention is restricted to BF16 CUDA inference")
    flat, owner, cu, unpack = packing(active, budget)
    x = x.flatten(0, 1).index_select(0, flat).bfloat16()
    rows, width = x.shape
    for block in net.blocks:
        affine = block.film(cond)
        h = film_norm(x, affine, owner, 0, block.ln1.eps)
        q, k, v = block.qkv(h).view(rows, 3, block.h, width // block.h).unbind(1)
        a = varlen_attn(q, k, v, cu, cu, 128, 128)
        x = x + block.proj(a.reshape(rows, width))
        h = film_norm(x, affine, owner, 2, block.ln2.eps)
        x = x + block.ff2(F.gelu(block.ff1(h), approximate="tanh"))
    return net.norm(x)[unpack]
