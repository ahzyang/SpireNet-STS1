"""One inference-only FiLM pre-norm for compacted S36 tokens."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, Affine, Owner, Out, stride, eps: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < D
    x = tl.load(X + row * D + i, valid, 0.0).to(tl.float32)
    owner = tl.load(Owner + row)
    base = Affine + owner * stride
    scale = tl.load(base + i, valid, 0.0).to(tl.float32)
    shift = tl.load(base + D + i, valid, 0.0).to(tl.float32)
    mean = tl.sum(x, 0) / D
    r = tl.where(valid, x - mean, 0.0)
    z = (r * tl.rsqrt(tl.sum(r * r, 0) / D + eps)).to(tl.bfloat16)
    # Keep the original BF16 rounding between the normalized input, scale and shift.
    gain = (1.0 + scale).to(tl.bfloat16)
    y = (z.to(tl.float32) * gain.to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + row * D + i, y.to(tl.float32) + shift, valid)


def film_norm(x, affine, owner, offset, eps):
    n, d = x.shape
    if not x.is_contiguous() or affine.shape[1] != 4 * d or affine.stride(1) != 1:
        raise ValueError("Unexpected FiLM layout")
    y = torch.empty_like(x)
    _norm[(n,)](
        x,
        affine[:, offset * d :],
        owner,
        y,
        affine.stride(0),
        eps,
        d,
        triton.next_power_of_2(d),
        num_warps=2,
    )
    return y
