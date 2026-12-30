"""Opt-in, checkpoint-compatible precision trials for S36 4M only.

FP32 parameters, optimizer, EMA and policy/value losses are left untouched.
Use FP8 only in the large, aligned Transformer projections. A nonaligned
dynamic tail uses the original autocast BF16 linear layer.
"""

import torch
from torch import nn
from torch.nn import functional as F


def encode_fp8(x, dtype):
    # A single FP32 scale for the tensor. Leave headroom for rounding, handle zeros.
    limit = 432.0 if dtype == torch.float8_e4m3fn else 55296.0
    scale = x.detach().abs().amax().float().clamp_min(1e-12) / limit
    return (x * scale.reciprocal()).to(dtype), scale.reshape(1)


def product(a, b, sa, sb, bias=None):
    # b is stored as row-major [output, input], cuBLAS expects a column-major RHS.
    kind = F.ScalingType.TensorWise
    return F.scaled_mm(a, b.t(), sa, kind, sb, kind, bias=bias, output_dtype=torch.bfloat16)


class FP8Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias):
        with torch.autocast("cuda", enabled=False):
            a, sa = encode_fp8(x.flatten(0, -2).contiguous(), torch.float8_e4m3fn)
            b, sb = encode_fp8(w, torch.float8_e4m3fn)
            y = product(a, b, sa, sb, bias.bfloat16())
            ctx.save_for_backward(a, b, sa, sb)
            ctx.shape, ctx.dtype = x.shape, x.dtype
            return y.view(*x.shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, dy):
        a, b, sa, sb = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            g = dy.flatten(0, -2).contiguous()
            q, sq = encode_fp8(g, torch.float8_e5m2)
            dx = product(q, b.t().contiguous(), sq, sb)
            dw = product(q.t().contiguous(), a.t().contiguous(), sq, sa)
            db = g.sum(0, dtype=torch.float32)
        return dx.to(ctx.dtype).view(ctx.shape), dw.float(), db


class ScaledLinear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias

    def forward(self, x):
        if x.is_cuda and torch.is_autocast_enabled("cuda") and (x.numel() // x.shape[-1]) % 16 == 0:
            return FP8Projection.apply(x, self.weight, self.bias)
        return F.linear(x, self.weight, self.bias)


def enable_fp8(net):
    if net.size != "4m-ref" or not hasattr(F, "scaled_mm") or not hasattr(F, "ScalingType"):
        raise ValueError("FP8 requires the S36 4m-ref model and native scaled_mm support")
    count = 0
    for block in net.blocks:
        for name in ("qkv", "proj", "ff1", "ff2"):
            layer = getattr(block, name)
            if (
                not isinstance(layer, nn.Linear)
                or layer.bias is None
                or any(n % 16 for n in layer.weight.shape)
            ):
                raise ValueError("Unsupported FP8 projection")
            setattr(block, name, ScaledLinear(layer))
            count += 1
    return count


class ResidualNorm(nn.LayerNorm):
    """Keep pre-norm activations in BF16 only during mixed-precision execution."""

    def forward(self, x):
        if x.dtype == torch.bfloat16 and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                return F.layer_norm(x, self.normalized_shape, None, None, self.eps)
        return super().forward(x)


def _cast_residual(block, inputs):
    x = inputs[0]
    if torch.is_autocast_enabled(x.device.type):
        return (x.bfloat16(), *inputs[1:])
    return inputs


def enable_bf16_residual(net):
    if net.size not in ("4m-ref", "19m-ref", "4m-rank", "19m-turn1", "19m-turn3", "19m-plus1", "19m-plus3"):
        raise ValueError("Residual precision requires a reference transformer")
    for block in net.blocks:
        for name in ("ln1", "ln2"):
            norm = getattr(block, name)
            if norm.elementwise_affine:
                raise ValueError("Only FiLM pre-norm without affine parameters is supported")
            setattr(
                block, name, ResidualNorm(norm.normalized_shape, eps=norm.eps, elementwise_affine=False)
            )
    net.blocks[0].register_forward_pre_hook(_cast_residual)
