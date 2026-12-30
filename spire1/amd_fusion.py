"""Optional FiLM multiply-add for the AMD single-device training path."""

import torch


def fused_film(normalized, scale, bias):
    """Avoid writing the full [batch, tokens, width] intermediate product."""
    # Keep the original scale rounding and leave FP32 evaluation untouched.
    # The multiply and bias add may round only once in the BF16 kernel.
    factor = 1 + scale
    if scale.dtype == torch.bfloat16:
        return torch.addcmul(bias, normalized, factor)
    return normalized * factor + bias


def enable(net):
    """Install a stateless callable before graph capture, preserving parameters."""
    for block in net.blocks:
        block.amd_film = fused_film
    return len(net.blocks)
