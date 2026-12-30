"""Residual comparisons between legal actions for the STS1 4M policy.

The only inputs are public action embeddings, screen and legality. The zero
output projection starts from the exact policy. No teacher or search at play.
"""

import torch
import torch.nn.functional as F
from torch import nn

FOCUS_SCREENS = (1, 3, 4, 7, 8)
FOCUS_MARGIN = 0.25


def paired_logits(base, delta, keep, *, max_gap=None):
    """Only adjust the two leading legal actions for close decisions.

    Their mean logit is invariant, so the correction cannot promote a
    previously lower-ranked third action. The gate closes at a gap of 0.4.
    """
    valid = base.masked_fill(~keep, -torch.inf)
    first = valid.argmax(1, keepdim=True)
    other = valid.scatter(1, first, -torch.inf).argmax(1, keepdim=True)
    alternative = torch.where(keep.sum(1, keepdim=True) > 1, other, first)
    gap = base.gather(1, first) - base.gather(1, alternative)
    gate = ((0.4 - gap) * 5.0).clamp(0, 1)
    if max_gap is not None:
        gate = gate * (gap <= max_gap)
    diff = delta.gather(1, alternative) - delta.gather(1, first)
    amount = 0.25 * gate * torch.tanh(2.0 * diff)
    return base.scatter_add(1, first, -amount).scatter_add(1, alternative, amount)


class FocusRanker(nn.Module):
    """A shared action scorer plus five screen-specific linear corrections."""

    def __init__(self, d=224):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1 + len(FOCUS_SCREENS), d))
        self.register_buffer("strength", torch.ones(()))

    def design(self, screen):
        screen_mask = torch.stack([screen == k for k in FOCUS_SCREENS], dim=1).to(self.weight.dtype)
        return torch.cat([screen_mask.sum(1, keepdim=True), screen_mask], 1)

    def forward(self, features, keep, screen):
        h = F.layer_norm(features, (features.shape[-1],))
        coeffs = self.design(screen) @ self.weight
        score = (h * coeffs[:, None, :]).sum(-1)
        return self.strength * score.masked_fill(~keep, 0.0)


class ResidualRanker(nn.Module):
    def __init__(self, d=224, width=48):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.embed = nn.Linear(d, width)
        self.screen = nn.Embedding(16, width)
        self.gate = nn.Linear(width, width, bias=False)
        self.mix = nn.Linear(2 * width, width)
        self.out = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.out.weight)
        self.register_buffer("strength", torch.ones(()))

    def forward(self, features, keep, screen):
        x = F.silu(self.embed(self.norm(features)))
        weights = keep[..., None].to(x.dtype)
        summary = (x * weights).sum(1) / weights.sum(1).clamp_min(1)
        gate = torch.sigmoid(self.gate(summary) + self.screen(screen))
        centered = (x - summary[:, None, :]) * gate[:, None, :]
        z = F.silu(self.mix(torch.cat([x, centered], -1)))
        delta = self.out(z).squeeze(-1).float()
        # A bounded, centered logit residual leaves forced moves invariant.
        delta = 1.5 * torch.tanh(delta / 1.5)
        mean = (delta * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
        return self.strength * (delta - mean).masked_fill(~keep, 0.0)
