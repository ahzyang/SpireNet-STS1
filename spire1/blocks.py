"""From YuuLuo/spirenet 192d5c6, py/spire/model.py. MIT. See LICENSE.spirenet.
Local changes add optional AMD FiLM and attention implementations to Block."""
from __future__ import annotations
import math
import torch
from torch import Tensor,nn
import torch.nn.functional as F

def hl_gauss_probs(target: Tensor, edges: Tensor, vmin: float, vmax: float, sigma: float) -> Tensor:
    """Exact truncated HL-Gauss histogram target probabilities (B, K) over ``edges`` (K + 1,)."""
    y = target.float().clamp(vmin, vmax).unsqueeze(-1)
    cdf = torch.erf((edges.unsqueeze(0) - y) * (1.0 / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / (cdf[:, -1:] - cdf[:, :1]).clamp_min(1e-12)

class Block(nn.Module):
    """Pre-norm transformer block; both LayerNorms are FiLM-modulated by the conditioning vector."""

    def __init__(self, d: int, n_heads: int, d_ff: int, d_cond: int,
                 char_experts: int = 0, char_expert_ff: int = 0) -> None:
        super().__init__()
        if d % n_heads:
            raise ValueError(f"d_model {d} not divisible by n_heads {n_heads}")
        self.h = n_heads
        self.ln1 = nn.LayerNorm(d, elementwise_affine=False)  # affine supplied by FiLM
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
        self.ff1 = nn.Linear(d, d_ff)
        self.ff2 = nn.Linear(d_ff, d)
        self.film = nn.Linear(d_cond, 4 * d)
        self.char_experts = char_experts
        if char_experts > 0:
            assert char_expert_ff > 0
            self.exp_w1 = nn.Parameter(torch.empty(char_experts, d, char_expert_ff))
            self.exp_b1 = nn.Parameter(torch.zeros(char_experts, char_expert_ff))
            self.exp_w2 = nn.Parameter(torch.zeros(char_experts, char_expert_ff, d))
            self.exp_b2 = nn.Parameter(torch.zeros(char_experts, d))

    def forward(self, x: Tensor, mask: Tensor, cond: Tensor, char_id: Tensor | None = None) -> Tensor:
        B, T, d = x.shape
        s1, b1, s2, b2 = self.film(cond).unsqueeze(1).chunk(4, dim=-1)
        film = getattr(self, "amd_film", None)
        h = film(self.ln1(x), s1, b1) if film else self.ln1(x) * (1 + s1) + b1
        q, k, v = self.qkv(h).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        attention = getattr(self, "amd_attention", None)
        a = attention(q, k, v, mask) if attention else F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        h = film(self.ln2(x), s2, b2) if film else self.ln2(x) * (1 + s2) + b2
        out = x + self.ff2(F.gelu(self.ff1(h), approximate="tanh"))
        if self.char_experts > 0:
            assert char_id is not None
            w1 = self.exp_w1[char_id]
            eb1 = self.exp_b1[char_id].unsqueeze(1)
            w2 = self.exp_w2[char_id]
            eb2 = self.exp_b2[char_id].unsqueeze(1)
            eh = torch.bmm(h, w1)
            e = F.gelu(eh + eb1.to(eh.dtype), approximate="tanh")
            eo = torch.bmm(e, w2)
            out = out + eo + eb2.to(eo.dtype)
        return out
