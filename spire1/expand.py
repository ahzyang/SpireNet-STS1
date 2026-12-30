"""A10 policy extensions. No hidden engine state or shape-changing routing."""
import torch
from torch import nn
from .turn import Turn


class TargetPair(nn.Module):
    """Add a low-rank source/target interaction to the additive baseline."""
    def __init__(self, d, rank=48):
        super().__init__()
        self.source = nn.Linear(d, rank)
        self.target = nn.Linear(d, rank)
        self.score = nn.Linear(rank, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, source, target):
        pair = self.source(source).tanh() * self.target(target).tanh()
        return self.score(pair).squeeze(-1).float().tanh()


class ChoiceMemory(nn.Module):
    """Each option queries visible entities in a screen-dependent memory."""
    def __init__(self, d, width=64):
        super().__init__()
        self.query = nn.Linear(d, width)
        self.kv = nn.Linear(d, width * 2)
        self.build = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1, bias=False))
        self.route = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1, bias=False))
        for head in (self.build, self.route):
            nn.init.zeros_(head[-1].weight)

    def forward(self, scores, tokens, ids, active, screen):
        # IDs are original slots before compaction. Global and player always exist.
        inventory = ((ids >= 17) & (ids < 22)) | ((ids >= 86) & (ids < 222))
        path = (ids >= 222) & (ids < 237)
        route = (screen == 1) | (screen == 5) | (screen == 6) | (screen == 7)
        visible = active & ((ids < 2) | torch.where(route, path, inventory))
        q = self.query(scores)
        k, v = self.kv(tokens).chunk(2, dim=-1)
        weights = torch.bmm(q, k.transpose(1, 2)) * (q.shape[-1] ** -0.5)
        attn = weights.float().masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
        read = torch.bmm(attn.to(v.dtype), v)
        pair = torch.cat((q * read, read), dim=-1)
        delta = torch.where(route, self.route(pair).squeeze(-1), self.build(pair).squeeze(-1))
        return delta.float().tanh()


class ExpandedTurn(Turn):
    def __init__(self, d, depth):
        super().__init__(d, depth)
        self.pair = TargetPair(d)
        self.memory = ChoiceMemory(d)

    def corrections(self, scores, keep, source, target, has, tokens, ids, active, obs):
        combat, outcomes = super().forward(scores, keep)
        pair = self.pair(source, target).masked_fill(~has, 0)
        strategy = self.memory(scores, tokens, ids, active, obs[:, 6:7].long())
        delta = torch.where(obs[:, 7:8].bool(), combat + pair, strategy)
        return delta.masked_fill(~(keep & (keep.sum(1, keepdim=True) > 1)), 0), outcomes


def gradient_metrics(head):
    groups = (head.final[-1], head.pair.score, head.memory.build[-1], head.memory.route[-1])
    names = ('combat', 'target', 'build', 'route')
    norms = torch.stack([g.weight.grad.float().norm() for g in groups]).tolist()
    return {f'expand_grad_{name}': val for name, val in zip(names, norms)}
