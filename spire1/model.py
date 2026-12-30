"""STS1 entity layout + SpireNet blocks, masked additive pointer, distributional critic.
The two forward inputs contain only public observation and legal moves.
"""

import torch
from torch import nn
import torch.nn.functional as F
from .env import native as s, ROOT
from .blocks import Block, hl_gauss_probs
from .structured import Structured
from . import turn

# d, layers, heads, feedforward width, ID width. Names mirror SpireNet presets.
SIZES = {"tiny": (64, 2, 4, 192, 32), "4m": (224, 4, 7, 896, 64), "19m": (384, 8, 8, 1536, 96)}
SIZES.update({name + "-ref": SIZES[name] for name in ("4m", "19m")})
SIZES["4m-rank"] = SIZES["4m-ref"]
SIZES["4m-pair"] = SIZES["4m-ref"]
SIZES["4m-focus"] = SIZES["4m-ref"]
SIZES.update({k:SIZES["19m-ref"] for k in turn.SIZES})


def symlog(x):
    return x.sign() * x.abs().log1p() / 3


def policy_mask(obs, legal):
    """Commit to picks made on a combat multi-select screen (OBS_VERSION 3).

    The engine keeps its reversible click interface. Every final ordered subset
    can be specified without any undo, including an empty subset when allowed.
    Field 3 in an out-of-battle choice may instead be its shop price.
    """
    mask = legal.bool().clone()
    pending = (obs[:, 7] != 0) & (obs[:, 905] == 2) & (obs[:, 28] > 0)
    choices = obs[:, 322:706].reshape(-1, 64, 6)
    picked = (choices[:, :, 0] == 1) & (choices[:, :, 3] != 0)
    mask[:, 81:145] &= ~(pending[:, None] & picked)
    return mask


def compact(valid, limit=None):
    # Move real entries to the front without depending on hidden entities.
    count = int(valid.sum(-1).max().item()) if limit is None else limit
    idx = valid.to(torch.uint8).argsort(dim=1, descending=True, stable=True)[:, :count]
    return idx, valid.gather(1, idx)


def take(x, idx):
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def head(d, n):
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n))


class Catalog(nn.Module):
    """Shared ID and public effect lookup. Upgrades use distinct facts even with text on."""

    def __init__(self, facts, h):
        super().__init__()
        facts = torch.as_tensor(facts.copy()).float()
        self.register_buffer("facts", symlog(facts), persistent=False)
        self.id = nn.Embedding(len(facts), h)
        self.prior = nn.Sequential(nn.Linear(facts.size(-1), h), nn.GELU(), nn.Linear(h, h))

    def forward(self):
        return F.pad(self.id.weight + self.prior(self.facts), (0, 0, 1, 0))


class Spire1(nn.Module):
    def __init__(self, size="4m", text=False):
        super().__init__()
        self.size, self.use_text = size, text
        d, n, heads, ff, h = SIZES[size]
        self.cards = Catalog(s.CARD_FACTS.reshape(-1, 60), h)
        self.relics = Catalog(s.RELIC_FACTS, h)
        self.potions = Catalog(s.POTION_FACTS, h)
        self.register_buffer(
            "aim", F.pad(torch.tensor(s.POTION_FACTS[:, 4].copy()).bool(), (1, 0)), persistent=False
        )
        self.role = nn.Embedding(13, h)
        self.foe = nn.Embedding(256, h)
        self.intent = nn.Embedding(64, h)
        self.choice = nn.Embedding(16, h)
        self.screen = nn.Embedding(16, h)
        self.boss = nn.Embedding(256, h)
        self.event = nn.Embedding(128, h)
        self.room = nn.Embedding(24, h)
        self.seat = nn.Embedding(5, 64)
        self.asc = nn.Embedding(21, 64)
        self.global_in = nn.Linear(32, h)
        self.register_buffer(
            "categorical", torch.tensor([6, 8, 9, 15, 17, 18, 19, 20, 21]), persistent=False
        )
        self.player_in = nn.Linear(95 + 64, h)
        self.mon_in = nn.Linear(52, h)
        self.hand_in = nn.Linear(6, h)
        self.choice_in = nn.Linear(6, h)
        self.path_in = nn.Linear(14, h)
        self.relic_counter = nn.Linear(1, h)
        self.slot = nn.Embedding(100, h)
        self.project = nn.Linear(h, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, 64) for _ in range(n))
        self.norm = nn.LayerNorm(d)
        self.act_kind = nn.Embedding(6, d)
        self.src = nn.Linear(d, d, bias=False)
        self.tgt = nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d * 2, d)
        self.score = nn.Linear(d, 1, bias=False)
        self.value_head = head(d, 51)
        self.win = head(d, 1)
        self.floor = head(d, 1)
        self.hp = head(d, 1)
        ranking = size in ("4m-rank", "4m-pair", "4m-focus")
        self.structured = Structured(d) if size.endswith("-ref") or ranking or size in turn.SIZES else None
        self.ranker = None
        if ranking:
            from .rank4 import FocusRanker, ResidualRanker
            self.ranker = FocusRanker(d) if size == "4m-focus" else ResidualRanker(d)
        self.register_buffer("edges", torch.linspace(-0.5, 2.5, 52))
        self.register_buffer("centers", (self.edges[1:] + self.edges[:-1]) / 2)
        # The fixed action mapping points into the unpadded entity bank.
        src = []
        tgt = []
        kind = []
        for i in range(146):
            if i < 50:
                a, b, c = 7 + i // 5, 2 + i % 5, 0
            elif i < 75:
                a, b, c = 17 + (i - 50) // 5, 2 + i % 5, 1
            elif i < 80:
                a, b, c = 17 + i - 75, 0, 2
            elif i == 80:
                a, b, c = 1, 0, 3
            elif i < 145:
                a, b, c = 22 + i - 81, 0, 4
            else:
                a, b, c = 1, 0, 5
            src.append(a)
            tgt.append(b)
            kind.append(c)
        for key, val in [("source", src), ("target", tgt), ("akind", kind)]:
            self.register_buffer(key, torch.tensor(val), persistent=False)
        # Optional NLP experiment. At initialization it does not alter any score.
        if text:
            import numpy as np

            table = torch.from_numpy(np.load(ROOT / "data/card_text.npy", allow_pickle=False))
            assert table.shape == (371, 1024)
            self.register_buffer("text_table", table, persistent=False)
            self.language = nn.Linear(1024, h, bias=False)
            nn.init.zeros_(self.language.weight)
        # Avoid an optimistic critic prior for untrained low-floor policies.
        with torch.no_grad():
            self.value_head[-1].bias.copy_(-4 * self.centers.abs())
        if size in turn.PLUS:
            from .expand import ExpandedTurn
            self.turn = ExpandedTurn(d, turn.PLUS[size])
        else:
            self.turn = turn.Turn(d,turn.SIZES[size]) if size in turn.SIZES else None

    def encode(self, o, entity_limit=None, token_budget=None, *, slots=False):
        B = o.shape[0]
        g = o[:, :32]
        char = o[:, 1697:]
        cond = self.seat(char[:, 0].long()) + self.asc(g[:, 5].long())
        cards = self.cards()
        relics = self.relics()
        pots = self.potions()
        if self.use_text:
            cards = cards + F.pad(self.language(self.text_table).repeat(2, 1), (0, 0, 1, 0))

        def card(z):
            # Index zero is the constant padding row. Excluding its backward
            # accumulation avoids thousands of atomic adds to the same address.
            return F.embedding(z[..., 0].long() + 371 * (z[..., 1] > 0).long(), cards, padding_idx=0)

        def positions(n):
            return self.slot.weight[:n][None]

        # Keep identifiers categorical. Numeric state is symlog scaled.
        gf = g.clone()
        gf.index_fill_(1, self.categorical, 0.0)
        glob = (
            self.global_in(symlog(gf))
            + self.screen(g[:, 6].long())
            + self.room(g[:, 8].long())
            + self.event(g[:, 9].long())
            + self.boss(g[:, 15].long())
        )
        player = self.player_in(symlog(torch.cat([o[:, 898:993], char], -1)))
        bank = []
        mask = []

        def put(tag, x, m):
            bank.append(x + self.role.weight[tag])
            mask.append(m)

        put(0, torch.stack([glob, player], 1), torch.ones((B, 2), device=o.device, dtype=torch.bool))
        z = o[:, 993:1253].view(B, 5, 52)
        put(
            1,
            self.foe(z[..., 0].long())
            + self.intent(z[..., 7].long())
            + self.mon_in(symlog(z))
            + positions(5),
            z[..., 0] > 0,
        )
        hand = o[:, 1253:1313].view(B, 10, 6)
        put(2, card(hand) + self.hand_in(symlog(hand)) + positions(10), hand[..., 0] > 0)
        pot = g[:, 17:22].long()
        put(3, F.embedding(pot, pots, padding_idx=0) + positions(5), pot > 0)
        z = o[:, 322:706].view(B, 64, 6)
        k = z[..., 0].long()
        v = z[..., 1].long()
        c = ((k == 1) | (k == 13)).long()
        # In Match and Keep the third field denotes a face-down slot, not an upgrade.
        upgrade = (k == 1) & (v > 0) & (z[..., 2] > 0)
        table = (
            F.embedding(c * v + 371 * upgrade.long(), cards, padding_idx=0)
            + F.embedding(v * (k == 2), relics, padding_idx=0)
            + F.embedding(v * (k == 3), pots, padding_idx=0)
        )
        put(4, table + self.choice(k) + self.choice_in(symlog(z)) + positions(64), k > 0)
        deck = o[:, 706:898].view(B, 96, 2)
        put(5, card(deck), deck[..., 0] > 0)
        z = o[:, 32:112].view(B, 40, 2)
        put(
            6,
            F.embedding(z[..., 0].long(), relics, padding_idx=0) + self.relic_counter(symlog(z[..., 1:2])),
            z[..., 0] > 0,
        )
        # Seven nodes and their outgoing edge bits per row. The current coordinates are in g.
        path = o[:, 112:322].view(B, 15, 14)
        put(7, self.path_in(symlog(path)) + positions(15), path.abs().sum(-1) > 0)
        piles = o[:, 1313:1697].view(B, 3, 64, 2)
        count = (piles[..., 0] > 0).sum(2)
        pooled = card(piles).sum(2) / count.clamp_min(1).sqrt()[..., None]
        put(8, pooled + self.role.weight[9:12][None], count > 0)
        valid = torch.cat(mask, 1)
        ids, active = compact(valid, entity_limit)
        x = self.project(take(torch.cat(bank, 1), ids))
        if self.structured is not None:
            x, cond = self.structured(x, ids, active, cond)
        if token_budget is not None:
            from .packed_actor import packed_forward

            x = packed_forward(self, x, active, cond, token_budget)
        else:
            for block in self.blocks:
                x = block(x, active[:, None, None, :], cond)
            x = self.norm(x)
        # source and target references are remapped through the same stable compaction.
        where = valid.long().cumsum(1) - 1
        targets = torch.cat([hand[..., 4].bool(), self.aim[pot]], 1)
        if slots:
            return x, where, targets, ids, active
        return x, where, targets

    def forward(self, obs, legal, layout=None, *, actor_only=False, action_features=False):
        legal = policy_mask(obs, legal)
        if layout is None and not legal.any(-1).all():
            raise ValueError("empty legal mask on decision frame")
        budget = layout[2] if actor_only and layout is not None and len(layout) == 3 else None
        plus = self.size in turn.PLUS
        encoded = self.encode(obs, layout[0] if layout is not None else None, budget, slots=plus)
        x, where, targets = encoded[:3]
        g = x[:, 0]
        player = x[:, 1]
        a, keep = compact(legal, layout[1] if layout is not None else None)
        si = self.source[a]
        ti = self.target[a]
        source = take(x, where.gather(1, si).clamp_min(0))
        target = take(x, where.gather(1, ti).clamp_min(0))
        has = (ti != 0) & targets.gather(1, (si - 7).clamp(0, 14))
        h = self.act_kind(self.akind[a]) + self.src(source) + self.tgt(target) * has[..., None]
        ctx = self.query(torch.cat((g, player), -1))
        scores = (
            self.structured.action(h, ctx) if self.structured is not None else torch.tanh(h + ctx[:, None])
        )
        action = self.score(scores).squeeze(-1).float()
        if action_features:
            return dict(scores=scores,ids=a,keep=keep,base=action)
        aux_turn = {}
        if self.turn is not None and not self.turn.bypass:
            if plus:
                diff, outcomes = self.turn.corrections(
                    scores, keep, source, target, has, x, encoded[3], encoded[4], obs
                )
                action = action + diff
            else:
                diff, outcomes = self.turn(scores,keep)
                use = obs[:,7:8].bool() & (keep.sum(1,keepdim=True)>1) & keep
                action = action + diff.masked_fill(~use,0)
            if not actor_only:
                aux_turn = dict(turn_ids=a,turn_keep=keep,turn_outcomes=outcomes)
        if self.ranker is not None:
            screen = obs[:, 6].long()
            if self.size == "4m-focus":
                screen = screen.masked_fill(obs[:, 7].bool(), 0)
            delta = self.ranker(scores, keep, screen)
            if self.size == "4m-pair":
                from .rank4 import paired_logits
                action = paired_logits(action, delta, keep)
            elif self.size == "4m-focus":
                from .rank4 import FOCUS_MARGIN, paired_logits
                action = paired_logits(action, delta, keep, max_gap=FOCUS_MARGIN)
            else:
                action = action + delta
        logits = obs.new_full(legal.shape, -torch.inf).scatter(1, a, action.masked_fill(~keep, -torch.inf))
        bins = self.value_head(g).float()
        if actor_only:
            # The rollout needs only the policy and value distribution. Keep the
            # learner and exported policy heads and state_dict unchanged.
            return dict(legal=legal, logits=logits, value_logits=bins)
        return dict(
            legal=legal,
            logits=logits,
            value_logits=bins,
            value=bins.softmax(-1) @ self.centers,
            pwin_logit=self.win(g)[:, 0].float(),
            floors_pred=self.floor(g)[:, 0].float(),
            hp_pred=self.hp(g)[:, 0].float().sigmoid(),
            **aux_turn,
        )

    def value_dist(self, y):
        return hl_gauss_probs(y, self.edges, -0.5, 2.5, 0.05)
