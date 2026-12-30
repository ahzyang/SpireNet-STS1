"""S36 sampling with one blocking GPU read per decision batch.

Bootstrapping and terminal transitions use the same value and reward rules as Actor.
The GPU receives the unmodified engine mask. Its committed mask is also reconstructed
from the saved public state on the CPU, once per fragment, for training.
"""

from time import perf_counter as now
import numpy as np
import torch
from . import s36
from .async_pair import SHORT, TIGHT, WIDE, LARGE, from_counts, bucket_tags
from .fast import fits, lengths
from .model import policy_mask

COMMON = (72, 32)
ACTOR_BUCKETS = ((48, 16), (64, 32), (80, 40), WIDE, LARGE)
PACKED_LAYOUTS = ((*WIDE, 56), (*LARGE, 64), LARGE)


def actor_order(counts, options):
    """Stable permutation by smallest safe graph. Oversize rows sort last."""
    ranks = np.zeros(len(counts), dtype=np.uint8)
    for entities, actions in ACTOR_BUCKETS:
        ranks += (counts > entities) | (options > actions)
    return np.argsort(ranks, kind="stable")


def layout_fits(layout, entities, actions, tokens, batch):
    return (
        entities <= layout[0]
        and actions <= layout[1]
        and (len(layout) == 2 or (tokens is not None and tokens <= batch * layout[2]))
    )


def sample_cdf(p, u):
    cdf = p.cumsum(dim=1)
    total = cdf[:, -1]
    # Strict inequality skips zero-probability plateaus even at the endpoints.
    threshold = torch.minimum(u * total, total * (1.0 - torch.finfo(torch.float32).eps))
    a = (cdf <= threshold[:, None]).sum(1)
    return a, p.gather(1, a[:, None]).squeeze(1).log()


def decide(model, x, m, u, layout, s49=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False, enabled=x.is_cuda):
        z = model(x, m, layout, actor_only=True)
    prob = s36.rollout_dist(z["logits"], z["legal"], x, s49)
    action, logp = sample_cdf(prob, u)
    value = z["value_logits"].softmax(-1) @ model.centers
    return torch.stack((action.float(), logp, value), 1)


def grouped_decision(model, x, mask, uniforms, layout, s49, limit):
    """Bound inference scratch for uncommon long batches, preserving per-row draws."""
    if len(x) <= limit:
        return decide(model, x, mask, uniforms, layout, s49)
    return torch.cat([
        decide(model, a, b, u, layout, s49)
        for a, b, u in zip(x.split(limit), mask.split(limit), uniforms.split(limit), strict=True)
    ], 0)


class RolloutGraphs:
    """Pre-allocated input/output. Replayed only when every state fits."""

    @torch.no_grad()
    def __init__(self, model, n, sample, extended=False, packed=False, *, pace=None, s49=False, compact=False,
                 bucket_actor=False):
        self.s49 = s49
        self.bucket_actor = bucket_actor
        self.compact = compact
        if compact and (not s49 or packed or not extended):
            raise ValueError("Compact inference requires the S49 rollout layouts")
        self.device = next(model.parameters()).device
        self.model = model.eval()
        self.fast = self.slow = self.wide = 0
        self.graphs = {}
        self.long_draws = 0
        self.layouts = PACKED_LAYOUTS if packed else (COMMON, WIDE, LARGE) if extended else (COMMON, WIDE)
        if s49:
            self.layouts = ((48, 16), (64, 32), WIDE) if compact else ((48, 16), (64, 32), WIDE, LARGE)
        batch = n
        if bucket_actor:
            if not compact or n != 304:
                raise ValueError("Expected compact single-device A10 actor")
            self.layouts = ACTOR_BUCKETS
            self.ordered = torch.empty((n, 3), device=self.device)
            self.restored = torch.empty((n, 3))
            self.order_host = torch.empty(n, dtype=torch.long, pin_memory=True)
            self.order_gpu = torch.empty_like(self.order_host, device=self.device)
            self.inputs = [
                torch.empty((n, *v.shape[1:]), dtype=v.dtype, device=self.device) for v in sample
            ] + [torch.empty(n, device=self.device)]
            n //= 2
        self.packed_draws = 0
        x, m = sample
        if not fits(x[:1], m[:1], (56, 32) if packed else COMMON).all():
            raise ValueError("Initial observation does not fit the short graph")
        with torch.cuda.device(self.device):
            self.x = x[:1].to(self.device).repeat(n, 1)
            self.m = m[:1].to(self.device).repeat(n, 1)
            self.u = torch.zeros(n, device=self.device)
            self.host = torch.empty((batch, 3), dtype=torch.float32, pin_memory=True)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # Sequential replays, each result consumed before another graph writes.
                pool = torch.cuda.graph_pool_handle() if extended else None
                for layout in self.layouts:
                    limit = 152 if compact and layout == WIDE else n
                    for _ in range(3):
                        if pace is not None:
                            pace("warmup")
                        grouped_decision(model, self.x, self.m, self.u, layout, s49, limit)
                        if pace is not None:
                            pace.finish()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream, pool=pool):
                        result = grouped_decision(model, self.x, self.m, self.u, layout, s49, limit)
                    self.graphs[layout] = (g, result)
            torch.cuda.current_stream().wait_stream(stream)

    def draw(self, x, m, u, counts, options, tokens=None):
        if self.bucket_actor:
            order = actor_order(counts, options)
            self.order_host.numpy()[:] = order
            self.order_gpu.copy_(self.order_host, non_blocking=True)
            for buf, src in zip(self.inputs, (x, m, u), strict=True):
                buf.copy_(src, non_blocking=True)
            # Reuse one graph bank. Each half is consumed on the actor stream
            # before replay can overwrite the graph's private outputs.
            for start in (0, len(self.x)):
                sl = slice(start, start + len(self.x))
                for src, dst in zip(self.inputs, (self.x, self.m, self.u), strict=True):
                    torch.index_select(src, 0, self.order_gpu[sl], out=dst)
                ids = order[sl]
                self.ordered[sl].copy_(self._replay(counts[ids].max(), options[ids].max(), None))
            self.host.copy_(self.ordered)
            self.restored.numpy()[order] = self.host.numpy()
            return self.restored
        self.x.copy_(x, non_blocking=True)
        self.m.copy_(m, non_blocking=True)
        self.u.copy_(u, non_blocking=True)
        self.host.copy_(self._replay(np.max(counts), np.max(options), tokens))
        return self.host

    def _replay(self, entities, actions, tokens):
        for layout in self.layouts:
            if layout_fits(layout, entities, actions, tokens, len(self.x)):
                self.fast += 1
                self.wide += int(layout[:2] == WIDE)
                self.long_draws += int(layout[:2] == LARGE)
                self.packed_draws += int(len(layout) == 3)
                g, result = self.graphs[layout]
                g.replay()
                break
        else:
            self.slow += 1
            # A rare long state uses the full eager policy, with no truncation.
            result = grouped_decision(
                self.model, self.x, self.m, self.u, None, self.s49, 38 if self.compact else len(self.x)
            )
        return result


def bootstrap_value(model, x):
    tokens, _, _ = model.encode(x)
    return model.value_head(tokens[:, 0]).float().softmax(-1) @ model.centers


@torch.no_grad()
def collect(actor, model, version, *, gate=None):
    from .train import rewards, targets

    started = now()
    env, args = actor.env, actor.args
    s49 = getattr(args, "s49", False)
    n, h = args.envs, args.horizon
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    model.eval()
    # Use views of the original engine arrays throughout. The owners live in env.
    groups, pos = [], 0
    for count, e in env.groups:
        sl = slice(pos, pos + count)
        groups.append((sl, e, e.obs, e.mask, e.terminated, e.truncated, e.won, e.final_obs))
        pos += count
    assert pos == n
    shared = hasattr(actor, "acquire_obs")
    obs = actor.acquire_obs() if shared else torch.empty((h, n, 1761), pin_memory=cuda, dtype=torch.float32)
    legal = torch.empty((h, n, 146), pin_memory=cuda, dtype=torch.bool)
    uniforms = torch.empty((h, n), pin_memory=cuda).uniform_(generator=actor.rng)
    x, masks = obs.numpy(), legal.numpy()
    data = np.empty((h, n, 3), dtype=np.float32)
    next_info = np.empty((h, n, 9), dtype=np.float32)
    term, cut, won = np.empty((3, h, n), dtype=np.bool_)
    tiers = np.empty((h, n), dtype=np.uint8)
    length_hist = np.zeros(241, dtype=np.int64) if shared else None
    fine = getattr(args, "fine_buckets", False)
    if fine:
        from .s49_async import fine_tags
    short = TIGHT if getattr(args, "tight_step", False) else SHORT
    episodes = []
    token_counts = np.empty((h, n), dtype=np.int16) if getattr(args, "solo_overlap", False) else None
    timing = dict(input_s=0.0, decision_s=0.0, env_s=0.0, result_s=0.0)
    wide_start = actor.fast.wide if cuda else 0
    long_start = actor.fast.long_draws if cuda else 0
    packed_start = actor.fast.packed_draws if cuda else 0
    count_public = None
    if getattr(args, "solo_host", False):
        from _solo_lengths import lengths as count_public

    for i in range(h):
        t = now()
        for sl, _, o, m, *_ in groups:
            x[i, sl] = o
            masks[i, sl] = m
        if count_public is not None:
            counts, options = count_public(x[i], masks[i])
        else:
            counts, options = lengths(obs[i], legal[i])
        if token_counts is not None:
            token_counts[i] = counts
        if length_hist is not None:
            length_hist += np.bincount(counts, minlength=len(length_hist))
        # Legal counts here are upper bounds, before committing multi-select picks.
        if fine:
            tiers[i] = fine_tags(counts, options)
        elif getattr(args, "bucket_step", False):
            tiers[i] = bucket_tags(counts, options)
            if s49:
                tiers[i] += (counts > 40) | (options > 16)
        else:
            tiers[i] = from_counts(counts, options, short)
        t1 = now()
        if cuda:
            tokens = int(counts.sum()) if getattr(args, "packed_actor", False) else None
            if gate is not None:
                gate("rollout")
            out = actor.fast.draw(obs[i], legal[i], uniforms[i], counts, options, tokens)
            if gate is not None:
                gate.finish()
        else:
            out = decide(model, obs[i], legal[i], uniforms[i], None, s49)
        data[i] = out.numpy()
        actions = data[i, :, 0].astype(np.int32)
        t2 = now()
        if env.step(actions):
            raise RuntimeError("invalid action")
        t3 = now()
        for sl, _, o, _, ended, cuts, wins, _ in groups:
            next_info[i, sl] = o[:, :9]
            term[i, sl], cut[i, sl], won[i, sl] = ended, cuts, wins
        done = term[i] | cut[i]
        if done.any():
            for sl, _, _, _, _, _, _, final in groups:
                which = done[sl]
                if which.any():
                    next_info[i, sl][which] = final[which, :9]
            episodes.extend(env.pop_episodes())
        timing["input_s"] += t1 - t
        timing["decision_s"] += t2 - t1
        timing["env_s"] += t3 - t2
        timing["result_s"] += now() - t3
    if not np.isfinite(data).all():
        raise FloatingPointError("non-finite rollout decision")
    if gate is not None:
        gate("bootstrap")
    if shared and args.bf16_bootstrap:
        # Reuse the frozen actor without advancing its RNG or stepping the env.
        bx = torch.from_numpy(env.obs)
        bm = torch.from_numpy(env.mask).bool()
        lengths_x, counts_m = lengths(bx, bm)
        boot = actor.fast.draw(bx, bm, uniforms[-1], lengths_x, counts_m)[:, 2].clone()
        if not torch.isfinite(boot).all():
            raise FloatingPointError("non-finite bootstrap value")
    elif shared:
        # Only V(s) is consumed here. Keep FP32 and dynamic compaction.
        boot_x = torch.tensor(env.obs, device=device)
        boot = torch.cat([bootstrap_value(model, xi) for xi in boot_x.split(76)]).cpu()
    elif cuda and getattr(args, "lean_snapshot", False):
        boot_x = torch.tensor(env.obs, device=device)
        boot_m = torch.tensor(env.mask, device=device)
        # The full 304-row FP32 pass can exhaust the capped actor on long decks.
        # The model is per-environment; split only the bootstrap pass, never GAE.
        boot = torch.cat([
            model(xi, mi)["value"] for xi, mi in zip(boot_x.split(32), boot_m.split(32))
        ]).cpu()
    else:
        boot = model(torch.tensor(env.obs, device=device), torch.tensor(env.mask, device=device))["value"].cpu()
    if gate is not None:
        gate.finish()
    valid = policy_mask(obs.flatten(0, 1), legal.flatten(0, 1)).view_as(legal)
    a, logp, v = torch.from_numpy(data).unbind(2)
    actions = a.long()
    if not valid.gather(2, actions[..., None]).all():
        raise RuntimeError("invalid committed action")
    done = term | cut
    y = next_info.reshape(-1, 9)
    hp = (y[:, 0] / np.maximum(1, y[:, 1])).clip(0, 1)
    progress_scale = 1.0 - 0.75 * min(1.0, version / 4000) if s49 else 1.0
    reward = rewards(x.reshape(-1, 1761), y, done.ravel(), won.ravel(), progress_scale)
    raw = dict(
        obs=obs,
        legal=valid,
        action=actions,
        logp=logp.contiguous(),
        value=v.contiguous(),
        end=torch.from_numpy(done),
        won=torch.from_numpy(won),
        cut=torch.from_numpy(cut),
        next_floor=torch.from_numpy(next_info[:, :, 3].copy()),
        next_battle=torch.from_numpy(next_info[:, :, 7] > 0),
        next_hp=torch.from_numpy(hp.reshape(h, n)),
        reward=torch.from_numpy(reward.reshape(h, n)),
    )
    raw.update(targets(raw, boot, 1.0, 0.99, 50.0))
    sample = {k: t.flatten(0, 1) for k, t in raw.items()}
    sample["_tiers"] = tiers.ravel()
    if getattr(args, "episode_aux", False):
        from .episode_aux import EpisodeReservoir
        if not hasattr(actor, "episode_bank"):
            actor.episode_bank = EpisodeReservoir(n, args.seed + version)
        sample["_completed"] = actor.episode_bank.collect(x, done, cut, won, next_info[:, :, 3])
    timing["finish_s"] = now() - started - sum(timing.values())
    timing["actor_wide"] = actor.fast.wide - wide_start if cuda else 0
    timing["actor_large"] = actor.fast.long_draws - long_start if cuda else 0
    timing["actor_packed"] = actor.fast.packed_draws - packed_start if cuda else 0
    if token_counts is not None:
        per_draw = token_counts.mean(axis=1)
        timing["tokens_mean"] = float(per_draw.mean())
        timing["tokens_max_mean"] = float(per_draw.max())
    sample["_timing"] = {k: round(v, 6) for k, v in timing.items()}
    if length_hist is not None:
        sample["_timing"]["entity_hist"] = length_hist.tolist()
    return sample, episodes, version
