"""PPO with one-fragment policy lag, staged transfers and length buckets.

The actor thread submits the next upload on a separate CUDA stream. At handoff
the learner copies that staging buffer into the fixed storage captured by its
graphs. The model snapshot and rollout order are unchanged. No stale queue.
"""

import copy
import time

import numpy as np
import torch

from . import s36
from .fast import fits, lengths
from .parallel import Worker

SHORT = (64, 16)
TIGHT = (56, 16)
WIDE = (96, 40)
SMALL = (48, 16)
LARGE = (128, 80)


def bucket_tags(n, a):
    """Pick the smallest safe layout. Class 4 always uses the unbounded path."""
    if (a <= 0).any():
        raise ValueError("Empty action set")
    tags = np.zeros_like(n, dtype=np.uint8)
    for entities, actions in (SMALL, SHORT, WIDE, LARGE):
        tags += (n > entities) | (a > actions)
    return tags


def next_lr_ceiling(current, peak):
    """Conservative cap for the next rollout, in addition to the within-batch KL brake."""
    import math
    if not (0.25 <= current <= 1.0 and math.isfinite(peak)):
        raise ValueError("Invalid KL feedback state")
    if peak > 0.03:
        return max(0.25, 0.5 * current)
    if peak > 0.018:
        return max(0.25, 0.8 * current)
    if peak < 0.010:
        return min(1.0, 1.06 * current)
    return current


def bucket_plan(order, tiers, micro, share=0, wide=128):
    """Partition one minibatch, pushing remainders upward without dropping or repeating rows."""
    tags = tiers[order]
    rest = order[:0]
    parts = []
    for tag, size in enumerate((micro, micro, wide, 64)):
        values = np.concatenate((order[tags == tag], rest))
        end = len(values) // size * size
        parts.append(values[:end].reshape(-1, size))
        rest = values[end:]
    tail = np.concatenate((rest, order[tags >= 4]))
    quota = len(order) * share // (100 * micro)
    taken = []
    for idx in (1, 0):
        n = min(quota, len(parts[idx]))
        taken.append(parts[idx][:n])
        parts[idx] = parts[idx][n:]
        quota -= n
    return parts, np.concatenate(taken), tail


@torch.no_grad()
def flat_step(weights, grad, average, opt, args, scores, scale):
    """Same task-specific KL brake and AdamW states, one vector norm and one EMA kernel."""
    brake = 0.004 if getattr(args, "s49", False) else 0.01
    scale = min(scale, brake / max(brake, scores[5]))
    frozen = []
    for group in opt.param_groups:
        group["lr"] = args.lr * scale
        if "turn_role" in group:
            from .turn import multiplier
            group["lr"] *= multiplier(group,opt.param_groups[0]["ema_steps"])
            if "expand_plan" in group and group["lr"] == 0:
                frozen.extend((p, p.grad) for p in group["params"] if p.grad is not None)
    if frozen:
        # Ignore frozen layers when clipping. Preserve captured flat gradient storage.
        torch._foreach_zero_([g for _, g in frozen])
    norm = torch.linalg.vector_norm(grad)
    if not torch.isfinite(norm):
        raise FloatingPointError("non-finite flat gradient")
    grad.mul_((1.0 / (norm + 1e-6)).clamp_max_(1.0))
    try:
        for p, _ in frozen:
            p.grad = None  # skip AdamW moments and per-tensor steps, including decay
        opt.step()
    finally:
        for p, view in frozen:
            p.grad = view
    group = opt.param_groups[0]
    count = group.get("ema_steps", 0)
    average.lerp_(weights, s36.ema_rate(args.ema, count))
    group["ema_steps"] = count + 1
    return scores + [float(norm), scale], scale


def from_counts(n, a, short=SHORT):
    if (a == 0).any():
        raise ValueError("Empty action set")
    wide = (n > short[0]) | (a > short[1])
    dynamic = (n > WIDE[0]) | (a > WIDE[1])
    return wide.astype(np.uint8) + dynamic.astype(np.uint8)


def classify(obs, legal, short=SHORT):
    return from_counts(*lengths(obs, legal), short)


def schedule(order, tiers, micro, wide):
    """Use full short blocks. Fill spare wide slots with leftover short rows."""
    tags = tiers[order]
    short = order[tags == 0]
    end = len(short) // micro * micro
    large = np.concatenate((short[end:], order[tags == 1]))
    stop = len(large) // wide * wide
    return (
        short[:end].reshape(-1, micro),
        large[:stop].reshape(-1, wide),
        np.concatenate((large[stop:], order[tags == 2])),
    )


def share_short(blocks, batch_size):
    """At most a quarter of this minibatch, using existing full short blocks only."""
    count = min(max(0, len(blocks) - 1), batch_size // (4 * blocks.shape[1]))
    return blocks[count:], blocks[:count]


@torch.no_grad()
def flat_parameters(model):
    """A single cross-device copy per new EMA snapshot; all buffers are constant in S36."""
    params = list(model.parameters())
    if any(p.requires_grad for p in params):
        raise ValueError("Only frozen actor/EMA parameter storage may be rebound")
    flat = torch.nn.utils.parameters_to_vector(params)
    offset = 0
    for p in params:
        p.set_(flat[offset : offset + p.numel()].view_as(p))
        offset += p.numel()
    return flat


class AsyncPair:
    def __init__(self, net, args, sample, ema, acting, *, pace=None):
        self.pace = pace
        if pace is not None and (args.actor_gpu or not args.bucket_step or args.shard_percent or args.pipeline):
            raise ValueError("Paced replay requires an unsharded synchronous bucket learner")
        self.short = TIGHT if getattr(args, "tight_step", False) else SHORT
        if not fits(sample[0][:1], sample[1][:1], self.short).all():
            raise ValueError("Initial observation does not fit the short graph")
        self.args = args
        self.bucketed = getattr(args, "bucket_step", False)
        self.single = args.actor_gpu == 0
        self.solo_overlap = self.single and getattr(args, "solo_overlap", False)
        if not self.single or self.solo_overlap:
            self.source = flat_parameters(ema)
            self.target = flat_parameters(acting)
        cfg = copy.copy(args)
        cfg.micro = min(128, max(32, args.micro // 2))
        self.wide_learner = getattr(args, "wide_learner", False)
        if self.wide_learner:
            cfg.micro = 256
        self.wide = cfg.micro
        limited = self.bucketed and not self.single and bool(getattr(args, "learner_mib", None))
        shapes = ((args.micro, self.short), (args.micro, SMALL), (64, LARGE)) if limited else ()
        self.worker = w = Worker(net, cfg, sample, WIDE, prewarm=shapes, pace=pace)
        self.short_ids = torch.arange(args.micro, device=w.device)
        self.short_graph = w.capture(self.short_ids, self.short)
        if self.bucketed:
            self.large_ids = torch.arange(64, device=w.device)
            self.bucket_graphs = (
                (self.short_ids, w.capture(self.short_ids, SMALL)),
                (self.short_ids, self.short_graph),
                (w.ids, w.graph),
                (self.large_ids, w.capture(self.large_ids, LARGE)),
            )
        w.check_storage()
        self.fast = self.slow = 0
        self.helper = None
        self.helper_copy = None
        if getattr(args, "assist_actor", False):
            # Inference reads a frozen EMA. This other model runs on its own stream
            # and sees the live learner parameters for one minibatch at a time.
            replica = copy.deepcopy(net).to("cuda:1")
            self.helper = Worker(replica, args, sample, self.short)
            self.helper_stream = torch.cuda.Stream(device=self.helper.device)
            self.helper_stream.wait_stream(torch.cuda.current_stream(self.helper.device))
            self.extra_grad = torch.empty_like(w.grad)
            self.extra_stats = torch.empty_like(w.stats)
        if self.single:
            # Share the learner with the actor. No second device buffer or pinned host copy.
            return
        # The pinned host memory is reused only after the previous transfer has completed.
        self.host = {k: torch.empty_like(v, device="cpu", pin_memory=True) for k, v in w.data.items()}
        # On a capped learner, stage in pinned RAM and upload directly in accept().
        # upload.wait_stream and helper_copy fence both consumers before host reuse.
        self.next = self.host if limited else {k: torch.empty_like(v) for k, v in w.data.items()}
        self.upload = torch.cuda.Stream(device=w.device)
        self.upload.wait_stream(torch.cuda.current_stream(w.device))
        self.pending = None
        self.current = None

    @torch.no_grad()
    def snapshot(self):
        # The rollout model is a distinct frozen copy. Never rebind self.source:
        # flat_step always maintains the checkpoint/evaluation EMA there.
        online = getattr(self.args, "acting_weights", "ema") == "online"
        self.target.copy_(self.worker.weights if online else self.source)

    def stage(self, sample):
        """Producer, invoked exactly once at the end of each actor fragment."""
        started = time.monotonic()
        with torch.cuda.device(self.worker.device), torch.cuda.stream(self.upload):
            self.upload.synchronize()
            if self.helper_copy is not None:
                self.helper_copy.synchronize()
            for k in s36.FIELDS:
                self.host[k].copy_(sample[k])
                if self.next is not self.host:
                    self.next[k].copy_(self.host[k], non_blocking=True)
            tiers = sample.get("_tiers")
            if tiers is None:
                sizes = lengths(sample["obs"], sample["legal"])
                tiers = bucket_tags(*sizes) if self.bucketed else from_counts(*sizes, self.short)
            self.pending = tiers, time.monotonic() - started

    def accept(self):
        """Consumer, before launching the next fragment. Allow staged storage reuse."""
        if self.pending is None:
            raise RuntimeError("Missing staged rollout")
        self.current, self.pending = self.pending, None
        stream = torch.cuda.current_stream(self.worker.device)
        stream.wait_stream(self.upload)
        for k, dst in self.worker.data.items():
            dst.copy_(self.next[k], non_blocking=True)
        self.upload.wait_stream(stream)
        if self.bucketed and self.helper is not None:
            # Use pinned CPU data on the helper instead of a full inter-device
            # rollout copy. Only normalized advantages must follow normalization.
            with torch.cuda.device(self.helper.device), torch.cuda.stream(self.helper_stream):
                for k, dst in self.helper.data.items():
                    if k != "adv":
                        dst.copy_(self.host[k], non_blocking=True)
                self.helper_copy = self.helper_stream.record_event()

    def bucket_minibatch(self, order, tiers, counts):
        w = self.worker
        blocks, extra, tail = bucket_plan(order, tiers, self.args.micro, self.args.shard_percent, self.wide)
        packed = np.concatenate([a.ravel() for a in blocks] + [tail])
        ids = torch.from_numpy(packed).to(w.device, non_blocking=True)
        if len(extra):
            h = self.helper
            self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
            with torch.cuda.device(h.device), torch.cuda.stream(self.helper_stream):
                h.weights.copy_(w.weights, non_blocking=True)
                h.counts.copy_(counts, non_blocking=True)
                h.grad.zero_()
                h.stats.zero_()
                h.blocks = torch.from_numpy(extra).to(h.device, non_blocking=True)
                h.replay()
            self.assisted += extra.size
        w.grad.zero_()
        w.stats.zero_()
        w.counts.copy_(counts)
        pos = 0
        for part, (buffer, graph) in zip(blocks, self.bucket_graphs):
            for group in ids[pos : pos + part.size].view(part.shape).unbind():
                if self.pace is not None:
                    self.pace("microbatch")
                buffer.copy_(group)
                graph.replay()
                if self.pace is not None:
                    self.pace.finish()
            pos += part.size
            self.fast += len(part)
        if len(tail):
            for ix in ids[pos:].split(64):
                if self.pace is not None:
                    self.pace("tail")
                w.accumulate(ix, None)
                if self.pace is not None:
                    self.pace.finish()
                self.slow += 1
        if len(extra):
            with torch.cuda.device(h.device), torch.cuda.stream(self.helper_stream):
                self.extra_grad.copy_(h.grad, non_blocking=True)
                self.extra_stats.copy_(h.stats, non_blocking=True)
            torch.cuda.current_stream(w.device).wait_stream(self.helper_stream)
            w.grad.add_(self.extra_grad)
            w.stats.add_(self.extra_stats)
        return (
            w.stats.tolist(),
            blocks[0].size + blocks[1].size + extra.size,
            blocks[2].size + blocks[3].size,
            tail.size,
        )

    def minibatch(self, order, tiers, counts):
        if self.bucketed:
            return self.bucket_minibatch(order, tiers, counts)
        w = self.worker
        short, wide, dynamic = schedule(order, tiers, self.args.micro, self.wide)
        n_short = short.size
        assisted = False
        if self.helper is not None:
            short, extra = share_short(short, len(order))
            if len(extra):
                assisted = True
                h = self.helper
                self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
                with torch.cuda.stream(self.helper_stream):
                    h.weights.copy_(w.weights, non_blocking=True)
                    h.prepare((extra, np.empty(0, dtype=np.int64)), counts)
                    h.replay()
                self.assisted += extra.size
        w.grad.zero_()
        w.stats.zero_()
        w.counts.copy_(counts)
        # Enqueue all indices before issuing any graph, avoiding mid-backward host sync.
        tiny_ids, large_ids, rest = (torch.from_numpy(a).to(w.device) for a in (short, wide, dynamic))
        for block in tiny_ids.unbind():
            self.short_ids.copy_(block)
            self.short_graph.replay()
        for block in large_ids.unbind():
            w.ids.copy_(block)
            w.graph.replay()
        if len(rest):
            for ix in rest.split(min(64, self.wide)):
                w.accumulate(ix, None)
                self.slow += 1
        if assisted:
            # Both shards used full-minibatch denominators. Sum before a single
            # clipping/AdamW/EMA update. Do not synchronize the actor's stream.
            with torch.cuda.stream(self.helper_stream):
                self.extra_grad.copy_(h.grad, non_blocking=True)
                self.extra_stats.copy_(h.stats, non_blocking=True)
            torch.cuda.current_stream(w.device).wait_stream(self.helper_stream)
            w.grad.add_(self.extra_grad)
            w.stats.add_(self.extra_stats)
        self.fast += n_short // self.args.micro + len(wide)
        return w.stats.tolist(), n_short, wide.size, dynamic.size

    def learn(self, ema, opt, sample, *, team=None):
        w = self.worker
        d = w.data
        if self.pace is not None:
            self.pace("transfer")
        if self.single:
            started = time.monotonic()
            tiers = sample.get("_tiers")
            if tiers is None:
                tiers = classify(sample["obs"], sample["legal"], self.short)
            for k, dest in d.items():
                dest.copy_(sample[k])
            staging_s = time.monotonic() - started
        else:
            if self.current is None:
                raise RuntimeError("accept the staged rollout before learning")
            tiers, staging_s = self.current
            self.current = None
        choices = s36.normalize(d) if team is None else team.normalize(d)
        self.assisted = 0
        if self.helper is not None:
            # Copy after global advantage normalization, before any learner writes.
            self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
            with torch.cuda.stream(self.helper_stream):
                for k, v in d.items():
                    if not self.bucketed or k == "adv":
                        self.helper.data[k].copy_(v, non_blocking=True)
        if self.pace is not None:
            self.pace.finish()
        feedback = getattr(self.args, "kl_feedback", False)
        ceiling = opt.param_groups[0].get("rollout_lr_cap", 1.0) if feedback else 1.0
        metrics, scale = [], ceiling
        completed = sample.get("_completed", [])
        used = 0
        aux_loss = []
        rank = getattr(self,"cf_rank",None)
        if rank is not None:
            rank.begin()
        n_short = n_wide = n_dynamic = 0
        for _ in range(self.args.epochs):
            order = torch.randperm(len(choices), device=w.device)
            host_order = order.cpu().numpy()
            width = self.args.batch if team is None else team.width(self.args.batch)
            totals = None if team is None else team.counts(d, choices, order, width)
            for j, begin in enumerate(range(0, len(order), width)):
                ids = order[begin : begin + width]
                if totals is None:
                    counts = torch.stack(
                        (
                            choices[ids].sum().float(),
                            d["known"][ids].sum(),
                            d["resolved"][ids].sum(),
                            d["adv"].new_full((), len(ids)),
                        )
                    ).clamp_min_(1)
                else:
                    counts = totals[j]
                scores, n, m, r = self.minibatch(host_order[begin : begin + len(ids)], tiers, counts)
                probe = rank.add(w,j+1) if rank is not None else None
                if used < len(completed):
                    from .episode_aux import auxiliary
                    block = completed[used:used+16]
                    extra = auxiliary(w.net, block, w.device)
                    extra.backward()
                    aux_loss.append(extra.detach())
                    used += len(block)
                if team is not None:
                    scores = team.merge(w.grad, scores)
                n_short += n
                n_wide += m
                n_dynamic += r
                if self.pace is not None:
                    self.pace("optimizer")
                if self.wide_learner or self.solo_overlap:
                    row, scale = flat_step(w.weights, w.grad, self.source, opt, self.args, scores, scale)
                else:
                    row, scale = s36.apply_step(w.net, ema, opt, self.args, scores, scale, False)
                if self.pace is not None:
                    self.pace.finish()
                if probe is not None:
                    old_head,record = probe
                    record["head_step"] = float((w.net.score.weight.detach()-old_head).norm())
                    w.check_storage()
                metrics.append(row)
                pending = getattr(self, "publish_pending", None)
                if pending is not None and len(metrics) == self.args.publish_after:
                    pending()
                    self.publish_pending = None
                if scores[5] > 0.03:
                    break
        w.check_storage()
        if self.helper is not None:
            self.helper.check_storage()
        detail = {}
        if feedback:
            opt.param_groups[0]["rollout_lr_cap"] = next_lr_ceiling(
                ceiling, max(m[5] for m in metrics)
            )
        if getattr(self.args, "lag_stats", False):
            detail = {
                "lr_ceiling": ceiling, "kl_feedback": feedback,
                "first_kl": metrics[0][5], "max_kl": max(m[5] for m in metrics),
                "last_kl": metrics[-1][5], "kl_stop": metrics[-1][5] > 0.03,
                "mb_kl": [round(m[5], 8) for m in metrics],
                "mb_lr": [self.args.lr * m[-1] for m in metrics],
                "base_lr": self.args.lr, "kick_pi": self.args.kick_pi,
                "kick_v": self.args.kick_v, "acting_weights": self.args.acting_weights,
                "publish_after": self.args.publish_after,
            }
            if getattr(self.args, "lag_audit", False):
                detail["mb_grad_norm"] = [m[-2] for m in metrics]
                detail["mb_clipped"] = [
                    sum(m[-2-len(s36.LAG_FIELDS)+i] for i,k in enumerate(s36.LAG_FIELDS)
                        if k.endswith("_clipped")) for m in metrics
                ]
                detail["mb_choices"] = [m[8] for m in metrics]
        if rank is not None:
            detail["cf19"] = rank.detail()
        if "_completed" in sample:
            from .episode_aux import label_counts
            detail.update(episode_available=len(completed), episode_used=used,
                          episode_acts=label_counts(completed[:used]),
                          episode_loss=float(torch.stack(aux_loss).mean()) if aux_loss else None)
        return dict(
            s36.summarize(metrics),
            **detail,
            minibatches=len(metrics),
            staging_s=round(staging_s, 4),
            short_rows=n_short,
            wide_rows=n_wide,
            dynamic_rows=n_dynamic,
            assisted_rows=self.assisted,
        )
