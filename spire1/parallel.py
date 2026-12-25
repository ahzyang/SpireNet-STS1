"""S36 synchronous data parallelism. One optimizer, one EMA, one rollout stream.

Each learner replays a full forward, loss and backward into a persistent gradient
buffer. A single host thread queues the independent CUDA graphs before reduction.
Global minibatch counts include both shards, including non-graph outliers.
"""

import copy
import numpy as np
import torch

from . import s36
from .fast import fits


def partitions(order, small, micro, workers):
    """Split fixed-size blocks evenly. Never discard a rare long observation."""
    ok = small[order]
    regular = order[ok]
    end = len(regular) // micro * micro
    blocks = regular[:end].reshape(-1, micro)
    extra = np.concatenate((regular[end:], order[~ok]))
    # In case of an odd block count the last worker has a shorter queue.
    tails = np.array_split(extra, workers)
    return [(blocks[i::workers], tails[-1 - i]) for i in range(workers)]


class Worker:
    def __init__(self, model, args, sample, layout, *, prewarm=(), pace=None):
        self.pace = pace
        self.net = model.train()
        self.args = args
        self.device = next(model.parameters()).device
        self.layout = layout
        n = args.envs * args.horizon
        x, m = sample
        with torch.cuda.device(self.device):
            params = list(model.parameters())
            self.weights = torch.nn.utils.parameters_to_vector(params).detach()
            self.grad = torch.zeros_like(self.weights)
            with torch.no_grad():
                offset = 0
                for p in params:
                    sl = slice(offset, offset + p.numel())
                    p.set_(self.weights[sl].view_as(p))
                    p.grad = self.grad[sl].view_as(p)
                    offset += p.numel()
            self.data = {k: torch.zeros(n, device=self.device) for k in s36.FIELDS[3:]}
            self.data["obs"] = x[:1].to(self.device).repeat(n, 1)
            self.data["legal"] = m[:1].to(self.device).repeat(n, 1)
            action = int(m[0].nonzero()[0].item())
            self.data["action"] = torch.full((n,), action, device=self.device, dtype=torch.long)
            self.ids = torch.arange(args.micro, device=self.device)
            self.counts = torch.full((4,), float(args.batch), device=self.device)
            extra = len(s36.CONFIDENCE_FIELDS) if getattr(args, "confidence_mode", None) else 0
            if getattr(args, "critic_audit", False):
                extra += len(s36.CRITIC_FIELDS)
            if getattr(args, "lag_audit", False):
                extra += len(s36.LAG_FIELDS)
            self.stats = torch.zeros(8 + extra, device=self.device)
            # All activations die before the next backward replay. Persistent
            # gradients and scores are external to the per-worker scratch pool.
            self.scratch = torch.cuda.graph_pool_handle() if getattr(args, "bucket_step", False) else None
            self.capture_stream = torch.cuda.Stream(device=self.device)
            self.prewarmed = set()
            # Warm all extra shapes before the first private graph pool becomes
            # resident. The temporary EAGER activations can then be released.
            if prewarm:
                self.capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.capture_stream):
                    for rows, extra in prewarm:
                        ids = torch.arange(rows, device=self.device)
                        for _ in range(3):
                            self.accumulate(ids, extra)
                        self.prewarmed.add((rows, extra))
                torch.cuda.current_stream().wait_stream(self.capture_stream)
            self.graph = self.capture(self.ids, layout)
            self.check_storage()

    def capture(self, ids, layout):
        stream = self.capture_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if (len(ids), layout) not in self.prewarmed:
                for _ in range(3):
                    if self.pace is not None:
                        self.pace("warmup")
                    self.accumulate(ids, layout)
                    if self.pace is not None:
                        self.pace.finish()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=self.scratch):
                self.accumulate(ids, layout)
        torch.cuda.current_stream().wait_stream(stream)
        return graph

    def check_storage(self):
        # A reassigned Parameter or gradient would silently invalidate replay.
        offset = 0
        for p in self.net.parameters():
            if (
                p.data_ptr() != self.weights[offset:].data_ptr()
                or p.grad is None
                or p.grad.data_ptr() != self.grad[offset:].data_ptr()
            ):
                raise RuntimeError("Parameter or gradient storage changed after graph capture")
            offset += p.numel()

    def accumulate(self, ids, layout):
        d = {k: a[ids] for k, a in self.data.items()}
        denom, known, hp, batch = self.counts.unbind()
        w = (d["legal"].sum(-1) > 1).float() / denom
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            z = self.net(d["obs"], d["legal"], layout)
        row = s36.backward(self.net, z, d, w, known, hp, batch, self.args, False, 0, None)
        self.stats.add_(row)

    def prepare(self, indices, counts):
        blocks, tail = indices
        with torch.cuda.device(self.device):
            self.grad.zero_()
            self.stats.zero_()
            self.counts.copy_(counts)
            self.blocks = torch.from_numpy(blocks.copy()).to(self.device)
            self.tail = torch.from_numpy(tail.copy()).to(self.device)

    def replay(self):
        with torch.cuda.device(self.device):
            for part in self.blocks.unbind():
                self.ids.copy_(part)
                self.graph.replay()

    def finish(self):
        with torch.cuda.device(self.device):
            if len(self.tail):
                for part in self.tail.split(64):
                    self.accumulate(part, None)


class ParallelS36:
    layout = (96, 40)

    def __init__(self, net, args, sample):
        if not fits(sample[0][:1], sample[1][:1], self.layout).all():
            raise ValueError("Initial state does not fit graph")
        self.fast = self.slow = 0
        self.args = args
        self.workers = [Worker(net, args, sample, self.layout)]
        if args.gradient_worker:
            replica = copy.deepcopy(net).to("cuda:2")
            self.workers.append(Worker(replica, args, sample, self.layout))

    def learn(self, ema, opt, sample):
        primary = self.workers[0]
        args = self.args
        small = fits(sample["obs"], sample["legal"], self.layout)
        for worker in self.workers:
            for k, t in worker.data.items():
                t.copy_(sample[k])
        d = primary.data
        choices = s36.normalize(d)
        for peer in self.workers[1:]:
            peer.data["adv"].copy_(d["adv"])
        metrics = []
        scale = 1.0
        for _ in range(args.epochs):
            for ids in torch.randperm(len(choices), device=primary.device).split(args.batch):
                counts = torch.stack(
                    (
                        choices[ids].sum().float(),
                        d["known"][ids].sum(),
                        d["resolved"][ids].sum(),
                        d["adv"].new_full((), len(ids)),
                    )
                ).clamp_min_(1)
                parts = partitions(ids.cpu().numpy(), small, args.micro, len(self.workers))
                for peer in self.workers[1:]:
                    peer.weights.copy_(primary.weights)
                for worker, shard in zip(self.workers, parts):
                    worker.prepare(shard, counts)
                    self.fast += len(shard[0])
                    self.slow += (len(shard[1]) + 63) // 64
                # Cross-device copies introduce stream dependencies. Queue both
                # shards before running the dynamic path or moving any gradients.
                for worker in self.workers:
                    worker.replay()
                for worker in self.workers:
                    worker.finish()
                for peer in self.workers[1:]:
                    primary.grad.add_(peer.grad.to(primary.device))
                    primary.stats.add_(peer.stats.to(primary.device))
                scores = primary.stats.tolist()
                row, scale = s36.apply_step(primary.net, ema, opt, args, scores, scale, False)
                metrics.append(row)
                if scores[5] > 0.03:
                    break
        for worker in self.workers:
            worker.check_storage()
        return dict(s36.summarize(metrics), minibatches=len(metrics))
