"""Short S36 trials. The third device holds master state and rollout storage.
Only the two compute GPUs own forward/backward graphs, each with one minibatch.
The single rollout-end value pass can use a frozen copy on the storage device.
"""

import copy
import os
import time
from contextlib import contextmanager

import numpy as np
import torch

from . import s36
from .async_pair import AsyncPair, bucket_tags, flat_parameters, flat_step
from .fast import lengths


def validate_trial(args):
    if not (
        os.environ.get("SPIRE_TRIO014_TRIAL") == "1"
        and args.async_pair
        and args.bucket_step
        and args.bf16
        and not args.fp8
        and not args.gradient_worker
        and args.actor_gpu == 1
        and args.device == "cuda"
        and args.epochs == 1
        and args.batch == 8192
        and args.horizon == 256
        and 32 <= args.envs <= 304
        and args.micro in (128, 256, 384)
        and args.learner_mib
        and args.gpu_mib <= 2560
        and args.updates is not None
        and 2 <= args.updates <= 16
        and args.run.startswith("pair01-")
        and args.run.replace("-", "").isalnum()
        and args.resume
        and args.packed_save
    ):
        raise ValueError("Storage GPU is available only to the bounded, isolated 0+1+4 trial")


@torch.no_grad()
def bind_master(net):
    """Keep optimizer parameter identities, with contiguous FP32 weight and gradient copies."""
    params = list(net.parameters())
    weights = torch.nn.utils.parameters_to_vector(params)
    grad = torch.zeros_like(weights)
    offset = 0
    for p in params:
        sl = slice(offset, offset + p.numel())
        p.set_(weights[sl].view_as(p))
        p.grad = grad[sl].view_as(p)
        offset += p.numel()
    return weights, grad


def prepare(data, shuffled, order, team=None):
    """Normalize before shuffling the entire fragment. Counts span both compute shards."""
    choices = s36.normalize(data) if team is None else team.normalize(data)
    for k, v in data.items():
        torch.index_select(v, 0, order, out=shuffled[k])
    return choices.index_select(0, order)


def denominators(shuffled, choices, sl):
    known, resolved = shuffled["known"][sl], shuffled["resolved"][sl]
    return torch.stack(
        (choices[sl].sum().float(), known.sum(), resolved.sum(), known.new_full((), len(known)))
    ).clamp_min_(1)


@contextmanager
def measured(events, label, stream):
    """Stream intervals include DMA/ordering waits. They are not hardware SM usage."""
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    yield
    stop.record(stream)
    events.append((label, start, stop))


class TimedBootstrap(torch.nn.Module):
    def __init__(self, frozen, events):
        super().__init__()
        self.frozen = frozen
        self.events = events

    def forward(self, x, mask):
        with measured(self.events, "bootstrap", torch.cuda.current_stream(x.device)):
            return self.frozen(x, mask)


class StorePair(AsyncPair):
    def __init__(self, net, args, sample, ema, acting):
        self.store = next(net.parameters()).device
        if self.store != torch.device("cuda:2") or torch.cuda.current_device() != 0:
            raise ValueError("Wrong master or learner device")
        cfg = copy.copy(args)
        cfg.envs, cfg.horizon = args.batch, 1
        self.actor_events = []
        if args.store_bootstrap:
            self.bootstrap = TimedBootstrap(copy.deepcopy(acting).to(self.store), self.actor_events).eval()
            self.boot_weights = flat_parameters(self.bootstrap)
        super().__init__(copy.deepcopy(net).to("cuda:0"), cfg, sample, ema, acting)
        self.args = args
        self.weights, self.grad = bind_master(net)
        n = args.envs * args.horizon
        self.host = {
            k: torch.empty((n, *v.shape[1:]), dtype=v.dtype, device="cpu", pin_memory=True)
            for k, v in self.worker.data.items()
        }

        def full():
            return {k: torch.empty_like(v, device=self.store) for k, v in self.host.items()}

        # Upload the next rollout while learning. Shuffle once, so inter-device
        # transfers are contiguous even for the partial minibatch at the end.
        self.read, self.next, self.shuffled = full(), full(), full()
        self.upload = torch.cuda.Stream(device=self.store)
        self.upload.wait_stream(torch.cuda.current_stream(self.store))
        self.local_ids = np.arange(args.batch, dtype=np.int64)

    def snapshot(self):
        # Refresh both readers before submitting the actor thread. The live EMA
        # may change during this rollout, including before the final value pass.
        with measured(self.actor_events, "snapshot", torch.cuda.current_stream(self.store)):
            if self.args.store_bootstrap:
                self.boot_weights.copy_(self.source)
            super().snapshot()

    def stage(self, sample):
        started = time.monotonic()
        if self.pending is not None:
            raise RuntimeError("Previous rollout has not been accepted")
        self.upload.synchronize()
        with (
            torch.cuda.device(self.store),
            torch.cuda.stream(self.upload),
            measured(self.actor_events, "upload", self.upload),
        ):
            for k, host in self.host.items():
                if sample[k].shape != host.shape:
                    raise ValueError("Unexpected rollout shape")
                host.copy_(sample[k])
                self.next[k].copy_(host, non_blocking=True)
        tiers = sample.get("_tiers")
        if tiers is None:
            tiers = bucket_tags(*lengths(sample["obs"], sample["legal"]))
        self.pending = tiers, time.monotonic() - started, self.actor_events.copy()
        self.actor_events.clear()

    def accept(self):
        if self.pending is None or self.current is not None:
            raise RuntimeError("Missing staged rollout or previous rollout not consumed")
        stream = torch.cuda.current_stream(self.store)
        stream.wait_stream(self.upload)
        self.upload.wait_stream(stream)
        self.read, self.next = self.next, self.read
        self.current, self.pending = self.pending, None

    def learn(self, ema, opt, sample, *, team=None):
        if self.current is None:
            raise RuntimeError("Expected a single staged fragment")
        tiers, staging_s, events = self.current
        self.current = None
        w = self.worker
        self.assisted = 0
        metrics, scale = [], 1.0
        n_short = n_wide = n_dynamic = 0
        stream = torch.cuda.current_stream(self.store)
        with measured(events, "shuffle", stream):
            order = torch.randperm(len(self.read["adv"]), device=self.store)
            choices = prepare(self.read, self.shuffled, order, team)
        tags = tiers[order.cpu().numpy()]
        width = self.args.batch if team is None else team.width(self.args.batch)
        # The permutation was materialized on the storage GPU. Use its local
        # order for the same globally reduced denominators as the other lane.
        if team is not None:
            ids = torch.arange(len(order), device=self.store)
            totals = team.counts(self.shuffled, choices, ids, width)
        store_seconds = 0.0
        for begin in range(0, len(order), width):
            started = time.monotonic()
            end = min(len(order), begin + width)
            count = end - begin
            sl = slice(begin, end)
            with measured(events, "send", stream):
                counts = (
                    denominators(self.shuffled, choices, sl) if team is None else totals[begin // width]
                ).to(w.device)
                w.weights.copy_(self.weights, non_blocking=True)
                for k, v in self.shuffled.items():
                    w.data[k][:count].copy_(v[sl], non_blocking=True)
                if self.helper is not None:
                    with torch.cuda.device(self.helper.device), torch.cuda.stream(self.helper_stream):
                        for k, v in self.shuffled.items():
                            self.helper.data[k][:count].copy_(v[sl], non_blocking=True)
            store_seconds += time.monotonic() - started
            scores, n, m, r = self.bucket_minibatch(self.local_ids[:count], tags[sl], counts)
            if team is not None:
                scores = team.merge(w.grad, scores)
            n_short += n
            n_wide += m
            n_dynamic += r
            started = time.monotonic()
            with measured(events, "optimizer", stream):
                self.grad.copy_(w.grad, non_blocking=True)
                row, scale = flat_step(self.weights, self.grad, self.source, opt, self.args, scores, scale)
            store_seconds += time.monotonic() - started
            metrics.append(row)
            if scores[5] > 0.03:
                break
        w.check_storage()
        if self.helper is not None:
            self.helper.check_storage()
        # The current upload was fenced in accept(). The next actor owns a
        # separate list, so this does not synchronize the next upload.
        events[-1][2].synchronize()
        times = {}
        for label, start, stop in events:
            times[label] = times.get(label, 0.0) + start.elapsed_time(stop)
        return dict(
            s36.summarize(metrics),
            minibatches=len(metrics),
            staging_s=round(staging_s, 4),
            short_rows=n_short,
            wide_rows=n_wide,
            dynamic_rows=n_dynamic,
            assisted_rows=self.assisted,
            store_bootstrap=self.args.store_bootstrap,
            store_intervals_ms={k: round(v, 3) for k, v in times.items()},
            store_submit_s=round(store_seconds, 4),
            store_buffer_mib=round(sum(v.nbytes for v in self.read.values()) * 3 / 2**20, 2),
        )
