"""Two-device phase-1 kickstarting. One global minibatch and one AdamW/EMA step.

The second card also serves an independent EMA snapshot to the sampler. Its
training replica only reads current student weights. Both use the same frozen
teacher policy, masked over publicly legal STS1 actions.
"""

import copy
import numpy as np
import torch

from . import s36
from .fast import fits
from .parallel import Worker


def split(order, fits_graph, micro):
    """Give the inference device 3/8 of full blocks. Dynamically handle every overflow."""
    mask = fits_graph[order]
    rows = order[mask]
    limit = len(rows) // micro * micro
    graph = rows[:limit].reshape(-1, micro)
    rest = np.concatenate((rows[limit:], order[~mask]))
    n = (len(graph) * 3 + 4) // 8
    tail = len(rest) * 3 // 8
    return ((graph[n:], rest[tail:]), (graph[:n], rest[:tail]))


def part_loss(net, teacher, d, counts, args, factor, layout):
    denom, known, hp, batch = counts.unbind()
    w = (d["legal"].sum(-1) > 1).float() / denom
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
        z = net(d["obs"], d["legal"], layout)
    return s36.backward(net, z, d, w, known, hp, batch, args, False, factor, teacher, teacher_layout=layout)


class KickWorker(Worker):
    def __init__(self, model, teacher, args, sample):
        self.teacher = teacher.requires_grad_(False).eval()
        self.factor = torch.ones((), device=next(model.parameters()).device)
        self.guided = True
        # Scratch space can be shared because replays have no surviving internal outputs.
        cfg = copy.copy(args)
        cfg.bucket_step = True
        super().__init__(model, cfg, sample, (96, 40))
        self.guided_graph = self.graph
        self.guided = False
        with torch.cuda.device(self.device):
            self.solo_graph = self.capture(self.ids, self.layout)
        self.check_storage()

    def set_factor(self, factor):
        if not 0 <= factor <= 1:
            raise ValueError("Invalid teacher weight")
        self.guided = factor > 0
        self.graph = self.guided_graph if self.guided else self.solo_graph
        self.factor.fill_(factor)

    def accumulate(self, ids, layout):
        d = {k: t[ids] for k, t in self.data.items()}
        factor = self.factor if self.guided else 0.0
        self.stats.add_(part_loss(self.net, self.teacher, d, self.counts, self.args, factor, layout))

    def finish(self):
        with torch.cuda.device(self.device):
            if self.tail.numel():
                for ix in self.tail.split(min(self.args.micro, 8)):
                    self.accumulate(ix, None)


class S49Pair:
    def __init__(self, net, teacher, args, sample):
        self.args = args
        self.fast = self.slow = 0
        if not fits(sample[0][:1], sample[1][:1], (96, 40)).all():
            raise ValueError("First S49 example exceeds capture layout")
        replica = copy.deepcopy(net).to("cuda:1")
        other = copy.deepcopy(teacher).to("cuda:1")
        self.workers = (KickWorker(net, teacher, args, sample), KickWorker(replica, other, args, sample))
        self.imported_grad = torch.empty_like(self.workers[0].grad)

    def learn(self, ema, opt, sample, kick):
        main, peer = self.workers
        ok = fits(sample["obs"], sample["legal"], main.layout)
        for worker in self.workers:
            worker.set_factor(kick)
            for key, dst in worker.data.items():
                if worker is main or key != "adv":
                    dst.copy_(sample[key])
        d = main.data
        choices = s36.normalize(d)
        peer.data["adv"].copy_(d["adv"])
        metrics, scale, part_rows, total = [], 1.0, 0, 0
        order = torch.randperm(len(choices), device=main.device)
        cpu_order = order.cpu().numpy()
        for begin in range(0, len(order), self.args.batch):
            ids = order[begin : begin + self.args.batch]
            counts = torch.stack(
                (
                    choices[ids].sum().float(),
                    d["known"][ids].sum(),
                    d["resolved"][ids].sum(),
                    d["adv"].new_full((), len(ids)),
                )
            ).clamp_min_(1)
            shards = split(cpu_order[begin : begin + len(ids)], ok, self.args.micro)
            peer.weights.copy_(main.weights)
            for worker, shard in zip(self.workers, shards):
                worker.prepare(shard, counts)
                self.fast += len(shard[0])
                self.slow += (len(shard[1]) + min(8, self.args.micro) - 1) // min(8, self.args.micro)
            for worker in self.workers:
                worker.replay()
            for worker in self.workers:
                worker.finish()
            self.imported_grad.copy_(peer.grad)
            main.grad.add_(self.imported_grad)
            main.stats.add_(peer.stats.to(main.device))
            scores = main.stats.tolist()
            row, scale = s36.apply_step(main.net, ema, opt, self.args, scores, scale, False)
            metrics.append(row)
            part_rows += sum(x.size for x in shards[1])
            total += len(ids)
            if scores[5] > 0.03:
                break
        for worker in self.workers:
            worker.check_storage()
        return dict(
            s36.summarize(metrics),
            minibatches=len(metrics),
            phase=1,
            kick_factor=kick,
            s49_pair=True,
            assisted_rows=part_rows,
            trained_rows=total,
        )
