"""Act-stratified reservoir for delayed auxiliary labels. No stale policy samples in PPO."""
import numpy as np
import torch
import torch.nn.functional as F


class EpisodeReservoir:
    def __init__(self, envs, seed):
        self.pending = [{} for _ in range(envs)]
        self.rng = np.random.default_rng(seed)
        self.fragment = 0

    def collect(self, obs, done, cut, won, floor):
        """One uniform state per reached act per complete game, across fragment boundaries."""
        if obs.shape[:2] != done.shape or done.shape[1] != len(self.pending):
            raise ValueError("Mismatched vector environments")
        self.fragment += 1
        out = []
        for j, memory in enumerate(self.pending):
            begin = 0
            for stop in [*(np.flatnonzero(done[:, j])+1), len(obs)]:
                if stop == begin:
                    continue
                segment = obs[begin:stop, j]
                for act in (1, 2, 3):
                    ids = np.flatnonzero(segment[:, 4] == act)
                    if len(ids):
                        count, selected, origin = memory.get(act, (0, None, None))
                        k = self.rng.integers(count+len(ids))
                        if k < len(ids):
                            selected = segment[ids[k]].copy()
                            origin = self.fragment
                        memory[act] = (count+len(ids), selected, origin)
                if done[stop-1, j]:
                    if not cut[stop-1, j]:
                        for _, x, origin in memory.values():
                            out.append((x, float(won[stop-1,j]),
                                        max(0., float(floor[stop-1,j]-x[3]))/50.,
                                        origin != self.fragment))
                    memory.clear()
                begin = stop
        self.rng.shuffle(out)
        return out


def label_counts(batch):
    counts = {str(a): dict(used=0, positive=0, cross_fragment=0) for a in (1,2,3)}
    for x, win, _, earlier in batch:
        act = counts[str(int(x[4]))]
        act["used"] += 1
        act["positive"] += int(win)
        act["cross_fragment"] += int(earlier)
    return counts


def auxiliary(net, batch, device):
    """A separate forward over completed games only. No action, teacher or advantage inputs."""
    obs, win, floor = zip(*(row[:3] for row in batch))
    x = torch.as_tensor(np.stack(obs), device=device)
    labels = torch.tensor(win, device=device)
    target = torch.tensor(floor, device=device)
    g = net.encode(x)[0][:, 0]
    z = net.win(g)[:, 0].float()
    f = net.floor(g)[:, 0].float()
    return .05 * F.binary_cross_entropy_with_logits(z, labels) + .02 * F.mse_loss(f, target)
