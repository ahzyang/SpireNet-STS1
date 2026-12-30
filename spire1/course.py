"""Ironclad single-character course and active-time tracking for long training.
Mix adapted from YuuLuo/spirenet py/scripts/solo_curriculum.py (MIT).
"""

from collections import Counter, deque
import numpy as np
from .env import make


def mix(level):
    weights = Counter()
    for a, p in ((level + 1, 0.30), (level + 2, 0.20), (level, 0.20), (level - 1, 0.10), (10, 0.10)):
        weights[min(10, max(0, a))] += p
    lower = list(range(level - 1)) or [0]
    for a in lower:
        weights[a] += 0.1 / len(lower)
    return dict(sorted(weights.items()))


def slots(weights, n):
    counts = {a: int(p * n) for a, p in weights.items()}
    for a in sorted(weights, key=lambda k: counts[k] - weights[k] * n)[: n - sum(counts.values())]:
        counts[a] += 1
    assert sum(counts.values()) == n
    return {a: b for a, b in counts.items() if b > 0}


class Course:
    def __init__(self, saved=None, focused=False, high=False):
        state = saved or {}
        self.high = state.get("high",high)
        self.recent = deque(state.get("recent", []), maxlen=2000)
        self.level = state.get("level", 0)
        self.focus = state.get("focus", focused)
        self.clock = state.get("clock", 0.0)
        self.next_mix = state.get("next_mix", 1200.0)
        self.next_panel = state.get("next_panel", 0.0)
        self.panel = state.get("panel", 0)
        self.first_win = state.get("first_win", None)

    def weights(self):
        if self.high:
            return {10:0.60, 15:0.20, 20:0.20}
        return {10: 1.0} if self.focus else mix(self.level)

    def state(self):
        return {**vars(self), "recent": list(self.recent)}

    def ingest(self, episodes, seconds, step):
        for e in episodes:
            win = int(e["won"] and not e["truncated"])
            self.recent.append((int(e["ascension"]), win))
            if win and self.first_win is None:
                self.first_win = step
        self.clock = seconds
        old = self.weights()
        if self.clock >= self.next_mix and not self.focus and not self.high:
            cnt = Counter(a for a, w in self.recent)
            wins = Counter(a for a, w in self.recent if w)
            self.level = max((a for a, n in cnt.items() if n >= 200 and wins[a] / n >= 0.15), default=0)
            self.focus = self.level == 10
            self.next_mix = self.clock + 1200.0
        return self.weights() != old

    def snapshot_due(self):
        if self.clock < self.next_panel:
            return False
        self.panel += 1
        self.next_panel = self.panel * 1800.0
        return True


class MixedEnv:
    """Use stable native vector slots per ascension. All groups share the same model forward."""

    def __init__(self, args, step, weights):
        self.groups = []
        # Reserve disjoint seed intervals per update, level and stage.
        for a, n in slots(weights, args.envs).items():
            threads = 1 if n < 100 else 2
            if getattr(args, "solo_host", False):
                threads = min(4, args.threads) if n >= 28 else 1
            env = make(n, a, args.hero, threads, True, args.cap)
            start = (5 if args.s49 else 4) * 10**17 + step * 100_000_000 + a * 5_000_000
            env.reset([start + i for i in range(n)])
            self.groups.append((n, env))

    def __getattr__(self, k):
        if k not in ("obs", "mask", "truncated", "terminated", "won", "final_obs"):
            raise AttributeError(k)
        if len(self.groups) == 1:
            return getattr(self.groups[0][1], k)
        return np.concatenate([getattr(e, k) for _, e in self.groups], axis=0)

    def step(self, actions):
        start = bad = 0
        for n, e in self.groups:
            bad += e.step(actions[start : start + n])
            start += n
        return bad

    def pop_episodes(self):
        return [ep for _, e in self.groups for ep in e.pop_episodes()]
