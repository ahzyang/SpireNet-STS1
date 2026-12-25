"""One batched actor, optional one-fragment pipeline, PPO learner and EMA.
Example: python -m spire1.train --size 4m --run initial --updates 8 --async
"""

import argparse
import copy
import itertools
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .env import ROOT, ENGINE, make
from .model import Spire1, SIZES
from . import s36
from .course import Course, MixedEnv

GAMMA = 0.9998


def snapshot_paths(run, panel, total, rows, *, milestone, curve):
    """One EMA may be due in more than one independent evaluation queue."""
    paths = []
    if panel is not None:
        paths.append(run / f"panel-{panel:06d}.pt")
    if milestone and total // 100_000_000 > (total - rows) // 100_000_000:
        paths.append(run / f"milestone-{total // 100_000_000:06d}.pt")
    if curve and total // 10_000_000 > (total - rows) // 10_000_000:
        boundary = total // 10_000_000 * 10_000_000
        paths.append(run / f"curve-{boundary:010d}.pt")
    return paths


class Curriculum:
    """Increase ascension using only completed training fragments, never the test panel."""

    def __init__(self, asc, window=200, threshold=0.15):
        if window < 1 or not 0 < threshold <= 1:
            raise ValueError("invalid curriculum")
        self.asc = asc
        self.recent = deque(maxlen=window)
        self.threshold = threshold

    def ingest(self, eps):
        self.recent.extend(int(e["won"] and not e["truncated"]) for e in eps)
        if (
            self.asc < 20
            and len(self.recent) == self.recent.maxlen
            and sum(self.recent) >= self.threshold * len(self.recent)
        ):
            self.asc += 1
            self.recent.clear()
            return True
        return False


def rewards(x, y, end, win, progress_scale=1.0):
    # y is the true successor, never a reset observation.
    hp = lambda z: z[:, 0].clip(min=0) / z[:, 1].clip(min=1)
    room = x[:, 8].astype(int) - 1
    cleared = (x[:, 7] > 0) & (y[:, 7] == 0) & (y[:, 0] > 0) & (~end | win)
    cleared |= win & (x[:, 7] > 0)
    return (
        progress_scale
        * (0.01 * np.maximum(y[:, 3] - x[:, 3], 0) + cleared * (0.02 * (room == 3) + 0.1 * (room == 6)))
        + win.astype("f")
        - 0.1 * (end & ~win)
        + 0.1 * (GAMMA * hp(y) * (~end) - hp(x))
    ).astype("f")


def targets(d, bootstrap, gamma=GAMMA, lam=0.95, floor_scale=51.0):
    """Macro GAE telescopes over combat deltas. Micro traces stop at combat boundaries.
    Mask missing end-of-episode and postcombat labels at fragment cuts."""
    v = d["value"]
    r = d["reward"]
    end = d["end"]
    combat = d["obs"][:, :, 7].bool()
    future = torch.cat((v[1:], bootstrap[None]), 0)
    delta = r + gamma * (~end) * future - v
    ma = mi = torch.zeros_like(v[0])
    adv = torch.empty_like(v)
    w = fl = hp = torch.zeros_like(v[0])
    known = resolved = torch.zeros_like(end[0])
    labels = {k: torch.zeros_like(v) for k in ("win_y", "floor_y", "hp_y", "known", "resolved")}
    for t in reversed(range(len(v))):
        cont = ~end[t]
        nextbattle = d["next_battle"][t]
        ma = delta[t] + gamma * cont * torch.where(nextbattle, ma, lam * ma)
        mi = delta[t] + gamma * lam * cont * nextbattle * mi
        adv[t] = torch.where(combat[t], mi, ma)
        known = torch.where(end[t], ~d["cut"][t], known)
        w = torch.where(end[t], d["won"][t].float(), w)
        fl = torch.where(end[t], d["next_floor"][t], fl)
        boundary = combat[t] & (end[t] | ~nextbattle)
        resolved = combat[t] & torch.where(boundary, ~d["cut"][t], resolved)
        hp = torch.where(boundary, d["next_hp"][t], hp)
        labels["known"][t] = known
        labels["win_y"][t] = w
        labels["floor_y"][t] = (fl - d["obs"][t, :, 3]).clamp_min(0) / floor_scale
        labels["hp_y"][t] = hp
        labels["resolved"][t] = resolved
    return dict(**labels, ret=adv + v, adv=adv)


def distribution(logits, legal, obs, epsilon):
    legal = legal.bool() & torch.isfinite(logits)
    # Only strategic choices are mixed. PPO uses the exact recorded behaviour probability.
    eps = epsilon * ((obs[:, 7] == 0) & legal[:, 81:145].any(1)).float()[:, None]
    p = logits.softmax(-1)
    return (1 - eps) * p + eps * legal.float() / legal.sum(-1, keepdim=True)


def cpu(x):
    return x.detach().cpu().clone()


class Actor:
    def __init__(self, args, update=0, course=None):
        self.args = args
        n = args.envs
        self.rng = torch.Generator().manual_seed(args.seed + update * 31337)
        if course is not None:
            self.env = MixedEnv(args, update, course.weights())
            return
        self.env = make(n, args.asc, args.hero, min(3, args.threads), True, args.cap)
        # New nonintersecting seed band after a restart. No partial trajectory is reused.
        start = 10_000_000_000 + args.seed * 10_000_000_000 + update * 1_000_000
        self.env.reset([start + i for i in range(n)])

    @torch.no_grad()
    def collect(self, model, version, gate=None):
        args = self.args
        if getattr(args, "fast_rollout", False):
            from .rollout import collect

            return collect(self, model, version, gate=gate)
        stamp = time.perf_counter
        init = stamp()
        timing = dict(input_s=0.0, decision_s=0.0, env_s=0.0, result_s=0.0)
        device = next(model.parameters()).device
        env = self.env
        buf = {}
        episodes = []
        model.eval()
        progress_scale = 1.0 - 0.75 * min(1.0, version / 4000) if args.s49 else 1.0

        def record(**vals):
            for k, v in vals.items():
                buf.setdefault(k, []).append(v)

        for _ in range(args.horizon):
            if gate is not None:
                gate("rollout")
            t = stamp()
            x = env.obs.copy()
            m = env.mask.copy()
            o = torch.from_numpy(x)
            legal = torch.from_numpy(m).bool()
            if getattr(self, "fast", None) is not None:
                from .fast import fits

                ok = fits(o, legal, self.fast.layout).all()
                t1 = stamp()
                out = self.fast.run(o.to(device), legal.to(device), ok)
            else:
                t1 = stamp()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                    out = model(o.to(device), legal.to(device))
            legal = out["legal"].cpu()
            probs = (
                s36.rollout_dist(out["logits"].cpu(), legal, o, args.s49)
                if args.s36
                else distribution(out["logits"].cpu(), legal, o, args.eps)
            )
            a = torch.multinomial(probs, 1, generator=self.rng).squeeze(1)
            log = probs.gather(1, a[:, None]).squeeze(1).log()
            actions = a.numpy().astype("int32")
            t2 = stamp()
            if env.step(actions):
                raise RuntimeError("invalid action")
            t3 = stamp()
            cut = env.truncated.astype(bool)
            done = env.terminated.astype(bool) | cut
            won = env.won.astype(bool)
            y = env.obs.copy()
            if done.any():
                y[done] = env.final_obs[done]
                episodes.extend(env.pop_episodes())
            hp = (y[:, 0] / np.maximum(1, y[:, 1])).clip(0, 1)
            record(
                obs=o,
                legal=legal,
                action=a,
                logp=log,
                value=cpu(out["value"].float()),
                end=torch.from_numpy(done),
                won=torch.from_numpy(won),
                cut=torch.from_numpy(cut),
                next_floor=torch.from_numpy(y[:, 3].copy()),
                next_battle=torch.from_numpy(y[:, 7] > 0),
                next_hp=torch.from_numpy(hp),
                reward=torch.from_numpy(rewards(x, y, done, won, progress_scale)),
            )
            timing["input_s"] += t1 - t
            timing["decision_s"] += t2 - t1
            timing["env_s"] += t3 - t2
            timing["result_s"] += stamp() - t3
        if gate is not None:
            gate("bootstrap")
        boot = model(torch.tensor(env.obs, device=device), torch.tensor(env.mask, device=device))[
            "value"
        ].cpu()
        raw = {k: torch.stack(v) for k, v in buf.items()}
        raw.update(targets(raw, boot, 1.0, 0.99, 50.0) if args.s36 else targets(raw, boot))
        result = {k: x.flatten(0, 1) for k, x in raw.items()}
        if getattr(args, "profile_rollout", False):
            timing["finish_s"] = stamp() - init - sum(timing.values())
            result["_timing"] = {k: round(v, 6) for k, v in timing.items()}
        return result, episodes, version


def avg(x, m):
    return (x * m).sum() / m.sum().clamp_min(1)


def update(net, ema, opt, sample, args, teacher, step):
    d = {k: t.to(args.device) for k, t in sample.items()}
    choose = d["legal"].sum(1) > 1
    a = d["adv"]
    for kind in (True, False):
        mask = (d["obs"][:, 7].bool() == kind) & choose
        u = a[mask]
        if u.numel() > 1:
            a[mask] = (u - u.mean()) / (u.std(unbiased=False) + 1e-6)
    net.train()
    metrics = []
    for _ in range(args.epochs):
        for idx in torch.randperm(len(a), device=args.device).split(args.batch):
            x = d["obs"][idx]
            m = d["legal"][idx]
            pi = choose[idx].float()
            z = net(x, m)
            prob = distribution(z["logits"], m, x, args.eps)
            logprob = prob.clamp_min(1e-25).log()
            log = logprob.gather(1, d["action"][idx, None]).squeeze(1)
            ratio = (log - d["logp"][idx]).exp()
            pg = -avg(torch.minimum(ratio * a[idx], ratio.clamp(0.8, 1.2) * a[idx]), pi)
            ent = -avg((prob * logprob).sum(-1), pi)
            value = -(net.value_dist(d["ret"][idx]) * z["value_logits"].log_softmax(-1)).sum(-1).mean()
            aux = avg(
                F.binary_cross_entropy_with_logits(z["pwin_logit"], d["win_y"][idx], reduction="none"),
                d["known"][idx],
            )
            aux += avg((z["floors_pred"] - d["floor_y"][idx]).square(), d["known"][idx])
            aux += avg((z["hp_pred"] - d["hp_y"][idx]).square(), d["resolved"][idx])
            loss = pg + 0.5 * value + 0.1 * aux - 0.015 * ent
            if teacher is not None and step < args.fade:
                with torch.no_grad():
                    q = teacher(x, m)["logits"].softmax(1)
                loss = loss - (1 - step / args.fade) * avg((q * logprob).sum(-1), pi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for p, q in zip(ema.parameters(), net.parameters()):
                    p.lerp_(q, 1 - args.ema)
                metrics.append([loss.item(), pg.item(), value.item(), ent.item(), aux.item(), float(norm)])
    return dict(
        zip(["loss", "policy", "critic", "entropy", "aux", "grad_norm"], np.mean(metrics, 0).tolist())
    )


def restore(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["engine"] == ENGINE
    net = Spire1(ck["args"]["size"], ck["args"]["text"])
    net.load_state_dict(ck["ema"], strict=True)
    return net.to(device).eval(), ck


def finish_publication(fast):
    """Flush the one pending snapshot if KL cut the update short."""
    if getattr(fast, "publish_pending", None) is not None:
        fast.publish_pending()
        fast.publish_pending = None


def extension_elapsed(args):
    """A voluntary stop for the optional three-arm tail only. Never clears DRAIN."""
    return (args.run.startswith("vlab_tri_") and args.critic_audit
            and time.time() >= float(os.environ.get("SPIRE_EXTENSION_END", "inf")))


def main(*, gate=None, amd_solo=False, curve_hook=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--size", default="4m", choices=SIZES)
    p.add_argument("--hero", default="ironclad", choices=["ironclad", "silent", "defect", "watcher"])
    p.add_argument("--asc", type=int, default=0, choices=range(21))
    for k, d in [
        ("seed", 216),
        ("threads", 4),
        ("envs", 32),
        ("horizon", 96),
        ("epochs", 2),
        ("batch", 128),
        ("cap", 4096),
        ("fade", 200),
        ("save_every", 5),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    for k, d in [("lr", 0.00025), ("eps", 0.05), ("ema", 0.98)]:
        p.add_argument("--" + k, type=float, default=d)
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--updates", type=int, default=8)
    duration.add_argument(
        "--continuous", dest="updates", action="store_const", const=None,
        help="Continue the course without a step budget. DRAIN still saves at a safe boundary.",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--s36", action="store_true")
    p.add_argument("--s49", action="store_true")
    p.add_argument("--s49-pair", action="store_true", help="Two phase-1 learner replicas, student acts")
    p.add_argument("--graphs", action="store_true")
    p.add_argument("--campaign", action="store_true")
    p.add_argument("--init-policy", type=Path)
    p.add_argument("--focus10", action="store_true")
    p.add_argument("--a20-mix",action="store_true",help="Fixed 60/20/20 A10/A15/A20; A10-only guidance")
    p.add_argument("--s49-solo", action="store_true", help="One UUID-pinned GPU for S49")
    p.add_argument("--bf16-bootstrap", action="store_true")
    p.add_argument("--bucket-actor", action="store_true")
    p.add_argument("--fine-buckets", action="store_true")
    p.add_argument("--amd-attention", action="store_true")
    p.add_argument("--amd-fusion", action="store_true")
    p.add_argument("--teacher-cache", action="store_true")
    p.add_argument("--bf16-cache", action="store_true")
    p.add_argument("--phase", type=int, choices=(0, 1), default=1)
    p.add_argument("--micro", type=int, default=512)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gpu-mib", type=int, default=0)
    p.add_argument("--learner-mib", type=int, help="Optional lower cap for the primary S36/S49 pair learner")
    p.add_argument("--actor-gpu", type=int, choices=(0, 1), default=0)
    p.add_argument("--gradient-worker", action="store_true")
    p.add_argument("--store-bootstrap", action="store_true", help="Offload the single rollout-end value pass")
    p.add_argument("--store-on-four", action="store_true", help="Finite 0+1 trial with rollout and optimizer on GPU 4")
    p.add_argument("--compact-step", action="store_true", help="Use both length buckets on one GPU")
    p.add_argument("--solo-overlap", action="store_true", help="Independent single-GPU rollout stream and flat EMA")
    p.add_argument("--packed-actor", action="store_true", help="Pack actor tokens for variable-length attention")
    p.add_argument("--solo-host", action="store_true", help="Parallel vector environments and native length counts")
    p.add_argument("--fp8", action="store_true", help="Use FP8 GEMMs in Transformer projections")
    p.add_argument("--bf16-residual", action="store_true", help="Keep Transformer residuals in BF16")
    p.add_argument(
        "--fast-rollout", action="store_true", help="Pack actor decisions and buffer CPU transitions"
    )
    p.add_argument("--tight-step", action="store_true", help="Use a smaller short sequence graph")
    p.add_argument(
        "--bucket-step", action="store_true", help="Four length buckets with queued learner indices"
    )
    p.add_argument(
        "--shard-percent", type=int, default=0, help="Share short learner blocks on the actor GPU"
    )
    p.add_argument("--profile-rollout", action="store_true")
    p.add_argument(
        "--wide-learner", action="store_true", help="256-row wide graphs and flat gradient clipping / EMA"
    )
    p.add_argument(
        "--extended-actor", action="store_true", help="Share a replay pool for 3 guarded sampling layouts"
    )
    p.add_argument(
        "--assist-actor", action="store_true", help="Compute a quarter of gradients on the actor GPU"
    )
    p.add_argument(
        "--packed-save", action="store_true", help="Snapshot tensors together and save on a CPU thread"
    )
    p.add_argument("--graph-step", action="store_true", help="Capture the whole S36 backward pass")
    p.add_argument(
        "--async-pair", action="store_true", help="Stage dual-GPU fragments during learner updates"
    )
    p.add_argument("--yield-ratio", type=float, default=0.0)
    p.add_argument("--milestone", type=int, default=0)
    p.add_argument("--a10-curve", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--async", dest="pipeline", action="store_true")
    p.add_argument(
        "--curriculum",
        action="store_true",
        help="advance A0..20 at 15%% wins in the last 200 training episodes",
    )
    p.add_argument("--text", action="store_true")
    p.add_argument("--teacher", type=Path)
    p.add_argument("--acting-weights", choices=("ema", "online"), default="ema")
    p.add_argument("--publish-after", type=int, default=0,
                   help="Start the next rollout after this many optimizer steps, at latest at iteration end")
    p.add_argument("--lag-stats", action="store_true")
    p.add_argument("--kl-feedback", action="store_true", help="Carry a bounded KL-based LR cap across iterations")
    p.add_argument("--confidence-mode", choices=("fixed", "adaptive"))
    p.add_argument("--critic-audit", action="store_true")
    p.add_argument("--episode-aux", action="store_true")
    p.add_argument("--kick-pi", type=float, default=1.0)
    p.add_argument("--kick-v", type=float, default=0.5)
    p.add_argument("--lean-snapshot", action="store_true")
    import sys

    if "--s36" in sys.argv:
        p.set_defaults(lr=0.00014, epochs=1, ema=0.998, eps=0.0, batch=2048, horizon=256, envs=128)
    if "--s49" in sys.argv:
        p.set_defaults(
            s36=True,
            size="19m-ref",
            lr=0.00003,
            epochs=1,
            ema=0.9985,
            eps=0.0,
            batch=8192,
            horizon=256,
            envs=128,
            fade=1200,
            micro=64,
        )
    args = p.parse_args()
    cf_arm = None
    if args.run.startswith("vlab_cf_"):
        from .cf_pairs import RUNS, Rank, OUT, sha
        cf_arm = RUNS.get(args.run)
        if not (amd_solo and cf_arm and args.s49_solo and args.async_pair and args.s49_pair
                and args.publish_after==2 and args.epochs==1 and args.batch==8192 and args.micro==384
                and args.gpu_mib==args.learner_mib==8192 and args.acting_weights=="online"
                and args.resume and args.lr==.0000225 and args.ema==.9985
                and os.environ.get("SPIRE_CF_JOB","").startswith(args.run+"/")
                and os.environ.get("SPIRE_CF_BANK")==sha(OUT/"bank.json")):
            raise ValueError("Uncontrolled CF job")
    args.lag_audit = amd_solo and (bool(cf_arm) or args.run in ("vlab_lag_p2", "vlab_lag_p6"))
    if args.lag_audit and not (args.critic_audit and not args.episode_aux and args.kl_feedback
            and args.publish_after == (6 if args.run.endswith("p6") else 2)
            and args.kick_pi == 1.5 and args.kick_v == .5 and args.size == "19m-ref"):
        raise ValueError("Invalid lag study settings")
    fast_kick = args.s49_pair and args.async_pair
    if args.episode_aux and not (args.critic_audit and args.fast_rollout and args.epochs == 1):
        raise ValueError("Delayed outcomes require a single-pass audited AMD rollout")
    if args.critic_audit and args.confidence_mode != "fixed":
        raise ValueError("Critic audit requires fixed AMD guidance")
    solo_kick = args.s49_solo
    if args.confidence_mode and not (amd_solo and fast_kick and solo_kick and args.phase == 1):
        raise ValueError("Confidence weighting requires the AMD S49 A10 recipe")
    if args.confidence_mode == "adaptive" and args.kick_pi != 1.5:
        raise ValueError("Adaptive policy weights range from 0.75 to 1.5")
    if args.fine_buckets and (args.micro != 384 or (args.learner_mib or 0) < 8192):
        raise ValueError("Fine buckets require micro 384 and at least 8192 MiB")
    if not amd_solo and (args.a10_curve or args.fine_buckets or args.amd_attention or args.amd_fusion
                         or args.teacher_cache or args.bf16_cache):
        raise ValueError("Local trials require the AMD launcher")
    if args.bucket_actor and not (amd_solo and args.envs == 304):
        raise ValueError("Bucketed actor requires the 304-environment AMD launcher")
    if args.bf16_bootstrap and not amd_solo:
        raise ValueError("BF16 bootstrap requires the AMD single-device launcher")
    if amd_solo:
        if not solo_kick or not torch.version.hip or args.a20_mix or not args.focus10:
            raise ValueError("AMD staging requires the A10 single-device recipe")
        args.amd_solo = True
    if solo_kick:
        from .devices import ALLOWED
        if not (len(ALLOWED) == 1 and fast_kick and args.resume and args.actor_gpu == 0
                and args.shard_percent == 0 and not args.assist_actor and args.lean_snapshot
                and (args.publish_after == 2 or (amd_solo and args.publish_after in (0, 1))
                     or (args.lag_audit and args.publish_after == 6))
                and args.device == "cuda" and args.gpu_mib):
            raise ValueError("Use training19.py train with one explicitly selected GPU")
    from . import turn
    if args.a20_mix and (not fast_kick or args.focus10 or not args.resume):
        raise ValueError("A20 comparison requires a forked buffered S49 checkpoint")
    if args.size in turn.PLUS:
        if not (amd_solo and solo_kick and fast_kick and args.resume and args.wide_learner
                and args.focus10 and not args.a20_mix and not args.text and args.phase == 1):
            raise ValueError("Plus requires a migrated A10 single-device AMD full checkpoint")
    elif args.size in turn.SIZES and not args.a20_mix:
        raise ValueError("turn models require a high-course fork for training")
    if args.kl_feedback and not (fast_kick and args.lag_stats and args.acting_weights == "online"):
        raise ValueError("KL feedback requires the online S49 pair with lag metrics")
    if not (0 < args.kick_pi <= 3.0 and 0 <= args.kick_v <= 2.0):
        raise ValueError("Invalid teacher coefficients")
    if (args.kick_pi != 1.0 or args.kick_v != 0.5) and not fast_kick:
        raise ValueError("Teacher tuning requires the S49 asynchronous pair")
    if args.acting_weights != "ema" or args.publish_after or args.lag_stats or args.lean_snapshot:
        if not (args.async_pair and (args.assist_actor or solo_kick) and args.wide_learner and args.pipeline
                and args.bucket_step and not args.store_on_four and args.epochs == 1
                and 0 <= args.publish_after <= 10 and 0 < args.lr <= 0.0002):
            raise ValueError("Policy publication requires the buffered dual learner")
    if fast_kick and not (
        args.phase == 1 and args.bucket_step and (args.assist_actor or solo_kick) and args.fast_rollout
        and args.extended_actor and args.wide_learner and args.bf16_residual
        and (args.micro in (64, 96, 128, 160, 192, 224, 256, 320, 384)
             or (amd_solo and args.micro == 768 and (args.learner_mib or 0) >= 8192))
        and (solo_kick or 20 <= args.shard_percent <= 65)
        and args.envs * args.horizon == 77824 and not args.store_on_four
    ):
        raise ValueError("Invalid S49 buffered two-learner configuration")
    if gate is not None and (args.pipeline or args.graphs or not args.s36 or args.s49 or args.actor_gpu
                             or args.device != "cuda" or not args.campaign or not args.resume):
        raise ValueError("Paced training requires a synchronous single-card S36 continuation")
    if (args.wide_learner or args.extended_actor) and not args.bucket_step:
        raise ValueError("Extended graphs require the bucket recipe")
    gpu_count = args.actor_gpu + 1 + int(args.gradient_worker) + int(args.store_on_four)
    if args.store_bootstrap and not args.store_on_four:
        raise ValueError("External bootstrap requires the store-on-four trial")
    if args.store_on_four:
        from .store_pair import validate_trial

        validate_trial(args)
    if args.solo_host and not args.solo_overlap:
        raise ValueError("Optimized host collection requires single-GPU overlap")
    if args.packed_actor and not (args.compact_step and args.fast_rollout and args.bf16_residual and args.extended_actor):
        raise ValueError("Packed actor requires single-card S36 BF16 residuals and extended rollout graphs")
    if args.solo_overlap and not (args.compact_step and args.bucket_step and args.fast_rollout):
        raise ValueError("Single-GPU overlap requires compact bucketed S36 sampling")
    if args.s49_pair and not (
        args.s49
        and args.phase == 1
        and args.teacher
        and (args.size == "19m-ref" or args.size in turn.SIZES)
        and args.actor_gpu == (0 if solo_kick else 1)
        and gpu_count == (1 if solo_kick else 2)
        and args.graphs
        and args.campaign
        and args.epochs == 1
        and (fast_kick or 0 < args.micro <= 64)
        and args.batch == 8192
    ):
        raise ValueError("S49 pair requires two guarded cards, a teacher and phase-1 19M graph training")
    if args.bucket_step and not (
        (args.async_pair or (args.compact_step and not args.wide_learner))
        and args.fast_rollout
        and args.bf16_residual
        and not args.tight_step
        and (fast_kick or args.micro in (256, 384, 512) or (args.store_on_four and args.micro == 128))
        and args.batch == 8192
    ):
        raise ValueError("Length buckets require the optimized async BF16 4M recipe")
    if (
        not 0 <= args.shard_percent <= (65 if fast_kick else 45)
        or (args.bucket_step and args.assist_actor != bool(args.shard_percent))
        or (args.shard_percent and not args.bucket_step)
    ):
        raise ValueError("Bucketed helper must have an explicit gradient share of at most 45 percent")
    if args.assist_actor and not (args.async_pair and args.fast_rollout):
        raise ValueError("An assisting actor requires two-card buffered S36 sampling")
    if args.packed_save and not (
        (args.async_pair or args.solo_overlap or getattr(gate, "use_replay", False))
        and args.campaign and args.resume
    ):
        raise ValueError("packed-save requires a resumed buffered S36 campaign")
    if (args.fast_rollout or args.tight_step) and not fast_kick and not (
        (args.async_pair or args.compact_step) and args.campaign and args.size in ("4m-ref", "4m-rank")
    ):
        raise ValueError("Fast sampling and smaller graphs require a 4M S36 campaign with length buckets")
    if args.compact_step and not (gpu_count == 1 and args.graph_step):
        raise ValueError("compact-step requires single-GPU S36 graphs")
    if args.bf16_residual and not fast_kick and not (args.graph_step and args.size in ("4m-ref", "4m-rank") and not args.gradient_worker):
        raise ValueError("BF16 residuals require 4m-ref S36 graph training")
    if args.fp8 and not (args.graph_step and args.size == "4m-ref" and not args.gradient_worker):
        raise ValueError("FP8 trial only supported for 4m-ref S36 graph training")
    if args.async_pair and not (args.graph_step and ((solo_kick and gpu_count==1) or
                                    (gpu_count == 2 + int(args.store_on_four) and args.actor_gpu == 1))):
        raise ValueError("async-pair requires a dedicated actor and an S36 graph-step learner")
    if args.gradient_worker and not (args.graph_step and args.actor_gpu == 1):
        raise ValueError("Third GPU requires the graph-step learner and a dedicated actor")
    if args.graph_step and not (args.graphs and args.s36 and (not args.s49 or fast_kick)):
        raise ValueError("graph-step requires CUDA graphs and S36")
    if args.campaign and (not args.s36 or args.curriculum or args.text or args.hero != "ironclad"):
        raise ValueError("campaign requires a single Ironclad base training recipe")
    if torch.device(args.device).type == "cuda":
        if amd_solo:
            from .amd_windows import verify as verify_training_visibility
        else:
            from .devices import verify_training_visibility

        verify_training_visibility(gpu_count)
        if solo_kick and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)):
            raise RuntimeError("Install CUDA PyTorch and select an NVIDIA GPU with native BF16")
        max_mib = 10240 if amd_solo else 4096
        if not 0 < args.gpu_mib <= max_mib:
            raise ValueError(f"Training allocator cap is {max_mib} MiB per device")
    if args.graphs and not (args.pipeline and args.bf16 and args.s36):
        raise ValueError("graphs require batched --async --bf16 S36/S49")
    if args.s49 and (args.phase == 0 and not args.teacher or args.fade <= 0 or args.epochs != 1):
        raise ValueError("S49 needs a teacher in phase 0, positive fade duration and one epoch")
    if args.s36 and (args.text or (args.teacher and not args.s49)):
        raise ValueError("S36 stage is the base model")
    if args.bf16 and (not args.device.startswith("cuda") or not args.s36):
        raise ValueError("bf16 requires CUDA S36")
    if args.learner_mib is not None and not (
        (args.async_pair or args.s49_pair) and 0 < args.learner_mib <= args.gpu_mib
    ):
        raise ValueError("learner-mib can only lower the primary pair learner cap")
    if args.gpu_mib:
        if args.device != "cuda":
            raise ValueError("memory cap is for one visible CUDA device")
        if torch.cuda.device_count() != gpu_count:
            raise ValueError("isolate only the requested cards")
        for i in range(gpu_count):
            limit = args.learner_mib if i == 0 and args.learner_mib is not None else args.gpu_mib
            if args.store_on_four and i == 2:
                from .devices import STORE_MIB

                limit = STORE_MIB
            torch.cuda.set_per_process_memory_fraction(
                limit * 2**20 / torch.cuda.get_device_properties(i).total_memory, i
            )
    if args.actor_gpu and (not args.pipeline or args.device != "cuda" or not args.gpu_mib):
        raise ValueError("separate actor requires --async and isolated, capped GPUs")
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.updates is None and not args.campaign:
        raise ValueError("Continuous training requires a course with manual DRAIN support")
    if args.updates is not None and args.updates < 1:
        raise ValueError("invalid update budget")
    if min(args.envs, args.batch, args.horizon, args.epochs, args.save_every) < 1:
        raise ValueError("invalid dimensions")
    if not 0 <= args.eps < 1 or not 0 <= args.ema < 1:
        raise ValueError("invalid probability")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    run = ROOT / "checkpoints" / args.run
    if run.exists() and any(run.iterdir()) and not args.resume:
        raise FileExistsError(f"{run} exists. Use a new run or --resume.")
    run.mkdir(parents=True, exist_ok=True)
    if args.store_on_four:
        args.device = "cuda:2"
    net = Spire1(args.size, args.text).to(args.device)
    if args.init_policy and not args.resume:
        init, initial = restore(args.init_policy)
        if initial["args"]["hero"] != args.hero or initial["args"]["text"] != args.text:
            raise ValueError("source weights have a different hero or language branch")
        if args.size == "4m-rank" and initial["args"]["size"] == "4m-ref":
            # Exact 4M warm start. The new residual output projection is zero.
            miss, extra = net.load_state_dict(init.state_dict(), strict=False)
            if extra or set(miss) != {"ranker." + k for k in net.ranker.state_dict()}:
                raise ValueError("Only the new residual head may be absent")
        else:
            net.load_state_dict(init.state_dict(), strict=True)
        del init, initial
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        turn.groups(net) if args.size in turn.SIZES else net.parameters(),
        lr=args.lr,
        eps=1e-5,
        weight_decay=0.0001 if args.s49 else (0.0 if args.s36 else 0.01),
        fused=True if args.device.startswith("cuda") else None,
    )
    teacher = None
    release = None
    if args.teacher:
        teacher, info = restore(args.teacher, args.device)
        if args.s49:
            if args.s49_pair and (info["args"]["size"] != "4m-ref" or not info["args"].get("s36")):
                raise ValueError("Expected a 4M S36 teacher policy")
            if info["args"]["hero"] != args.hero or info["args"]["text"]:
                raise ValueError("S49 requires a matching STS1 base teacher")
            import hashlib

            args.teacher_sha256 = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
        teacher.requires_grad_(False)
        del info
    # The optional text adapter and teacher consume RNG when constructed. Keep the
    # minibatch permutation stream independent of that construction.
    torch.manual_seed(args.seed + 1)
    start = total = count = 0
    ladder = Curriculum(args.asc)
    course = Course(focused=args.focus10, high=args.a20_mix) if args.campaign else None
    if args.resume:
        old, ck = restore(args.resume, args.device)
        if bool(ck["args"].get("campaign")) != args.campaign:
            raise ValueError("campaign changed")
        if args.campaign:
            course = Course(ck["course"])
            if bool(course.high)!=args.a20_mix or bool(ck["args"].get("a20_mix"))!=args.a20_mix:
                raise ValueError("course mismatch")
        if bool(ck["args"].get("s36")) != args.s36:
            raise ValueError("training recipe changed")
        if bool(ck["args"].get("s49")) != args.s49:
            raise ValueError("S49 setting changed")
        if args.s49:
            if (
                getattr(args, "teacher_sha256", None) != ck["args"].get("teacher_sha256")
                or args.fade != ck["args"]["fade"]
            ):
                raise ValueError("teacher or fade duration changed")
            if args.phase < ck["args"]["phase"]:
                raise ValueError("cannot switch back to phase zero")
            release = ck["kick_release"]
        for k in ("hero", "size", "seed", "text"):
            assert vars(args)[k] == ck["args"][k], k
        if bool(ck["args"].get("curriculum")) != args.curriculum:
            raise ValueError("curriculum setting must match checkpoint")
        if args.curriculum:
            args.asc = ladder.asc = ck["args"]["asc"]
            ladder.recent.extend(ck["recent"])
        elif args.asc != ck["args"]["asc"]:
            raise ValueError("different ascension")
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        if args.size in turn.PLUS and "expand_plan" not in opt.param_groups[0]:
            raise ValueError("Missing expansion schedule")
        start = ck["step"]
        total = ck["samples"]
        count = ck["episodes"]
        torch.set_rng_state(ck["rng"])
        if args.device.startswith("cuda") and "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"], args.device)
        if cf_arm:
            if ck["args"]["run"]!=args.run or os.environ["SPIRE_CF_JOB"]!=f"{args.run}/{(start+args.updates)*77824}":
                raise ValueError("CF run or stage mismatch")
            rank = Rank(cf_arm,ck,os.environ["SPIRE_CF_BANK"])
        del old, ck
    paced = getattr(gate, "use_replay", False)
    if paced:
        if not (args.bf16 and args.size == "4m-ref" and args.epochs == 1 and args.batch == 8192
                and args.micro in (128, 256) and args.envs * args.horizon == 16384):
            raise ValueError("Unsupported paced graph dimensions or precision")
        # Same S36 data layout as the single-device graph path, with no actor thread.
        args.paced_replay = args.fast_rollout = args.bucket_step = True
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    writer = None
    if args.packed_save:
        from .packed_save import Writer

        writer = Writer(run, lean=True) if args.lean_snapshot else Writer(run)

    def save(file, step):
        obj = dict(
            args=config,
            engine=ENGINE,
            model=net.state_dict(),
            ema=ema.state_dict(),
            optimizer=opt.state_dict(),
            step=step,
            samples=total,
            episodes=count,
            rng=torch.get_rng_state(),
            recent=list(ladder.recent),
            kick_release=release,
            course=course.state() if course is not None else None,
        )
        if args.device.startswith("cuda"):
            obj["cuda_rng"] = torch.cuda.get_rng_state(args.device)
        if cf_arm:
            obj["cf19"] = rank.state()
        if writer is not None:
            writer.submit(file, obj)
            return
        temp = run / (file + ".tmp")
        torch.save(obj, temp)
        temp.replace(run / file)

    if start == 0:
        save("initial.pt", 0)
    actor = Actor(args, start, course)
    print("parameters", sum(p.numel() for p in net.parameters()), "start", start, config, flush=True)
    t = time.monotonic()
    if args.updates is None:
        stop = float("inf")
        steps = itertools.count(start + 1)
    else:
        stop = start + args.updates
        steps = range(start + 1, stop + 1)
    best = -1
    with ThreadPoolExecutor(1) as pool, (run / "train.jsonl").open("a", encoding="utf8") as sink:
        actor_device = "cuda:1" if args.actor_gpu else args.device
        controller = teacher if (args.s49 and args.phase == 0) else ema
        acting = copy.deepcopy(controller).to(actor_device) if args.pipeline else None
        if args.bf16_residual:
            from .precision import enable_bf16_residual

            enable_bf16_residual(net)
            enable_bf16_residual(acting)
        if args.amd_attention:
            from . import amd_attention
            for model in (net, acting, teacher):
                amd_attention.enable(model)
        if args.amd_fusion:
            from . import amd_fusion
            for model in (net, acting, teacher):
                amd_fusion.enable(model)
        if args.teacher_cache or args.bf16_cache:
            from .amd_frozen import prepare, refresh
            prepare(teacher, acting, teacher_cache=args.teacher_cache, bf16_cache=args.bf16_cache)
        if args.fp8:
            from .precision import enable_fp8

            print("FP8 projection layers (learner, actor)", enable_fp8(net), enable_fp8(acting), flush=True)
        fast = None
        if paced:
            from .async_pair import AsyncPair
            from .rollout import RolloutGraphs

            gate("setup")
            sample = (torch.from_numpy(actor.env.obs.copy()), torch.from_numpy(actor.env.mask.copy()).bool())
            fast = AsyncPair(net, args, sample, controller, None, pace=gate)
            # Replay reads the current EMA directly, refreshed in-place after each optimizer step.
            gate("setup")
            actor.fast = RolloutGraphs(controller, args.envs, sample, extended=True, pace=gate)
            print("Paced graphs ready", args.envs, args.micro, flush=True)
        elif args.graphs:
            from .fast import Fast

            sample = (
                torch.from_numpy(actor.env.obs.copy()),
                torch.from_numpy(actor.env.mask.copy()).bool(),
            )
            if fast_kick:
                from .s49_async import AsyncKick

                fast = AsyncKick(net, teacher, args, sample, controller, acting)
                if cf_arm:
                    fast.cf_rank = rank
                if amd_solo:
                    actor.acquire_obs = fast.acquire_obs
            elif args.s49_pair:
                from .s49_pair import S49Pair

                fast = S49Pair(net, teacher, args, sample)
            elif args.async_pair or args.compact_step:
                from .async_pair import AsyncPair

                if args.store_on_four:
                    from .store_pair import StorePair

                    fast = StorePair(net, args, sample, controller, acting)
                else:
                    fast = AsyncPair(net, args, sample, controller, acting)
            elif args.graph_step:
                from .parallel import ParallelS36

                fast = ParallelS36(net, args, sample)
            else:
                fast = Fast(net, args.micro, sample, learner=True)
            if args.fast_rollout:
                from .rollout import RolloutGraphs

                actor.fast = RolloutGraphs(
                    acting, args.envs, sample, extended=args.extended_actor, packed=args.packed_actor,
                    bucket_actor=args.bucket_actor,
                    s49=args.s49, compact=amd_solo or (fast_kick and args.lean_snapshot and args.micro > 192),
                )
            else:
                actor.fast = Fast(acting, args.envs, sample)
            print("CUDA graphs ready", args.envs, args.micro, flush=True)
            if amd_solo and args.bucket_actor:
                # Release unused warm-up blocks once, outside the training loop.
                torch.cuda.empty_cache()
        clock_start = time.monotonic()
        saved_seconds = course.clock if course is not None else 0.0

        actor_stream = torch.cuda.Stream(priority=-1) if args.solo_overlap or solo_kick else None

        def collect(ver):
            begin = time.monotonic()
            if actor_stream is not None:
                with torch.cuda.stream(actor_stream):
                    fragment = actor.collect(acting, ver)
            elif args.actor_gpu:
                with torch.cuda.device(1):
                    # The 256 decisions use actor.fast's frozen model on GPU 1.
                    # The separate model argument is only for the final value pass.
                    fragment = actor.collect(fast.bootstrap if args.store_bootstrap else acting, ver)
            else:
                fragment = actor.collect(acting, ver)
            if args.async_pair:
                fast.stage(fragment[0])
            return (*fragment, time.monotonic() - begin)

        published = None

        def submit(ver):
            nonlocal published
            published = opt.param_groups[0].get("ema_steps", 0)
            # An immutable actor snapshot, refreshed only after the previous fragment returned.
            if actor_stream is not None:
                # Freeze the next actor before learning starts. The two sets of graphs
                # use disjoint models, gradients and replay pools.
                main_stream = torch.cuda.current_stream()
                main_stream.wait_stream(actor_stream)
                fast.snapshot()
                if args.bf16_cache:
                    refresh(acting)
                actor_stream.wait_stream(main_stream)
            elif args.async_pair:
                fast.snapshot()
            else:
                acting.load_state_dict(controller.state_dict())
            return pool.submit(collect, ver)

        future = submit(start) if args.pipeline else None
        audit_window = deque(maxlen=50)
        if args.lag_audit and (run / "train.jsonl").exists():
            # Stage changes and memory drains must not reset the rolling KL guard.
            with (run / "train.jsonl").open(encoding="utf8") as history:
                for line in deque(history, maxlen=49):
                    prior = json.loads(line)
                    audit_window.append((prior["trained_rows"], int(prior["kl_stop"])))
        for step in steps:
            started = time.monotonic()
            if future:
                data, eps, ver, collect_s = future.result()
            else:
                data, eps, ver = actor.collect(controller, step - 1, gate=gate)
                collect_s = time.monotonic() - started
            wait_s = time.monotonic() - started
            if args.async_pair:
                fast.accept()
            used_version = published
            before_update = opt.param_groups[0].get("ema_steps", 0)
            swap_start = time.monotonic()
            pause_pending = amd_solo and ((run / "DRAIN").exists() or extension_elapsed(args))
            if args.pipeline and step < stop and not pause_pending:
                if args.publish_after:
                    # Hold one immutable rollout snapshot, with a tighter policy lag.
                    # An early KL break still publishes exactly once, below.
                    future = None

                    def publish():
                        nonlocal future
                        future = submit(step - 1)

                    fast.publish_pending = publish
                else:
                    future = submit(step - 1)
            swap_s = time.monotonic() - swap_start
            kick = 0.0
            if args.s49 and teacher is not None:
                if args.critic_audit and (release is not None or (run / "KICK_RELEASE").exists()):
                    raise RuntimeError("Teacher release would invalidate the value comparison")
                if args.phase == 1 and release is None and (run / "KICK_RELEASE").is_file():
                    release = step - 1
                kick = s36.kick_weight(step - 1, release, args.fade)
            learn_start = time.monotonic()
            metrics = (
                fast.learn(ema, opt, data, kick)
                if args.s49_pair
                else fast.learn(ema, opt, data)
                if args.graph_step or paced
                else s36.learn(net, ema, opt, data, args, step - 1, teacher, kick, fast, gate=gate)
                if args.s36
                else update(net, ema, opt, data, args, teacher, step - 1)
            )
            if gate is not None:
                gate("checkpoint")
            learn_s = time.monotonic() - learn_start
            if args.publish_after and step < stop:
                finish_publication(fast)
            if args.size in turn.SIZES:
                with torch.no_grad():
                    turn_g = torch.stack([p.grad.float().square().sum() for p in net.turn.parameters()]).sum().sqrt()
                    metrics.update(turn_grad=float(turn_g),turn_lr=opt.param_groups[-1]["lr"],
                                   lower_lr=opt.param_groups[0]["lr"],turn_depth=net.turn.depth)
                    if args.size in turn.PLUS:
                        from .expand import gradient_metrics
                        metrics.update(gradient_metrics(net.turn), top_lr=opt.param_groups[1]["lr"],
                                       expand_plan=opt.param_groups[0]["expand_plan"])
            if args.a20_mix:
                metrics["asc_rows"]={str(a):int((data["obs"][:,5]==a).sum()) for a in (10,15,20)}
                if sum(metrics["asc_rows"].values())!=len(data["obs"]):
                    raise RuntimeError("Invalid high-course rollout")
            if args.lag_stats:
                if args.lag_audit:
                    metrics["next_publish_at"] = (published-before_update if future is not None
                                                  and step < stop and not pause_pending else None)
                    metrics["actor_restart"] = step == start + 1
                    metrics["publish_fallback"] = (metrics["next_publish_at"] is not None
                                                   and metrics["next_publish_at"] < args.publish_after)
                metrics.update(
                    published_step=used_version, pre_step=before_update,
                    lag_steps=before_update-used_version,
                    ema_steps=opt.param_groups[0]["ema_steps"],
                )
                metrics.setdefault("trained_rows", sum(
                    metrics[k] for k in ("short_rows", "wide_rows", "dynamic_rows")
                ))
            count += len(eps)
            total += len(data["obs"])
            for ep in eps:
                if not ep["truncated"] and ep["floor"] > best:
                    best = ep["floor"]
                    (run / "train_example.json").write_text(
                        json.dumps(ep, ensure_ascii=True), encoding="utf8"
                    )
            row = dict(
                update=step,
                actor_version=ver,
                collect_s=round(collect_s, 4),
                wait_s=round(wait_s, 4),
                swap_s=round(swap_s, 5),
                async_pair=args.async_pair,
                solo_overlap=args.solo_overlap,
                packed_actor=args.packed_actor,
                solo_host=args.solo_host,
                compact_step=args.compact_step,
                fp8=args.fp8,
                bf16_residual=args.bf16_residual,
                fast_rollout=args.fast_rollout,
                tight_step=args.tight_step,
                packed_save=args.packed_save,
                wide_learner=args.wide_learner,
                extended_actor=args.extended_actor,
                assist_actor=args.assist_actor,
                bucket_step=args.bucket_step,
                shard_percent=args.shard_percent,
                micro=args.micro,
                learn_s=round(learn_s, 4),
                gpu_count=gpu_count if args.device.startswith("cuda") else 0,
                graph_step=args.graph_step,
                worker_gpu_mib=round(torch.cuda.max_memory_reserved(2) / 2**20)
                if args.gradient_worker
                else 0,
                steps=total,
                finished=count,
                asc=args.asc,
                floor_mean=float(np.mean([r["floor"] for r in eps])) if eps else None,
                wins=sum(r["won"] for r in eps),
                games=len(eps),
                act2=sum(r["act"] >= 2 for r in eps),
                act3=sum(r["act"] >= 3 for r in eps),
                max_floor=max((r["floor"] for r in eps), default=0),
                gpu_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20)
                if args.device.startswith("cuda")
                else 0,
                actor_gpu_mib=round(torch.cuda.max_memory_reserved(1) / 2**20) if args.actor_gpu else 0,
                gpu_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20) if args.solo_overlap or amd_solo else 0,
                gpu_alloc_retries=torch.cuda.memory_stats()["num_alloc_retries"] if args.solo_overlap or amd_solo else 0,
                cut=sum(r["truncated"] for r in eps),
                seconds=round(time.monotonic() - t, 2),
                **metrics,
            )
            row.update(data.get("_timing", {}))
            if args.s49_pair and args.device == "cuda":
                # Physical order has been checked against the UUIDs before initializing CUDA.
                from .devices import ALLOWED
                row.update(physical_cards=list(ALLOWED), learner_card=ALLOWED[0],
                           actor_card=ALLOWED[args.actor_gpu])
            if args.store_on_four:
                row["store_gpu_mib"] = round(torch.cuda.max_memory_reserved(2) / 2**20)
                row["trio_retries"] = [torch.cuda.memory_stats(i)["num_alloc_retries"] for i in range(3)]
            if fast is not None:
                row.update(
                    learn_graphs=fast.fast,
                    learn_eager=fast.slow,
                    act_graphs=actor.fast.fast,
                    act_eager=actor.fast.slow,
                )
            snapshot = False
            if course is not None:
                row["mix"] = course.weights()
                changed = course.ingest(eps, saved_seconds + time.monotonic() - clock_start, step)
                snapshot = course.snapshot_due()
                row.update(
                    active_s=round(course.clock, 3),
                    sps=round(
                        (step - start) * args.horizon * args.envs / (course.clock - saved_seconds), 1
                    ),
                    next_level=course.level,
                    focus=course.focus,
                    panel=course.panel if snapshot else None,
                    actor_count=args.envs,
                    first_win=course.first_win,
                )
                if changed and step < stop:
                    if future is not None:
                        future.result()
                        future = None
                    old_actor = actor
                    actor = Actor(args, step, course)
                    actor.fast = getattr(old_actor, "fast", None)
                    if args.pipeline:
                        future = submit(step)
            if args.curriculum and ladder.ingest(eps):
                # Never use a lower ascension fragment to update on the promoted stage.
                if future is not None:
                    future.result()
                    row["discarded_on_promotion"] = args.envs * args.horizon
                    future = None
                args.asc = config["asc"] = row["promoted_to"] = ladder.asc
                if step < stop:
                    old_actor = actor
                    actor = Actor(args, step)
                    actor.fast = getattr(old_actor, "fast", None)
                    if args.pipeline:
                        future = submit(step)
            if args.critic_audit:
                audit_window.append((row["trained_rows"], int(row["kl_stop"])))
                if len(audit_window) == 50:
                    halves = (list(audit_window)[:25], list(audit_window)[25:])
                    if (all(sum(n for n, _ in block) < .95*25*args.envs*args.horizon for block in halves)
                            or all(sum(k for _, k in block) > 2.5 for block in halves)):
                        row["audit_pause"] = "low utilization or excessive KL stops"
                        (run/"DRAIN").touch()
            print(json.dumps(row, allow_nan=False), file=sink, flush=True)
            stopping = pause_pending or (course is not None and (run / "DRAIN").exists()) or (
                amd_solo and extension_elapsed(args))
            if course is not None and args.run.startswith("a20_01_"):
                stopping = stopping or (ROOT/"longrun"/"a20_01"/"PAUSE").exists()
            if step == start + 1 or step % args.save_every == 0 or step == stop or snapshot or stopping:
                print(json.dumps(row), flush=True)
                save("latest.pt", step)
            destinations = snapshot_paths(
                run, course.panel if snapshot else None, total, len(data["obs"]),
                milestone=solo_kick, curve=args.a10_curve,
            )
            if destinations:
                if writer is not None:
                    writer.flush()
                dest = destinations[0]
                temp = dest.with_suffix(".part")
                torch.save(
                    dict(
                        args=config,
                        ema=ema.state_dict(),
                        engine=ENGINE,
                        step=step,
                        samples=total,
                        active_s=course.clock,
                        focus=course.focus,
                        kick_factor=kick,
                        panel=course.panel,
                    ),
                    temp,
                )
                temp.replace(dest)
                for extra in destinations[1:]:
                    import shutil
                    shutil.copyfile(dest, extra.with_suffix(".part"))
                    extra.with_suffix(".part").replace(extra)
                for path in destinations:
                    if curve_hook is None or not path.name.startswith("curve-"):
                        continue
                    # Keep the pending rollout and restore random streams after evaluation.
                    if future is not None:
                        future.result()
                    torch.cuda.synchronize()
                    started_eval = time.monotonic()
                    py_state, np_state = random.getstate(), np.random.get_state()
                    try:
                        with torch.random.fork_rng(devices=[0]), torch.inference_mode():
                            curve_hook(path, total)
                            torch.cuda.synchronize()
                    finally:
                        random.setstate(py_state)
                        np.random.set_state(np_state)
                    elapsed_eval = time.monotonic() - started_eval
                    clock_start += elapsed_eval
                    t += elapsed_eval
            if stopping:
                stop = step
                break
            if args.milestone and step % args.milestone == 0:
                dest = run / f"ema-{step:05d}.pt"
                tmp = dest.with_suffix(".tmp")
                torch.save(
                    dict(args=config, ema=ema.state_dict(), engine=ENGINE, step=step, samples=total), tmp
                )
                tmp.replace(dest)
            if args.yield_ratio:
                time.sleep(min(5, (time.monotonic() - started) * args.yield_ratio))
    if paced and writer is not None:
        gate("checkpoint")
        writer.submit(
            "policy.pt",
            dict(args=config, ema=ema.state_dict(), engine=ENGINE, step=stop, samples=total),
        )
        writer.close()
        return
    if writer is not None:
        writer.close()
    torch.save(
        dict(args=config, ema=ema.state_dict(), engine=ENGINE, step=stop, samples=total),
        run / "policy.tmp",
    )
    (run / "policy.tmp").replace(run / "policy.pt")


if __name__ == "__main__":
    main()
