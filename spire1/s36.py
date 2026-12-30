"""Single-learner Ironclad training based on SpireNet S36v2, adapted to OBS_VERSION 3."""

from functools import lru_cache

import torch
import torch.nn.functional as F

# Engine screen IDs: invalid, event, reward, boss relic, select, map, chest, rest, shop, battle.
EXPLORATION = (0, 0.02, 0.02, 0, 0, 0.01, 0, 0.03, 0.02, 0)
ENTROPY = (0.006, 0.006, 0.03, 0.006, 0.006, 0.006, 0.006, 0.03, 0.03, 0.006)
UNIFORM_KL = (0, 0.001, 0.003, 0, 0.0005, 0.001, 0, 0.003, 0.003, 0.0005)
S49_EXPLORATION = (0, 0.025, 0.025, 0, 0, 0.01, 0, 0.025, 0.025, 0)
S49_ENTROPY = tuple(0.0028 if e == 0.006 else e for e in ENTROPY)


@lru_cache(maxsize=32)
def _lookup(values, device, dtype):
    return torch.tensor(values, device=device, dtype=dtype)


def table(x, values):
    return _lookup(tuple(values), x.device, x.dtype)[x[:, 6].long()]


def rollout_dist(logits, legal, x, s49=False):
    # The STS1 reward page may also include gold/relic/potion options.
    eps = table(x, S49_EXPLORATION if s49 else EXPLORATION)[:, None]
    if s49:
        logits = logits.float() / torch.where(x[:, 7:8].bool(), 0.85, 1.0)
    return (1 - eps) * logits.float().softmax(-1) + eps * legal.float() / legal.sum(
        1, keepdim=True
    ).clamp_min(1)


def ema_rate(decay, step):
    return 1.0 - min(decay, (1.0 + step) / (10.0 + step))


def kick_weight(step, release, fade):
    return 1.0 if release is None else max(0.0, 1.0 - (step - release + 1) / fade)


# Optional statistics are additive across graph microbatches, even for the final short minibatch.
CONFIDENCE_FIELDS = (
    "choice_count", "teacher_gap_sum", "weight_sum", "weight_sq_sum",
    "gap_lt05", "gap_lt10", "gap_lt15", "gap_lt20", "weighted_policy_kl",
)


CRITIC_KEYS = ("rows", "known", "positive", "predicted", "teacher_gap", "target_gap",
               "ce_sq", "kd_sq", "dot", "opposed")
CRITIC_FIELDS = tuple(f"act{a}_{k}" for a in (1,2,3) for k in CRITIC_KEYS)
LAG_GROUPS = tuple(f"a{a}_{kind}_{gap}" for a in (1, 2, 3)
                   for kind in ("other", "combat") for gap in ("close", "clear"))
LAG_KEYS = ("choices", "clipped", "ppo_sq", "kd_sq", "dot", "active", "opposed")
LAG_FIELDS = tuple(f"{g}_{k}" for g in LAG_GROUPS for k in LAG_KEYS)


@torch.no_grad()
def lag_stats(logits, teacher, d, p, ratio):
    """S49 action-logit gradients before the common choice denominator, fixed kick=1."""
    legal, x, adv = d["legal"], d["obs"], d["adv"]
    idx = d["action"][:, None]
    clipped = ((adv > 0) & (ratio > 1.2)) | ((adv < 0) & (ratio < .8))
    temp = torch.where(x[:, 7:8].bool(), .85, 1.)
    s = (logits.float() / temp).softmax(1)
    prob = p.gather(1, idx)
    share = (1 - table(x, S49_EXPLORATION)[:, None]) * s.gather(1, idx) / prob.clamp_min(1e-25)
    scale = (-adv * ratio * ~clipped)[:, None] * (prob >= 1e-25) * share / temp
    pg = scale * (torch.zeros_like(s).scatter_(1, idx, 1.) - s)
    q = teacher.masked_fill(~legal, -torch.inf).float().softmax(1)
    first, second = q.topk(2, dim=1).values.unbind(1)
    smooth = (x[:, 6:7] == 1).float() * .05
    n = legal.sum(1, keepdim=True)
    kd = 1.5 * (logits.float().softmax(1) - (1-smooth)*q - smooth*legal.float()/n)
    dot = (pg*kd).sum(1)
    ps, ks = pg.square().sum(1), kd.square().sum(1)
    active = (ps > 0) & (ks > 0)
    cols = torch.stack([torch.ones_like(dot), clipped.float(), ps, ks, dot,
                        active.float(), ((dot < 0) & active).float()], 1)
    group = (x[:, 4].long()-1)*4 + x[:, 7].bool().long()*2 + (first-second >= .2).long()
    mask = (group[:, None] == torch.arange(len(LAG_GROUPS), device=x.device)) & (n > 1)
    return (mask[:, :, None] * cols[:, None, :]).sum(0).flatten()


@torch.no_grad()
def critic_stats(net, z, d, teacher_value, target):
    """Additive logit gradients, before reduction, for CE and hypothetical kick_v=.5."""
    p = z["value_logits"].float().softmax(1)
    v = z["value"].float()
    ce = .5 * (p - target)
    kd = .5 * (v - teacher_value)[:, None] * p * (net.centers - v[:, None])
    dot = (ce * kd).sum(1)
    known = d["known"].float()
    cols = torch.stack([torch.ones_like(v), known, known*d["win_y"], z["pwin_logit"].float().sigmoid(),
                        teacher_value-v, d["ret"]-v, ce.square().sum(1), kd.square().sum(1),
                        dot, (dot < 0).float()], 1)
    act = d["obs"][:, 4]
    return [(cols * (act == a).float()[:, None]).sum(0) for a in (1,2,3)]


def confidence_stats(q, valid, mode, coefficient):
    # Unsmoothed teacher preferences. Single legal moves contribute no policy gradient.
    first, second = q.topk(2, dim=1).values.unbind(1)
    gap = (first - second).detach()
    if mode == "adaptive":
        weight = 0.75 + 0.75 * (gap / 0.2).clamp(max=1.0)
    elif mode == "fixed":
        weight = torch.full_like(gap, coefficient)
    else:
        raise ValueError("Invalid confidence mode")
    mask = valid.float()
    stats = [
        mask.sum(), (gap * mask).sum(), (weight * mask).sum(),
        (weight.square() * mask).sum(),
        *((mask * (gap < upper)).sum() for upper in (0.05, 0.10, 0.15, 0.20)),
    ]
    return weight, stats


def kick_terms(z, t, x, legal, w, count, *, a10_only=False, mode=None, coefficient=1.5):
    # Both base policies use the same committed slots, before exploration or temperature.
    smooth = (x[:, 6:7] == 1).float() * 0.05
    q = t["logits"].masked_fill(~legal, -torch.inf).float().softmax(1)
    if mode:
        factors, stats = confidence_stats(q, w > 0, mode, coefficient)
    q = q * (1.0 - smooth) + smooth * legal.float() / legal.sum(1, keepdim=True)
    lp = z["logits"].float().log_softmax(1).masked_fill(~legal, 0)
    value_error = (t["value"] - z["value"]).square()
    if a10_only:
        # Keep global minibatch denominators on both GPUs. Zero BOTH terms outside A10.
        guided = x[:,5]==10
        w = w*guided
        value_error = value_error*guided
    contribution = (q * (q.clamp_min(1e-30).log() - lp)).sum(1) * w
    pi = contribution.sum()
    value = value_error.sum() / count
    if mode:
        weighted = (contribution * factors).sum() if mode == "adaptive" else coefficient * pi
        return pi, value, weighted, [*stats, weighted.detach()]
    return pi, value


FIELDS = ("obs", "legal", "action", "logp", "adv", "ret", "win_y", "floor_y", "hp_y", "known", "resolved")


def normalize(d):
    choices = d["legal"].sum(-1) > 1
    A = d["adv"]
    for kind in (True, False):
        m = choices & (d["obs"][:, 7].bool() == kind)
        z = A[m]
        if z.numel() > 1:
            A[m] = (z - z.mean()) / (z.std(unbiased=False) + 1e-6)
    return choices


def backward(net, z, d, w, tot_known, tot_hp, batch_size, args, distil, kick, teacher, teacher_layout=None):
    """Contributions use denominators from the full minibatch across all workers."""
    x, legal, A = d["obs"], d["legal"], d["adv"]
    p = rollout_dist(z["logits"], legal, x, args.s49)
    logp = p.clamp_min(1e-25).log()
    logratio = logp.gather(1, d["action"][:, None]).squeeze(1) - d["logp"]
    ratio = logratio.exp()
    kl = ((ratio - 1 - logratio) * w).sum().detach()
    gain = (torch.minimum(ratio * A, ratio.clamp(0.8, 1.2) * A) * w).sum()
    entropy = -(logp * p).sum(1)
    ent = (entropy * w).sum()
    ent_bonus = (table(x, S49_ENTROPY if args.s49 else ENTROPY) * entropy * w).sum()
    # KL(uniform legal actions || unperturbed model).
    lp = z["logits"].log_softmax(1).masked_fill(~legal, 0)
    n = legal.sum(1).float()
    regularizer = ((-(lp.sum(1) / n) - n.log()) * table(x, UNIFORM_KL) * w).sum()
    target = net.value_dist(d["ret"])
    vf = -(target * z["value_logits"].log_softmax(1)).sum() / batch_size
    win = F.binary_cross_entropy_with_logits(z["pwin_logit"], d["win_y"], reduction="none")
    floors = (z["floors_pred"] - d["floor_y"]).square()
    hp = (z["hp_pred"] - d["hp_y"]).square()
    aux = ((win + floors) * d["known"]).sum() / tot_known + (hp * d["resolved"]).sum() / tot_hp
    loss = 0.5 * vf + 0.1 * aux
    if "turn_outcomes" in z:
        from .turn import outcome_loss
        loss = loss + 0.12 * outcome_loss(z,d,tot_hp)
    if args.s49:
        loss = loss + 0.15 * (win * d["known"]).sum() / tot_known
        if getattr(args, "episode_aux", False):
            # Replace only the censored win/floor labels. Retain HP and flat grad views.
            loss = .5 * vf + .1 * (hp * d["resolved"]).sum() / tot_hp + 0. * aux
    if not distil:
        loss = loss - gain - ent_bonus + regularizer
    kpi = kv = vf.new_zeros(())
    mode = getattr(args, "confidence_mode", None)
    extra = [kpi] * len(CONFIDENCE_FIELDS) if mode else []
    audit = getattr(args, "critic_audit", False)
    diagnostics = [kpi] * len(CRITIC_FIELDS) if audit else []
    lag = [kpi] * len(LAG_FIELDS) if getattr(args, "lag_audit", False) else []
    # Captured S49 graphs read a scalar buffer. A distinct PPO graph avoids
    # executing the teacher at all when the fade reaches zero.
    if torch.is_tensor(kick) or kick > 0:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            if getattr(args, "teacher_cache", False):
                from .amd_frozen import teacher_outputs
                t = teacher_outputs(teacher, x, legal, teacher_layout)
            else:
                t = teacher(x, legal, teacher_layout) if teacher_layout is not None else teacher(x, legal)
        coefficient = getattr(args, "kick_pi", 1.0)
        if mode:
            kpi, kv, weighted, extra = kick_terms(
                z, t, x, legal, w, batch_size, mode=mode, coefficient=coefficient
            )
        else:
            kpi, kv = kick_terms(z, t, x, legal, w, batch_size, a10_only=getattr(args, "a20_mix", False))
            weighted = coefficient * kpi
        # Value guidance stays independent of the per-state policy weight.
        loss = loss + kick * (weighted + (0.5 * getattr(args, "kick_v", 0.5)) * kv)
        if audit:
            diagnostics = torch.cat(critic_stats(net, z, d, t["value"], target)).unbind()
        if lag:
            lag = lag_stats(z["logits"], t["logits"], d, p, ratio).unbind()
    loss.backward()
    return torch.stack(
        [
            loss.detach(),
            -gain.detach(),
            vf.detach(),
            ent.detach(),
            aux.detach(),
            kl,
            kpi.detach(),
            kv.detach(),
            *extra,
            *diagnostics,
            *lag,
        ]
    )


def apply_step(net, ema, opt, args, scores, scale, distil):
    brake = 0.004 if args.s49 else 0.01
    if not distil:
        scale = min(scale, brake / max(brake, scores[5]))
    for group in opt.param_groups:
        group["lr"] = args.lr * scale
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    t = opt.param_groups[0].get("ema_steps", 0)
    with torch.no_grad():
        torch._foreach_lerp_(
            list(ema.parameters()), [p.detach() for p in net.parameters()], ema_rate(args.ema, t)
        )
    opt.param_groups[0]["ema_steps"] = t + 1
    return scores + [float(norm), scale], scale


def summarize(metrics):
    audit = None
    lag = None
    if len(metrics[0]) == 10 + len(CONFIDENCE_FIELDS) + len(CRITIC_FIELDS) + len(LAG_FIELDS):
        i = 8 + len(CONFIDENCE_FIELDS) + len(CRITIC_FIELDS)
        lag = {key: sum(row[i+j] for row in metrics) for j,key in enumerate(LAG_FIELDS)}
        metrics = [row[:i]+row[-2:] for row in metrics]
    if len(metrics[0]) == 10 + len(CONFIDENCE_FIELDS) + len(CRITIC_FIELDS):
        i = 8 + len(CONFIDENCE_FIELDS)
        audit = {key: sum(row[i+j] for row in metrics) for j,key in enumerate(CRITIC_FIELDS)}
        metrics = [row[:i]+row[-2:] for row in metrics]
    keys = [
        "loss",
        "policy",
        "critic",
        "entropy",
        "aux",
        "approx_kl",
        "kick_kl",
        "kick_v_mse",
        "grad_norm",
        "lr_scale",
    ]
    if len(metrics[0]) == len(keys) + len(CONFIDENCE_FIELDS):
        keys[8:8] = CONFIDENCE_FIELDS
    result = {k: sum(vals) / len(metrics) for k, vals in zip(keys, zip(*metrics))}
    if audit is not None:
        result["critic_audit"] = audit
    if lag is not None:
        result["lag_audit"] = lag
    if "choice_count" in result:
        for k in CONFIDENCE_FIELDS[:-1]:
            result[k] *= len(metrics)
        n = max(1, result["choice_count"])
        result["mean_teacher_gap"] = result["teacher_gap_sum"] / n
        result["mean_kick_pi"] = result["weight_sum"] / n
        result["weight_sd"] = max(0, result["weight_sq_sum"] / n - result["mean_kick_pi"] ** 2) ** 0.5
        edges = [0] + [result[k] for k in CONFIDENCE_FIELDS[4:8]] + [result["choice_count"]]
        result["gap_hist"] = [int(round(b - a)) for a, b in zip(edges, edges[1:])]
    return result


def learn(net, ema, opt, sample, args, step, teacher=None, kick=0.0, fast=None, *, gate=None):
    distil = args.s49 and args.phase == 0
    if fast is not None:
        from .fast import fits

        small = fits(sample["obs"], sample["legal"], fast.layout)
    if gate is not None:
        gate("transfer")
    d = {k: t.to(args.device) for k, t in sample.items() if k in FIELDS}
    choices = normalize(d)
    A = d["adv"]
    net.train()
    metrics = []
    scale = 1.0
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(A), device=args.device).split(args.batch):
            if fast is not None:
                # Replayed backwards reuse the graph's outputs. Accumulate into
                # independent storage even on the first microbatch.
                for param in net.parameters():
                    if param.requires_grad and param.grad is None:
                        param.grad = torch.zeros_like(param)
            opt.zero_grad(set_to_none=fast is None)
            denom = choices[ids].sum().clamp_min(1)
            tot_known = d["known"][ids].sum().clamp_min(1)
            tot_hp = d["resolved"][ids].sum().clamp_min(1)
            parts = []
            if fast is not None:
                order = ids.cpu().numpy()
                ok = small[order]
                if not ok.all():
                    ids = torch.as_tensor(
                        order[(-ok.astype("i")).argsort(kind="stable")], device=args.device
                    )
                fast_n = int(ok.sum())
            for pos, ix in enumerate(ids.split(args.micro)):
                if gate is not None:
                    gate("microbatch")
                x = d["obs"][ix]
                legal = d["legal"][ix]
                w = choices[ix].float() / denom
                if fast is not None:
                    z = fast.run(x, legal, (pos + 1) * args.micro <= fast_n)
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                        z = net(x, legal)
                piece = {k: d[k][ix] for k in FIELDS[2:]}
                piece.update(obs=x, legal=legal)
                parts.append(
                    backward(net, z, piece, w, tot_known, tot_hp, len(ids), args, distil, kick, teacher)
                )
            scores = torch.stack(parts).sum(0).tolist()
            if gate is not None:
                gate("optimizer")
            row, scale = apply_step(net, ema, opt, args, scores, scale, distil)
            metrics.append(row)
            if (args.s49 or fast is not None) and not distil and scores[5] > 0.03:
                break
    result = summarize(metrics)
    if args.s49:
        result.update(kick_factor=kick, phase=args.phase, minibatches=len(metrics))
    return result
