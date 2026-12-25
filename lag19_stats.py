"""Predeclared lag comparison. No torch import in the live supervisor."""
import hashlib
import json
import math
from statistics import median, mean

import value19 as lab
import value19_eval as ev

ROOT, ROWS = lab.ROOT, lab.base.ROWS
OUT = ROOT / "results/lag19"
ARMS = ("p2", "p6")
PUB = {"p2": 2, "p6": 6}
START, UPDATE, OPT = 1082298368, 13907, 135842
PANELS = {"dev": (62000000, 512), "validation": (91720000, 2048)}
ARCH = ROOT / "benchmarks/triple19"
CTRL = json.loads((ARCH/"weights.json").read_bytes())["ctrl"]
ASSETS = {"start": dict(CTRL["policy"], samples=START), "resume": CTRL["resume"],
          "T": json.loads((ARCH/"references.json").read_bytes())["T"]}


def seeds():
    return {name: dict(first=f, n=n, sha256=hashlib.sha256(
        "".join(f"{i}\n" for i in range(f,f+n)).encode("ascii")).hexdigest())
            for name,(f,n) in PANELS.items()}


def folder(a):
    return ROOT/"checkpoints"/("vlab_lag_"+a)


def history(a):
    path = folder(a)/"train.jsonl"
    return [json.loads(s) for s in path.read_bytes().splitlines(keepends=True)
            if s.endswith(b"\n")] if path.exists() else []


def verify_rows(a, rows, publication=PUB):
    pre = OPT
    last = None
    for i,r in enumerate(rows, 1):
        n = len(r["mb_kl"])
        pub = r["next_publish_at"]
        age = 0 if r["actor_restart"] else last
        if not (r["update"] == UPDATE+i and r["steps"] == START+i*ROWS
                and r["pre_step"] == pre and r["ema_steps"] == pre+n and 1 <= n <= 10
                and r["lag_steps"] == pre-r["published_step"] == age
                and (pub is None or pub == min(n, publication[a]))
                and r["publish_fallback"] == (pub is not None and pub<publication[a])
                and r["publish_after"] == publication[a] and r["acting_weights"] == "online"
                and r["physical_cards"] == [0] and r["mix"] == {"10": 1.0}
                and r["kick_pi"] == 1.5 and r["kick_v"] == .5 and r["kick_factor"] == 1
                and r["kl_feedback"] and r["base_lr"] == .0000225
                and r["trained_rows"] == min(n*8192,ROWS) and (n == 10 or r["kl_stop"])
                and all(len(r[k]) == n for k in ("mb_choices","mb_grad_norm","mb_lr","mb_clipped"))
                and 0 < sum(r["mb_choices"]) == sum(v for k,v in r["lag_audit"].items()
                                                     if k.endswith("_choices")) <= r["trained_rows"]
                and all(0 <= c <= m for c,m in zip(r["mb_clipped"],r["mb_choices"]))
                and (i == 1 or r["active_s"] > rows[i-2]["active_s"])):
            raise ValueError(f"Inconsistent {a} log, round {i}")
        json.dumps(r, allow_nan=False)
        last = None if pub is None else n-pub
        pre += n
    return pre


def stats(rows):
    # Cumulative active time, excluding the first four rollout rounds.
    tail = rows[4:]
    dt = rows[-1]["active_s"]-rows[3]["active_s"]
    if dt <= 0:
        raise ValueError("Invalid active time")
    def total(k):
        return sum(sum(r[k]) for r in tail)
    choices, clips = total("mb_choices"), total("mb_clipped")
    if not choices:
        raise ValueError("No multi-action samples")
    return dict(rounds=len(tail), sps=ROWS*len(tail)/dt,
                choice_fraction=choices/sum(r["trained_rows"] for r in tail),
                utilization=sum(r["trained_rows"] for r in tail)/(ROWS*len(tail)),
                median_lag=median(r["lag_steps"] for r in tail),
                median_first_kl=median(r["first_kl"] for r in tail),
                stops=sum(r["kl_stop"] for r in tail),
                restarts=sum(r["actor_restart"] for r in tail),
                fallback=sum(r["publish_fallback"] for r in tail),
                median_lr=median(v for r in tail for v in r["mb_lr"]),
                median_grad=median(v for r in tail for v in r["mb_grad_norm"]),
                mean_wait=mean(r["wait_s"] for r in tail),
                mean_learn=mean(r["learn_s"] for r in tail),
                choices=choices, clipped_fraction=clips/choices,
                choices_not_clipped_per_hour=(choices-clips)*3600/dt)


def gate(logs):
    for a in ARMS:
        if len(logs[a]) != 64:
            raise ValueError("Need both complete 64-round pilots")
        verify_rows(a, logs[a])
    metrics = {a:stats(logs[a]) for a in ARMS}
    x,y = (metrics[a] for a in ARMS)
    checks = dict(age=y["median_lag"]<=4,
                  first_kl=x["median_first_kl"]>0 and y["median_first_kl"]<=.75*x["median_first_kl"],
                  usage=min(x["utilization"],y["utilization"])>=.95,
                  speed=y["sps"]>=.70*x["sps"])
    return dict(metrics=metrics, checks=checks, passed=all(checks.values()))


def allocate(g, seconds):
    per_round = sum(ROWS/g["metrics"][a]["sps"] for a in ARMS)
    need = {str(n):math.ceil(1.15*(n-64)*per_round)+12600 for n in (450,386)}
    target = next((int(n) for n,t in need.items() if t<=seconds), None) if g["passed"] else None
    return dict(remaining_s=seconds, required_s=need, target=target)


def dev_drop(rows):
    ref = json.loads((ARCH/f"dev-ctrl-{START}.json").read_bytes())
    for group in (rows, ref["rows"]):
        ev.validate(group, *PANELS["dev"], True)
    if ref["meta"]["sha256"] != ASSETS["resume"]["sha256"] or sum(r["won"] for r in ref["rows"])!=410:
        raise ValueError("Wrong development baseline")
    b = sum(x["won"] and not y["won"] for x,y in zip(rows,ref["rows"]))
    c = sum(y["won"] and not x["won"] for x,y in zip(rows,ref["rows"]))
    return c-b >= 26 and ev.exact(b,c)<.05


def conflicts(rows):
    result = {}
    audit = [r["lag_audit"] for r in rows]
    for k in audit[0]:
        if not k.endswith("_choices"):
            continue
        g = k[:-8]
        def total(name):
            return sum(d[g+"_"+name] for d in audit)
        p,q = total("ppo_sq"),total("kd_sq")
        result[g] = dict(choices=total("choices"), clipped=total("clipped"),
            cosine=total("dot")/math.sqrt(p*q) if p*q else None,
            kd_over_ppo=math.sqrt(q/p) if p else None, active=total("active"),
            opposed=total("opposed")/total("active") if total("active") else None)
    return result


def compare(result, panels):
    start,teacher = panels["start"],panels["T"]
    result["transitions"] = {}
    for a in ARMS:
        r = panels[a]
        result["contrasts"][a+"_minus_start"] = ev.paired_diff(r,start)
        triples = list(zip(r,start,teacher,strict=True))
        result["transitions"][a] = dict(
            retained=sum(x["won"]*y["won"] for x,y,_ in triples),
            new=sum(x["won"]*(1-y["won"]) for x,y,_ in triples),
            lost=sum((1-x["won"])*y["won"] for x,y,_ in triples),
            net_on_teacher_losses=sum((x["won"]-y["won"])*(1-t["won"]) for x,y,t in triples))
    d = result["contrasts"]["validation-0-p6_minus_p2"]
    cuts = sum(y["truncated"]-x["truncated"] for x,y in zip(panels["p2"],panels["p6"]))
    result["primary"] = dict(**d, extra_cuts=cuts, adopt=bool(d["p_exact"]<.05 and
        d["win_pp_bootstrap95"][0]>0 and cuts<=.005*len(start)))
