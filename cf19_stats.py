"""Frozen CF19 gates and paired validation. No torch import in supervisor."""
import hashlib
import json
import math
from statistics import mean

import lag19_stats as lag
import value19_eval as ev
from spire1.cf_pairs import OUT, FIRST, COUNT, splits

ARMS = ("base","pair")
PUB = dict.fromkeys(ARMS,2)
PANELS = lag.PANELS


def seeds():
    mapping = splits()
    doc = lag.seeds()
    for part in ("train","hold"):
        numbers = sorted(s for s,k in mapping.items() if k==part)
        digest = hashlib.sha256("".join(f"{s}\n" for s in numbers).encode()).hexdigest()
        doc[part] = dict(n=len(numbers),sha256=digest)
    doc["source"] = dict(first=FIRST,n=COUNT)
    for f,n in PANELS.values():
        if set(mapping).intersection(range(f,f+n)):
            raise ValueError("Overlapping seeds")
    return doc


def folder(a):
    if a not in ARMS:
        raise ValueError("Unknown arm")
    return lag.ROOT/"checkpoints"/("vlab_cf_"+a)


def history(a):
    p = folder(a)/"train.jsonl"
    return [json.loads(line) for line in p.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n")] if p.exists() else []


def verify_rows(a,rows,bank):
    opt = lag.verify_rows(a,rows,PUB)
    cursor = 0
    for i,r in enumerate(rows,1):
        cf = r["cf19"]
        events = cf["events"]
        alpha = .005*min(1,i/32) if a=="pair" else 0.
        # Even the minimum accepted bank supports all 386 x 40 exposures.
        batches = list(range(2,len(r["mb_kl"])+1,2)) if a=="pair" else []
        cursor += len(batches)*8
        if not (cf["round"]==i and cf["bank"]==bank and cf["arm"]==a and cf["alpha"]==alpha
                and batches==[e["batch"] for e in events] and cf["cursor"]==cursor
                and all(0<=e["strong"]<=8 and e["loss"]>=0 for e in events)):
            raise ValueError(f"Invalid CF events, cursor at {a}/{i}")
    return opt


def details(rows):
    events = [e for r in rows for e in r["cf19"]["events"]]
    probes = [e["probe"] for e in events if "probe" in e]
    scenes = {}
    for e in events:
        for k,(count,margin,grad) in e.get("scenes",{}).items():
            row = scenes.setdefault(k,dict(n=0,margin_sum=0.,abs_logit_grad_sum=0.))
            row["n"] += count
            row["margin_sum"] += margin
            row["abs_logit_grad_sum"] += grad
    return dict(scenes=scenes,pairs=len(events)*8,strong=sum(e["strong"] for e in events),
                loss=mean(e["loss"] for e in events) if events else None,
                margin=mean(e["margin"] for e in events) if events else None,probes=probes)


def gate(logs,held,bank):
    for a in ARMS:
        if len(logs[a])!=64:
            raise ValueError("Need both 64-round pilots")
        verify_rows(a,logs[a],bank)
    metrics = {a:lag.stats(logs[a]) for a in ARMS}
    x,y = (metrics[a] for a in ARMS)
    diag = details(logs["pair"][4:])
    probes = diag["probes"]
    b,p = (held[a]["strong"] for a in ARMS)
    if b["pairs"]!=p["pairs"] or b["pairs"]<64:
        raise ValueError("Inconsistent holdout")
    checks = dict(safe=not any(r.get("audit_pause") for a in ARMS for r in logs[a]),
                  usage=min(x["utilization"],y["utilization"])>=.95,
                  speed=y["sps"]>=.70*x["sps"],
                  coverage=diag["pairs"]>=.90*60*40,
                  gradient=len(probes)>=3 and all(min(q["head"],q["last"],q["head_step"],q["main"])>0
                      for q in probes) and not any(all(t["ratio"]>.30 for t in probes[i:i+3])
                      for i in range(len(probes)-2)),
                  hold=not (p["acc"]<=b["acc"]-.05 and p["loss"]>b["loss"]))
    return dict(metrics=metrics,checks=checks,passed=all(checks.values()),rank=diag,hold=held)


def allocate(g,seconds):
    per_round = sum(lag.ROWS/g["metrics"][a]["sps"] for a in ARMS)
    need = {str(n):math.ceil(1.15*(n-64)*per_round)+12600 for n in (386,322)}
    target = next((int(n) for n,t in need.items() if t<=seconds),None) if g["passed"] else None
    return dict(remaining_s=seconds,required_s=need,target=target)


def encode(ep):
    row = ev.encode(ep)
    fights = [x for x in ep["path"] if x["fought"]]
    lost = ep["lost"] and not ep["truncated"]
    last = ep["path"][-1] if ep["path"] else {}
    return dict(row,potions=ep["potions_used"],decisions=ep["steps"],
                elite_visits=[sum(x["act"]==a and x["room"]=="ELITE" for x in fights) for a in (1,2,3)],
                elite_death=int(lost and last.get("room")=="ELITE"),
                boss_visits=[sum(x["act"]==a and x["room"]=="BOSS" for x in fights) for a in (1,2,3)],
                boss_death=int(lost and last.get("room")=="BOSS"))


def compare(result,panels):
    for a in (*ARMS,"start","T"):
        ev.validate(panels[a],*PANELS["validation"],True)
        if any(r["won"] not in (0,1) or r["truncated"] not in (0,1) or r["won"]*r["truncated"]
               for r in panels[a]):
            raise ValueError("Impossible outcome")
    start,teacher = panels["start"],panels["T"]
    result["transitions"] = {}
    result["encounters"] = {}
    for a,rows in panels.items():
        if "potions" in rows[0]:
            result["encounters"][a] = dict(potions=mean(r["potions"] for r in rows),
                decisions=mean(r["decisions"] for r in rows),
                elite_visits=[sum(r["elite_visits"][i] for r in rows) for i in range(3)],
                elite_deaths=[sum(r["elite_death"] for r in rows if r["act"]==i+1) for i in range(3)],
                boss_visits=[sum(r["boss_visits"][i] for r in rows) for i in range(3)],
                boss_deaths=[sum(r["boss_death"] for r in rows if r["act"]==i+1) for i in range(3)])
    for a in ARMS:
        r = panels[a]
        result["contrasts"][a+"_minus_start"] = ev.paired_diff(r,start)
        triples = list(zip(r,start,teacher,strict=True))
        result["transitions"][a] = dict(
            retained=sum(x["won"]*y["won"] for x,y,_ in triples),
            new=sum(x["won"]*(1-y["won"]) for x,y,_ in triples),
            lost=sum((1-x["won"])*y["won"] for x,y,_ in triples),
            net_on_teacher_losses=sum((x["won"]-y["won"])*(1-t["won"]) for x,y,t in triples))
    d = ev.paired_diff(panels["pair"],panels["base"])
    cuts = sum(y["truncated"]-x["truncated"] for x,y in zip(panels["base"],panels["pair"]))
    result["primary"] = dict(**d,extra_cuts=cuts,adopt=bool(d["p_exact"]<.05 and
        d["win_pp_bootstrap95"][0]>0 and cuts<=10 and result["contrasts"]["pair_minus_start"]["win_pp"]>0))
