"""GPU-only paired A10 panels for value19. No final blind seeds here."""
import math
import json
import os
from contextlib import closing
import threading
import time
import amd19
import training19 as base
from plan19_eval import disable, save


def exact(b,c):
    n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n)


def paired_diff(left,right):
    from spire1.evaluate import paired
    pairs=list(zip(left,right,strict=True))
    b=sum(a["won"] and not q["won"] for a,q in pairs)
    c=sum(q["won"] and not a["won"] for a,q in pairs)
    d=paired(right,left)
    d["floor_delta"]=d.pop("mean_floor")
    return dict(**d,left_only=b,right_only=c,p_exact=exact(b,c))


def encode(ep):
    boss=any(x["act"]==3 and x["room"]=="BOSS" and x["fought"] for x in ep["path"])
    last=ep["path"][-1] if ep["path"] else {}
    won=int(ep["won"] and not ep["truncated"])
    return dict(seed=ep["seed"],won=won,truncated=int(ep["truncated"]),act=ep["act"],
                floor=ep["floor"],boss=int(boss),elite2=int(not won and ep["act"]==2
                and last.get("room")=="ELITE"))


def validate(rows,first,n,complete):
    if (len(rows)%128 or len(rows)>n or (complete and len(rows)!=n) or
            [r["seed"] for r in rows]!=list(range(first,first+len(rows)))):
        raise ValueError("Incomplete or mismatched seed panel")


def evaluate(out,panel,label,path,step,limits,digest,*,limit=None,encoder=encode):
    first,n=limits
    dest=out/f"{panel}-{label}-{step}.json"
    partial=dest.with_suffix(".partial")
    meta=dict(sha256=digest,label=label,step=step,n=n,first=first,panel=panel)
    src=dest if dest.exists() else partial
    state=json.loads(src.read_bytes()) if src.exists() else dict(meta=meta,rows=[])
    if state["meta"]!=meta:
        raise ValueError("Unexpected cached result")
    rows=state["rows"]
    validate(rows,first,n,dest.exists())
    stop=n if limit is None else limit
    if stop%128 or not 0<stop<=n:
        raise ValueError("Bad evaluation limit")
    if dest.exists() or (stop<n and len(rows)>=stop):
        return
    import torch
    from spire1 import evaluate as ev
    from spire1.amd_windows import verify,ADL
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with base.locked(base.ROOT/"checkpoints/amd19-gpu0.lock"):
        verify(1)
        with closing(ADL()) as gpu:
            before=gpu.read()
            if before["free_mib"]<9842 or before["edge_c"]>=78 or (before["hotspot_c"] or 0)>=95:
                raise RuntimeError("Insufficient evaluation headroom")
            torch.cuda.set_per_process_memory_fraction(8192*2**20/torch.cuda.get_device_properties(0).total_memory,0)
            done=threading.Event()
            worker=threading.Thread(target=amd19.monitor,args=(out,gpu,done,time.monotonic(),None),daemon=True)
            worker.start()
            try:
                net,ck=ev.restore(path,"cuda")
                if ck["samples"]!=step or net.training or any(p.dtype!=torch.float32 or not p.is_cuda for p in net.parameters()):
                    raise ValueError("Expected FP32 EMA on GPU at the selected step")
                del ck
                with torch.inference_mode():
                    if label in ("off","combat","target","route","build"):
                        disable(net,label)
                    for i in range(len(rows),stop,128):
                        if (out/"DRAIN").exists() or time.time()>=float(os.environ["SPIRE_LAB_DEADLINE"]):
                            return
                        seeds=list(range(first+i,first+i+128))
                        games=ev.play(lambda x,m:net(x,m,actor_only=True),seeds,"ironclad",10,
                                      "cuda",4096,True,False,False)
                        rows.extend(map(encoder,games))
                        validate(rows,first,i+128,True)
                        save(partial,state)
                        print(label,panel,len(rows),n,flush=True)
                if len(rows)==n:
                    partial.replace(dest)
            finally:
                done.set()
                worker.join()


def summarize(out,arms):
    groups={}
    results={}
    student_steps=set()
    for file in sorted(out.glob("*-*-*.json")):
        s=json.loads(file.read_bytes())
        m=s["meta"]
        if m["panel"]=="validation" and m["label"] in arms:
            student_steps.add(m["step"])
            if len(student_steps)>1:
                raise ValueError("Cannot compare students at different budgets")
        rows=s["rows"]
        validate(rows,m["first"],m["n"],True)
        n=len(rows)
        wins=sum(x["won"] for x in rows)
        boss=sum(x["boss"] for x in rows)
        results[file.stem]=dict(n=n,wins=wins,pct=100*wins/n,
            floor=sum(x["floor"] for x in rows)/n,cuts=sum(x["truncated"] for x in rows),
            lost_by_act=[sum(x["act"]==a and not x["won"] for x in rows) for a in (1,2,3)],
            boss_reached=boss,boss_pass=wins/boss if boss else None,
            elite2_losses=sum(x["elite2"] for x in rows))
        key=(m["panel"],m["step"] if m["panel"]=="dev" else 0)
        groups.setdefault(key,{})[m["label"]]=rows
    contrasts={}
    for (panel,step),g in groups.items():
        exploratory=[(arms[2],arms[1])] if len(arms)==3 else []
        for a,b in [*((k,arms[0]) for k in arms[1:]), *((k,"T") for k in arms),
                    *exploratory,("P-dev","A"),
                    ("A","T"),*(("F",k) for k in ("off","combat","target","route","build"))]:
            if a in g and b in g:
                contrasts[f"{panel}-{step}-{a}_minus_{b}"]=paired_diff(g[a],g[b])
        if panel=="validation" and len(arms)==3 and all(a in g for a in arms):
            tests=[contrasts[f"{panel}-{step}-{a}_minus_{arms[0]}"] for a in arms[1:]]
            first,second=sorted(tests,key=lambda d:d["p_exact"])
            first["p_holm"]=min(1.,2*first["p_exact"])
            second["p_holm"]=max(first["p_holm"],second["p_exact"])
    return dict(scores=results,contrasts=contrasts)
