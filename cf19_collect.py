"""Bounded, training-only same-prefix counterfactuals. No model fitting here."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import hashlib
import json
import os
import threading
import time

import numpy as np
import amd19
import training19 as base
from plan19_eval import save
from spire1.cf_pairs import (COUNT, FIRST, DT, OUT, CAP, SPLITS, splits, sha, standard,
                             identity, scene, feasible, validate, forward, open_bank)


class BlockInterrupted(Exception):
    pass


@contextmanager
def guarded():
    import torch
    from spire1.amd_windows import verify
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with base.locked(base.ROOT/"checkpoints/amd19-gpu0.lock"):
        verify(1)
        with closing(amd19.ADL()) as gpu:
            v = gpu.read()
            if v["free_mib"]<9842 or v["edge_c"]>=78 or (v["hotspot_c"] or 0)>=95:
                raise RuntimeError("GPU startup headroom")
            torch.cuda.set_per_process_memory_fraction(8192*2**20/torch.cuda.get_device_properties(0).total_memory,0)
            done = threading.Event()
            worker = threading.Thread(target=amd19.monitor,args=(OUT,gpu,done,time.monotonic(),None),daemon=True)
            worker.start()
            try:
                with torch.inference_mode():
                    yield
            finally:
                done.set()
                worker.join()
                print("peak allocated/reserved MiB",torch.cuda.max_memory_allocated()/2**20,
                      torch.cuda.max_memory_reserved()/2**20,flush=True)


def load(path,n):
    import torch
    from spire1.train import restore
    net,ck = restore(path,"cuda")
    if ck["samples"]!=n or net.training or any(p.dtype!=torch.float32 or not p.is_cuda for p in net.parameters()):
        raise ValueError("Expected frozen FP32 EMA on GPU")
    return net.requires_grad_(False)


def infer(net,obs,mask):
    import torch
    x = torch.as_tensor(np.stack(obs),device="cuda")
    m = torch.as_tensor(np.stack(mask),device="cuda")
    pred = net(x,m,actor_only=True)
    scores = pred["logits"].cpu().numpy()
    if (not np.array_equal(np.isfinite(scores),pred["legal"].cpu().numpy())
            or np.isnan(scores).any() or np.isposinf(scores).any()):
        raise FloatingPointError("Unexpected mask or invalid scores")
    return scores


def public(e):
    return e.observe().tobytes(),e.mask().tobytes()


def step(e,a):
    if e.done or not e.step(int(a)):
        raise ValueError("Illegal counterfactual action")


def fork(e,a,b):
    start = public(e)
    u,v = e.clone(),e.clone()
    if start!=public(u) or start!=public(v):
        raise ValueError("Bad clone")
    step(u,a)
    if public(v)!=start:
        raise ValueError("Shared clone storage")
    first = public(u)
    step(v,b)
    if public(e)!=start or public(u)!=first:
        raise ValueError("Mutated sibling or parent")
    if first!=public(v):
        return u,v
    return None


def pick(x,z,t):
    ids = np.flatnonzero(np.isfinite(z))
    if len(ids)<2 or not standard(x):
        return None
    if not np.array_equal(np.isfinite(t),np.isfinite(z)):
        raise ValueError("Teacher and student masks disagree")
    order = ids[np.argsort(-z[ids],kind="stable")]
    a = int(order[0])
    alt = next((int(i) for i in order[1:] if identity(x,i)!=identity(x,a)),None)
    if alt is None:
        return None
    h = int(t.argmax())
    teacher = identity(x,h)!=identity(x,a)
    return a,h if teacher else alt,teacher,float(z[a]-z[alt])


def anchors(candidates,seed):
    # Three uniform slots, then prioritize critical fights, disagreement and close calls.
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    taken = Counter()
    chosen = {}
    def add(c,random):
        if c["tick"] not in chosen and taken[c["floor"]]<3:
            chosen[c["tick"]] = dict(c,uniform=random)
            taken[c["floor"]] += 1
    uniform_count = 3+int(seed%5==0)  # 3.2 of 16 on average
    for c in candidates:
        if len(chosen)>=uniform_count:
            break
        add(c,True)
    for c in sorted(candidates,key=lambda c:(not c["critical"],not c["teacher"],c["gap"])):
        if len(chosen)>=16:
            break
        add(c,False)
    return chosen


def fresh(seed):
    from spire1.env import native
    e = native.Env()
    e.reset(seed,10,False,"ironclad")
    return e


def parents(seeds,student,teacher,count,tick):
    env = {s:fresh(s) for s in seeds}
    actions,candidates = defaultdict(list),defaultdict(list)
    cache = {s:{} for s in seeds}
    for j in range(4096):
        if not env:
            break
        tick()
        frame = {s:(e.observe(),e.mask()) for s,e in env.items()}
        keys = {s:(x.tobytes(),m.tobytes()) for s,(x,m) in frame.items()}
        todo = [s for s in env if keys[s] not in cache[s]]
        if todo:
            z = infer(student,*zip(*(frame[s] for s in todo)))
            combat = [s for s in todo if standard(frame[s][0]) and frame[s][1].sum()>1]
            t = dict(zip(combat,infer(teacher,*zip(*(frame[s] for s in combat))))) if combat else {}
            for s,v in zip(todo,z,strict=True):
                x,m = frame[s]
                if s in t and (pair:=pick(x,v,t[s])):
                    a,b,h,gap = pair
                    candidates[s].append(dict(tick=j,floor=int(x[3]),teacher=h,gap=gap,a=a,b=b,
                        critical=scene(x) in ("a2_elite","a3_boss"),
                        digest=hashlib.sha256(b"".join(keys[s])).digest()))
                if len(cache[s])>=12:
                    cache[s].pop(next(iter(cache[s])))
                cache[s][keys[s]] = int(v.argmax())
        for s in list(env):
            e = env[s]
            a = cache[s][keys[s]]
            actions[s].append(a)
            step(e,a)
            count["parent_steps"] += 1
            if e.done:
                del env[s]
    count["parent_cuts"] += len(env)
    for s in seeds:
        yield s,actions[s],anchors(candidates[s],s)


def forks(groups,count,tick):
    for seed,actions,chosen in groups:
        tick()
        e = fresh(seed)
        mirror = e.clone()
        for j,a in enumerate(actions):
            if j in chosen:
                c = chosen[j]
                if a!=c["a"] or hashlib.sha256(b"".join(public(e))).digest()!=c["digest"]:
                    raise ValueError("Prefix replay mismatch")
                count["anchors"] += 1
                children = fork(e,a,c["b"])
                count["branch_steps"] += 2
                if children:
                    yield (seed,c,e.observe(),e.mask(),children)
                else:
                    count["same_successor"] += 1
            step(e,a)
            step(mirror,a)
            if public(e)!=public(mirror) or (e.done,e.won,e.floor)!=(mirror.done,mirror.won,mirror.floor):
                raise ValueError("Divergent cloned suffix")
        count["replay_steps"] += 2*len(actions)


def outcome(e,used,j):
    x = e.observe()
    if e.done:
        if e.won:
            return "win",x
        return ("death" if e.lost and x[0]<=0 else "unknown"),x
    if j+used>=4096:
        return "cut",x
    if not x[7]:
        return ("pass" if x[0]>0 and 0<x[6]<9 else "unknown"),x
    return ("cut" if used>=128 else "live"),x


def preference(left,right):
    (a,x),(b,y) = left,right
    if a in ("win","pass") and b=="death":
        return True,1.
    if b in ("win","pass") and a=="death":
        return False,1.
    if (a==b=="pass" and x[6]==y[6] and x[1]==y[1]>0 and np.array_equal(x[16:22],y[16:22])
            and 10*abs(float(x[0]-y[0]))>=x[1]):
        return bool(x[0]>y[0]),.25
    return None


def simulate(items,student,count,tick):
    # Keep at most 64 pairs. Refill holes instead of waiting for the slowest fight.
    pool = []
    while True:
        tick()
        while len(pool)<64:
            item = next(items,None)
            if item is None:
                break
            pool.append((item,[1,1]))
        if not pool:
            return
        pending,live = [],[]
        for item,used in pool:
            seed,c,x,m,env = item
            ends = [outcome(e,used[k],c["tick"]) for k,e in enumerate(env)]
            if any(r in ("cut","unknown") for r,_ in ends):
                count["cut_or_unknown"] += 1
            elif any(r=="live" for r,_ in ends):
                pending.append((item,used))
                live.extend((e,used,k) for k,e in enumerate(env) if ends[k][0]=="live")
            elif (label:=preference(*ends)):
                top,w = label
                a,b = c["a"],c["b"]
                count["strong" if w==1 else "weak"] += 1
                yield (x,m,seed,c["tick"],a if top else b,b if top else a,w,top,c["teacher"],c["uniform"],used)
            else:
                count["tie_or_resources"] += 1
        pool = pending
        if live:
            z = infer(student,[e.observe() for e,_,_ in live],[e.mask() for e,_,_ in live])
            for (e,used,k),a in zip(live,z.argmax(1),strict=True):
                step(e,a)
                used[k] += 1
                count["branch_steps"] += 1


def partition(rows):
    mapping = splits()
    rng = np.random.default_rng(1964)
    seen = set()
    banks = {k:[] for k in SPLITS}
    for i in rng.permutation(len(rows)):
        r = rows[i]
        token = (r["obs"].tobytes(),r["mask"].tobytes(),*sorted([r["win"],r["lose"]]))
        k = mapping[int(r["seed"])]
        if token not in seen and len(banks[k])<CAP[k]:
            seen.add(token)
            banks[k].append(i)
    return {k:rows[np.asarray(ids,dtype=int)] for k,ids in banks.items()}


def collect(start,teacher,until):
    def tick():
        if time.time()>=until or (OUT/"DRAIN").exists():
            raise BlockInterrupted
    blocks = OUT/"blocks"
    blocks.mkdir(exist_ok=True)
    with guarded():
        if time.time()<until:
            student = load(start,1082298368)
            mentor = load(teacher,3800085888)
        for i in range(0,COUNT,128):
            first = FIRST+i
            log = blocks/f"{first}.json"
            if log.exists():
                continue
            began = time.time()
            count = Counter()
            try:
                tick()
                source = parents(range(first,first+128),student,mentor,count,tick)
                items = forks(source,count,tick)
                rows = np.array(list(simulate(items,student,count,tick)),dtype=DT)
                tick()
            except BlockInterrupted:
                save(blocks/"interrupted.json",dict(first=first,seconds=time.time()-began,counts=count))
                break
            dest = log.with_suffix(".npy")
            np.save(dest,rows,allow_pickle=False)
            info = dict(first=first,n=128,seconds=time.time()-began,counts=count,pairs=len(rows),
                        sha256=sha(dest),source=sha(start),teacher=sha(teacher))
            save(log,info)
            print("CF block",info,flush=True)
        if not (OUT/"DRAIN").exists():
            finalize(blocks)


def finalize(blocks):
    archives,info = [],[]
    for log in sorted(blocks.glob("[0-9]*.json")):
        rec = json.loads(log.read_bytes())
        dest = log.with_suffix(".npy")
        if rec["first"]!=FIRST+len(info)*128 or rec["sha256"]!=sha(dest):
            raise ValueError("Bad block")
        info.append(rec)
        archives.append(np.load(dest,mmap_mode="r",allow_pickle=False))
    # np.concatenate otherwise strips alignment padding after .npy roundtrip.
    rows = np.concatenate(archives,dtype=DT) if archives else np.empty(0,dtype=DT)
    archives.clear()  # release Windows mappings before validation
    counts,hashes = {},{}
    for k,b in partition(rows).items():
        counts[k] = validate(b,k)
        dest = OUT/(k+".npy")
        np.save(dest,b,allow_pickle=False)
        hashes[k] = sha(dest)
    save(OUT/"bank.json",dict(blocks=info,counts=counts,hashes=hashes,passed=feasible(counts),
                               raw_pairs=len(rows),source_seeds=len(info)*128))
    print("Final CF yields",counts,flush=True)


def metrics(rows,diff):
    groups = defaultdict(lambda:defaultdict(list))
    for r,d in zip(rows,diff,strict=True):
        kind = "strong" if r["weight"]==1 else "weak"
        for label in (kind,kind+"_"+scene(r["obs"]),kind+("_top" if r["top"] else "_alt")):
            groups[label][int(r["seed"])].append((float(d>0),np.logaddexp(0,.2-d),d))
    out = {}
    for k,s in groups.items():
        a,l,m = np.mean([np.mean(v,axis=0) for v in s.values()],axis=0)
        out[k] = dict(acc=float(a),loss=float(l),margin=float(m),seeds=len(s),pairs=sum(map(len,s.values())))
    return out


def diagnostic(path,step,bank,dest,weight_sha):
    rows = open_bank("hold",bank)
    diff = []
    with guarded():
        net = load(path,step)
        for i in range(0,len(rows),128):
            if (OUT/"DRAIN").exists() or time.time()>=float(os.environ["SPIRE_LAB_DEADLINE"]):
                return
            _,d = forward(net,rows[i:i+128],"cuda")
            diff.extend(d.cpu().tolist())
    save(dest,dict(bank=bank,weights=weight_sha,metrics=metrics(rows,diff),margins=diff))
