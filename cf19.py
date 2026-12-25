"""Two-arm, one-clock RX 9070 XT counterfactual ranking study. Only run dispatches GPU work."""
import argparse
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import amd19
import value19 as lab
import value19_eval as ev
from lag19_stats import ROOT, ROWS, START, UPDATE, OPT, ASSETS, stats, conflicts, dev_drop
from cf19_stats import (OUT, ARMS, PUB, PANELS, seeds, folder, history, verify_rows,
                        gate, allocate, compare, details, encode)
from spire1.cf_pairs import binding, feasible

BANK = OUT/"bank.json"
COLLECT = ("collect","start",0)
BK = "collect_start_0"
LEDGER = OUT/"budget.json"
WINDOW = 43200-180
SAVE = lab.save
LOCK = lab.base.locked


def absolute(n):
    return START+n*ROWS


def recipe(a,n):
    args = lab.recipe("ctrl",absolute(n))
    args[args.index("--run")+1] = folder(a).name
    args[args.index("--publish-after")+1] = str(PUB[a])
    return args


def source(name):
    info = ASSETS[name]
    path = ROOT/"downloads"/info["file"]
    if lab.sha(path) != info["sha256"]:
        raise ValueError("Asset changed: "+name)
    return path


def verify(a,path):
    args = SimpleNamespace(run=folder(a).name, kick_v=.5, kick_pi=1.5, episode_aux=False,
                           publish_after=PUB[a])
    amd19.validate_value_run(path,args)
    step,opt,bf = amd19.read_state(path,args.run)
    n = step-UPDATE
    if not (bf and 0<=n<=386 and n<=opt-OPT<=10*n):
        raise ValueError("Bad optimizer or sample count")
    return n,opt


def check(a):
    run = folder(a)
    src = json.loads((run/"source.json").read_bytes())
    if src["original"] != ASSETS["resume"]["sha256"] or src["arm"]!=a or (run/"KICK_RELEASE").exists():
        raise ValueError("Source mismatch or teacher released")
    path = run/"latest.pt"
    n,opt = verify(a,path)
    if not n and lab.sha(path)!=src["initial"]:
        raise ValueError("Initial checkpoint changed")
    amd19.reconcile(run,UPDATE+n,opt)
    rows = history(a)
    bank = lab.sha(BANK) if n else None
    if any(r.get("audit_pause") for r in rows):
        raise ValueError("KL pause cannot be cleared by resuming")
    if len(rows)!=n or verify_rows(a,rows,bank)!=opt:
        raise ValueError("Checkpoint disagrees with logs")
    if n and lab.base.inspect(path)["cf19"]["cursor"]!=rows[-1]["cf19"]["cursor"]:
        raise ValueError("Checkpoint cursor disagrees with log")
    return n


def prepare(old,release):
    from scripts.fetch_file import retrieve
    mods = list((old/"build").glob("sts_env*.pyd"))
    if len(mods)!=1:
        raise ValueError("Expected one matching Python 3.12 Windows simulator in old/build")
    lab.copy_new(mods[0], ROOT/"build"/mods[0].name)
    for info in ASSETS.values():
        dst = ROOT/"downloads"/info["file"]
        for src in (release/dst.name,old/"downloads"/dst.name):
            lab.copy_new(src,dst,info["sha256"])
        retrieve(info["url"],dst,info["sha256"],info["bytes"])
    from spire1.env import native
    if not hasattr(native.Env,"clone"):
        raise ValueError("Native simulator lacks Env.clone")
    import torch
    from spire1.expansion_state import identical
    torch.set_num_threads(2)
    path = source("resume")
    if amd19.read_state(path,"vlab_tri_ctrl")!=(UPDATE,OPT,True):
        raise ValueError("Expected original ctrl release")
    policy_ck = torch.load(source("start"),map_location="cpu",weights_only=True)
    if policy_ck["samples"]!=START:
        raise ValueError("Wrong evaluation baseline")
    identical(policy_ck["ema"],lab.base.inspect(path)["ema"],"start EMA")
    del policy_ck
    for a in ARMS:
        run = folder(a)
        run.mkdir(parents=True,exist_ok=True)
        with LOCK(run/"training.lock"):
            dst = run/"latest.pt"
            if not dst.exists():
                if LEDGER.exists() or (run/"train.jsonl").exists() or list(run.glob("*.pt")):
                    raise ValueError("Cannot reinitialize this run")
                ck = lab.base.inspect(path)
                ck["args"].update(run=run.name,publish_after=PUB[a],lag_audit=True)
                ck["cf19"] = dict(round=0,cursor=0,settings=binding(a))
                temp = run/"initial.part"
                torch.save(ck,temp)
                identical(ck,lab.base.inspect(temp),"initial")
                del ck
                verify(a,temp)
                SAVE(run/"source.json",dict(arm=a,original=lab.sha(path),initial=lab.sha(temp)))
                temp.replace(dst)
            print(a,"verified rounds",check(a))
    SAVE(OUT/"panels.json",seeds())


def snapshot(a,n):
    return OUT/a/str(absolute(n))/"resume.pt"


def policy(a,n):
    if a in ARMS:
        return snapshot(a,n),absolute(n)
    return source(a),ASSETS[a]["samples"]


def key(kind,a,n):
    return f"{kind}_{a}_{n}"


def schedule(state):
    yield COLLECT
    for n in (2,64):
        for a in ARMS:
            yield "train",a,n
    for a in ARMS:
        yield "hold",a,64
    target = state.get("plan",{}).get("target")
    if not target:
        return
    if target not in (322,386) or not state["gate"]["passed"]:
        raise ValueError("Invalid budget decision")
    for n in (193,target):
        for a in ARMS:
            yield "train",a,n
            if n==target:
                yield "hold",a,n
            yield "dev",a,n
    for a in (*ARMS,"start","T"):
        yield "validation",a,target


def panel_path(kind,a,n):
    if kind=="hold":
        return OUT/f"hold_{a}_{n}.json"
    _,step = policy(a,n)
    return OUT/f"{kind}-{a}-{step}.json"


def digest(state,a,n):
    path,step = policy(a,n)
    sha = state["done"][key("train",a,n)] if a in ARMS else ASSETS[a]["sha256"]
    if lab.sha(path)!=sha:
        raise ValueError("Changed evaluation source")
    return path,step,sha


def panel(state,kind,a,n):
    path,step,sha = digest(state,a,n)
    first,count = PANELS[kind]
    doc = json.loads(panel_path(kind,a,n).read_bytes())
    if doc["meta"]!=dict(sha256=sha,step=step,label=a,panel=kind,first=first,n=count):
        raise ValueError("Panel mismatch")
    ev.validate(doc["rows"],first,count,True)
    return doc["rows"]


def held(state,a,n):
    filename = panel_path("hold",a,n)
    doc = json.loads(filename.read_bytes())
    if (doc["bank"]!=state["done"][BK] or doc["weights"]!=state["done"][key("train",a,n)]
            or len(doc["margins"])!=state["counts"]["hold"]["n"]):
        raise ValueError("Mismatched holdout")
    json.dumps(doc,allow_nan=False)
    return doc["metrics"]


def pilot(state):
    return gate({a:history(a)[:64] for a in ARMS},{a:held(state,a,64) for a in ARMS},state["done"][BK])


def bank_info():
    doc = json.loads(BANK.read_bytes())
    if (any(r["source"]!=ASSETS["start"]["sha256"] or r["teacher"]!=ASSETS["T"]["sha256"]
            for r in doc["blocks"]) or feasible(doc["counts"])!=doc["passed"] or
            any(lab.sha(OUT/(k+".npy"))!=doc["hashes"][k] for k in ("train","hold"))):
        raise ValueError("Bank mismatch")
    return doc


def paused():
    return [p/"DRAIN" for p in (OUT,*map(folder,ARMS)) if (p/"DRAIN").exists()]


def read():
    state = json.loads(LEDGER.read_bytes())
    if (state["schema"]!="cf-v1" or state["end"]!=state["start"]+WINDOW
            or state["seeds"]!=seeds() or state["origin"]!=ASSETS["resume"]["sha256"]):
        raise ValueError("Ledger changed")
    return state


def simulator_hash():
    (path,) = (ROOT/"build").glob("sts_env*.pyd")
    return lab.sha(path)


def child(old,task):
    state = read()
    pending = next((t for t in schedule(state) if key(*t) not in state["done"]),None)
    if task!=pending or str(old)!=state["old"] or state["status"]!="running":
        raise ValueError("Unexpected CF worker")
    kind,a,n = task
    if (revision()!=state["commit"] or simulator_hash()!=state["simulator"]
            or old==ROOT or not (old/"amd19.py").is_file()):
        raise ValueError("Changed experiment code")
    if any((folder(b)/"KICK_RELEASE").exists() for b in ARMS):
        raise ValueError("Unexpected teacher release")
    os.environ.update(SPIRE_LAB_DEADLINE=str(state["end"]), SPIRE_PUBLIC_GPUS="0",
                      OMP_WAIT_POLICY="PASSIVE", TORCH_BLAS_PREFER_HIPBLASLT="1")
    with LOCK(old/"checkpoints/amd19-gpu0.lock"):
        if paused() or time.time()>=state["end"]:
            return
        if task==COLLECT:
            from cf19_collect import collect
            collect(source("start"),source("T"),state["start"]+5400)
            return
        if lab.sha(BANK)!=state["done"][BK] or not bank_info()["passed"]:
            raise ValueError("Missing or changed bank")
        if kind=="train":
            os.environ.update(SPIRE_CF_JOB=f"{folder(a).name}/{absolute(n)}",SPIRE_CF_BANK=state["done"][BK])
            run = folder(a)
            with LOCK(run/"training.lock"):
                current = check(a)
                previous = max((m for k,b,m in schedule(state)
                                if k=="train" and b==a and key(k,b,m) in state["done"]),default=0)
                if current<previous or (current==previous and previous and
                        lab.sha(run/"latest.pt")!=state["done"][key("train",a,previous)]):
                    raise ValueError("Changed previous stage")
            if current>n:
                raise ValueError("Ahead of schedule")
            if current<n:
                if paused() or time.time()>=state["end"]:
                    return
                sys.argv = ["amd19.py",*recipe(a,n)]
                amd19.main()
            if paused():
                return
            dest = snapshot(a,n)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with LOCK(run/"training.lock"):
                if check(a)!=n:
                    raise ValueError("Missed checkpoint")
                lab.copy_new(run/"latest.pt",dest,lab.sha(run/"latest.pt"))
        else:
            path,step,sha = digest(state,a,n)
            if not paused() and time.time()<state["end"]:
                if kind=="hold":
                    from cf19_collect import diagnostic
                    diagnostic(path,step,state["done"][BK],panel_path(kind,a,n),sha)
                else:
                    ev.evaluate(OUT,kind,a,path,step,PANELS[kind],sha,encoder=encode)


def enough(mem,gpu):
    return (mem["commit_free_mib"]>=13312 and mem["ram_free_mib"]>=4608 and
            gpu["free_mib"]>=9842 and gpu["edge_c"]<78 and (gpu["hotspot_c"] or 0)<95)


def recover(state,task,token):
    kind,a,n = task
    if task==COLLECT:
        return False
    train = kind=="train"
    run = folder(a) if train else OUT
    flag = run/"DRAIN"
    if paused()!=[flag] or flag.read_bytes()!=("memory:"+token).encode("ascii"):
        return False
    stamp = flag.stat().st_mtime_ns
    if train:
        tail = amd19.tail(run/"train.jsonl")
        session = amd19.tail(run/"amd_sessions.jsonl")
        if (not tail or tail.get("audit_pause") or not session or not session["paused"]
                or session["stop"]!=tail["update"] or session["post"]!=tail["ema_steps"]
                or not (run/"latest.pt").is_file() or session["target_steps"]!=absolute(n)):
            return False
    def safe():
        return (time.time()<state["end"] and paused()==[flag] and flag.stat().st_mtime_ns==stamp
                and flag.read_bytes()==("memory:"+token).encode("ascii")
                and not any((folder(b)/"KICK_RELEASE").exists() for b in ARMS)
                and shutil.disk_usage(OUT).free>=9*2**30)
    if len(state["recoveries"])>=4 or not safe():
        return False
    delay = min(600,60*2**len(state["recoveries"]))
    print("Memory drain. Waiting for stable seconds",delay,flush=True)
    since = None
    with closing(amd19.ADL()) as gpu:
        while safe():
            mem,v = amd19.ram(),gpu.read()
            if v["edge_c"]>=84 or (v["hotspot_c"] or 0)>=100 or v["free_mib"]<850:
                return False
            if enough(mem,v):
                now = time.monotonic()
                if since is None:
                    since = now
                if now-since>=delay and safe():
                    state["recoveries"].append(dict(task=task,time=time.time(),memory=mem,gpu=v))
                    SAVE(LEDGER,state)
                    if not safe():
                        return False
                    with ExitStack() as locks:
                        for path in lock_paths(Path(state["old"])):
                            locks.enter_context(LOCK(path))
                        if not safe() or revision()!=state["commit"]:
                            return False
                        flag.unlink()
                    return True
            else:
                since = None
            time.sleep(5)
    return False


def revision():
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"]):
        raise ValueError("Use a clean checkout")
    return commit


def lock_paths(old):
    return [old/"checkpoints/amd19-gpu0.lock",ROOT/"checkpoints/amd19-gpu0.lock",
            *(folder(a)/"training.lock" for a in ARMS)]


def verify_done(state):
    seen_gap = False
    expected = set()
    for task in schedule(state):
        kind,a,n = task
        k = key(*task)
        if k not in state["done"]:
            seen_gap = True
            continue
        if seen_gap:
            raise ValueError("Non-contiguous ledger")
        expected.add(k)
        if task==COLLECT:
            info = bank_info()
            if lab.sha(BANK)!=state["done"][k] or not info["passed"] or info["counts"]!=state["counts"]:
                raise ValueError("Unverified bank or counts")
        elif kind=="hold":
            held(state,a,n)
            if lab.sha(panel_path(kind,a,n))!=state["done"][k]:
                raise ValueError("Changed holdout")
        elif kind=="train":
            digest(state,a,n)
        else:
            rows = panel(state,*task)
            if lab.sha(panel_path(*task))!=state["done"][k] or (kind=="dev" and dev_drop(rows)):
                raise ValueError("Changed or regressed panel")
    if set(state["done"]) != expected:
        raise ValueError("Invalid ledger tasks")
    if "plan" in state:
        prior = pilot(state)
        if prior!=state["gate"] or allocate(prior,state["plan"]["remaining_s"])!=state["plan"]:
            raise ValueError("Pilot or time decision changed")


def report(state):
    data = dict(budget=state, arms={})
    for a in ARMS:
        rows = history(a)
        if rows:
            verify_rows(a,rows,state["done"][BK])
            data["arms"][a] = dict(summary=lab.metrics(rows),rank=details(rows),warmup_lag=[r["lag_steps"] for r in rows[:4]],
                                   conflicts=conflicts(rows), steady=stats(rows) if len(rows)>4 else None)
    data["holdout"] = {key(k,a,n):held(state,a,n) for k,a,n in schedule(state)
                       if k=="hold" and key(k,a,n) in state["done"]}
    if BANK.exists():
        data["bank"] = bank_info()
    if state["status"]=="complete":
        if not state["core_complete"] or not state["gate"]["passed"]:
            raise ValueError("Missing successful mechanism checks")
        verify_done(state)
        target = state["plan"]["target"]
        if not target or not all(key(*t) in state["done"] for t in schedule(state)):
            raise ValueError("Incomplete experiment")
        expected = {panel_path(*t) for t in schedule(state) if t[0] in ("dev","validation")}
        if any(len(history(a))!=target for a in ARMS):
            raise ValueError("Missing final training logs")
        if set(OUT.glob("*-*-*.json"))!=expected:
            raise ValueError("Unexpected extra panels")
        data.update(ev.summarize(OUT,ARMS))
        compare(data,{a:panel(state,"validation",a,target) for a in (*ARMS,"start","T")})
    elif state.get("regression"):
        data["development_stop"] = ev.summarize(OUT,ARMS)["scores"]
    SAVE(OUT/"report.json",data)
    print(state["status"],state.get("gate"),state.get("plan"),data.get("primary"),flush=True)


def execute(state,auto):
    old = state["old"]
    while True:
        if time.time()>=state["end"]:
            return "deadline"
        if paused():
            return "paused"
        task = next((t for t in schedule(state) if key(*t) not in state["done"]),None)
        if task is None:
            if "plan" in state:
                return "complete" if state["plan"]["target"] else "pilot_only"
            g = pilot(state)
            state.update(gate=g,plan=allocate(g,state["end"]-time.time()))
            SAVE(LEDGER,state)
            print("Pilot",g,state["plan"],flush=True)
            if not g["passed"]:
                return "gate_failed"
            if not state["plan"]["target"]:
                return "insufficient_time"
            continue
        kind,a,n = task
        k = key(*task)
        token = secrets.token_hex(16)
        env = os.environ.copy()
        env.pop("SPIRE_LAG_MEMORY_TOKEN",None)
        if auto:
            env["SPIRE_LAG_MEMORY_TOKEN"] = token
        start = time.time()
        print(k, "remaining seconds",int(state["end"]-start),flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8","-u",str(ROOT/"cf19.py"),"_worker",
                        "--old",old,"--task",kind,a,str(n)],env=env,check=True)
        state["seconds"][k] = state["seconds"].get(k,0)+time.time()-start
        SAVE(LEDGER,state)
        if time.time()>=state["end"]:
            return "deadline"
        if paused():
            if auto and recover(state,task,token):
                continue
            return "paused" if time.time()<state["end"] else "deadline"
        if task==COLLECT:
            info = bank_info()
            state["counts"] = info["counts"]
            if not info["passed"]:
                return "bank_failed"
            path = BANK
        elif kind=="hold":
            path = panel_path(*task)
            held(state,a,n)
        elif kind=="train":
            path = snapshot(a,n)
            if n==2:
                rows = history(a)
                verify_rows(a,rows,state["done"][BK])
                if a=="pair" and not details(rows)["probes"]:
                    return "smoke_failed"
                if len(rows)!=2 or not any(r["next_publish_at"]==PUB[a] for r in rows):
                    return "smoke_failed"
        else:
            path = panel_path(*task)
            rows = panel(state,*task)
            if kind=="dev" and dev_drop(rows):
                state["regression"] = k
                (OUT/"DRAIN").touch()
                return "dev_regression"
        state["done"][k] = lab.sha(path)
        SAVE(LEDGER,state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preview","prepare","run","pause","report","_worker"))
    p.add_argument("--old",type=Path,default=Path.cwd())
    p.add_argument("--release",type=Path,default=Path.cwd()/"release-triple")
    p.add_argument("--recover-memory",action="store_true")
    p.add_argument("--confirm-seeds",action="store_true",help="Local private range audit passed")
    p.add_argument("--resume-paused",action="store_true")
    p.add_argument("--task",nargs=3,help=argparse.SUPPRESS)
    a = p.parse_args()
    old,release = a.old.resolve(),a.release.resolve()
    os.chdir(ROOT)
    if a.action=="preview":
        print("One 12h clock, base vs pair from",START, "GPU panels",seeds())
        for n in (2,64,193,322,386):
            print(n,absolute(n),"+",n*ROWS)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if a.action=="pause":
        (OUT/"DRAIN").touch()
        for arm in ARMS:
            if folder(arm).is_dir():
                amd19.request_pause(folder(arm))
        return
    if a.action=="_worker":
        if not a.task:
            p.error("Internal task")
        return child(old,(*a.task[:2],int(a.task[2])))
    with LOCK(OUT/"controller.lock"):
        if a.action=="report":
            return report(read())
        if old==ROOT or not (old/"amd19.py").is_file():
            p.error("Use the original AMD directory as --old")
        if a.action=="prepare":
            if LEDGER.exists():
                p.error("An experiment already owns this directory")
            return prepare(old,release)
        if not a.confirm_seeds:
            p.error("Verify reserved ranges locally before --confirm-seeds")
        if json.loads((OUT/"panels.json").read_bytes())!=seeds():
            p.error("Changed panels")
        commit = revision()
        (old/"checkpoints").mkdir(exist_ok=True)
        if LEDGER.exists():
            state = read()
            if state["status"] not in ("running","paused","error"):
                return report(state)
            if state["old"]!=str(old) or state["commit"]!=commit or time.time()>=state["end"]:
                p.error("Changed project, code or deadline elapsed")
            if not a.resume_paused:
                p.error("Inspect stop reason before --resume-paused")
            verify_done(state)
            if any((amd19.tail(folder(b)/"train.jsonl") or {}).get("audit_pause") for b in ARMS):
                p.error("KL guard tripped. Stop and review.")
            with ExitStack() as locks:
                for path in lock_paths(old):
                    locks.enter_context(LOCK(path))
                for flag in paused():
                    flag.unlink()
        else:
            with ExitStack() as locks:
                for path in lock_paths(old):
                    locks.enter_context(LOCK(path))
            if (BANK.exists() or (OUT/"blocks").exists() or a.resume_paused or paused()
                    or list(OUT.glob("*-*-*.*"))) or any(
                    (folder(b)/"train.jsonl").exists() or (folder(b)/"KICK_RELEASE").exists() or
                    (OUT/b).exists() or lab.sha(folder(b)/"latest.pt")!=json.loads(
                    (folder(b)/"source.json").read_bytes())["initial"] for b in ARMS):
                p.error("Existing data without ledger or unprepared checkpoint")
            if shutil.disk_usage(OUT).free<9*2**30:
                p.error("Keep 9 GiB free after preparation")
            for name in ASSETS:
                source(name)
            now = time.time()
            state = dict(schema="cf-v1",start=now,end=now+WINDOW,old=str(old),seconds={},done={},
                         origin=ASSETS["resume"]["sha256"],commit=commit,recoveries=[],seeds=seeds(),
                         simulator=simulator_hash(),seed_ranges_confirmed=True)
        state.update(status="running",core_complete=False)
        SAVE(LEDGER,state)
        try:
            status = execute(state,a.recover_memory)
            state.update(status=status,core_complete=status=="complete",last_exit=time.time())
        except BaseException:
            state["status"] = "error"
            raise
        finally:
            SAVE(LEDGER,state)
        report(state)


if __name__=="__main__":
    main()
