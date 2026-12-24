"""Bounded A10 critic comparison. No device use for preview, prepare, report or pause."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import amd19
import training19 as base
from plan19_eval import save
from plus19 import copy_new

ROOT = base.ROOT
OUT = ROOT/"results/value19"
PREFIX = "vlab_"
META = json.loads((ROOT/"benchmarks/amd19-plus1/weights.json").read_bytes())
ARMS = {"ctrl": .5, "v0": 0., "delayed": .5}
START = 1050001408
MARKS = (START+2*base.ROWS, START+321*base.ROWS, START+643*base.ROWS)
PANELS = {"dev": (62000000,512), "validation": (89620000,2048)}
OFF = ("off","combat","target","build","route")


def runpath(arm):
    return ROOT/"checkpoints"/(PREFIX+arm)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def recipe(arm,mark):
    return ["train","--run",runpath(arm).name,"--target-steps",str(mark),
            "--confidence-mode","fixed","--kick-pi","1.5","--kick-v",str(ARMS[arm]),
            "--critic-audit","--allocator-mib","8192","--micro","384","--fine-buckets",
            "--amd-fusion","--teacher-cache","--bf16-cache","--bf16-bootstrap","--bucket-actor",
            "--publish-after","2",*(["--episode-aux"] if arm=="delayed" else [])]


def verify(arm,path):
    a=SimpleNamespace(run=runpath(arm).name,kick_v=ARMS[arm],kick_pi=1.5,episode_aux=arm=="delayed")
    amd19.validate_value_run(path,a)
    step,updates,precision=amd19.read_state(path,a.run)
    n=step-START//base.ROWS
    if not precision or not 0<=n<=643 or not n<=updates-131696<=10*n:
        raise ValueError("Unexpected counters or precision")
    return step*base.ROWS


def prepare(old,release,arms):
    from scripts.fetch_file import retrieve
    modules=list((old/"build").glob("sts_env*.pyd"))
    if len(modules)!=1:
        raise ValueError("Expected one existing Windows Python 3.12 simulator")
    copy_new(modules[0],ROOT/"build"/modules[0].name)
    for key in ("T","A-resume","A","P-dev","F"):
        info=META[key]
        dst=ROOT/"downloads"/info["file"]
        for src in [release/dst.name,old/"downloads"/dst.name]:
            copy_new(src,dst,info["sha256"])
        retrieve(info["url"],dst,info["sha256"],info["bytes"])
    import torch
    from spire1.expansion_state import identical
    torch.set_num_threads(3)
    source=ROOT/"downloads"/META["A-resume"]["file"]
    if amd19.read_state(source,"a10_1b_1050_a")!=(13492,131696,True):
        raise ValueError("Wrong initial checkpoint")
    for arm in arms:
        run=runpath(arm)
        run.mkdir(parents=True,exist_ok=True)
        with base.locked(run/"training.lock"):
            dst=run/"latest.pt"
            if not dst.exists():
                if (run/"train.jsonl").exists() or list(run.glob("*.pt")):
                    raise ValueError("Do not overwrite existing run")
                ck=base.inspect(source)
                ck["args"].update(run=run.name,kick_v=ARMS[arm],critic_audit=True,
                                  episode_aux=arm=="delayed")
                temp=run/"initial.part"
                torch.save(ck,temp)
                identical(ck,base.inspect(temp),"initial")
                del ck
                verify(arm,temp)
                temp.replace(dst)
                save(run/"source.json",dict(original=sha(source),initial=sha(dst),arm=arm))
            check_run(arm)


def check_run(arm):
    run=runpath(arm)
    src=json.loads((run/"source.json").read_bytes())
    if (run/"KICK_RELEASE").exists() or src["original"]!=META["A-resume"]["sha256"] or src["arm"]!=arm:
        raise ValueError("Bad source or teacher release")
    step=verify(arm,run/"latest.pt")
    if step==START and sha(run/"latest.pt")!=src["initial"]:
        raise ValueError("Changed initial state")
    return step


def tasks(arms):
    for mark in MARKS:
        for arm in arms:
            yield ("train",arm,mark)
            if mark!=MARKS[0]:
                yield ("dev",arm,mark)
    for model in (*arms,"T","A","P-dev"):
        yield ("validation",model,MARKS[-1])
    for model in ("F",*OFF):
        yield ("dev",model,MARKS[-1])


def snapshot(arm,mark):
    return OUT/arm/str(mark)/"resume.pt"


def archive(arm,mark):
    run=runpath(arm)
    dest=snapshot(arm,mark)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with base.locked(run/"training.lock"):
        if check_run(arm)!=mark:
            raise ValueError("Wrong milestone")
        copy_new(run/"latest.pt",dest,sha(run/"latest.pt"))
    return dest


def files(label,mark):
    if label in ARMS:
        return snapshot(label,mark),mark
    info=META["F" if label in OFF else label]
    src=ROOT/"downloads"/info["file"]
    if sha(src)!=info["sha256"]:
        raise ValueError("Changed policy")
    return src,info["samples"]


def report(arms, budget=None):
    from value19_eval import summarize
    result=summarize(OUT,arms)
    if budget is not None:
        result["budget"]=budget
    for arm in arms:
        path=runpath(arm)/"train.jsonl"
        if path.exists():
            rows=[json.loads(l) for l in path.read_bytes().splitlines(keepends=True) if l.endswith(b"\n")]
            if rows:
                if budget and budget.get("final") and rows[-1]["steps"]>budget["final"]:
                    result.setdefault("latest_including_extra",{})[arm]=metrics(rows)
                    rows=[r for r in rows if r["steps"]<=budget["final"]]
                result[arm]=metrics(rows)
    save(OUT/"report.json",result)
    print(json.dumps(result,indent=2))


def dev_drop(rows):
    """Exploratory safety rule vs the published 1.05B A development panel."""
    from value19_eval import exact,validate
    validate(rows,*PANELS["dev"],True)
    src=ROOT/"benchmarks/amd19-plus1/abc_1b_1050/episodes.csv"
    with src.open(encoding="utf-8-sig") as f:
        old={int(r["seed"]):int(r["won"]) for r in csv.DictReader(f)
             if r["group"]=="A" and r["mark"]=="1050"}
    if len(old)!=512 or sum(old.values())!=419:
        raise ValueError("Wrong development baseline")
    b=sum(r["won"] and not old[r["seed"]] for r in rows)
    c=sum(old[r["seed"]] and not r["won"] for r in rows)
    return c-b>=26 and exact(b,c)<.05


def metrics(rows):
    import math
    def window(seq):
        return sum(r["trained_rows"] for r in seq)/(base.ROWS*len(seq)),sum(r["kl_stop"] for r in seq)/len(seq)
    usage,stop=window(rows)
    audit={}
    for a in (1,2,3):
        def total(k):
            return sum(r["critic_audit"][f"act{a}_{k}"] for r in rows)
        n=total("rows")
        known=total("known")
        size=math.sqrt(total("ce_sq")*total("kd_sq"))
        audit[a]=dict(rows=n,coverage=known/max(n,1),positive=total("positive")/known if known else None,
                      predicted=total("predicted")/max(n,1),teacher_gap=total("teacher_gap")/max(n,1),
                      target_gap=total("target_gap")/max(n,1),opposed=total("opposed")/max(n,1),
                      cosine=total("dot")/size if size else None)
    result=dict(steps=rows[-1]["steps"],rows_used=usage,stop_rate=stop,acts=audit)
    if "episode_used" in rows[-1]:
        result["delayed_labels"] = {
            "available": sum(r["episode_available"] for r in rows),
            "used": sum(r["episode_used"] for r in rows),
            "by_act": {a: {k: sum(r["episode_acts"][str(a)][k] for r in rows if "episode_acts" in r)
                           for k in ("used","positive","cross_fragment")} for a in (1,2,3)}
        }
    return result


def worker(old,action,label,mark,limit=None):
    if not (old/"amd19.py").is_file() or old==ROOT:
        raise ValueError("Specify the previous AMD worktree")
    (old/"checkpoints").mkdir(exist_ok=True)
    with base.locked(old/"checkpoints/amd19-gpu0.lock"):
        if (OUT/"DRAIN").exists() or time.time()>=float(os.environ["SPIRE_LAB_DEADLINE"]):
            return
        if action=="train":
            if label not in ARMS or mark not in MARKS:
                raise ValueError("Invalid training task")
            sys.argv=["amd19.py",*recipe(label,mark)]
            amd19.main()
        else:
            from value19_eval import evaluate
            path,step=files(label,mark)
            evaluate(OUT,action,label,path,step,PANELS[action],sha(path),limit=limit)


def run(old,arms,hours):
    end=time.time()+hours*3600
    env=dict(os.environ,SPIRE_LAB_DEADLINE=str(end),SPIRE_PUBLIC_GPUS="0",OMP_WAIT_POLICY="PASSIVE",
             TORCH_BLAS_PREFER_HIPBLASLT="1")
    def paused():
        return time.time()>=end or any((p/"DRAIN").exists() for p in [OUT,*map(runpath,arms)])
    if shutil.disk_usage(OUT).free < 6*2**30:
        raise RuntimeError("Reserve 6 GiB after preparation")
    for action,label,mark in tasks(arms):
        if paused():
            print("Paused or time budget reached")
            break
        if action=="train":
            dest=snapshot(label,mark)
            step=check_run(label)
            if step>=mark:
                if step==mark:
                    archive(label,mark)
                elif not dest.is_file() or verify(label,dest)!=mark:
                    raise RuntimeError("Missing milestone")
                continue
        print(action,label,mark,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8","-u",str(ROOT/"value19.py"),"_worker",
                        "--old",str(old),"--task",action,label,str(mark)],env=env,check=True)
        if action=="train" and not paused():
            archive(label,mark)
        if action=="dev" and mark==MARKS[1] and label in arms and not paused():
            path=OUT/f"dev-{label}-{mark}.json"
            flag=OUT/f"warn_{label}_{mark}.txt"
            if not flag.exists() and dev_drop(json.loads(path.read_bytes())["rows"]):
                flag.write_text("Review severe development regression before resuming.",encoding="utf8")
                (OUT/"DRAIN").touch()
        if paused():
            print("Waiting for explicit continuation at a saved boundary")
            break
    report(arms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preview","prepare","run","pause","report","_worker"])
    p.add_argument("--old",type=Path,default=Path.cwd())
    p.add_argument("--release",type=Path,default=Path.cwd()/"release-plus1")
    p.add_argument("--pair",choices=["v0","delayed"],default="v0")
    p.add_argument("--hours",type=float,default=12.)
    p.add_argument("--resume-paused",action="store_true")
    p.add_argument("--task",nargs=3,help=argparse.SUPPRESS)
    a=p.parse_args()
    old,release=a.old.resolve(),a.release.resolve()
    os.chdir(ROOT)
    arms=("ctrl",a.pair)
    if a.action=="preview":
        for t in tasks(arms):
            print(*t)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if a.action=="_worker":
        if (not a.task or not os.environ.get("SPIRE_LAB_DEADLINE")
                or (a.task[0],a.task[1],int(a.task[2])) not in
                   set(tasks(("ctrl","v0"))).union(tasks(("ctrl","delayed")))):
            p.error("Internal task only")
        return worker(old,*a.task[:2],int(a.task[2]))
    if a.action=="pause":
        (OUT/"DRAIN").touch()
        for arm in ARMS:
            if runpath(arm).is_dir():
                amd19.request_pause(runpath(arm))
        return
    with base.locked(OUT/"controller.lock"):
        if a.action=="report":
            return report(arms)
        if not (old/"amd19.py").is_file() or old==ROOT:
            p.error("Use --old to identify the existing AMD project")
        if a.action=="prepare":
            return prepare(old,release,arms)
        if not a.resume_paused and any((f/"DRAIN").exists() for f in (OUT,*map(runpath,arms))):
            p.error("Inspect logs and explicitly pass --resume-paused after resolving the cause")
        if not 0<a.hours<=12:
            p.error("Use a positive budget up to 12 hours per invocation")
        for arm in arms:
            with base.locked(runpath(arm)/"training.lock"):
                check_run(arm)
        if a.resume_paused:
            for folder in (OUT,*map(runpath,arms)):
                (folder/"DRAIN").unlink(missing_ok=True)
        run(old,arms,a.hours)


if __name__=="__main__":
    main()
