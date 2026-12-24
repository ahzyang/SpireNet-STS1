"""Three serial A10 arms on one RX 9070 XT. Only run launches GPU work."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import value19 as lab
import value19_eval as ev

ARMS = ("ctrl", "v0", "delayed")
ROWS = lab.base.ROWS
START = lab.START
SMOKE, MID, FLOOR, GOAL = (START+n*ROWS for n in (2, 193, 386, 450))
CLOSE = 180  # leave wall time for draining, checkpointing and reporting


def configure():
    lab.OUT = lab.ROOT/"results/value19_triple"
    lab.PREFIX = "vlab_tri_"
    lab.MARKS = (SMOKE, MID, FLOOR, GOAL)


def preview():
    print("One shared 12h clock. From", START, "on one RX 9070 XT")
    for mark in lab.MARKS:
        print("ctrl v0 delayed", mark, "+", mark-START,
              "optional upper bound" if mark == GOAL else "required")
    print("At", MID, "and common final: GPU dev 512 x 3")
    print("Core GPU validation 2048 x 4: ctrl v0 delayed T")
    print("Only with spare time: A P-dev validation, F + 5 masks on dev")


def plan(times, now, end):
    """Wall time only. No scores, including mid-point scores, enter allocation."""
    speed = {}
    for a in ARMS:
        seconds = max(times.get(f"train_{a}_{m}", 0) for m in (MID, FLOOR))
        # The first block after smoke is 191 rounds, the second is 193.
        speed[a] = 191*ROWS/seconds if seconds > 0 else None
    dev = max(155., *(times.get(f"dev_{a}_{MID}", 0) for a in ARMS))
    # 3 dev panels and 4 x 4 validation panels. Include launches, safety margin.
    reserve = math.ceil(19*dev*1.15 + 180)
    cutoff = end - reserve
    rounds = 0
    if all(speed.values()) and all(times.get(f"train_{a}_{m}") for a in ARMS for m in (MID,FLOOR)):
        per_round = sum(ROWS/speed[a] for a in ARMS)
        rounds = min(64, math.floor((cutoff-now-3*65)/(1.12*per_round)))
    # Three new processes and restarts are not worthwhile for a very short tail.
    target = FLOOR + (rounds if rounds >= 16 else 0)*ROWS
    return dict(target=target, speed_sps=speed, at=now, seconds_per_512=dev,
                reserve_s=reserve, extension_end=cutoff, prefix_first=now>cutoff)


def read_budget():
    p = lab.OUT/"budget.json"
    if p.exists():
        state = json.loads(p.read_bytes())
        if not (state["schema"] == 1 and state["end"] == state["start"]+43200-CLOSE):
            raise ValueError("Unexpected wall clock ledger")
        return state
    return None


def record(state):
    lab.save(lab.OUT/"budget.json", state)


def allowed(state, action, name, mark, limit):
    if not state or state.get("finished") or state.get("status")!="running":
        return False
    goal = state.get("plan", {}).get("target")
    final = state.get("final")
    if action == "train":
        return (not final and name in ARMS and not limit and
                (mark in (SMOKE,MID,FLOOR) or (mark == goal and FLOOR < mark <= GOAL
                                               and (mark-START)%ROWS == 0)))
    if action == "dev" and not limit:
        return ((name in ARMS and mark in (MID,final))
                or (mark == final and name in ("F",*lab.OFF)))
    if action == "validation" and mark == final:
        return ((name in (*ARMS,"T") and limit in (0,512)) or
                (name in ("A","P-dev") and not limit))
    return False


def drained():
    return any((p/"DRAIN").exists() for p in (lab.OUT,*map(lab.runpath,ARMS)))


def child(old, state, action, name, mark, limit):
    if not allowed(state,action,name,mark,limit) or str(old)!=state["old"]:
        raise ValueError("Invalid triple task")
    if drained() or time.time() >= state["end"]:
        return
    os.environ.update(SPIRE_LAB_DEADLINE=str(state["end"]), SPIRE_PUBLIC_GPUS="0",
                      OMP_WAIT_POLICY="PASSIVE", TORCH_BLAS_PREFER_HIPBLASLT="1")
    os.environ.pop("SPIRE_EXTENSION_END",None)
    if action=="train" and mark>FLOOR:
        cutoff=state["plan"]["extension_end"]
        if time.time()>=cutoff:
            return
        os.environ["SPIRE_EXTENSION_END"]=str(cutoff)
        lab.MARKS=(*lab.MARKS,mark)
    lab.worker(old,action,name,mark,limit or None)


class Halt(Exception):
    pass


def run(old, state):
    end = state["end"]
    times = state["seconds"]
    def guard():
        if drained() or time.time()>=end:
            raise Halt("paused" if drained() else "deadline")

    def task(action, name, mark, limit=0):
        guard()
        key=f"{action}_{name}_{mark}" + ("_prefix" if limit else "")
        if key in state["done"]:
            if action=="train":
                src=lab.snapshot(name,mark)
                if not src.exists() or lab.sha(src)!=state["done"][key]:
                    raise ValueError("Changed or missing archived checkpoint")
                return True
            # The cache reader verifies panel identity, policy hash and seed order.
            src,step=lab.files(name,mark)
            path=lab.OUT/f"{action}-{name}-{step}.json"
            if not path.exists() and limit:
                path=path.with_suffix(".partial")
            if not path.exists() or lab.sha(src)!=state["done"][key]:
                raise ValueError("Missing panel or changed evaluation source")
            data=json.loads(path.read_bytes())
            first,n=lab.PANELS[action]
            if data["meta"]!=dict(sha256=state["done"][key],label=name,step=step,n=n,first=first,panel=action):
                raise ValueError("Changed panel metadata")
            ev.validate(data["rows"],first,n,not limit)
            if limit and len(data["rows"])<limit:
                raise ValueError("Missing prefix")
            return True
        start=time.time()
        train=action=="train"
        step=lab.check_run(name) if train else 0
        if train and step>mark:
            raise ValueError("Unexpected checkpoint ahead of schedule")
        if not train or step<mark:
            if train and mark>FLOOR and time.time()>=state["plan"]["extension_end"]:
                return False
            print(action,name,mark,limit or "", "remaining seconds",int(end-time.time()),flush=True)
            subprocess.run([sys.executable,"-B","-X","utf8","-u",str(lab.ROOT/"triple19.py"),
                            "_worker","--old",str(old),"--task",action,name,str(mark),str(limit)],check=True)
            times[key]=times.get(key,0)+time.time()-start
            record(state)
            guard()
        if train:
            if mark>FLOOR and lab.check_run(name)<mark:
                if time.time()<state["plan"]["extension_end"]:
                    raise RuntimeError("Unexpected short extension")
                return False
            src=lab.archive(name,mark)
            if name=="delayed" and mark>=MID:
                check_delayed(mark)
        else:
            src,step=lab.files(name,mark)
            path=lab.OUT/f"{action}-{name}-{step}.json"
            if limit and not path.exists():
                path=path.with_suffix(".partial")
            rows=json.loads(path.read_bytes())["rows"]
            ev.validate(rows,*lab.PANELS[action],not limit)
            if limit and len(rows)<limit:
                raise RuntimeError("Incomplete validation prefix")
            if action=="dev" and mark==MID and lab.dev_drop(rows):
                flag=lab.OUT/f"warn_{name}_{mark}.txt"
                if not flag.exists():
                    flag.write_text("Review development regression before resuming.",encoding="utf8")
                    (lab.OUT/"DRAIN").touch()
        state["done"][key]=lab.sha(src)
        record(state)
        guard()
        return True

    try:
        for mark in (SMOKE,MID,FLOOR):
            for a in ARMS:
                task("train",a,mark)
                if mark==MID:
                    task("dev",a,MID)
        if "plan" not in state:
            state["plan"]=plan(times,time.time(),end)
            print("Budget decision",state["plan"],flush=True)
            record(state)
        p=state["plan"]
        if "final" not in state:
            target=p["target"]
            extended=target>FLOOR and all(task("train",a,target) for a in ARMS)
            state["final"]=target if extended else FLOOR
            state["prefix_first"]=time.time()>p["extension_end"]
            record(state)
        final=state["final"]
        print("Fixed common checkpoint",final,flush=True)
        if state["prefix_first"]:
            for name in (*ARMS,"T"):
                task("validation",name,final,512)
        for name in (*ARMS,"T"):
            task("validation",name,final)
        for a in ARMS:
            task("dev",a,final)
        state["core_complete"]=True
        record(state)
        for tag,action,models,blocks in [("sync","validation",("A","P-dev"),8),
                                         ("masks","dev",("F",*lab.OFF),6)]:
            guard()
            if tag not in state["optional"]:
                estimate=max(p["seconds_per_512"],*(times.get(f"dev_{a}_{final}",0) for a in ARMS))
                state["optional"][tag]=end-time.time()>=1.2*blocks*estimate+90
                record(state)
            if state["optional"][tag]:
                for name in models:
                    task(action,name,final)
        state["finished"]=time.time()
        state["status"]="complete"
    except Halt as exc:
        state["status"]="deadline" if time.time()>=end else str(exc)
    except BaseException:
        state["status"]="error"
        raise
    finally:
        record(state)
    lab.report(ARMS,state)
    print("Status",state["status"],"core_complete",state["core_complete"],
          "common step",state.get("final"),flush=True)


def check_delayed(mark):
    path=lab.runpath("delayed")/"train.jsonl"
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    if not rows or rows[-1]["steps"]!=mark or not any(
            act["cross_fragment"] for r in rows for act in r["episode_acts"].values()):
        (lab.OUT/"DRAIN").touch()
        raise RuntimeError("No cross-fragment labels consumed. Inspect delayed logs.")


def main():
    configure()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preview","prepare","run","pause","report","_worker"))
    p.add_argument("--old",type=Path,default=Path.cwd())
    p.add_argument("--release",type=Path,default=Path.cwd()/"release-plus1")
    p.add_argument("--task",nargs=4,help=argparse.SUPPRESS)
    p.add_argument("--resume-paused",action="store_true")
    a=p.parse_args()
    old,release=a.old.resolve(),a.release.resolve()
    os.chdir(lab.ROOT)
    if a.action=="preview":
        return preview()
    lab.OUT.mkdir(exist_ok=True,parents=True)
    if a.action=="pause":
        (lab.OUT/"DRAIN").touch()
        for arm in ARMS:
            if lab.runpath(arm).is_dir():
                lab.amd19.request_pause(lab.runpath(arm))
        return
    if a.action=="_worker":
        if not a.task:
            p.error("Internal task only")
        return child(old,read_budget(),*a.task[:2],*map(int,a.task[2:]))
    with lab.base.locked(lab.OUT/"controller.lock"):
        state=read_budget()
        if a.action=="report":
            return lab.report(ARMS,state)
        if not (old/"amd19.py").is_file() or old==lab.ROOT:
            p.error("Launch from the original AMD worktree")
        if a.action=="prepare":
            return lab.prepare(old,release,ARMS)
        if state and state.get("finished"):
            return lab.report(ARMS,state)
        if state and (str(old)!=state["old"] or time.time()>=state["end"]):
            p.error("Different AMD worktree or original 12h budget exhausted")
        if drained() and not a.resume_paused:
            p.error("Inspect pause reason before run --resume-paused")
        now=time.time()
        for arm in ARMS:
            with lab.base.locked(lab.runpath(arm)/"training.lock"):
                step=lab.check_run(arm)
                if step>GOAL or (not state and step!=START):
                    p.error("Unexpected progress without matching ledger")
        if not state:
            if shutil.disk_usage(lab.OUT).free<9*2**30:
                p.error("Keep 9 GiB free after preparation")
            state=dict(schema=1,start=now,end=now+43200-CLOSE,old=str(old),seconds={},done={},
                       optional={},core_complete=False)
        if a.resume_paused:
            for path in (lab.OUT,*map(lab.runpath,ARMS)):
                (path/"DRAIN").unlink(missing_ok=True)
        state["status"]="running"
        record(state)
        run(old,state)


if __name__=="__main__":
    main()
