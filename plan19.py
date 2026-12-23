"""Bounded RX 9070 XT Plan A. Only 'run' starts training. Launch from the prior AMD project."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import training19 as base
import expand19
import plan19_eval as ev

START = 1_000_038_400
SMOKE = START + 2*base.ROWS
BUDGETS = (10,25,50,100)
SPS = 3666.8
OPT = 125315


def checkpoints(budget):
    # Align to the same absolute step boundaries as the historical AMD curve.
    return [SMOKE]+[math.ceil((1000+n)*1_000_000/base.ROWS)*base.ROWS
                    for n in (5,10,25,50,75,100) if n<=budget]


def panels(step, budget):
    marks=checkpoints(budget)
    if step not in marks[2:]:
        return []
    labels=["dev-full"]
    if step==marks[-1] and budget>=50:
        labels += ["dev-off",*["dev-"+head for head in ev.HEADS],"test-full"]
    return labels


def stage(n):
    return "heads" if n<100 else "heads+top" if n<500 else "all"


def preview(budget):
    for mark in checkpoints(budget):
        print(mark, "new steps", mark-START, "rounds", (mark-START)//base.ROWS,
              "training hours at 80% speed",round((mark-START)/(.8*SPS*3600),2),
              "eval",panels(mark,budget) or "checks only")
    print("Hours exclude evaluation, startup and pauses. No device access.")


def child(script,*args):
    subprocess.run([sys.executable,"-X","utf8","-u",str(base.ROOT/script),*map(str,args)],
                   check=True,cwd=base.ROOT)


def duration_log(run):
    src=run/"amd_sessions.jsonl"
    if not src.exists():
        return []
    return [json.loads(row) for row in src.read_text(encoding="utf8").splitlines() if row.strip()]


def current(run):
    import torch
    from spire1.expansion_state import validate
    from spire1.course import Course
    torch.set_num_threads(4)
    ck=base.inspect(run/"latest.pt",expanded=True)
    groups=ck["optimizer"]["param_groups"]
    if (ck["args"]["run"]!=run.name or ck["args"]["size"]!="19m-plus1"
            or groups[0]["expand_plan"]!="staged" or ck["kick_release"] is not None
            or (run/"KICK_RELEASE").exists() or Course(ck["course"]).weights()!={10:1.0}
            or ck["args"]["kick_pi"]!=1.5 or ck["args"]["kick_v"]!=.5):
        raise ValueError("Expected staged Plus1, A10 only, unchanged 1.5/0.5 teacher guidance")
    validate(ck)
    return ck["samples"],groups[0]["ema_steps"]


def fetch_reference(old):
    from scripts.fetch_file import retrieve
    from plus19 import copy_new
    for path in (old/ev.ARCHIVE,old/"release-1b"/ev.ARCHIVE.name):
        copy_new(path,ev.ARCHIVE,ev.SHA)
    retrieve(expand19.URL+ev.ARCHIVE.name,ev.ARCHIVE,ev.SHA,287147)
    for panel in ev.PANELS:
        ev.reference(panel)


def archive(run,folder,step):
    """Preserve the exact full checkpoint. No inference export can be mistaken for a resume."""
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/"resume.pt"
    latest=run/"latest.pt"
    sha=expand19.digest(latest)
    if not dst.exists():
        ck=base.inspect(latest,expanded=True)
        if ck["samples"]!=step or ck["args"]["run"]!=run.name:
            raise ValueError("Live checkpoint changed before archival")
        del ck
        tmp=folder/"resume.part"
        shutil.copyfile(latest,tmp)
        tmp.replace(dst)
    if expand19.digest(dst)!=sha:
        raise ValueError("Archived checkpoint differs from live checkpoint")
    audit=folder/"audit.json"
    if not audit.exists():
        ck=base.inspect(dst,expanded=True)
        if ck["samples"]!=step:
            raise ValueError("Unexpected step at checkpoint boundary")
        metrics=expand19.audit(ck,expand19.TRAJECTORY)
        metrics["checkpoint_sha256"]=sha
        metrics["optimizer_updates"]=ck["optimizer"]["param_groups"][0]["ema_steps"]-OPT
        metrics["next_stage"]=stage(metrics["optimizer_updates"])
        ev.save(audit,metrics)
    elif read(audit)["checkpoint_sha256"]!=sha:
        raise ValueError("Stale audit")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write_brief(out, progress, scores):
    lines=["# A10 Plus · 方案 A", "",
           f"已到 {progress['samples']:,} 步，目标 {progress['goal']:,} 步。",
           f"预计剩余纯训练 {progress['remaining_training_h']:.2f} 小时，"
           f"采用 {progress['eta_basis_sps']:,.0f} 步/秒。评测、重启和等待另计。",
           "", "## 逐局配对评测", "",
           "full 行的差值为当前完整模型减 1B。其余行为同一断点的完整模型减去关闭相应路径后的模型。"
           "正值有利于完整模型。方括号为按相同种子配对重采样的 95% 区间，单次训练不能代表跨训练种子的稳定性。",
           "", "| 环境步 | 评测 | 胜局 | 胜率 | 平均楼层 | 胜率差（百分点） | 楼层差 | 截断 |",
           "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in scores:
        def diff(key,ci):
            lo,hi=r[ci]
            return f"{r[key]:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        lines.append(f"|{r['samples']:,}|{r['label']}|{r['wins']}/{r['n']}|{r['win_pct']:.2f}%|"
                     f"{r['mean_floor']:.2f}|{diff('win_pp','win_pp_bootstrap95')}|"
                     f"{diff('floor_diff','floor_bootstrap95')}|{r['cuts']}|")
    lines += ["", "## 模块参与度", "",
              "逐一关闭路径后，在对应固定局面上改变首选的次数及平均总变差距离。这个指标衡量影响程度，不能用作胜率。",
              "", "| 环境步 | 新增优化器更新 | 下一阶段 | 战斗 | 目标 | 构筑 | 路线 |",
              "|---:|---:|---|---:|---:|---:|---:|"]
    for file in sorted(out.glob("*/audit.json")):
        r=read(file)
        heads="|".join(f"{r[k]['changed']}/{r[k]['states']} · {r[k]['mean_tv']:.6f}" for k in ev.HEADS)
        lines.append(f"|{r['samples']:,}|{r['optimizer_updates']}|{r['next_stage']}|{heads}|")
    tmp=out/"report.md.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(out/"report.md")


def history(run,step):
    path=run/"train.jsonl"
    if not path.exists():
        return {}
    rows=[]
    for line in path.read_text(encoding="utf8").splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        row=json.loads(line)
        if row["steps"]<=step:
            rows.append(row)
    if not rows:
        return {}
    trained=sum(r["trained_rows"] for r in rows)
    return dict(trained_rows=trained,utilization=trained/(len(rows)*base.ROWS),
                sampled_rows=len(rows)*base.ROWS,
                optimizer_updates=rows[-1]["ema_steps"]-OPT,
                last_minibatches_with_gradient={k:sum(r["expand_grad_"+k]>0 for r in rows) for k in ev.HEADS})


def report(run,out,budget,step):
    scores=[]
    for folder in sorted(out.iterdir()):
        if not folder.is_dir() or not folder.name.isdigit():
            continue
        for p in sorted(folder.glob("*-*.json")):
            r=read(p)
            scores.append({k:r[k] for k in ("samples","label","n","wins","win_pct","mean_floor","cuts",
                "comparison","win_pp","win_pp_bootstrap95","floor_diff","floor_bootstrap95","seconds")})
    if scores:
        p=out/"scores.csv"
        tmp=p.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=scores[0].keys())
            writer.writeheader()
            writer.writerows(scores)
        tmp.replace(p)
    sessions=duration_log(run)
    active=sum(r["wall_s"] for r in sessions)
    samples=sum((r["stop"]-r["start"])*base.ROWS for r in sessions)
    recent=next((r["wall_sps"] for r in reversed(sessions) if r["stop"]-r["start"]>=10),None)
    speed=recent or .8*SPS
    goal=checkpoints(budget)[-1]
    eta=max(0,goal-step)/speed/3600
    progress=history(run,step)
    result=dict(samples=step,goal=goal,session_wall_s=active,
                session_sps=round(samples/active,1) if active else None,
                eta_basis_sps=speed,remaining_training_h=round(eta,3),
                evaluation_play_s=sum(r["seconds"] for r in scores),**progress)
    ev.save(out/"progress.json",result)
    write_brief(out,result,scores)
    print(json.dumps(result),flush=True)


def run_plan(old,run,out,a):
    if not (old/"amd19.py").is_file():
        raise ValueError("Run from the existing AMD project root (or specify --old)")
    common=["--old",old,"--run",run.name]
    if not run.exists():
        child("plus19.py",*common,"prepare","--depth",1,"--plan","staged")
    if not (run/"latest.pt").is_file():
        raise ValueError("Existing directory missing latest.pt. Refusing to overwrite.")
    if shutil.disk_usage(run).free < 6*2**30:
        raise RuntimeError("Keep at least 6 GiB free for full snapshots and EMA exports")
    fetch_reference(old)
    flag=run/"DRAIN"
    marks=checkpoints(a.budget)
    with base.locked(run/"training.lock"):
        step,updates=current(run)
        if step>marks[-1]:
            raise ValueError("Budget already passed. Never rolling back.")
        if step==START:
            child("plus19.py",*common,"verify")
        if a.action=="prepare":
            report(run,out,a.budget,step)
            print("CPU checks complete. No training or GPU evaluation started.")
            return
        if a.resume_paused:
            if not flag.exists():
                raise ValueError("No DRAIN to resume")
            flag.unlink()
    if flag.exists():
        print("Paused. To resume pass --resume-paused explicitly.")
        return
    for mark in marks:
        folder=out/str(mark)
        if step>mark:
            if not (folder/"audit.json").exists():
                print("Skipped past checkpoint",mark,"(no archive, no reconstructed result)")
            continue
        if flag.exists():
            return
        if step<mark:
            before=step
            args=["train","--target-steps",str(mark)]
            if mark!=SMOKE and not a.conservative:
                args.append("--fast")
            print("Training to",mark,flush=True)
            child("plus19.py",*common,*args)
            with base.locked(run/"training.lock"):
                step,post=current(run)
            if step<=before or post<=updates:
                raise RuntimeError("No optimizer progress")
            updates=post
            report(run,out,a.budget,step)
            if flag.exists():
                print("Paused at",step)
                return
            if step!=mark:
                raise RuntimeError("Training did not finish at the expected boundary")
        with base.locked(run/"training.lock"):
            archive(run,folder,mark)
        if flag.exists():
            return
        labels=[k for k in panels(mark,a.budget) if not (folder/(k+".json")).exists()]
        if labels:
            child("plan19.py","_evaluate","--old",old,"--run",run.name,
                  "--budget",a.budget,"--step",mark)
        report(run,out,a.budget,step)
        if flag.exists():
            print("Paused during evaluation")
            return
        if any(not (folder/(k+".json")).is_file() for k in panels(mark,a.budget)):
            raise RuntimeError("Incomplete evaluation")
    print("Finished",step,out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preview","prepare","run","status","pause","_evaluate"])
    p.add_argument("--budget",type=int,choices=BUDGETS,default=50,help="Millions beyond 1B, absolute milestones")
    p.add_argument("--run",default="a10_plus1")
    p.add_argument("--old",type=Path,default=Path.cwd())
    p.add_argument("--step",type=int,help=argparse.SUPPRESS)
    p.add_argument("--conservative",action="store_true",help="Keep 128-row microbatches throughout")
    p.add_argument("--resume-paused",action="store_true")
    a=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}",a.run):
        p.error("Invalid run name")
    if a.action=="preview":
        return preview(a.budget)
    old=a.old.resolve()
    os.chdir(base.ROOT)
    run=base.ROOT/"checkpoints"/a.run
    out=base.ROOT/"results"/"planA"/a.run
    if a.action in ("status","pause"):
        if a.action=="status" and (out/"progress.json").exists():
            print(read(out/"progress.json"))
        if a.action=="status" and out.is_dir():
            try:
                with base.locked(out/"controller.lock"):
                    print("Plan controller idle")
            except SystemExit:
                print("Plan controller active (training, evaluation or checks)")
        return child("plus19.py","--run",a.run,a.action)
    if a.action=="_evaluate":
        if a.step not in checkpoints(a.budget)[2:]:
            p.error("Unexpected evaluation milestone")
        return ev.run_gpu(old,run,out/str(a.step),panels(a.step,a.budget))
    out.mkdir(parents=True,exist_ok=True)
    with base.locked(out/"controller.lock"):
        start=time.time()
        try:
            run_plan(old,run,out,a)
        finally:
            with (out/"sessions.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps(dict(start=start,stop=time.time(),budget=a.budget)),file=f)


if __name__=="__main__":
    main()
