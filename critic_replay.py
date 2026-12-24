"""CPU-only retrospective critic diagnostic. No policy actions, parameter updates or new seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import torch
from spire1.env import native
from spire1.train import rewards, restore
import training19 as base

FILES = {
    "a10-traces-1024.zip":"61600e6ae015c914c6594e9e8c6f9f6dc44af1f116efb1b4a709ea73bc3dfb5b",
    "policy-a-1050001408.pt":"55a04b4d4d1f69e6f3cbeeac612597ef11050067c553875ee1f174cb3e9f07f2",
}
def check(file, sha):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest()!=sha:
            raise ValueError(file)

def samples(z):
    env=native.Env()
    for batch in range(8):
        for line in z.open(f"A{batch}.jsonl"):
            ep=json.loads(line)
            if ep["truncated"]:
                continue
            env.reset(ep["seed"],10,False,"ironclad")
            obs=np.empty((len(ep["actions"])+1,1761),np.float32)
            obs[0]=env.observe()
            for j,a in enumerate(ep["actions"]):
                if not env.step(a):
                    raise ValueError("Invalid recorded move")
                obs[j+1]=env.observe()
            if not env.done or env.episode()["won"]!=ep["won"] or obs[-1,3]!=ep["floor"]:
                raise ValueError("Simulator mismatch")
            end=np.zeros(len(obs)-1,bool)
            end[-1]=True
            def returns(scale):
                r=rewards(obs[:-1],obs[1:],end,end & ep["won"],scale)
                return r[::-1].cumsum(dtype=np.float64)[::-1]
            old, new=returns(1.),returns(.25)
            rng=np.random.default_rng(ep["seed"]+913)
            for act in [1,2,3]:
                idx=np.flatnonzero(obs[:-1,4]==act)
                if len(idx):
                    i=rng.choice(idx)
                    yield obs[i].copy(),dict(seed=ep["seed"],act=act,idx=int(i),floor=int(obs[i,3]),
                        battle=int(obs[i,7]),won=int(ep["won"]),g1=old[i],g025=new[i],
                        remaining=len(obs)-1-int(i))

def stats(records):
    def col(k):
        return np.array([r[k] for r in records])
    a,t,g,h=map(col,("student","teacher","g025","g1"))
    diff=t-a
    # Expected label coverage under a uniformly random rollout boundary phase.
    coverage=np.maximum(257-col("remaining"),0)/256.
    def rmse(d):
        return float(np.mean(d*d)**.5)
    return dict(n=len(g),mean_gap=float(diff.mean()),reward_gap=float((h-g).mean()),
        win_rate=float(col("won").mean()),pwin_mean=float(col("pwin").mean()),
        expected_label_coverage=float(coverage.mean()),
        positive_reachable=int(((col("remaining")<=256)&(col("won")==1)).sum()),
        expected_positive_share=float(coverage@col("won")/coverage.sum()) if coverage.sum() else None,
        gap_rmse=rmse(diff),gap_after_subtracting_realized_scale_gap=rmse(diff-(h-g)),
        teacher_bias_vs_g1=float((t-h).mean()),teacher_bias_vs_g025=float((t-g).mean()),
        student_bias_vs_g025=float((a-g).mean()),student_rmse=rmse(a-g),
        teacher_rmse_vs_g025=rmse(t-g),teacher_rmse_vs_g1=rmse(t-h),
        pooled_scalar_opposition=float(np.mean((a-g)*(a-t)<0)),
        critic_logit_cosine_mean=float(col("cosine").mean()),
        critic_logit_opposition=float(np.mean(col("cosine")<0)),
        brier=float(np.mean((col("pwin")-col("won"))**2)))

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("release",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/value-replay"))
    args=p.parse_args()
    torch.set_num_threads(4)
    for file,sha in FILES.items():
        check(args.release/file,sha)
    check(base.ASSETS[1],base.META["files"][1]["sha256"])
    teacher,ct=restore(base.ASSETS[1])
    student,cs=restore(args.release/"policy-a-1050001408.pt")
    print("Teacher, student S49",ct["args"]["s49"],cs["args"]["s49"],flush=True)
    with zipfile.ZipFile(args.release/"a10-traces-1024.zip") as z:
        states,rows=zip(*samples(z))
    if len(set(r["seed"] for r in rows))!=1020:
        raise ValueError("Incomplete replay set")
    print("States",len(rows),flush=True)
    for start in range(0,len(rows),32):
        x=torch.from_numpy(np.stack(states[start:start+32]))
        section=rows[start:start+len(x)]
        def critic(net):
            g=net.encode(x)[0][:,0]
            prob=net.value_head(g).softmax(-1)
            return prob@net.centers,prob,net.win(g)[:,0].sigmoid()
        t,_,_=critic(teacher)
        s,prob,w=critic(student)
        # Exact derivatives w.r.t. student value logits, replacing training GAE
        # labels by the observed remaining return. No autograd/optimizer.
        target=student.value_dist(torch.tensor([r["g025"] for r in section],dtype=torch.float32))
        grad_ce=.5*(prob-target)
        grad_kd=.5*(s-t)[:,None]*prob*(student.centers-s[:,None])
        cos=torch.nn.functional.cosine_similarity(grad_ce,grad_kd)
        for i,r in enumerate(section):
            r.update(teacher=float(t[i]),student=float(s[i]),pwin=float(w[i]),cosine=float(cos[i]))
    result={str(k):stats([r for r in rows if r["act"]==k]) for k in [1,2,3]}
    result["all"]=stats(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"states.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result,indent=2))
    (args.out/"summary.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
