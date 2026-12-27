"""Recount archived panels only. No model or game. Optional --bank checks the historical CF19-R2 mechanism sample files."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import comb, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent

def need(test, msg):
    if not test:
        raise ValueError(msg)

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def check_counts(joint, order, comparisons, expected):
    need(sum(joint.values()) == expected, "panel length")
    for key, row in comparisons.items():
        i, j = map(order.index, key.split("-"))
        left, right, both, neither = (sum(n for bits,n in joint.items() if bits[i]+bits[j] == z)
                                      for z in ("10","01","11","00"))
        paired = left+right
        p = min(1., 2*sum(comb(paired,k) for k in range(min(left,right)+1))/(1<<paired))
        for field, value in dict(n=expected, left=left, right=right, both=both, neither=neither,
                                net=left-right, pp=100*(left-right)/expected, p=p).items():
            need(isclose(row[field], value, rel_tol=1e-10, abs_tol=1e-15), (key,field))
        print(key, "exclusive wins", left, right, "delta pp", round(row["pp"],4), "exact p", format(p,".5g"))

def verify_panels(e, root):
    a, c = e["a12"], e["cf19_r2"]
    ca, cc = Counter(a["joint"]), Counter(c["cf_joint"])
    if root:
        src = root/"benchmarks"
        with (src/"a1-swap/results/paired.csv").open(encoding="utf-8-sig",newline="") as f:
            ary = list(csv.DictReader(f))
        need(len(set(r["seed"] for r in ary))==len(ary)==8192, "A1.2 pairing")
        need(Counter("".join(r[k+"_won"] for k in a["joint_order"]) for r in ary)==ca, "A1.2 raw counts")
        panel = {}
        for k,step in [("base",1112338432),("pair",1112338432),("start",1082298368),("T",3800085888)]:
            rows = load(src/f"cf19-r2/validation-{k}-{step}.json")["rows"]
            need([r["seed"] for r in rows]==list(range(91720000,91722048)), "CF19-R2 pairing")
            panel[k] = [str(r["won"]) for r in rows]
        need(Counter("".join(row) for row in zip(*(panel[k] for k in c["cf_joint_order"]),strict=True))==cc, "CF19-R2 counts")
        print("Raw panels matched")
    else:
        print("Aggregates only. Supply --repo for original panels.")
    check_counts(ca, a["joint_order"], a["a1"], 8192)
    check_counts(cc, c["cf_joint_order"], c["cf"], 2048)
    need(sum(n for key,n in ca.items() if key[:3]=="110")==345,"both win but TS loses")

def verify_bank(e, root, bank):
    import numpy as np
    folder=root/"benchmarks/cf19-r2"
    h=load(folder/"bank.json")["hashes"]
    for split in ("train","hold"):
        p=bank/(split+".npy")
        need(hashlib.sha256(p.read_bytes()).hexdigest()==h[split],"bank SHA256")
        x=np.load(p, allow_pickle=False)
        if split=="hold":
            b,t=[load(folder/f"hold_{k}_386.json")["margins"] for k in ("base","pair")]
            need(len(b)==len(t)==len(x),"margin length")
        group=defaultdict(Counter)
        good=[]
        for i,r in enumerate(x):
            if not r["teacher"] or r["weight"]!=1:
                continue
            s,teacher=(int(r["win"]),int(r["lose"])) if r["top"] else (int(r["lose"]),int(r["win"]))
            if any(75<=z<=79 for z in (s,teacher)):
                continue
            su,tu=(50<=z<=74 for z in (s,teacher))
            if su==tu:
                continue
            k="P_Tuse" if tu else "P_Suse"
            group[k][int(r["seed"]), "S" if r["top"] else "T"]+=1
            if split=="hold" and tu and not r["top"]:
                good.append(i)
        for k in ("P_Tuse","P_Suse"):
            bag=group[k]
            seeds={s for s,_ in bag}
            pair=e["potions"][f"{split}/strong/{k}"]
            need(len(seeds)==pair["seeds"] and all(sum(bag[s,arm] for s in seeds)==pair[arm] for arm in "ST"),k)
            print(split, k, "T/S", pair["T"],pair["S"],"parents",len(seeds))
        if split=="hold":
            rank=e["rank_teacher_use"]
            need(len(good)==rank["n"] and sum(b[i]>0 for i in good)==rank["base"] and
                 sum(t[i]>0 for i in good)==rank["pair"],"held-out rankings")
            print("Teacher-only potion wins, rank base/pair",rank["base"],rank["pair"],"of",len(good))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--bank",type=Path)
    opt=ap.parse_args()
    evidence=load(HERE/"evidence.json")
    verify_panels(evidence,opt.repo)
    if opt.bank:
        need(opt.repo,"--bank requires --repo")
        verify_bank(evidence,opt.repo,opt.bank)
    else:
        print("Potion cases not checked. Supply --repo and --bank.")
