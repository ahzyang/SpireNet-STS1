"""Offline review of the public A2 archive and historical panels. No model imports."""
from pathlib import Path
import csv, hashlib, re, sys, json
sys.dont_write_bytecode = True
from verify_history import load, need, verify_panels

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def verify():
    listed = (HERE/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    paths = set()
    for line in listed:
        h, name = line.split("  ", 1)
        path = (HERE/name).resolve()
        need(path.is_relative_to(HERE) and name not in paths and digest(path)==h, name)
        paths.add(name)
    for name in ("README.md","REVIEW.md","data/audit.json","data/report.json","data/budget.json",
                 "source/runner.py","verify_public.py","evidence.json"):
        need(name in paths, name)
    source_map = load(DATA/"source_map.json")
    for name, rec in source_map.items():
        f = HERE/"source"/name
        need("source/"+name in paths and rec["public_sha256"]==digest(f),name)
        need(rec["adapted"] == (rec["original_sha256"]!=rec["public_sha256"]),name)
        compile(f.read_bytes(),name,"exec")
    for name, n in (("tests.txt",34),("analysis_tests.txt",3),("regression.txt",5)):
        s = (DATA/name).read_text("utf-8")
        need(f"Ran {n} tests" in s and s.strip().endswith("OK"),name)
    a = load(DATA/"audit.json")
    b = load(DATA/"budget.json")
    r = load(DATA/"report.json")
    e = load(HERE/"evidence.json")
    st = e["a2"]
    need(b == r["budget"] and b["status"]==a["status"]==r["status"]==st["status"]=="insufficient_time","status")
    need(b["progress"]["count"] == a["blocks"] == a["episodes"] == st["episodes"] == 0, "no new data")
    need(a["training"]==b["training_steps"]==st["training_steps"]==0 and not a["completed"],"training")
    need(b["deadline"]-b["start"]["wall"]==28800 and abs(b["elapsed"]-26400)<5,"clock")
    need(not r["counts"] and len(r["pending"])==6 and r["rule"] is None and r["plan"] is None, "result gaps")
    need(st["registration_sha256"]==a["registration"]==b["seal"]==r["hashes"]["registration"],"original registration reference")
    need(st["budget_sha256"]==a["budget"]==r["hashes"]["budget"],"original budget reference")
    for i, entry in enumerate(b["manual"],1):
        prev=load(DATA/f"preflight-{i}.json")
        need(prev["start"]==b["start"] and prev["deadline"]==b["deadline"] and prev["status"]=="error", "earlier attempt")
        need(prev["progress"]==b["progress"],"unexpected completed blocks")
    with (DATA/"readiness_by_minute.csv").open("r",encoding="utf-8",newline="") as f:
        readiness = list(csv.DictReader(f))
    for key, raw in (("n","n"),("both_ok","passed"),("commit_low","commit_low"),("ram_low","ram_low")):
        need(sum(int(t[key]) for t in readiness)==sum(x[raw] for x in a["readiness"]),key)
    historical=load(HERE/"retrospective.json")
    for group in ("a12","cf19_r2"):
        for label, value in e[group].items():
            need(historical[label]==value,label)
    for name, value in e["potions"].items():
        need(load(HERE/"historical_scenes.json")["results"][name]==value,name)
    need(e["rank_teacher_use"]==load(HERE/"retained.json")["table"]["strong/T/alt/P_Tuse"],"ranking")
    print(f"Verified {len(paths)} public files incl. {len(source_map)} study scripts. A2: insufficient_time, 0 games, 0 training.")
    verify_panels(e, HERE.parents[1])
    print("Historical panel counts and exact paired tests matched. Use verify_history.py --repo ... --bank ... for potion data.")

if __name__=="__main__":
    verify()
