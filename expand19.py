"""CPU migration and post-flight inspection for the public A10 1B student. Never starts training."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile

import training19 as base

URL = "https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-1b-1000038400/"
PANEL = "0669b9fdf80369f6e07825a5926f540afe1852976f804aeb9f603ad87271b0a4"
DEFAULT = Path("downloads/resume-19m-1000038400.pt")
TRAJECTORY = Path("downloads/abc-inputs-1b.zip")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(path):
    import numpy as np
    import torch
    from spire1.env import native
    from spire1.model import policy_mask

    if digest(path) != PANEL:
        raise ValueError("Expected the published abc-inputs-1b.zip")
    counts = Counter()
    x, masks = [], []
    with zipfile.ZipFile(path) as z:
        with z.open(next(n for n in z.namelist() if n.endswith(".jsonl"))) as inp:
            for line in inp:
                game = json.loads(line)
                env = native.Env()
                env.reset(game["seed"], 10, False, "ironclad")
                seen = set()
                for a in game["actions"]:
                    obs = env.observe().copy()
                    screen = int(obs[6])
                    if screen in (1,2,5,7,8,9) and screen not in seen and counts[screen]<16:
                        m = env.mask().copy()
                        if m.sum() > 1:
                            x.append(obs)
                            masks.append(m)
                            seen.add(screen)
                            counts[screen] += 1
                    if not env.step(int(a)):
                        raise ValueError("A10 replay failed")
                if len(x) == 96:
                    break
    if len(x) != 96:
        raise ValueError("Incomplete replay panel")
    x = torch.tensor(np.stack(x))
    return x, policy_mask(x, torch.tensor(np.stack(masks)))


def compare(src, dst, panel_path):
    import torch
    from spire1.model import Spire1
    from spire1.expansion_state import verify_initial, identical
    net = verify_initial(src, dst).eval()
    ref = Spire1("19m-ref").eval()
    x, m = panel(panel_path)
    with torch.inference_mode():
        for key in ("model","ema"):
            ref.load_state_dict(src[key])
            net.load_state_dict(dst[key])
            for xx,mm in zip(x.split(16),m.split(16)):
                old, new = ref(xx,mm), net(xx,mm)
                for name,t in old.items():
                    identical(t,new[name],key+"."+name)
                actor = net(xx,mm,actor_only=True)
                for name,t in actor.items():
                    identical(t,old[name],"actor."+name)
    groups = dst["optimizer"]["param_groups"]
    return dict(size=net.size,plan=groups[0]["expand_plan"],samples=dst["samples"],rounds=dst["step"],
                optimizer_steps=groups[0]["ema_steps"],old_parameters=sum(p.numel() for p in ref.parameters()),
                parameters=sum(p.numel() for p in net.parameters()),adam_states=len(dst["optimizer"]["state"]),
                inherited_tensors_per_model=len(src["model"]),new_tensors=len(groups[2]["params"]),
                cpu_equal_states_per_model=len(x),screens=dict(Counter(map(int,x[:,6]))),
                checked=["model","ema","AdamW","course","rng","cuda_rng","actor","policy","critic","aux"])


def audit(ck, path):
    """Ablate one residual output at a time on the same EMA and fixed panel."""
    import torch
    from spire1.expansion_state import validate
    net = validate(ck).eval()
    net.load_state_dict(ck["ema"])
    head = net.turn
    x,m = panel(path)
    def predict():
        return torch.cat([net(xx,mm)["logits"].softmax(-1)
                          for xx,mm in zip(x.split(16),m.split(16))])
    with torch.inference_mode():
        original = predict()
        battle = x[:,7].bool()
        route = torch.isin(x[:,6].long(),torch.tensor([1,5,6,7]))
        multi = m.sum(1)>1
        result = {"samples":ck["samples"],"panel":len(x),"size":net.size}
        for name,layer,mask in [
            ("combat",head.final[-1],battle), ("target",head.pair.score,battle),
            ("build",head.memory.build[-1],~battle & ~route),
            ("route",head.memory.route[-1],~battle & route)
        ]:
            weight = layer.weight[0].clone()
            layer.weight[0].zero_()
            if layer.bias is not None:
                bias = layer.bias[0].clone()
                layer.bias[0].zero_()
            without = predict()
            layer.weight[0].copy_(weight)
            if layer.bias is not None:
                layer.bias[0].copy_(bias)
            eligible = mask & multi
            diff = (original-without).abs().sum(1)*.5
            changed = original.argmax(1)!=without.argmax(1)
            if not torch.isfinite(diff).all() or diff[~eligible].any():
                raise ValueError("Invalid head routing: "+name)
            result[name] = dict(states=int(eligible.sum()), changed=int(changed.sum()),
                                mean_tv=float(diff[eligible].mean()))
        return result


def main():
    os.chdir(base.ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fetch","prepare","verify","inspect","audit"])
    parser.add_argument("--source",type=Path,default=DEFAULT)
    parser.add_argument("--panel",type=Path,default=TRAJECTORY)
    parser.add_argument("--depth",type=int,choices=(1,3),default=1)
    parser.add_argument("--plan",choices=["staged","joint"],default="staged")
    parser.add_argument("--run",default="a10_plus1")
    a = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", a.run):
        parser.error("Invalid run name")
    import torch
    from spire1.expansion_state import DIGEST, migrate
    torch.set_num_threads(4)
    if a.action=="fetch":
        from scripts.fetch_file import retrieve
        base.assets(fetch=True, teacher_only=True)
        for path,h,n in [(DEFAULT,DIGEST,311272245),(TRAJECTORY,PANEL,1236102)]:
            retrieve(URL+path.name,path,h,n)
            print("SHA256 OK",path)
        return
    run = base.ROOT/"checkpoints"/a.run
    latest = run/"latest.pt"
    if a.action=="audit":
        ck = base.inspect(latest,expanded=True)
        if ck["args"]["run"] != a.run:
            raise ValueError("Wrong run")
        print(json.dumps(audit(ck,a.panel),indent=2))
        return
    if a.action=="inspect":
        import amd19
        step, updates, _, size = amd19.read_state(latest,run.name,expanded=True)
        print(json.dumps(dict(size=size,rounds=step,samples=step*base.ROWS,optimizer_steps=updates)))
        return
    if digest(a.source)!=DIGEST:
        raise ValueError("Wrong 1B resume SHA-256. Do not use a policy export.")
    src = base.inspect(a.source)
    if a.action=="verify":
        dst = base.inspect(latest,expanded=True)
        if dst["args"]["run"] != a.run:
            raise ValueError("Wrong run")
        print(json.dumps(compare(src,dst,a.panel),indent=2))
        return
    if run.exists():
        raise FileExistsError("Run already exists. Inspect/resume or choose a new name.")
    base.assets(teacher_only=True)
    run.parent.mkdir(exist_ok=True)
    dst = migrate(src,a.run,"19m-plus"+str(a.depth),a.plan)
    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        stage = Path(tmp)/"verified"
        stage.mkdir()
        torch.save(dst,stage/"latest.pt")
        del dst
        dst = base.inspect(stage/"latest.pt",expanded=True)
        report = compare(src,dst,a.panel)
        report.update(source_sha256=DIGEST,initial_sha256=digest(stage/"latest.pt"))
        print(json.dumps(report,indent=2))
        (stage/"inheritance.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        torch.save({k:dst[k] for k in ("args","ema","engine","step","samples")},stage/"policy.pt")
        if run.exists():
            raise FileExistsError(run)
        stage.rename(run)
    print("Ready",latest)


if __name__=="__main__":
    main()
