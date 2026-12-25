"""CF19. Only public OBS3 and mask reach the actor. No PPO buffer writes."""
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results/cf19"
RUNS = {"vlab_cf_base": "base", "vlab_cf_pair": "pair"}
START_UPDATE = 13907
FIRST = 94_262_048
COUNT = 4096
HOLD = 820
SPLITS = ("train", "hold")
CAP = dict(train=8192, hold=2048)
DT = np.dtype([("obs","<f4",1761),("mask","u1",146),("seed","<i8"),("tick","<i4"),
               ("win","<i4"),("lose","<i4"),("weight","<f4"),("top","u1"),
               ("teacher","u1"),("uniform","u1"),("steps","<i4",2)])


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def splits():
    seeds = sorted(range(FIRST,FIRST+COUNT), key=lambda s: hashlib.sha256(f"cf19/{s}".encode()).digest())
    return {s:("hold" if i<HOLD else "train") for i,s in enumerate(seeds)}


def identity(obs,a):
    # Same visible card, same target. Other decisions keep their native id.
    if a<50:
        return (obs[1253+6*(a//5):1259+6*(a//5)].tobytes(), a%5)
    return (a,)


def standard(x):
    return (x[4] in (2,3) and x[5]==10 and x[6]==9 and x[7]==1 and x[905]==1
            and x[8] in (4,5,7))


def scene(x):
    return f"a{int(x[4])}_" + {4:"elite",5:"monster",7:"boss"}[int(x[8])]


def validate(rows,split):
    import torch
    from .model import policy_mask
    if rows.dtype!=DT or rows.ndim!=1 or len(rows)>CAP[split]:
        raise ValueError("Wrong bank shape or dtype")
    mapping = splits()
    seen, per_seed, per_room = set(),Counter(),Counter()
    for i in range(0,len(rows),128):
        b = rows[i:i+128]
        obs = torch.tensor(b["obs"].copy())
        mask = torch.tensor(b["mask"].copy())
        legal = policy_mask(obs,mask).numpy()
        for r,m in zip(b,legal,strict=True):
            x,s,a,h = r["obs"],int(r["seed"]),int(r["win"]),int(r["lose"])
            room = (s,int(x[3]))
            per_room[room] += 1
            per_seed[s] += 1
            token = (x.tobytes(),m.tobytes(),min(a,h),max(a,h))
            if not (mapping.get(s)==split and standard(x) and np.isfinite(x).all()
                    and (r["mask"]<=1).all() and 0<=a<146 and 0<=h<146 and m[a] and m[h]
                    and identity(x,a)!=identity(x,h) and r["weight"] in (.25,1.)
                    and 0<=r["tick"]<4096 and (r["steps"]>=1).all() and (r["steps"]<=128).all()
                    and r["tick"]+max(r["steps"])<=4096 and per_room[room]<=3 and per_seed[s]<=16
                    and max(r["top"],r["teacher"],r["uniform"])<=1 and token not in seen):
                raise ValueError("Invalid, duplicate or contaminated pair")
            seen.add(token)
    return dict(n=len(rows), seeds=len(per_seed), strong=int((rows["weight"]==1).sum()),
                top_wins=int(rows["top"].sum()), teacher_alt=int(rows["teacher"].sum()),
                uniform=int(rows["uniform"].sum()), scenes=dict(Counter(scene(x) for x in rows["obs"])))


def feasible(counts):
    for name,k in (("train",4),("hold",1)):
        r = counts[name]
        if r["n"]<512*k or r["seeds"]<64*k or r["strong"]<64*k:
            return False
    return 0<counts["hold"]["top_wins"]<counts["hold"]["n"]


def binding(arm, manifest=None):
    return dict(arm=arm, alpha=.005 if arm=="pair" else 0., ramp=32, margin=.2,
                epoch_cap=8, batch=8, interval=2, sampler_seed=190432, bank=manifest,
                seeds=hashlib.sha256(json.dumps(splits(),sort_keys=True).encode()).hexdigest())


def verify_state(ck,arm,bank=None):
    n = ck["step"]-START_UPDATE
    cf = ck["cf19"]
    cursor = cf["cursor"]
    if (arm not in RUNS.values() or n<0 or n>386 or cf["round"]!=n or cf["settings"]!=binding(arm,bank if n else None)
            or type(cursor)!=int or cursor%8 or not 0<=cursor<=n*(40 if arm=="pair" else 0)
            or (n and not bank)):
        raise ValueError("CF checkpoint or bank binding mismatch")


def open_bank(split,digest,root=OUT):
    p = root/"bank.json"
    if sha(p)!=digest:
        raise ValueError("Changed manifest")
    meta = json.loads(p.read_bytes())
    file = root/(split+".npy")
    if not meta["passed"] or sha(file)!=meta["hashes"][split]:
        raise ValueError("Rejected or changed bank")
    rows = np.load(file,mmap_mode="r",allow_pickle=False)
    if validate(rows,split)!=meta["counts"][split] or not feasible(meta["counts"]):
        raise ValueError("Bank count mismatch")
    return rows


def stream(size):
    # Reproducible RNG state is (seed, permutation number, offset). No global RNG.
    return np.concatenate([np.random.default_rng([190432,i]).permutation(size) for i in range(8)])


def objective(logits,win,lose,w):
    import torch.nn.functional as F
    z = logits.float()
    diff = z.gather(1,win[:,None])[:,0]-z.gather(1,lose[:,None])[:,0]
    return (w.float()*F.softplus(.2-diff)).mean(),diff


def forward(net,b,device):
    import torch
    def t(key):
        return torch.as_tensor(b[key].copy(),device=device)
    z = net(t("obs"),t("mask").bool(),actor_only=True)["logits"]
    return objective(z,t("win").long(),t("lose").long(),t("weight"))


class Rank:
    def __init__(self,arm,ck,bank):
        verify_state(ck,arm,bank)
        self.settings = binding(arm,bank)
        self.cursor = ck["cf19"]["cursor"]
        self.round = ck["cf19"]["round"]
        if arm=="pair":
            self.rows = open_bank("train",bank)
            self.order = stream(len(self.rows))
            if self.cursor>len(self.order):
                raise ValueError("Exposure overflow")

    def state(self):
        return dict(settings=self.settings,round=self.round,cursor=self.cursor)

    def begin(self):
        self.round += 1
        self.alpha = self.settings["alpha"]*min(1,self.round/32)
        self.events = []

    def add(self,w,j):
        if not self.alpha or j%2 or self.cursor+8>len(self.order):
            return None
        import torch
        ids = self.order[self.cursor:self.cursor+8]
        b = self.rows[ids]
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False,
                            enabled=w.grad.is_cuda):
            loss,diff = forward(w.net,b,w.device)
        weighted = loss*self.alpha
        if not torch.isfinite(weighted) or not torch.isfinite(diff).all():
            raise FloatingPointError("Invalid CF loss")
        # Exact absolute derivative w.r.t. each preferred logit, after alpha.
        margins = diff.detach().cpu().numpy()
        sensitivity = self.alpha*b["weight"]*torch.sigmoid(.2-torch.from_numpy(margins)).numpy()/8
        scenes = {}
        for i,x in enumerate(b["obs"]):
            name = scene(x)+("_strong" if b["weight"][i]==1 else "_weak")
            v = scenes.setdefault(name,[0,0.,0.])
            v[0] += 1
            v[1] += float(margins[i])
            v[2] += float(sensitivity[i])
        record = dict(batch=j,loss=float(loss.detach()),strong=int((b["weight"]==1).sum()),
                      top=int(b["top"].sum()),margin=float(margins.mean()),scenes=scenes)
        probe = None
        if j==2 and (self.round in (1,2,5) or self.round%8==0):
            # VJP on the identical pre-step forward, never overwrite .grad for diagnostics.
            params = list(w.net.parameters())
            g = torch.autograd.grad(weighted,params,allow_unused=True,retain_graph=True)
            norms = {id(p):q.detach().float().norm() for p,q in zip(params,g) if q is not None}
            norm = torch.stack(list(norms.values())).norm()
            old = w.grad.norm()
            head = w.net.score.weight
            last = torch.stack([norms[id(p)] for p in w.net.blocks[-1].parameters() if id(p) in norms]).norm()
            record["probe"] = dict(ratio=float(norm/old.clamp_min(1e-12)), main=float(old),
                                   head=float(norms[id(head)]), last=float(last), extra=float(norm))
            if not all(math.isfinite(x) for x in record["probe"].values()):
                raise FloatingPointError("Non-finite CF gradient")
            probe = (head.detach().clone(),record["probe"])
            del g
        weighted.backward()
        self.events.append(record)
        self.cursor += 8
        return probe

    def detail(self):
        return dict(round=self.round,alpha=self.alpha,events=self.events,cursor=self.cursor,
                    bank=self.settings["bank"],arm=self.settings["arm"])
