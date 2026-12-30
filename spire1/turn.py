"""A compact recurrent readout for legal combat moves, not recurrent game state."""
import torch
from torch import nn
import torch.nn.functional as F

PLUS = {"19m-plus1": 1, "19m-plus3": 3}
SIZES = {"19m-turn1": 1, "19m-turn3": 3, **PLUS}


class Turn(nn.Module):
    """One shared attention+MLP cell with input injection. Padding never contributes."""
    def __init__(self, d, depth, width=96, heads=4):
        super().__init__()
        if depth not in (1, 3) or width % heads:
            raise ValueError("unsupported turn head")
        self.depth, self.heads = depth, heads
        self.project = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width))
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))
        self.final = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        with torch.no_grad():
            # Bitwise identity of the policy at construction. The other two outputs learn outcomes.
            self.final[-1].weight[0].zero_()
            self.final[-1].bias[0].zero_()
        self.bypass = False

    def forward(self, scores, keep):
        anchor = self.project(scores)
        state = anchor
        b,n,d = anchor.shape
        # Fixed unroll for capture. The second and third passes add no parameters.
        for tick in range(self.depth):
            if tick:
                state = 0.75*state + 0.25*anchor
            q,k,v = self.qkv(self.norm1(state)).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
            att = F.scaled_dot_product_attention(q,k,v,attn_mask=keep[:,None,None,:])
            state = state + self.out(att.transpose(1,2).reshape(b,n,d))
            state = state + self.ff(state)
        values = self.final(state).float()
        delta = 2.0*torch.tanh(values[...,0])
        return delta, values[...,1:]


def outcome_loss(z, d, resolved_count):
    """Train only on the sampled action with an observed battle endpoint. Never label cuts."""
    idx = (z["turn_ids"] == d["action"][:,None]) & z["turn_keep"]
    pred = (z["turn_outcomes"] * idx[:,:,None]).sum(1)
    y = d["hp_y"].float().clamp(0,1)
    h = F.smooth_l1_loss(pred[:,1].sigmoid(), y, reduction="none", beta=0.1)
    s = F.binary_cross_entropy_with_logits(pred[:,0], (y>0).float(), reduction="none")
    mask = d["resolved"].float() * (d["obs"][:,7]>0).float() * idx.any(-1).float()
    return ((h+0.5*s)*mask).sum()/resolved_count


def role(name):
    if name.startswith("turn."):
        return "turn"
    if name.startswith(("blocks.6.", "blocks.7.", "score.", "src.", "tgt.", "query.", "act_kind.", "asc.",
                        "structured.act_", "value_head.", "win.", "hp.", "floor.")):
        return "top"
    return "lower"


def groups(net):
    parts = {k:[] for k in ("lower","top","turn")}
    for name,p in net.named_parameters():
        parts[role(name)].append(p)
    assert all(parts.values())
    return [dict(params=v, turn_role=k) for k,v in parts.items()]


def change_groups(state, net):
    """Retain all Adam moments, IDs and EMA counter. New parameters start with fresh moments."""
    old, = state["param_groups"]
    names = list(net.named_parameters())
    old_ids = list(old["params"])
    if old_ids != list(range(len(old_ids))) or any((role(n)=="turn")!=(i>=len(old_ids)) for i,(n,_) in enumerate(names)):
        raise ValueError("unexpected order of pre-existing parameters")
    for i,(n,p) in enumerate(names[:len(old_ids)]):
        if i in state["state"] and state["state"][i]["exp_avg"].shape != p.shape:
            raise ValueError("bad Adam moment "+n)
    out = []
    for group in ("lower","top","turn"):
        ids = [i for i,(n,p) in enumerate(names) if role(n)==group]
        out.append(dict(old,params=ids,turn_role=group,turn_start=old["ema_steps"]))
    return dict(state=state["state"],param_groups=out)


def delay(plan, role):
    """Count optimizer updates, never rollout rounds. Do not restart on resume."""
    if plan == "joint":
        return 0
    if plan == "staged":
        return {"turn": 0, "top": 100, "lower": 500}[role]
    raise ValueError("Invalid expansion plan")


def multiplier(group, step):
    elapsed = step - group["turn_start"]
    if elapsed<0:
        raise ValueError("invalid optimizer counter")
    if "expand_plan" in group:
        role = group["turn_role"]
        if elapsed < delay(group["expand_plan"], role):
            return 0.0
        return {"lower": 0.25, "top": 1.0, "turn": 3.0 if elapsed < 500 else 1.5}[role]
    if group["turn_role"]=="turn":
        return 5.0 if elapsed<500 else 3.0
    if group["turn_role"]=="lower":
        return 0.0 if elapsed<100 else 1.0
    return 1.0
