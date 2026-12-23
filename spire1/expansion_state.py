"""Strict CPU migration and resume checks for the published A10 1B checkpoint."""
import torch
from . import turn
from .model import Spire1

START = 1_000_038_400
UPDATES = 125_315
DIGEST = "f7ae13f56c0824705580963e4d36999c6237fe92654dc3f5fa91c486d2378349"
ROLES = ("lower", "top", "turn")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def identical(x, y, name):
    if isinstance(x, torch.Tensor):
        require(x.dtype == y.dtype and torch.equal(x, y), name)
    elif isinstance(x, (list, tuple, dict)):
        require(type(x) is type(y) and len(x) == len(y), name)
        for key in (x if isinstance(x, dict) else range(len(x))):
            identical(x[key], y[key], f"{name}.{key}")
    else:
        require(x == y, name)


def migrate(ck, run, size, plan):
    require(size in turn.PLUS and plan in ("staged", "joint"), "Invalid expansion")
    require(ck["samples"] == START and ck["step"] == 12850 and ck["kick_release"] is None,
            "Use the published 1B resume file")
    old = ck["optimizer"]
    require(old["param_groups"][0]["ema_steps"] == UPDATES and len(old["state"]) == 189,
            "Not the 1B optimizer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(432)
        net = Spire1(size)
    result = dict(ck, args=dict(ck["args"], run=run, size=size))
    for label in ("model", "ema"):
        trunk = ck[label]
        require(tuple(trunk) == tuple(k for k in net.state_dict() if not k.startswith("turn.")),
                "Unexpected source model layout")
        result[label] = {**trunk, **{"turn."+k: v.clone() for k,v in net.turn.state_dict().items()}}
    result["optimizer"] = turn.change_groups(old, net)
    for group in result["optimizer"]["param_groups"]:
        group["expand_plan"] = plan
    validate(result)
    return result


def validate(ck):
    """Validate by named parameters. PyTorch renumbers state IDs on the first save."""
    a = ck["args"]
    require(a["size"] in turn.PLUS and not a["text"] and a["s49_solo"] and a["focus10"]
            and a["amd_solo"] and a["s49"] and a["phase"] == 1 and a["campaign"]
            and not a["a20_mix"] and a["seed"] == 432 and a["hero"] == "ironclad",
            "Invalid Plus configuration")
    with torch.random.fork_rng(devices=[]):
        net = Spire1(a["size"])
    expected_state = net.state_dict()
    for label in ("model","ema"):
        net.load_state_dict(ck[label], strict=True)
        for k,t in ck[label].items():
            require(t.dtype == expected_state[k].dtype and torch.isfinite(t).all(), f"Bad {label}.{k}")
    opt = ck["optimizer"]
    gs = opt["param_groups"]
    require(tuple(g["turn_role"] for g in gs) == ROLES, "Unexpected optimizer groups")
    steps = gs[0]["ema_steps"]
    elapsed = steps - UPDATES
    plan = gs[0]["expand_plan"]
    rounds = ck["step"] - 12850
    require(0 <= rounds <= elapsed <= 10 * rounds and ck["samples"] == ck["step"] * 77824,
            "Expansion counters are inconsistent")
    require(0.25 <= gs[0]["rollout_lr_cap"] <= 1, "Invalid KL cap")
    names = list(net.named_parameters())
    flattened = [i for g in gs for i in g["params"]]
    require(sorted(flattened) == list(range(len(names))), "Missing or duplicate tensor IDs")
    required = set()
    for g in gs:
        role = g["turn_role"]
        require(g["expand_plan"] == plan and g["turn_start"] == UPDATES, "Changed schedule")
        expected = [(i,k,p) for i,(k,p) in enumerate(names) if turn.role(k) == role]
        require(len(expected) == len(g["params"]), "Bad group length")
        if flattened != list(range(len(names))):
            require([i for i,_,_ in expected] == g["params"], "Unexpected original tensor IDs")
        count = (0 if role == "turn" else UPDATES) + max(0, elapsed - turn.delay(plan, role))
        for idx,(_,name,p) in zip(g["params"],expected,strict=True):
            if count == 0:
                continue
            required.add(idx)
            state = opt["state"][idx]
            require(state["step"].item() == count, "Bad step: " + name)
            for key in ("exp_avg", "exp_avg_sq"):
                t = state[key]
                require(t.shape == p.shape and t.dtype == p.dtype and torch.isfinite(t).all(),
                        "Bad AdamW tensor: " + name)
    require(set(opt["state"]) == required, "Unexpected AdamW state")
    return net


def verify_initial(src, dst):
    net = validate(dst)
    for k in src:
        if k not in ("model", "ema", "args", "optimizer"):
            identical(src[k], dst[k], k)
    identical(dict(src["args"], run=dst["args"]["run"], size=net.size), dst["args"], "args")
    for label in ("model", "ema"):
        for k,v in src[label].items():
            identical(v, dst[label][k], label+"."+k)
    for k in net.turn.state_dict():
        identical(dst["model"]["turn."+k], dst["ema"]["turn."+k], k)
    # Check the actual optimizer loader, not just the serialized dictionary.
    adam = torch.optim.AdamW(turn.groups(net))
    adam.load_state_dict(dst["optimizer"])
    for i,(name,p) in enumerate(net.named_parameters()):
        if name.startswith("turn."):
            require(p not in adam.state, "New state must start empty")
        else:
            identical(src["optimizer"]["state"][i], adam.state[p], name)
    for g in dst["optimizer"]["param_groups"]:
        for k,v in src["optimizer"]["param_groups"][0].items():
            if k != "params":
                identical(v,g[k],k)
    return net
