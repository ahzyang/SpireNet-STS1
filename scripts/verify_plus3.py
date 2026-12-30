"""Verify the terminal A10 evaluation. Optional raw, bootstrap and resume checks."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks/plus3"
COUNT = 5_440_000_000
PROTOCOL = "0246c67bf67fdd82e25fd94ec5276335328ceb201e90a21a3f3558dd23278753"
N = 8192
ARMS = ("new", "old", "teacher")


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(name):
    return json.loads((BASE / name).read_bytes())


def seed(i):
    key = f"5090x4|A10|after-R12|end|{i}".encode("ascii")
    return str(720200000000000000 + 4096 * i + int(digest(key)[:16], 16) % 2048)


def verify(bootstrap=False):
    report = load("report.json")
    models = load("models.json")
    log = load("training/manifest.json")
    audit = load("training/terminal-audit.json")
    releases = load("../../config/releases.json")
    check(digest((BASE / "training/protocol.json").read_bytes()) == PROTOCOL
          == report["protocol"] == models["protocol_sha"] == audit["plan"], "Protocol mismatch")
    check(report["models"] == models["sha"] and models["samples"] ==
          dict(new=COUNT, old=1442779136, teacher=3800085888), "Wrong models")
    check(report["games"] == N * 3 and report["samples"] == audit["samples"] == COUNT, "Wrong totals")
    for name, w in load("weights.json").items():
        release = releases[str(w["samples"])]
        spec = release["assets"][name.split("-")[0]]
        check(all(w[k] == v for k, v in spec.items()) and release["step"] == w["step"]
              and release["architecture"] == w["architecture"], name)
        if w["samples"] == COUNT:
            check(w["source_sha256"] == audit["hashes"][name], name)
        for arm, samples in models["samples"].items():
            if w["samples"] == samples and name.startswith("policy"):
                check(w["source_sha256"] == models["sha"][arm], arm)
    check(releases["3800085888"]["assets"]["policy"]["sha256"] == models["sha"]["teacher"], "Teacher")
    steps = [json.loads(s) for s in (BASE / "training/train.jsonl").read_text("utf8").splitlines()]
    check([r["actor_rows"] for r in steps] == log["update_rows"] == [77824, 24576], "Real rows")
    check([r["samples"] for r in steps] == [5439975424, COUNT] and
          sum(r["trained_rows"] for r in steps) == COUNT - log["start_samples"] == 102400, "Training tail")
    check(audit["step"] == report["step"] == 69902 and COUNT - 69902 * 77824 ==
          log["sample_offset"] == audit["offset"] == -53248, "Sample offset")
    check(log["initial_ema"] + sum(r["minibatches"] for r in steps) == audit["ema_steps"] == 694733, "EMA")
    path = BASE / "paired.csv"
    check(digest(path.read_bytes()) == report["paired_csv_sha"], "CSV digest or line endings")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == N and all(r["seed"] == seed(i) and int(r["id"]) == i
                                for i, r in enumerate(rows)), "Seed order")
    check(digest("".join(r["seed"] + "\n" for r in rows).encode()) == models["seed_sha"], "Seed list")
    wins = {}
    for a in ARMS:
        wins[a] = [int(r[a + "_won"]) for r in rows]
        cuts = [int(r[a + "_cut"]) for r in rows]
        s = report["summary"][a]
        check(set(zip(wins[a], cuts)) <= {(0, 0), (0, 1), (1, 0)} and
              (sum(wins[a]), sum(cuts), N, 100 * sum(wins[a]) / N) ==
              (s["wins"], s["cuts"], s["n"], s["win_pct"]), f"Outcomes for {a}")
    check(Counter("".join(map(str, t)) for t in zip(*wins.values())) ==
          report["wins_new_old_teacher"], "Three-way counts")
    comp = report["comparisons"]
    for idx, key in enumerate(("new-old", "new-teacher", "old-teacher")):
        a, b = key.split("-")
        c = Counter(zip(wins[a], wins[b]))
        u, v = c[1, 0], c[0, 1]
        x = comp[key]
        check((u, v, c[1, 1], c[0, 0], 100 * (u - v) / N) ==
              (x["first_only"], x["second_only"], x["both_win"], x["both_lose"], x["delta_pp"]), key)
        exact = min(1, 2 * sum(math.comb(u + v, j) for j in range(min(u, v) + 1)) / 2**(u + v))
        check(math.isclose(exact, x["exact_mcnemar"], rel_tol=1e-10), key)
        if bootstrap:
            import numpy as np
            draws = np.random.default_rng(23451227 + idx).multinomial(
                N, [u / N, v / N, 1 - (u + v) / N], size=100000
            )
            ci = np.percentile(100 * (draws[:, 0] - draws[:, 1]) / N, [2.5, 97.5])
            check(np.allclose(ci, x["ci95_pp"], atol=1e-9, rtol=0), "Bootstrap " + key)
    adjusted = 0
    for i, x in enumerate(sorted((comp["new-old"], comp["new-teacher"]), key=lambda v: v["exact_mcnemar"])):
        adjusted = min(1, max(adjusted, (2 - i) * x["exact_mcnemar"]))
        check(math.isclose(adjusted, x["holm_p"], rel_tol=1e-10)
              and x["superior"] == (adjusted < .05 and x["delta_pp"] > 0), "Holm")
    history = load("training/history.json")
    with (BASE / "training/curve.csv").open(encoding="utf8", newline="") as f:
        curve = list(csv.DictReader(f))
    check(len(curve) == len(history) == 19, "Development panel size")
    for row, record in zip(curve, history):
        check(record["role"] == "dev" and int(row["archive"]) == record["archive"] and
              int(row["samples"]) == record["samples"], "Development checkpoint")
        for arm in ARMS:
            check(int(row[arm + "_wins"]) == record["summary"][arm]["wins"]
                  and record["summary"][arm]["n"] == 2048, "Development results")
    return rows


def verify_raw(path, rows):
    hashes = load("block_sha.json")
    with zipfile.ZipFile(path) as z:
        check(len(z.namelist()) == len(hashes) == 192 and set(z.namelist()) == set(hashes), "Blocks")
        for a in ARMS:
            for i in range(N // 128):
                name = f"terminal5440/a10/blocks/{i:02d}-{a}.json"
                data = z.read(name)
                check(digest(data) == hashes[name], name)
                block = json.loads(data)
                check(block["precision"] == "FP32" and block["protocol"] == PROTOCOL and
                      block["model_sha"] == load("models.json")["sha"][a] and
                      block["arm"] == a and block["block"] == i and len(block["episodes"]) == 128, name)
                for j, ep in enumerate(block["episodes"]):
                    row = rows[i * 128 + j]
                    check(str(ep["seed"]) == row["seed"] and all(str(ep[k]) == row[a + "_" + k]
                          for k in ("won", "cut", "floor", "steps", "potions", "sha")), name)
                    actions = bytes.fromhex(ep["actions"])
                    check(digest(actions) == ep["sha"] and 0 < len(actions) == ep["steps"] <= 4096
                          and max(actions) < 146 and (not ep["cut"] or len(actions) == 4096), name)


def verify_resume(folder):
    import torch
    sys.path.insert(0, str(ROOT))
    from spire1.model import Spire1

    torch.set_num_threads(2)
    weights = load("weights.json")
    states = []
    for kind in ("policy", "resume"):
        name = f"{kind}-{COUNT}.pt"
        path = folder / name
        with path.open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
        check(h.hexdigest() == weights[name]["sha256"], name)
        states.append(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    policy, ck = states
    net = Spire1("19m-plus3", False)
    net.load_state_dict(ck["model"], strict=True)
    check(sum(p.numel() for p in net.parameters()) == 19687465 and net.turn.depth == 3, "Model")
    # The final run used a single parameter group after the R12 expansion.
    opt = torch.optim.AdamW(net.parameters())
    opt.load_state_dict(ck["optimizer"])
    check(len(opt.state) == 224 and opt.param_groups[0]["ema_steps"] == 694733, "Optimizer")
    for param, state in opt.state.items():
        check(param.shape == state["exp_avg"].shape == state["exp_avg_sq"].shape, "AdamW moments")
    net.load_state_dict(policy["ema"], strict=True)
    check(all(torch.equal(v, ck["ema"][k]) for k, v in policy["ema"].items()), "EMA mismatch")
    check(ck["exact_count"] == policy["exact_count"] == load("training/manifest.json")
          and ck["samples"] == policy["samples"] == COUNT and
          {"rng", "cuda_rng", "course"} <= set(ck), "Resume metadata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Recompute paired CIs with NumPy")
    parser.add_argument("--raw", type=Path, help="Path to SpireNet-Plus3-A10-raw.zip")
    parser.add_argument("--resume", type=Path, help="Directory containing both terminal .pt files")
    args = parser.parse_args()
    table = verify(args.bootstrap)
    if args.raw:
        verify_raw(args.raw, table)
    if args.resume:
        verify_resume(args.resume)
    print("Plus3 · 5,440,000,000 samples · A10 · 8,192 seeds · 24,576 outcomes verified")
