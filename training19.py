"""Portable Ironclad 19M A10 handoff. Only 'train' may access an NVIDIA device."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "config/s49.json").read_bytes())
ASSETS = [Path("downloads") / f["name"] for f in META["files"]]
BASE = "https://github.com/ahzyang/SpireNet-STS1/releases/download/" + META["tag"] + "/"
ROWS = 304 * 256


def assets(fetch=False, *, teacher_only=False):
    from scripts.fetch_file import retrieve
    for f, dest in zip(META["files"], ASSETS):
        if teacher_only and dest != ASSETS[1]:
            continue
        if not fetch and not dest.is_file():
            raise SystemExit("Missing " + str(dest) + ". Run python training19.py fetch")
        retrieve(BASE + f["name"], dest, f["sha256"], f["size"])
        print("SHA256 OK", dest, flush=True)


def inspect(path, original=False, *, expanded=False):
    import torch
    from spire1.env import ENGINE
    ck = torch.load(path, map_location="cpu", weights_only=True)
    a = ck["args"]
    group = ck["optimizer"]["param_groups"][0]
    from spire1.turn import PLUS
    sizes = PLUS if expanded and not original else ("19m-ref",)
    if not (ck["engine"] == ENGINE == META["engine"] and a["size"] in sizes
            and a["s49"] and a["phase"] == 1 and a["teacher_sha256"] == META["files"][1]["sha256"]
            and ck["samples"] == ck["step"] * ROWS >= META["samples"]
            and ck["course"]["focus"] and not ck["course"].get("high")
            and ck["optimizer"]["state"] and "rng" in ck and "cuda_rng" in ck
            and group["ema_steps"] >= META["ema_steps"]):
        raise ValueError("Unexpected checkpoint, course or teacher")
    if original and (ck["samples"], group["ema_steps"]) != (META["samples"], META["ema_steps"]):
        raise ValueError("Snapshot counters differ from release")
    print("resume", path, "samples", ck["samples"], "optimizer updates", group["ema_steps"], flush=True)
    return ck


def check():
    """Small CPU FP32 training step on a temporary copy. Never saves into the training run."""
    import torch
    from spire1 import s36
    from spire1.train import Actor, Course, Spire1, restore
    import spire1.s49_async  # also check production imports
    torch.set_num_threads(2)
    torch.manual_seed(432)
    c = inspect(ASSETS[0], True)
    a = argparse.Namespace(**c["args"])
    a.device, a.envs, a.horizon, a.micro, a.batch = "cpu", 4, 8, 8, 32
    a.bf16 = a.fast_rollout = a.bucket_step = a.profile_rollout = False
    student = Spire1(a.size)
    student.load_state_dict(c["model"])
    ema = Spire1(a.size).requires_grad_(False)
    ema.load_state_dict(c["ema"])
    teacher, tc = restore(ASSETS[1])
    teacher.requires_grad_(False)
    if tc["samples"] != 3800085888 or tc["args"]["size"] != "4m-ref":
        raise ValueError("Wrong teacher")
    opt = torch.optim.AdamW(student.parameters(), fused=False)
    c["optimizer"]["param_groups"][0].update(fused=False, capturable=False)
    opt.load_state_dict(c["optimizer"])
    obs, _, _ = Actor(a, c["step"], Course(c["course"])).collect(student, c["step"])
    before = [p.detach().clone() for p in student.parameters()]
    result = s36.learn(student, ema, opt, obs, a, c["step"], teacher, 1.0)
    if (not all(math.isfinite(v) for v in result.values()) or result["kick_v_mse"] <= 0
            or not any(not torch.equal(x, y) for x, y in zip(before, student.parameters()))
            or opt.param_groups[0]["ema_steps"] != META["ema_steps"] + 1):
        raise RuntimeError("CPU step did not update the student correctly")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "check.pt"
        torch.save(dict(model=student.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict()), out)
        test = torch.load(out, map_location="cpu", weights_only=True)
        student.load_state_dict(test["model"])
        ema.load_state_dict(test["ema"])
        opt.load_state_dict(test["optimizer"])
    print("CPU smoke passed (32 transitions, 1 temporary AdamW update)", result)


def recipe(run, resume, micro, updates):
    return [
        "--run", run, "--resume", str(resume), "--teacher", str(ASSETS[1]),
        "--s49", "--campaign", "--focus10", "--size", "19m-ref", "--phase", "1",
        "--seed", "432", "--fade", "1200", "--lr", "2.25e-5", "--ema", "0.9985",
        "--envs", "304", "--horizon", "256", "--epochs", "1", "--batch", "8192",
        "--micro", str(micro), "--threads", "4", "--save_every", "1",
        "--device", "cuda", "--gpu-mib", "4096", "--learner-mib", "4096",
        "--actor-gpu", "0", "--shard-percent", "0", "--s49-pair", "--s49-solo",
        "--graphs", "--async", "--bf16", "--graph-step", "--async-pair", "--bucket-step",
        "--bf16-residual", "--fast-rollout", "--packed-save", "--wide-learner",
        "--extended-actor", "--profile-rollout", "--lag-stats", "--lean-snapshot",
        "--acting-weights", "online", "--publish-after", "2", "--kick-pi", "1.5",
        "--kick-v", "0.5", "--kl-feedback",
        *(["--continuous"] if updates is None else ["--updates", str(updates)]),
    ]


def gpu_info(gpu):
    data = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-gpu=index,uuid,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10)
    idx, uuid, free, temp = map(str.strip, data.strip().split(","))
    if int(idx) != gpu or not uuid.startswith("GPU-"):
        raise RuntimeError("Unexpected physical device")
    return uuid, int(free), int(temp)


def locked(path):
    # Kernel locks release automatically on exit, including process crashes.
    f = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit("Run already active: " + str(path))
    return f


def train(args, run):
    latest = run / "latest.pt"
    if not latest.exists() and any(run.glob("*.pt")):
        raise SystemExit("Missing latest.pt in a used run. Choose a fresh run name.")
    if not latest.exists() and (run / "train.jsonl").exists():
        raise SystemExit("Training log already exists without its checkpoint")
    source = latest if latest.exists() else ASSETS[0]
    c = inspect(source, source == ASSETS[0])
    if source == latest and (c["args"]["run"] != args.run or not c["args"].get("s49_solo")):
        raise ValueError("Use a dedicated local 19M run directory")
    del c
    drain = run / "DRAIN"
    if drain.exists():
        if not args.resume_paused:
            raise SystemExit("Paused. Use --resume-paused to continue.")
        drain.unlink()
    cmd = [sys.executable, "-u", "-m", "spire1.train", *recipe(args.run, source, args.micro, args.updates)]
    print("Training on physical GPU", args.gpu, flush=True)
    proc = subprocess.Popen(cmd)
    try:
        while proc.poll() is None:
            time.sleep(2)
            if proc.poll() is not None:
                break
            uuid, free, temp = gpu_info(args.gpu)
            if uuid != os.environ["CUDA_VISIBLE_DEVICES"] or free < 850 or temp >= 84:
                raise RuntimeError("Thermal or VRAM guard stopped training. Resume from latest.pt.")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    if proc.returncode:
        raise SystemExit(proc.returncode)
    inspect(latest)


def eligible(history):
    recent = history[-3:]
    return (len(recent) == 3 and all(x["cuts"] <= 512 * 0.01 for x in recent)
            and 100 * sum(x["wins"] for x in recent) >= 3 * (442 * 100 - 512))


def evaluate(run, workers, once):
    os.environ["S49_EVAL_WORKERS"] = str(workers)
    from scripts.course_eval import evaluate as panel
    if os.name == "posix":
        os.nice(15)
    while True:
        regular = sorted(run.glob("panel-*.pt"))
        history = []
        todo = None
        for p in regular:
            report = p.with_suffix(".json")
            if not report.exists():
                todo = p
                break
            score = json.loads(report.read_bytes())
            if score["n"] != 512 or score["seed"] != 62000000 or score["run"] != run.name:
                raise ValueError("Mismatched panel")
            history.append(score["dev"]["10"])
            if eligible(history) and not (run / "KICK_RELEASE").exists():
                (run / "KICK_RELEASE").touch()
                print("Teacher fade requested", p, flush=True)
        due = next((p for p in sorted(run.glob("milestone-*.pt")) if not p.with_suffix(".json").exists()), None)
        if due or todo:
            panel(due or todo)
        elif once:
            return
        else:
            time.sleep(15)


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fetch", "check", "train", "pause", "watch"])
    p.add_argument("--gpu", type=int, help="Physical index on the teammate's machine")
    p.add_argument("--run", default="ironclad19")
    p.add_argument("--micro", type=int, choices=[64, 96, 128], default=128)
    p.add_argument("--updates", type=int, help="Additional updates. Omit for continuous training.")
    p.add_argument("--resume-paused", action="store_true")
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    p.add_argument("--once", action="store_true", help="Exit watch when no more snapshots are queued")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", a.run):
        p.error("Invalid run name")
    run = Path("checkpoints") / a.run
    if a.action == "pause":
        if not run.is_dir():
            p.error("Unknown run")
        (run / "DRAIN").touch()
        print("Safe pause requested", run)
        return
    if a.action == "train":
        if a.gpu is None or a.gpu < 0 or (a.updates is not None and a.updates < 1):
            p.error("Choose --gpu INDEX and a positive optional update count")
        uuid, free, temp = gpu_info(a.gpu)
        allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
        if allowed is not None and not {uuid, str(a.gpu)}.intersection(allowed.split(",")):
            p.error("Selected GPU is outside CUDA_VISIBLE_DEVICES")
        if free < 5746 or temp >= 78:
            p.error("Insufficient startup headroom or high temperature")
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid, SPIRE_PUBLIC_GPUS=str(a.gpu),
                          CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_WAIT_POLICY="PASSIVE")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.action == "watch":
        run.mkdir(parents=True, exist_ok=True)
        with locked(run / "eval.lock"):
            evaluate(run, a.workers, a.once)
        return
    assets(a.action == "fetch")
    if a.action == "check":
        check()
    elif a.action == "train":
        run.mkdir(parents=True, exist_ok=True)
        with locked(run / "training.lock"):
            train(a, run)


if __name__ == "__main__":
    main()
