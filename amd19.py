"""Single RX 9070 XT trainer. No training unless a duration is explicitly supplied."""

import argparse
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
import traceback
from contextlib import closing

import training19 as base
from spire1.amd_windows import ADL, ram

TRIALS = ("fine_buckets", "amd_attention", "amd_fusion", "teacher_cache", "bf16_cache")


def read_state(source, name, *, expanded=False):
    import torch

    from spire1.course import Course

    torch.set_num_threads(2)
    ck = base.inspect(source, source == base.ASSETS[0], expanded=expanded)
    if source != base.ASSETS[0] and (
        ck["args"]["run"] != name or not ck["args"]["s49_solo"]
    ):
        raise ValueError("Run mismatch")
    if Course(ck["course"]).weights() != {10: 1.0}:
        raise ValueError("Expected A10 only")
    if expanded:
        from spire1.expansion_state import validate
        validate(ck)
        return (ck["step"], ck["optimizer"]["param_groups"][0]["ema_steps"],
                ck["args"].get("bf16_bootstrap", False), ck["args"]["size"])
    (group,) = ck["optimizer"]["param_groups"]
    n = group["ema_steps"]
    states = ck["optimizer"]["state"]
    if set(states) != set(group["params"]) or len(states) != 189:
        raise ValueError("Incomplete optimizer state")
    if not 0.25 <= group["rollout_lr_cap"] <= 1:
        raise ValueError("Invalid KL cap")
    for state in states.values():
        if state["step"].item() != n or any(
            not torch.isfinite(state[k]).all() for k in ("exp_avg", "exp_avg_sq")
        ):
            raise ValueError("Invalid AdamW state")
    for key in ("model", "ema"):
        if not all(torch.isfinite(p).all() for p in ck[key].values()):
            raise ValueError("Non-finite " + key)
    return ck["step"], n, ck["args"].get("bf16_bootstrap", False)


def reconcile(run, step, opt):
    # JSONL is flushed before the async writer commits latest.pt.
    # Keep uncommitted tail bytes for debugging instead of counting them twice.
    path = run / "train.jsonl"
    if not path.exists():
        return
    with path.open("rb") as f:
        end = 0
        previous = None
        while line := f.readline():
            try:
                r = json.loads(line)
            except (ValueError, UnicodeError):
                if f.read(1):
                    raise ValueError("Broken history before end of log")
                break
            if r["update"] > step:
                break
            if r["steps"] != r["update"] * base.ROWS or (
                previous
                and (
                    r["update"] != previous["update"] + 1
                    or r["pre_step"] != previous["ema_steps"]
                )
            ):
                raise ValueError("Discontinuous training history")
            previous = r
            end = f.tell()
        if previous and (previous["update"], previous["ema_steps"]) != (step, opt):
            raise ValueError("Checkpoint and log disagree")
        f.seek(end)
        tail = f.read()
    if tail:
        (run / f"uncommitted-{time.time_ns()}.bin").write_bytes(tail)
        with path.open("r+b") as f:
            f.truncate(end)


def tail(path):
    if not path.exists() or not path.stat().st_size:
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 65536))
        lines = f.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue


def request_pause(run):
    if not run.is_dir():
        raise SystemExit("Unknown run")
    (run / "DRAIN").touch()
    print("Pause requested. Wait for the trainer to finish saving.", flush=True)


def updates_until(start_step, target_steps):
    """Stop after the first complete rollout at or above the absolute sample target."""
    remaining = target_steps - start_step * base.ROWS
    if remaining <= 0:
        raise ValueError("Checkpoint already at or above target steps")
    return (remaining + base.ROWS - 1) // base.ROWS


def amd_recipe(a, resume):
    args = base.recipe(a.run, resume, a.micro, a.updates)
    if getattr(a, "expanded", False):
        args[args.index("--size") + 1] = a.expanded_size
    args[args.index("--publish-after") + 1] = str(a.publish_after)
    if getattr(a, "kick_pi", None) is not None:
        args[args.index("--kick-pi") + 1] = str(a.kick_pi)
    if getattr(a, "kick_v", None) is not None:
        args[args.index("--kick-v") + 1] = str(a.kick_v)
    if getattr(a, "critic_audit", False):
        args.append("--critic-audit")
    if getattr(a, "episode_aux", False):
        args.append("--episode-aux")
    if getattr(a, "confidence_mode", None):
        args.extend(["--confidence-mode", a.confidence_mode])
    args.extend("--" + k.replace("_", "-") for k in TRIALS if getattr(a, k))
    # Both caps refer to the same device in the local single-GPU recipe.
    for option in ("--gpu-mib", "--learner-mib"):
        args[args.index(option) + 1] = str(a.allocator_mib)
    if a.bf16_bootstrap:
        args.append("--bf16-bootstrap")
    if a.bucket_actor:
        args.append("--bucket-actor")
    if getattr(a, "a10_curve", False):
        args.append("--a10-curve")
    return args


def status(run):
    if not run.is_dir():
        raise SystemExit("Unknown run")
    try:
        with base.locked(run / "training.lock"):
            busy = False
    except SystemExit:
        busy = True
    row = tail(run / "train.jsonl") or {}
    latest = run / "latest.pt"
    print(
        json.dumps(
            {
                "running": busy,
                "pause_requested": (run / "DRAIN").exists(),
                "last_log": {
                    k: row.get(k)
                    for k in (
                        "update",
                        "steps",
                        "ema_steps",
                        "sps",
                        "gpu_peak_mib",
                        "mix",
                        "expand_plan",
                        "turn_depth",
                        "turn_grad",
                        "expand_grad_combat",
                        "expand_grad_target",
                        "expand_grad_build",
                        "expand_grad_route",
                        "lower_lr",
                        "top_lr",
                        "turn_lr",
                    )
                },
                "checkpoint": str(latest) if latest.exists() else None,
                "last_sample": tail(run / "amd.jsonl"),
            },
            indent=2,
        )
    )


def memory_pause(run, token):
    # A manual / KL / deadline flag must never be classified as memory-only.
    try:
        with (run / "DRAIN").open("x", encoding="ascii") as f:
            f.write("memory:" + token)
    except FileExistsError:
        pass


def monitor(run, gpu, done, start, timeout, seconds=None):
    try:
        deadline = float(os.environ.get("SPIRE_LAB_DEADLINE", "0"))
        low_since = None
        with (run / "amd.jsonl").open("a", encoding="utf8") as f:
            while not done.is_set():
                v = dict(**gpu.read(), **ram())
                v.update(elapsed_s=round(time.monotonic()-start,3), cpu_s=round(time.process_time(),3))
                print(json.dumps(v), file=f, flush=True)
                if deadline:
                    low_since = (low_since or time.monotonic()) if v["commit_free_mib"] < 1024 else None
                    if time.time() >= deadline:
                        if not (run / "DRAIN").exists():
                            request_pause(run)
                    elif low_since is not None and time.monotonic()-low_since >= 30:
                        token = os.environ.get("SPIRE_LAG_MEMORY_TOKEN")
                        if token and shutil.disk_usage(run).free >= 2 * 2**30:
                            memory_pause(run, token)
                        elif not (run / "DRAIN").exists():
                            request_pause(run)
                if seconds and v["elapsed_s"] >= seconds and not (run / "DRAIN").exists():
                    request_pause(run)
                if (
                    v["edge_c"] >= 84
                    or v["free_mib"] < 850
                    or (v["hotspot_c"] or 0) >= 100
                ):
                    raise RuntimeError("GPU protection limit")
                if timeout and time.monotonic() - start >= timeout:
                    raise RuntimeError("Test time limit")
                if (
                    shutil.disk_usage(run).free < 2 * 2**30
                    and not (run / "DRAIN").exists()
                ):
                    request_pause(run)
                done.wait(0.5)
    except BaseException:  # noqa: BLE001 - fail closed if the monitor dies
        traceback.print_exc()
        os._exit(75)


def train(a, run, curve_hook=None):
    import torch

    from spire1 import train as engine
    from spire1.amd_windows import verify

    verify(1)
    latest = run / "latest.pt"
    flag = run / "DRAIN"
    if flag.exists() and not a.resume_paused:
        raise SystemExit("Paused. Use --resume-paused with an explicit duration.")
    if a.resume_paused and not flag.exists():
        raise SystemExit("No pending pause")
    if not latest.exists() and (
        any(run.glob("*.pt")) or (run / "train.jsonl").exists()
    ):
        raise SystemExit(
            "Missing latest.pt in existing run. Review the run before retrying."
        )
    source = latest if latest.exists() else base.ASSETS[0]
    if a.critic_audit:
        if not latest.is_file() or (run / "KICK_RELEASE").exists():
            raise ValueError("Value experiment needs its own prepared, guided checkpoint")
        validate_value_run(source, a)
    if a.expanded:
        if not latest.is_file():
            raise SystemExit("Missing expanded latest.pt. Use expand19.py prepare first.")
        start_step, pre, old_precision, a.expanded_size = read_state(latest, run.name, expanded=True)
    else:
        start_step, pre, old_precision = read_state(source, run.name)
    if a.target_steps is not None:
        a.updates = updates_until(start_step, a.target_steps)
        print("Target samples", a.target_steps, "remaining updates", a.updates, flush=True)
    if a.bf16_bootstrap is None:
        a.bf16_bootstrap = old_precision
    reconcile(run, start_step, pre)
    with closing(ADL()) as gpu:
        before = gpu.read()
        if (
            before["free_mib"] < a.allocator_mib + 1650
            or before["edge_c"] >= 78
            or (before["hotspot_c"] or 0) >= 95
        ):
            raise RuntimeError("Insufficient startup headroom")
        if shutil.disk_usage(run).free < 2 * 2**30:
            raise RuntimeError("Keep 2 GiB free for snapshots")
        print("Ready", before, ram(), flush=True)
        done = threading.Event()
        start = time.monotonic()
        worker = threading.Thread(
            target=monitor, args=(run, gpu, done, start, a.timeout, a.seconds), daemon=True
        )
        args = amd_recipe(a, source.relative_to(base.ROOT) if source.is_absolute() else source)
        old_args = sys.argv
        if a.resume_paused:
            flag.unlink()

        def interrupt(*_):
            flag.touch()

        old = signal.signal(signal.SIGINT, interrupt)
        worker.start()
        try:
            sys.argv = ["spire1.train", *args]
            engine.main(amd_solo=True, curve_hook=curve_hook)
            torch.cuda.synchronize()
        finally:
            done.set()
            worker.join()
            signal.signal(signal.SIGINT, old)
            sys.argv = old_args
    elapsed = time.monotonic() - start
    row = tail(run / "train.jsonl")
    if a.expanded:
        step, post, precision, size = read_state(latest, run.name, expanded=True)
        if size != a.expanded_size:
            raise RuntimeError("Architecture changed during training")
    else:
        step, post, precision = read_state(latest, run.name)
    if not (
        step > start_step
        and post > pre
        and row["update"] == step
        and row["ema_steps"] == post
        and precision == a.bf16_bootstrap
        and row["mix"] == {"10": 1.0}
        and row["trained_rows"] > 0
        and row["physical_cards"] == [0]
        and (a.kick_pi is None or row["kick_pi"] == a.kick_pi)
        and (a.kick_v is None or row["kick_v"] == a.kick_v)
        and (a.updates is None or step - start_step == a.updates or flag.exists()
             or engine.extension_elapsed(a))
    ):
        raise RuntimeError("Checkpoint verification failed")
    if a.critic_audit:
        validate_value_run(latest, a)
        if row["kick_factor"] != 1.0 or not row.get("critic_audit"):
            raise RuntimeError("Missing value audit or unexpected teacher release")
    if a.pause_at_target and step * base.ROWS >= a.target_steps:
        flag.touch()
    summary = {
        "start": start_step,
        "stop": step,
        "pre": pre,
        "post": post,
        "paused": flag.exists(),
        "wall_s": round(elapsed, 3),
        "sps": row["sps"],
        "wall_sps": round((step - start_step) * base.ROWS / elapsed, 1),
        "torch_version": torch.__version__,
        "micro": a.micro,
        "allocator_mib": a.allocator_mib,
        "publish_after": a.publish_after,
        "target_steps": a.target_steps,
        "kick_pi": row["kick_pi"],
        "kick_v": row["kick_v"],
        "trials": [k for k in TRIALS if getattr(a, k)],
        "bucket_actor": a.bucket_actor,
        "bf16_bootstrap": precision,
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "retries": torch.cuda.memory_stats()["num_alloc_retries"],
    }
    with (run / "amd_sessions.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(summary), file=f)
    print("Saved", latest, summary)


def validate_value_run(path, a):
    ck = base.inspect(path)
    cfg = ck["args"]
    if (cfg["run"] != a.run or cfg["size"] != "19m-ref" or ck["kick_release"] is not None
            or cfg["kick_v"] != a.kick_v or cfg["kick_pi"] != a.kick_pi
            or cfg["confidence_mode"] != "fixed" or not cfg.get("critic_audit")
            or bool(cfg.get("episode_aux")) != a.episode_aux):
        raise ValueError("Wrong experiment checkpoint or changed guidance")
    if a.run.startswith("vlab_cf_"):
        from spire1.cf_pairs import RUNS, verify_state, OUT, sha
        if (a.run not in RUNS or a.publish_after!=2 or cfg.get("publish_after")!=2
                or not cfg.get("lag_audit") or not cfg["kl_feedback"] or a.episode_aux
                or a.kick_v!=.5 or a.kick_pi!=1.5 or cfg["acting_weights"]!="online"):
            raise ValueError("Unexpected CF settings")
        verify_state(ck,RUNS[a.run],sha(OUT/"bank.json") if ck["step"]>13907 else None)
    if a.run in LAG_RUNS and not (
        a.publish_after == cfg["publish_after"] == LAG_RUNS[a.run]
        and cfg.get("lag_audit") and cfg["acting_weights"] == "online"
        and cfg["kl_feedback"] and a.kick_v == .5 and not a.episode_aux
    ):
        raise ValueError("Wrong lag experiment arm or publication settings")


LAG_RUNS = {"vlab_lag_p2": 2, "vlab_lag_p6": 6}


def main(*, curve_hook=None):
    os.chdir(base.ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("pause", "status", "train"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--run", default="ironclad19")
    duration = cmd.add_mutually_exclusive_group(required=True)
    duration.add_argument("--updates", type=int)
    duration.add_argument("--target-steps", type=int, help="Absolute environment steps, rounded up to a full rollout")
    cmd.add_argument("--pause-at-target", action="store_true", help="Keep DRAIN after saving a verified target checkpoint")
    cmd.add_argument("--confidence-mode", choices=("fixed", "adaptive"))
    cmd.add_argument("--kick-pi", type=float, help="Override the policy distillation coefficient for this invocation")
    cmd.add_argument("--kick-v", type=float, help="Teacher value coefficient, including zero")
    cmd.add_argument("--critic-audit", action="store_true", help="Fixed A10 value ablation with per-act metrics")
    cmd.add_argument("--episode-aux", action="store_true")
    cmd.add_argument("--a10-curve", action="store_true", help="Save an EMA at every 10M environment steps")
    duration.add_argument("--continuous", action="store_true")
    duration.add_argument("--seconds", type=int, help="Request a checkpoint and pause at the next round boundary")
    cmd.add_argument("--micro", type=int, choices=[64, 96, 128, 160, 192, 256, 384, 768], default=128)
    cmd.add_argument("--allocator-mib", type=int, choices=[4096, 6144, 8192, 10240], default=8192,
                     help="Local RX 9070 XT PyTorch memory budget in MiB")
    cmd.add_argument(
        "--timeout", type=int, help="Hard cutoff (seconds) for smoke tests"
    )
    cmd.add_argument("--resume-paused", action="store_true")
    cmd.add_argument("--expanded", action="store_true", help="Only resume a verified A10 Plus checkpoint")
    cmd.add_argument("--publish-after", type=int, choices=(0, 1, 2, 6), default=2,
                     help="Optimizer steps before publishing the next frozen policy")
    for k in TRIALS:
        cmd.add_argument("--" + k.replace("_", "-"), action="store_true")
    cmd.add_argument("--bucket-actor", action="store_true",
                     help="Group the 304 actor rows by length before graph replay")
    cmd.add_argument(
        "--bf16-bootstrap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use actor precision for rollout bootstrap. Default inherits checkpoint (FP32 for release).",
    )
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", a.run):
        p.error("Invalid run name")
    run = base.ROOT / "checkpoints" / a.run
    if a.action == "status":
        return status(run)
    if a.action == "pause":
        return request_pause(run)
    if a.run.startswith("vlab_cf_"):
        from spire1.cf_pairs import RUNS, OUT, sha
        if (a.run not in RUNS or not a.critic_audit or a.episode_aux or a.kick_v!=.5
                or a.publish_after!=2 or a.micro!=384 or a.allocator_mib!=8192 or a.amd_attention
                or not (a.fine_buckets and a.amd_fusion and a.teacher_cache and a.bf16_cache
                        and a.bf16_bootstrap and a.bucket_actor)
                or a.target_steps is None or not os.environ.get("SPIRE_LAB_DEADLINE")
                or os.environ.get("SPIRE_CF_JOB")!=f"{a.run}/{a.target_steps}"
                or os.environ.get("SPIRE_CF_BANK")!=sha(OUT/"bank.json")):
            p.error("Use cf19.py for the audited ranking comparison")
    if a.run in LAG_RUNS or a.publish_after == 6:
        if (LAG_RUNS.get(a.run) != a.publish_after or not a.critic_audit or a.episode_aux
                or a.kick_v != .5 or a.allocator_mib != 8192 or a.micro != 384
                or not os.environ.get("SPIRE_LAB_DEADLINE") or a.target_steps is None):
            p.error("Use lag19.py for the audited publication experiment")
    if a.run.startswith("vlab_") and not a.critic_audit:
        p.error("Use value19.py for value comparison runs")
    if a.kick_v is not None and not 0 <= a.kick_v <= 2:
        p.error("--kick-v requires 0 to 2")
    if a.episode_aux and not a.critic_audit:
        p.error("Delayed labels require the value audit")
    if a.critic_audit and (a.confidence_mode != "fixed" or a.kick_v is None
                           or a.kick_pi != 1.5 or a.expanded):
        p.error("Value audit requires fixed 1.5 policy guidance, explicit --kick-v and original A")
    if a.pause_at_target and a.target_steps is None:
        p.error("--pause-at-target requires --target-steps")
    if a.kick_pi is not None and not 0 < a.kick_pi <= 3.0:
        p.error("--kick-pi must be in (0, 3]")
    if a.fine_buckets and (a.micro != 384 or a.allocator_mib < 8192):
        p.error("--fine-buckets requires --micro 384 and --allocator-mib 8192 or higher")
    if a.micro == 384 and a.allocator_mib < 6144:
        p.error("Use --allocator-mib 6144 or higher for the 384-row GPU trial")
    if a.micro == 768 and a.allocator_mib < 8192:
        p.error("Use --allocator-mib 8192 or higher for the 768-row GPU trial")
    if a.seconds is not None and (a.seconds <= 0 or (a.timeout and a.timeout <= a.seconds)):
        p.error("Use a positive duration and a later emergency timeout")
    if (a.updates is not None and a.updates < 1) or (
        a.timeout is not None and a.timeout < 1
    ):
        p.error("Use positive limits")
    os.environ.update(
        SPIRE_PUBLIC_GPUS="0",
        OMP_WAIT_POLICY="PASSIVE",
        PYTHONUTF8="1",
        TORCH_BLAS_PREFER_HIPBLASLT="1",
    )
    if a.expanded and not (run / "latest.pt").is_file():
        p.error("Prepare a new Plus run with expand19.py before training")
    run.mkdir(parents=True, exist_ok=True)
    with (
        base.locked(run.parent / "amd19-gpu0.lock"),
        base.locked(run / "training.lock"),
    ):
        if a.expanded or a.critic_audit:
            base.assets(teacher_only=True)
        else:
            base.assets()
        train(a, run, curve_hook=curve_hook)


if __name__ == "__main__":
    main()
