"""Plan A paired A10 evaluation. Controller runs this in a separate guarded process."""
from contextlib import ExitStack, closing
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import zipfile

import amd19
import training19 as base

ARCHIVE = Path("downloads/evaluation-19m-1b.zip")
SHA = "dd2658003a80d86dc5de870d5824036964f37f161f1421f64553a83222dd7acd"
PANELS = {"dev": (62_000_000,512), "test": (78_123_000,2048)}
HEADS = ("combat","target","build","route")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    for i in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # transient Windows reader sharing violation
            if i == 5:
                raise
            time.sleep(.1 * (i + 1))


def reference(panel, path=ARCHIVE):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Wrong 1B evaluation archive")
    with zipfile.ZipFile(path) as z:
        part = "a10_860a_to_1b" if panel=="dev" else "a10_holdout_2048"
        data = csv.DictReader(z.read(part+"/episodes.csv").decode("utf-8-sig").splitlines())
        if panel=="dev":
            rows = [dict(seed=int(r["seed"]),floor=int(r["floor"]),won=int(r["won"]),
                         truncated=int(r["cut"])) for r in data if r["mark"]=="1000"]
        else:
            rows = [dict(seed=int(r["seed"]),floor=int(r["S_floor"]),won=int(r["S_win"]),
                         truncated=int(r["S_cut"])) for r in data]
    start,n = PANELS[panel]
    if [r["seed"] for r in rows]!=list(range(start,start+n)) or sum(r["won"] for r in rows)!=(416 if panel=="dev" else 1600):
        raise ValueError("1B seed panel mismatch")
    return rows


def disable(net, key):
    if key=="full":
        return
    head = net.turn
    if key=="off":
        head.bypass=True
        return
    layer = {"combat":head.final[-1],"target":head.pair.score,
             "build":head.memory.build[-1],"route":head.memory.route[-1]}[key]
    layer.weight[0].zero_()
    if layer.bias is not None:
        layer.bias[0].zero_()


def summary(rows, reference_rows, ablated):
    from spire1.evaluate import paired
    delta = paired(rows,reference_rows) if ablated else paired(reference_rows,rows)
    delta["floor_diff"] = delta.pop("mean_floor")
    return dict(n=len(rows),wins=sum(r["won"] for r in rows),
                win_pct=100*sum(r["won"] for r in rows)/len(rows),
                mean_floor=sum(r["floor"] for r in rows)/len(rows),
                cuts=sum(r["truncated"] for r in rows),
                comparison="full-minus-disabled" if ablated else "full-minus-1B", **delta)


def evaluate(folder, model, samples, label, baseline, play, pause):
    """Commit only complete batches. Safe to retry after an interrupted evaluation."""
    panel, variant = label.split("-")
    start,n = PANELS[panel]
    dest = folder/(label+".json")
    if dest.exists():
        result=json.loads(dest.read_text(encoding="utf8"))
        if result["samples"]!=samples or result["label"]!=label or result["n"]!=n:
            raise ValueError("Unexpected evaluation metadata")
        return result
    prior = baseline if variant=="full" else json.loads((folder/"dev-full.json").read_text(encoding="utf8"))["rows"]
    cache = folder/(label+".partial")
    state = json.loads(cache.read_text(encoding="utf8")) if cache.exists() else dict(samples=samples,label=label,seconds=0.,rows=[])
    rows = state["rows"]
    if (state["samples"]!=samples or state["label"]!=label or len(rows)%128 or len(rows)>n
            or [r["seed"] for r in rows]!=list(range(start,start+len(rows)))):
        raise ValueError("Bad partial evaluation")
    for i in range(len(rows),n,128):
        if pause.exists():
            raise InterruptedError("DRAIN")
        t = time.monotonic()
        seeds = list(range(start+i,start+i+128))
        eps = play(model,seeds,"ironclad",10,"cuda",4096,True,False,False)
        if [e["seed"] for e in eps]!=seeds:
            raise ValueError("Mismatched episode order")
        for ep in eps:
            rows.append(dict(seed=int(ep["seed"]),won=int(ep["won"] and not ep["truncated"]),
                             floor=int(ep["floor"]),truncated=int(ep["truncated"])))
        state["seconds"] += time.monotonic()-t
        save(cache,state)
        print(label,len(rows),"/",n,flush=True)
    state.update(summary(rows,prior,variant!="full"))
    save(dest,state)
    cache.unlink(missing_ok=True)
    print(label,state["win_pct"],state["mean_floor"],flush=True)
    return state


def run_gpu(old,run,folder,labels):
    os.environ.update(SPIRE_PUBLIC_GPUS="0", OMP_WAIT_POLICY="PASSIVE",
                      TORCH_BLAS_PREFER_HIPBLASLT="1")
    import torch
    from spire1 import evaluate as ev
    from spire1.amd_windows import verify, ADL

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with ExitStack() as stack:
        if old!=base.ROOT:
            (old/"checkpoints").mkdir(exist_ok=True)
            stack.enter_context(base.locked(old/"checkpoints/amd19-gpu0.lock"))
        stack.enter_context(base.locked(run.parent/"amd19-gpu0.lock"))
        stack.enter_context(base.locked(run/"training.lock"))
        verify(1)
        gpu = stack.enter_context(closing(ADL()))
        before=gpu.read()
        if before["free_mib"]<8192+1650 or before["edge_c"]>=78 or (before["hotspot_c"] or 0)>=95:
            raise RuntimeError("Insufficient evaluation headroom")
        torch.cuda.set_per_process_memory_fraction(8192*2**20/torch.cuda.get_device_properties(0).total_memory,0)
        done = threading.Event()
        thread = threading.Thread(target=amd19.monitor,args=(run,gpu,done,time.monotonic(),None),daemon=True)
        thread.start()
        try:
            model,ck=ev.restore(folder/"resume.pt","cuda")
            if ck["samples"]!=int(folder.name) or ck["args"]["size"]!="19m-plus1" or ck["args"]["run"]!=run.name:
                raise ValueError("Unexpected archived model")
            # Load each variant from the same FP32 EMA, never from another ablation.
            with torch.no_grad():
                for label in labels:
                    if (run/"DRAIN").exists():
                        return
                    model.load_state_dict(ck["ema"],strict=True)
                    model.turn.bypass=False
                    disable(model,label.split("-")[1])
                    evaluate(folder,model,ck["samples"],label,reference(label.split("-")[0]),
                             ev.play,run/"DRAIN")
        except InterruptedError:
            if not (run/"DRAIN").exists():
                raise
        finally:
            done.set()
            thread.join()
