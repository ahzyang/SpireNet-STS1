"""Optional inference-only replication. Requires this checkout, GPU PyTorch and sts_env."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    plan = json.loads((HERE / "a10_fresh_1024/plan.json").read_bytes())
    meta = json.loads((HERE / "weights.json").read_bytes())
    files = {k: args.weights / meta[k]["file"] for k in "TAPF"}
    for k, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != plan["models"][k]["sha256"]:
            raise ValueError(f"Unexpected weight file {path}")
    with (HERE / "a10_fresh_1024/episodes.csv").open(encoding="utf-8-sig") as f:
        expected = list(csv.DictReader(f))
    seeds = [int(r["seed"]) for r in expected]
    if seeds != list(range(80641024, 80642048)):
        raise ValueError("Seed list has changed")

    import torch
    from spire1 import evaluate as ev

    if not torch.cuda.is_available() or ev.ENGINE != plan["engine"]:
        raise RuntimeError("Matching simulator and a visible ROCm/CUDA GPU required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=False)
    print("GPU", torch.cuda.get_device_name(0), torch.__version__)
    with torch.inference_mode():
        nets = {}
        for k, path in files.items():
            model, ck = ev.restore(path, "cuda")
            if ck["samples"] != meta[k]["samples"] or model.training:
                raise ValueError(k)
            if not all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters()):
                raise ValueError("Requires FP32 GPU parameters")
            nets[k] = model
            del ck
        total = {k: [] for k in files}
        for i in range(8):
            block = seeds[128*i:128*(i+1)]
            for k, model in nets.items():
                def predict(x, m, net=model):
                    return net(x, m, actor_only=True)

                games = ev.play(predict, block, "ironclad", 10, device="cuda", cap=4096,
                                greedy=True, final_act=False, guard=False)
                if [e["seed"] for e in games] != block:
                    raise ValueError("Seed order changed")
                with (args.out / f"{k}{i}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
                    for e in games:
                        e["policy"] = k
                        f.write(json.dumps(e, separators=(",", ":")) + "\n")
                        total[k].append(int(e["won"] and not e["truncated"]))
                print(k, i, sum(total[k]), len(total[k]), flush=True)
    for k, w in total.items():
        changes = [r["seed"] for r, v in zip(expected, w) if int(r[k + "_win"]) != v]
        print(k, sum(w), "wins / 1024, differing outcomes", len(changes), changes[:10])


if __name__ == "__main__":
    main()
