"""Recount four policies on the same seeds with Python 3.10+ and no ML runtime."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "a10_fresh_1024"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="optional a10-traces-1024.zip")
    parser.add_argument("--weights", type=Path, help="verify recognized weight files in this directory")
    args = parser.parse_args()
    meta = json.loads((ROOT / "weights.json").read_bytes())
    audit = json.loads((DATA / "verified.json").read_bytes())
    plan = json.loads((DATA / "plan.json").read_bytes())
    check(digest(DATA / "plan.json") == audit["panel"], "protocol hash")
    for name, sha in audit["metrics"].items():
        check(digest(DATA / name) == sha, name)
    rows = read_csv(DATA / "episodes.csv")
    seeds = [int(r["seed"]) for r in rows]
    check(seeds == list(range(80641024, 80642048)), "seed order")
    check(seeds == [int(r["seed"]) for r in read_csv(DATA / "seeds.csv")], "seed list")
    cut = {(r["model"], int(r["seed"])): r for r in read_csv(DATA / "truncations.csv")}
    check(len(cut) == 10 and len({s for k, s in cut}) == 5, "truncations")
    wins = {}
    for item in read_csv(DATA / "models.csv"):
        k = item["id"]
        check(meta[k]["sha256"] == plan["models"][k]["sha256"], k)
        w = wins[k] = [int(r[k + "_win"]) for r in rows]
        check(set(w) == {0, 1} and sum(w) == int(item["wins"]), k)
        check(all(int(r[k + "_cut"]) == ((k, int(r["seed"])) in cut) for r in rows), "cuts")
        print(k, sum(w), "/ 1024", f"{100 * sum(w) / len(w):.2f}%")
    check(set(wins) == set("TAPF"), "models")
    for r in read_csv(DATA / "pairs.csv"):
        x, y = r["x"], r["y"]
        dif = [a - b for a, b in zip(wins[x], wins[y])]
        a, b = dif.count(1), dif.count(-1)
        p = min(1, 2 * sum(math.comb(a+b, t) for t in range(min(a,b)+1)) / 2**(a+b))
        check((a, b, a-b) == tuple(int(r[u]) for u in ("x_only", "y_only", "net")), r["pair"])
        check(abs(p - float(r["p"])) < 1e-10, "McNemar")
        print(r["pair"], a, b, f"net {a-b:+d}, p={p:.6g}")
    if args.weights:
        found = 0
        for m in meta.values():
            path = args.weights / m["file"]
            if path.is_file():
                check(path.stat().st_size == m["bytes"] and digest(path) == m["sha256"], path)
                found += 1
                print("SHA-256 OK", path.name)
        check(found, "No recognized weights")
    if args.traces:
        seen = set()
        with ZipFile(args.traces) as z:
            for b in read_csv(DATA / "batches.csv"):
                k, i = b["id"], int(b["block"])
                blob = z.read(f"{k}{i}.jsonl")
                check(hashlib.sha256(blob).hexdigest() == b["sha256"], "trace digest")
                check(b["model_sha"] == meta[k]["sha256"] and b["plan_sha"] == audit["panel"], "provenance")
                games = [json.loads(line) for line in blob.splitlines()]
                check(len(games) == 128, "batch size")
                for j, e in enumerate(games, i * 128):
                    key = k, seeds[j]
                    check(e["seed"] == seeds[j] and e["policy"] == k and key not in seen, key)
                    check(e["ascension"] == 10 and not e["final_act"] and e["character"].lower() == "ironclad", key)
                    check(e["won"] == wins[k][j] and e["truncated"] == (key in cut), key)
                    check(e["steps"] == len(e["actions"]) <= 4096, key)
                    if key in cut:
                        tail = 0
                        for action in reversed(e["actions"]):
                            if action != 80:
                                break
                            tail += 1
                        check(e["steps"] == 4096 and not e["won"] and not e["lost"], key)
                        check(tail == int(cut[key]["consecutive_end_turn_at_cap"]), key)
                    seen.add(key)
        check(len(seen) == 4096, "paired coverage")
        print("Verified all 4096 traces and 10 truncations")


if __name__ == "__main__":
    main()
