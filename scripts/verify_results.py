"""Audit the published seed panels and step budgets without PyTorch or a GPU."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    def read(filename):
        return json.loads((folder / filename).read_bytes())

    start, end = read("start.json"), read("complete.json")
    summary = read("evaluation.json")
    records = [read(f"panel-{i:06d}.json") for i in (1, 2)]
    a, b = records
    assert (
        a["samples"] == start["samples"] == summary["start"]
        and b["samples"] == end["actual"] == summary["end"]
    )
    assert b["samples"] - a["samples"] == end["additional"] == 100_000_000
    assert b["step"] - a["step"] == 1285 and b["sha256"] == end["policy_sha256"]
    info = json.loads((ROOT / "config/releases.json").read_bytes())[str(b["samples"])]
    assert info["assets"]["resume"]["sha256"] == end["finish_sha256"]
    assert info["assets"]["policy"]["sha256"] == b["sha256"]
    print(folder.name, a["samples"], "->", b["samples"])
    for key in ("0", "10"):
        score = summary["ascensions"][key]
        for p in records:
            assert p["seed"] == 62000000 and p["n"] == 512 and p["mode"] == "greedy" and p["cap"] == 4096
            rows = p["traces" + key]
            assert [r[0] for r in rows] == list(range(62000000, 62000512))
            dev = p["dev"][key]
            assert dev["wins"] == sum(r[3] for r in rows) and dev["cuts"] == sum(r[4] for r in rows)
            assert dev["floor"] == sum(r[1] for r in rows) / 512 and dev["rate"] == dev["wins"] / 512
        x, y = (p["dev"][key] for p in records)
        assert score["before"] == x and score["after"] == y
        assert score["delta"]["mean_floor"] == y["floor"] - x["floor"]
        assert score["delta"]["win_pp"] == 100 * (y["rate"] - x["rate"])
        print(f"A{key}  {x['wins']}/512 -> {y['wins']}/512  {x['floor']:.2f} -> {y['floor']:.2f}")
    if (folder / "summary.json").is_file():
        speed = read("summary.json")
        for stage in (speed, speed["finalists"]):
            for key, group in stage["groups"].items():
                trials = [t for t in stage["trials"] if t["tag"].startswith(key)]
                assert len(trials) == 2
                assert all(
                    t["updates"] == stage["n"] and t["optimizer_steps"] == stage["n"] * 10 for t in trials
                )
                timed = stage["n"] - stage["warm"]
                sec = sum(t["sec"] for t in trials) / 2
                wall = sum(t["wall_s"] for t in trials) / 2
                estimate = wall + (96 - stage["n"]) * sec / timed
                assert abs(timed * 304 * 256 / sec - group.get("warm_sps", group.get("sps"))) < 0.1
                assert abs(stage["n"] * 304 * 256 / wall - group["full_sps"]) < 0.1
                assert abs(96 * 304 * 256 / estimate - group["estimated_sps_96"]) < 0.1
                assert all(max(t["peak"]) <= 4096 for t in trials)
        long = speed["finalists"]["groups"]
        assert speed["ranking"][0] == start["winner"] == max(long, key=lambda k: long[k]["estimated_sps_96"])
        print("Selected recipe", start["winner"])


def check_rows(rows, start, n, cap=4096):
    if [r[0] for r in rows] != list(range(start, start + n)):
        raise ValueError("Missing, duplicate or out-of-order seeds")
    for seed, floor, act, won, cut, steps in rows:
        if not (
            0 <= floor <= 51
            and 1 <= act <= 3
            and 0 < steps <= cap
            and won in (0, 1)
            and cut in (0, 1)
            and not (won and cut)
            and (not cut or steps == cap)
            and (not won or act == 3)
        ):
            raise ValueError(f"Invalid episode at seed {seed}")
    wins = sum(r[3] for r in rows)
    return {
        "wins": wins,
        "rate": wins / n,
        "floor": sum(r[1] for r in rows) / n,
        "best": max(r[1] for r in rows),
        "act2": sum(r[2] >= 2 for r in rows),
        "act3": sum(r[2] == 3 for r in rows),
        "cuts": sum(r[4] for r in rows),
        "steps": sum(r[5] for r in rows),
    }


def verify_ironclad():
    folder = ROOT / "benchmarks/ironclad"
    releases = json.loads((ROOT / "config/releases.json").read_bytes())
    panels = {}
    for steps in ("3800085888", "3900011904", "4000093568"):
        p = json.loads((folder / f"{steps}.json").read_bytes())
        info = releases[steps]
        if (p["samples"], p["step"], p["sha256"], p["seed"], p["n"], p["cap"], p["mode"]) != (
            int(steps),
            info["step"],
            info["assets"]["policy"]["sha256"],
            62000000,
            512,
            4096,
            "greedy",
        ):
            raise ValueError(f"Unexpected checkpoint or panel configuration at {steps}")
        panels[steps] = p
        for key in ("0", "10"):
            dev = check_rows(p["traces" + key], 62000000, 512)
            if dev != p["dev"][key]:
                raise ValueError(f"Unexpected metrics at {steps} A{key}")
            print(f"{steps} A{key}  {dev['wins']}/512  {dev['rate']:.2%}  floor {dev['floor']:.2f}")

    data = json.loads((folder / "recheck-a10.json").read_bytes())
    (meta,) = data["models"].values()
    policy = panels["3800085888"]
    if (
        data["hero"],
        data["asc"],
        data["mode"],
        data["final_act"],
        data["start"],
        data["cap"],
        meta["samples"],
        meta["step"],
        meta["sha256"],
        meta["n"],
    ) != (
        "ironclad",
        10,
        "greedy",
        False,
        78900000,
        4096,
        policy["samples"],
        policy["step"],
        policy["sha256"],
        128,
    ):
        raise ValueError("Unexpected recheck settings")
    dev = check_rows(data["rows"], 78900000, 128)
    if (meta["wins"], meta["win_rate"], meta["mean_floor"], meta["cuts"], meta["avg_decisions"]) != (
        dev["wins"],
        dev["rate"],
        dev["floor"],
        dev["cuts"],
        dev["steps"] / 128,
    ):
        raise ValueError("Recheck results do not match the per-seed data")
    print(f"Recheck A10  {dev['wins']}/128  {dev['rate']:.2%}  floor {dev['floor']:.2f}")
    return panels


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires assertions. Remove Python -O or PYTHONOPTIMIZE.")
    for run in sorted((ROOT / "benchmarks").glob("*/evaluation.json")):
        verify(run.parent)
    verify_ironclad()
    if __package__:
        from .verify_plus3 import verify as verify_plus3
    else:
        from verify_plus3 import verify as verify_plus3
    verify_plus3()
    print("Plus3 A10  6954/8192 · teacher 6927/8192 · R12 6575/8192")
