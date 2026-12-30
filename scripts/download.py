"""Download a published checkpoint and verify it against the manifest tracked in this checkout."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .fetch_file import retrieve
else:
    from fetch_file import retrieve

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/ahzyang/SpireNet-STS1/releases/download"


def fetch(asset, tag, folder):
    name = asset["file"]
    path = folder / name
    retrieve(f"{BASE}/{tag}/{name}", path, asset["sha256"], asset["size"])
    print("Verified", path, asset["sha256"], file=sys.stderr)
    return path


def manifest():
    return json.loads((ROOT / "config/releases.json").read_bytes())


def select(releases, kind, steps=None):
    """Keep the default 4M policy and S36 resume pair stable when adding new families."""
    keys = ("policy", "resume") if kind == "both" else (kind,)
    valid = {s: r for s, r in releases.items() if all(k in r["assets"] for k in keys)}
    if steps is None:
        featured = [s for s in valid if valid[s].get("featured" if kind == "policy" else "resume_default")]
        steps = max(featured or valid, key=int)
    if steps not in valid:
        raise ValueError(f"{steps} has no {kind} download. Available steps: {', '.join(valid)}")
    return steps, valid[steps]


def main():
    releases = manifest()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", choices=sorted(releases, key=int), help="Exact environment step count")
    p.add_argument(
        "--kind",
        choices=("resume", "policy", "both"),
        default="both",
        help="policy selects the featured model. both (default) selects the classic S36 pair. Use --steps 5440000000 for Plus3.",
    )
    p.add_argument("--out", type=Path, default=ROOT / "downloads")
    args = p.parse_args()
    try:
        steps, release = select(releases, args.kind, args.steps)
    except ValueError as exc:
        p.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.kind} / {steps} steps / {release['tag']}", flush=True)
    for key, item in release["assets"].items():
        if args.kind in (key, "both"):
            fetch(item, release["tag"], args.out)


if __name__ == "__main__":
    main()
