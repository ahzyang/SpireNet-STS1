"""Build the standalone GitHub Pages demo from public data only. Standard library."""

import base64
import csv
import json
import re
from string import Template

if __package__:
    from .verify_results import ROOT, verify_ironclad
    from .verify_plus3 import verify as verify_plus3
else:
    from verify_results import ROOT, verify_ironclad
    from verify_plus3 import verify as verify_plus3


def read_prompts():
    """Use the two README copy blocks verbatim in the site and offline viewer."""
    prompts = {}
    for lang, name in (("zh", "README.md"), ("en", "README.en.md")):
        blocks = re.findall(
            r"<!-- prompt:(\w+) -->\n```text\n(.*?)\n```",
            (ROOT / name).read_text("utf8"),
            flags=re.DOTALL,
        )
        if [key for key, _ in blocks] != ["setup", "steam"] or not all(v.strip() for _, v in blocks):
            raise ValueError(f"Expected one setup prompt and one Steam prompt in {name}")
        prompts[lang] = dict(blocks)
    return prompts


def build():
    source = ROOT / "showcase"
    folder = ROOT / "benchmarks/ironclad"
    data = {}
    for samples, panel in verify_ironclad().items():
        data[str(int(samples) // 100_000_000)] = {
            level: [r[1:] for r in panel["traces" + level]] for level in ("0", "10")
        }
    steam = json.loads((folder / "steam-a10.json").read_bytes())
    if (
        steam["status"] != "exact"
        or steam["differing_steps"]
        or steam["last_screen"] != "COMPLETE"
        or [f["floor"] for f in steam["floors"]] != list(range(51))
        or sum(f["played"] for f in steam["floors"]) != steam["cards_played"]
    ):
        raise ValueError("Unexpected Steam summary")
    paired = verify_plus3()
    terminal = [
        [r["seed"], *[[int(r[a + "_" + key]) for key in ("won", "cut", "floor", "steps")]
                      for a in ("new", "teacher", "old")]] for r in paired
    ]
    with (ROOT / "benchmarks/plus3/training/curve.csv").open(encoding="utf8", newline="") as f:
        curve = [[int(r[k]) for k in ("archive", "samples", "new_wins", "teacher_wins", "old_wins")]
                 for r in csv.DictReader(f)]
    payload = json.dumps(
        {"terminal": terminal, "curve": curve, "panels": data, "floors": steam["floors"], "prompts": read_prompts()},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    markup = Template((source / "index.html").read_text("utf8")).substitute(
        style=(source / "style.css").read_text("utf8"),
        code=(source / "explore.js").read_text("utf8"),
        banner=base64.b64encode((ROOT / "docs/assets/spire.png").read_bytes()).decode("ascii"),
        payload=payload.replace("<", r"\u003c"),
    )
    dest = ROOT / "build/site"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "index.html").write_text(markup, encoding="utf8", newline="\n")
    (dest / ".nojekyll").touch()
    print(dest / "index.html")


if __name__ == "__main__":
    build()
