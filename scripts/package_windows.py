"""Assemble the Windows release from committed sources and named, verified assets."""

import hashlib
import io
import subprocess
import sys
import zipfile
from importlib.metadata import distribution
from pathlib import Path

from build_showcase import build
from download import ROOT, manifest, select
from play import verified_policy

NAME = "SpireNet-STS1"
NATIVE = ("sts_env.cp312-win_amd64.pyd", "sts_replay.exe", "sts_env_check.exe")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        sys.exit("Use the 64-bit Windows CPython 3.12 build environment")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Commit the public source changes before packaging")
    build()
    steps, release = select(manifest(), "policy")
    policy = verified_policy(steps, release)
    plus3 = verified_policy("5440000000", manifest()["5440000000"])
    llvm = ROOT / "vendor/llvm"
    runtime = llvm / "x86_64-w64-mingw32/share/mingw32"
    pkg = distribution("pybind11")
    (notice,) = [f for f in pkg.files if f.name == "LICENSE" and ".dist-info" in str(f)]
    extras = {
        "SpireNet-explorer.html": ROOT / "build/site/index.html",
        "downloads/" + policy.name: policy,
        "downloads/" + plus3.name: plus3,
        "licenses/LLVM.txt": llvm / "LICENSE.TXT",
        "licenses/pybind11-windows.txt": Path(pkg.locate_file(notice)),
        "licenses/nlohmann-json.hpp": ROOT / "vendor/json.hpp",
    }
    for name in NATIVE:
        extras["build/" + name] = ROOT / "build" / name
    for suffix in ("", ".MinGW-w64-runtime.txt", ".MinGW-w64.txt", ".winpthreads.txt", ".winstorecompat.txt"):
        extras["licenses/COPYING" + suffix] = runtime / ("COPYING" + suffix)
    dest = ROOT / "build/SpireNet-Windows-x64.zip"
    tracked = git(
        "archive",
        "--format=zip",
        "HEAD",
        "--",
        "README.md",
        "README.en.md",
        "AGENTS*.md",
        "NOTICE*.md",
        "LICENSE.*",
        "TEAM_GUIDE*.md",
        "*.cmd",
        "setup-linux.sh",
        "requirements-*.txt",
        "scripts",
        "spire1",
        "config",
        "data",
        "benchmarks",
        "tests",
        "docs",
        "showcase",
        "research/plus3",
        "desktop",
    )
    lines = []
    with (
        zipfile.ZipFile(io.BytesIO(tracked)) as repo,
        zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as out,
    ):
        for item in repo.infolist():
            if item.is_dir():
                continue
            if item.filename.endswith((".pyd", ".pt", ".jar", ".exe", ".dll", ".log", ".key", ".pem")):
                raise ValueError(f"Unexpected file in the source tree: {item.filename}")
            content = repo.read(item)
            if item.filename.endswith(".cmd"):
                content = content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            out.writestr(NAME + "/" + item.filename, content)
        for name, path in extras.items():
            content = path.read_bytes()
            if name.startswith("build/") and not content.startswith(b"MZ"):
                raise ValueError(f"Expected a Windows build for {name}")
            lines.append(hashlib.sha256(content).hexdigest() + "  " + name)
            out.writestr(NAME + "/" + name, content)
        out.writestr(NAME + "/BUNDLE-SHA256.txt", "\n".join(lines) + "\n")
        out.writestr(NAME + "/REVISION.txt", git("rev-parse", "HEAD"))
    print(dest, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
