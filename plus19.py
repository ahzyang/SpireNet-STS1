"""Companion entry point from an existing AMD worktree. Only 'train' uses the GPU."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

import training19 as base


def copy_new(src, dst, expected=None):
    def sha(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    if dst.is_file():
        if sha(dst) != (expected or sha(src)):
            raise ValueError(f"Existing file differs: {dst}")
        return
    if not src.is_file() or (expected and sha(src)!=expected):
        if expected:
            return  # use the pinned release instead
        raise FileNotFoundError(src)
    dst.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/dst.name
        shutil.copyfile(src,stage)
        if sha(stage)!=(expected or sha(src)):
            raise ValueError("Source changed during copy")
        if not dst.exists():
            stage.rename(dst)


def prepare(old, a):
    modules=list((old/"build").glob("sts_env*.pyd"))
    if len(modules)!=1:
        raise SystemExit("Expected one sts_env*.pyd in the working AMD build directory")
    copy_new(modules[0],Path("build")/modules[0].name)
    import expand19
    from spire1.expansion_state import DIGEST
    for dst,h,extra in [
        (base.ASSETS[1],base.META["files"][1]["sha256"],None),
        (expand19.DEFAULT,DIGEST,old/"checkpoints/a10_860a_to_1b/latest.pt"),
        (expand19.TRAJECTORY,expand19.PANEL,None),
    ]:
        for src in [old/dst,old/"release-1b"/dst.name,extra]:
            if src is not None:
                copy_new(src,dst,h)
            if dst.is_file():
                break
    sys.argv=["expand19.py","fetch"]
    expand19.main()
    sys.argv=["expand19.py","prepare","--run",a.run,"--depth",str(a.depth),"--plan",a.plan]
    expand19.main()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path,default=Path.cwd(),help="Existing ROCm project (default current directory)")
    p.add_argument("--run",default="a10_plus1")
    sub=p.add_subparsers(dest="action",required=True)
    c=sub.add_parser("prepare")
    c.add_argument("--depth",type=int,choices=(1,3),default=1)
    c.add_argument("--plan",choices=("staged","joint"),default="staged")
    for name in ("verify","audit","inspect","status","pause"):
        sub.add_parser(name)
    c=sub.add_parser("train")
    limit=c.add_mutually_exclusive_group(required=True)
    limit.add_argument("--updates",type=int)
    limit.add_argument("--target-steps",type=int)
    limit.add_argument("--seconds",type=int)
    limit.add_argument("--continuous",action="store_true")
    c.add_argument("--resume-paused",action="store_true")
    c.add_argument("--fast",action="store_true",help="Try original 384-row fine buckets after smoke test")
    a=p.parse_args()
    old=a.old.resolve()
    os.chdir(base.ROOT)
    if a.action in ("prepare","train") and not (old/"amd19.py").is_file():
        p.error("Run from your existing AMD project or supply --old before the action")
    if a.action=="prepare":
        return prepare(old,a)
    if a.action in ("verify","audit","inspect"):
        import expand19
        sys.argv=["expand19.py",a.action,"--run",a.run]
        return expand19.main()
    import amd19
    sys.argv=["amd19.py",a.action,"--run",a.run]
    with ExitStack() as stack:
        if a.action=="train":
            if old!=base.ROOT:
                # Use both worktree locks in the training process, including on Ctrl-C.
                (old/"checkpoints").mkdir(exist_ok=True)
                stack.enter_context(base.locked(old/"checkpoints/amd19-gpu0.lock"))
            sys.argv += ["--expanded","--allocator-mib","8192","--micro","384" if a.fast else "128",
                         "--bf16-bootstrap","--bucket-actor","--amd-fusion","--teacher-cache",
                         "--bf16-cache","--a10-curve"]
            if a.fast:
                sys.argv.append("--fine-buckets")
            if a.resume_paused:
                sys.argv.append("--resume-paused")
            if a.updates is not None:
                sys.argv+=["--updates",str(a.updates)]
            elif a.target_steps is not None:
                sys.argv+=["--target-steps",str(a.target_steps)]
            elif a.seconds is not None:
                sys.argv+=["--seconds",str(a.seconds)]
            else:
                sys.argv.append("--continuous")
        amd19.main()


if __name__=="__main__":
    main()
