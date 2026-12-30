"""Bounded atomic checkpoint writer for S36. No GPU work on the writer thread."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import os
import torch


@torch.no_grad()
def freeze(obj, *, lean=False):
    """Copy dense tensors in groups, preserving every tensor's shape, dtype and values."""
    chunks = defaultdict(list)

    def collect(v):
        if isinstance(v, dict):
            for item in v.values():
                collect(item)
        elif isinstance(v, (tuple, list)):
            for item in v:
                collect(item)
        elif torch.is_tensor(v):
            chunks[(v.device, v.dtype)].append(v)

    collect(obj)
    copies = {}
    for group in chunks.values():
        # torch.cat allocates new storage even on CPU. Only a fully materialised
        # CPU copy (no shared CUDA allocation or pending DMA) leaves this function.
        if lean and group[0].is_cuda:
            # Over 290 MiB for S49 AdamW + EMA. Copy directly into pinned host
            # storage instead of creating a second GPU-resident checkpoint.
            flat = torch.empty(sum(v.numel() for v in group), dtype=group[0].dtype,
                               device="cpu", pin_memory=True)
            pos = 0
            for v in group:
                flat[pos : pos + v.numel()].view_as(v).copy_(v.detach(), non_blocking=True)
                pos += v.numel()
            torch.cuda.current_stream(group[0].device).synchronize()
        else:
            flat = torch.cat([v.detach().reshape(-1) for v in group]).cpu()
        i = 0
        for v in group:
            copies[id(v)] = flat[i : i + v.numel()].view_as(v)
            i += v.numel()
    return copy.deepcopy(obj, copies)


def write(folder, name, frozen):
    tmp = folder / (name + ".tmp")
    torch.save(frozen, tmp)
    if name == "latest.pt" and frozen.get("args", {}).get("amd_solo"):
        with tmp.open("rb+") as handle:
            os.fsync(handle.fileno())
        latest = folder / name
        if latest.is_file():
            # Retain the last complete generation without a second 311 MB write.
            backup = folder / "previous.pt"
            link = folder / "previous.link.tmp"
            link.unlink(missing_ok=True)
            if not backup.exists() or not latest.samefile(backup):
                link.hardlink_to(latest)
                link.replace(backup)
    tmp.replace(folder / name)


class Writer:
    def __init__(self, run, *, lean=False):
        self.run = run
        self.lean = lean
        self.pool = ThreadPoolExecutor(1)
        self.pending = None

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def submit(self, name, obj):
        self.flush()
        frozen = freeze(obj, lean=self.lean)
        self.pending = self.pool.submit(write, self.run, name, frozen)

    def close(self):
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True)
