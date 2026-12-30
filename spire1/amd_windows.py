"""Single-device Windows ROCm checks for the local 9070 XT on PCI bus 4."""

import ctypes as c
import os
import struct
import time
from pathlib import Path


class Memory(c.Structure):
    _fields_ = [("size", c.c_ulong), ("load", c.c_ulong)] + [
        (k, c.c_uint64)
        for k in ["ram", "free", "page", "page_free", "virt", "virt_free", "ext"]
    ]


class Process(c.Structure):
    _fields_ = [("size", c.c_ulong), ("faults", c.c_ulong)] + [
        (k, c.c_size_t)
        for k in ["peak", "rss", "p1", "p2", "p3", "p4", "page", "page_peak", "private"]
    ]


def ram():
    k = c.windll.kernel32
    m = Memory(c.sizeof(Memory))
    p = Process(c.sizeof(Process))
    if not k.GlobalMemoryStatusEx(
        c.byref(m)
    ) or not c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(p), p.size):
        raise c.WinError()
    return {
        "rss_mib": p.rss >> 20,
        "peak_rss_mib": p.peak >> 20,
        "private_mib": p.private >> 20,
        "ram_free_mib": m.free >> 20,
        "commit_free_mib": m.page_free >> 20,
    }


BUS = 4
NAME = "AMD Radeon RX 9070 XT"


class ADL:
    def __init__(self):
        self.d = d = c.WinDLL(
            str(Path(os.environ["SystemRoot"]) / "System32" / "atiadlxx.dll")
        )
        self.ctx = ctx = c.c_void_p()
        self.mem = c.CDLL("msvcrt").malloc
        self.mem.restype = c.c_void_p
        self.ok(d.ADL2_Main_Control_Create(self.mem, 1, c.byref(ctx)))
        n = c.c_int()
        self.ok(d.ADL2_Adapter_NumberOfAdapters_Get(ctx, c.byref(n)))
        # Windows ADL AdapterInfo, monitor outputs may share a PCI device.
        buf = c.create_string_buffer(n.value * 1572)
        self.ok(d.ADL2_Adapter_AdapterInfo_Get(ctx, buf, c.sizeof(buf)))
        for i in range(n.value):
            offset = i * 1572
            if (
                struct.unpack_from("iiii", buf, offset + 264) == (BUS, 0, 0, 1002)
                and buf.raw[offset + 280 : offset + 536].split(b"\0")[0].decode()
                == NAME
            ):
                self.index = struct.unpack_from("i", buf, offset + 4)[0]
                break
        else:
            raise RuntimeError("AMD PCI device not found")

    def ok(self, code):
        if code != 0:
            raise RuntimeError(f"ADL status {code}")

    def read(self):
        used = c.c_int(-1)
        pm = (c.c_int * 513)(2052)
        self.ok(
            self.d.ADL2_Adapter_DedicatedVRAMUsage_Get(
                self.ctx, self.index, c.byref(used)
            )
        )
        self.ok(self.d.ADL2_New_QueryPMLogData_Get(self.ctx, self.index, c.byref(pm)))
        if not pm[17] or not 0 < pm[18] < 120 or used.value < 0:
            raise RuntimeError("No reliable telemetry")
        return {
            "time": time.time(),
            # ADL_PMLOG_SENSORS reports (supported, value) pairs after size.
            "gpu_pct": pm[40] if pm[39] else None,
            "vram_activity_pct": pm[42] if pm[41] else None,
            "vram_c": pm[20] if pm[19] else None,
            "fan_rpm": pm[30] if pm[29] else None,
            "gpu_mhz": pm[4] if pm[3] else None,
            "board_w": pm[148] if pm[147] else None,
            "used_mib": used.value,
            "free_mib": 16304 - used.value,
            "edge_c": pm[18],
            "hotspot_c": pm[56] if pm[55] else None,
        }

    def close(self):
        self.d.ADL2_Main_Control_Destroy(self.ctx)


def verify(n):
    import torch

    from spire1.devices import ALLOWED

    if (
        n != 1
        or ALLOWED != (0,)
        or not torch.version.hip
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("Expected one HIP device")
    p = torch.cuda.get_device_properties(0)
    if (p.name, p.pci_bus_id, p.pci_device_id) != (
        NAME,
        BUS,
        0,
    ) or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Unexpected GPU or no native BF16")
    free, total = torch.cuda.mem_get_info(0)
    print(torch.__version__, p, free // 2**20, total // 2**20, flush=True)
    if free < 5746 * 2**20 or total < 16304 * 2**20:
        raise RuntimeError("Insufficient VRAM")
