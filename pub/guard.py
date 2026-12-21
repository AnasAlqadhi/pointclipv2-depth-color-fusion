"""Keep publication-track jobs light on the teaching laptop: free-RAM check and below-normal priority (Windows).

Rule (practical/CLAUDE.md, memory 'dev laptop resources'): light jobs, below-normal priority, check free RAM.
"""
from __future__ import annotations

import ctypes
import os
import sys


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_gb() -> float:
    if os.name != "nt":
        with open("/proc/meminfo") as f:
            kv = {l.split(":")[0]: int(l.split()[1]) for l in f}
        return kv.get("MemAvailable", 0) / 1024 ** 2
    s = _MemStatus()
    s.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys / 1024 ** 3


def low_priority() -> None:
    if os.name == "nt":
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE      # 64-bit handle; the default int truncates it and the
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]  # call then fails silently (bug found 12 Dec)
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        BELOW_NORMAL = 0x00004000
        h = k32.GetCurrentProcess()
        if not k32.SetPriorityClass(h, BELOW_NORMAL) or k32.GetPriorityClass(h) != BELOW_NORMAL:
            print("[guard] WARNING: could not lower the priority", flush=True)
    else:
        os.nice(10)


def require(min_gb: float, what: str = "this job", override: bool = True) -> None:
    """Exit cleanly (code 3) if less than min_gb of RAM is free. Jobs are resumable, so just re-run later."""
    if override:
        min_gb = float(os.environ.get("PUB_MIN_FREE_GB", min_gb))  # override, e.g. when Anas says go with less RAM
    f = free_gb()
    if f < min_gb:
        print(f"[guard] only {f:.1f} GB RAM free, {what} needs {min_gb:.1f} GB. Close programs and re-run "
              f"(finished parts are cached).", flush=True)
        sys.exit(3)
    print(f"[guard] {f:.1f} GB RAM free (need {min_gb:.1f}); running at below-normal priority.", flush=True)
