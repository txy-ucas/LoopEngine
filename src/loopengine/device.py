"""Apple silicon device probe."""

from __future__ import annotations

import platform
import subprocess

import mlx.core as mx


def _sysctl(name: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def device_report() -> dict:
    mem = _sysctl("hw.memsize")
    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "macos": platform.mac_ver()[0],
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cpu_count": int(_sysctl("hw.ncpu") or 0),
        "memory_bytes": int(mem) if mem.isdigit() else 0,
        "mlx": mx.__version__,
        "metal": bool(mx.metal.is_available()),
        "default_device": str(mx.default_device()),
    }


def memory_bytes() -> int:
    report = device_report()
    return int(report["memory_bytes"])
