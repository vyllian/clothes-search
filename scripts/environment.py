"""Hardware and library versions for evaluation/benchmark reports."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata

PACKAGES = ["torch", "torchvision", "open_clip_torch", "ultralytics", "qdrant-client", "numpy", "pillow", "fastapi"]


def _windows_hw() -> dict:
    cmd = (
        "$c=Get-CimInstance Win32_Processor | Select-Object -First 1;"
        "$m=Get-CimInstance Win32_ComputerSystem;"
        "Write-Output $c.Name; Write-Output $c.NumberOfCores; Write-Output $c.NumberOfLogicalProcessors;"
        "Write-Output ([math]::Round($m.TotalPhysicalMemory/1GB,1))"
    )
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30)
    name, cores, threads, ram = (out.stdout.strip().splitlines() + ["", "", "", ""])[:4]
    return {"cpu": name.strip(), "cpu_cores": cores.strip(), "cpu_threads": threads.strip(), "ram_gb": ram.strip()}


def hardware() -> dict:
    info = {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "cpu": platform.processor(),
            "cpu_threads": os.cpu_count()}
    try:
        if platform.system() == "Windows":
            info.update(_windows_hw())
    except Exception:  # noqa: BLE001 - report what we can
        pass
    try:
        import torch

        info["torch_threads"] = torch.get_num_threads()
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return info


def versions(qdrant_url: str | None = None) -> dict:
    v = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            v[p] = None
    if qdrant_url:
        try:
            import httpx

            v["qdrant_server"] = httpx.get(qdrant_url, timeout=5).json().get("version")
        except Exception:  # noqa: BLE001
            v["qdrant_server"] = None
    return v
