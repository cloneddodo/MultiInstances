"""1 Hz GPU telemetry during a run: utilisation, memory, power, temperature,
clocks. NVIDIA via nvidia-smi query; AMD via rocm-smi JSON (keys differ by
ROCm release, so the raw card dict is kept)."""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path

from .env import amd_sysfs_devices


def _run(cmd: list[str], timeout: int = 10) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:
        return ""


def _f(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def sample_once(vendor: str) -> list[dict]:
    t = round(time.time(), 2)
    if vendor == "nvidia":
        out = _run(["nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,power.draw,"
                    "temperature.gpu,clocks.sm",
                    "--format=csv,noheader,nounits"])
        rows = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            rows.append({"t": t, "gpu": int(parts[0]), "util_pct": _f(parts[1]),
                         "mem_used_mb": _f(parts[2]), "power_w": _f(parts[3]),
                         "temp_c": _f(parts[4]), "sm_clock_mhz": _f(parts[5])})
        return rows
    if vendor == "amd":
        rows = amd_sysfs_sample(t)
        if rows:
            return rows
        out = _run(["rocm-smi", "--showuse", "--showmemuse", "--showpower",
                    "--showtemp", "--showclocks", "--json"])
        try:
            data = json.loads(out) if out.strip() else {}
        except json.JSONDecodeError:
            return []
        rows = []
        for key, card in data.items():
            if not isinstance(card, dict) or not key.lower().startswith("card"):
                continue
            rows.append({
                "t": t, "gpu": key,
                "util_pct": _f(card.get("GPU use (%)")),
                "vram_pct": _f(card.get("GPU Memory Allocated (VRAM%)")),
                "power_w": _f(card.get("Average Graphics Package Power (W)")
                              or card.get("Current Socket Graphics Package Power (W)")),
                "temp_c": _f(card.get("Temperature (Sensor edge) (C)")
                             or card.get("Temperature (Sensor junction) (C)")),
                "raw": card,
            })
        return rows
    return []


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def amd_sysfs_sample(t: float, root: Path | None = None) -> list[dict]:
    """amdgpu sysfs: works on Radeon and Instinct cards, no rocm-smi."""
    rows = []
    for i, dev in enumerate(amd_sysfs_devices(root) if root else amd_sysfs_devices()):
        hw = next(iter((dev / "hwmon").glob("hwmon*")), None) if (dev / "hwmon").exists() else None
        power_uw = (_read(hw / "power1_average") or _read(hw / "power1_input")) if hw else None
        temp_mc = (_read(hw / "temp1_input")) if hw else None
        freq_hz = (_read(hw / "freq1_input")) if hw else None
        used_b = _read(dev / "mem_info_vram_used")
        busy = _read(dev / "gpu_busy_percent")
        rows.append({
            "t": t, "gpu": i,
            "util_pct": _f(busy),
            "mem_used_mb": round(int(used_b) / (1024 * 1024), 1) if used_b and used_b.isdigit() else None,
            "power_w": round(int(power_uw) / 1e6, 1) if power_uw and power_uw.isdigit() else None,
            "temp_c": round(int(temp_mc) / 1000, 1) if temp_mc and temp_mc.lstrip("-").isdigit() else None,
            "sm_clock_mhz": round(int(freq_hz) / 1e6) if freq_hz and freq_hz.isdigit() else None,
        })
    return rows


class Sampler(threading.Thread):
    def __init__(self, vendor: str, interval: float = 1.0):
        super().__init__(daemon=True)
        self.vendor = vendor
        self.interval = interval
        self.rows: list[dict] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.rows.extend(sample_once(self.vendor))
            self._halt.wait(self.interval)

    def stop(self) -> None:
        self._halt.set()
        if self.ident is not None:      # only started threads can be joined
            self.join(timeout=5)
