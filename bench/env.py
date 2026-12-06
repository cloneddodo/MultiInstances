"""Environment capture, written into every results file so a reader can
tell exactly what produced a number. Best-effort everywhere: a missing
tool yields null, never an exception."""
from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def _run(cmd: list[str], timeout: int = 15) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout.strip()
    except Exception:
        return ""


SYSFS_DRM = Path("/sys/class/drm")


def amd_sysfs_devices(root: Path = SYSFS_DRM) -> list[Path]:
    """/sys/class/drm/cardN/device for every AMD (vendor 0x1002) GPU."""
    devs = []
    for card in sorted(root.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        try:
            if (dev / "vendor").read_text().strip().lower() == "0x1002":
                devs.append(dev)
        except OSError:
            continue
    return devs


def detect_vendor() -> str:
    if shutil.which("nvidia-smi"):
        return "nvidia"
    if shutil.which("amd-smi") or shutil.which("rocm-smi") or amd_sysfs_devices():
        return "amd"
    return "none"


def nvidia_gpus() -> list[dict]:
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,uuid,driver_version",
                "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        gpus.append({"index": int(parts[0]), "name": parts[1],
                     "vram_mb": float(parts[2]), "uuid": parts[3],
                     "driver": parts[4]})
    return gpus


def nvidia_mig_devices() -> list[str]:
    """MIG device UUIDs as reported by `nvidia-smi -L` (empty if MIG is off)."""
    out = _run(["nvidia-smi", "-L"])
    return re.findall(r"\(UUID:\s*(MIG-[0-9a-fA-F-]+)\)", out)


def nvidia_mig_profiles() -> list[str]:
    """MIG profile name per MIG device, in `nvidia-smi -L` order (e.g. 1g.10gb)."""
    out = _run(["nvidia-smi", "-L"])
    return re.findall(r"MIG\s+(\S+)\s+Device\s+\d+:", out)


def nvidia_cuda_version() -> str | None:
    m = re.search(r"CUDA Version:\s*([\d.]+)", _run(["nvidia-smi"]))
    return m.group(1) if m else None


def amd_gpus() -> list[dict]:
    """rocm-smi JSON keys vary by ROCm release; keep the raw card dict too."""
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram",
                "--showdriverversion", "--json"])
    gpus = []
    try:
        data = json.loads(out) if out else {}
    except json.JSONDecodeError:
        data = {}
    for key, card in data.items():
        if not isinstance(card, dict) or not key.lower().startswith("card"):
            continue
        name = (card.get("Card Series") or card.get("Card series")
                or card.get("Card Model") or card.get("Card model") or "AMD GPU")
        vram_b = card.get("VRAM Total Memory (B)")
        try:
            vram_mb = round(float(vram_b) / (1024 * 1024), 1) if vram_b else None
        except ValueError:
            vram_mb = None
        gpus.append({"index": int(re.sub(r"\D", "", key) or 0), "name": str(name),
                     "vram_mb": vram_mb, "driver": card.get("Driver version"),
                     "raw": card})
    return gpus


def _torch_names() -> list[str]:
    """Device names via torch, if a ROCm/CUDA torch is importable (slow, one-off)."""
    try:
        import torch  # optional
        if torch.cuda.is_available():
            return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return []


def amd_sysfs_gpus(root: Path = SYSFS_DRM) -> list[dict]:
    """sysfs path (e.g. Radeon RX cards): no rocm-smi needed. Name from sysfs product_name,
    else torch, else lspci."""
    devs = amd_sysfs_devices(root)
    if not devs:
        return []
    names = _torch_names()
    lspci = _run(["lspci", "-d", "1002:", "-nn"])
    driver = Path("/sys/module/amdgpu/version")
    gpus = []
    for i, dev in enumerate(devs):
        name = None
        pn = dev / "product_name"
        if pn.exists():
            name = pn.read_text().strip() or None
        if not name and i < len(names):
            name = names[i]
        if not name:
            m = re.search(r"\[(Radeon[^\]]+)\]", lspci)
            name = m.group(1) if m else "AMD GPU"
        try:
            vram_mb = round(int((dev / "mem_info_vram_total").read_text()) / (1024 * 1024), 1)
        except (OSError, ValueError):
            vram_mb = None
        gpus.append({"index": i, "name": name, "vram_mb": vram_mb,
                     "driver": driver.read_text().strip() if driver.exists() else None,
                     "sysfs": str(dev)})
    return gpus


def rocm_version() -> str | None:
    p = Path("/opt/rocm/.info/version")
    if p.exists():
        return p.read_text().strip()
    out = _run(["hipconfig", "--version"])
    if out:
        return out
    try:
        import torch  # optional
        return f"torch hip {torch.version.hip}" if torch.version.hip else None
    except Exception:
        return None


def amd_partition() -> dict | None:
    out = _run(["amd-smi", "static", "--partition", "--json"])
    if not out:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"raw": out[:2000]}


def engine_version(engine: str | None) -> str | None:
    if engine == "vllm":
        try:
            return metadata.version("vllm")
        except metadata.PackageNotFoundError:
            return None
    if engine == "llama":
        out = _run(["llama-server", "--version"])
        return out.splitlines()[0] if out else None
    return None


def git_hash(repo: str | Path | None) -> str | None:
    if not repo:
        return None
    out = _run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
    return out or None


def capture(engine: str | None = None, repo: str | Path | None = None) -> dict:
    vendor = detect_vendor()
    env = {
        "vendor": vendor,
        "gpus": [],
        "mig_devices": [],
        "amd_partition": None,
        "cuda_version": None,
        "rocm_version": None,
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "engine": engine,
        "engine_version": engine_version(engine),
        "harness_git": git_hash(repo),
    }
    if vendor == "nvidia":
        env["gpus"] = nvidia_gpus()
        env["mig_devices"] = nvidia_mig_devices()
        env["mig_profiles"] = nvidia_mig_profiles()
        env["cuda_version"] = nvidia_cuda_version()
    elif vendor == "amd":
        env["gpus"] = amd_gpus() if shutil.which("rocm-smi") else []
        if not env["gpus"]:
            env["gpus"] = amd_sysfs_gpus()
        env["rocm_version"] = rocm_version()
        env["amd_partition"] = amd_partition() if shutil.which("amd-smi") else None
    return env
