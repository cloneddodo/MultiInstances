"""VRAM accounting: where each instance's GPU memory goes.

Sources, in order of preference:
  * the engine's own start-up report (vLLM always prints it; llama.cpp prints
    its buffer sizes only at log verbosity >= 5, which `bench memory` sets);
  * NVIDIA's per-process figure (`nvidia-smi --query-compute-apps`), which
    includes what the engine does not itemise (CUDA context, allocator slack).

Categories, all in MiB per instance:
  weights   model weights resident on the GPU
  kv        KV-cache allocation
  working   everything else the engine holds on the GPU: compute/activation
            buffers, CUDA graphs, non-torch memory, and (when the per-process
            figure is known) the CUDA context and allocator overhead
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

GIB = 1024.0  # MiB per GiB

_HOST = re.compile(r"CPU|Host", re.I)


def _f(x) -> float | None:
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def parse_llama(text: str) -> dict | None:
    """llama.cpp (`-lv 5`). The first pass is a dry run that prints 0.00 MiB
    sizes; the real allocation follows, so the last non-zero value wins."""
    def by_device(pattern: str) -> dict:
        d: dict = {}
        for dev, val in re.findall(pattern, text):
            v = float(val)
            if v > 0 or dev not in d:
                d[dev] = v
        return d

    model = by_device(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB")
    kv = by_device(r"llama_kv_cache:\s+(\S+) KV buffer size =\s+([\d.]+) MiB")
    comp = by_device(r"sched_reserve:\s+(\S+) compute buffer size =\s+([\d.]+) MiB")
    outb = by_device(r"llama_context:\s+(\S+)\s+output buffer size =\s+([\d.]+) MiB")
    gpu = lambda d: round(sum(v for k, v in d.items() if not _HOST.search(k)), 2)
    host = lambda d: round(sum(v for k, v in d.items() if _HOST.search(k)), 2)
    if not model or gpu(model) == 0:
        return None
    cells = re.findall(r"llama_kv_cache: size =\s+[\d.]+ MiB \(\s*(\d+) cells,\s*\d+ layers,\s*(\d+)/\d+ seqs", text)
    kv_tokens, seqs = (int(cells[-1][0]), int(cells[-1][1])) if cells else (None, None)
    return {
        "engine": "llama",
        "source": "llama.cpp start-up log",
        "weights_mib": gpu(model),
        "kv_mib": gpu(kv),
        "working_mib": round(gpu(comp) + gpu(outb), 2),
        "kv_tokens": kv_tokens,
        "kv_seqs": seqs,
        "host_ram_mib": round(host(model) + host(comp) + host(outb), 2),
        "device_total_mib": None,
        "budget_mib": None,
    }


_VLLM_SUMMARY = re.compile(
    r"Free memory on device \(([\d.]+)/([\d.]+) GiB\) on startup\. Desired GPU memory utilization is "
    r"\(([\d.]+), ([\d.]+) GiB\)\. Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ non-torch\), "
    r"([\d.]+) GiB for peak activation, and ([\d.]+) GiB for CUDAGraph memory\..*?"
    r"Current kv cache memory in use is ([\d.]+) GiB")


def parse_vllm(text: str) -> dict | None:
    weights = re.findall(r"Model loading took ([\d.]+) GiB", text)
    summ = _VLLM_SUMMARY.findall(text)
    kvt = re.findall(r"GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
    if not weights:
        return None
    w = float(weights[-1]) * GIB
    out = {"engine": "vllm", "source": "vLLM start-up log", "weights_mib": round(w, 1),
           "kv_tokens": int(kvt[-1][0].replace(",", "")) if kvt else None,
           "max_concurrency": _f(kvt[-1][2]) if kvt else None,
           "concurrency_tokens": int(kvt[-1][1].replace(",", "")) if kvt else None,
           "host_ram_mib": None}
    if summ:
        free, total, util, budget, consumed, act, graph, kv = (float(x) for x in summ[-1])
        out.update(device_total_mib=round(total * GIB, 1), budget_mib=round(budget * GIB, 1), utilization=util,
                   kv_mib=round(kv * GIB, 1),
                   working_mib=round((consumed * GIB - w) + act * GIB + graph * GIB, 1))
    else:
        avail = re.findall(r"Available KV cache memory: ([\d.]+) GiB", text)
        out.update(device_total_mib=None, budget_mib=None, utilization=None,
                   kv_mib=round(float(avail[-1]) * GIB, 1) if avail else None, working_mib=None)
    return out


def parse_log(engine: str, text: str) -> dict | None:
    return parse_llama(text) if engine == "llama" else parse_vllm(text)


def nvidia_process_memory() -> dict[int, float]:
    """pid -> MiB from nvidia-smi (empty if unavailable or not reported)."""
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        return {}
    res = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and _f(parts[1]) is not None:
            res[int(parts[0])] = _f(parts[1])
    return res


def nvidia_card_memory() -> tuple[float | None, float | None]:
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout.splitlines()
        used, total = (p.strip() for p in out[0].split(","))
        return _f(used), _f(total)
    except Exception:
        return None, None


def card_memory(vendor: str) -> tuple[float | None, float | None]:
    """(used, total) MiB for the whole card: nvidia-smi, or the amdgpu sysfs."""
    if vendor == "nvidia":
        return nvidia_card_memory()
    if vendor == "amd":
        from .env import amd_sysfs_devices
        for dev in amd_sysfs_devices():
            try:
                used = int((dev / "mem_info_vram_used").read_text()) / 2**20
                total = int((dev / "mem_info_vram_total").read_text()) / 2**20
                return round(used, 1), round(total, 1)
            except (OSError, ValueError):
                continue
    return None, None


def session_pids(leader: int) -> list[int]:
    """Processes in the session started by `leader` (engine children included)."""
    pids = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.getsid(int(d)) == leader:
                    pids.append(int(d))
            except (ProcessLookupError, PermissionError, OSError):
                continue
    return pids


def instance_record(spec, proc, engine: str, procmem: dict) -> dict:
    """Memory record for one launched instance."""
    try:
        text = open(spec.log_path, errors="replace").read()
    except OSError:
        text = ""
    parsed = parse_log(engine, text)
    proc_mib = None
    if proc is not None and procmem:
        mine = [procmem[p] for p in session_pids(proc.pid) if p in procmem]
        proc_mib = round(sum(mine), 1) if mine else None
    return {"index": spec.index, "device": spec.device, "mem_fraction": spec.mem_fraction,
            "max_num_seqs": spec.max_num_seqs, "log": os.path.basename(spec.log_path or ""),
            "parsed": parsed, "process_mib": proc_mib}


def summarise(rec: dict, card_total_mib: float | None, request_tokens: int = 8192) -> dict | None:
    """Card-level budget for one (mode, N) memory record: MiB and % of the card
    for weights, KV cache, working memory and memory nothing uses."""
    insts = [i for i in rec.get("instances", []) if i.get("parsed")]
    if not insts:
        return None
    total = card_total_mib or rec.get("card_total_mib")
    w = kv = wk = 0.0
    tokens = 0
    reqs = 0.0
    measured_working = True
    for i in insts:
        p = i["parsed"]
        iw, ikv = p.get("weights_mib") or 0, p.get("kv_mib") or 0
        iwk = p.get("working_mib") or 0
        if i.get("process_mib"):
            # NVIDIA's per-process figure is the truth for the total; whatever the
            # engine does not itemise (context, allocator slack) is working memory
            iwk = max(iwk, i["process_mib"] - iw - ikv)
        elif p.get("engine") == "llama":
            measured_working = False
        w, kv, wk = w + iw, kv + ikv, wk + iwk
        t = p.get("kv_tokens") or 0
        tokens += t
        if p.get("max_concurrency"):
            reqs += p["max_concurrency"]
        elif t:
            reqs += t / request_tokens
    other = 0.0
    before, after = rec.get("card_used_before_mib"), rec.get("card_used_mib")
    if before is not None and after is not None and total:
        # the card itself is the ground truth: what other programs held before we
        # started, and what our instances added beyond the buffers they itemise
        other = before
        unitemised = (after - before) - (w + kv + wk)
        if unitemised > 0:
            wk += unitemised
        measured_working = True
    out = {"instances": len(insts), "weights_mib": round(w, 1), "kv_mib": round(kv, 1),
           "working_mib": round(wk, 1), "other_mib": round(other, 1), "kv_tokens": tokens,
           "requests_8k": round(reqs, 2), "card_total_mib": total,
           "working_includes_context": measured_working,
           "card_measured": before is not None and after is not None,
           "engine_source": insts[0]["parsed"].get("source")}
    if total:
        used = w + kv + wk + other
        out.update(free_mib=round(total - used, 1),
                   pct={k: round(100 * v / total, 1) for k, v in
                        (("weights", w), ("kv", kv), ("working", wk), ("other", other),
                         ("free", total - used))})
    return out
