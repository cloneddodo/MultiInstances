#!/usr/bin/env python3
"""Whole-card throughput by wall clock: requests completed per second and
answer tokens per second of real time, prompt reading included.

  python3 scripts/throughput.py [results/nvidia/nvidia-h100-pcie] [8192,1024]
"""
import glob
import json
import os
import statistics
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/nvidia/nvidia-h100-pcie"
LS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "8192,1024").split(",")]
MODES = ("process", "partition", "logical")

cells = {}
for f in glob.glob(os.path.join(ROOT, "*", "*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if d["config"].get("launch_failed"):
        continue
    k = (d["engine"], d["mode"], d["n"])
    if k not in cells or d["started_at"] > cells[k]["started_at"]:
        cells[k] = d


def wall_stats(run, L):
    its = [i for i in run["items"] if i["L"] == L and i["outcome"] == "answered" and i.get("started_at")]
    if not its:
        return None
    t0 = min(i["started_at"] for i in its)
    t1 = max(i["started_at"] + i["latency_ms"] / 1000 for i in its)
    wall = t1 - t0
    lat = sorted(i["latency_ms"] / 1000 for i in its)
    return {"req_s": len(its) / wall, "tok_s": sum(i["completion_tokens"] or 0 for i in its) / wall,
            "lat": lat[len(lat) // 2], "wall": wall}


for L in LS:
    print(f"\n== L = {L:,}: whole card, wall clock (prompt reading included)")
    print(f"  {'engine':6} {'mode':9} {'N':>2} {'req/s':>7} {'x N=1':>6} {'answer tok/s':>13} {'latency p50 s':>14}")
    for eng in ("llama", "vllm"):
        base = (cells.get((eng, "process", 1))
                or next((cells[k] for k in sorted(cells) if k[0] == eng and k[2] == 1), None))
        b = wall_stats(base, L) if base else None
        for mode in MODES:
            for n in sorted(n for (e, m, n) in cells if e == eng and m == mode):
                s = wall_stats(cells[(eng, mode, n)], L)
                if not s:
                    continue
                rel = f"{s['req_s'] / b['req_s']:.2f}" if b else "-"
                print(f"  {eng:6} {mode:9} {n:>2} {s['req_s']:>7.2f} {rel:>6} {s['tok_s']:>13.0f} {s['lat']:>14.2f}")
