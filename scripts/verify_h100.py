#!/usr/bin/env python3
"""End-of-session check for an H100 sweep: is everything here, and is
anything worth re-running while the machine is still set up?

  python3 scripts/verify_h100.py [results/nvidia/nvidia-h100-pcie]
"""
import glob
import json
import os
import statistics
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/nvidia/nvidia-h100-pcie"
EXPECT = {"process": range(1, 8), "logical": range(1, 8), "partition": range(1, 8)}
FIELDS3 = ("r05", "r50", "r95")


def load():
    runs = []
    for f in glob.glob(os.path.join(ROOT, "*", "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        d["_file"] = os.path.basename(f)
        runs.append(d)
    return runs


def latest(runs):
    cells = {}
    for r in runs:
        k = (r["engine"], r["mode"], r["n"])
        if k not in cells or r["started_at"] > cells[k]["started_at"]:
            cells[k] = r
    return cells


def label(r):
    if r is None:
        return "missing"
    if r["config"].get("launch_failed"):
        return "DID NOT START"
    c = (r["env"].get("container") or {}).get("image")
    return f"{len(r['items'])} items" + (f" [{c.split(':')[-1]} container]" if c else "")


def pct(v):
    return "-" if v is None else f"{100 * v:.0f}%"


def per_L(r):
    out = {}
    for L in sorted({i["L"] for i in r["items"]}):
        its = [i for i in r["items"] if i["L"] == L and i["outcome"] == "answered"]
        ttft = sorted(i["ttft_ms"] for i in its if i["ttft_ms"] is not None)
        tps = [i["completion_tokens"] / ((i["latency_ms"] - i["ttft_ms"]) / 1000) for i in its
               if i.get("completion_tokens") and i.get("latency_ms") and i.get("ttft_ms") is not None
               and i["latency_ms"] > i["ttft_ms"]]
        rec = [statistics.fmean(1 if i["fields"].get(f) else 0 for f in FIELDS3) for i in its]
        out[L] = {"n": len(its), "ttft": ttft[len(ttft) // 2] if ttft else None,
                  "tps": statistics.fmean(tps) if tps else None,
                  "recall": statistics.fmean(rec) if rec else None}
    return out


def same_outputs(a, b):
    """Share of items (stream 0) with identical prompts whose outputs match, per L."""
    ia = {(i["item_id"]): i for i in a["items"] if i["stream"] == 0 and i["outcome"] == "answered"}
    res = {}
    for i in b["items"]:
        j = ia.get(i["item_id"])
        if i["stream"] != 0 or i["outcome"] != "answered" or j is None:
            continue
        if i.get("prompt_sha1") and j.get("prompt_sha1") and i["prompt_sha1"] != j["prompt_sha1"]:
            continue
        res.setdefault(i["L"], []).append(i["output_sha1"] == j["output_sha1"])
    return {L: sum(v) / len(v) for L, v in res.items() if v}


runs = load()
if not runs:
    sys.exit(f"no results under {ROOT}")
cells = latest(runs)
problems = []

print(f"== 1. completeness ({ROOT})")
present = {r["mode"] for r in runs}
for eng in ("llama", "vllm"):
    for mode, ns in EXPECT.items():
        if mode not in present:
            print(f"  {eng:5} {mode:9} (no {mode} runs in this folder)")
            continue
        row = []
        for n in ns:
            lab = label(cells.get((eng, mode, n)))
            if lab in ("missing", "DID NOT START"):
                problems.append(f"{eng} {mode} N={n}: {lab}")
            row.append(f"N={n}: {lab}")
        print(f"  {eng:5} {mode:9} " + " | ".join(row))

print("\n== 2. vLLM build check: partition N=1 (container) vs process N=1 (bare metal)")
pa, pr = cells.get(("vllm", "partition", 1)), cells.get(("vllm", "process", 1))
if pa and pr and not pa["config"].get("launch_failed"):
    print(f"  container: {(pa['env'].get('container') or {}).get('image', 'bare metal')}   "
          f"bare metal: vllm {pr['env'].get('engine_version')}")
    sa, sb, same = per_L(pa), per_L(pr), same_outputs(pr, pa)
    print(f"  {'L':>6}  {'same text':>9}  {'recall c/b':>11}  {'TTFT ms c/b':>13}  {'tok/s c/b':>11}")
    worst = 1.0
    for L in sorted(sa):
        a, b = sa[L], sb.get(L, {})
        s = same.get(L)
        worst = min(worst, s if s is not None else 0)
        f = lambda x, k: "-" if x.get(k) is None else f"{x[k]:.0f}"
        print(f"  {L:>6}  {pct(s):>9}  {pct(a['recall']):>5}/{pct(b.get('recall')):<5}  "
              f"{f(a, 'ttft'):>6}/{f(b, 'ttft'):<6}  {f(a, 'tps'):>5}/{f(b, 'tps'):<5}")
    ttft_ratio = statistics.fmean(sa[L]["ttft"] / sb[L]["ttft"] for L in sa
                                  if sa[L]["ttft"] and sb.get(L, {}).get("ttft"))
    print(f"  -> answers identical: worst {pct(worst)}; container TTFT is {ttft_ratio:.2f}x bare metal")
    if worst < 0.8 or not 0.8 < ttft_ratio < 1.25:
        problems.append("container build differs materially from bare metal: consider re-running "
                        "vLLM process+logical in the same container image")
elif "process" in present:
    problems.append("vLLM partition N=1 or process N=1 missing: build check impossible")
else:
    print("  (no process runs in this folder: skipped)")

print("\n== 3. orphan check: llama process N=1-3, earlier vs later run (TTFT p50 ms at each L)")
for n in (1, 2, 3):
    pair = sorted([r for r in runs if r["engine"] == "llama" and r["mode"] == "process"
                   and r["n"] == n and not r["config"].get("launch_failed")],
                  key=lambda r: r["started_at"])
    if len(pair) < 2:
        print(f"  N={n}: only one run, nothing to compare")
        continue
    a, b = per_L(pair[0]), per_L(pair[-1])
    ratios = [b[L]["ttft"] / a[L]["ttft"] for L in a if a[L]["ttft"] and b.get(L, {}).get("ttft")]
    same = same_outputs(pair[0], pair[-1])
    print(f"  N={n}: later/earlier TTFT ratio {min(ratios):.2f}-{max(ratios):.2f}; "
          f"answers identical {pct(min(same.values()) if same else None)}")
    if ratios and max(abs(x - 1) for x in ratios) > 0.15:
        problems.append(f"llama process N={n}: timings moved >15% between runs (orphans?)")

print("\n== verdict")
if problems:
    print("  CHECK BEFORE ENDING THE SESSION:")
    for p in problems:
        print(f"   - {p}")
else:
    print("  everything present and consistent")
