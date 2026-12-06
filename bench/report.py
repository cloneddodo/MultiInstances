"""bench report: merge every results JSON into one self-contained HTML.

House style: dark default, print flips to light, every colour a CSS token
so the charts re-theme; a light/dark toggle for screen reading; controlled
document header (doc ID, revision, status, date). No external resources.

Series colour per mode is fixed so charts read the same across the whole
document: process = accent, partition = info, logical = warn.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import statistics
from pathlib import Path

from .probe import FIELDS

MODE_COLOUR = {"process": "var(--accent)", "partition": "var(--info)", "logical": "var(--warn)"}
MODE_ORDER = ("process", "partition", "logical")
RECALL = ("r05", "r50", "r95")


# ----------------------------------------------------------------- loading

def load_runs(root: Path) -> list[dict]:
    runs = []
    for p in sorted(root.rglob("*.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("schema_version") and "items" in d:
            d["_path"] = str(p)
            runs.append(d)
    return runs


def group_key(run: dict) -> tuple:
    gpus = run["env"].get("gpus") or [{}]
    return (run["env"].get("vendor"), gpus[0].get("name", "?"), run["engine"],
            run["model"].get("id"), run["config"].get("pinned", {}).get("max_model_len"))


def latest_per_cell(runs: list[dict]) -> dict:
    """(mode, n) -> most recent run; sequential controls kept apart."""
    cells: dict = {}
    for r in runs:
        key = (r["mode"], r["n"], bool(r.get("sequential_control")))
        if key not in cells or r["started_at"] > cells[key]["started_at"]:
            cells[key] = r
    return cells


# --------------------------------------------------------------- metrics

def cell_metrics(run: dict) -> dict:
    """Per L: accuracy means, failure rate, latency, throughput."""
    out = {}
    if run["config"].get("launch_failed"):
        per = run["config"]["probe"].get("items_per_cell") or 0
        for L in run["config"]["probe"].get("lengths") or []:
            out[L] = {"n_items": per * run["n"], "answered": 0, "fail_rate": 1.0,
                      "capacity": per * run["n"], "truncated": 0,
                      "accuracy": {f: None for f in FIELDS}, "recall_mean": None,
                      "ttft_p50": None, "ttft_p95": None, "latency_p50": None,
                      "decode_tps": None, "aggregate_tps": None, "prompt_tokens_max": None,
                      "req_s": None, "launch_failed": True}
        return out
    by_L: dict = {}
    for it in run["items"]:
        by_L.setdefault(it["L"], []).append(it)
    for L, items in sorted(by_L.items()):
        answered = [i for i in items if i["outcome"] == "answered"]
        acc = {}
        for f in FIELDS:
            vals = [i["fields"].get(f) for i in answered]
            acc[f] = sum(1 for v in vals if v) / len(vals) if vals else None
        rec = [acc[f] for f in RECALL if acc[f] is not None]
        starts = [i["started_at"] for i in items if i.get("started_at")]
        ends = [i["started_at"] + (i["latency_ms"] or 0) / 1000 for i in items if i.get("started_at")]
        wall = (max(ends) - min(starts)) if starts else None
        ctoks = sum(i["completion_tokens"] or 0 for i in answered)
        # whole-card throughput by wall clock over the answered requests, prompt
        # reading included (the honest measure; N x per-stream speed is not)
        ans_t = [i for i in answered if i.get("started_at")]
        a_wall = ((max(i["started_at"] + (i["latency_ms"] or 0) / 1000 for i in ans_t)
                   - min(i["started_at"] for i in ans_t)) if ans_t else None)
        tps = []
        for i in answered:
            if i["completion_tokens"] and i["latency_ms"] and i["ttft_ms"] is not None:
                d = (i["latency_ms"] - i["ttft_ms"]) / 1000
                if d > 0:
                    tps.append(i["completion_tokens"] / d)
        out[L] = {
            "n_items": len(items),
            "answered": len(answered),
            "fail_rate": 1 - len(answered) / len(items) if items else None,
            "capacity": sum(1 for i in items if i["outcome"] == "rejected_capacity"),
            "truncated": sum(1 for i in answered if i.get("truncated")),
            "accuracy": acc,
            "recall_mean": statistics.fmean(rec) if rec else None,
            "ttft_p50": _pctl([i["ttft_ms"] for i in answered], 0.5),
            "ttft_p95": _pctl([i["ttft_ms"] for i in answered], 0.95),
            "latency_p50": _pctl([i["latency_ms"] for i in answered], 0.5),
            "decode_tps": statistics.fmean(tps) if tps else None,
            "aggregate_tps": (ctoks / a_wall) if a_wall else None,
            "req_s": (len(ans_t) / a_wall) if a_wall else None,
            "prompt_tokens_max": max((i["prompt_tokens"] or 0) for i in items) if items else None,
        }
    return out


def determinism(run: dict, baseline: dict | None) -> dict:
    """Per L: share of (item, stream) outputs identical to the N=1 output.
    Only pairs with the same prompt are compared (prompt hashes when both
    runs recorded them, else the recorded token-estimator setting)."""
    if not baseline or run is baseline:
        return {}
    same_est = (run["config"]["probe"].get("token_estimator")
                == baseline["config"]["probe"].get("token_estimator"))
    base = {i["item_id"]: i for i in baseline["items"] if i["outcome"] == "answered"}
    by_L: dict = {}
    for i in run["items"]:
        b = base.get(i["item_id"])
        if i["outcome"] != "answered" or b is None:
            continue
        if i.get("prompt_sha1") and b.get("prompt_sha1"):
            if i["prompt_sha1"] != b["prompt_sha1"]:
                continue
        elif not same_est:
            continue
        by_L.setdefault(i["L"], []).append(i["output_sha1"] == b["output_sha1"])
    return {L: sum(v) / len(v) for L, v in by_L.items() if v}


def telemetry_stats(run: dict) -> dict:
    rows = run.get("telemetry") or []
    mem = [r.get("mem_used_mb") for r in rows if r.get("mem_used_mb") is not None]
    pw = [r.get("power_w") for r in rows if r.get("power_w") is not None]
    temp = [r.get("temp_c") for r in rows if r.get("temp_c") is not None]
    util = [r.get("util_pct") for r in rows if r.get("util_pct") is not None]
    return {
        "samples": len(rows),
        "vram_max_gb": max(mem) / 1024 if mem else None,
        "power_mean_w": statistics.fmean(pw) if pw else None,
        "temp_max_c": max(temp) if temp else None,
        "util_mean_pct": statistics.fmean(util) if util else None,
    }


def _pctl(values, p):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


# ---------------------------------------------------------------- charts

def _fmt(v, kind):
    if v is None:
        return "–"
    if kind == "pct":
        return f"{100 * v:.0f}%"
    if kind == "ms":
        return f"{v:,.0f}"
    if kind == "gb":
        return f"{v:.1f}"
    if kind == "s":
        return f"{v:.1f}"
    if kind == "r":
        return f"{v:.2f}"
    if kind == "x":
        return f"{v:.2f}×"
    return f"{v:,.0f}"


def _nice(v: float) -> float:
    """Round up to 1, 2, 2.5, 5 x 10^k for tidy axis maxima."""
    import math
    if v <= 0:
        return 1.0
    exp = math.floor(math.log10(v))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * 10 ** exp >= v:
            return m * 10 ** exp
    return 10 ** (exp + 1)


def chart(panels: list[tuple[str, dict]], ylabel: str, y_max: float | None,
          kind: str, idx: int, caption: str, n_max: int) -> str:
    """Small multiples: one panel per entry, each panel {mode: [(N, y)]}."""
    k = max(1, len(panels))
    W, H = 900, 250
    left, right, top, bottom = 56, 14, 36, 34
    gap = 18
    pw = (W - left - right - gap * (k - 1)) / k
    ys = [y for _, s in panels for pts in s.values() for _, y in pts if y is not None]
    ymax = y_max if y_max is not None else (_nice(max(ys) * 1.05) if ys and max(ys) > 0 else 1)
    ph = H - top - bottom
    plot_top, plot_bot = top + 30, top + ph - 10          # title band above the plot
    plot_h = plot_bot - plot_top
    svg = [f'<svg viewBox="0 0 {W} {H}" font-family="inherit" xmlns="http://www.w3.org/2000/svg">']
    svg.append(f'<text x="{left}" y="18" font-size="12" fill="var(--text-dim)">{html.escape(ylabel)} · x axis: N instances</text>')
    lx = W - right - 8
    for mode in reversed(MODE_ORDER):
        if any(mode in s for _, s in panels):
            lw = 7 * len(mode) + 26
            lx -= lw
            svg.append(f'<line x1="{lx}" y1="14" x2="{lx + 14}" y2="14" stroke="{MODE_COLOUR[mode]}" stroke-width="2.5"/>')
            svg.append(f'<text x="{lx + 18}" y="18" font-size="12" fill="var(--text-dim)">{mode}</text>')

    def xpos(x0, n):
        return x0 + 12 + (pw - 24) * (n - 1) / max(1, n_max - 1)

    for pi, (label, series) in enumerate(panels):
        x0 = left + pi * (pw + gap)
        svg.append(f'<rect x="{x0:.1f}" y="{top}" width="{pw:.1f}" height="{ph}" rx="6" fill="var(--surface-2)" stroke="var(--border)"/>')
        svg.append(f'<text x="{x0 + pw / 2:.1f}" y="{top + 18}" text-anchor="middle" font-size="12" fill="var(--text)">{html.escape(label)}</text>')
        for frac in (0.0, 0.5, 1.0):
            gy = plot_bot - frac * plot_h
            svg.append(f'<line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x0 + pw:.1f}" y2="{gy:.1f}" stroke="var(--border)" stroke-width="0.6"/>')
            if pi == 0:
                svg.append(f'<text x="{left - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="var(--text-dim)">{_fmt(frac * ymax, kind)}</text>')
        for n in range(1, n_max + 1):
            svg.append(f'<text x="{xpos(x0, n):.1f}" y="{H - 12}" text-anchor="middle" font-size="11" fill="var(--text-dim)">{n}</text>')
        for mode in MODE_ORDER:
            pts = sorted(p for p in series.get(mode, []) if p[1] is not None)
            if not pts:
                continue
            coords = [(xpos(x0, n), plot_bot - plot_h * min(y, ymax) / ymax) for n, y in pts]
            for (n1, _), (n2, _), (xa, ya), (xb, yb) in zip(pts, pts[1:], coords, coords[1:]):
                dash = ' stroke-dasharray="5 4"' if n2 - n1 > 1 else ""
                svg.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" '
                           f'stroke="{MODE_COLOUR[mode]}" stroke-width="2"{dash}/>')
            for x, y in coords:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{MODE_COLOUR[mode]}"/>')
    svg.append("</svg>")
    return (f'<figure>{"".join(svg)}<figcaption>Figure {idx} — {html.escape(caption)}</figcaption></figure>')


def bar_chart(panels: list[tuple[str, list[tuple[int, float | None]], str]], idx: int,
              caption: str, n_max: int, colour: str) -> str:
    """Simple bars: x = N instances, y = one performance number per panel.
    panels: (label, [(N, value)], kind)"""
    k = max(1, len(panels))
    W, H = 900, 260
    left, right, top, bottom = 24, 14, 30, 34
    gap = 22
    pw = (W - left - right - gap * (k - 1)) / k
    ph = H - top - bottom
    plot_top, plot_bot = top + 30, top + ph - 10
    plot_h = plot_bot - plot_top
    svg = [f'<svg viewBox="0 0 {W} {H}" font-family="inherit" xmlns="http://www.w3.org/2000/svg">']
    svg.append(f'<text x="{left}" y="18" font-size="12" fill="var(--text-dim)">x axis: N instances · value on each bar</text>')
    for pi, (label, pts, kind) in enumerate(panels):
        x0 = left + pi * (pw + gap)
        vals = {n: v for n, v in pts if v is not None}
        ymax = _nice(max(vals.values()) * 1.15) if vals else 1
        svg.append(f'<rect x="{x0:.1f}" y="{top}" width="{pw:.1f}" height="{ph}" rx="6" fill="var(--surface-2)" stroke="var(--border)"/>')
        svg.append(f'<text x="{x0 + pw / 2:.1f}" y="{top + 18}" text-anchor="middle" font-size="12" fill="var(--text)">{html.escape(label)}</text>')
        svg.append(f'<line x1="{x0 + 8:.1f}" y1="{plot_bot}" x2="{x0 + pw - 8:.1f}" y2="{plot_bot}" stroke="var(--border)"/>')
        slot = (pw - 16) / n_max
        bw = slot * 0.62
        for n in range(1, n_max + 1):
            bx = x0 + 8 + (n - 1) * slot + (slot - bw) / 2
            svg.append(f'<text x="{bx + bw / 2:.1f}" y="{H - 12}" text-anchor="middle" font-size="11" fill="var(--text-dim)">{n}</text>')
            v = vals.get(n)
            if v is None:
                svg.append(f'<text x="{bx + bw / 2:.1f}" y="{plot_bot - 6:.1f}" text-anchor="middle" font-size="10" '
                           f'fill="var(--text-dim)" font-style="italic">n/a</text>')
                continue
            bh = plot_h * min(v, ymax) / ymax
            svg.append(f'<rect x="{bx:.1f}" y="{plot_bot - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{colour}"/>')
            svg.append(f'<text x="{bx + bw / 2:.1f}" y="{plot_bot - bh - 4:.1f}" text-anchor="middle" font-size="10" fill="var(--text)">{_fmt(v, kind)}</text>')
    svg.append("</svg>")
    return f'<figure>{"".join(svg)}<figcaption>Figure {idx} — {html.escape(caption)}</figcaption></figure>'


MODE_BLURB = {
    "process": "N separate server programs on one GPU, each holding its own copy of the model, sharing the card by taking turns.",
    "partition": "The GPU cut by hardware into N slices (NVIDIA MIG, AMD MI300 CPX), one server per slice, each with a fixed share of compute and memory.",
    "logical": "One server program holding one copy of the model, answering N streams at once in a single batch from one shared memory pool.",
}


SERIES_COLOURS = ("var(--accent)", "var(--info)", "var(--ok)", "var(--warn)",
                  "var(--risk)", "var(--text-dim)")
ENGINE_NAME = {"llama": "llama.cpp", "vllm": "vLLM"}


def grouped_bars(categories: list[str], series: list[tuple[str, list]], ylabel: str,
                 kind: str, idx: int, caption: str, ref: float | None = None,
                 ref_label: str = "") -> str:
    """Infographic: one group of bars per category, one bar per series, value
    printed on each bar, optional dashed reference line (e.g. 1.0 = one instance)."""
    W, H = 900, 340
    left, right, top, bottom = 56, 20, 46, 86
    ph = H - top - bottom
    vals = [v for _, vs in series for v in vs if v is not None]
    ymax = _nice(max(vals + ([ref] if ref else [])) * 1.15) if vals else 1
    k = len(series)
    gw = (W - left - right) / max(1, len(categories))
    bw = min(46, (gw - 30) / max(1, k))
    out = [f'<svg viewBox="0 0 {W} {H}" font-family="inherit" xmlns="http://www.w3.org/2000/svg">']
    labels: list[str] = []
    out.append(f'<text x="{left}" y="20" font-size="12" fill="var(--text-dim)">{html.escape(ylabel)}</text>')
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        gy = top + ph - frac * ph
        out.append(f'<line x1="{left}" y1="{gy:.1f}" x2="{W - right}" y2="{gy:.1f}" stroke="var(--border)" stroke-width="0.6"/>')
        out.append(f'<text x="{left - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="var(--text-dim)">{_fmt(frac * ymax, kind)}</text>')
    for ci, cat in enumerate(categories):
        gx = left + ci * gw
        x0 = gx + (gw - k * bw - (k - 1) * 4) / 2
        for si, (name, vs) in enumerate(series):
            v = vs[ci] if ci < len(vs) else None
            if v is None:
                continue
            bh = ph * min(v, ymax) / ymax
            bx = x0 + si * (bw + 4)
            col = SERIES_COLOURS[si % len(SERIES_COLOURS)]
            out.append(f'<rect x="{bx:.1f}" y="{top + ph - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lab = _fmt(v, kind)
            lw = 6.2 * len(lab) + 6
            ly = top + ph - bh - 5
            labels.append(f'<rect x="{bx + bw / 2 - lw / 2:.1f}" y="{ly - 11:.1f}" width="{lw:.1f}" height="14" rx="3" fill="var(--surface)" opacity="0.9"/>'
                          f'<text x="{bx + bw / 2:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="10" fill="var(--text)">{lab}</text>')
        out.append(f'<text x="{gx + gw / 2:.1f}" y="{top + ph + 18}" text-anchor="middle" font-size="12" fill="var(--text)">{html.escape(cat)}</text>')
    if ref is not None:
        ry = top + ph - ph * ref / ymax
        out.append(f'<line x1="{left}" y1="{ry:.1f}" x2="{W - right}" y2="{ry:.1f}" stroke="var(--text)" stroke-width="1.2" stroke-dasharray="6 4"/>')
    out.extend(labels)   # value labels last, on top of the reference line
    lx, ly = left, H - 30
    for si, (name, _) in enumerate(series):
        col = SERIES_COLOURS[si % len(SERIES_COLOURS)]
        out.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx + 18}" y="{ly}" font-size="12" fill="var(--text-dim)">{html.escape(name)}</text>')
        lx += 30 + 7 * len(name)
        if lx > W - 200 and si < len(series) - 1:
            lx, ly = left, ly + 18
    if ref is not None and ref_label:
        if lx > W - 200:
            lx, ly = left, ly + 18
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="var(--text)" stroke-width="1.2" stroke-dasharray="4 3"/>')
        out.append(f'<text x="{lx + 22}" y="{ly}" font-size="12" fill="var(--text-dim)">{html.escape(ref_label)}</text>')
    out.append("</svg>")
    return f'<figure>{"".join(out)}<figcaption>Figure {idx} — {html.escape(caption)}</figcaption></figure>'


def headline_data(runs: list[dict], Ls: list[int]) -> dict:
    """Per engine: latest run per (mode, N); at the largest N of each mode,
    wall-clock requests/s and the ratio to that engine's single instance."""
    by_engine: dict = {}
    for r in runs:
        if r["config"].get("launch_failed") or r.get("sequential_control"):
            continue
        cells = by_engine.setdefault(r["engine"], {})
        k = (r["mode"], r["n"])
        if k not in cells or r["started_at"] > cells[k]["started_at"]:
            cells[k] = r
    out = {}
    for eng, cells in by_engine.items():
        base_run = cells.get(("process", 1)) or next((r for (m, n), r in cells.items() if n == 1), None)
        if not base_run:
            continue
        base = cell_metrics(base_run)
        row = {}
        for mode in MODE_ORDER:
            ns = [n for (m, n) in cells if m == mode]
            if not ns:
                continue
            nmax = max(ns)
            mt = cell_metrics(cells[(mode, nmax)])
            for L in Ls:
                v, b = mt.get(L, {}).get("req_s"), base.get(L, {}).get("req_s")
                row[(mode, L)] = {"n": nmax, "req_s": v, "x": (v / b) if v and b else None}
        out[eng] = row
    return out


def headline_figures(peers: list[dict], lengths: list[int], fi: list) -> list[str]:
    """The two headline infographics for one GPU: every engine measured on it,
    all modes, shortest and longest context. fi is the shared figure counter."""
    figs: list[str] = []
    hl_Ls = [lengths[0], lengths[-1]] if len(lengths) > 1 else lengths
    hd = headline_data(peers, hl_Ls)
    engines_hd = [e for e in ("llama", "vllm") if e in hd] + [e for e in hd if e not in ("llama", "vllm")]
    cats = [m for m in MODE_ORDER if any((m, L) in hd[e] for e in engines_hd for L in hl_Ls)]
    if not (hd and cats):
        return figs
    ser_x, ser_abs = [], []
    for e in engines_hd:
        for L in reversed(hl_Ls):
            nm = f"{ENGINE_NAME.get(e, e)}, {L:,}-token requests"
            ser_x.append((nm, [hd[e].get((m, L), {}).get("x") for m in cats]))
            ser_abs.append((nm, [hd[e].get((m, L), {}).get("req_s") for m in cats]))
    nmax_txt = ", ".join(sorted({f"N = {v['n']}" for e in hd for v in hd[e].values()}))
    cat_lbl = [{"process": "process (time-sliced)", "partition": "partition (hard slices)",
                "logical": "logical (batched)"}[m] for m in cats]
    fi[0] += 1
    figs.append(grouped_bars(cat_lbl, ser_x, "whole card, requests completed per second, relative to one instance",
                             "x", fi[0],
                             f"Headline: what running several instances buys, at the largest N measured per mode ({nmax_txt}). "
                             "1.0 (dashed) is a single instance alone on the card; above it the card gets more done, below it less. "
                             "Wall-clock measure: every request's prompt reading and answer writing included.",
                             ref=1.0, ref_label="1.0 = one instance alone"))
    fi[0] += 1
    figs.append(grouped_bars(cat_lbl, ser_abs, "whole card, requests completed per second (absolute)",
                             "r", fi[0],
                             "The same runs in absolute terms, so engines can be compared directly: "
                             "a higher bar is more requests answered per second by the whole card."))

    return figs


def modes_figure(status: dict) -> str:
    """Three-panel schematic of the instance modes; the tested mode(s) are
    highlighted, the others dimmed with their status. status: mode -> text
    ('tested' highlights)."""
    W, H = 900, 486
    panels = [("process", "Process-level", "N servers share 1 GPU"),
              ("partition", "Hard partition", "GPU cut into N slices"),
              ("logical", "Logical", "1 server, N streams")]
    out = [f'<svg viewBox="0 0 {W} {H}" font-family="inherit" xmlns="http://www.w3.org/2000/svg">']
    out.append('<defs><marker id="arr-modes" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
               '<path d="M1 1 L9 5 L1 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round"/></marker></defs>')
    pw, gap = 260, 30
    for i, (mode, title, sub) in enumerate(panels):
        px = 30 + i * (pw + gap)
        tested = status.get(mode) == "tested"
        g_open = '<g>' if tested else '<g opacity="0.42">'
        out.append(g_open)
        out.append(f'<text x="{px + pw / 2}" y="26" text-anchor="middle" font-size="15" font-weight="600" fill="var(--text)">{title}</text>')
        out.append(f'<text x="{px + pw / 2}" y="44" text-anchor="middle" font-size="12" fill="var(--text-dim)">{sub}</text>')
        # GPU box
        out.append(f'<rect x="{px}" y="78" width="{pw}" height="300" rx="12" fill="var(--surface-2)" '
                   f'stroke="{"var(--accent)" if tested else "var(--border)"}" stroke-width="{2 if tested else 1}"/>')
        gpu_y = 78
        if mode in ("process", "partition"):
            third = pw / 3
            for c in range(3):
                cx = px + c * third + third / 2
                bw = 62
                bx = cx - bw / 2
                if mode == "process":
                    out.append(f'<rect x="{bx - 6}" y="{gpu_y + 14}" width="{bw + 12}" height="214" rx="6" fill="none" stroke="var(--text-dim)" stroke-dasharray="4 3"/>')
                out.append(f'<text x="{cx}" y="{gpu_y + 32}" text-anchor="middle" font-size="12" fill="var(--text-dim)">LLM {"ABC"[c]}</text>')
                out.append(f'<rect x="{bx}" y="{gpu_y + 42}" width="{bw}" height="50" rx="6" fill="var(--accent-dim)" stroke="var(--accent)"/>')
                out.append(f'<text x="{cx}" y="{gpu_y + 72}" text-anchor="middle" font-size="15" font-weight="600" fill="var(--text)">W</text>')
                out.append(f'<rect x="{bx}" y="{gpu_y + 102}" width="{bw}" height="118" rx="6" fill="var(--surface)" stroke="var(--info)"/>')
                out.append(f'<text x="{cx}" y="{gpu_y + 166}" text-anchor="middle" font-size="15" font-weight="600" fill="var(--text)">KV</text>')
            if mode == "partition":
                for c in (1, 2):
                    wx = px + c * third
                    out.append(f'<line x1="{wx}" y1="{gpu_y}" x2="{wx}" y2="{gpu_y + 300}" stroke="var(--text)" stroke-width="2.5"/>')
            # compute strip
            sy = gpu_y + 240
            if mode == "process":
                seg = (pw - 24) / 6
                for k in range(6):
                    sx = px + 12 + k * seg
                    out.append(f'<rect x="{sx + 1}" y="{sy}" width="{seg - 2}" height="30" rx="3" fill="var(--surface)" stroke="var(--border)"/>')
                    out.append(f'<text x="{sx + seg / 2}" y="{sy + 20}" text-anchor="middle" font-size="12" fill="var(--text)">{"ABCABC"[k]}</text>')
                foot = "compute shared, taking turns"
            else:
                for c in range(3):
                    sx = px + c * third + 8
                    out.append(f'<rect x="{sx}" y="{sy}" width="{third - 16}" height="30" rx="3" fill="var(--surface)" stroke="var(--border)"/>')
                    out.append(f'<text x="{sx + (third - 16) / 2}" y="{sy + 20}" text-anchor="middle" font-size="12" fill="var(--text)">{"ABC"[c]}</text>')
                foot = "compute split, fixed shares"
        else:
            # one server
            out.append(f'<rect x="{px + 14}" y="{gpu_y + 14}" width="{pw - 28}" height="214" rx="8" fill="none" stroke="var(--text)"/>')
            out.append(f'<text x="{px + pw / 2}" y="{gpu_y + 32}" text-anchor="middle" font-size="12" fill="var(--text-dim)">LLM (one program)</text>')
            out.append(f'<rect x="{px + 24}" y="{gpu_y + 42}" width="54" height="50" rx="6" fill="var(--accent-dim)" stroke="var(--accent)"/>')
            out.append(f'<text x="{px + 51}" y="{gpu_y + 72}" text-anchor="middle" font-size="15" font-weight="600" fill="var(--text)">W</text>')
            out.append(f'<text x="{px + 90}" y="{gpu_y + 71}" font-size="12" fill="var(--text-dim)">1 copy, shared</text>')
            pool_x, pool_y, pool_w, pool_h = px + 24, gpu_y + 102, pw - 48, 118
            out.append(f'<rect x="{pool_x}" y="{pool_y}" width="{pool_w}" height="{pool_h}" rx="6" fill="none" stroke="var(--info)" stroke-dasharray="4 3"/>')
            out.append(f'<text x="{pool_x + 8}" y="{pool_y + 16}" font-size="12" fill="var(--text-dim)">KV pool</text>')
            bw = 44
            for k, bh in enumerate((50, 84, 30)):
                bx = pool_x + 10 + k * (bw + 16)
                by = pool_y + pool_h - 8 - bh
                out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="4" fill="var(--surface)" stroke="var(--info)"/>')
                out.append(f'<text x="{bx + bw / 2}" y="{by + bh / 2 + 5}" text-anchor="middle" font-size="13" fill="var(--text)">{k + 1}</text>')
            out.append(f'<text x="{pool_x + pool_w - 12}" y="{pool_y + 52}" text-anchor="end" font-size="12" fill="var(--text-dim)">free</text>')
            sy = gpu_y + 240
            out.append(f'<rect x="{px + 12}" y="{sy}" width="{pw - 24}" height="30" rx="3" fill="var(--surface)" stroke="var(--border)"/>')
            out.append(f'<text x="{px + pw / 2}" y="{sy + 20}" text-anchor="middle" font-size="12" fill="var(--text)">1 + 2 + 3 in one batch</text>')
            foot = "whole GPU, all at once"
        out.append(f'<text x="{px + pw / 2}" y="{gpu_y + 316}" text-anchor="middle" font-size="12" fill="var(--text-dim)">{foot}</text>')
        out.append("</g>")
        # status badge (not dimmed)
        label = {"tested": "TESTED IN THIS REPORT"}.get(status.get(mode), status.get(mode, "NOT RUN YET").upper())
        bw_ = 7.2 * len(label) + 24
        bx = px + pw / 2 - bw_ / 2
        if tested:
            out.append(f'<rect x="{bx}" y="404" width="{bw_}" height="22" rx="11" fill="var(--accent-dim)" stroke="var(--accent)"/>')
            out.append(f'<text x="{px + pw / 2}" y="419" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text)">{label}</text>')
        else:
            out.append(f'<rect x="{bx}" y="404" width="{bw_}" height="22" rx="11" fill="none" stroke="var(--border)"/>')
            out.append(f'<text x="{px + pw / 2}" y="419" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text-dim)">{label}</text>')
    # legend, two rows
    ly = 454
    out.append(f'<rect x="30" y="{ly - 11}" width="14" height="14" rx="3" fill="var(--accent-dim)" stroke="var(--accent)"/>')
    out.append(f'<text x="50" y="{ly}" font-size="12" fill="var(--text-dim)">W = model weights</text>')
    out.append(f'<rect x="190" y="{ly - 11}" width="14" height="14" rx="3" fill="var(--surface)" stroke="var(--info)"/>')
    out.append(f'<text x="210" y="{ly}" font-size="12" fill="var(--text-dim)">KV = memory for the request in flight</text>')
    out.append(f'<line x1="470" y1="{ly - 4}" x2="484" y2="{ly - 4}" stroke="var(--text-dim)" stroke-dasharray="4 3"/>')
    out.append(f'<text x="490" y="{ly}" font-size="12" fill="var(--text-dim)">software cap</text>')
    out.append(f'<line x1="600" y1="{ly - 4}" x2="614" y2="{ly - 4}" stroke="var(--text)" stroke-width="2.5"/>')
    out.append(f'<text x="620" y="{ly}" font-size="12" fill="var(--text-dim)">hardware wall</text>')
    out.append(f'<text x="30" y="{ly + 20}" font-size="12" fill="var(--text-dim)">A B C = separate programs, could be different models · 1 2 3 = requests to the same model</text>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------ html

def _esc(x) -> str:
    return html.escape(str(x))


def _analyse(group: list[dict], root: Path, vendor: str, gpu: str, engine: str, model: str,
             mml, fi: list, headline: bool = True) -> dict:
    """Everything a report section needs for one result group (one GPU, engine,
    model, max_model_len). fi is the shared figure counter."""
    cells = latest_per_cell(group)
    concurrent = {(m, n): r for (m, n, seq), r in cells.items() if not seq}
    sequential = {(m, n): r for (m, n, seq), r in cells.items() if seq}
    n_max = max(n for _, n in concurrent) if concurrent else 1
    baseline = next((r for (m, n), r in concurrent.items() if n == 1), None)
    lengths = sorted({it["L"] for r in concurrent.values() for it in r["items"]})

    metrics = {k: cell_metrics(r) for k, r in concurrent.items()}
    det = {k: determinism(r, baseline) for k, r in concurrent.items()}
    tele = {k: telemetry_stats(r) for k, r in concurrent.items()}

    def series_for(getter, L=None):
        s: dict = {}
        for (m, n), mt in metrics.items():
            v = getter(mt, (m, n), L)
            s.setdefault(m, []).append((n, v))
        return s

    figs: list[str] = []

    def add(panels, ylabel, ymax, kind, caption):
        fi[0] += 1
        figs.append(chart(panels, ylabel, ymax, kind, fi[0], caption, n_max))

    per_L = lambda f: [(f"L = {L:,}", series_for(f, L)) for L in lengths]
    base_mt = metrics.get(("process", 1)) or (cell_metrics(baseline) if baseline else {})
    rel = lambda mt, L: ((mt.get(L, {}).get("req_s") / base_mt[L]["req_s"])
                         if mt.get(L, {}).get("req_s") and base_mt.get(L, {}).get("req_s") else None)

    if headline:
        peers = [r for r in load_runs(root)
                 if ((r["env"].get("gpus") or [{}])[0].get("name", "?")) == gpu
                 and r["config"].get("pinned", {}).get("max_model_len") == mml]
        figs.extend(headline_figures(peers, lengths, fi))

    # per mode at the longest context: what the card delivers and what each request waits
    if lengths:
        Lb = lengths[-1]
        for mode in MODE_ORDER:
            ns = sorted(n for (m, n) in metrics if m == mode and Lb in metrics[(m, n)])
            if not ns:
                continue
            get = lambda n, key: metrics[(mode, n)][Lb].get(key)
            gap = [n for n in range(1, n_max + 1) if n not in ns]
            why = ""
            if gap and mode == "partition":
                why = (f" N = {', '.join(map(str, gap))} marked n/a: not measured in this study. They are possible as equal "
                       "slices too, using smaller slices that leave part of the card idle; the layouts measured were, "
                       "for each N, the largest equal slice that fits N times.")
            if mode == "partition":
                lay = []
                for n in ns:
                    profs = concurrent[(mode, n)]["env"].get("mig_profiles") or []
                    if profs:
                        lay.append(f"N={n}: {len(profs)} × {profs[0]}" if len(set(profs)) == 1
                                   else f"N={n}: {', '.join(profs)}")
                if lay:
                    why += " Layouts: " + "; ".join(lay) + "."
            elif gap:
                why = f" N = {', '.join(map(str, gap))} marked n/a: not measured."
            fi[0] += 1
            figs.append(bar_chart(
                [("whole card: requests/s (wall clock)", [(n, get(n, "req_s")) for n in ns], "r"),
                 ("× one instance", [(n, rel(metrics[(mode, n)], Lb)) for n in ns], "x"),
                 ("time per request, p50 (s)",
                  [(n, (get(n, "latency_p50") or 0) / 1000 if get(n, "latency_p50") else None) for n in ns], "s")],
                fi[0], f"{mode} mode at L = {Lb:,} tokens per request. Left: requests the whole card completes per second, by wall clock. "
                       f"Middle: the same relative to one instance. Right: end-to-end time for one request, prompt reading and answer together.{why}",
                n_max, MODE_COLOUR[mode]))
    add(per_L(lambda mt, k, L: mt.get(L, {}).get("recall_mean")),
        "mean recall accuracy (r05, r50, r95)", 1.0, "pct",
        "Retrieval accuracy versus number of instances, one panel per context budget. Flat lines are the expected result; a drop is a finding.")
    add(per_L(lambda mt, k, L: mt.get(L, {}).get("accuracy", {}).get("ops")),
        "ops: both sum operands retrieved", 1.0, "pct",
        "Two random-depth retrievals in one answer line, the weakest field at N=1.")
    add(per_L(lambda mt, k, L: mt.get(L, {}).get("fail_rate")),
        "items not answered (capacity, timeout, error)", 1.0, "pct",
        "Failure rate. Capacity rejections are the cliff; see the per-L tables for the breakdown.")
    add(per_L(lambda mt, k, L: det.get(k, {}).get(L) if k[1] > 1 else 1.0),
        "outputs identical to N=1", 1.0, "pct",
        "Determinism: share of answered outputs whose text is byte-identical to the N=1 run for the same item. Process and partition should sit at 100%; logical may not.")
    add(per_L(lambda mt, k, L: mt.get(L, {}).get("ttft_p50")),
        "time to first token, p50 (ms)", None, "ms",
        "Prefill latency per stream under full concurrency.")
    add(per_L(lambda mt, k, L: mt.get(L, {}).get("req_s")),
        "whole card, requests completed per second (wall clock)", None, "r",
        "Throughput of the whole card: answered requests divided by the cell's wall-clock time, all streams together, prompt reading included.")
    add(per_L(lambda mt, k, L: rel(mt, L)),
        "whole card, × one instance (wall clock)", None, "x",
        "The same throughput relative to a single instance at the same context budget. Above 1.0 the extra instances add work done; below 1.0 they cost it.")
    add(per_L(lambda mt, k, L: mt.get(L, {}).get("decode_tps")),
        "answer-writing speed per stream, tokens/s", None, "n",
        "How fast a stream receives its answer once writing has started. Not a throughput measure: in batched (logical) mode a stream's writing is "
        "interleaved with other streams' prompt reading, so this falls even when the card as a whole is busy and productive.")
    add([("VRAM used, max (GB)", series_for(lambda mt, k, L: tele[k]["vram_max_gb"])),
         ("power, mean (W)", series_for(lambda mt, k, L: tele[k]["power_mean_w"])),
         ("GPU utilisation, mean (%)", series_for(lambda mt, k, L: tele[k]["util_mean_pct"]))],
        "telemetry over the run", None, "n",
        "Resource use per run from 1 Hz sampling (VRAM includes anything else on the card, e.g. a desktop).")

    # tables per L
    tables = []
    for L in lengths:
        rows = []
        for (m, n) in sorted(concurrent, key=lambda k: (MODE_ORDER.index(k[0]), k[1])):
            mt = metrics[(m, n)].get(L)
            if not mt:
                continue
            a = mt["accuracy"]
            rows.append(
                f"<tr><td>{m}</td><td class='num'>{n}</td><td class='num'>{mt['n_items']}</td>"
                f"<td class='num'>{mt['capacity']}</td><td class='num'>{mt['n_items'] - mt['answered'] - mt['capacity']}</td>"
                f"<td class='num'>{mt['truncated']}</td>"
                + "".join(f"<td class='num'>{_fmt(a[f], 'pct')}</td>" for f in FIELDS)
                + f"<td class='num'>{_fmt(det.get((m, n), {}).get(L) if n > 1 else 1.0, 'pct')}</td>"
                f"<td class='num'>{_fmt(mt.get('req_s'), 'r')}</td><td class='num'>{_fmt(rel(metrics[(m, n)], L), 'x')}</td>"
                f"<td class='num'>{_fmt(mt['ttft_p50'], 'ms')}</td><td class='num'>{_fmt(mt['decode_tps'], 'n')}</td>"
                f"<td class='num'>{_fmt(mt['prompt_tokens_max'], 'n')}</td></tr>")
        tables.append(
            f"<h3>L = {L:,}</h3><table class='data'><tr><th>mode</th><th class='num'>N</th><th class='num'>items</th>"
            f"<th class='num'>capacity</th><th class='num'>other fail</th><th class='num'>trunc</th>"
            + "".join(f"<th class='num'>{f}</th>" for f in FIELDS)
            + "<th class='num'>same as N=1</th><th class='num'>req/s</th><th class='num'>× one</th>"
            "<th class='num'>TTFT p50 ms</th><th class='num'>write tok/s</th>"
            "<th class='num'>max prompt tok</th></tr>" + "".join(rows) + "</table>")

    # run inventory
    inv = []
    for (m, n, seq), r in sorted(cells.items(), key=lambda kv: (MODE_ORDER.index(kv[0][0]), kv[0][1], kv[0][2])):
        t0 = _dt.datetime.fromisoformat(r["started_at"]); t1 = _dt.datetime.fromisoformat(r["finished_at"])
        failed = r["config"].get("launch_failed")
        cinfo = r["env"].get("container")
        ctag = (f" <span class='badge badge-info'>CONTAINER</span>" if cinfo else "")
        inv.append(f"<tr><td>{m}{' (sequential)' if seq else ''}{ctag}</td><td class='num'>{n}</td>"
                   f"<td class='num'>{len(r['items'])}</td><td class='num'>{(t1 - t0).total_seconds() / 60:.0f}</td>"
                   f"<td>{_esc(r['started_at'][:16])}</td><td><code>{_esc(Path(r['_path']).name)}</code>"
                   + (" <span class='badge badge-risk'>DID NOT START</span>" if failed else "") + "</td></tr>")
    dup = len(group) - len(cells)
    launch_fails = [(m, n) for (m, n), r in concurrent.items() if r["config"].get("launch_failed")]
    fail_notes = ""
    for (m, n) in sorted(launch_fails):
        r = concurrent[(m, n)]
        fail_notes += (f"<h3>{m} N={n}: instances did not all start</h3>"
                       f"<p>{_esc(r['config'].get('launch_error', ''))}</p>"
                       f"<pre><code>{_esc(r['config'].get('launch_log_tail', '')[-2500:])}</code></pre>")

    env = (baseline or next(iter(concurrent.values())))["env"]
    cfg = (baseline or next(iter(concurrent.values())))["config"]
    pinned = cfg.get("pinned", {})
    gpu0 = (env.get("gpus") or [{}])[0]
    env_rows = [
        ("GPU", f"{gpu0.get('name', '?')} ({(gpu0.get('vram_mb') or 0) / 1024:.0f} GB)"),
        ("Vendor / driver", f"{vendor} / {gpu0.get('driver') or env.get('os')}"),
        ("CUDA / ROCm", env.get("cuda_version") or env.get("rocm_version") or "–"),
        ("Engine", f"{engine} {env.get('engine_version') or ''}"),
        ("Model", f"{model} (dtype {pinned.get('dtype')}, max_model_len {(pinned.get('max_model_len') or 0):,})"),
        ("Probe", f"seed {cfg.get('probe', {}).get('seed')}, {cfg.get('probe', {}).get('items_per_cell')} items per cell, "
                  f"lengths {', '.join(f'{L:,}' for L in lengths)}, answer budget {cfg.get('probe', {}).get('max_tokens')} tokens, "
                  f"tokens {cfg.get('probe', {}).get('token_estimator')}, "
                  f"filler text {cfg.get('probe', {}).get('vocabulary') or 'pre-1.0 vocabulary (see README)'}"),
        ("Caching", "prefix/prompt caching off" if not pinned.get("prefix_cache") else "prefix caching ON"),
        ("Containers", "; ".join(sorted({f"{m} mode: {r['env']['container']['image']} ({r['env']['container']['runtime']})"
                                          for (m, n), r in concurrent.items() if r["env"].get("container")})) or "none, all bare metal"),
        ("Harness", f"{env.get('harness_git') or 'unversioned'}, schema {(baseline or next(iter(concurrent.values())))['schema_version']}"),
    ]

    ests = {r["config"]["probe"].get("token_estimator") for r in concurrent.values()
            if not r["config"].get("launch_failed")}
    est_note = ("" if len(ests) <= 1 else
                f"<div class='callout'>Runs in this group used different token calibrations ({', '.join(sorted(map(str, ests)))}): "
                "their prompts differ slightly, so the determinism figure compares only runs with the same prompts, "
                "and accuracy differences between them are not comparable at the item level.</div>")
    # headline numbers (facts only)
    head = []
    if baseline and lengths:
        Lx = lengths[-1]
        b = metrics[("process", 1)] if ("process", 1) in metrics else metrics[next(iter(metrics))]
        head.append(f"With a single instance on the card (N = 1) and a {Lx:,}-token context budget per request (L), "
                    f"the model retrieves planted values with {_fmt(b.get(Lx, {}).get('recall_mean'), 'pct')} accuracy "
                    f"and retrieves both operands of the sum question {_fmt(b.get(Lx, {}).get('accuracy', {}).get('ops'), 'pct')} of the time; "
                    f"this is the baseline every other row is compared to.")
        if launch_fails:
            head.append("Not all instances could start (memory) at: " + ", ".join(f"{m} mode, N = {n}" for m, n in sorted(launch_fails)) + ".")
        for m in MODE_ORDER:
            ns = sorted(n for (mm, n) in metrics if mm == m)
            if len(ns) > 1:
                top = metrics[(m, ns[-1])].get(Lx, {})
                base_ttft = b.get(Lx, {}).get("ttft_p50")
                slow = (f"{top['ttft_p50'] / base_ttft:.1f}× the single-instance wait"
                        if base_ttft and top.get("ttft_p50") else "n/a")
                rr = rel(metrics[(m, ns[-1])], Lx)
                head.append(f"With {ns[-1]} instances in {m} mode at the same L: the whole card completed "
                            f"{_fmt(top.get('req_s'), 'r')} requests/s ({_fmt(rr, 'x')} one instance), "
                            f"retrieval accuracy {_fmt(top.get('recall_mean'), 'pct')}, "
                            f"{_fmt(top.get('fail_rate'), 'pct')} of requests failed, "
                            f"{_fmt(det.get((m, ns[-1]), {}).get(Lx), 'pct')} of answers byte-identical to the single-instance answers, "
                            f"and each stream waited {_fmt((top.get('ttft_p50') or 0) / 1000, 's')} s for its first token "
                            f"({slow}).")
    tested_modes = sorted({m for (m, n) in concurrent}, key=MODE_ORDER.index)
    part = env.get("amd_partition") or {}
    part_na = any(str((g.get("partition") or {}).get("accelerator_partition", "")).upper() == "N/A"
                  for g in (part.get("gpu_data") or []) if isinstance(g, dict))
    mode_status = {m: ("tested" if m in tested_modes else "not run yet") for m in MODE_ORDER}
    if "partition" not in tested_modes and (part_na or (vendor == "amd" and "instinct" not in gpu.lower())
                                            or (vendor == "nvidia" and not env.get("mig_devices"))):
        mode_status["partition"] = "not available on this GPU" if (part_na or vendor == "amd") else "not run yet (MIG not enabled)"
    modes_fig = ("<figure>" + modes_figure(mode_status)
                 + "<figcaption>Figure 0 — The three ways N LLM instances can share one GPU. "
                 "The highlighted panel is the one measured in this report; the dimmed panels are described for contrast only.</figcaption></figure>")
    part_ns = sorted(n for (m, n) in concurrent if m == "partition")
    part_note = (f" Measured here at N = {', '.join(map(str, part_ns))}, each using the largest equal slice that fits N times; "
                 "other N are possible with smaller slices that leave part of the card idle."
                 if part_ns and len(part_ns) < n_max else "")
    modes_text = "".join(
        f"<p><b>{m.capitalize()}</b> — {MODE_BLURB[m]}{part_note if m == 'partition' else ''} "
        + ("<span class='badge badge-ok'>TESTED IN THIS REPORT</span>" if mode_status[m] == "tested"
           else f"<span class='badge badge-info'>{_esc(mode_status[m]).upper()}</span>") + "</p>"
        for m in MODE_ORDER)

    return dict(locals())


def build(root: Path, doc_id: str, rev: str, status: str, author: str,
          title: str, max_model_len: int | None = None, engine: str | None = None,
          gpu_filter: str | None = None) -> str:
    runs = load_runs(root)
    if engine:
        runs = [r for r in runs if r["engine"] == engine]
    if gpu_filter:
        runs = [r for r in runs if gpu_filter.lower() in
                ((r["env"].get("gpus") or [{}])[0].get("name", "") or "").lower()]
    if not runs:
        raise SystemExit(f"no results under {root} matching the filters")
    groups: dict = {}
    for r in runs:
        groups.setdefault(group_key(r), []).append(r)
    if max_model_len is not None:
        groups = {k: v for k, v in groups.items() if k[4] == max_model_len} or groups
    key, group = max(groups.items(), key=lambda kv: len(kv[1]))
    vendor, gpu, engine, model, mml = key  # noqa: F811 (engine is the group's engine from here on)
    other_groups = [k for k in groups if k != key]
    a = _analyse(group, root, vendor, gpu, engine, model, mml, [0], headline=True)
    today = _dt.date.today().isoformat()
    badge = {"DRAFT": "warn", "FOR REVIEW": "info", "APPROVED": "ok", "SUPERSEDED": "risk"}.get(status, "warn")
    return TEMPLATE.format(
        doc_id=_esc(doc_id), rev=_esc(rev), status=_esc(status), badge=badge, date=today,
        author=_esc(author), title=_esc(title),
        headline=" ".join(a["head"]) or "No baseline run found.",
        modes_fig=a["modes_fig"], modes_text=a["modes_text"],
        env_rows="".join(f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>" for k, v in a["env_rows"]),
        figures="".join(a["figs"]), tables="".join(a["tables"]), inventory="".join(a["inv"]),
        dup_note=(a["est_note"] + (f"<p>{a['dup']} older run(s) for the same (mode, N) were superseded by the latest and are not shown.</p>" if a["dup"] else "")
                  + (f"<p>Other result groups present but not shown (choose with <code>--max-model-len</code>): "
                     + "; ".join(f"{k[3]} at max_model_len {k[4]} ({len(groups[k])} runs)" for k in other_groups) + ".</p>"
                     if other_groups else "") + a["fail_notes"]),
        seq_note=("" if not a["sequential"] else
                  f"<p>Sequential-control runs present for: {', '.join(f'{m} N={n}' for (m, n) in sorted(a['sequential']))}.</p>"),
        n_runs=len(a["cells"]), fields=", ".join(FIELDS),
    )


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{doc_id} · {title} · Rev {rev}</title>
<style>
:root {{
  --bg: #0f1115; --surface: #171a21; --surface-2: #1e2230; --border: #2a2f3d;
  --text: #e6e3da; --text-dim: #9a97a0; --accent: #4fd1c5; --accent-dim: #285e59;
  --warn: #e8b44a; --risk: #e06c5f; --ok: #7fbf7f; --info: #6ea8d8;
  --mono: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
  --sans: "Segoe UI", system-ui, -apple-system, sans-serif;
}}
:root.light {{ --bg: #ffffff; --surface: #f5f5f2; --surface-2: #ececea; --border: #c9c9c4;
  --text: #1a1a1a; --text-dim: #555; --accent: #0a6e66; --warn: #8a6200; --risk: #9c2f22;
  --ok: #2c6e2c; --info: #1d5d94; --accent-dim: #cfe8e5; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text);
  font-family: var(--sans); font-size: 16px; line-height: 1.65; }}
.page {{ max-width: 960px; margin: 0 auto; padding: 48px 32px 96px; }}
header.doc-control {{ background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; padding: 24px 28px; margin-bottom: 40px; position: relative; }}
header.doc-control h1 {{ margin: 0 0 6px; font-size: 26px; font-weight: 600; padding-right: 120px; }}
.doc-meta {{ display: flex; flex-wrap: wrap; gap: 10px 28px; margin-top: 14px;
  font-size: 13px; color: var(--text-dim); }}
.doc-meta span {{ margin-right: 24px; }}
.doc-meta span b {{ color: var(--text); font-weight: 600; margin-right: 4px; }}
.theme-toggle {{ position: absolute; top: 20px; right: 20px; font: 12px var(--sans);
  color: var(--text-dim); background: var(--surface-2); border: 1px solid var(--border);
  border-radius: 999px; padding: 4px 12px; cursor: pointer; }}
h2 {{ font-size: 20px; font-weight: 600; margin: 44px 0 12px; padding-bottom: 6px;
  border-bottom: 1px solid var(--border); }}
h3 {{ font-size: 16px; font-weight: 600; margin: 28px 0 8px; color: var(--accent); }}
a {{ color: var(--accent); }}
code {{ font-family: var(--mono); font-size: 0.88em; background: var(--surface-2);
  padding: 2px 6px; border-radius: 4px; }}
.badge {{ display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
  padding: 3px 10px; border-radius: 999px; }}
.badge-ok {{ background: #1d3320; color: var(--ok); }}
.badge-warn {{ background: #3a2f14; color: var(--warn); }}
.badge-risk {{ background: #3a1d1a; color: var(--risk); }}
.badge-info {{ background: #16283a; color: var(--info); }}
:root.light .badge-ok {{ background: #dceedc; }} :root.light .badge-warn {{ background: #f6e7c4; }}
:root.light .badge-risk {{ background: #f5d6d2; }} :root.light .badge-info {{ background: #d6e6f5; }}
table.data {{ border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 13px; }}
table.data th {{ text-align: left; color: var(--text-dim); font-weight: 600;
  border-bottom: 2px solid var(--border); padding: 6px 8px; }}
table.data td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; vertical-align: top; }}
table.data td.num, table.data th.num {{ text-align: right; font-family: var(--mono); }}
figure {{ margin: 24px 0; }}
figure svg {{ width: 100%; height: auto; display: block; background: var(--surface);
  border: 1px solid var(--border); border-radius: 10px; }}
figcaption {{ font-size: 13px; color: var(--text-dim); margin-top: 8px; }}
.callout {{ border-left: 3px solid var(--accent); background: var(--surface);
  padding: 12px 18px; border-radius: 0 8px 8px 0; margin: 20px 0; }}
@media print {{
  :root {{ --bg: #ffffff; --surface: #f5f5f2; --surface-2: #ececea; --border: #c9c9c4;
    --text: #1a1a1a; --text-dim: #555; --accent: #0a6e66; --warn: #8a6200; --risk: #9c2f22;
    --ok: #2c6e2c; --info: #1d5d94; }}
  body {{ font-size: 12pt; }} .page {{ max-width: none; padding: 0; }}
  h2 {{ page-break-after: avoid; }} figure, table.data {{ page-break-inside: avoid; }}
  .theme-toggle {{ display: none; }}
}}
</style>
</head>
<body>
<div class="page">

<header class="doc-control">
  <h1>{title}</h1>
  <button class="theme-toggle" onclick="document.documentElement.classList.toggle('light');this.textContent=document.documentElement.classList.contains('light')?'dark mode':'light mode'">light mode</button>
  <div class="doc-meta">
    <span><b>Doc ID</b> {doc_id}</span>
    <span><b>Revision</b> Rev {rev}</span>
    <span><b>Status</b> <span class="badge badge-{badge}">{status}</span></span>
    <span><b>Date</b> {date}</span>
    <span><b>Author</b> {author}</span>
    <span><b>Runs</b> {n_runs}</span>
  </div>
</header>

<h2 id="summary">Executive summary</h2>
<div class="callout">Auto-generated from the results files; edit before issue.</div>
<p>{headline}</p>

<h2 id="tested">Which of the three modes this report tests</h2>
{modes_fig}
{modes_text}

<h2 id="definitions">Definitions</h2>
<table class="data">
<tr><th>Term</th><th>Meaning</th></tr>
<tr><td><b>Instance</b></td><td>One running copy of the LLM server, answering one stream of requests at a time.</td></tr>
<tr><td><b>N</b></td><td>Number of instances loaded on the one GPU at the same time, all busy at once. N = 1 is a single server with the whole card, and is the baseline every other row is compared to.</td></tr>
<tr><td><b>Mode</b></td><td>How the N instances exist: <b>process</b> = N separate server programs sharing the card by time-slicing, each with its own copy of the weights; <b>partition</b> = N hardware slices (NVIDIA MIG, AMD MI300 CPX), one server each; <b>logical</b> = one server batching N streams together.</td></tr>
<tr><td><b>L</b></td><td>Context budget per request, in tokens: the prompt (the synthetic log plus the questions) plus the chat template, system prompt and the answer allowance, with 2% safety. L = 8,192 means the whole request fits an 8,192-token window.</td></tr>
<tr><td><b>Probe</b></td><td>Each request is a synthetic weather-station observation log sized to L with twelve planted lines <code>LEDGER TAG-nn = value</code>; the model is asked for specific values. The harness knows every answer, so scoring is exact match on the digits with no judge model.</td></tr>
<tr><td><b>r05, r50, r95</b></td><td>Accuracy recalling the ledger value planted about 5%, 50% and 95% of the way into the log.</td></tr>
<tr><td><b>ops</b></td><td>Share of answers where both operand values for the sum question were retrieved correctly.</td></tr>
<tr><td><b>sum</b></td><td>Share of answers where the sum itself was correct (operands retrieved and added).</td></tr>
<tr><td><b>retrieval</b></td><td>Mean of r05, r50 and r95.</td></tr>
<tr><td><b>same as N=1</b></td><td>Share of answers whose text is byte-identical to the N = 1 answer to the same prompt. 100% means the extra instances changed nothing at all.</td></tr>
<tr><td><b>capacity</b></td><td>Requests the server refused for lack of context or memory, or instances that did not start; counted separately from accuracy.</td></tr>
<tr><td><b>TTFT</b></td><td>Time to first token: how long a stream waits before the answer starts; dominated by prompt processing.</td></tr>
<tr><td><b>requests/s (whole card)</b></td><td>Requests answered per second by all N streams together, measured by wall clock from the first request's start to the last one's finish. Includes prompt reading and answer writing: the throughput measure used throughout.</td></tr>
<tr><td><b>× one instance</b></td><td>Whole-card requests/s divided by what a single instance alone on the card achieves at the same L. Above 1.0, the extra instances add work done; below 1.0, they cost it.</td></tr>
<tr><td><b>write tok/s</b></td><td>How fast one stream receives its answer once writing has started. A per-stream experience measure, not throughput: multiplying it by N overstates or understates what the card delivers, because it leaves out prompt reading.</td></tr>
</table>

<h2 id="scope">Scope</h2>
<p><b>In scope:</b></p>
<ul>
<li>One model, one engine, one GPU, held constant; N LLM instances swept across the modes present in the results.</li>
<li>Ledger-recall probe: fields {fields}; failures recorded separately from accuracy.</li>
<li>Latency, throughput, determinism against the N=1 run, and 1 Hz GPU telemetry.</li>
</ul>
<p><b>Out of scope:</b></p>
<ul>
<li>Any mode not present in the results files below; other model sizes, quantisations or engines.</li>
<li>Generalisation beyond the hardware named in the environment table.</li>
</ul>

<h2 id="env">Environment</h2>
<table class="data"><tr><th>Item</th><th>Value</th></tr>{env_rows}</table>

<h2 id="results">Results</h2>
{figures}

<h2 id="tables">Per-length tables</h2>
<p>Accuracy over answered items only; capacity and other failures counted beside it.</p>
{tables}

<h2 id="runs">Run inventory</h2>
<table class="data"><tr><th>mode</th><th class="num">N</th><th class="num">items</th><th class="num">minutes</th><th>started (UTC)</th><th>file</th></tr>{inventory}</table>
{dup_note}{seq_note}

<h2 id="risks">Risks and open issues</h2>
<table class="data">
<tr><th>ID</th><th>Description</th><th>Severity</th><th>Owner</th></tr>
<tr><td>R1</td><td>Sample size: accuracy per cell carries roughly ±10 points at 20 items; a 5-point effect needs 100–200 items per cell.</td><td><span class="badge badge-warn">MEDIUM</span></td><td>study owner</td></tr>
<tr><td>R2</td><td>One model (Qwen3-1.7B) throughout; every conclusion is specific to the engines, versions and GPUs named, and does not transfer to other models or hardware without the corresponding runs.</td><td><span class="badge badge-warn">MEDIUM</span></td><td>study owner</td></tr>
<tr><td>R3</td><td>Prompt sizing uses a chars-per-token ratio calibrated on the server's tokenizer (±1%); the max prompt token column shows the realised headroom.</td><td><span class="badge badge-info">LOW</span></td><td>harness</td></tr>
<tr><td>R4</td><td>Logical mode batches streams; outputs can differ from N=1 through batch-size-dependent kernels, not quality loss. Read the determinism figure before the accuracy figure for that mode.</td><td><span class="badge badge-info">LOW</span></td><td>harness</td></tr>
</table>

<h2 id="decisions">Decisions</h2>
<table class="data">
<tr><th>ID</th><th>Decision</th><th>Rationale</th></tr>
<tr><td>D1</td><td>One model, dtype and quantisation held constant across every mode and N.</td><td>The model is the control variable; a quantisation change would be indistinguishable from an N effect.</td></tr>
<tr><td>D2</td><td>Every engine setting pinned explicitly and identical across modes; only memory fraction, max_num_seqs and device pinning vary, by definition of the modes.</td><td>Engines derive settings from free memory; derived settings change numerics.</td></tr>
<tr><td>D3</td><td>Prompt and prefix caching off in every mode.</td><td>Streams send identical prompts; a cache hands the second stream onwards a free prefill and fakes the latency comparison.</td></tr>
<tr><td>D4</td><td>Retrieval-only probe fields (three fixed depths plus a two-operand sum scored as operands and total).</td><td>Comparison and ordering questions sit at chance for a 1.7B model at N=1, leaving nothing to degrade.</td></tr>
<tr><td>D5</td><td>L is the total context budget (prompt, template, system prompt, answer) with 2% safety.</td><td>Both engines pre-allocate the window; an item that overflows it is a sizing error, not a capacity result.</td></tr>
<tr><td>D6</td><td>Failures recorded as separate outcomes, never folded into accuracy.</td><td>A benchmark that hides its failures is not reproducible.</td></tr>
</table>

<h2 id="revisions">Revision history</h2>
<table class="data">
<tr><th>Rev</th><th>Date</th><th>Change</th></tr>
<tr><td>{rev}</td><td>{date}</td><td>Generated from results files.</td></tr>
</table>

</div>
</body>
</html>
"""


MEM_COLOURS = (("weights", "model weights", "var(--warn)"), ("kv", "KV cache", "var(--accent)"),
               ("working", "engine working memory", "var(--info)"),
               ("other", "other programs (e.g. desktop)", "var(--risk)"), ("free", "not used", "var(--border)"))


def load_memory(root: Path) -> list[dict]:
    out = []
    if not root.exists():
        return out
    for p in sorted(root.rglob("*_mem.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("kind") == "memory":
            d["_path"] = str(p)
            out.append(d)
    return out


def stacked_bars(rows: list, idx: int, caption: str) -> str:
    """Horizontal 100% bars. rows: (label, pct dict or None for a group header, right-hand note
    [, peak % of the card under load])."""
    W = 900
    lw, rw = 150, 120
    bw = W - lw - rw - 20
    rh, gap = 20, 6
    y = 34
    out = []
    any_peak = False
    for row in rows:
        label, pct, note = row[:3]
        peak = row[3] if len(row) > 3 else None
        if pct is None:
            y += 8
            out.append(f'<text x="8" y="{y + 12}" font-size="12" font-weight="600" fill="var(--text)">{html.escape(label)}</text>')
            y += rh
            continue
        out.append(f'<text x="{lw - 8}" y="{y + 14}" text-anchor="end" font-size="11" fill="var(--text-dim)">{html.escape(label)}</text>')
        x = lw
        for key, _, col in MEM_COLOURS:
            v = max(0.0, pct.get(key) or 0.0)
            w = bw * v / 100
            if w > 0:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{rh}" fill="{col}"/>')
                if w > 34:
                    tc = "var(--text-dim)" if key == "free" else "var(--bg)"
                    out.append(f'<text x="{x + w / 2:.1f}" y="{y + 14}" text-anchor="middle" font-size="10" fill="{tc}">{v:.0f}%</text>')
            x += w
        if peak is not None:
            any_peak = True
            px = lw + bw * min(peak, 100) / 100
            out.append(f'<line x1="{px:.1f}" y1="{y - 3}" x2="{px:.1f}" y2="{y + rh + 3}" stroke="var(--text)" '
                       f'stroke-width="2"/><circle cx="{px:.1f}" cy="{y - 3}" r="2.5" fill="var(--text)"/>')
        out.append(f'<text x="{lw + bw + 8}" y="{y + 14}" font-size="11" fill="var(--text)">{html.escape(note)}</text>')
        y += rh + gap
    lx, ly = lw, y + 22
    for _, name, col in MEM_COLOURS:
        if lx + 30 + 7 * len(name) > W - 10:
            lx, ly = lw, ly + 18
        out.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{col}"/>'
                   f'<text x="{lx + 18}" y="{ly}" font-size="12" fill="var(--text-dim)">{html.escape(name)}</text>')
        lx += 30 + 7 * len(name)
    if any_peak:
        if lx + 200 > W - 10:
            lx, ly = lw, ly + 18
        out.append(f'<line x1="{lx + 6}" y1="{ly - 12}" x2="{lx + 6}" y2="{ly + 2}" stroke="var(--text)" stroke-width="2"/>'
                   f'<text x="{lx + 16}" y="{ly}" font-size="12" fill="var(--text-dim)">peak used under load (run telemetry)</text>')
    H = ly + 14
    head = (f'<svg viewBox="0 0 {W} {H}" font-family="inherit" xmlns="http://www.w3.org/2000/svg">'
            f'<text x="{lw}" y="20" font-size="12" fill="var(--text-dim)">share of the card\'s memory · right: '
            f'8,192-token requests the KV cache can hold at once</text>')
    return f'<figure>{head}{"".join(out)}</svg><figcaption>Figure {idx} — {html.escape(caption)}</figcaption></figure>'


def run_peaks(run_root: Path) -> dict:
    """(gpu, engine, mode, N) -> peak card memory used during the latest run, MiB."""
    best: dict = {}
    for r in load_runs(run_root) if run_root.exists() else []:
        if r["config"].get("launch_failed"):
            continue
        k = ((r["env"].get("gpus") or [{}])[0].get("name", "?"), r["engine"], r["mode"], r["n"])
        if k not in best or r["started_at"] > best[k]["started_at"]:
            best[k] = r
    out = {}
    for k, r in best.items():
        m = [t["mem_used_mb"] for t in r.get("telemetry") or [] if t.get("mem_used_mb")]
        if m:
            out[k] = max(m)
    return out


def memory_section(mem_root: Path, label: str, fi: list, run_root: Path | None = None) -> str:
    """Per GPU and engine: where the VRAM goes in every mode and N, at rest and
    (where a run recorded it) at its peak under load."""
    from .memory import summarise as mem_summary
    recs = load_memory(mem_root)
    if not recs:
        return ""
    peaks = run_peaks(run_root) if run_root else {}
    groups: dict = {}
    for r in recs:
        gpu = (r["env"].get("gpus") or [{}])[0]
        k = (gpu.get("name", "?"), r["engine"])
        cell = groups.setdefault(k, {})
        key = (r["mode"], r["n"])
        if key not in cell or r["captured_at"] > cell[key]["captured_at"]:
            cell[key] = r
    html_out = ""
    for (gname, eng), cells in sorted(groups.items()):
        rows, trs, notes, host_ram = [], [], set(), []
        for mode in MODE_ORDER:
            ns = sorted(n for (m, n) in cells if m == mode)
            if not ns:
                continue
            rows.append((mode, None, ""))
            for n in ns:
                r = cells[(mode, n)]
                card = r.get("card_total_mib") or (r["env"].get("gpus") or [{}])[0].get("vram_mb")
                sm = mem_summary(r, card)
                if not sm or "pct" not in sm:
                    continue
                lay = r.get("layout") or []
                lay_s = (f"{len(lay)} × {lay[0]}" if lay and len(set(lay)) == 1 else ", ".join(lay)) if lay else ""
                pk = peaks.get((gname, eng, mode, n))
                pk_pct = (100 * pk / card) if (pk and card) else None
                rows.append((f"N = {n}" + (f"  ({lay[0]})" if lay and len(set(lay)) == 1 else ""), sm["pct"],
                             f"{sm['requests_8k']:.0f} × 8k" if sm["requests_8k"] >= 10 else f"{sm['requests_8k']:.1f} × 8k",
                             pk_pct))
                i0 = r["instances"][0]["parsed"]
                per = lambda k: _fmt(i0.get(k), "n")
                trs.append(f"<tr><td>{mode}</td><td class='num'>{n}</td><td>{_esc(lay_s)}</td>"
                           f"<td class='num'>{per('weights_mib')}</td><td class='num'>{per('kv_mib')}</td>"
                           f"<td class='num'>{_fmt(sm['working_mib'] / sm['instances'], 'n')}</td>"
                           f"<td class='num'>{sm['kv_tokens']:,}</td><td class='num'>{sm['requests_8k']:.1f}</td>"
                           + "".join(f"<td class='num'>{sm['pct'][k]:.1f}%</td>" for k in ("weights", "kv", "working", "other", "free"))
                           + (f"<td class='num'>{pk / 1024:.1f} GiB ({pk_pct:.0f}%)"
                              + (" <span class='badge badge-risk'>FULL</span>" if pk_pct >= 97 else "") + "</td>"
                              if pk_pct is not None else "<td class='num'>–</td>")
                           + f"<td>{_esc(r.get('source', ''))}</td></tr>")
                notes.add(f"{r.get('source')}: {sm['engine_source']}")
                if eng == "llama" and not sm["working_includes_context"]:
                    notes.add("llama.cpp working memory here is its itemised compute buffers only; the CUDA/ROCm context "
                              "is not included because neither a per-process nor a card-level figure was available")
                if sm.get("card_measured"):
                    notes.add("card measured before and after the instances started: 'other programs' is what was in use "
                              "before (e.g. a desktop), and engine memory the logs do not itemise (runtime context, "
                              "allocator slack) is counted as working memory")
                hr = i0.get("host_ram_mib")
                if eng == "llama" and hr:
                    host_ram.append(hr)
        if host_ram:
            notes.add(f"llama.cpp keeps {min(host_ram):.0f}–{max(host_ram):.0f} MiB (the token-embedding table and host "
                      "buffers) in system RAM, not on the GPU; it is not counted here")
        if not trs:
            continue
        fi[0] += 1
        title = f"{gname} · {ENGINE_NAME.get(eng, eng)}" + (f" · {label}" if label else "")
        cap = (f"{title}: where the card's memory goes in each mode and N, at rest, from each engine's own start-up report"
               f"{' and the driver' if any('census' in x for x in notes) else ''}. 'Not used' is memory no instance holds: "
               "the share an engine leaves in reserve, and under MIG, memory outside or unused inside the slices."
               + (" The marker on a bar is the most memory the card had in use during the measured run, under load: "
                  "engines can allocate working space only once requests arrive, so it can exceed the bar." if peaks else ""))
        html_out += (f"<h3>{_esc(title)}</h3>" + stacked_bars(rows, fi[0], cap)
                     + "<table class='data'><tr><th>mode</th><th class='num'>N</th><th>layout</th>"
                       "<th class='num'>weights MiB / inst.</th><th class='num'>KV MiB / inst.</th>"
                       "<th class='num'>working MiB / inst.</th><th class='num'>KV tokens, all</th>"
                       "<th class='num'>8k requests, all</th><th class='num'>weights</th><th class='num'>KV</th>"
                       "<th class='num'>working</th><th class='num'>other progs</th><th class='num'>not used</th>"
                       "<th class='num'>peak under load</th><th>source</th></tr>"
                     + "".join(trs) + "</table>"
                     + "".join(f"<p class='note'>{_esc(x)}.</p>" for x in sorted(notes)))
    return html_out


def _cons_template() -> str:
    """The consolidated document: the single-report template with the scope,
    environment, results and tables sections replaced by per-section blocks."""
    t = TEMPLATE
    a, b = t.index('<h2 id="scope">'), t.index('<h2 id="runs">')
    t = t[:a] + "{sections}\n\n" + t[b:]
    t = t.replace("<p>{headline}</p>", "{headline}\n{toc}")
    t = t.replace('<tr><th>mode</th><th class="num">N</th><th class="num">items</th>',
                  '<tr><th>section</th><th>mode</th><th class="num">N</th><th class="num">items</th>')
    t = t.replace("Which of the three modes this report tests", "Which of the three modes were tested, and where")
    return t


def build_consolidated(sections: list[tuple[str, str]], doc_id: str, rev: str, status: str,
                       author: str, title: str) -> str:
    """One document for the whole study. sections: (results root, label);
    an empty label marks a main root, whose GPUs also get headline figures."""
    fi = [0]
    planned = []          # (root, label, key, runs)
    for root, label in sections:
        runs = load_runs(Path(root))
        groups: dict = {}
        for r in runs:
            groups.setdefault(group_key(r), []).append(r)
        order = sorted(groups, key=lambda k: (k[1], {"llama": 0, "vllm": 1}.get(k[2], 2), str(k[4])))
        planned += [(root, label, k, groups[k]) for k in order]
    if not planned:
        raise SystemExit("no results found in the given sections")

    # headline infographics: one block per GPU in the main roots
    headline_html = ""
    for root, label in sections:
        if label:
            continue
        runs = load_runs(Path(root))
        for gpu in sorted({(r["env"].get("gpus") or [{}])[0].get("name", "?") for r in runs}):
            for mml in sorted({r["config"].get("pinned", {}).get("max_model_len") for r in runs
                               if (r["env"].get("gpus") or [{}])[0].get("name", "?") == gpu}, key=str):
                peers = [r for r in runs if (r["env"].get("gpus") or [{}])[0].get("name", "?") == gpu
                         and r["config"].get("pinned", {}).get("max_model_len") == mml]
                lengths = sorted({it["L"] for r in peers for it in r["items"]})
                if not lengths:
                    continue
                figs = headline_figures(peers, lengths, fi)
                if figs:
                    headline_html += f"<h3>{_esc(gpu)}</h3>" + "".join(figs)

    memory_html = ""
    for root, label in sections:
        rp = Path(root)
        memory_html += memory_section(rp.with_name(rp.name.replace("results", "results-memory", 1)), label, fi, rp)

    blocks, summary, toc, inv, statuses = [], [], [], [], {m: [] for m in MODE_ORDER}
    n_runs = 0
    for i, (root, label, key, runs) in enumerate(planned, start=1):
        vendor, gpu, engine, model, mml = key
        a = _analyse(runs, Path(root), vendor, gpu, engine, model, mml, fi, headline=False)
        ename = ENGINE_NAME.get(engine, engine)
        title_i = f"{gpu} · {ename}" + (f" · {label}" if label else "")
        tested = sorted({m for (m, n) in a["concurrent"]}, key=MODE_ORDER.index)
        for m in tested:
            statuses[m].append(f"{gpu} ({ename})")
        ns = sorted({n for (m, n) in a["concurrent"]})
        desc = (f"{ename} on {gpu}" + (f", {label}" if label else "")
                + f". Modes measured: {', '.join(tested)}; N = {ns[0]}–{ns[-1]}.")
        notes = a["est_note"] + a["fail_notes"] + (
            f"<p>{a['dup']} older run(s) for the same (mode, N) were superseded by the latest and are not shown.</p>"
            if a["dup"] else "")
        env_html = "".join(f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>" for k, v in a["env_rows"])
        blocks.append(f'<h2 id="s{i}">{i}. {_esc(title_i)}</h2><p>{_esc(desc)}</p>'
                      f'<h3>Environment</h3><table class="data"><tr><th>Item</th><th>Value</th></tr>{env_html}</table>'
                      f'{notes}<h3>Results</h3>{"".join(a["figs"])}'
                      f'<h3>Per-length tables</h3><p>Accuracy over answered items only; failures counted beside it.</p>'
                      f'{"".join(a["tables"])}')
        toc.append(f'<li><a href="#s{i}">{i}. {_esc(title_i)}</a></li>')
        lens = a["lengths"]
        if lens:
            Lx = lens[-1]
            base = a["metrics"].get(("process", 1)) or next(
                (a["metrics"][k] for k in sorted(a["metrics"]) if k[1] == 1), {})
            b = base.get(Lx, {})
            summary.append(
                f"<tr><td><a href='#s{i}'>{i}</a></td><td>{_esc(title_i)}</td><td>baseline</td><td class='num'>1</td>"
                f"<td class='num'>{_fmt(b.get('req_s'), 'r')}</td><td class='num'>1.00×</td>"
                f"<td class='num'>{_fmt(b.get('recall_mean'), 'pct')}</td><td class='num'>–</td>"
                f"<td class='num'>{_fmt(b.get('fail_rate'), 'pct')}</td><td class='num'>{_fmt(b.get('ttft_p50'), 'ms')}</td></tr>")
            for m in MODE_ORDER:
                nsm = sorted(n for (mm, n) in a["metrics"] if mm == m)
                if len(nsm) < 2:
                    continue
                k = (m, nsm[-1])
                t = a["metrics"][k].get(Lx, {})
                summary.append(
                    f"<tr><td></td><td></td><td>{m}</td><td class='num'>{nsm[-1]}</td>"
                    f"<td class='num'>{_fmt(t.get('req_s'), 'r')}</td><td class='num'>{_fmt(a['rel'](a['metrics'][k], Lx), 'x')}</td>"
                    f"<td class='num'>{_fmt(t.get('recall_mean'), 'pct')}</td>"
                    f"<td class='num'>{_fmt(a['det'].get(k, {}).get(Lx), 'pct')}</td>"
                    f"<td class='num'>{_fmt(t.get('fail_rate'), 'pct')}</td><td class='num'>{_fmt(t.get('ttft_p50'), 'ms')}</td></tr>")
        inv += [row.replace("<tr>", f"<tr><td>{i}</td>", 1) for row in a["inv"]]
        n_runs += len(a["cells"])

    mode_status = {m: ("tested" if statuses[m] else "not run yet") for m in MODE_ORDER}
    modes_fig = ("<figure>" + modes_figure(mode_status)
                 + "<figcaption>Figure 0 — The three ways N LLM instances can share one GPU. "
                 "Highlighted panels were measured in this study; see the text below for where.</figcaption></figure>")
    modes_text = "".join(
        f"<p><b>{m.capitalize()}</b> — {MODE_BLURB[m]} "
        + (f"<span class='badge badge-ok'>TESTED</span> on {_esc(', '.join(statuses[m]))}." if statuses[m]
           else "<span class='badge badge-info'>NOT RUN</span>") + "</p>"
        for m in MODE_ORDER)
    toc_html = ("<h3>Contents</h3><ul>" + ('<li><a href="#headline">Headline results</a></li>' if headline_html else "")
                + ('<li><a href="#memory">Memory: where the VRAM goes</a></li>' if memory_html else "")
                + "".join(toc) + '<li><a href="#runs">Run inventory</a></li></ul>')
    sections_html = (((f'<h2 id="headline">Headline results</h2><p>Every engine measured on each GPU, all modes, at the '
                      f'largest N per mode, for the shortest and longest context budget. Wall-clock throughput, prompt '
                      f'reading included.</p>{headline_html}') if headline_html else "")
                     + ((f'<h2 id="memory">Memory: where the VRAM goes</h2><p>For every mode and N: how much of the '
                         f'card holds model weights, how much holds KV cache (the room for requests in flight), how much the '
                         f'engine uses for working memory, and how much nothing uses. The KV share decides how many long '
                         f'requests the card can hold at once.</p>{memory_html}') if memory_html else "")
                     + "".join(blocks))
    today = _dt.date.today().isoformat()
    badge = {"DRAFT": "warn", "FOR REVIEW": "info", "APPROVED": "ok", "SUPERSEDED": "risk"}.get(status, "warn")
    return _cons_template().format(
        doc_id=_esc(doc_id), rev=_esc(rev), status=_esc(status), badge=badge, date=today,
        author=_esc(author), title=_esc(title), toc=toc_html,
        headline=("<p>One row per section and mode: the single-instance baseline, then each mode at the largest N "
                  "measured, at the longest context budget. Whole-card requests/s by wall clock; retrieval is the mean "
                  "of r05, r50 and r95; 'same text' is the share of answers byte-identical to the baseline's.</p>"
                  "<table class='data'><tr><th>§</th><th>section</th><th>mode</th><th class='num'>N</th>"
                  "<th class='num'>req/s</th><th class='num'>× one</th><th class='num'>retrieval</th>"
                  "<th class='num'>same text</th><th class='num'>failed</th><th class='num'>TTFT p50 ms</th></tr>"
                  + "".join(summary) + "</table>"),
        modes_fig=modes_fig, modes_text=modes_text, sections=sections_html,
        inventory="".join(inv), dup_note="", seq_note="", n_runs=n_runs)


def write_consolidated(sections: list[tuple[str, str]], out: str | Path, doc_id: str, rev: str,
                       status: str, author: str, title: str) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_consolidated(sections, doc_id, rev, status, author, title))
    return out


def write(root: str | Path, out: str | Path, doc_id: str, rev: str, status: str,
          author: str, title: str, max_model_len: int | None = None,
          engine: str | None = None, gpu_filter: str | None = None) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(Path(root), doc_id, rev, status, author, title, max_model_len,
                         engine, gpu_filter))
    return out
