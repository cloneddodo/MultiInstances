"""Results schema: one JSON file per (mode, N) run.

Outcome taxonomy (recorded separately, never folded into accuracy):
  answered           the server returned text; fields scored
  malformed          text came back but none of the four fields parsed
  rejected_capacity  HTTP 400 that names context length / token limits
  timeout            no bytes within the per-read timeout
  server_error       any other non-2xx
  connection_error   could not connect (server down or crashed)
"""
from __future__ import annotations

import datetime as _dt
import re
import shlex
import statistics
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from .probe import FIELDS

SCHEMA_VERSION = "0.2"


class Outcome(str, Enum):
    ANSWERED = "answered"
    MALFORMED = "malformed"
    REJECTED_CAPACITY = "rejected_capacity"
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    CONNECTION_ERROR = "connection_error"


@dataclass
class InstanceSpec:
    index: int
    port: int
    device: str
    mem_fraction: float
    max_num_seqs: int
    env: dict
    cmd: list
    log_path: str = ""
    container_name: str = ""

    def cmdline(self) -> str:
        envs = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in self.env.items())
        return (envs + " " if envs else "") + shlex.join(self.cmd)


@dataclass
class ItemResult:
    item_id: str
    L: int
    index: int
    stream: int
    instance: int
    outcome: str
    fields: dict
    ttft_ms: float | None
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    est_prompt_tokens: int
    output_text: str
    output_sha1: str
    prompt_sha1: str = ""
    http_status: int | None = None
    error: str | None = None
    finish_reason: str | None = None
    truncated: bool = False
    started_at: float = 0.0


@dataclass
class RunResult:
    schema_version: str
    run_id: str
    started_at: str
    finished_at: str
    mode: str
    n: int
    engine: str
    sequential_control: bool
    model: dict
    env: dict
    config: dict
    instances: list = field(default_factory=list)
    items: list = field(default_factory=list)
    telemetry: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    memory: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def pctl(values: list, p: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 2)


def summarise(items: list[ItemResult]) -> dict:
    """Per context length L: outcome counts, field accuracy over answered
    items, latency percentiles, decode speed."""
    by_L: dict[int, list[ItemResult]] = {}
    for it in items:
        by_L.setdefault(it.L, []).append(it)
    out = {}
    for L, group in sorted(by_L.items()):
        outcomes = {o.value: 0 for o in Outcome}
        for it in group:
            outcomes[it.outcome] = outcomes.get(it.outcome, 0) + 1
        answered = [it for it in group if it.outcome == Outcome.ANSWERED.value]
        acc = {}
        for f in FIELDS:
            scored = [it.fields.get(f) for it in answered]
            acc[f] = (round(sum(1 for s in scored if s) / len(scored), 4)
                      if scored else None)
        tps = []
        for it in answered:
            if it.completion_tokens and it.latency_ms and it.ttft_ms is not None:
                decode_s = (it.latency_ms - it.ttft_ms) / 1000
                if decode_s > 0:
                    tps.append(it.completion_tokens / decode_s)
        out[str(L)] = {
            "n_items": len(group),
            "outcomes": outcomes,
            "truncated": sum(1 for it in answered if it.truncated),
            "accuracy": acc,
            "ttft_ms": {"p50": pctl([it.ttft_ms for it in answered], 0.5),
                        "p95": pctl([it.ttft_ms for it in answered], 0.95)},
            "latency_ms": {"p50": pctl([it.latency_ms for it in answered], 0.5),
                           "p95": pctl([it.latency_ms for it in answered], 0.95)},
            "decode_tok_s_mean": round(statistics.fmean(tps), 2) if tps else None,
            "prompt_tokens_mean": (round(statistics.fmean(
                [it.prompt_tokens for it in answered if it.prompt_tokens]), 1)
                if any(it.prompt_tokens for it in answered) else None),
        }
    return out


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unknown"


def results_path(root: str | Path, env: dict, mode: str, n: int, engine: str) -> Path:
    """results/<vendor>/<gpu-slug>/<mode>/n<N>_<engine>_<UTC timestamp>.json"""
    vendor = env.get("vendor", "none")
    gpus = env.get("gpus") or []
    gpu = slug(gpus[0].get("name", "unknown")) if gpus else "no-gpu"
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    return Path(root) / vendor / gpu / mode / f"n{n}_{engine}_{ts}.json"
