"""Executes one (mode, N) run: warm-up, then every (L, item) on every
stream concurrently, then the results file.

Load definition, identical in all modes: N concurrent streams, each
sending the same items in the same order. Stream s talks to instance s
(process, partition) or to the single instance (logical). The sequential
control runs the streams one after another on the same fleet, which
separates "less memory" from "compute contention"."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .client import chat, tokenize_count
from .launch import Pinned
from .probe import FIELDS, SYSTEM_PROMPT, VOCABULARY, TokenEstimator, make_item, score
from .schema import (SCHEMA_VERSION, InstanceSpec, ItemResult, Outcome,
                     RunResult, now_iso, results_path, summarise)


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _extra(pinned: Pinned, engine: str) -> dict:
    extra: dict = {}
    if pinned.no_think:   # honoured by vLLM and llama-server; stops <think> output
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    if engine == "llama" and not pinned.prefix_cache:
        extra["cache_prompt"] = False
    return extra


SAFETY = 0.98         # calibration error on digit-dense text is ~1%; leave room
TEMPLATE_SLACK = 24   # role markers the chat template adds around the messages


def prompt_budget(L: int, max_tokens: int, est: TokenEstimator) -> int:
    """Prompt tokens to generate so prompt + template + answer stays under L."""
    return int((L - max_tokens - est.overhead_tokens) * SAFETY)


def calibrate(est: TokenEstimator, port: int, served_name: str, log=print,
              pinned_ratio: float | None = None) -> TokenEstimator:
    """Set chars-per-token (and the system-prompt overhead) from the live
    server's tokenizer so prompts are sized to the real budget.

    The sample is always generated with the chars/4 estimator, so the ratio
    is a pure function of the server's tokenizer and every N in a sweep gets
    byte-identical prompts. A pinned ratio skips the measurement (use it to
    reproduce an earlier run exactly)."""
    sys_tokens = tokenize_count(port, SYSTEM_PROMPT, served_name)
    overhead = (sys_tokens or 40) + TEMPLATE_SLACK
    if est.name:
        est.overhead_tokens = overhead
        return est
    if pinned_ratio:
        log(f"[calibrate] pinned {pinned_ratio} chars/token; template+system overhead {overhead}")
        return TokenEstimator(chars_per_token=pinned_ratio, overhead_tokens=overhead)
    sample = make_item(0, 4096, 0, TokenEstimator()).prompt
    n = tokenize_count(port, sample, served_name)
    if not n:
        log("[calibrate] /tokenize unavailable; keeping chars/4 (may undercount)")
        return est
    ratio = round(len(sample) / n, 4)
    log(f"[calibrate] {n} tokens for {len(sample)} chars -> {ratio} chars/token "
        f"(chars/4 would have said {len(sample) // 4}); template+system overhead {overhead}")
    return TokenEstimator(chars_per_token=ratio, overhead_tokens=overhead)


def run_cell(specs: list[InstanceSpec], mode: str, n: int, engine: str, L: int,
             items_per_cell: int, seed: int, est: TokenEstimator,
             pinned: Pinned, sequential: bool, max_tokens: int,
             timeout: float, log=print) -> list[ItemResult]:
    budget = prompt_budget(L, max_tokens, est)
    items = [make_item(seed, L, i, est, prompt_tokens=budget) for i in range(items_per_cell)]
    log(f"[cell] L={L} items={len(items)} prompt~{items[0].est_tokens} tokens "
        f"({est.describe()}) streams={n} {'sequential' if sequential else 'concurrent'}")

    def stream_job(s: int) -> list[ItemResult]:
        inst = specs[0] if mode == "logical" else specs[s]
        out = []
        for it in items:
            t_start = time.time()
            r = chat(inst.port, SYSTEM_PROMPT, it.prompt, max_tokens, timeout,
                     model=pinned.served_name, seed=pinned.seed,
                     extra=_extra(pinned, engine))
            outcome = r.outcome
            if outcome == Outcome.ANSWERED.value:
                fields = score(it, r.text)
                if all(v is None for v in fields.values()):
                    outcome = Outcome.MALFORMED.value
            else:
                fields = {f: None for f in FIELDS}
            out.append(ItemResult(
                item_id=it.item_id, L=L, index=it.index, stream=s,
                instance=inst.index, outcome=outcome, fields=fields,
                ttft_ms=r.ttft_ms, latency_ms=r.latency_ms,
                prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                est_prompt_tokens=it.est_tokens, output_text=r.text[:400],
                output_sha1=_sha1(r.text), prompt_sha1=_sha1(it.prompt),
                http_status=r.http_status, error=r.error,
                finish_reason=r.finish_reason,
                truncated=(r.finish_reason == "length"
                           or (r.completion_tokens or 0) >= max_tokens),
                started_at=t_start))
        return out

    if sequential:
        results = [stream_job(s) for s in range(n)]
    else:
        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(stream_job, range(n)))
    flat = [r for group in results for r in group]
    counts = {}
    for r in flat:
        counts[r.outcome] = counts.get(r.outcome, 0) + 1
    ptoks = [r.prompt_tokens for r in flat if r.prompt_tokens]
    trunc = sum(1 for r in flat if r.truncated)
    log(f"[cell] L={L} done: {counts} prompt_tokens max={max(ptoks) if ptoks else '-'} "
        f"of {L} truncated={trunc}")
    return flat


def warm_up(specs: list[InstanceSpec], pinned: Pinned, engine: str,
            est: TokenEstimator, timeout: float, log=print) -> None:
    item = make_item(0, 512, 0, est, prompt_tokens=400)
    for s in specs:
        for _ in range(2):
            r = chat(s.port, SYSTEM_PROMPT, item.prompt, 16, timeout,
                     model=pinned.served_name, seed=pinned.seed,
                     extra=_extra(pinned, engine))
        log(f"[warm-up] instance {s.index}: {r.outcome} ttft={r.ttft_ms}ms")


def write_launch_failure(specs: list[InstanceSpec], mode: str, n: int, engine: str,
                         model: str, revision: str | None, env: dict, pinned: Pinned,
                         lengths: list[int], items_per_cell: int, seed: int,
                         cli_args: dict, results_root: str | Path, error: str,
                         log=print) -> Path:
    """The capacity cliff at launch time: N instances could not all start.
    Recorded as a run with no items so the report shows it as a failure."""
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    tail = ""
    for s_ in specs:
        try:
            lines = Path(s_.log_path).read_text(errors="replace").splitlines()
            tail += f"--- instance {s_.index} ({s_.log_path}) ---\n" + "\n".join(lines[-12:]) + "\n"
        except OSError:
            continue
    result = RunResult(
        schema_version=SCHEMA_VERSION, run_id=f"{mode}-n{n}-{engine}-{stamp}-launchfail",
        started_at=now_iso(), finished_at=now_iso(), mode=mode, n=n, engine=engine,
        sequential_control=bool(cli_args.get("sequential")),
        model={"id": model, "revision": revision, "dtype": pinned.dtype,
               "quantisation": cli_args.get("quant")},
        env=env,
        config={"pinned": asdict(pinned),
                "probe": {"seed": seed, "lengths": lengths, "items_per_cell": items_per_cell,
                          "max_tokens": cli_args.get("max_tokens"), "fields": list(FIELDS),
                          "vocabulary": VOCABULARY},
                "cli": cli_args, "launch_failed": True, "launch_error": error[:2000],
                "launch_log_tail": tail[-6000:]},
        instances=[asdict(s_) for s_ in specs], items=[], telemetry=[], summary={})
    path = results_path(results_root, env, mode, n, engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=1))
    log(f"[run] N={n} did not start: {error[:200]}")
    log(f"[run] recorded launch failure in {path}")
    return path


def run_n(specs: list[InstanceSpec], mode: str, n: int, engine: str,
          model: str, revision: str | None, env: dict, pinned: Pinned,
          lengths: list[int], items_per_cell: int, seed: int,
          est: TokenEstimator, sequential: bool, max_tokens: int,
          timeout: float, telemetry: list, cli_args: dict,
          results_root: str | Path, log=print, memory: dict | None = None) -> Path:
    started = now_iso()
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{mode}-n{n}-{engine}-{stamp}"
    items: list[ItemResult] = []
    for L in lengths:
        items.extend(run_cell(specs, mode, n, engine, L, items_per_cell, seed,
                              est, pinned, sequential, max_tokens, timeout, log))
    result = RunResult(
        schema_version=SCHEMA_VERSION, run_id=run_id, started_at=started,
        finished_at=now_iso(), mode=mode, n=n, engine=engine,
        sequential_control=sequential,
        model={"id": model, "revision": revision, "dtype": pinned.dtype,
               "quantisation": cli_args.get("quant")},
        env=env,
        config={"pinned": asdict(pinned),
                "probe": {"seed": seed, "lengths": lengths,
                          "items_per_cell": items_per_cell,
                          "max_tokens": max_tokens,
                          "overhead_tokens": est.overhead_tokens,
                          "safety": SAFETY,
                          "token_estimator": est.describe(),
                          "fields": list(FIELDS),
                          "vocabulary": VOCABULARY},
                "cli": cli_args},
        instances=[asdict(s) for s in specs],
        items=[asdict(i) for i in items],
        telemetry=telemetry,
        summary=summarise(items),
        memory=memory or {},
    )
    path = results_path(results_root, env, mode, n, engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=1))
    log(f"[run] wrote {path}")
    return path
