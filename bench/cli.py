"""bench — command line entry point.

  python -m bench env                      capture the environment as JSON
  python -m bench probe --L 8192 --preview show one generated item
  python -m bench plan --mode process --n 3 --engine vllm --model <id>
  python -m bench run  --mode process --n 1-7 --engine vllm --model <id>
  python -m bench summarise results/<...>.json
  python -m bench report                   merge a results folder into docs/report.html
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .env import capture
from .launch import (ENGINES, MODES, Container, EnvironmentNotClean, Fleet, Pinned,
                     check_clean, cleanup, plan)
from .probe import FIELDS, TokenEstimator, make_item
from .runner import calibrate, run_n, warm_up, write_launch_failure
from .sample import Sampler
from .memory import card_memory, instance_record, nvidia_card_memory, nvidia_process_memory
from .schema import now_iso, results_path

REPO = Path(__file__).resolve().parent.parent


def parse_n(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--n", required=True, help="e.g. 3, 1-7, or 1,2,3,7")
    p.add_argument("--engine", required=True, choices=ENGINES)
    p.add_argument("--model", required=True,
                   help="HF model id (vllm) or path to .gguf (llama)")
    p.add_argument("--revision", default=None, help="model revision / commit, recorded only")
    p.add_argument("--quant", default=None, help="quantisation label, recorded only")
    p.add_argument("--vendor", default="auto", choices=("auto", "nvidia", "amd", "none"))
    p.add_argument("--devices", default=None,
                   help="comma list: MIG UUIDs / ROCm indices (partition), or the "
                        "single device to pin (process, logical). Default 0")
    p.add_argument("--base-port", type=int, default=8000)
    p.add_argument("--mps", action="store_true",
                   help="process mode on NVIDIA with the MPS daemon running")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--no-chunked-prefill", action="store_true")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=1, help="engine seed and probe seed")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--attention-backend", default=None, help="VLLM_ATTENTION_BACKEND")
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    p.add_argument("--llama-unified-kv", action="store_true")
    p.add_argument("--llama-flash-attn", action="store_true")
    p.add_argument("--prefix-cache", action="store_true",
                   help="leave engine prompt/prefix caching ON (off by default: streams repeat prompts)")
    p.add_argument("--container-image", default=None,
                   help="run each instance in its own container (one device per container)")
    p.add_argument("--container-venv", default=None,
                   help="with --container-image: run this host venv's engine inside the container "
                        "(same software as bare-metal runs), e.g. ~/MultiInstances/.venv")
    p.add_argument("--no-think", action="store_true",
                   help="disable thinking mode (Qwen3 etc): request kwarg + llama --reasoning-budget 0")


def _pinned(a: argparse.Namespace) -> Pinned:
    return Pinned(max_model_len=a.max_model_len,
                  max_num_batched_tokens=a.max_num_batched_tokens,
                  chunked_prefill=not a.no_chunked_prefill, dtype=a.dtype,
                  seed=a.seed, enforce_eager=a.enforce_eager,
                  attention_backend=a.attention_backend,
                  gpu_mem_util=a.gpu_mem_util,
                  llama_flash_attn=a.llama_flash_attn,
                  llama_unified_kv=a.llama_unified_kv, no_think=a.no_think,
                  prefix_cache=a.prefix_cache)


def _vendor(a: argparse.Namespace, env: dict) -> str:
    return env["vendor"] if a.vendor == "auto" else a.vendor


def _devices(a: argparse.Namespace, env: dict) -> list[str] | None:
    if a.devices:
        return [d.strip() for d in a.devices.split(",") if d.strip()]
    if a.mode == "partition" and env.get("mig_devices"):
        return list(env["mig_devices"])
    return None


def _container(a: argparse.Namespace) -> Container | None:
    if not getattr(a, "container_image", None):
        return None
    venv = os.path.abspath(os.path.expanduser(a.container_venv)) if a.container_venv else None
    return Container(a.container_image, venv)


def _vram_gb(env: dict) -> float | None:
    gpus = env.get("gpus") or []
    if gpus and gpus[0].get("vram_mb"):
        return round(gpus[0]["vram_mb"] / 1024, 1)
    return None


def cmd_env(a: argparse.Namespace) -> int:
    print(json.dumps(capture(a.engine, REPO), indent=2))
    return 0


def cmd_probe(a: argparse.Namespace) -> int:
    est = TokenEstimator(a.tokenizer)
    item = make_item(a.seed, a.L, a.index, est)
    print(json.dumps(item.meta(), indent=2))
    if a.preview:
        lines = item.prompt.splitlines()
        head, tail = "\n".join(lines[:8]), "\n".join(lines[-14:])
        print(f"\n--- prompt head ({len(lines)} lines, {len(item.prompt)} chars) ---\n{head}")
        print(f"\n--- prompt tail ---\n{tail}")
    if a.dump:
        Path(a.dump).write_text(item.prompt)
        print(f"\nwrote full prompt to {a.dump}")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    env = capture(a.engine, REPO)
    vendor = _vendor(a, env)
    for n in parse_n(a.n):
        specs = plan(a.mode, n, a.engine, a.model, vendor, _devices(a, env),
                     _pinned(a), a.base_port, a.mps, _vram_gb(env), _container(a))
        print(f"\n# mode={a.mode} N={n} engine={a.engine} vendor={vendor} "
              f"-> {len(specs)} server process(es)")
        for s in specs:
            print(f"#   instance {s.index}: port {s.port} device {s.device} "
                  f"mem_fraction {s.mem_fraction} max_num_seqs {s.max_num_seqs}")
            print(s.cmdline())
    return 0


def cmd_cleanup(a: argparse.Namespace) -> int:
    return 1 if cleanup() else 0


def cmd_run(a: argparse.Namespace) -> int:
    Fleet.install_signal_handlers()
    env = capture(a.engine, REPO)
    c = _container(a)
    if c:
        env["container"] = {"image": c.image, "venv": c.venv,
                            "runtime": "host venv in container" if c.venv else "image's own engine"}
        if not c.venv:
            env["engine_version"] = f"container image {c.image}"
    vendor = _vendor(a, env)
    pinned = _pinned(a)
    est = TokenEstimator(a.tokenizer)
    lengths = [int(x) for x in a.lengths.split(",") if x.strip()]
    cli_args = {k: v for k, v in vars(a).items() if k != "func"}
    log_root = Path(a.log_dir)
    for n in parse_n(a.n):
        specs = plan(a.mode, n, a.engine, a.model, vendor, _devices(a, env),
                     pinned, a.base_port, a.mps, _vram_gb(env), c)
        print(f"\n=== mode={a.mode} N={n} engine={a.engine} vendor={vendor} ===")
        if not a.skip_launch and not a.allow_busy:
            try:
                check_clean(specs, vendor)
            except EnvironmentNotClean as e:
                print(f"[run] STOP: {e}")
                return 2
        sampler = Sampler(vendor, a.sample_interval)
        fleet = Fleet(specs, log_root / f"{a.mode}-n{n}")
        try:
            if not a.skip_launch:
                try:
                    fleet.up(a.health_timeout, parallel=a.parallel_start)
                except EnvironmentNotClean as e:
                    print(f"[run] STOP: {e}")
                    return 2
                except (RuntimeError, OSError) as e:
                    write_launch_failure(specs, a.mode, n, a.engine, a.model, a.revision,
                                         env, pinned, lengths, a.items, a.seed, cli_args,
                                         a.results_root, f"{type(e).__name__}: {e}")
                    continue
            sampler.start()
            mem = None
            if not a.skip_launch:   # memory as each engine and the driver report it, before any load
                procmem = nvidia_process_memory() if vendor == "nvidia" else {}
                used, total = nvidia_card_memory() if vendor == "nvidia" else (None, None)
                mem = {"source": "run", "card_used_mib": used, "card_total_mib": total,
                       "instances": [instance_record(sp, pr, a.engine, procmem)
                                     for sp, pr in zip(specs, fleet.procs)]}
            est = calibrate(est, specs[0].port, pinned.served_name,
                            pinned_ratio=a.chars_per_token)
            warm_up(specs, pinned, a.engine, est, a.timeout)
            run_n(specs, a.mode, n, a.engine, a.model, a.revision, env, pinned,
                  lengths, a.items, a.seed, est, a.sequential, a.max_tokens,
                  a.timeout, sampler.rows, cli_args, a.results_root, memory=mem)
        finally:
            sampler.stop()
            if not a.skip_launch:
                fleet.down()
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from .report import write
    out = write(a.results_root, a.out, a.doc_id, a.rev, a.status, a.author, a.title,
                a.max_model_len, a.engine, a.gpu)
    print(f"wrote {out}")
    return 0


def cmd_consolidated(a: argparse.Namespace) -> int:
    from .report import write_consolidated
    secs = []
    for spec in a.section or []:
        root, _, label = spec.partition(":")
        secs.append((root, label))
    if not secs:
        secs = [(str(REPO / "results"), "")]
        if (REPO / "results-mig1g").exists():
            secs.append((str(REPO / "results-mig1g"), "fixed 1g.10gb MIG slices"))
    out = write_consolidated(secs, a.out, a.doc_id, a.rev, a.status, a.author, a.title)
    print(f"wrote {out}")
    return 0


def _write_memory(root, env, mode, n, engine, rec) -> Path:
    path = results_path(root, env, mode, n, engine)
    path = path.with_name(path.stem + "_mem.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    return path


def cmd_memory(a: argparse.Namespace) -> int:
    """Census: start each configuration, record what every instance holds, stop.
    No requests are sent."""
    import time
    Fleet.install_signal_handlers()
    env = capture(a.engine, REPO)
    vendor = _vendor(a, env)
    pinned = _pinned(a)
    if a.engine == "llama":
        pinned.llama_log_verbosity = 5
    c = _container(a)
    for n in parse_n(a.n):
        specs = plan(a.mode, n, a.engine, a.model, vendor, _devices(a, env),
                     pinned, a.base_port, a.mps, _vram_gb(env), c)
        print(f"\n=== memory: mode={a.mode} N={n} engine={a.engine} vendor={vendor} ===")
        if not a.allow_busy:
            try:
                check_clean(specs, vendor)
            except EnvironmentNotClean as e:
                print(f"[memory] STOP: {e}")
                return 2
        fleet = Fleet(specs, Path(a.log_dir) / f"{a.mode}-n{n}")
        before, _ = card_memory(vendor)          # what other programs hold (desktop, etc.)
        try:
            try:
                fleet.up(a.health_timeout, parallel=a.parallel_start)
            except (RuntimeError, OSError) as e:
                print(f"[memory] N={n} did not start: {e}")
                continue
            time.sleep(a.settle)
            procmem = nvidia_process_memory() if vendor == "nvidia" else {}
            used, total = card_memory(vendor)
            insts = [instance_record(sp, pr, a.engine, procmem) for sp, pr in zip(specs, fleet.procs)]
            rec = {"schema_version": "mem-0.1", "kind": "memory", "source": "census", "captured_at": now_iso(),
                   "mode": a.mode, "n": n, "engine": a.engine, "model": a.model, "env": env,
                   "layout": env.get("mig_profiles") or [], "pinned": vars(pinned) if hasattr(pinned, "__dict__") else {},
                   "card_used_before_mib": before, "card_used_mib": used, "card_total_mib": total,
                   "instances": insts}
            path = _write_memory(a.results_root, env, a.mode, n, a.engine, rec)
            for i in insts:
                pz = i["parsed"] or {}
                print(f"  instance {i['index']}: weights {pz.get('weights_mib')} MiB, KV {pz.get('kv_mib')} MiB "
                      f"({pz.get('kv_tokens')} tokens), working {pz.get('working_mib')} MiB, process {i['process_mib']} MiB")
            print(f"  card: {before} MiB used before launch, {used} of {total} MiB after -> {path}")
        finally:
            fleet.down()
    return 0


def cmd_memory_from_logs(a: argparse.Namespace) -> int:
    """Build the same memory record from logs a previous run left behind."""
    from types import SimpleNamespace
    from .memory import parse_log
    servers = 1 if a.mode == "logical" else a.n     # logical: one server however many streams
    logs = [p for p in sorted(Path(a.logs).glob("instance-*-port*.log"),
                              key=lambda p: int(p.name.split("-")[1]))
            if int(p.name.split("-")[1]) < servers]
    insts = []
    for k, lp in enumerate(logs):
        parsed = parse_log(a.engine, lp.read_text(errors="replace"))
        insts.append({"index": k, "device": None, "mem_fraction": None, "max_num_seqs": None,
                      "log": str(lp), "parsed": parsed, "process_mib": None})
    if len(insts) != servers or not all(i["parsed"] for i in insts):
        print(f"[memory-from-logs] skip {a.logs}: {sum(1 for i in insts if i['parsed'])} of {servers} "
              f"{a.engine} start-up reports found")
        return 1
    env = {"vendor": a.vendor, "gpus": [{"index": 0, "name": a.gpu_name, "vram_mb": a.card_mib}],
           "mig_profiles": [a.layout] * a.n if a.layout else []}
    rec = {"schema_version": "mem-0.1", "kind": "memory", "source": "logs", "captured_at": now_iso(),
           "mode": a.mode, "n": a.n, "engine": a.engine, "model": a.model, "env": env,
           "layout": env["mig_profiles"], "card_used_mib": None, "card_total_mib": a.card_mib, "instances": insts}
    print(f"[memory-from-logs] {a.logs} -> {_write_memory(a.results_root, env, a.mode, a.n, a.engine, rec)}")
    return 0


def cmd_summarise(a: argparse.Namespace) -> int:
    for i, f in enumerate(a.files):
        if i:
            print()
        _summarise_one(Path(f))
    return 0


def _summarise_one(path: Path) -> None:
    data = json.loads(path.read_text())
    gpus = data["env"].get("gpus") or [{"name": "no GPU"}]
    print(f"{data['run_id']}  mode={data['mode']} N={data['n']} engine={data['engine']} "
          f"gpu={gpus[0]['name']}  items={len(data['items'])}  "
          f"tokens={data['config']['probe'].get('token_estimator')}")
    fields = list(next(iter(data["summary"].values()))["accuracy"].keys()) if data["summary"] else list(FIELDS)
    print(f"{'L':>7} {'items':>5} {'ans':>4} {'cap':>4} {'t/o':>4} {'err':>4} {'trunc':>5} "
          + " ".join(f"{f:>6}" for f in fields) + f" {'ptoks':>6} {'ttft p50':>9} {'tok/s':>7}")
    for L, s in data["summary"].items():
        o, acc = s["outcomes"], s["accuracy"]
        err = o["server_error"] + o["connection_error"] + o["malformed"]
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{L:>7} {s['n_items']:>5} {o['answered']:>4} {o['rejected_capacity']:>4} "
              f"{o['timeout']:>4} {err:>4} {s.get('truncated', 0):>5} "
              + " ".join(f"{fmt(acc[f]):>6}" for f in fields)
              + f" {(s.get('prompt_tokens_mean') or 0):>6.0f}"
              + f" {(s['ttft_ms']['p50'] or 0):>9.0f} {(s['decode_tok_s_mean'] or 0):>7.1f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("env", help="capture environment")
    p.add_argument("--engine", default=None, choices=ENGINES)
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("probe", help="generate / inspect one probe item")
    p.add_argument("--L", type=int, default=4096)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--tokenizer", default=None, help="HF tokenizer for exact counts")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--dump", default=None, help="write the full prompt to this file")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("plan", help="print launch commands (dry run)")
    _common(p)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("run", help="launch instances, run the probe, write results")
    _common(p)
    p.add_argument("--lengths", default="2048,8192,16384,32768")
    p.add_argument("--items", type=int, default=100, help="items per (N, L) cell")
    p.add_argument("--max-tokens", type=int, default=96,
                   help="answer budget; L is the total context budget incl. this")
    p.add_argument("--timeout", type=float, default=600, help="per-read HTTP timeout (s)")
    p.add_argument("--sequential", action="store_true",
                   help="sequential control: streams run one after another")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--chars-per-token", type=float, default=None,
                   help="pin the calibrated ratio (reproduce an earlier run's prompts exactly)")
    p.add_argument("--results-root", default=str(REPO / "results"))
    p.add_argument("--log-dir", default=str(REPO / "logs"))
    p.add_argument("--health-timeout", type=float, default=900)
    p.add_argument("--sample-interval", type=float, default=1.0)
    p.add_argument("--skip-launch", action="store_true",
                   help="servers already running on the planned ports")
    p.add_argument("--parallel-start", action="store_true",
                   help="start all instances at once, then wait (safe only with one device each, e.g. MIG)")
    p.add_argument("--allow-busy", action="store_true",
                   help="run even if other processes hold the GPU or stray servers exist")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="merge all results into one house-style HTML")
    p.add_argument("--results-root", default=str(REPO / "results"))
    p.add_argument("--out", default=str(REPO / "docs" / "report.html"))
    p.add_argument("--doc-id", default="RPT-TBD", help="controlled document ID (assign from your register)")
    p.add_argument("--rev", default="A")
    p.add_argument("--status", default="DRAFT", choices=("DRAFT", "FOR REVIEW", "APPROVED", "SUPERSEDED"))
    p.add_argument("--author", default="not set")
    p.add_argument("--title", default="MultiInstances: LLM instances per GPU versus output quality")
    p.add_argument("--max-model-len", type=int, default=None,
                   help="report only runs made with this --max-model-len (default: the largest group)")
    p.add_argument("--engine", default=None, choices=ENGINES, help="report only this engine's runs")
    p.add_argument("--gpu", default=None, help="report only runs whose GPU name contains this text, e.g. h100")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("memory", help="VRAM census: start each configuration, record memory, stop (no requests)")
    _common(p)
    p.add_argument("--results-root", default=str(REPO / "results-memory"))
    p.add_argument("--log-dir", default=str(REPO / "logs" / "memory"))
    p.add_argument("--health-timeout", type=float, default=900)
    p.add_argument("--settle", type=float, default=3.0, help="seconds to wait after healthy before reading memory")
    p.add_argument("--parallel-start", action="store_true")
    p.add_argument("--allow-busy", action="store_true")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("memory-from-logs", help="memory record from the start-up logs of an earlier run")
    p.add_argument("--logs", required=True, help="folder with instance-*-port*.log files")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--n", required=True, type=int)
    p.add_argument("--engine", required=True, choices=ENGINES)
    p.add_argument("--model", default="")
    p.add_argument("--gpu-name", required=True)
    p.add_argument("--vendor", default="nvidia", choices=("nvidia", "amd"))
    p.add_argument("--card-mib", required=True, type=float, help="card memory as nvidia-smi reports it (memory.total)")
    p.add_argument("--layout", default=None, help="MIG profile of every slice, e.g. 1g.10gb")
    p.add_argument("--results-root", default=str(REPO / "results-memory"))
    p.set_defaults(func=cmd_memory_from_logs)

    p = sub.add_parser("consolidated", help="one report for the whole study: every GPU, engine and series")
    p.add_argument("--section", action="append", default=None, metavar="ROOT[:LABEL]",
                   help="results folder, optionally with a label (repeatable). Default: results, "
                        "plus results-mig1g as the fixed-slice MIG series if it exists")
    p.add_argument("--out", default=str(REPO / "docs" / "MultiInstances-report.html"))
    p.add_argument("--doc-id", default="RPT-TBD")
    p.add_argument("--rev", default="A")
    p.add_argument("--status", default="DRAFT", choices=("DRAFT", "FOR REVIEW", "APPROVED", "SUPERSEDED"))
    p.add_argument("--author", default="not set")
    p.add_argument("--title", default="MultiInstances: LLM instances per GPU versus output quality")
    p.set_defaults(func=cmd_consolidated)

    p = sub.add_parser("cleanup", help="stop inference servers left behind by an interrupted run")
    p.set_defaults(func=cmd_cleanup)

    p = sub.add_parser("summarise", help="console table from results files")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_summarise)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
