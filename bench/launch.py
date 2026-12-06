"""Instance launch plans and lifecycle.

The plan is the setup guide in executable form: for a (mode, N, engine,
vendor) it returns the exact command and environment for every instance.
`bench plan` prints it; `bench run` executes it.

Rule of the study: every engine setting in `Pinned` is identical across
all three modes and all N. The only things that change by design are
  - mem_fraction   util/N in process mode, util otherwise
  - max_num_seqs   1 for an isolated instance, N for the logical server
  - device         one slice per instance in partition mode
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .schema import InstanceSpec

MODES = ("process", "partition", "logical")
ENGINES = ("vllm", "llama")


@dataclass
class Pinned:
    max_model_len: int = 32768
    max_num_batched_tokens: int = 8192
    chunked_prefill: bool = True
    dtype: str = "bfloat16"
    seed: int = 0
    enforce_eager: bool = False
    attention_backend: str | None = None   # VLLM_ATTENTION_BACKEND
    gpu_mem_util: float = 0.90
    served_name: str = "bench"
    no_think: bool = False                  # Qwen3 etc: disable thinking mode
    prefix_cache: bool = False              # streams send identical prompts: cache off
    # llama-server only
    llama_ngl: int = 999
    llama_flash_attn: bool = False          # emits `-fa on` (recent builds)
    llama_unified_kv: bool = False          # `--kv-unified`: slots share one buffer
    llama_log_verbosity: int | None = None  # `-lv N`; 5 makes llama.cpp print its buffer sizes


CONTAINER_PREFIX = "mi-bench-"


def docker_cmd() -> list[str]:
    """`docker`, or whatever MI_DOCKER says (e.g. "sudo docker")."""
    return shlex.split(os.environ.get("MI_DOCKER", "docker"))


@dataclass
class Container:
    """Run each instance in its own container, pinned to one device.

    image  container image to run
    venv   absolute path of a host Python venv to run inside the container
           (same software as bare-metal runs); None = use the image's own
           vLLM / llama-server (entrypoint = engine binary)."""
    image: str
    venv: str | None = None


def _docker_wrap(cmd: list[str], device: str, port: int, c: Container,
                 vendor: str, extra_env: dict) -> tuple[list[str], str]:
    name = f"{CONTAINER_PREFIX}{port}"
    home = os.path.expanduser("~")
    args = docker_cmd() + ["run", "--rm", "--name", name, "--network", "host", "--ipc", "host",
                           "--shm-size", "8g", "-e", "HF_HUB_OFFLINE=1"]
    if vendor == "nvidia":
        args += ["--gpus", f"device={device}"]
    elif vendor == "amd":
        args += ["--device", "/dev/kfd", "--device", "/dev/dri", "-e", f"HIP_VISIBLE_DEVICES={device}"]
    for k, v in extra_env.items():
        args += ["-e", f"{k}={v}"]
    if c.venv:
        uid, gid = os.getuid(), os.getgid()
        user = os.environ.get("USER", "bench")
        # root by default, like the official image: MIG slices are opened through
        # capability files (/dev/nvidia-caps) that are often root-only, and a
        # non-root process then gets cudaErrorDevicesUnavailable. MI_CONTAINER_USER=1
        # runs as the calling user instead.
        if os.environ.get("MI_CONTAINER_USER") == "1":
            args += ["--user", f"{uid}:{gid}"]
        args += ["-e", f"HOME={home}", "-e", f"USER={user}",
                 "-e", f"LOGNAME={user}", "-v", f"{home}:{home}", "-w", os.getcwd()]
        cuda = os.path.realpath("/usr/local/cuda")
        if os.path.isdir(cuda):
            args += ["-v", f"{cuda}:/usr/local/cuda:ro"]
        path = f"{c.venv}/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        args += ["-e", f"PATH={path}", "-e", f"VIRTUAL_ENV={c.venv}"]
        if os.path.isdir(cuda):
            args += ["-e", "CUDA_HOME=/usr/local/cuda"]
        entry = os.path.join(c.venv, "bin", cmd[0])
    else:
        args += ["-v", f"{home}/.cache/huggingface:/root/.cache/huggingface"]
        entry = cmd[0]
    args += ["--entrypoint", entry, c.image] + cmd[1:]
    return args, name


def device_env(vendor: str, device: str) -> dict:
    if vendor == "nvidia":
        return {"CUDA_VISIBLE_DEVICES": device}
    if vendor == "amd":
        return {"HIP_VISIBLE_DEVICES": device, "ROCR_VISIBLE_DEVICES": device}
    return {}


def plan(mode: str, n: int, engine: str, model: str, vendor: str,
         devices: list[str] | None = None, pinned: Pinned | None = None,
         base_port: int = 8000, mps: bool = False,
         vram_gb: float | None = None,
         container: Container | None = None) -> list[InstanceSpec]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    p = pinned or Pinned()
    count = 1 if mode == "logical" else n
    specs = []
    for i in range(count):
        if mode == "partition":
            if not devices or len(devices) < n:
                raise ValueError(
                    "partition mode needs --devices with at least N entries "
                    "(MIG UUIDs from `nvidia-smi -L`, or ROCm device indices "
                    "after `amd-smi set --compute-partition CPX`)")
            device, frac = devices[i], p.gpu_mem_util
        else:
            device = devices[0] if devices else "0"
            frac = p.gpu_mem_util / n if mode == "process" else p.gpu_mem_util
        frac = round(frac, 4)
        seqs = n if mode == "logical" else 1

        env = device_env(vendor, device)
        if engine == "vllm" and p.attention_backend:
            env["VLLM_ATTENTION_BACKEND"] = p.attention_backend
        if mps and mode == "process" and vendor == "nvidia":
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(max(1, 100 // n))
            if vram_gb:
                env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={max(1, int(vram_gb * frac))}G"

        port = base_port + i
        cmd = (_vllm_cmd(model, port, frac, seqs, p) if engine == "vllm"
               else _llama_cmd(model, port, seqs, p))
        name = ""
        if container:
            passthrough = {k: v for k, v in env.items() if not k.endswith("VISIBLE_DEVICES")}
            cmd, name = _docker_wrap(cmd, device, port, container, vendor, passthrough)
            env = {}
        specs.append(InstanceSpec(i, port, device, frac, seqs, env, cmd, container_name=name))
    return specs


def _vllm_cmd(model: str, port: int, frac: float, seqs: int, p: Pinned) -> list[str]:
    cmd = ["vllm", "serve", model,
           "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", p.served_name,
           "--gpu-memory-utilization", str(frac),
           "--max-model-len", str(p.max_model_len),
           "--max-num-seqs", str(seqs),
           "--max-num-batched-tokens", str(p.max_num_batched_tokens),
           "--dtype", p.dtype,
           "--seed", str(p.seed),
           "--enable-chunked-prefill" if p.chunked_prefill else "--no-enable-chunked-prefill"]
    if not p.prefix_cache:
        cmd.append("--no-enable-prefix-caching")
    if p.enforce_eager:
        cmd.append("--enforce-eager")
    return cmd


def _llama_cmd(model: str, port: int, seqs: int, p: Pinned) -> list[str]:
    # -c is the TOTAL context across --parallel slots: fixed slots of
    # max_model_len each by default, or one shared pool of the same total
    # size with --kv-unified (any stream may then grow beyond its share).
    ctx = p.max_model_len * seqs
    cmd = ["llama-server", "-m", model,
           "--host", "127.0.0.1", "--port", str(port),
           "-ngl", str(p.llama_ngl),
           "-c", str(ctx),
           "--parallel", str(seqs),
           "--seed", str(p.seed),
           "--alias", p.served_name,
           "--no-webui"]
    if not p.prefix_cache:
        cmd += ["--slot-prompt-similarity", "0"]
    if p.llama_flash_attn:
        cmd += ["-fa", "on"]
    if p.llama_unified_kv:
        cmd.append("--kv-unified")
    if p.no_think:
        cmd += ["--reasoning-budget", "0"]
    if p.llama_log_verbosity is not None:
        cmd += ["-lv", str(p.llama_log_verbosity)]
    return cmd


SERVER_PATTERN = r"llama-server|vllm serve|vllm\.entrypoints|EngineCore"


class EnvironmentNotClean(Exception):
    """The GPU or the planned ports are already in use: refuse to measure."""


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def leftover_servers() -> list[str]:
    """Inference-server processes on this machine, matched on the program
    actually running (argv[0]), never on text elsewhere in a command line,
    so shells, editors or log viewers that merely mention a server are safe."""
    try:
        out = subprocess.run(["pgrep", "-a", "-f", SERVER_PATTERN], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:
        return []
    me = os.getpid()
    keep = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) == me or not cmd:
            continue
        argv0 = os.path.basename(cmd.split()[0])
        if (argv0 in ("llama-server", "vllm") or argv0.startswith("VLLM::")
                or (argv0.startswith("python") and "vllm.entrypoints" in cmd)):
            keep.append(line.strip())
    return keep


def bench_containers() -> list[str]:
    """Running containers this harness started (name prefix mi-bench-)."""
    if not shutil.which(docker_cmd()[-1]) and not shutil.which(docker_cmd()[0]):
        return []
    try:
        out = subprocess.run(docker_cmd() + ["ps", "--filter", f"name={CONTAINER_PREFIX}",
                                             "--format", "{{.Names}}"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    return [l.strip() for l in out.splitlines() if l.strip()]


def remove_containers(names: list[str]) -> None:
    if names:
        subprocess.run(docker_cmd() + ["rm", "-f"] + names, capture_output=True, timeout=120)


def gpu_processes(vendor: str) -> list[str]:
    """Processes holding GPU memory (NVIDIA: authoritative; AMD: best effort)."""
    if vendor == "nvidia" and shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                  "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=15).stdout
            return [l.strip() for l in out.splitlines() if l.strip() and "No running" not in l]
        except Exception:
            return []
    return []


def check_clean(specs: list, vendor: str) -> None:
    """Raise EnvironmentNotClean if a measurement would share the machine
    with leftovers: busy planned ports, stray server processes, or other
    processes on the GPU."""
    problems = []
    busy = [s.port for s in specs if port_in_use(s.port)]
    if busy:
        problems.append(f"ports already answering: {busy}")
    stray = leftover_servers()
    if stray:
        problems.append("server processes still running:\n    " + "\n    ".join(stray[:10]))
    cont = bench_containers()
    if cont:
        problems.append(f"benchmark containers still running: {cont}")
    gp = gpu_processes(vendor)
    if gp:
        problems.append("processes holding GPU memory:\n    " + "\n    ".join(gp[:10]))
    if problems:
        raise EnvironmentNotClean(
            "refusing to measure on a busy machine:\n  " + "\n  ".join(problems)
            + "\n  clean up with: python -m bench cleanup   (or pass --allow-busy to override)")


def cleanup(log=print) -> int:
    """Remove benchmark containers, then kill inference-server processes
    left behind (SIGTERM, then SIGKILL)."""
    cont = bench_containers()
    if cont:
        log(f"[cleanup] removing containers {cont}")
        remove_containers(cont)
    stray = leftover_servers()
    if not stray:
        log("[cleanup] nothing to clean")
        return 0
    pids = [int(l.split()[0]) for l in stray]
    for l in stray:
        log(f"[cleanup] stopping {l[:120]}")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                log(f"[cleanup] no permission to stop pid {pid}")
        deadline = time.time() + 10
        while time.time() < deadline and any(_alive(p) for p in pids):
            time.sleep(0.5)
    left = [p for p in pids if _alive(p)]
    log(f"[cleanup] done; still alive: {left}" if left else "[cleanup] done")
    return len(left)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_health(port: int, timeout: float) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


class Fleet:
    """Starts instances one at a time (parallel starts race on memory
    profiling) and tears them all down on exit.

    Each server gets its own process group so teardown can SIGKILL the whole
    group (vLLM spawns an engine child); SIGTERM/SIGHUP to the harness are
    turned into KeyboardInterrupt so the teardown in `finally` always runs."""

    def __init__(self, specs: list[InstanceSpec], log_dir: str | Path):
        self.specs = specs
        self.log_dir = Path(log_dir)
        self.procs: list[subprocess.Popen] = []
        self.logs = []

    def up(self, health_timeout: float = 900, log=print, parallel: bool = False) -> None:
        """Start every instance and wait until each answers /health.

        parallel=False starts them one at a time (instances sharing one device
        race on memory profiling); parallel=True starts all first, then waits,
        which is safe when each has its own device (MIG slices)."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        launched = []
        for s in self.specs:
            if port_in_use(s.port):
                self.down()
                raise EnvironmentNotClean(f"port {s.port} is already answering before instance "
                                          f"{s.index} started (leftover server?); run: python -m bench cleanup")
            s.log_path = str(self.log_dir / f"instance-{s.index}-port{s.port}.log")
            fh = open(s.log_path, "w")
            self.logs.append(fh)
            log(f"[launch] instance {s.index} on port {s.port} device={s.device} "
                f"mem={s.mem_fraction} seqs={s.max_num_seqs}")
            log(f"         {s.cmdline()}")
            proc = subprocess.Popen(s.cmd, env={**os.environ, **s.env},
                                    stdout=fh, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            self.procs.append(proc)
            launched.append((s, proc, time.time()))
            if not parallel:
                self._wait(s, proc, launched[-1][2], health_timeout, log)
        if parallel:
            for s, proc, t0 in launched:
                self._wait(s, proc, t0, health_timeout, log)

    def _wait(self, s, proc, t0: float, health_timeout: float, log) -> None:
        while True:
            if proc.poll() is not None:
                self.down()
                raise RuntimeError(f"instance {s.index} exited early, see {s.log_path}")
            if wait_health(s.port, 10) and proc.poll() is None:
                break
            if time.time() - t0 > health_timeout:
                self.down()
                raise RuntimeError(f"instance {s.index} not healthy after {health_timeout}s")
        time.sleep(1)
        if proc.poll() is not None:   # healthy reply came from someone else
            self.down()
            raise RuntimeError(f"instance {s.index} exited right after a healthy reply, see {s.log_path}")
        log(f"[launch] instance {s.index} healthy after {time.time() - t0:.0f}s")

    def down(self) -> None:
        for proc in self.procs:
            _signal_group(proc, signal.SIGTERM)
        deadline = time.time() + 20
        for proc in self.procs:
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.5)
        for proc in self.procs:          # group kill also reaps engine children
            _signal_group(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        names = [s.container_name for s in self.specs if s.container_name]
        if names:                        # killing `docker run` does not stop the container
            remove_containers(names)
        for fh in self.logs:
            fh.close()
        self.procs, self.logs = [], []

    def __enter__(self):
        return self

    @staticmethod
    def install_signal_handlers() -> None:
        def _raise(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(sig, _raise)
            except (ValueError, OSError):
                pass

    def __exit__(self, *exc):
        self.down()


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, PermissionError):
        pass
