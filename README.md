# MultiInstances

**Does loading more LLM instances onto one GPU degrade what any one of them
produces?** This harness measures it: 1 to 7 instances on one GPU, three
ways of defining "instance", two serving engines, NVIDIA and AMD, with a
self-grading probe whose ground truth the harness knows.

The repository holds the harness (version 1.0.0) and the raw results of the
study it was built for.

![Three ways N language-model instances can share one GPU](docs/three-modes.svg)

## What the study found

70 runs and 22,400 answered requests: Qwen3-1.7B served by llama.cpp and by
vLLM 0.30.0 on an NVIDIA H100 PCIe (80 GB) and a Radeon RX 7900 XTX (24 GB),
1 to 5 October 2026, at context budgets of 1,024 to 8,192 tokens. Every
figure below is computed from the files under `results/` and
`results-mig1g/`.

**Sharing the card did not make the model worse.** Each answer at N = 2 to 7
was compared with the single-instance answer to the same prompt:

| how the instances share the card | answers compared | answers whose text differs | retrieval accuracy against one instance |
|---|---:|---:|---|
| process: N servers taking turns | 6,480 | 0 | no change |
| partition: every instance on the same size of hardware slice | 4,320 | 0 | no change |
| partition: slice sized to N, against one instance on the whole card | 4,320 | 223 (5.2%) | −1.7 to +3.3 points |
| logical: one server batching N streams | 6,480 | 526 (8.1%) | −2.5 to +2.5 points |

The accuracy range is per cell: one N at one context length, 20 prompts on
each of N streams. Where answers change, they change in both directions:
under batching, 116 retrievals went from right to wrong and 119 from wrong
to right. A neighbour on another slice changes nothing; a slice smaller than
the whole card changes a few answers, as batching does.

**How much more work the card does depends on the engine.** Seven instances
on the H100, requests per second of the whole card relative to one instance:

| mode | llama.cpp, 8k requests | llama.cpp, 1k | vLLM, 8k | vLLM, 1k |
|---|---:|---:|---:|---:|
| process | 1.59× | 0.98× | 0.92× | 0.91× |
| partition | 2.13× | 2.00× | 1.12× | 1.29× |
| logical | 0.80× | 2.62× | 2.17× | 4.22× |

One instance alone completes 0.94 and 3.84 requests/s with llama.cpp (8k and
1k) and 3.50 and 5.35 with vLLM. The engines ran different weight formats
(llama.cpp the Q8_0 GGUF, vLLM the original weights in bfloat16), so their
absolute figures are not a comparison of identical weights.

- Seven 1g.10gb slices deliver 6.61× (llama.cpp) and 6.54× (vLLM) the work of
  one such slice at 8k, and the median time per request rises 3% and 7%.
- On the RX 7900 XTX (llama.cpp, 8k requests) separate processes reach 1.39×
  at four instances and drop to 0.77× at seven, where memory in use reaches
  the card's 24 GB; one batched server falls steadily to 0.55×.
- Median time to first token at 8k on the H100 goes from 0.89 s alone to
  2.99 / 2.65 / 1.87 s (process / partition / logical) with llama.cpp, and
  from 0.09 s to 0.65 / 0.65 / 0.34 s with vLLM.

`python -m bench consolidated` rebuilds the full report, every figure and
table, from the files in this repository.

## What is in the repository

    bench/                  the harness: Python 3.10+, standard library only
    scripts/                H100 sweep script, throughput table, end-of-session check
    tests/                  GPU-free smoke test with oracle mock servers
    docker/                 minimal image for running a host venv in a container
    results/                main series: every mode, engine and N on each GPU
    results-mig1g/          fixed-slice series: every instance on a 1g.10gb MIG slice
    results-memory*/        memory records: what each instance holds on the GPU
    docs/                   the schematic; generated reports are written here

## The three instance modes

| mode | what runs | memory | compute | valid N |
|---|---|---|---|---|
| `process` | N server processes on one GPU | N weight copies, each capped by a software setting (`util/N`) | shared, time-sliced (MPS optional on NVIDIA) | any |
| `partition` | N server processes, one per hardware slice (NVIDIA MIG, AMD MI300X CPX) | N weight copies, each bounded by its slice | fixed share per slice | MIG 1 to 7; CPX 1 or 8 |
| `logical` | one server, N concurrent streams | 1 weight copy, one shared KV pool | whole GPU, batched | any |

N = 1 is the same run in every mode (one server, whole GPU); it is the
shared anchor every curve starts from. Load is defined identically in every
mode: N concurrent streams, each sending the same items in the same order.

## The probe: ledger recall

Each item is a synthetic weather-station observation log sized to a context
budget L (prompt + answer), with 12 `LEDGER TAG-nn = value` lines planted at
increasing depths, then four questions answered on four numeric lines:

    r05   value of the tag at ~5% depth          shallow retrieval
    r50   value of the tag at ~50% depth         middle retrieval
    r95   value of the tag at ~95% depth         deep retrieval
    ops   both operand values written for q4     two random-depth retrievals
    sum   a + b = total, total correct           ops + arithmetic

q4 is answered as `a + b = total`, so operand retrieval (`ops`) and the
arithmetic (`sum`) are scored separately. Per-field accuracy is a depth
curve. Retrieval only, on purpose: a 1.7B model answers "largest of twelve"
or "which of two is larger" at chance even at N=1, which leaves nothing to
degrade.

Prompt sizes are calibrated against the running server's `/tokenize`
endpoint before generation (digit-splitting tokenisers make chars/4
undercount this content by a third). `L` is the whole context budget:
prompt + chat template + system prompt + `--max-tokens` answer, with 2%
safety, so `--lengths ...,8192` fits in `--max-model-len 8192` and the
`prompt_tokens max` line printed after each cell shows the headroom.

Items are deterministic in `(seed, L, index)` for a given tokenizer, and
scoring is exact match (the last number on the line, so "a + b = c" scores
c). Greedy decoding, fixed `max_tokens`, truncations counted, every prompt
and output hashed so N>1 runs can be compared answer for answer with N=1.

## Quick start

Python 3.10+, no third-party packages for the harness. Install one engine
separately (vLLM or llama.cpp's `llama-server`).

    python -m bench env                              # what will be recorded
    python -m bench probe --L 8192 --preview         # see one item
    python -m bench plan --mode process --n 1-7 --engine vllm --model Qwen/Qwen3-1.7B
    python -m bench run  --mode process --n 1-7 --engine vllm --model Qwen/Qwen3-1.7B \
        --no-think --max-model-len 8192 --lengths 1024,2048,4096,8192 --items 20
    python -m bench summarise results/<vendor>/<gpu>/<mode>/<file>.json
    python -m bench report                           # -> docs/report.html

The `run` line above uses the settings of the published runs. Left out, the
defaults are `--max-model-len 32768 --lengths 2048,8192,16384,32768
--items 100`.

`plan` prints the exact command and environment for every instance; `run`
executes that plan: launches instances one at a time (parallel launches
race on memory profiling), waits for `/health`, warms up, runs every (L,
item) on every stream concurrently, samples the GPU at 1 Hz, tears down,
writes one JSON per (mode, N).

Before launching, `run` refuses to measure on a busy machine: if a planned
port already answers, a stray inference server is running, or (NVIDIA)
another process holds GPU memory, it stops and says so. `python -m bench
cleanup` stops leftover servers; `--allow-busy` overrides the check. Each
server runs in its own process group and is SIGKILLed with its children on
teardown, including when the harness is stopped with Ctrl-C or SIGTERM.

Useful flags: `--sequential` (control: streams one after another on the
same fleet), `--skip-launch` (servers already running on the planned
ports, e.g. you launched them by hand), `--tokenizer <hf id>` (exact token
counts instead of a calibrated ratio), `--mps` (process mode with the NVIDIA
MPS daemon running), `--devices` (see partition mode).

No GPU to hand? `bash tests/smoke.sh` runs the whole pipeline against oracle
mock servers, including a simulated capacity cliff.

## The rules

1. **One model, one dtype, one quantisation, held constant across every
   mode and every N** for a given engine. If it will not fit at N=7, that
   is a result.
2. **Every engine setting is pinned explicitly** (`--max-model-len`,
   chunked prefill, batched tokens, dtype, seed, attention backend) and
   identical across modes. Never let the engine derive anything from free
   memory. The only settings that change by design: memory fraction
   (`util/N` in process mode), `max_num_seqs` (1 per isolated instance, N
   for the logical server), and device pinning in partition mode.
   Prompt/prefix caching is **off** in every mode (`--no-enable-prefix-caching`,
   `--slot-prompt-similarity 0` plus `cache_prompt: false` per request):
   every stream sends the same prompts, so a cache would hand the second
   stream onwards a free prefill and fake the latency comparison.
3. **Failures are recorded, never folded into accuracy.**

| outcome | meaning |
|---|---|
| `answered` | text came back; the fields were scored |
| `malformed` | text came back; none of the fields parsed |
| `rejected_capacity` | HTTP 400 naming context length / token limits: the cliff |
| `timeout` | no bytes within the per-read timeout |
| `server_error` | any other non-2xx |
| `connection_error` | could not connect: server down or crashed |

Accuracy is computed over `answered` items only; the other counts are
reported beside it.

## Partition mode

NVIDIA: enable MIG, create instances, then pass the MIG UUIDs from
`nvidia-smi -L` (auto-detected if `--devices` is omitted):

    sudo nvidia-smi -i 0 -mig 1            # needs a drained GPU / reset
    sudo nvidia-smi mig -cgi <profile ids> -C
    python -m bench run --mode partition --n 7 --engine vllm --model <id> \
        --devices MIG-xxx,MIG-yyy,...

AMD MI300X: switch to CPX (and NPS4 if you want memory split as well) with
no processes on the GPU, then pass the device indices:

    sudo amd-smi set --compute-partition CPX
    sudo amd-smi set --memory-partition NPS4
    python -m bench run --mode partition --n 8 --engine vllm --model <id> \
        --devices 0,1,2,3,4,5,6,7

Note CPX cuts compute per XCD but NPS4 splits memory into four quadrants,
so two partitions share each quadrant; confirm with `amd-smi static --partition`.
The AMD path is in the launch plan but has not been run on hardware.

## Radeon RX (RDNA3, e.g. RX 7900 XTX) quick path

No `rocm-smi` needed: the harness reads GPU name, VRAM, utilisation,
memory, power, temperature and clock straight from the amdgpu sysfs.
Partition mode does not exist on these cards (CPX is MI300-class), so run
`process` and `logical`.

Engine: build `llama-server` with HIP (needs the ROCm toolchain in `/opt/rocm`):

    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
    HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
      cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release -j
    ln -s "$PWD/build/bin/llama-server" ~/.local/bin/llama-server   # or add to PATH

If there is no `/opt/rocm` toolchain, the prebuilt `ubuntu-vulkan-x64`
asset from the llama.cpp Releases page runs on the Mesa RADV driver with no
compile.

Model: Qwen3-1.7B Q8_0 (Apache-2.0, ungated). Its KV cache takes 112 KiB per
token in the memory records here, so seven 8k contexts need about 6 GiB of
KV cache and seven 16k contexts about 12 GiB, on top of seven copies of the
weights. Qwen3 thinks by default; pass `--no-think` so the answer budget is
not spent on `<think>`.

    pip install huggingface_hub
    hf download Qwen/Qwen3-1.7B-GGUF --include "*Q8_0*" --local-dir models/qwen3-1.7b
    python -m bench run --mode process --n 1-7 --engine llama --no-think \
        --model models/qwen3-1.7b/Qwen3-1.7B-Q8_0.gguf --max-model-len 8192 \
        --lengths 1024,2048,4096,8192 --items 20

## Containers (and vLLM on MIG)

`--container-image IMAGE` runs every instance in its own container, pinned
to one device (`--gpus device=<MIG UUID or index>` on NVIDIA), with host
networking so ports work as usual. Two flavours:

- `--container-image vllm/vllm-openai:<tag>` runs the image's own vLLM.
- `--container-image mi-bench-runtime --container-venv ~/MultiInstances/.venv`
  runs the host venv's engine inside a minimal image (`docker/runtime.Dockerfile`):
  identical software to bare-metal runs, only the device isolation changes.

Why: on bare metal, vLLM 0.30.0 starts on one MIG slice but fails on a
second (`NVMLError_InvalidArgument` while resolving the device); inside a
container the slice is presented as device 0. The four launch-failure
records under `results/` show it. `--parallel-start` launches every instance
at once and then waits for all of them: safe when each instance has its own
device (MIG slices), and it turns N one-minute vLLM container starts into
about one minute in total. Containers are named `mi-bench-<port>` and are
removed on teardown and by `bench cleanup`. Use `MI_DOCKER="sudo docker"` if
your user is not in the docker group.

## Engines

**vLLM**: the plan uses `--enable-chunked-prefill` /
`--no-enable-chunked-prefill` (check your version's spelling) and
`--served-model-name bench` so the client never changes.

**llama-server** (CUDA, HIP or Vulkan build; the practical route on Radeon RX
cards). `-c` is the total context across `--parallel` slots, so in logical
mode the plan sets `-c = max_model_len × N`: fixed slots of `max_model_len`
each by default, or one shared pool of that total with `--llama-unified-kv`.
`--llama-flash-attn` emits `-fa on` (recent builds; older builds take a
bare `-fa`).

## Results, reports, memory and throughput

See `results/README.md` for the file layout, the JSON contents, and what was
changed in the published files before release.

`python -m bench report` merges the results under `results/` for one GPU,
engine and model into one self-contained HTML document (`docs/report.html`
by default): no external resources, dark theme with a light toggle, print
stylesheet, a document header (`--doc-id`, `--rev`, `--status`, `--author`).
With several groups present it reports the one with the most runs; choose
with `--engine`, `--gpu` and `--max-model-len`. It takes the latest run per
(mode, N) and opens with two headline infographics, then per-mode bar
panels, line charts per L (accuracy, operand retrieval, failure rate,
determinism against N=1, wall-clock throughput, × one instance, TTFT,
answer-writing speed, telemetry), the per-length tables and the run
inventory. The executive summary is generated from the numbers and marked
for editing before issue.

`python -m bench consolidated` writes the whole study as one document
(`docs/MultiInstances-report.html` by default): a summary table with one row
per section and mode, the three-modes schematic marked with where each mode
was tested, the headline infographics for every GPU, the memory section,
then one numbered section per GPU and engine, and a combined run inventory.
Sections come from `--section ROOT[:LABEL]`; by default `results`, plus
`results-mig1g` labelled as the fixed-slice MIG series when it exists.

Memory: `python -m bench memory` is a census. It starts each configuration
(mode, N, MIG layout), records what every instance holds on the GPU as the
engine itself reports it (weights, KV cache, working buffers; llama.cpp is
started with `-lv 5` so it prints them) plus NVIDIA's per-process and card
figures, then stops; no requests are sent. `memory-from-logs` builds the same
record from an earlier run's start-up logs (vLLM always prints its memory
summary). Records live in `results-memory/` and `results-memory-mig1g/`;
the consolidated report turns them into a stacked bar per mode and N showing
the share of the card holding weights, KV cache, working memory and nothing.
Every `run` also stores this record for the configuration it ran.

Throughput is always measured by wall clock: answered requests divided by
the time from the first request's start to the last one's finish, prompt
reading included. Per-stream answer-writing speed multiplied by N is not
used as a throughput measure: in batched mode a stream's writing is
interleaved with other streams' prompt reading, so that product can be
wrong by a factor of four.

    python scripts/throughput.py results/nvidia/nvidia-h100-pcie 8192,1024
    python scripts/throughput.py results/amd/radeon-rx-7900-xtx 8192
    python scripts/verify_h100.py          # completeness and consistency of an H100 sweep

`scripts/h100_session.sh` is the sweep as it was run on the H100: setup,
the process and logical sweeps, the MIG layouts, the container runs and the
memory census. It is written for a machine dedicated to the benchmark: it
installs packages with sudo and reconfigures the GPU. Read it before you run
it. `scripts/memory_from_logs.sh` records how the vLLM memory records were
built; it needs the runs' start-up logs, which are not in the repository.

## What was run, and what was not

Run on hardware, with results in this repository:

- all three modes on an NVIDIA H100 PCIe, N = 1 to 7, both engines; partition
  mode through NVIDIA MIG, with vLLM in the official `vllm/vllm-openai:v0.30.0`
  container image
- process and logical modes on a Radeon RX 7900 XTX with llama.cpp
- the memory census on both cards

Checked without a GPU: `tests/smoke.sh`, which exercises the client, prompt
calibration, scoring, the capacity-rejection path, the sequential control and
the results writer against mock servers. For this release it was run on
Python 3.11, 3.12 and 3.13.

In the code but not exercised in any published run: AMD MI300X CPX
partitioning, `--mps`, `--sequential` on a real engine, `--tokenizer`,
`--llama-flash-attn`, the host-venv container flavour (`--container-venv`),
and vLLM on AMD. The llama.cpp build is not recorded in the result files
(`engine_version` is null for those runs).

## About the published results

The result files were produced by earlier versions of this harness. Two
things differ from what the current code would write:

- **The probe's filler text.** Version 1.0.0 replaced the vocabulary of the
  filler lines. The ledger mechanism, seeds, sizes, questions and scoring are
  unchanged, and for a given `(seed, L, index)` the twelve ledger values and
  the three recall questions are the same as in the published runs. The
  filler lines differ, and with them the prompt hashes and the operands of
  the sum question. The published prompts therefore cannot be regenerated
  from this code, and a new run is comparable in kind, not answer for answer.
  The new text has passed the smoke test; it has not been run against a real
  model. Files written by 1.0 and later record `config.probe.vocabulary`.
- **Machine identifiers.** Home-directory paths and device identifiers were
  replaced with placeholders; `results/README.md` lists exactly what. No
  measurement was changed.

Where a (mode, N) cell has several files, reports use the latest. The
earlier files, including four launch failures, are kept for the record.

## Roadmap

- `bench capacity`: binary-search the largest context at which N instances
  all start, per mode (the cliff as a launch-time measurement).
- `docs/`: per-vendor setup guides for time-slice, MPS, MIG, CPX/NPS4.
- More hardware and model sizes.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`. Copyright 2026 The Cloneddodo Team.

## Trademarks

NVIDIA is a trademark and/or registered trademark of NVIDIA Corporation in the
U.S. and other countries. AMD and Radeon are trademarks of Advanced Micro
Devices, Inc. Other product names are used for identification only and may be
trademarks of their respective owners. This project is independent: it is not
affiliated with, sponsored by or endorsed by any of these companies.
