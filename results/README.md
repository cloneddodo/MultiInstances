# Results

One JSON file per (mode, N) run:

    results/<vendor>/<gpu-slug>/<mode>/n<N>_<engine>_<UTC timestamp>.json

    results/nvidia/nvidia-h100-pcie/process/n3_vllm_20261004-232208.json
    results/amd/radeon-rx-7900-xtx/logical/n7_llama_20261005-134403.json

Each file is self-describing: the environment that produced it, the exact
launch command of every instance, every pinned engine setting, the probe
parameters, every item with its outcome and timings, 1 Hz GPU telemetry,
and a per-L summary.

## The four folders

| folder | what it holds |
|---|---|
| `results/` | the main series: every mode, engine and N on each GPU. In partition mode the slice is sized to N (the largest equal slice that fits N times) |
| `results-mig1g/` | the fixed-slice series: every instance on a 1g.10gb MIG slice, N = 1 to 7 |
| `results-memory/` | memory records for the main series: what each instance holds on the GPU. llama.cpp records come from a census (`bench memory`), vLLM records from the start-up logs of the measured runs (`bench memory-from-logs`) |
| `results-memory-mig1g/` | memory records for the fixed-slice series, made the same way |

Where a (mode, N) cell has more than one file, the latest is the one every
report uses. The earlier files are kept for the record: runs repeated after
a harness fix, and four launch failures (vLLM installed directly on the host
could not start on a second MIG slice; those cells were re-run in containers).

## What was changed before publication

Machine-identifying strings were replaced with placeholders by plain text
substitution, and nothing else was touched:

- home-directory paths now read `/home/user/MultiInstances/...`
- GPU and MIG device UUIDs now read `GPU-00000000-0000-0000-0000-00000000000N`
  and `MIG-00000000-0000-0000-0000-0000000000NN`, numbered in order of first
  use, so two devices that differed still differ
- one driver-level device id (`GUID`) on the AMD card reads `redacted`

No measurement, answer, timing, setting or count was changed.

The files were produced with harness versions before 1.0, whose probe used
a different filler vocabulary (see the top-level README). The `prompt_sha1`
values therefore cannot be regenerated with the current code; files written
by 1.0 and later carry `config.probe.vocabulary`.

## Adding your own results

Run the same command on your GPU. To keep your runs apart from the published
ones, write them to a folder of your own (`--results-root my-results`) and
point `report` at it.

A results file records the machine it ran on: absolute paths, device UUIDs
and, for launch failures, log excerpts. Read yours before you publish it.
