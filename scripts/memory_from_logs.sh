#!/usr/bin/env bash
# vLLM memory records for the H100 study, built from the start-up logs of the
# measured runs (no GPU needed). This is how the vLLM records under results-memory/
# were made. The logs are not part of the repository, so without them this stops
# before touching anything.
set -u
cd "$(dirname "$0")/.."
for d in logs-h100 logs-h100-run2 logs-h100-run3; do
  [ -d "$d" ] || { echo "start-up logs not found ($d): nothing changed"; exit 1; }
done
G="NVIDIA H100 PCIe"; C=81559    # card memory as nvidia-smi reports it (memory.total)
# rebuild from scratch: earlier vLLM records from logs are replaced (census records are untouched)
rm -f results-memory/nvidia/*/*/*vllm*_mem.json results-memory-mig1g/nvidia/*/*/*vllm*_mem.json
F() { python3 -m bench memory-from-logs --engine vllm --gpu-name "$G" --card-mib $C --model Qwen/Qwen3-1.7B "$@"; }
for n in 1 2 3 4 5 6 7; do F --logs logs-h100/process-n$n --mode process --n $n; done
for n in 1 2 3 4 5 6 7; do F --logs logs-h100/logical-n$n --mode logical --n $n; done
# main partition series: largest equal slice per N (container runs, second H100 session)
for spec in 1:7g.80gb 2:3g.40gb 3:2g.20gb 4:1g.20gb 7:1g.10gb; do
  n=${spec%%:*}; F --logs logs-h100-run2/partition-n$n --mode partition --n $n --layout ${spec##*:}; done
for n in 5 6; do F --logs logs-h100-run3/mig1g-vllm/partition-n$n --mode partition --n $n --layout 1g.10gb; done
# fixed-slice series (third H100 session)
for n in 1 2 3 4 5 6 7; do
  F --logs logs-h100-run3/mig1g-vllm/partition-n$n --mode partition --n $n --layout 1g.10gb --results-root results-memory-mig1g; done
echo "done: $(ls results-memory/*/*/*/*vllm*_mem.json 2>/dev/null | wc -l) main records (expect 21), $(ls results-memory-mig1g/*/*/*/*vllm*_mem.json 2>/dev/null | wc -l) fixed-slice records (expect 7)"
