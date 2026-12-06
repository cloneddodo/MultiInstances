#!/usr/bin/env bash
# MultiInstances session script for an NVIDIA MIG-capable card (e.g. H100 80 GB).
# Run on the GPU machine, from the repository folder, inside tmux. Steps can be chained:
#
#   bash scripts/h100_session.sh setup                     deps, vLLM, llama.cpp (CUDA), models
#   bash scripts/h100_session.sh llama-process llama-logical vllm-process vllm-logical
#   bash scripts/h100_session.sh phase-a                   = the four sweeps above, MIG off
#   bash scripts/h100_session.sh phase-b                   MIG on: partition at N = 7, 4, 3, 2, 1
#   bash scripts/h100_session.sh status                    results written so far
#
# Containerised vLLM on MIG (bare-metal vLLM cannot use a second MIG slice):
#   bash scripts/h100_session.sh setup-vllm docker-setup vllm-mig
#
# VRAM census for llama.cpp (start each configuration, record memory, stop):
#   bash scripts/h100_session.sh setup-census mem-census
#
# Fixed-slice MIG series (1g.10gb x N, N = 1..7, llama.cpp + vLLM 0.30.0 image);
# N = 5, 6 also complete the main partition series:
#   bash scripts/h100_session.sh setup-mig mig-fixed
#
# For a machine dedicated to the benchmark: setup steps install packages with
# sudo, MIG steps reconfigure the GPU, and every step first stops any inference
# server left over from an interrupted run. Every (mode, N) writes its own JSON
# as it finishes, so an interruption loses only the run in progress.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { sed -n '2,24p' "$0"; exit 1; }   # help only: no log written
mkdir -p logs
LOG=logs/session-$(date -u +%Y%m%d-%H%M%S)-$(echo "$*" | tr ' ' '+').log
exec > >(tee -a "$LOG") 2>&1

GGUF=models/qwen3-1.7b/Qwen3-1.7B-Q8_0.gguf
HFMODEL=Qwen/Qwen3-1.7B
COMMON=(--no-think --max-model-len 8192 --lengths 1024,2048,4096,8192 --items 20)
export PATH="$HOME/.local/bin:$PATH"

activate() { [ -d .venv ] || python3 -m venv .venv; source .venv/bin/activate; }
step() { echo; echo "######## $* ########  $(date -u +%H:%M:%S)"; }
apt_ready() {   # Ubuntu's background updates hold the package lock; wait them out
  sudo systemctl stop unattended-upgrades 2>/dev/null || true
  while pgrep -f unattended-upgrade >/dev/null; do echo "waiting for Ubuntu's background updates..."; sleep 10; done
}
clean() { python -m bench cleanup; }
mig_off() {
  if nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader | grep -qi enabled; then
    echo "MIG is on; turning it off"
    sudo nvidia-smi mig -dci >/dev/null 2>&1 || true
    sudo nvidia-smi mig -dgi >/dev/null 2>&1 || true
    sudo nvidia-smi -i 0 -mig 0
  fi
}

install_vllm() {
  step "python venv + vLLM"
  [ -d .venv ] || python3 -m venv .venv
  activate
  pip install -q -U pip uv
  uv pip install vllm huggingface_hub --torch-backend=auto
  # recent vLLM defaults to CUDA 13; on a driver older than R580 use the CUDA 12.x build
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${DRV:-0}" -lt 580 ]; then
    VER=$(python -c "import importlib.metadata as m; print(m.version('vllm').split('+')[0])")
    WHL=$(curl -s "https://api.github.com/repos/vllm-project/vllm/releases/tags/v$VER" \
          | grep -o "vllm-$VER+cu12[89][^\"]*x86_64.whl" | sort -u | head -1)
    if [ -n "$WHL" ]; then
      CU=$(echo "$WHL" | grep -o 'cu12[89]')
      echo "driver R$DRV < 580: installing $WHL"
      uv pip install "https://github.com/vllm-project/vllm/releases/download/v$VER/$WHL" \
        --extra-index-url "https://download.pytorch.org/whl/$CU" --reinstall-package vllm
    else
      echo "!! no CUDA 12 build for vLLM $VER; pin an older vLLM"
    fi
  fi
  python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok:', torch.cuda.is_available()); print('vllm', vllm.__version__)"
}

build_llama() {
  step "llama.cpp (CUDA, sm_90)"
  NVCC=$(command -v nvcc || ls /usr/local/cuda/bin/nvcc 2>/dev/null || true)
  if [ -z "$NVCC" ]; then echo "!! no nvcc found; install the CUDA toolkit and rerun setup"; exit 1; fi
  export PATH="$(dirname "$NVCC"):$PATH"
  [ -d ~/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
  cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
  cmake --build ~/llama.cpp/build -j"$(nproc)" --target llama-server
  mkdir -p ~/.local/bin && ln -sf ~/llama.cpp/build/bin/llama-server ~/.local/bin/llama-server
  llama-server --list-devices
}

do_setup() {
  step "apt"
  apt_ready
  sudo apt-get update -y
  sudo apt-get install -y cmake build-essential git tmux rsync python3-venv libcurl4-openssl-dev
  install_vllm
  build_llama
  step "models"
  hf download Qwen/Qwen3-1.7B-GGUF --include "*Q8_0*" --local-dir models/qwen3-1.7b
  hf download "$HFMODEL"
  step "environment as the harness sees it"
  python -m bench env --engine vllm | head -20
  echo "setup done"
}

do_setup_vllm() {   # lighter setup for the container MIG session: no llama.cpp
  step "apt"
  apt_ready
  sudo apt-get update -y
  sudo apt-get install -y git tmux rsync curl python3-venv
  install_vllm
  step "model"
  hf download "$HFMODEL"
  echo "setup-vllm done"
}

detect_docker() {
  if docker info >/dev/null 2>&1; then export MI_DOCKER=docker
  elif sudo docker info >/dev/null 2>&1; then export MI_DOCKER="sudo docker"
  else echo "!! docker is not available on this machine"; return 1; fi
  echo "using: $MI_DOCKER"
}

do_docker_setup() {
  step "docker + NVIDIA container toolkit"
  detect_docker || exit 1
  if ! $MI_DOCKER run --rm --gpus all ubuntu:24.04 nvidia-smi -L; then
    echo "installing the NVIDIA Container Toolkit"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    apt_ready; sudo apt-get update -y && sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    $MI_DOCKER run --rm --gpus all ubuntu:24.04 nvidia-smi -L || { echo "!! GPU not visible in containers"; exit 1; }
  fi
  step "runtime image (host venv in container)"
  $MI_DOCKER build -t mi-bench-runtime -f docker/runtime.Dockerfile docker/
  echo "docker-setup done"
}

VLLM_IMAGE=vllm/vllm-openai:v0.30.0

do_setup_mig() {   # llama.cpp + both model formats + Docker/toolkit + the vLLM image
  step "apt"
  apt_ready
  sudo apt-get update -y
  sudo apt-get install -y cmake build-essential git tmux rsync curl python3-venv libcurl4-openssl-dev
  command -v docker >/dev/null || sudo apt-get install -y docker.io
  activate
  pip install -q -U pip huggingface_hub
  build_llama
  step "models"
  hf download Qwen/Qwen3-1.7B-GGUF --include "*Q8_0*" --local-dir models/qwen3-1.7b
  hf download "$HFMODEL"
  step "docker + NVIDIA container toolkit"
  detect_docker || exit 1
  if ! $MI_DOCKER run --rm --gpus all ubuntu:24.04 nvidia-smi -L; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    apt_ready; sudo apt-get update -y && sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    $MI_DOCKER run --rm --gpus all ubuntu:24.04 nvidia-smi -L || { echo "!! GPU not visible in containers"; exit 1; }
  fi
  $MI_DOCKER rmi ubuntu:24.04 >/dev/null 2>&1 || true
  step "vLLM image $VLLM_IMAGE"
  $MI_DOCKER pull "$VLLM_IMAGE"
  df -h / | tail -1
  echo "setup-mig done"
}

MEMARGS=(--no-think --max-model-len 8192)

do_setup_census() {   # llama.cpp and the GGUF model only
  step "apt"
  apt_ready
  sudo apt-get update -y
  sudo apt-get install -y cmake build-essential git tmux rsync curl python3-venv libcurl4-openssl-dev
  activate
  pip install -q -U pip huggingface_hub
  build_llama
  step "model"
  hf download Qwen/Qwen3-1.7B-GGUF --include "*Q8_0*" --local-dir models/qwen3-1.7b
  echo "setup-census done"
}

do_mem_census() {   # every mode, N and MIG layout measured in the study; no requests sent
  activate; clean; mig_off
  step "census: process 1-7"
  python -m bench memory --mode process --n 1-7 --engine llama --model "$GGUF" "${MEMARGS[@]}"
  step "census: logical 1-7"
  python -m bench memory --mode logical --n 1-7 --engine llama --model "$GGUF" "${MEMARGS[@]}" --llama-unified-kv
  step "MIG on"
  sudo nvidia-smi -i 0 -mig 1
  for spec in 1:0 2:9 3:14 4:15 5:19 6:19 7:19; do
    N=${spec%%:*}; P=${spec##*:}
    step "census: partition N=$N (profile $P, the main series layout)"
    mig_layout "$N" "$P"
    python -m bench memory --mode partition --n "$N" --engine llama --model "$GGUF" "${MEMARGS[@]}" --parallel-start
    clean
  done
  for N in 1 2 3 4; do
    step "census: fixed 1g.10gb slices N=$N"
    mig_layout "$N" 19
    python -m bench memory --mode partition --n "$N" --engine llama --model "$GGUF" "${MEMARGS[@]}" \
      --parallel-start --results-root results-memory-mig1g
    clean
  done
  step "N = 5, 6, 7 of the main series are also 1g.10gb: add them to the fixed-slice census"
  for f in results-memory/*/*/partition/n[567]_llama_*_mem.json; do
    [ -e "$f" ] || continue
    d="results-memory-mig1g/${f#results-memory/}"; mkdir -p "$(dirname "$d")"; cp -v "$f" "$d"
  done
  step "MIG off"
  mig_off
  echo "mem-census done: $(ls results-memory/*/*/*/*_mem.json 2>/dev/null | wc -l) records (expect 21)"
}

do_mig_fixed() {   # every instance on a 1g.10gb slice, N = 1..7, both engines
  activate; detect_docker || exit 1; clean
  step "MIG on"
  sudo nvidia-smi -i 0 -mig 1
  for N in 1 2 3 4 5 6 7; do
    step "fixed 1g.10gb slices: N=$N"
    mig_layout "$N" 19
    python -m bench run --mode partition --n "$N" --engine llama --model "$GGUF" "${COMMON[@]}" \
      --results-root results-mig1g --log-dir logs/mig1g-llama
    clean
    python -m bench run --mode partition --n "$N" --engine vllm --model "$HFMODEL" "${COMMON[@]}" \
      --container-image "$VLLM_IMAGE" --parallel-start --results-root results-mig1g --log-dir logs/mig1g-vllm
    clean
  done
  step "MIG off"
  mig_off
  step "N = 5, 6 are also the largest-equal-slice layouts: add them to the main partition series"
  for f in results-mig1g/*/*/partition/n[56]_*.json; do
    [ -e "$f" ] || continue
    d="results/${f#results-mig1g/}"; mkdir -p "$(dirname "$d")"; cp -v "$f" "$d"
  done
  echo "mig-fixed done: $(ls results-mig1g/*/*/partition/*.json 2>/dev/null | wc -l) of 14 runs written"
}

mig_layout() {   # mig_layout <N> <profile-id>
  sudo nvidia-smi mig -dci >/dev/null 2>&1 || true
  sudo nvidia-smi mig -dgi >/dev/null 2>&1 || true
  sudo nvidia-smi mig -cgi "$(yes "$2" | head -n "$1" | paste -sd,)" -C >/dev/null
  nvidia-smi -L
}

container_smoke() {   # container_smoke <tag> <args...>: 3 items on 2 slices, where bare metal failed
  local d=/tmp/ctest-$1; shift
  rm -rf "$d"
  python -m bench run --mode partition --n 2 --engine vllm --model "$HFMODEL" --no-think \
    --max-model-len 8192 --lengths 1024 --items 3 --results-root "$d" --log-dir "$d/logs" "$@"
  clean
  ls "$d"/*/*/partition/*.json >/dev/null 2>&1 && ! grep -rq '"launch_failed": true' "$d"
}

do_vllm_mig() {
  activate; detect_docker || exit 1; clean
  step "MIG on"
  sudo nvidia-smi -i 0 -mig 1
  step "choosing the container route (2 slices)"
  mig_layout 2 9
  CARGS=(--container-image mi-bench-runtime --container-venv "$PWD/.venv")
  if container_smoke venv "${CARGS[@]}"; then
    echo "route: host venv in container (same vLLM build as the bare-metal runs)"
  else
    echo "host-venv route failed (logs in /tmp/ctest-venv/logs); trying the official image"
    $MI_DOCKER pull vllm/vllm-openai:v0.29.0-cu129
    CARGS=(--container-image vllm/vllm-openai:v0.29.0-cu129)
    if container_smoke image "${CARGS[@]}"; then
      echo "route: official image vllm/vllm-openai:v0.29.0-cu129 (different vLLM version)"
    else
      echo "!! both container routes failed; logs in /tmp/ctest-*/logs"; mig_off; exit 1
    fi
  fi
  for spec in 1:0 2:9 3:14 4:15 7:19; do
    N=${spec%%:*}; P=${spec##*:}
    step "vLLM in containers, partition N=$N (profile $P)"
    mig_layout "$N" "$P"
    python -m bench run --mode partition --n "$N" --engine vllm --model "$HFMODEL" "${COMMON[@]}" "${CARGS[@]}"
    clean
  done
  step "MIG off"
  mig_off
  echo "vllm-mig done"
}

sweep() {   # sweep <mode> <engine> [extra args]
  local mode=$1 engine=$2; shift 2
  local model=$GGUF; [ "$engine" = vllm ] && model=$HFMODEL
  step "$engine $mode 1-7"
  activate; mig_off; clean
  python -m bench run --mode "$mode" --n 1-7 --engine "$engine" --model "$model" "${COMMON[@]}" "$@"
}

do_phase_b() {
  activate; clean
  step "MIG on"
  sudo nvidia-smi -i 0 -mig 1
  # N:profile-id from `nvidia-smi mig -lgip` on an H100 80 GB
  for spec in 7:19 4:15 3:14 2:9 1:0; do
    N=${spec%%:*}; P=${spec##*:}
    step "partition N=$N (profile $P)"
    sudo nvidia-smi mig -dci >/dev/null 2>&1 || true
    sudo nvidia-smi mig -dgi >/dev/null 2>&1 || true
    sudo nvidia-smi mig -cgi "$(yes "$P" | head -n "$N" | paste -sd,)" -C
    nvidia-smi -L
    python -m bench run --mode partition --n "$N" --engine llama --model "$GGUF" "${COMMON[@]}"; clean
    python -m bench run --mode partition --n "$N" --engine vllm --model "$HFMODEL" "${COMMON[@]}"; clean
  done
  step "MIG off"
  mig_off
  echo "phase B done"
}

[ $# -gt 0 ] || { sed -n '2,24p' "$0"; exit 1; }
for arg in "$@"; do
  case "$arg" in
    setup)          do_setup ;;
    setup-vllm)     do_setup_vllm ;;
    docker-setup)   do_docker_setup ;;
    vllm-mig)       do_vllm_mig ;;
    setup-mig)      do_setup_mig ;;
    mig-fixed)      do_mig_fixed ;;
    setup-census)   do_setup_census ;;
    mem-census)     do_mem_census ;;
    llama-process)  sweep process llama ;;
    llama-logical)  sweep logical llama --llama-unified-kv ;;
    vllm-process)   sweep process vllm ;;
    vllm-logical)   sweep logical vllm ;;
    phase-a)        sweep process llama; sweep logical llama --llama-unified-kv
                    sweep process vllm;  sweep logical vllm ;;
    phase-b)        do_phase_b ;;
    status)         find results -name '*.json' | sort ;;
    *) echo "unknown step: $arg"; sed -n '2,24p' "$0"; exit 1 ;;
  esac
done
echo "all requested steps done: $*"
