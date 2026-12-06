#!/usr/bin/env bash
# Harness smoke test without a GPU: two oracle mock servers, one of which
# rejects prompts over 40,000 characters to simulate the capacity cliff.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 tests/mock_server.py --port 8000 --reject-over 40000 --delay 0.01 & P0=$!
python3 tests/mock_server.py --port 8001 --delay 0.01 & P1=$!
trap 'kill $P0 $P1 2>/dev/null || true' EXIT
sleep 1
OUT=$(mktemp -d)
python3 -m bench run --mode process --n 2 --engine vllm --model mock --vendor none \
  --lengths 2048,8192,16384 --items 4 --skip-launch --results-root "$OUT" --log-dir "$OUT/logs"
python3 -m bench run --mode logical --n 3 --engine vllm --model mock --vendor none \
  --lengths 2048 --items 3 --skip-launch --sequential --results-root "$OUT" --log-dir "$OUT/logs"
for f in $(find "$OUT" -name '*.json' | sort); do python3 -m bench summarise "$f"; echo; done
echo "smoke test passed; results in $OUT"
