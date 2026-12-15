#!/usr/bin/env bash
set -euo pipefail

BACKEND="${1:-uring}"
OUT_TAG="${2:-$BACKEND}"
SUITES="${3:-gates,c1_6k,c8_6k,c16_6k,c32_6k,c64_6k,c8_64k,c8_128k,c4_256k}"

export DS_ENGRAM_BACKEND="$BACKEND"
export DS_ENGRAM_CACHE_GIB="${DS_ENGRAM_CACHE_GIB:-16}"
export DS_PROFILE_STEP="${DS_PROFILE_STEP:-1}"

mkdir -p /work/results
LOG="/work/results/server_${OUT_TAG}.log"
OUT="/work/results/scale_${OUT_TAG}.json"

echo "=== STARTING ds serve (backend=${BACKEND}, cache=${DS_ENGRAM_CACHE_GIB} GiB, max-num-seqs=64) ==="
./target/release/ds serve --host 127.0.0.1 --port 8002 --max-num-seqs 64 > "$LOG" 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true' EXIT

HEALTHY=0
for i in $(seq 1 240); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "SERVER CRASHED DURING BOOT:"
    tail -n 80 "$LOG"
    exit 1
  fi
  if curl -sf http://127.0.0.1:8002/health >/dev/null 2>&1; then
    echo "SERVER HEALTHY after ${i}s"
    HEALTHY=1
    break
  fi
  sleep 1
done

if [ "$HEALTHY" -ne 1 ]; then
  echo "SERVER TIMED OUT WAITING FOR HEALTH:"
  tail -n 60 "$LOG"
  exit 1
fi

echo "Waiting 25s for idle warmup queue..."
sleep 25
echo "=== POST-BOOT MEMORY ==="
free -h
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
grep -iE "engram|uring|max_batch|warmup|ready|loaded" "$LOG" | tail -n 25 || true

echo "=== PARITY BENCH (${OUT_TAG}) ==="
python3 -u /work/scripts/bench_parity.py

echo "=== SCALE BENCH (${OUT_TAG}) ==="
python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites "$SUITES" --out "$OUT"

echo "=== POST-SCALE MEMORY ==="
free -h
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
