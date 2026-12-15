#!/usr/bin/env bash
set -euo pipefail

export DS_ENGRAM_BACKEND=mmap
export DS_KV_VRAM_MAX_TOKS="${DS_KV_VRAM_MAX_TOKS:-1048576}"
export DS_PROFILE_STEP="${DS_PROFILE_STEP:-1}"

mkdir -p /work/results
LOG="/work/results/server_1m_10needles.log"
OUT="/work/results/scale_1m_10needles.json"

echo "=== STARTING ds serve (Final Lossless EXP #8c, DS_KV_VRAM_MAX_TOKS=${DS_KV_VRAM_MAX_TOKS}, max-num-seqs=64) ==="
./target/release/ds serve --host 127.0.0.1 --port 8002 --max-num-seqs 64 > "$LOG" 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 240); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "SERVER CRASHED DURING BOOT:"
    tail -n 60 "$LOG"
    exit 1
  fi
  if curl -sf http://127.0.0.1:8002/health >/dev/null 2>&1; then
    echo "SERVER HEALTHY after ${i}s"
    break
  fi
  sleep 1
done

echo "Waiting 25s for idle warmup queue..."
sleep 25
echo "=== PRE-1M MEMORY ==="
free -h
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

echo "=== 1M-TOKEN MULTI-TURN LOSSLESS & DETERMINISM BENCH ==="
python3 -u /work/scripts/bench_1m_determinism.py --url http://127.0.0.1:8002 --segments 2070 --out "$OUT"

echo "=== POST-1M MEMORY ==="
free -h
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
grep -E "PROFILE_PREFIX_SAVE|PROFILE_PREFIX_RESTORE|PROFILE_DECODE_STEP" "$LOG" | tail -n 25 || true
