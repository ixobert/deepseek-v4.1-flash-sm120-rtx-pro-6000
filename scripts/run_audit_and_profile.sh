#!/usr/bin/env bash
set -euo pipefail
export DS_ENGRAM_BACKEND=mmap
export DS_PROFILE_STEP=1
mkdir -p /work/results

start_srv() {
  local log="$1"
  shift
  "$@" ./target/release/ds serve --host 127.0.0.1 --port 8002 --max-num-seqs 64 > "$log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 240); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "SERVER CRASHED:"
      tail -n 60 "$log"
      exit 1
    fi
    if curl -sf http://127.0.0.1:8002/health >/dev/null 2>&1; then
      echo "HEALTHY after ${i}s"
      break
    fi
    sleep 1
  done
  sleep 25
}

stop_srv() {
  if [ -n "${SRV_PID:-}" ]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
}
trap stop_srv EXIT

echo "=== PASS 1: DEFAULT (BF16-wire FFN AR) PARITY + PREFIX PROFILE ==="
start_srv /work/results/server_prof_bf16ar.log env
python3 -u /work/scripts/check_fp32_ar_parity.py --url http://127.0.0.1:8002 --out /work/results/parity_bf16ar.json
python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites gates,c1_6k,c16_6k,c32_6k
echo "=== PREFIX PROFILE LOGS ==="
grep -E "PROFILE_PREFIX_SAVE|PROFILE_PREFIX_RESTORE" /work/results/server_prof_bf16ar.log | head -n 40
stop_srv

echo "=== PASS 2: DS_PREFILL_FFN_AR_FP32=1 EXACT COMPARISON ==="
start_srv /work/results/server_prof_fp32ar.log env DS_PREFILL_FFN_AR_FP32=1
python3 -u /work/scripts/check_fp32_ar_parity.py --url http://127.0.0.1:8002 --out /work/results/parity_fp32ar.json --compare /work/results/parity_bf16ar.json
stop_srv
