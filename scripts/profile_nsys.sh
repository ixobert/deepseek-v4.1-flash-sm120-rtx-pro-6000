#!/usr/bin/env bash
set -euo pipefail

# Clean 40-layer TP=4 Nsight Systems profiler (decode + 4K prefill)
nsys launch --trace=cuda --cuda-graph-trace=node --session-new=dsprof \
  ./target/release/ds serve --host 127.0.0.1 --port 8002 --engine gb300 --max-num-seqs 16 > /tmp/ds_serve.log 2>&1 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; wait $SRV_PID 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 180); do
  if ! kill -0 $SRV_PID 2>/dev/null; then
    echo "ds serve exited early:"
    cat /tmp/ds_serve.log
    exit 1
  fi
  if python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=1)' 2>/dev/null; then
    echo "READY at ${i}s"
    READY=1
    break
  fi
  sleep 1
done
[ "$READY" = "1" ] || { echo "TIMEOUT"; tail -n 30 /tmp/ds_serve.log; exit 1; }

# Warmup 1 short call
python3 - << 'PY'
import json, urllib.request
body = json.dumps({"model":"deepseek-v4.1-flash-1214","input":"Hi","temperature":0.0,"max_output_tokens":8,"reasoning":{"effort":"none"}}).encode()
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8002/v1/responses", data=body, headers={"Content-Type":"application/json"}), timeout=60).read()
PY

# Profile 1: C=1 decode (256 tokens)
nsys start --session=dsprof --force-overwrite=true -o /tmp/prof_decode
python3 - << 'PY'
import json, time, urllib.request
t0 = time.perf_counter()
body = json.dumps({"model":"deepseek-v4.1-flash-1214","input":"Write a Python function fib(n) that prints fib(10).","temperature":0.0,"top_p":1.0,"max_output_tokens":256,"reasoning":{"effort":"none"}}).encode()
d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8002/v1/responses", data=body, headers={"Content-Type":"application/json"}), timeout=120).read().decode())
print("DECODE:", d.get("usage",{}), f"{time.perf_counter()-t0:.3f}s")
PY
nsys stop --session=dsprof

# Profile 2: 4K prefill
nsys start --session=dsprof --force-overwrite=true -o /tmp/prof_prefill
python3 - << 'PY'
import json, time, urllib.request
filler = "The quick brown fox jumps over the lazy dog. " * 220
prompt = filler + "\nRemember this secret code: ALPHA-7391-OMEGA.\n" + filler + "\nWhat is the secret code? Reply with only the code."
t0 = time.perf_counter()
body = json.dumps({"model":"deepseek-v4.1-flash-1214","input":prompt,"temperature":0.0,"top_p":1.0,"max_output_tokens":16,"reasoning":{"effort":"none"}}).encode()
d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8002/v1/responses", data=body, headers={"Content-Type":"application/json"}), timeout=120).read().decode())
print("PREFILL:", d.get("usage",{}), f"{time.perf_counter()-t0:.3f}s")
PY
nsys stop --session=dsprof

echo "================ TOP KERNELS: C=1 DECODE (B=6 VERIFY + B=5 DSPARK) ================"
nsys stats --report cuda_gpu_kern_sum /tmp/prof_decode.nsys-rep 2>&1 | head -n 45

echo "================ TOP KERNELS: 4K PREFILL (4,433 TOKENS) ================"
nsys stats --report cuda_gpu_kern_sum /tmp/prof_prefill.nsys-rep 2>&1 | head -n 45
