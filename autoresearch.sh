#!/usr/bin/env bash
# pi-autoresearch reproducible build + test + benchmark + accuracy-gate contract for ds-sm120 on sfuture.
#
# Usage:
#   ./autoresearch.sh [--tag NAME] [--suites SUITES] [--skip-build] [--run-unit-tests] [--profile-nsys]
#
# Emits machine-parseable `METRIC name=value` lines and exits non-zero if ANY accuracy/determinism gate fails.
set -euo pipefail

TAG="run"
SUITES="gates,c1_6k,c8_6k,c16_6k,c8_64k"
SKIP_BUILD=0
RUN_UNIT_TESTS=0
PROFILE_NSYS=0
PROFILE_STEP=0
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_no_pass}"
SFUTURE_HOST="${SFUTURE_HOST:-future@192.168.2.193}"
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_DIR="/home/future/src/ds-sm120"
BUILD_IMAGE="ghcr.io/local-inference-lab/vllm:release-10152026"

while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --suites) SUITES="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --run-unit-tests) RUN_UNIT_TESTS=1; shift ;;
    --profile-nsys) PROFILE_NSYS=1; shift ;;
    --profile-step) PROFILE_STEP=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SSH_OPTS=(-i "$SSH_KEY" -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)

echo "=== [autoresearch] TAG=${TAG} SUITES=${SUITES} SKIP_BUILD=${SKIP_BUILD} ==="

# 1. Sync source files cleanly to sfuture (preserving mtimes for incremental Cargo/nvcc builds)
rsync -az --checksum \
  --exclude='.git' \
  --exclude='target' \
  --exclude='models' \
  --exclude='results' \
  --exclude='autoresearch.jsonl' \
  -e "ssh ${SSH_OPTS[*]}" \
  "${LOCAL_DIR}/crates/" "${SFUTURE_HOST}:${REMOTE_DIR}/crates/"
rsync -az --checksum \
  -e "ssh ${SSH_OPTS[*]}" \
  "${LOCAL_DIR}/Cargo.toml" "${LOCAL_DIR}/Cargo.lock" \
  "${LOCAL_DIR}/deploy/" "${LOCAL_DIR}/scripts/" \
  "${SFUTURE_HOST}:${REMOTE_DIR}/" 2>/dev/null || true
rsync -az --checksum -e "ssh ${SSH_OPTS[*]}" "${LOCAL_DIR}/scripts/" "${SFUTURE_HOST}:${REMOTE_DIR}/scripts/"
rsync -az --checksum -e "ssh ${SSH_OPTS[*]}" "${LOCAL_DIR}/deploy/" "${SFUTURE_HOST}:${REMOTE_DIR}/deploy/"

# 2. Build (if requested) + Run isolated benchmark container on sfuture (exact production env)
REMOTE_SCRIPT=$(cat <<'EOS'
set -euo pipefail
TAG="__TAG__"
SUITES="__SUITES__"
SKIP_BUILD="__SKIP_BUILD__"
RUN_UNIT_TESTS="__RUN_UNIT_TESTS__"
PROFILE_NSYS="__PROFILE_NSYS__"
PROFILE_STEP="__PROFILE_STEP__"
BUILD_IMAGE="__BUILD_IMAGE__"
REMOTE_DIR="__REMOTE_DIR__"

# Ensure live vllm-slot-1 is stopped so all 4 GPUs are 100% free and uncontended
if docker ps --format '{{.Names}}' | grep -qx 'setup-machine-vllm-slot-1-1'; then
  echo "ERROR: setup-machine-vllm-slot-1-1 is still running! Stop it first to avoid GPU contention." >&2
  exit 3
fi

# Verify GPUs are idle
nvidia-smi --query-gpu=index,memory.used,memory.total,temperature.gpu --format=csv,noheader

if [ "$SKIP_BUILD" != "1" ]; then
  echo "=== [build] Compiling ds-sm120 (release, sm_120a) ==="
  T_B0=$(date +%s)
  docker run --rm --entrypoint bash \
    -v "${REMOTE_DIR}:/work" \
    -v /home/future/.cargo:/root/.cargo \
    -v /home/future/.rustup:/root/.rustup \
    -w /work \
    -e PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -e CARGO_HOME=/root/.cargo \
    -e RUSTUP_HOME=/root/.rustup \
    -e CUDA_HOME=/usr/local/cuda \
    -e LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    "${BUILD_IMAGE}" \
    -c 'cargo build --release --bin ds --offline'
  T_B1=$(date +%s)
  echo "METRIC build_s=$((T_B1 - T_B0))"
fi

if [ "$RUN_UNIT_TESTS" = "1" ]; then
  echo "=== [test] Running CUDA + Engram + Engine unit tests ==="
  docker run --rm --gpus all --ipc=host --security-opt seccomp=unconfined --entrypoint bash \
    -v "${REMOTE_DIR}:/work" \
    -v /home/future/.cargo:/root/.cargo \
    -v /home/future/.rustup:/root/.rustup \
    -w /work \
    -e PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -e CARGO_HOME=/root/.cargo \
    -e RUSTUP_HOME=/root/.rustup \
    -e CUDA_HOME=/usr/local/cuda \
    -e LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e CUDA_VISIBLE_DEVICES=1,2,0,3 \
    "${BUILD_IMAGE}" \
    -c 'cargo test --release --offline -p ds-cuda -- --test-threads=1 && cargo test --release --offline -p ds-engram && cargo test --release --offline -p ds-engine --lib engram_gpu'
fi

echo "=== [bench] Launching isolated ds serve (production C=16, 36G GDDR7 Engram, exact FP32 prefill AR) ==="
mkdir -p "${REMOTE_DIR}/results/autoresearch"

docker run --rm --gpus all --ipc=host \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  --ulimit stack=67108864:67108864 \
  --memory=110g \
  --entrypoint bash \
  -v "${REMOTE_DIR}:/work" \
  -v /mnt/nvme2/huggingface:/mnt/nvme2/huggingface:ro \
  -v /mnt/models/vllm-cache/vllm:/root/.cache/vllm \
  -w /work \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_VISIBLE_DEVICES=1,2,0,3 \
  -e DS_GPU_ORDER=1,2,0,3 \
  -e DS_HOME=/root/.cache/vllm/ds-sm120 \
  -e HOME=/root/.cache/vllm/ds-sm120 \
  -e HF_HOME=/mnt/nvme2/huggingface \
  -e HF_HUB_OFFLINE=1 \
  -e MALLOC_MMAP_THRESHOLD_=131072 \
  -e MALLOC_ARENA_MAX=4 \
  -e DS_ENGRAM_BACKEND=mmap \
  -e DS_ENGRAM_GPU_CACHE_GIB_PER_GPU=9 \
  -e DS_PREFIX_CACHE_MAX_MIB=16384 \
  -e DS_KV_VRAM_MAX_TOKS=262144 \
  -e RUST_LOG=info \
  -e DS_PROFILE_STEP_FLAG="${PROFILE_STEP}" \
  -e PROFILE_NSYS_FLAG="${PROFILE_NSYS}" \
  -e TAG_VAL="${TAG}" \
  -e SUITES_VAL="${SUITES}" \
  "${BUILD_IMAGE}" \
  -c '
set -euo pipefail
SNAP_DIR="$(ls -1dt /mnt/nvme2/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* | head -n 1)"
mkdir -p /work/models "${HOME}/.cache/deepseek-scratch"
ln -sfn "$SNAP_DIR" /work/models/deepseek-4.1-flash-1214

LOG="/work/results/autoresearch/server_${TAG_VAL}.log"
PARITY_OUT="/work/results/autoresearch/parity_${TAG_VAL}.txt"
SCALE_OUT="/work/results/autoresearch/scale_${TAG_VAL}.json"

if [ "${DS_PROFILE_STEP_FLAG}" = "1" ]; then
  export DS_PROFILE_STEP=1
fi

T_BOOT0=$(date +%s)
if [ "${PROFILE_NSYS_FLAG}" = "1" ]; then
  export DS_PROFILE_STAGES=1
  /usr/local/cuda/bin/nsys launch --trace=cuda --cuda-graph-trace=node --session-new=dsprof \
    ./target/release/ds serve --host 127.0.0.1 --port 8002 --max-num-seqs 16 > "$LOG" 2>&1 &
else
  ./target/release/ds serve --host 127.0.0.1 --port 8002 --max-num-seqs 16 > "$LOG" 2>&1 &
fi
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true; wait $SRV_PID 2>/dev/null || true" EXIT

HEALTHY=0
for i in $(seq 1 240); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    wait "$SRV_PID" || EC=$?
    echo "SERVER CRASHED DURING BOOT (exit=${EC:-0}):" >&2
    tail -n 80 "$LOG" >&2
    exit 10
  fi
  if curl -sf http://127.0.0.1:8002/health >/dev/null 2>&1; then
    T_BOOT1=$(date +%s)
    echo "METRIC boot_s=$((T_BOOT1 - T_BOOT0))"
    HEALTHY=1
    break
  fi
  sleep 1
done
[ "$HEALTHY" = "1" ] || { echo "BOOT TIMEOUT" >&2; tail -n 60 "$LOG" >&2; exit 11; }

# Allow idle CUDA-graph warmup queue to finish cleanly
sleep 12

if [ "${PROFILE_NSYS_FLAG}" = "1" ]; then
  echo "=== [nsys] Capturing C=1 decode, C=8 decode, C=16 decode, and 4K/64K prefill traces ==="
  python3 -c "import json, urllib.request; body=json.dumps({\"model\":\"deepseek-v4.1-flash-1214\",\"input\":\"Hi\",\"temperature\":0.0,\"max_output_tokens\":8,\"reasoning\":{\"effort\":\"none\"}}).encode(); urllib.request.urlopen(urllib.request.Request(\"http://127.0.0.1:8002/v1/responses\", data=body, headers={\"Content-Type\":\"application/json\"}), timeout=60).read()"

  /usr/local/cuda/bin/nsys start --session=dsprof --force-overwrite=true -o /work/results/autoresearch/prof_c1_greedy
  python3 -c "import json, time, urllib.request; t0=time.perf_counter(); body=json.dumps({\"model\":\"deepseek-v4.1-flash-1214\",\"input\":\"Write a Python function fib(n) that prints fib(10).\",\"temperature\":0.0,\"top_p\":1.0,\"max_output_tokens\":128,\"reasoning\":{\"effort\":\"none\"}}).encode(); d=json.loads(urllib.request.urlopen(urllib.request.Request(\"http://127.0.0.1:8002/v1/responses\", data=body, headers={\"Content-Type\":\"application/json\"}), timeout=120).read().decode()); print(\"NSYS C1 GREEDY:\", d.get(\"usage\",{}), f\"{time.perf_counter()-t0:.3f}s\")"
  /usr/local/cuda/bin/nsys stop --session=dsprof

  /usr/local/cuda/bin/nsys start --session=dsprof --force-overwrite=true -o /work/results/autoresearch/prof_c1_prob
  python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites c1_6k --max-tokens 128
  /usr/local/cuda/bin/nsys stop --session=dsprof

  /usr/local/cuda/bin/nsys start --session=dsprof --force-overwrite=true -o /work/results/autoresearch/prof_c8_prob
  python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites c8_6k --max-tokens 128
  /usr/local/cuda/bin/nsys stop --session=dsprof

  /usr/local/cuda/bin/nsys start --session=dsprof --force-overwrite=true -o /work/results/autoresearch/prof_c16_prob
  python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites c16_6k --max-tokens 128
  /usr/local/cuda/bin/nsys stop --session=dsprof

  /usr/local/cuda/bin/nsys start --session=dsprof --force-overwrite=true -o /work/results/autoresearch/prof_prefill_64k
  python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites c8_64k --max-tokens 64
  /usr/local/cuda/bin/nsys stop --session=dsprof

  for rep in prof_c1_greedy prof_c1_prob prof_c8_prob prof_c16_prob prof_prefill_64k; do
    echo "================ NSYS TOP KERNELS: ${rep} ================"
    /usr/local/cuda/bin/nsys stats --report cuda_gpu_kern_sum "/work/results/autoresearch/${rep}.nsys-rep" 2>&1 | head -n 45
  done
  exit 0
fi

echo "=== [parity] Running bench_parity.py ==="
python3 -u /work/scripts/bench_parity.py | tee "$PARITY_OUT"

echo "=== [scale] Running bench_scale.py (${SUITES_VAL}) ==="
python3 -u /work/scripts/bench_scale.py --url http://127.0.0.1:8002 --suites "${SUITES_VAL}" --out "$SCALE_OUT"

# Memory & VRAM telemetry
FREE_MIN=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | head -n 1)
SWAP_MB=$(free -m | awk "/^Swap:/ {print \$3}")
echo "METRIC free_vram_min_mib=${FREE_MIN}"
echo "METRIC swap_used_mib=${SWAP_MB}"

# Parse metrics and enforce strict accuracy backpressure
python3 - "$PARITY_OUT" "$SCALE_OUT" << "PY"
import json, re, sys, math
parity_txt = open(sys.argv[1]).read()
scale = json.load(open(sys.argv[2]))

ok = True
def fail(msg):
    global ok
    print(f"GATE_FAIL: {msg}", file=sys.stderr)
    ok = False

# Check parity gates
for case in ("factual", "math", "python", "python_repeat", "long_code"):
    m = re.search(rf"^CASE\s+{case}\s+\|\s+(\S+).*?\|\s+([\d.]+)\s+tok/s", parity_txt, re.M)
    if not m or m.group(1) != "OK":
        fail(f"parity case {case} failed: {m.group(0) if m else None}")

det_m = re.search(r"DETERMINISM python == python_repeat:\s+(True|False)\s+\(common_prefix=(\d+)/(\d+)", parity_txt)
if not det_m or det_m.group(1) != "True" or det_m.group(2) != det_m.group(3):
    fail(f"determinism gate failed: {det_m.group(0) if det_m else None}")

n4k_m = re.search(r"NEEDLE 4K \| pass=(True|False) .*?prefill_tps=(\d+)", parity_txt)
if not n4k_m or n4k_m.group(1) != "True":
    fail(f"4K needle failed: {n4k_m.group(0) if n4k_m else None}")

# Check scale gates
gates = scale.get("gates", {})
for g in ("greedy_factual", "python_exec", "prefix_cache"):
    if not gates.get(g):
        fail(f"scale gate {g} failed: {gates}")

for sname, sdata in scale.get("suites", {}).items():
    nd = sdata.get("needle")
    if nd is not None and not nd.get("pass"):
        fail(f"needle {sname} failed: {nd}")

# Extract metrics
def grab(pat, txt):
    m = re.search(pat, txt, re.M)
    return float(m.group(1)) if m else 0.0

c1_cold = grab(r"^CASE\s+python\s+\|.*?\|\s+([\d.]+)\s+tok/s", parity_txt)
c1_warm = grab(r"^CASE\s+python_repeat\s+\|.*?\|\s+([\d.]+)\s+tok/s", parity_txt)
c1_long = grab(r"^CASE\s+long_code\s+\|.*?\|\s+([\d.]+)\s+tok/s", parity_txt)
pf_4k   = grab(r"^NEEDLE 4K \|.*?prefill_tps=(\d+)", parity_txt)
c4_agg  = grab(r"^C=4 \|.*?agg=\s*([\d.]+)\s+tok/s", parity_txt)
c8_agg  = grab(r"^C=8 \|.*?agg=\s*([\d.]+)\s+tok/s", parity_txt)

metrics = {
    "c1_greedy_cold_tps": c1_cold,
    "c1_greedy_tps": c1_warm,
    "c1_long_tps": c1_long,
    "c4_greedy_tps": c4_agg,
    "c8_greedy_tps": c8_agg,
    "prefill_4k_tps": pf_4k,
}

suites = scale.get("suites", {})
for sname in ("c1_6k", "c8_6k", "c16_6k", "c8_64k", "c8_128k", "c4_256k"):
    if sname in suites:
        s = suites[sname]
        metrics[f"{sname}_tps"] = float(s["agg_output_tps"])
        metrics[f"{sname}_stream_tps"] = float(s["per_stream_decode_tps"])
        metrics[f"{sname}_ttft_p50_ms"] = float(s["ttft_p50_ms"])
        if s.get("trials"):
            metrics[f"{sname}_ttft_p95_ms"] = float(s["trials"][0]["ttft_p95_ms"])
        if s.get("needle") and s["needle"].get("cold_prefill_tps"):
            ctx = sname.split("_")[1]
            metrics[f"prefill_{ctx}_tps"] = float(s["needle"]["cold_prefill_tps"])

# Reference baseline anchors (EXP #11 README receipts) for normalized geometric mean score
ref = {
    "c1_greedy_tps": 314.4,
    "c1_6k_tps": 244.1,
    "c8_greedy_tps": 716.1,
    "c8_6k_tps": 530.6,
    "c16_6k_tps": 613.6,
    "prefill_64k_tps": 9223.8,
    "c8_64k_tps": 438.4,
}
ratios = [metrics[k] / v for k, v in ref.items() if metrics.get(k, 0) > 0]
geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else 0.0
metrics["geo_speed_score"] = round(geo, 5)
metrics["all_gates_pass"] = 1 if ok else 0

for k, v in metrics.items():
    print(f"METRIC {k}={v}")

if not ok:
    sys.exit(2)
PY
'
EOS
)

REMOTE_SCRIPT="${REMOTE_SCRIPT//__TAG__/$TAG}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__SUITES__/$SUITES}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__SKIP_BUILD__/$SKIP_BUILD}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__RUN_UNIT_TESTS__/$RUN_UNIT_TESTS}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__PROFILE_NSYS__/$PROFILE_NSYS}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__PROFILE_STEP__/$PROFILE_STEP}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__BUILD_IMAGE__/$BUILD_IMAGE}"
REMOTE_SCRIPT="${REMOTE_SCRIPT//__REMOTE_DIR__/$REMOTE_DIR}"

ssh "${SSH_OPTS[@]}" "$SFUTURE_HOST" bash -s <<< "$REMOTE_SCRIPT"
