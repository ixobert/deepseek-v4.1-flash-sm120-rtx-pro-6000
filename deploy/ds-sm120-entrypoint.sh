#!/usr/bin/env bash
set -euo pipefail

# Resolve HF snapshot of DeepSeek-V4.1-Flash-1214 from the mounted /mnt/nvme2/huggingface cache
SNAP_GLOB="/mnt/nvme2/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots"
SNAP_DIR="$(ls -1dt "${SNAP_GLOB}"/* 2>/dev/null | head -n 1 || true)"
if [ -z "$SNAP_DIR" ] || [ ! -d "$SNAP_DIR" ]; then
  echo "ERROR: DeepSeek-V4.1-Flash-1214 snapshot not found under ${SNAP_GLOB}" >&2
  exit 1
fi

mkdir -p /opt/ds-sm120/models
ln -sfn "$SNAP_DIR" /opt/ds-sm120/models/deepseek-4.1-flash-1214

# Keep cuBLASLt autotune cache persistent under mounted /root/.cache/vllm/ds-sm120
export HOME="${DS_HOME:-/root/.cache/vllm/ds-sm120}"
mkdir -p "${HOME}/.cache/deepseek-scratch"

HOST="0.0.0.0"
PORT="8000"
MAX_SEQS="64"

# Accept standard slot flags from Control Center (monitor) and ignore vLLM-only flags cleanly.
while [ $# -gt 0 ]; do
  case "$1" in
    --host)
      HOST="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --max-num-seqs)
      MAX_SEQS="$2"; shift 2 ;;
    *)
      shift ;;
  esac
done

cd /opt/ds-sm120
export DS_ENGRAM_BACKEND="${DS_ENGRAM_BACKEND:-mmap}"
export DS_KV_VRAM_MAX_TOKS="${DS_KV_VRAM_MAX_TOKS:-1048576}"
export RUST_LOG="${RUST_LOG:-info}"

echo "Launching ds-sm120 (model=${SNAP_DIR}, host=${HOST}, port=${PORT}, max_seqs=${MAX_SEQS}, engram=${DS_ENGRAM_BACKEND}, kv_vram_max_toks=${DS_KV_VRAM_MAX_TOKS})"
exec /usr/local/bin/ds serve --host "$HOST" --port "$PORT" --max-num-seqs "$MAX_SEQS"
