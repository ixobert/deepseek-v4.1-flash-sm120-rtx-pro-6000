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
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
if [ -n "${DS_GPU_ORDER:-}" ]; then
  if [ "${DS_GPU_ORDER}" = "auto" ] && command -v nvidia-smi >/dev/null 2>&1; then
    ALLOWED="${CUDA_VISIBLE_DEVICES:-}"
    AUTO_ORDER="$(nvidia-smi --query-gpu=index,temperature.gpu --format=csv,noheader,nounits 2>/dev/null \
      | awk -F',' -v allow="$ALLOWED" '
          BEGIN {
            n_allow = split(allow, a, ",");
            for (i = 1; i <= n_allow; i++) { gsub(/ /, "", a[i]); if (a[i] != "") ok[a[i]] = 1; }
          }
          {
            idx = $1; temp = $2; gsub(/ /, "", idx); gsub(/ /, "", temp);
            if (allow == "" || (idx in ok)) printf "%04d %s\n", temp + 0, idx;
          }' \
      | sort -n | awk '{print $2}' | paste -sd, -)"
    if [ -n "$AUTO_ORDER" ]; then
      export CUDA_VISIBLE_DEVICES="$AUTO_ORDER"
    fi
  else
    # Only apply explicit DS_GPU_ORDER when CUDA_VISIBLE_DEVICES is unset or matches the same GPU count.
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
      export CUDA_VISIBLE_DEVICES="${DS_GPU_ORDER}"
    else
      N_CUR="$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")"
      N_ORD="$(awk -F',' '{print NF}' <<< "${DS_GPU_ORDER}")"
      if [ "$N_CUR" = "$N_ORD" ]; then
        export CUDA_VISIBLE_DEVICES="${DS_GPU_ORDER}"
      fi
    fi
  fi
fi

export DS_ENGRAM_BACKEND="${DS_ENGRAM_BACKEND:-mmap}"
export DS_KV_VRAM_MAX_TOKS="${DS_KV_VRAM_MAX_TOKS:-1048576}"
export RUST_LOG="${RUST_LOG:-info}"

echo "Launching ds-sm120 (model=${SNAP_DIR}, host=${HOST}, port=${PORT}, max_seqs=${MAX_SEQS}, gpus=${CUDA_VISIBLE_DEVICES:-all}, engram=${DS_ENGRAM_BACKEND}, kv_vram_max_toks=${DS_KV_VRAM_MAX_TOKS})"
exec /usr/local/bin/ds serve --host "$HOST" --port "$PORT" --max-num-seqs "$MAX_SEQS"
