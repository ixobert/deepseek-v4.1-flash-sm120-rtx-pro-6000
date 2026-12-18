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
MAX_SEQS="16"

# Accept standard slot flags from Control Center (monitor) and ignore vLLM-only flags cleanly.
while [ $# -gt 0 ]; do
  case "$1" in
    --host)
      [ $# -ge 2 ] && { HOST="$2"; shift 2; } || shift ;;
    --host=*)
      HOST="${1#*=}"; shift ;;
    --port)
      [ $# -ge 2 ] && { PORT="$2"; shift 2; } || shift ;;
    --port=*)
      PORT="${1#*=}"; shift ;;
    --max-num-seqs)
      [ $# -ge 2 ] && { MAX_SEQS="$2"; shift 2; } || shift ;;
    --max-num-seqs=*)
      MAX_SEQS="${1#*=}"; shift ;;
    *)
      shift ;;
  esac
done

cd /opt/ds-sm120
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
if [ -n "${DS_GPU_ORDER:-}" ]; then
  if [ "${DS_GPU_ORDER}" = "auto" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      ALLOWED="${CUDA_VISIBLE_DEVICES:-}"
      AUTO_ORDER="$(nvidia-smi --query-gpu=index,uuid,temperature.gpu --format=csv,noheader,nounits 2>/dev/null \
        | awk -F',' -v allow="$ALLOWED" '
            BEGIN {
              n_allow = split(allow, a, ",");
              for (i = 1; i <= n_allow; i++) {
                gsub(/ /, "", a[i]);
                if (a[i] != "") { ok[a[i]] = 1; has_allow = 1; }
              }
            }
            {
              idx = $1; uuid = $2; temp = $3;
              gsub(/ /, "", idx); gsub(/ /, "", uuid); gsub(/ /, "", temp);
              if (!has_allow || (idx in ok) || (uuid in ok)) {
                out_id = (uuid in ok) ? uuid : idx;
                printf "%04d %s\n", temp + 0, out_id;
              }
            }' \
        | sort -n | awk '{print $2}' | paste -sd, -)"
      if [ -n "$AUTO_ORDER" ]; then
        export CUDA_VISIBLE_DEVICES="$AUTO_ORDER"
      fi
    fi
  else
    # Only apply explicit DS_GPU_ORDER when CUDA_VISIBLE_DEVICES is unset or an exact set permutation (H7).
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
      export CUDA_VISIBLE_DEVICES="${DS_GPU_ORDER}"
    else
      CUR_SORTED="$({ tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES}" | tr -d ' ' | grep -v '^$' || true; } | sort | paste -sd, -)"
      ORD_SORTED="$({ tr ',' '\n' <<< "${DS_GPU_ORDER}" | tr -d ' ' | grep -v '^$' || true; } | sort | paste -sd, -)"
      if [ -n "$CUR_SORTED" ] && [ "$CUR_SORTED" = "$ORD_SORTED" ]; then
        export CUDA_VISIBLE_DEVICES="${DS_GPU_ORDER}"
      fi
    fi
  fi
fi

# Prevent glibc ptmalloc2 from raising M_MMAP_THRESHOLD up to 32 MiB and trapping freed 5-30 MiB
# WindowBlock/PrefixSnapshot/Vision buffers in heap arenas (fixes 21+ GiB cold inactive_anon OOM).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

export DS_ENGRAM_BACKEND="${DS_ENGRAM_BACKEND:-mmap}"
export DS_ENGRAM_GPU_CACHE_GIB_PER_GPU="${DS_ENGRAM_GPU_CACHE_GIB_PER_GPU:-9}"
export DS_KV_VRAM_MAX_TOKS="${DS_KV_VRAM_MAX_TOKS:-262144}"
export RUST_LOG="${RUST_LOG:-info}"

echo "Launching ds-sm120 (model=${SNAP_DIR}, host=${HOST}, port=${PORT}, max_seqs=${MAX_SEQS}, gpus=${CUDA_VISIBLE_DEVICES:-all}, engram=${DS_ENGRAM_BACKEND}, engram_gpu_gib=${DS_ENGRAM_GPU_CACHE_GIB_PER_GPU}/gpu, kv_vram_max_toks=${DS_KV_VRAM_MAX_TOKS})"
exec /usr/local/bin/ds serve --host "$HOST" --port "$PORT" --max-num-seqs "$MAX_SEQS"
