// Bit-exact SM120 GPU kernels for the 4-GPU Sharded Hot-Engram Cache in GDDR7.
//
// Each GPU rank owns a disjoint subset of the 24 Engram columns (`col % world_size == rank`)
// for layers 1 and 14 (`256 B` FP8 E4M3FN weight + `8 B` UE8M0 scale = `264 B`/row).
//
// Three kernels:
//   1. `ds_engram_cache_insert`: scatters cold miss rows from pinned host staging into local GDDR7.
//   2. `ds_engram_cache_gather_dequant_bf16`: gathers rows from local GDDR7, dequantizes
//      FP8 E4M3FN + UE8M0 -> BF16 bit-exact to `ds_engram::dequant_block32`, and writes the
//      512-byte BF16 row directly to all `world_size` GPUs' `engram_emb_dev` via local + P2P stores.
//   3. `ds_engram_bypass_dequant_bf16`: rare fallback when all 4 ways of a cache set are already
//      pinned inside a single large prefill chunk; dequantizes directly from pinned staging to all
//      `world_size` GPUs without touching the cache slabs.

#include "ds_common.cuh"
#include "ds_kernels.h"

namespace {

constexpr int kHeadDim = 256;       // 256 FP8 weights -> 256 BF16 outputs (512 B)
constexpr int kScaleBytes = 8;      // 256 / 32 = 8 UE8M0 scale bytes per row

// Bit-exact pure-integer FP8 E4M3FN + UE8M0 -> BF16 conversion matching
// `ds_engram::dequant_block32` across all 65,536 (w, s_byte) pairs.
// Uses zero FP instructions so it is 100% immune to `--use_fast_math` / `--ftz=true`.
__device__ __forceinline__ uint16_t dequant_fp8_ue8m0_to_bf16_exact(uint8_t w, uint8_t s_byte) {
    uint32_t sign = (static_cast<uint32_t>(w) & 0x80u) << 8;  // bit 15
    uint32_t exp = (static_cast<uint32_t>(w) >> 3) & 0x0Fu;
    uint32_t mant = static_cast<uint32_t>(w) & 0x07u;

    // E4M3FN NaN (0x7F or 0xFF) -> +0.0 matching `fp8_e4m3_to_f32_lut`
    if (exp == 15u && mant == 7u) {
        return 0x0000u;
    }
    // Exact +-0.0 weight or zero scale (UE8M0 0xFF = 0.0 -> preserve sign of weight * +0.0)
    if ((exp == 0u && mant == 0u) || s_byte == 0xFFu) {
        return static_cast<uint16_t>(sign);
    }

    // Normalize FP8 weight into (-1)^sign * (1 + m3/8) * 2^e_w
    int32_t e_w;
    uint32_t m3;
    if (exp == 0u) {
        if (mant >= 4u) {
            e_w = -7;
            m3 = (mant & 0x3u) << 1;
        } else if (mant >= 2u) {
            e_w = -8;
            m3 = (mant & 0x1u) << 2;
        } else {
            e_w = -9;
            m3 = 0u;
        }
    } else {
        e_w = static_cast<int32_t>(exp) - 7;
        m3 = mant;
    }

    int32_t e_s = static_cast<int32_t>(s_byte) - 127;  // s_byte in 0..254 -> [-127, +127]
    int32_t e = e_w + e_s;                             // unbiased exponent in [-136, +135]

    if (e >= 128) {
        // Overflow -> exact +-Inf
        return static_cast<uint16_t>(sign | 0x7F80u);
    }
    if (e >= -126) {
        // Normal BF16 (3-bit mantissa fits in 7-bit BF16 mantissa with zero rounding)
        uint32_t biased = static_cast<uint32_t>(e + 127);
        return static_cast<uint16_t>(sign | (biased << 7) | (m3 << 4));
    }

    // Subnormal BF16 / underflow: exact IEEE-754 RNE rounding of (8 + m3) * 2^(e - 3)
    // expressed in units of 2^-133 (smallest BF16 subnormal).
    uint32_t shift = static_cast<uint32_t>(-126 - e);  // >= 1
    if (shift >= 10u) {
        return static_cast<uint16_t>(sign);
    }
    uint32_t sig = (8u + m3) << 4;  // implicit 1 at bit 7, 7 fractional bits
    uint32_t q = sig >> shift;
    uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        q += 1u;
    }
    return static_cast<uint16_t>(sign | q);
}

// Insert `n_misses` rows into local GDDR7 cache slabs (1 warp = 32 threads per row).
__global__ void engram_cache_insert_kernel(
    uint8_t* __restrict__ cache_weights,
    uint8_t* __restrict__ cache_scales,
    const uint32_t* __restrict__ miss_slots,
    const uint8_t* __restrict__ miss_weights,
    const uint8_t* __restrict__ miss_scales,
    int n_misses) {
    int idx = static_cast<int>(blockIdx.x);
    if (idx >= n_misses) return;

    int tid = static_cast<int>(threadIdx.x);
    uint64_t slot = static_cast<uint64_t>(miss_slots[idx]);
    uint64_t src_idx = static_cast<uint64_t>(idx);

    if (tid < 16) {
        // 16 threads x 16 bytes = 256 bytes coalesced copy
        const uint4* src = reinterpret_cast<const uint4*>(miss_weights + src_idx * kHeadDim);
        uint4* dst = reinterpret_cast<uint4*>(cache_weights + slot * kHeadDim);
        dst[tid] = src[tid];
    } else if (tid == 16) {
        const uint2* src_s = reinterpret_cast<const uint2*>(miss_scales + src_idx * kScaleBytes);
        uint2* dst_s = reinterpret_cast<uint2*>(cache_scales + slot * kScaleBytes);
        dst_s[0] = src_s[0];
    }
}

// Gather `n_ops` cached rows from local GDDR7, dequantize FP8+UE8M0 -> BF16 bit-exact,
// and write the 512-byte row to up to 4 target device pointers (local + P2P).
// 1 block = 128 threads = 1 row (each thread produces 2 adjacent BF16 elements = 4 bytes -> 100% coalesced).
__global__ void engram_cache_gather_dequant_bf16_kernel(
    const uint8_t* __restrict__ cache_weights,
    const uint8_t* __restrict__ cache_scales,
    const uint32_t* __restrict__ cache_slots,
    const uint32_t* __restrict__ out_rows,
    uint16_t* dst0,
    uint16_t* dst1,
    uint16_t* dst2,
    uint16_t* dst3,
    int world_size,
    int n_ops) {
    int op = static_cast<int>(blockIdx.x);
    if (op >= n_ops) return;

    int tid = static_cast<int>(threadIdx.x);  // 0..127 -> elements (2*tid, 2*tid+1)
    uint64_t slot = static_cast<uint64_t>(cache_slots[op]);
    uint64_t out_row = static_cast<uint64_t>(out_rows[op]);

    const uint16_t* w_pair_ptr =
        reinterpret_cast<const uint16_t*>(cache_weights + slot * kHeadDim);
    uint16_t w_pair = w_pair_ptr[tid];
    uint8_t w0 = static_cast<uint8_t>(w_pair & 0xFFu);
    uint8_t w1 = static_cast<uint8_t>(w_pair >> 8);
    int blk = tid >> 4;  // (2*tid) / 32 = tid / 16 in 0..7
    uint8_t s_byte = cache_scales[slot * kScaleBytes + blk];

    uint16_t b0 = dequant_fp8_ue8m0_to_bf16_exact(w0, s_byte);
    uint16_t b1 = dequant_fp8_ue8m0_to_bf16_exact(w1, s_byte);
    uint32_t packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);

    uint64_t u32_off = out_row * (kHeadDim / 2) + static_cast<uint64_t>(tid);
    if (world_size >= 1 && dst0 != nullptr) {
        reinterpret_cast<uint32_t*>(dst0)[u32_off] = packed;
    }
    if (world_size >= 2 && dst1 != nullptr) {
        reinterpret_cast<uint32_t*>(dst1)[u32_off] = packed;
    }
    if (world_size >= 3 && dst2 != nullptr) {
        reinterpret_cast<uint32_t*>(dst2)[u32_off] = packed;
    }
    if (world_size >= 4 && dst3 != nullptr) {
        reinterpret_cast<uint32_t*>(dst3)[u32_off] = packed;
    }
}

// Bypass kernel for rare set-saturation overflows (all 4 ways already pinned in the same launch).
__global__ void engram_bypass_dequant_bf16_kernel(
    const uint8_t* __restrict__ bypass_weights,
    const uint8_t* __restrict__ bypass_scales,
    const uint32_t* __restrict__ out_rows,
    uint16_t* dst0,
    uint16_t* dst1,
    uint16_t* dst2,
    uint16_t* dst3,
    int world_size,
    int n_ops) {
    int op = static_cast<int>(blockIdx.x);
    if (op >= n_ops) return;

    int tid = static_cast<int>(threadIdx.x);
    uint64_t src_row = static_cast<uint64_t>(op);
    uint64_t out_row = static_cast<uint64_t>(out_rows[op]);

    const uint16_t* w_pair_ptr =
        reinterpret_cast<const uint16_t*>(bypass_weights + src_row * kHeadDim);
    uint16_t w_pair = w_pair_ptr[tid];
    uint8_t w0 = static_cast<uint8_t>(w_pair & 0xFFu);
    uint8_t w1 = static_cast<uint8_t>(w_pair >> 8);
    int blk = tid >> 4;
    uint8_t s_byte = bypass_scales[src_row * kScaleBytes + blk];

    uint16_t b0 = dequant_fp8_ue8m0_to_bf16_exact(w0, s_byte);
    uint16_t b1 = dequant_fp8_ue8m0_to_bf16_exact(w1, s_byte);
    uint32_t packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);

    uint64_t u32_off = out_row * (kHeadDim / 2) + static_cast<uint64_t>(tid);
    if (world_size >= 1 && dst0 != nullptr) {
        reinterpret_cast<uint32_t*>(dst0)[u32_off] = packed;
    }
    if (world_size >= 2 && dst1 != nullptr) {
        reinterpret_cast<uint32_t*>(dst1)[u32_off] = packed;
    }
    if (world_size >= 3 && dst2 != nullptr) {
        reinterpret_cast<uint32_t*>(dst2)[u32_off] = packed;
    }
    if (world_size >= 4 && dst3 != nullptr) {
        reinterpret_cast<uint32_t*>(dst3)[u32_off] = packed;
    }
}

}  // namespace

extern "C" {

int ds_engram_cache_insert(
    uint8_t* cache_weights,
    uint8_t* cache_scales,
    const uint32_t* miss_slots,
    const uint8_t* miss_weights,
    const uint8_t* miss_scales,
    int n_misses,
    ds_stream_t stream) {
    if (n_misses <= 0) return 0;
    engram_cache_insert_kernel<<<dim3(static_cast<uint32_t>(n_misses)), dim3(32), 0,
                                 reinterpret_cast<cudaStream_t>(stream)>>>(
        cache_weights, cache_scales, miss_slots, miss_weights, miss_scales, n_misses);
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_cache_gather_dequant_bf16(
    const uint8_t* cache_weights,
    const uint8_t* cache_scales,
    const uint32_t* cache_slots,
    const uint32_t* out_rows,
    uint16_t* dst0,
    uint16_t* dst1,
    uint16_t* dst2,
    uint16_t* dst3,
    int world_size,
    int n_ops,
    ds_stream_t stream) {
    if (n_ops <= 0) return 0;
    engram_cache_gather_dequant_bf16_kernel<<<dim3(static_cast<uint32_t>(n_ops)), dim3(128), 0,
                                              reinterpret_cast<cudaStream_t>(stream)>>>(
        cache_weights, cache_scales, cache_slots, out_rows, dst0, dst1, dst2, dst3, world_size,
        n_ops);
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_bypass_dequant_bf16(
    const uint8_t* bypass_weights,
    const uint8_t* bypass_scales,
    const uint32_t* out_rows,
    uint16_t* dst0,
    uint16_t* dst1,
    uint16_t* dst2,
    uint16_t* dst3,
    int world_size,
    int n_ops,
    ds_stream_t stream) {
    if (n_ops <= 0) return 0;
    engram_bypass_dequant_bf16_kernel<<<dim3(static_cast<uint32_t>(n_ops)), dim3(128), 0,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
        bypass_weights, bypass_scales, out_rows, dst0, dst1, dst2, dst3, world_size, n_ops);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
