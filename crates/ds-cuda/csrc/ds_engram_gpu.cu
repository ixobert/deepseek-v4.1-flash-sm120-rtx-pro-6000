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

__device__ __forceinline__ void st_global_wt_v4(uint4* ptr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint32_t dequant_pair_u32(uint32_t word, int byte_shift, uint8_t s_byte) {
    uint8_t w0 = static_cast<uint8_t>((word >> byte_shift) & 0xFFu);
    uint8_t w1 = static_cast<uint8_t>((word >> (byte_shift + 8)) & 0xFFu);
    uint16_t b0 = dequant_fp8_ue8m0_to_bf16_exact(w0, s_byte);
    uint16_t b1 = dequant_fp8_ue8m0_to_bf16_exact(w1, s_byte);
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
}

// Insert `n_misses` rows into local GDDR7 cache slabs (4 warps = 128 threads = 4 rows per block).
__global__ void engram_cache_insert_kernel(
    uint8_t* __restrict__ cache_weights,
    uint8_t* __restrict__ cache_scales,
    const uint32_t* __restrict__ miss_slots,
    const uint8_t* __restrict__ miss_weights,
    const uint8_t* __restrict__ miss_scales,
    int n_misses) {
    int warp_id = static_cast<int>(threadIdx.x >> 5);
    int lane = static_cast<int>(threadIdx.x & 31);
    int idx = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (idx >= n_misses) return;

    uint64_t slot = static_cast<uint64_t>(miss_slots[idx]);
    uint64_t src_idx = static_cast<uint64_t>(idx);

    if (lane < 16) {
        // 16 lanes x 16 bytes = 256 bytes coalesced copy
        const uint4* src = reinterpret_cast<const uint4*>(miss_weights + src_idx * kHeadDim);
        uint4* dst = reinterpret_cast<uint4*>(cache_weights + slot * kHeadDim);
        dst[lane] = src[lane];
    } else if (lane == 16) {
        const uint2* src_s = reinterpret_cast<const uint2*>(miss_scales + src_idx * kScaleBytes);
        uint2* dst_s = reinterpret_cast<uint2*>(cache_scales + slot * kScaleBytes);
        dst_s[0] = src_s[0];
    }
}

// Gather `n_ops` cached rows from local GDDR7, dequantize FP8+UE8M0 -> BF16 bit-exact,
// and write the 512-byte row to up to 4 target device pointers (dst0 = local GDDR7,
// dst1..dst3 = ring-rotated remote P2P BARs to eliminate 3-to-1 PCIe Gen5 incast).
// 1 block = 128 threads = 4 warps = 4 rows; 1 warp = 32 lanes, each lane handles 8 consecutive
// FP8 elements sharing 1 UE8M0 scale -> 128-bit `uint4` (16 B) store -> 512 B coalesced burst!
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
    int warp_id = static_cast<int>(threadIdx.x >> 5);
    int lane = static_cast<int>(threadIdx.x & 31);
    int op = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (op >= n_ops) return;

    uint64_t slot = static_cast<uint64_t>(cache_slots[op]);
    uint64_t out_row = static_cast<uint64_t>(out_rows[op]);

    // 32 lanes x 8 B = 256 B coalesced read of all 256 FP8 weights.
    const uint2 w8 = reinterpret_cast<const uint2*>(cache_weights + slot * kHeadDim)[lane];

    // Single 8-byte scale load in lane 0, broadcast across the warp.
    uint2 s8 = (lane == 0)
        ? *reinterpret_cast<const uint2*>(cache_scales + slot * kScaleBytes)
        : make_uint2(0u, 0u);
    s8.x = __shfl_sync(0xFFFFFFFFu, s8.x, 0);
    s8.y = __shfl_sync(0xFFFFFFFFu, s8.y, 0);
    int blk = lane >> 2;  // 8 elements/lane / 32 elements/scale_block = lane / 4 in 0..7
    uint32_t s_word = (blk < 4) ? s8.x : s8.y;
    uint8_t s_byte = static_cast<uint8_t>((s_word >> ((blk & 3) * 8)) & 0xFFu);

    uint4 out_v;
    out_v.x = dequant_pair_u32(w8.x, 0, s_byte);
    out_v.y = dequant_pair_u32(w8.x, 16, s_byte);
    out_v.z = dequant_pair_u32(w8.y, 0, s_byte);
    out_v.w = dequant_pair_u32(w8.y, 16, s_byte);

    uint64_t v4_off = out_row * (kHeadDim / 8) + static_cast<uint64_t>(lane);
    if (world_size >= 1 && dst0 != nullptr) {
        // Local rank target: keep cached in L2 for low-latency decode `engram.wkv` reads.
        reinterpret_cast<uint4*>(dst0)[v4_off] = out_v;
    }
    if (world_size >= 2 && dst1 != nullptr) {
        st_global_wt_v4(reinterpret_cast<uint4*>(dst1) + v4_off, out_v);
    }
    if (world_size >= 3 && dst2 != nullptr) {
        st_global_wt_v4(reinterpret_cast<uint4*>(dst2) + v4_off, out_v);
    }
    if (world_size >= 4 && dst3 != nullptr) {
        st_global_wt_v4(reinterpret_cast<uint4*>(dst3) + v4_off, out_v);
    }
}

// Prefill-optimized 16-CTA ring-bijection gather/dequant (`n_ops >= 1024 && world_size > 1`):
// Splits local (`dst0`) and remote P2P peers (`dst1..dst3`) into sequential single-target passes
// using at most 16 CTAs (8.5% of SM120's 188 SMs). Eliminates both SM starvation of concurrent
// MoE/MLA/HC kernels and 3-peer interleaved PCIe Gen5 Write-Combining thrashing against P2P AR.
__global__ void engram_cache_gather_dequant_bf16_prefill_kernel(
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
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int op_start = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int op_stride = static_cast<int>(gridDim.x) * 4;
    const int blk = lane >> 2;  // 8 elements/lane / 32 elements/scale_block = lane / 4 in 0..7

    uint16_t* dsts[4] = {dst0, dst1, dst2, dst3};
    const int n_peers = (world_size < 4) ? world_size : 4;

    for (int peer = 0; peer < n_peers; ++peer) {
        uint16_t* dst = dsts[peer];
        if (dst == nullptr) continue;
        for (int op = op_start; op < n_ops; op += op_stride) {
            uint64_t slot = static_cast<uint64_t>(__ldg(cache_slots + op));
            uint64_t out_row = static_cast<uint64_t>(__ldg(out_rows + op));

            const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(cache_weights + slot * kHeadDim) + lane);
            uint2 s8 = (lane == 0)
                ? __ldg(reinterpret_cast<const uint2*>(cache_scales + slot * kScaleBytes))
                : make_uint2(0u, 0u);
            s8.x = __shfl_sync(0xFFFFFFFFu, s8.x, 0);
            s8.y = __shfl_sync(0xFFFFFFFFu, s8.y, 0);
            uint32_t s_word = (blk < 4) ? s8.x : s8.y;
            uint8_t s_byte = static_cast<uint8_t>((s_word >> ((blk & 3) * 8)) & 0xFFu);

            uint4 out_v;
            out_v.x = dequant_pair_u32(w8.x, 0, s_byte);
            out_v.y = dequant_pair_u32(w8.x, 16, s_byte);
            out_v.z = dequant_pair_u32(w8.y, 0, s_byte);
            out_v.w = dequant_pair_u32(w8.y, 16, s_byte);

            uint64_t v4_off = out_row * (kHeadDim / 8) + static_cast<uint64_t>(lane);
            if (peer == 0) {
                reinterpret_cast<uint4*>(dst)[v4_off] = out_v;
            } else {
                st_global_wt_v4(reinterpret_cast<uint4*>(dst) + v4_off, out_v);
            }
        }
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
    int warp_id = static_cast<int>(threadIdx.x >> 5);
    int lane = static_cast<int>(threadIdx.x & 31);
    int op = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (op >= n_ops) return;

    uint64_t src_row = static_cast<uint64_t>(op);
    uint64_t out_row = static_cast<uint64_t>(out_rows[op]);

    const uint2 w8 = reinterpret_cast<const uint2*>(bypass_weights + src_row * kHeadDim)[lane];

    uint2 s8 = (lane == 0)
        ? *reinterpret_cast<const uint2*>(bypass_scales + src_row * kScaleBytes)
        : make_uint2(0u, 0u);
    s8.x = __shfl_sync(0xFFFFFFFFu, s8.x, 0);
    s8.y = __shfl_sync(0xFFFFFFFFu, s8.y, 0);
    int blk = lane >> 2;
    uint32_t s_word = (blk < 4) ? s8.x : s8.y;
    uint8_t s_byte = static_cast<uint8_t>((s_word >> ((blk & 3) * 8)) & 0xFFu);

    uint4 out_v;
    out_v.x = dequant_pair_u32(w8.x, 0, s_byte);
    out_v.y = dequant_pair_u32(w8.x, 16, s_byte);
    out_v.z = dequant_pair_u32(w8.y, 0, s_byte);
    out_v.w = dequant_pair_u32(w8.y, 16, s_byte);

    uint64_t v4_off = out_row * (kHeadDim / 8) + static_cast<uint64_t>(lane);
    if (world_size >= 1 && dst0 != nullptr) {
        reinterpret_cast<uint4*>(dst0)[v4_off] = out_v;
    }
    if (world_size >= 2 && dst1 != nullptr) {
        st_global_wt_v4(reinterpret_cast<uint4*>(dst1) + v4_off, out_v);
    }
    if (world_size >= 3 && dst2 != nullptr) {
        st_global_wt_v4(reinterpret_cast<uint4*>(dst2) + v4_off, out_v);
    }
    if (world_size >= 4 && dst3 != nullptr) {
        st_global_wt_v4(reinterpret_cast<uint4*>(dst3) + v4_off, out_v);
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
    uint32_t grid = static_cast<uint32_t>((n_misses + 3) / 4);
    engram_cache_insert_kernel<<<dim3(grid), dim3(128), 0,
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
    uint32_t full_grid = static_cast<uint32_t>((n_ops + 3) / 4);
    if (n_ops >= 1024 && world_size > 1) {
        uint32_t grid = (full_grid < 16u) ? full_grid : 16u;
        engram_cache_gather_dequant_bf16_prefill_kernel<<<dim3(grid), dim3(128), 0,
                                                          reinterpret_cast<cudaStream_t>(stream)>>>(
            cache_weights, cache_scales, cache_slots, out_rows, dst0, dst1, dst2, dst3, world_size,
            n_ops);
    } else {
        engram_cache_gather_dequant_bf16_kernel<<<dim3(full_grid), dim3(128), 0,
                                                  reinterpret_cast<cudaStream_t>(stream)>>>(
            cache_weights, cache_scales, cache_slots, out_rows, dst0, dst1, dst2, dst3, world_size,
            n_ops);
    }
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
    uint32_t grid = static_cast<uint32_t>((n_ops + 3) / 4);
    engram_bypass_dequant_bf16_kernel<<<dim3(grid), dim3(128), 0,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
        bypass_weights, bypass_scales, out_rows, dst0, dst1, dst2, dst3, world_size, n_ops);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
