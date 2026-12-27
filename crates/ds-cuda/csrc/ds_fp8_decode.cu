#include "ds_common.cuh"
#include "ds_kernels.h"

#include <stdlib.h>
#include <string.h>
#include <atomic>
#include <mutex>

// =============================================================================
// SM120 (RTX PRO 6000 Blackwell sm_120a) Zero-SplitK / Deterministic SplitK={2,4}
// Native MXFP8 (E4M3FN x E4M3FN, VEC32_UE8M0 Blackwell 128x4 swizzled scales)
// Decode GEMM Family for m in [2, 64]
//
// Key architectural invariants:
//   - Native SM120 instruction:
//       mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X
//         .f32.e4m3.e4m3.f32.ue8m0
//   - N_TILE = 32 (4 warps = 128 threads, 1 warp = 8 N-rows):
//       * M_TILES = 1 (m in [ 2, 16]): 3-stage ring-buffered SMEM (19,024 B -> 5 CTAs/SM),
//         __launch_bounds__(128, 4), 1 __syncthreads()/K-tile, 2 full K-tiles in flight.
//       * M_TILES = 2 (m in [17, 32]): 2-stage double-buffered SMEM (16,912 B -> 5 CTAs/SM),
//         __launch_bounds__(128, 4).
//       * M_TILES = 3 (m in [33, 48]): 2-stage double-buffered SMEM (21,136 B -> 4 CTAs/SM),
//         __launch_bounds__(128, 4).
//       * M_TILES = 4 (m in [49, 64]): 2-stage double-buffered SMEM (25,360 B -> 3 CTAs/SM),
//         __launch_bounds__(128, 3).
//       * XOR swizzle `col_swz = col ^ (row & 7)` -> 0-way bank conflicts for both cp.async.16 and ldmatrix.x4.
//   - Blackwell 128x4 scale factor swizzle contiguity:
//       4 consecutive K-blocks c = cb*4 + {0,1,2,3} occupy 4 contiguous bytes at 4B-aligned
//       swizzle_sf_idx(r, cb*4, pad_k) with exact +512B stride per K-tile (cb -> cb+1),
//       loaded asynchronously via cp.async.ca.4 alongside A/B!
//       For m <= 64, 32 + 16*M_TILES <= 96 <= 128 (at most one 4B cp.async per thread) and pad_m == 128.
//   - Half-tile tail support (k % 128 == 64, e.g. shared_w2 K=576, k_blks=18, pad_k=20):
//       Final K-tile copies ONLY cols 0..63 (uint4 cols 0..3) and executes ONLY KB=0,1 (zero OOB!).
//   - Strictly deterministic in-kernel K_SPLIT={2,4} reduction (ZERO cublasLt::splitKreduce,
//     ZERO unordered atomicAdd, 100% CUDA-Graph safe, isolated main/aux workspace slots):
//       st.global.cg.v2.f32 -> __threadfence() -> __syncthreads() ->
//       tid==0 atom.global.acq_rel.gpu.add.u32 (last arriver resets counter to 0u) ->
//       __syncthreads() -> 128-thread fixed-order reduction (p0+p1 or ((p0+p1)+(p2+p3))) -> BF16.
// =============================================================================

namespace {

static constexpr int FP8D_MAX_M = 64;
static constexpr int FP8D_MAX_SPLIT_K = 4;
static constexpr int FP8D_MAX_SPLIT_TILES = 256;
static constexpr int FP8D_NUM_SLOTS = 2; // 0 = main_stream, 1 = aux_stream
static constexpr size_t FP8D_PARTIAL_TILE_ELEMS =
    static_cast<size_t>(FP8D_MAX_M) * 32ULL; // 64 x 32 = 2048 floats (8 KiB)

struct Fp8DecodeWs {
    float* partials[FP8D_NUM_SLOTS] = {};         // [FP8D_MAX_SPLIT_TILES * 4 * 64 * 32] per slot (8 MiB)
    uint32_t* done_counters[FP8D_NUM_SLOTS] = {}; // [FP8D_MAX_SPLIT_TILES] per slot (1 KiB)
};

static std::atomic<Fp8DecodeWs*> g_fp8_decode_ws[DS_MAX_DEVS] = {};
static std::mutex g_fp8_decode_ws_mu[DS_MAX_DEVS];

static inline bool fp8_decode_disabled() {
    static const bool disabled = []() {
        const char* v = getenv("DS_DISABLE_SM120_FP8_DECODE");
        return v != nullptr && strcmp(v, "1") == 0;
    }();
    return disabled;
}

static inline Fp8DecodeWs* try_get_fp8_decode_ws(cudaStream_t st) {
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) return nullptr;
    Fp8DecodeWs* ws = g_fp8_decode_ws[d].load(std::memory_order_acquire);
    if (ws != nullptr) return ws;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(st, &cap);
    if (cap_err != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(g_fp8_decode_ws_mu[d]);
    ws = g_fp8_decode_ws[d].load(std::memory_order_relaxed);
    if (ws != nullptr) return ws;

    constexpr size_t kSlotPartialsElems =
        static_cast<size_t>(FP8D_MAX_SPLIT_TILES) * static_cast<size_t>(FP8D_MAX_SPLIT_K)
        * FP8D_PARTIAL_TILE_ELEMS;
    constexpr size_t kTotalPartialsBytes =
        static_cast<size_t>(FP8D_NUM_SLOTS) * kSlotPartialsElems * sizeof(float);
    constexpr size_t kSlotCountersElems = static_cast<size_t>(FP8D_MAX_SPLIT_TILES);
    constexpr size_t kTotalCountersBytes =
        static_cast<size_t>(FP8D_NUM_SLOTS) * kSlotCountersElems * sizeof(uint32_t);

    float* p_base = nullptr;
    uint32_t* c_base = nullptr;
    cudaError_t err = cudaMalloc(&p_base, kTotalPartialsBytes);
    if (err != cudaSuccess || p_base == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    err = cudaMalloc(&c_base, kTotalCountersBytes);
    if (err != cudaSuccess || c_base == nullptr) {
        cudaFree(p_base);
        (void)cudaGetLastError();
        return nullptr;
    }
    err = cudaMemsetAsync(c_base, 0, kTotalCountersBytes, st);
    if (err != cudaSuccess) {
        cudaFree(c_base);
        cudaFree(p_base);
        (void)cudaGetLastError();
        return nullptr;
    }
    err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) {
        cudaFree(c_base);
        cudaFree(p_base);
        (void)cudaGetLastError();
        return nullptr;
    }

    auto* new_ws = new Fp8DecodeWs();
    new_ws->partials[0] = p_base;
    new_ws->partials[1] = p_base + kSlotPartialsElems;
    new_ws->done_counters[0] = c_base;
    new_ws->done_counters[1] = c_base + kSlotCountersElems;
    g_fp8_decode_ws[d].store(new_ws, std::memory_order_release);
    return new_ws;
}

__device__ __forceinline__ size_t fp8d_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ void fp8d_cp_async_16_cg(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void fp8d_cp_async_16_ca(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void fp8d_cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void fp8d_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void fp8d_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void fp8d_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

template <int KB>
__device__ __forceinline__ void fp8d_mma_m16n8k32_e4m3_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    static_assert(KB >= 0 && KB <= 3, "KB must be in 0..3");
    if constexpr (KB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {0, 0}, %15, {0, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else if constexpr (KB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {1, 0}, %15, {1, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else if constexpr (KB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {2, 0}, %15, {2, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {3, 0}, %15, {3, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    }
}

__device__ __forceinline__ uint32_t fp8d_atom_acq_rel_add(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void fp8d_st_f32x2_cg(float* ptr, float v0, float v1) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                 :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
}

__device__ __forceinline__ float2 fp8d_ld_f32x2_cg(const float* ptr) {
    float2 val;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];"
                 : "=f"(val.x), "=f"(val.y) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void fp8d_st_u32_cg(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.cg.u32 [%0], %1;"
                 :: "l"(ptr), "r"(val) : "memory");
}

template <int M_TILES, int STAGES>
struct alignas(16) Sm120Fp8DecodeSmem {
    uint4 s_a[STAGES][M_TILES * 16][8];       // 6,144 B (M1,S3) | 8,192 B (M2,S2) | 12,288 B (M3,S2) | 16,384 B (M4,S2)
    uint4 s_b[STAGES][32][8];                 // 12,288 B (M1,S3) | 8,192 B (M2..M4,S2)
    uint32_t s_sf[STAGES][32 + M_TILES * 16]; // [0..31] = b_sf, [32..32+16*M_TILES-1] = a_sf
    int s_is_last;
};

template <int M_TILES, int K_SPLIT>
__global__ void __launch_bounds__(128, (M_TILES <= 3) ? 4 : 3) sm120_mxfp8_decode_gemm_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_sf,
    uint16_t* __restrict__ c_bf16,
    float* __restrict__ partials,
    uint32_t* __restrict__ done_counters,
    int m,
    int n,
    int k,
    int c_row_stride,
    int c_batch_stride) {
    static_assert(M_TILES >= 1 && M_TILES <= 4, "M_TILES must be in 1..4");
    static_assert(K_SPLIT == 1 || K_SPLIT == 2 || K_SPLIT == 4, "K_SPLIT must be 1, 2, or 4");
    constexpr int STAGES = (M_TILES == 1) ? 3 : 2;

    const int n_tile = static_cast<int>(blockIdx.x);
    [[maybe_unused]] const int k_split = (K_SPLIT == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int n_tiles_per_batch = static_cast<int>(gridDim.x);
    const int n_base = n_tile << 5; // n_tile * 32

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3 (each warp owns 8 N-rows)
    const int lane = tid & 31;
    const int r_in_w = lane >> 2;                  // 0..7
    const int c_in_r = lane & 3;                   // 0..3

    const int k_blks = k >> 5;
    const int pad_k = ((k_blks + 3) >> 2) << 2;
    const int total_full_k_tiles = k >> 7; // floor(K / 128)
    const bool has_half = (K_SPLIT == 1) && ((k & 127) != 0); // K % 128 == 64 (e.g. K=576)

    int t_start = 0;
    int n_full = total_full_k_tiles;
    if constexpr (K_SPLIT > 1) {
        const int base_t = total_full_k_tiles / K_SPLIT;
        const int rem_t = total_full_k_tiles - base_t * K_SPLIT;
        t_start = k_split * base_t + min(k_split, rem_t);
        n_full = base_t + ((k_split < rem_t) ? 1 : 0);
    }

    // Batch pointers:
    //   a_fp8 batch stride = m * k
    //   a_sf  batch stride = pad_m * pad_k = 128 * pad_k (since m <= 64 => pad_m == 128)
    //   b_fp8 batch stride = n * k
    //   b_sf  batch stride = n * pad_k (exact when batch == 1 or n % 128 == 0)
    const uint8_t* a_fp8_batch =
        a_fp8 + static_cast<size_t>(batch_idx) * (static_cast<size_t>(m) * k);
    const uint8_t* a_sf_batch =
        a_sf + static_cast<size_t>(batch_idx) * (static_cast<size_t>(128) * pad_k);
    const uint8_t* b_fp8_batch =
        b_fp8 + static_cast<size_t>(batch_idx) * (static_cast<size_t>(n) * k);
    const uint8_t* b_sf_batch =
        b_sf + static_cast<size_t>(batch_idx) * (static_cast<size_t>(n) * pad_k);

    __shared__ Sm120Fp8DecodeSmem<M_TILES, STAGES> sm;

    // Coalesced 16B async copy coordinates (128 threads = 16 rows x 8 uint4s/row = 128B/row):
    // XOR swizzle `col_swz = ld_col ^ (ld_row & 7)` is invariant under +16 rows!
    const int ld_row = tid >> 3;               // 0..15
    const int ld_col = tid & 7;                // 0..7 (uint4 col)
    const int ld_col_swz = ld_col ^ (ld_row & 7);

    // Keep only single base pointers for B and A plus uniform 16-row stride to minimize
    // live pointer registers across the K-loop (guarantees 0 spills for M_TILES = 3, 4).
    const size_t stride16 = static_cast<size_t>(16) * static_cast<size_t>(k);
    const uint8_t* b_base0 =
        b_fp8_batch + static_cast<size_t>(n_base + ld_row) * k + (ld_col << 4);
    const uint8_t* a_base0 = (ld_row < m)
        ? (a_fp8_batch + static_cast<size_t>(ld_row) * k + (ld_col << 4))
        : nullptr;
    [[maybe_unused]] const int a_rem_rows = m - ld_row;

    // 4-byte Blackwell swizzled scale factor source pointer:
    //   tid 0..31                  -> b_sf for N-rows n_base + 0..31
    //   tid 32..32+16*M_TILES-1    -> a_sf for M-rows 0..min(m, 16*M_TILES)-1 (<= 95 < 128)
    const uint8_t* sf_base = nullptr;
    if (tid < 32) {
        sf_base = b_sf_batch + fp8d_swizzle_sf_idx(n_base + tid, 0, pad_k);
    } else if (tid < 32 + M_TILES * 16) {
        const int mr = tid - 32;
        if (mr < m) {
            sf_base = a_sf_batch + fp8d_swizzle_sf_idx(mr, 0, pad_k);
        }
    }

    // Zero-fill padded A rows and neutral-fill (UE8M0=127) padded A scales once across all stages.
    if (m < M_TILES * 16) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int stg = 0; stg < STAGES; ++stg) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (ld_row + mt * 16 >= m) {
                    sm.s_a[stg][ld_row + mt * 16][ld_col_swz] = z4;
                }
            }
        }
        if (tid >= 32 && tid < 32 + M_TILES * 16 && (tid - 32) >= m) {
#pragma unroll
            for (int stg = 0; stg < STAGES; ++stg) {
                sm.s_sf[stg][tid] = 0x7f7f7f7fu;
            }
        }
    }

    auto issue_full = [&](int cb, int buf) {
        const size_t k_off = static_cast<size_t>(cb) << 7;  // cb * 128 bytes
        const size_t sf_off = static_cast<size_t>(cb) << 9; // cb * 512 bytes
        const uint8_t* b_cur = b_base0 + k_off;
        fp8d_cp_async_16_cg(&sm.s_b[buf][ld_row][ld_col_swz], b_cur);
        fp8d_cp_async_16_cg(&sm.s_b[buf][ld_row + 16][ld_col_swz], b_cur + stride16);
        if (a_base0 != nullptr) {
            const uint8_t* a_cur = a_base0 + k_off;
            fp8d_cp_async_16_ca(&sm.s_a[buf][ld_row][ld_col_swz], a_cur);
            if constexpr (M_TILES > 1) {
#pragma unroll
                for (int mt = 1; mt < M_TILES; ++mt) {
                    if (a_rem_rows > mt * 16) {
                        a_cur += stride16;
                        fp8d_cp_async_16_ca(&sm.s_a[buf][ld_row + mt * 16][ld_col_swz], a_cur);
                    }
                }
            }
        }
        if (sf_base != nullptr) {
            fp8d_cp_async_ca_4(&sm.s_sf[buf][tid], sf_base + sf_off);
        }
        fp8d_cp_async_commit();
    };

    [[maybe_unused]] auto issue_half = [&](int cb, int buf) {
        const size_t k_off = static_cast<size_t>(cb) << 7;
        const size_t sf_off = static_cast<size_t>(cb) << 9;
        // Final 64-byte tail (K % 128 == 64): strictly guard ld_col < 4 (zero OOB reads!).
        if (ld_col < 4) {
            const uint8_t* b_cur = b_base0 + k_off;
            fp8d_cp_async_16_cg(&sm.s_b[buf][ld_row][ld_col_swz], b_cur);
            fp8d_cp_async_16_cg(&sm.s_b[buf][ld_row + 16][ld_col_swz], b_cur + stride16);
            if (a_base0 != nullptr) {
                const uint8_t* a_cur = a_base0 + k_off;
                fp8d_cp_async_16_ca(&sm.s_a[buf][ld_row][ld_col_swz], a_cur);
                if constexpr (M_TILES > 1) {
#pragma unroll
                    for (int mt = 1; mt < M_TILES; ++mt) {
                        if (a_rem_rows > mt * 16) {
                            a_cur += stride16;
                            fp8d_cp_async_16_ca(&sm.s_a[buf][ld_row + mt * 16][ld_col_swz], a_cur);
                        }
                    }
                }
            }
        }
        // cb < (pad_k >> 2) is guaranteed in-bounds and 4B-aligned in swizzled SF layout.
        if (sf_base != nullptr) {
            fp8d_cp_async_ca_4(&sm.s_sf[buf][tid], sf_base + sf_off);
        }
        fp8d_cp_async_commit();
    };

    // Loop-invariant ldmatrix.m8n8.x4 coordinates (0-way bank conflicts under XOR swizzle):
    //   A [16, 32] per KB: a_lrow = lane & 15, a_lcol_swz(KB) = ((lane >> 4) ^ (a_lrow & 7)) ^ (KB << 1).
    //   B [8, 64] per pair of KBs: b_lrow = warp*8 + (lane & 7),
    //     b_lcol_01 = (lane >> 3) ^ (lane & 7) for KB=0,1; b_lcol_23 = b_lcol_01 ^ 4 for KB=2,3.
    const int n_warp_base = warp << 3;
    const int a_lrow = lane & 15;
    const int a_lcol_0 = (lane >> 4) ^ (a_lrow & 7);
    const int b_lrow = n_warp_base + (lane & 7);
    const int b_lcol_01 = (lane >> 3) ^ (lane & 7);
    const int a_sf_off = 32 + (c_in_r << 3) + r_in_w;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f;
        d[mt][1] = 0.0f;
        d[mt][2] = 0.0f;
        d[mt][3] = 0.0f;
    }

    auto compute_full = [&](int cur) {
        const uint32_t sfb = (c_in_r == 0) ? sm.s_sf[cur][n_warp_base + r_in_w] : 0x7f7f7f7fu;
        uint32_t sfa[M_TILES];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            sfa[mt] = (c_in_r < 2) ? sm.s_sf[cur][a_sf_off + mt * 16] : 0x7f7f7f7fu;
        }

        uint32_t b0, b1, b2, b3;
        fp8d_ldmatrix_x4(b0, b1, b2, b3, &sm.s_b[cur][b_lrow][b_lcol_01]);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            fp8d_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[cur][mt * 16 + a_lrow][a_lcol_0]);
            fp8d_mma_m16n8k32_e4m3_ue8m0<0>(
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                a0, a1, a2, a3, b0, b1, sfa[mt], sfb);
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            fp8d_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[cur][mt * 16 + a_lrow][a_lcol_0 ^ 2]);
            fp8d_mma_m16n8k32_e4m3_ue8m0<1>(
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                a0, a1, a2, a3, b2, b3, sfa[mt], sfb);
        }

        fp8d_ldmatrix_x4(b0, b1, b2, b3, &sm.s_b[cur][b_lrow][b_lcol_01 ^ 4]);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            fp8d_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[cur][mt * 16 + a_lrow][a_lcol_0 ^ 4]);
            fp8d_mma_m16n8k32_e4m3_ue8m0<2>(
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                a0, a1, a2, a3, b0, b1, sfa[mt], sfb);
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            fp8d_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[cur][mt * 16 + a_lrow][a_lcol_0 ^ 6]);
            fp8d_mma_m16n8k32_e4m3_ue8m0<3>(
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                a0, a1, a2, a3, b2, b3, sfa[mt], sfb);
        }
    };

    [[maybe_unused]] auto compute_half = [&](int cur) {
        const uint32_t sfb = (c_in_r == 0)
            ? ((sm.s_sf[cur][n_warp_base + r_in_w] & 0x0000FFFFu) | 0x7f7f0000u)
            : 0x7f7f7f7fu;
        uint32_t sfa[M_TILES];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t raw = (c_in_r < 2) ? sm.s_sf[cur][a_sf_off + mt * 16] : 0x7f7f7f7fu;
            sfa[mt] = (raw & 0x0000FFFFu) | 0x7f7f0000u;
        }

        // ONLY KB = 0, 1 (cols 0..63); never touch SMEM cols 4..7 or KB = 2, 3!
        uint32_t b0, b1, b2, b3;
        fp8d_ldmatrix_x4(b0, b1, b2, b3, &sm.s_b[cur][b_lrow][b_lcol_01]);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            fp8d_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[cur][mt * 16 + a_lrow][a_lcol_0]);
            fp8d_mma_m16n8k32_e4m3_ue8m0<0>(
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                a0, a1, a2, a3, b0, b1, sfa[mt], sfb);
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            fp8d_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[cur][mt * 16 + a_lrow][a_lcol_0 ^ 2]);
            fp8d_mma_m16n8k32_e4m3_ue8m0<1>(
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                a0, a1, a2, a3, b2, b3, sfa[mt], sfb);
        }
    };

    if constexpr (K_SPLIT > 1) {
        (void)issue_half;
        (void)compute_half;
    } else {
        (void)k_split;
    }

    // Prologue: launch first 2 K-tiles upfront to overlap GDDR7 latency immediately.
    issue_full(t_start, 0);
    if (n_full > 1) {
        issue_full(t_start + 1, 1);
    } else if constexpr (K_SPLIT == 1) {
        if (has_half) {
            issue_half(t_start + 1, 1);
        }
    }

    if constexpr (STAGES == 3) {
        // 3-stage ring buffer (M_TILES == 1): 1 __syncthreads() per K-tile + 2 tiles continuously in flight!
        int cur = 0;
        int issue_buf = 2;
#pragma unroll 1
        for (int it = 0; it < n_full; ++it) {
            const bool has_next = (it + 1 < n_full) || has_half;
            if (has_next) {
                fp8d_cp_async_wait<1>();
            } else {
                fp8d_cp_async_wait<0>();
            }
            __syncthreads();

            if (it + 2 < n_full) {
                issue_full(t_start + it + 2, issue_buf);
            } else if constexpr (K_SPLIT == 1) {
                if (has_half && (it + 2 == n_full)) {
                    issue_half(t_start + n_full, issue_buf);
                }
            }

            compute_full(cur);

            cur = (cur == 2) ? 0 : (cur + 1);
            issue_buf = (issue_buf == 2) ? 0 : (issue_buf + 1);
        }
        if constexpr (K_SPLIT == 1) {
            if (has_half) {
                fp8d_cp_async_wait<0>();
                __syncthreads();
                compute_half(cur);
            }
        }
    } else {
        // 2-stage double buffer (M_TILES in {2, 3, 4}): 16.9..25.4 KB SMEM -> 3..5 CTAs/SM!
#pragma unroll 1
        for (int it = 0; it < n_full; ++it) {
            const int cur = it & 1;
            const bool has_next = (it + 1 < n_full) || has_half;
            if (has_next) {
                fp8d_cp_async_wait<1>();
            } else {
                fp8d_cp_async_wait<0>();
            }
            __syncthreads();

            compute_full(cur);

            if (it + 2 < n_full) {
                __syncthreads();
                issue_full(t_start + it + 2, cur);
            } else if constexpr (K_SPLIT == 1) {
                if (has_half && (it + 2 == n_full)) {
                    __syncthreads();
                    issue_half(t_start + n_full, cur);
                }
            }
        }
        if constexpr (K_SPLIT == 1) {
            if (has_half) {
                const int cur = n_full & 1;
                fp8d_cp_async_wait<0>();
                __syncthreads();
                compute_half(cur);
            }
        }
    }

    // Epilogue:
    //   K_SPLIT == 1     -> direct 32-bit __nv_bfloat162 stores to c_bf16.
    //   K_SPLIT in {2,4} -> strictly deterministic in-kernel last-arriver reduction via L2 (cg).
    const size_t c_batch_off =
        static_cast<size_t>(batch_idx) * static_cast<size_t>(c_batch_stride) + static_cast<size_t>(n_base);
    if constexpr (K_SPLIT == 1) {
        (void)partials;
        (void)done_counters;
        (void)n_tiles_per_batch;
        const int n_loc = n_warp_base + (c_in_r << 1);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + r_in_w;
            const int m1 = m0 + 8;
            if (m0 < m) {
                uint16_t* dst0 = c_bf16 + static_cast<size_t>(m0) * c_row_stride + c_batch_off + n_loc;
                *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(d[mt][0], d[mt][1]);
            }
            if (m1 < m) {
                uint16_t* dst1 = c_bf16 + static_cast<size_t>(m1) * c_row_stride + c_batch_off + n_loc;
                *reinterpret_cast<__nv_bfloat162*>(dst1) = __floats2bfloat162_rn(d[mt][2], d[mt][3]);
            }
        }
    } else {
        const int tile_linear = batch_idx * n_tiles_per_batch + n_tile;
        const int n_loc = n_warp_base + (c_in_r << 1);
        float* p_dst =
            partials + static_cast<size_t>(tile_linear * K_SPLIT + k_split) * FP8D_PARTIAL_TILE_ELEMS;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + r_in_w;
            const int m1 = m0 + 8;
            if (m0 < m) {
                fp8d_st_f32x2_cg(p_dst + m0 * 32 + n_loc, d[mt][0], d[mt][1]);
            }
            if (m1 < m) {
                fp8d_st_f32x2_cg(p_dst + m1 * 32 + n_loc, d[mt][2], d[mt][3]);
            }
        }

        // GPU-scope fence + CTA barrier so all 128 threads' st.global.cg.v2.f32 are visible in L2
        // before tid==0 executes the release-acquire atomic handoff.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            uint32_t old = fp8d_atom_acq_rel_add(&done_counters[tile_linear], 1u);
            if (old == static_cast<uint32_t>(K_SPLIT - 1)) {
                fp8d_st_u32_cg(&done_counters[tile_linear], 0u);
                sm.s_is_last = 1;
            } else {
                sm.s_is_last = 0;
            }
        }
        __syncthreads();

        if (sm.s_is_last) {
            // 16 consecutive threads per row x 2 floats/thread = 128B coalesced L2 read + 64B BF16 store!
            const float* p_tile =
                partials + static_cast<size_t>(tile_linear * K_SPLIT) * FP8D_PARTIAL_TILE_ELEMS;
            const int col2 = (tid & 15) << 1; // 0, 2, ..., 30
            const int row0 = tid >> 4;        // 0..7
            for (int r = row0; r < m; r += 8) {
                const int off = r * 32 + col2;
                float s0, s1;
                if constexpr (K_SPLIT == 2) {
                    float2 p0 = fp8d_ld_f32x2_cg(p_tile + 0 * FP8D_PARTIAL_TILE_ELEMS + off);
                    float2 p1 = fp8d_ld_f32x2_cg(p_tile + 1 * FP8D_PARTIAL_TILE_ELEMS + off);
                    // Strictly deterministic IEEE-754 reduction order across k_split = 0..1:
                    s0 = __fadd_rn(p0.x, p1.x);
                    s1 = __fadd_rn(p0.y, p1.y);
                } else {
                    static_assert(K_SPLIT == 4, "K_SPLIT must be 2 or 4 in split-K epilogue");
                    float2 p0 = fp8d_ld_f32x2_cg(p_tile + 0 * FP8D_PARTIAL_TILE_ELEMS + off);
                    float2 p1 = fp8d_ld_f32x2_cg(p_tile + 1 * FP8D_PARTIAL_TILE_ELEMS + off);
                    float2 p2 = fp8d_ld_f32x2_cg(p_tile + 2 * FP8D_PARTIAL_TILE_ELEMS + off);
                    float2 p3 = fp8d_ld_f32x2_cg(p_tile + 3 * FP8D_PARTIAL_TILE_ELEMS + off);
                    // Strictly deterministic IEEE-754 pairwise reduction order across k_split = 0..3:
                    s0 = __fadd_rn(__fadd_rn(p0.x, p1.x), __fadd_rn(p2.x, p3.x));
                    s1 = __fadd_rn(__fadd_rn(p0.y, p1.y), __fadd_rn(p2.y, p3.y));
                }
                uint16_t* dst = c_bf16 + static_cast<size_t>(r) * c_row_stride + c_batch_off + col2;
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(s0, s1);
            }
        }
    }
}

static inline int choose_k_split(int64_t total_n_tiles, int k_tiles, bool has_half, bool has_ws) {
    if (has_half || !has_ws || total_n_tiles > FP8D_MAX_SPLIT_TILES) {
        return 1;
    }
    if (total_n_tiles <= 96 && k_tiles >= 20) {
        return 4;
    }
    return 1;
}

template <int M_TILES>
static inline void launch_m_tiles(
    int k_split,
    int n_tiles_per_batch,
    int batch_count,
    const uint8_t* a_fp8,
    const uint8_t* a_sf_swizzled,
    const uint8_t* b_fp8,
    const uint8_t* b_sf_swizzled,
    uint16_t* c_bf16,
    float* partials,
    uint32_t* done_counters,
    int m,
    int n,
    int k,
    int c_row_stride,
    int c_batch_stride,
    cudaStream_t st) {
    if (k_split == 4) {
        dim3 grid(n_tiles_per_batch, 4, batch_count);
        sm120_mxfp8_decode_gemm_kernel<M_TILES, 4><<<grid, 128, 0, st>>>(
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            partials, done_counters, m, n, k, c_row_stride, c_batch_stride);
    } else if (k_split == 2) {
        dim3 grid(n_tiles_per_batch, 2, batch_count);
        sm120_mxfp8_decode_gemm_kernel<M_TILES, 2><<<grid, 128, 0, st>>>(
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            partials, done_counters, m, n, k, c_row_stride, c_batch_stride);
    } else {
        dim3 grid(n_tiles_per_batch, 1, batch_count);
        sm120_mxfp8_decode_gemm_kernel<M_TILES, 1><<<grid, 128, 0, st>>>(
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            nullptr, nullptr, m, n, k, c_row_stride, c_batch_stride);
    }
}

static int launch_sm120_mxfp8_decode_impl(
    const uint8_t* a_fp8,
    const uint8_t* a_sf_swizzled,
    const uint8_t* b_fp8,
    const uint8_t* b_sf_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    int batch_count,
    int c_row_stride,
    int c_batch_stride,
    int use_aux,
    ds_stream_t stream) {
    if (fp8_decode_disabled()) return -1;
    if (m < 2 || m > FP8D_MAX_M) return -1;
    if (batch_count < 1 || batch_count > 65535 || n <= 0 || k < 128) return -1;
    if ((n & 31) != 0 || (k & 63) != 0) return -1;
    if (batch_count > 1 && (n & 127) != 0) return -1;
    if (c_row_stride < n || c_batch_stride < 0 || (c_row_stride & 1) != 0 || (c_batch_stride & 1) != 0) return -1;
    if (a_fp8 == nullptr || a_sf_swizzled == nullptr || b_fp8 == nullptr
        || b_sf_swizzled == nullptr || c_bf16 == nullptr) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(a_fp8) | reinterpret_cast<uintptr_t>(b_fp8)) & 15u) != 0) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(a_sf_swizzled) | reinterpret_cast<uintptr_t>(b_sf_swizzled)
          | reinterpret_cast<uintptr_t>(c_bf16)) & 3u) != 0) {
        return -1;
    }

    auto st = static_cast<cudaStream_t>(stream);
    // Warm workspace eagerly on any non-capture call (even K_SPLIT==1) so future captured
    // K_SPLIT={2,4} launches always observe a ready, zeroed done_counters buffer.
    Fp8DecodeWs* ws = try_get_fp8_decode_ws(st);

    const int n_tiles_per_batch = n >> 5;
    const int64_t total_n_tiles_64 =
        static_cast<int64_t>(batch_count) * static_cast<int64_t>(n_tiles_per_batch);
    if (total_n_tiles_64 <= 0 || total_n_tiles_64 > INT32_MAX) return -1;

    const int k_tiles = k >> 7;
    const bool has_half = (k & 127) != 0;
    const int k_split = choose_k_split(total_n_tiles_64, k_tiles, has_half, ws != nullptr);

    const int slot = (use_aux != 0) ? 1 : 0;
    float* partials = (k_split > 1 && ws != nullptr) ? ws->partials[slot] : nullptr;
    uint32_t* done_counters = (k_split > 1 && ws != nullptr) ? ws->done_counters[slot] : nullptr;

    if (m <= 16) {
        launch_m_tiles<1>(
            k_split, n_tiles_per_batch, batch_count,
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            partials, done_counters, m, n, k, c_row_stride, c_batch_stride, st);
    } else if (m <= 32) {
        launch_m_tiles<2>(
            k_split, n_tiles_per_batch, batch_count,
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            partials, done_counters, m, n, k, c_row_stride, c_batch_stride, st);
    } else if (m <= 48) {
        launch_m_tiles<3>(
            k_split, n_tiles_per_batch, batch_count,
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            partials, done_counters, m, n, k, c_row_stride, c_batch_stride, st);
    } else {
        launch_m_tiles<4>(
            k_split, n_tiles_per_batch, batch_count,
            a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
            partials, done_counters, m, n, k, c_row_stride, c_batch_stride, st);
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

int ds_sm120_mxfp8_decode_warmup(ds_stream_t stream) {
    if (fp8_decode_disabled()) return 0;
    (void)try_get_fp8_decode_ws(static_cast<cudaStream_t>(stream));
    return 0;
}

int ds_sm120_mxfp8_decode_gemm_bf16(
    const uint8_t* a_fp8,
    const uint8_t* a_sf_swizzled,
    const uint8_t* b_fp8,
    const uint8_t* b_sf_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    int use_aux,
    ds_stream_t stream) {
    return launch_sm120_mxfp8_decode_impl(
        a_fp8, a_sf_swizzled, b_fp8, b_sf_swizzled, c_bf16,
        m, n, k, /*batch_count=*/1, /*c_row_stride=*/n, /*c_batch_stride=*/0,
        use_aux, stream);
}

int ds_sm120_mxfp8_decode_grouped_wo_a_bf16(
    const uint8_t* a_fp8_grouped,
    const uint8_t* a_sf_grouped,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_sf_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (o_groups <= 0 || o_lora_rank <= 0) return -1;
    int64_t row_stride64 = static_cast<int64_t>(o_groups) * static_cast<int64_t>(o_lora_rank);
    if (row_stride64 > INT32_MAX) return -1;
    return launch_sm120_mxfp8_decode_impl(
        a_fp8_grouped, a_sf_grouped, wo_a_fp8, wo_a_sf_swizzled, out_bf16,
        m, o_lora_rank, group_in_dim, /*batch_count=*/o_groups,
        /*c_row_stride=*/static_cast<int>(row_stride64), /*c_batch_stride=*/o_lora_rank,
        /*use_aux=*/0, stream);
}

} // extern "C"
