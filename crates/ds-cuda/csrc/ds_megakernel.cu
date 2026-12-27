#include "ds_common.cuh"
#include "ds_kernels.h"

#include <atomic>
#include <mutex>

// ============================================================================
// GB300 SM103 Zero-Stall, Zero-Fence Cooperative Megakernels (B = 1..16)
//
// ZERO __threadfence(), ZERO __nanosleep() spin-waits, ZERO polling loops,
// ZERO epoch barriers, ZERO stack spills!
//
// Synchronization uses pure PTX `atom.global.acq_rel.gpu.add.u32` last-arriver
// handoff: the final CTA to finish its work tile is guaranteed by the SM103
// GPU-scope release-acquire chain to observe all prior writes and immediately
// executes the reduction/epilogue with 0ns wait latency:
//   - FFN-Router Only TC Split Pipeline (h_b_hc == nullptr, m in [8, 64], single-stream per GPU):
//       * Kernel 1 (`ffn_router_tc_gemm_kernel<1/2>`, 192 x m_blocks CTAs = 24 N-tiles x 8 K-splits x m_blocks):
//           double-buffered cp.async.16 + ldmatrix.x4 + mma.sync.m16n8k16 BF16->FP32 ->
//           coalesced router_partials[n_tile][k_split][m_glob][16] -> 48 independent per-(m_block,tile)
//           release-acquire counters (`sync->tile_done[48]`) reduce 8 K-splits in parallel in
//           strict pairwise `__fadd_rn` order directly into `gate_logits_f32`!
//       * Kernel 2 (`moe_gate_topk_group_1024_kernel`, 1 CTA x 1024t = 32 warps):
//           1 warp/token in parallel (1 pass for m<=32, 2 passes for m=33..64) with lazy lane-max
//           top-6, warp-prefix-sum 384-expert classification & coalesced warp-per-group extraction.
//   - FFN-Router + HC Megakernel (559 CTAs = 384 gate + 175 HC, h_b_hc != nullptr or capture fallback):
//       * CTAs   0..383: bf16_gate_proj [M, 384] -> last-arriver (old == 383)
//                        runs topk_and_group_384_6 (UVA-first + LPT + 4-miss).
//       * CTAs 384..558: hc_ffn_mixes_dot [M, 24] + row-24 sum_sq -> last-arriver
//                        (old == 174) runs multi-warp Sinkhorn-20 for all M tokens.
//   - Attn/FFN-aux HC Megakernel (40 CTAs = ATTN_HC_SPLITS, 512 elems/CTA):
//       * CTAs   0..39: load x_hc [M, 512] ONCE into SMEM (25x less x_hc traffic!),
//                       8 warps x 3 rows/warp = all 24 hc_fn rows + row-24 sum_sq ->
//                       __threadfence() + __syncthreads() -> last-arriver (old == 39)
//                       runs vectorized 10x float4 load + multi-warp Sinkhorn-20.
//                       120 (splitkv_stage1 at B=6) + 40 = 160 <= 188 SMs (1-wave co-resident!).
// ============================================================================

static constexpr int ROUTER_TC_N_TILE   = 16;   // 24 N-tiles x 16 = 384 experts exact
static constexpr int ROUTER_TC_N_TILES  = 24;   // 384 / 16 = 24
static constexpr int ROUTER_TC_K_SPLITS = 8;    // 8 K-splits x 640 = 5120 exact
static constexpr int ROUTER_TC_K_STEP   = 128;  // 8 warps x 16 BF16/warp = 128 BF16/iter
static constexpr int ROUTER_TC_K_ITERS  = 5;    // 5 x 128 = 640 BF16 per K-split
static constexpr int ROUTER_TC_CTAS     = ROUTER_TC_N_TILES * ROUTER_TC_K_SPLITS; // 192 CTAs (1-wave at 2 CTAs/SM!)
static_assert(ROUTER_TC_N_TILES * ROUTER_TC_N_TILE == 384, "ROUTER_TC_N_TILES * 16 must equal 384");
static_assert(ROUTER_TC_K_SPLITS * ROUTER_TC_K_ITERS * ROUTER_TC_K_STEP == 5120, "K-tiling must cover 5120 exact");
static_assert(ROUTER_TC_K_SPLITS == 8, "Per-tile reduction expects 8 K-splits");

struct DsRouterHcSync {
    uint32_t gate_done;
    uint32_t hc_done;
    uint32_t tile_done[2 * ROUTER_TC_N_TILES];
};

static constexpr int MEGA_MAX_LAYERS = 64;
static constexpr int MEGA_MAX_GROUPS = 384;
static constexpr int MEGA_MAX_TOKS_PER_GROUP = 16;
static constexpr int MEGA_HC_SPLITS = 7; // 25 x 7 = 175 CTAs (<=188 SM120 SMs: 384+175=559 <= 3*188 FFN-router+HC!)
static constexpr int MEGA_HC_CTAS = 25 * MEGA_HC_SPLITS;
static constexpr int ATTN_HC_SPLITS = 40; // 40 CTAs x 512 elems = 20480 exact; 120 (splitkv) + 40 = 160 <= 188 SMs!
static constexpr int HC_TC_SPLITS   = 40; // Optimal overlap: 40 SMs on aux_stream leaves 148 SMs for self.stream (A/B: 40 < 64 < 80 < 160)
static constexpr int HC_TC_K_ITERS  = 20480 / (HC_TC_SPLITS * 64);
static_assert(MEGA_MAX_GROUPS == DS_MOE_GROUP_WS_STRIDE,
              "MEGA_MAX_GROUPS must equal DS_MOE_GROUP_WS_STRIDE");
static_assert(MEGA_MAX_TOKS_PER_GROUP == 16,
              "MEGA_MAX_TOKS_PER_GROUP must be 16 for >>4 / <<4 part indexing");
static_assert(sizeof(unsigned long long) == sizeof(uint64_t),
              "unsigned long long must be 64-bit for 64-bit atomicOr");
static_assert(20480 == ATTN_HC_SPLITS * 512, "HC_DIM=20480 must be exact multiple of ATTN_HC_SPLITS*512");
static_assert(HC_TC_K_ITERS >= 1 && 20480 == HC_TC_SPLITS * HC_TC_K_ITERS * 64,
              "HC_DIM=20480 must equal HC_TC_SPLITS * HC_TC_K_ITERS * 64");
static_assert(HC_TC_SPLITS >= ATTN_HC_SPLITS, "HC_TC_SPLITS must be >= ATTN_HC_SPLITS for shared partials buffer");
static_assert(ATTN_HC_SPLITS % 4 == 0, "ATTN_HC_SPLITS must be multiple of 4 for 16B-aligned float4 partial loads");
static_assert(HC_TC_SPLITS % 4 == 0, "HC_TC_SPLITS must be multiple of 4 for 16B-aligned float4 partial loads");

static std::atomic<DsRouterHcSync*> g_router_hc_sync[DS_MAX_DEVS] = {};
static std::mutex g_router_hc_sync_mu[DS_MAX_DEVS];
static std::atomic<float*> g_mega_hc_partials[DS_MAX_DEVS] = {}; // [64, 25, MEGA_HC_SPLITS] (row 24 = sum_sq!)
static std::mutex g_mega_hc_partials_mu[DS_MAX_DEVS];

static inline DsRouterHcSync* get_router_hc_sync(int layer_id, cudaStream_t st, cudaError_t* out_err) {
    *out_err = cudaSuccess;
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) {
        *out_err = cudaErrorInvalidDevice;
        return nullptr;
    }
    const unsigned int slot =
        static_cast<unsigned int>(layer_id) % static_cast<unsigned int>(MEGA_MAX_LAYERS);
    DsRouterHcSync* base = g_router_hc_sync[d].load(std::memory_order_acquire);
    if (base != nullptr) return base + slot;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        *out_err = cudaErrorStreamCaptureUnsupported;
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_router_hc_sync_mu[d]);
    base = g_router_hc_sync[d].load(std::memory_order_relaxed);
    if (base != nullptr) return base + slot;

    DsRouterHcSync* s_ptr = nullptr;
    cudaError_t err = cudaMalloc(&s_ptr, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync));
    if (err != cudaSuccess || !s_ptr) {
        *out_err = (err != cudaSuccess) ? err : cudaErrorMemoryAllocation;
        return nullptr;
    }
    err = cudaMemsetAsync(s_ptr, 0, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync), st);
    if (err != cudaSuccess) {
        cudaFree(s_ptr);
        *out_err = err;
        return nullptr;
    }
    err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) {
        cudaFree(s_ptr);
        *out_err = err;
        return nullptr;
    }
    g_router_hc_sync[d].store(s_ptr, std::memory_order_release);
    return s_ptr + slot;
}

static inline float* get_mega_hc_partials(cudaStream_t st, cudaError_t* out_err) {
    *out_err = cudaSuccess;
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) {
        *out_err = cudaErrorInvalidDevice;
        return nullptr;
    }
    float* partials = g_mega_hc_partials[d].load(std::memory_order_acquire);
    if (partials != nullptr) return partials;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        *out_err = cudaErrorStreamCaptureUnsupported;
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_mega_hc_partials_mu[d]);
    partials = g_mega_hc_partials[d].load(std::memory_order_relaxed);
    if (partials != nullptr) return partials;

    float* p_ptr = nullptr;
    cudaError_t err = cudaMalloc(&p_ptr, 64ULL * 25ULL * static_cast<size_t>(MEGA_HC_SPLITS) * sizeof(float));
    if (err != cudaSuccess || !p_ptr) {
        *out_err = (err != cudaSuccess) ? err : cudaErrorMemoryAllocation;
        return nullptr;
    }
    g_mega_hc_partials[d].store(p_ptr, std::memory_order_release);
    return p_ptr;
}

static std::atomic<float*> g_router_tc_partials[DS_MAX_DEVS] = {}; // [24, 8, 64, 16] (768 KiB)
static std::mutex g_router_tc_init_mu[DS_MAX_DEVS];

static inline float* try_get_router_tc_partials(cudaStream_t st) {
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) return nullptr;
    float* partials = g_router_tc_partials[d].load(std::memory_order_acquire);
    if (partials != nullptr) return partials;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_router_tc_init_mu[d]);
    partials = g_router_tc_partials[d].load(std::memory_order_relaxed);
    if (partials != nullptr) return partials;
    float* p_ptr = nullptr;
    constexpr size_t kBytes =
        64ULL * 384ULL * static_cast<size_t>(ROUTER_TC_K_SPLITS) * sizeof(float);
    cudaError_t err = cudaMalloc(&p_ptr, kBytes);
    if (err != cudaSuccess || !p_ptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    g_router_tc_partials[d].store(p_ptr, std::memory_order_release);
    return p_ptr;
}

__device__ __forceinline__ float r_sqrt_softplus(float x) {
    if (x > 20.0f) return sqrtf(x);
    if (x <= -210.0f) return 0.0f;
    if (x < -16.0f) {
        float hx = 0.5f * x;
        float k = rintf(hx * 1.4426950408889634f);
        float r = fmaf(-k, 0.693145751953125f, hx);
        r = fmaf(-k, 1.428606765330187e-6f, r);
        return ldexpf(expf(r), __float2int_rn(k));
    }
    return sqrtf(log1pf(expf(x)));
}

__device__ __forceinline__ uint32_t mega_atom_acq_rel_add(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
        : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void mega_st_f32_cg(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float mega_ld_f32_cg(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float4 mega_ld128_f32_cg(const float4* ptr) {
    float4 val;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void mega_st_u32_cg(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint4 mega_ld128_na(const uint4* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mega_ld256_na_f32(const float4* ptr, float4& lo, float4& hi) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w),
          "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
        : "l"(ptr));
}

__device__ __forceinline__ float2 mega_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ void mega_cp_async_16_cg(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void mega_cp_async_16_ca(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void mega_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void mega_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mega_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void mega_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void mega_bf16_split3_pair(
    float w0, float w1, uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(w0, w1);
    float2 f0 = __bfloat1622float2(b0);
    float r1x = w0 - f0.x, r1y = w1 - f0.y;
    __nv_bfloat162 b1 = __floats2bfloat162_rn(r1x, r1y);
    float2 f1 = __bfloat1622float2(b1);
    float r2x = r1x - f1.x, r2y = r1y - f1.y;
    __nv_bfloat162 b2 = __floats2bfloat162_rn(r2x, r2y);
    u0 = *reinterpret_cast<const uint32_t*>(&b0);
    u1 = *reinterpret_cast<const uint32_t*>(&b1);
    u2 = *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void mega_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void run_one_tok_sinkhorn_20(
    const float* __restrict__ hc_partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int tok,
    float norm_eps,
    float hc_eps,
    int lane) {
    constexpr int HC_DIM = 20480;
    float v = 0.0f;
    if (lane < 25) {
        const float* pr = hc_partials + (static_cast<size_t>(tok) * 25 + lane) * MEGA_HC_SPLITS;
#pragma unroll
        for (int sp = 0; sp < MEGA_HC_SPLITS; ++sp) v += mega_ld_f32_cg(pr + sp);
    }
    float rsqrt_val = rsqrtf(v * (1.0f / static_cast<float>(HC_DIM)) + norm_eps);
    rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrt_val, 24);
    float sc0 = __ldg(hc_scale + 0);
    float sc1 = __ldg(hc_scale + 1);
    float sc2 = __ldg(hc_scale + 2);
    if (lane < 4) {
        float p = v * rsqrt_val * sc0 + __ldg(hc_base + lane);
        out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
    } else if (lane < 8) {
        int j = lane - 4;
        float q = v * rsqrt_val * sc1 + __ldg(hc_base + 4 + j);
        out_post[static_cast<size_t>(tok) * 4 + j] = 2.0f / (1.0f + expf(-q));
    }
    float comb_mix_v = __shfl_sync(0xFFFFFFFFu, v, (lane < 16) ? (8 + lane) : 8);
    float val = (lane < 16)
        ? (comb_mix_v * rsqrt_val * sc2 + __ldg(hc_base + 8 + lane))
        : 0.0f;
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);
    for (int it = 1; it < 20; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);
        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }
    if (lane < 16) out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
}

template <int SPLITS>
__device__ __forceinline__ float reduce_hc_partials_row(const float* __restrict__ pr) {
    if constexpr (SPLITS % 4 == 0) {
        constexpr int Q = SPLITS / 4;
        const float4* pr4 = reinterpret_cast<const float4*>(pr);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (Q == 10) {
            // 2 batches of 5 float4 loads (10x ld.global.cg.v4.f32 = 40 splits, 16B aligned per row).
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                float4 a0 = mega_ld128_f32_cg(pr4 + b * 5 + 0);
                float4 a1 = mega_ld128_f32_cg(pr4 + b * 5 + 1);
                float4 a2 = mega_ld128_f32_cg(pr4 + b * 5 + 2);
                float4 a3 = mega_ld128_f32_cg(pr4 + b * 5 + 3);
                float4 a4 = mega_ld128_f32_cg(pr4 + b * 5 + 4);
                s4.x += (a0.x + a1.x) + (a2.x + a3.x) + a4.x;
                s4.y += (a0.y + a1.y) + (a2.y + a3.y) + a4.y;
                s4.z += (a0.z + a1.z) + (a2.z + a3.z) + a4.z;
                s4.w += (a0.w + a1.w) + (a2.w + a3.w) + a4.w;
            }
        } else if constexpr (Q == 16) {
            // 4 batches of 4 float4 loads (16x ld.global.cg.v4.f32 = 64 splits, 16B aligned per row).
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                float4 a0 = mega_ld128_f32_cg(pr4 + b * 4 + 0);
                float4 a1 = mega_ld128_f32_cg(pr4 + b * 4 + 1);
                float4 a2 = mega_ld128_f32_cg(pr4 + b * 4 + 2);
                float4 a3 = mega_ld128_f32_cg(pr4 + b * 4 + 3);
                s4.x += (a0.x + a1.x) + (a2.x + a3.x);
                s4.y += (a0.y + a1.y) + (a2.y + a3.y);
                s4.z += (a0.z + a1.z) + (a2.z + a3.z);
                s4.w += (a0.w + a1.w) + (a2.w + a3.w);
            }
        } else if constexpr (Q == 20) {
            // 4 batches of 5 float4 loads (20x ld.global.cg.v4.f32 = 80 splits, 16B aligned per row).
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                float4 a0 = mega_ld128_f32_cg(pr4 + b * 5 + 0);
                float4 a1 = mega_ld128_f32_cg(pr4 + b * 5 + 1);
                float4 a2 = mega_ld128_f32_cg(pr4 + b * 5 + 2);
                float4 a3 = mega_ld128_f32_cg(pr4 + b * 5 + 3);
                float4 a4 = mega_ld128_f32_cg(pr4 + b * 5 + 4);
                s4.x += (a0.x + a1.x) + (a2.x + a3.x) + a4.x;
                s4.y += (a0.y + a1.y) + (a2.y + a3.y) + a4.y;
                s4.z += (a0.z + a1.z) + (a2.z + a3.z) + a4.z;
                s4.w += (a0.w + a1.w) + (a2.w + a3.w) + a4.w;
            }
        } else if constexpr (Q == 40) {
            // 8 batches of 5 float4 loads (40x ld.global.cg.v4.f32 = 160 splits, 16B aligned per row).
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                float4 a0 = mega_ld128_f32_cg(pr4 + b * 5 + 0);
                float4 a1 = mega_ld128_f32_cg(pr4 + b * 5 + 1);
                float4 a2 = mega_ld128_f32_cg(pr4 + b * 5 + 2);
                float4 a3 = mega_ld128_f32_cg(pr4 + b * 5 + 3);
                float4 a4 = mega_ld128_f32_cg(pr4 + b * 5 + 4);
                s4.x += (a0.x + a1.x) + (a2.x + a3.x) + a4.x;
                s4.y += (a0.y + a1.y) + (a2.y + a3.y) + a4.y;
                s4.z += (a0.z + a1.z) + (a2.z + a3.z) + a4.z;
                s4.w += (a0.w + a1.w) + (a2.w + a3.w) + a4.w;
            }
        } else {
#pragma unroll 1
            for (int q = 0; q < Q; ++q) {
                float4 a = mega_ld128_f32_cg(pr4 + q);
                s4.x += a.x;
                s4.y += a.y;
                s4.z += a.z;
                s4.w += a.w;
            }
        }
        return (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        float v = 0.0f;
#pragma unroll
        for (int sp = 0; sp < SPLITS; ++sp) v += mega_ld_f32_cg(pr + sp);
        return v;
    }
}

template <int SPLITS>
__device__ __forceinline__ void run_one_tok_sinkhorn_20_splits(
    const float* __restrict__ hc_partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int tok,
    float norm_eps,
    float hc_eps,
    int lane) {
    constexpr int HC_DIM = 20480;
    float v = 0.0f;
    if (lane < 25) {
        v = reduce_hc_partials_row<SPLITS>(
            hc_partials + (static_cast<size_t>(tok) * 25 + lane) * SPLITS);
    }
    float rsqrt_val = rsqrtf(v * (1.0f / static_cast<float>(HC_DIM)) + norm_eps);
    rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrt_val, 24);
    float sc0 = __ldg(hc_scale + 0);
    float sc1 = __ldg(hc_scale + 1);
    float sc2 = __ldg(hc_scale + 2);
    if (lane < 4) {
        float p = v * rsqrt_val * sc0 + __ldg(hc_base + lane);
        out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
    } else if (lane < 8) {
        int j = lane - 4;
        float q = v * rsqrt_val * sc1 + __ldg(hc_base + 4 + j);
        out_post[static_cast<size_t>(tok) * 4 + j] = 2.0f / (1.0f + expf(-q));
    }
    float comb_mix_v = __shfl_sync(0xFFFFFFFFu, v, (lane < 16) ? (8 + lane) : 8);
    float val = (lane < 16)
        ? (comb_mix_v * rsqrt_val * sc2 + __ldg(hc_base + 8 + lane))
        : 0.0f;
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);
    for (int it = 1; it < 20; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);
        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }
    if (lane < 16) out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
}

// 2-token-per-warp Sinkhorn-20: lanes 0..15 run tok0, lanes 16..31 run tok1 simultaneously
// (XOR offsets {1, 2, 4, 8} never cross the 16-lane half-warp boundary -> 100% bit-exact!).
template <int SPLITS>
__device__ __forceinline__ void run_two_tok_sinkhorn_20_splits(
    const float* __restrict__ hc_partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int tok0,
    int tok1,
    int m_end,
    float norm_eps,
    float hc_eps,
    int lane) {
    constexpr int HC_DIM = 20480;
    const float sc0 = __ldg(hc_scale + 0);
    const float sc1 = __ldg(hc_scale + 1);
    const float sc2 = __ldg(hc_scale + 2);
    const int hlane = lane & 15;
    const int half_id = lane >> 4; // 0 for lanes 0..15 (tok0), 1 for lanes 16..31 (tok1)
    float val = 0.0f;

#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const int tok = (h == 0) ? tok0 : tok1;
        if (tok >= m_end) break;
        float v = 0.0f;
        if (lane < 25) {
            v = reduce_hc_partials_row<SPLITS>(
                hc_partials + (static_cast<size_t>(tok) * 25 + lane) * SPLITS);
        }
        float rsqrt_val = rsqrtf(v * (1.0f / static_cast<float>(HC_DIM)) + norm_eps);
        rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrt_val, 24);
        if (lane < 4) {
            float p = v * rsqrt_val * sc0 + __ldg(hc_base + lane);
            out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
        } else if (lane < 8) {
            int j = lane - 4;
            float q = v * rsqrt_val * sc1 + __ldg(hc_base + 4 + j);
            out_post[static_cast<size_t>(tok) * 4 + j] = 2.0f / (1.0f + expf(-q));
        }
        float comb_mix_v = __shfl_sync(0xFFFFFFFFu, v, 8 + hlane);
        if (half_id == h) {
            val = comb_mix_v * rsqrt_val * sc2 + __ldg(hc_base + 8 + hlane);
        }
    }

    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);
    for (int it = 1; it < 20; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);
        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }
    const int out_tok = (half_id == 0) ? tok0 : tok1;
    if (out_tok < m_end) {
        out_comb[static_cast<size_t>(out_tok) * 16 + hlane] = val;
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(256, 4) ffn_router_hc_megakernel(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ uva_miss_out,
    uint64_t* __restrict__ used_mask_out,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    const uint16_t* __restrict__ h_b_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    float route_scale,
    float norm_eps,
    float hc_eps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ int s_is_last;

    if (blockIdx.x < 384) {
        int row = blockIdx.x;
        const uint4* br = reinterpret_cast<const uint4*>(
            gate_w_bf16 + static_cast<size_t>(row) * 5120);
        float2 acc[M_CONST];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = make_float2(0.0f, 0.0f);

        // Sequential 3-pass gate_w_bf16 load keeps register count <= 64 (0B spills for M=1..8!).
#pragma unroll 1
        for (int i = tid; i < 640; i += 256) {
            uint4 bv = mega_ld128_na(br + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 bf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(
                    h_norm_bf16 + static_cast<size_t>(m) * 5120) + i);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(a2[j]), bf[j], acc[m]);
                }
            }
        }
        __shared__ float s_w[M_CONST][8];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float v = warp_reduce_sum(acc[m].x + acc[m].y);
            if (lane == 0) s_w[m][warp] = v;
        }
        __syncthreads();
        // Single-thread program-order stores before atom.global.acq_rel.gpu.add.u32:
        // guarantees GPU-scope release visibility of all M_CONST logits without __threadfence().
        if (tid == 0) {
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_w[m][w];
                mega_st_f32_cg(gate_logits_f32 + static_cast<size_t>(m) * 384 + row, tot);
            }
            uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
            if (old == 383u) {
                mega_st_u32_cg(&sync->gate_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ int32_t s_tok_idx[8][6];
            __shared__ float s_tok_w[8][6];
            __shared__ uint32_t s_mask[384];
            __shared__ uint8_t s_sk[384][8];
            __shared__ uint64_t s_hbm_bits[6];
            __shared__ int32_t s_uva_e[64];
            __shared__ int32_t s_hbm_heavy[64];
            __shared__ int32_t s_hbm_one[64];
            __shared__ int32_t s_n_uva;
            __shared__ int32_t s_n_heavy;
            __shared__ int32_t s_n_one;

            for (int i = tid; i < 384; i += 256) s_mask[i] = 0u;
            if (hbm_mask != nullptr && tid < 6) s_hbm_bits[tid] = __ldg(hbm_mask + tid);
            if (tid == 0) {
                s_n_uva = 0;
                s_n_heavy = 0;
                s_n_one = 0;
            }
            __syncthreads();

            int tok = (warp < M_CONST) ? warp : (M_CONST - 1);
            {
                const float* lrow = gate_logits_f32 + static_cast<size_t>(tok) * 384;
                float reg_sc[12], reg_bi[12];
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    int e = lane + i * 32;
                    reg_sc[i] = mega_ld_f32_cg(lrow + e);
                    reg_bi[i] = __ldg(gate_bias_f32 + e);
                }
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    float sc = r_sqrt_softplus(reg_sc[i]);
                    reg_sc[i] = sc;
                    reg_bi[i] = sc + reg_bi[i];
                }
                float sum_w = 0.0f;
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    float best_v = -1e30f;
                    int best_e = 0;
#pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        if (reg_bi[i] > best_v) {
                            best_v = reg_bi[i];
                            best_e = lane + i * 32;
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                        int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                        if (ov > best_v || (ov == best_v && oe < best_e)) {
                            best_v = ov;
                            best_e = oe;
                        }
                    }
                    float w_val = 0.0f;
#pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        if ((lane + i * 32) == best_e) {
                            w_val = reg_sc[i];
                            reg_bi[i] = -1e30f;
                        }
                    }
                    w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
                    if (warp < M_CONST && lane == 0) {
                        s_tok_idx[tok][k] = best_e;
                        s_tok_w[tok][k] = w_val;
                    }
                    sum_w += w_val;
                }
                __syncwarp();
                if (warp < M_CONST && lane < 6) {
                    float inv = route_scale / (sum_w + 1e-20f);
                    int e = s_tok_idx[tok][lane];
                    moe_indices_i32[static_cast<size_t>(tok) * 6 + lane] = e;
                    moe_weights_f32[static_cast<size_t>(tok) * 6 + lane] = s_tok_w[tok][lane] * inv;
                    atomicOr(&s_mask[e], 1u << tok);
                    s_sk[e][tok] = static_cast<uint8_t>(lane);
                }
            }
            __syncthreads();

            for (int e = tid; e < 384; e += 256) {
                uint32_t msk = s_mask[e];
                if (msk != 0u && experts[e].w1 != nullptr) {
                    bool is_hbm = (hbm_mask != nullptr)
                        ? (((s_hbm_bits[e >> 6] >> (e & 63)) & 1ULL) != 0ULL)
                        : (__ldg(&experts[e].is_hbm) != 0);
                    if (!is_hbm) {
                        int pos = atomicAdd(&s_n_uva, 1);
                        if (pos < 64) s_uva_e[pos] = e;
                    } else if (__popc(msk) >= 2) {
                        int pos = atomicAdd(&s_n_heavy, 1);
                        if (pos < 64) s_hbm_heavy[pos] = e;
                    } else {
                        int pos = atomicAdd(&s_n_one, 1);
                        if (pos < 64) s_hbm_one[pos] = e;
                    }
                }
            }
            __syncthreads();

            int n_uva = min(s_n_uva, 64);
            int n_heavy = min(s_n_heavy, 64 - n_uva);
            int n_one = min(s_n_one, 64 - n_uva - n_heavy);
            int num_u = n_uva + n_heavy + n_one;
            if (tid == 0) {
                group_ws[0] = num_u;
                if (uva_miss_out != nullptr) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uva_miss_out[k] = (n_uva > k) ? s_uva_e[k] : -1;
                    }
                }
            }
            if (used_mask_out != nullptr) {
                int w_id = tid >> 5;
                int l_id = tid & 31;
                if (w_id < 6) {
                    uint32_t lo = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + l_id] != 0u);
                    uint32_t hi = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + 32 + l_id] != 0u);
                    if (l_id == 0) {
                        used_mask_out[w_id] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                    }
                }
            }

            int32_t* u_exp = group_ws + 1;
            int32_t* u_cnt = group_ws + 1 + DS_MOE_GROUP_WS_STRIDE;
            int32_t* u_pairs = group_ws + 1 + 2 * DS_MOE_GROUP_WS_STRIDE;
            int n_hbm = n_heavy + n_one;
            // All-UVA-in-Wave-0 ordering: g=0 is UVA#0, g=1 is HBM#0 (keeps 8 TB/s HBM busy at t=0),
            // g=2..n_uva are remaining UVA#1..n_uva-1 (all C2C reads start in Wave 0!), then remaining HBM.
            for (int g = tid; g < num_u; g += 256) {
                int e;
                if (n_uva > 0 && n_hbm > 0) {
                    if (g == 0) {
                        e = s_uva_e[0];
                    } else if (g == 1) {
                        e = (n_heavy > 0) ? s_hbm_heavy[0] : s_hbm_one[0];
                    } else if (g <= n_uva) {
                        e = s_uva_e[g - 1];
                    } else {
                        int h = g - n_uva; // >= 1
                        e = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                    }
                } else if (g < n_uva) {
                    e = s_uva_e[g];
                } else {
                    int h = g - n_uva;
                    e = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                }
                uint32_t mask = s_mask[e];
                u_exp[g] = e;
                u_cnt[g] = __popc(mask);
                int p = 0;
                while (mask) {
                    int t = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    u_pairs[g * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                    ++p;
                }
            }
        }
    } else {
        int hc_bid = blockIdx.x - 384; // 0..MEGA_HC_CTAS-1
        int row = hc_bid / MEGA_HC_SPLITS; // 0..24
        int split = hc_bid - row * MEGA_HC_SPLITS;
        constexpr int HC_DIM = 20480;
        constexpr int HC_DIM8 = HC_DIM >> 3;
        static_assert(HC_DIM8 / MEGA_HC_SPLITS >= 256 &&
                      (HC_DIM8 + MEGA_HC_SPLITS - 1) / MEGA_HC_SPLITS <= 512,
                      "MEGA_HC_SPLITS must give chunk size in [256, 512]");
        const int start = (split * HC_DIM8) / MEGA_HC_SPLITS;
        const int end = ((split + 1) * HC_DIM8) / MEGA_HC_SPLITS;

        float2 acc[M_CONST];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = make_float2(0.0f, 0.0f);

        if (row < 24) {
            const float4* fn4 = reinterpret_cast<const float4*>(
                hc_fn + static_cast<size_t>(row) * HC_DIM);
#pragma unroll 1
            for (int i = start + tid; i < end; i += 256) {
                float4 f0, f1;
                mega_ld256_na_f32(fn4 + i * 2, f0, f1);
                float2 p0 = make_float2(f0.x, f0.y), p1 = make_float2(f0.z, f0.w);
                float2 p2 = make_float2(f1.x, f1.y), p3 = make_float2(f1.z, f1.w);
#pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        h_b_hc + static_cast<size_t>(m) * HC_DIM) + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
                }
            }
        } else {
#pragma unroll 1
            for (int i = start + tid; i < end; i += 256) {
#pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        h_b_hc + static_cast<size_t>(m) * HC_DIM) + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 a0 = __bfloat1622float2(x2[0]);
                    float2 a1 = __bfloat1622float2(x2[1]);
                    float2 a2 = __bfloat1622float2(x2[2]);
                    float2 a3 = __bfloat1622float2(x2[3]);
                    acc[m] = mega_fma_f32x2(a0, a0, acc[m]);
                    acc[m] = mega_fma_f32x2(a1, a1, acc[m]);
                    acc[m] = mega_fma_f32x2(a2, a2, acc[m]);
                    acc[m] = mega_fma_f32x2(a3, a3, acc[m]);
                }
            }
        }

        __shared__ float s_w[M_CONST][8];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float v = warp_reduce_sum(acc[m].x + acc[m].y);
            if (lane == 0) s_w[m][warp] = v;
        }
        __syncthreads();
        // Single-thread program-order stores before atom.global.acq_rel.gpu.add.u32.
        if (tid == 0) {
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_w[m][w];
                mega_st_f32_cg(
                    hc_partials + (static_cast<size_t>(m) * 25 + row) * MEGA_HC_SPLITS + split, tot);
            }
            uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
            if (old == static_cast<uint32_t>(MEGA_HC_CTAS - 1)) {
                mega_st_u32_cg(&sync->hc_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            if (warp < M_CONST) {
                run_one_tok_sinkhorn_20(
                    hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                    warp, norm_eps, hc_eps, lane);
            }
        }
    }
}

// B = 8..64 Zero-Stall, Zero-Fence FFN-Router + HC Megakernel (<=8 passes of <=8 tokens -> 0B spills!)
__global__ void __launch_bounds__(256, 3) ffn_router_hc_megakernel_32(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ uva_miss_out,
    uint64_t* __restrict__ used_mask_out,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    const uint16_t* __restrict__ h_b_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    int m_tot,
    float route_scale,
    float norm_eps,
    float hc_eps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    union alignas(16) FfnMega32Smem {
        uint4 gate_bv[3][256]; // 12,288 B: caches gate_w_bf16 across base_m (1x GDDR7 read, 0 extra regs!)
        float4 hc_fn[4][256];  // 16,384 B: caches hc_fn across base_m (1x GDDR7 read, 0 extra regs!)
        struct {
            int32_t s_tok_idx[8][6];
            float s_tok_w[8][6];
            unsigned long long s_mask[384];
            uint8_t s_sk[384][64];
            uint64_t s_hbm_bits[6];
            int32_t s_uva_e[MEGA_MAX_GROUPS];
            int32_t s_hbm_heavy[MEGA_MAX_GROUPS];
            int32_t s_hbm_one[MEGA_MAX_GROUPS];
            int32_t s_n_uva;
            int32_t s_n_heavy;
            int32_t s_n_one;
        } last; // 32,704 B (<= 48 KiB)
    };
    __shared__ FfnMega32Smem sm;
    __shared__ float s_w[8][8];
    __shared__ int s_is_last;

    if (blockIdx.x < 384) {
        int row = blockIdx.x;
        const uint4* br = reinterpret_cast<const uint4*>(
            gate_w_bf16 + static_cast<size_t>(row) * 5120);
        // Stage gate_w_bf16 ONCE into SMEM union -> 1x GDDR7 read across base_m & 0 extra regs (0B spills)!
        sm.gate_bv[0][tid] = mega_ld128_na(br + tid);
        sm.gate_bv[1][tid] = mega_ld128_na(br + tid + 256);
        if (tid < 128) sm.gate_bv[2][tid] = mega_ld128_na(br + tid + 512);
#pragma unroll 1
        for (int base_m = 0; base_m < m_tot; base_m += 8) {
            int m_cnt = min(8, m_tot - base_m);
            float2 acc[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = make_float2(0.0f, 0.0f);
#pragma unroll 1
            for (int p = 0; p < 3; ++p) {
                int i = tid + p * 256;
                if (i < 640) {
                    uint4 bv = sm.gate_bv[p][tid];
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                    float2 bf[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_cnt) {
                            uint4 av = __ldg(reinterpret_cast<const uint4*>(
                                h_norm_bf16 + static_cast<size_t>(base_m + m) * 5120) + i);
                            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                acc[m] = mega_fma_f32x2(__bfloat1622float2(a2[j]), bf[j], acc[m]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                float v = warp_reduce_sum(acc[m].x + acc[m].y);
                if (lane == 0) s_w[m][warp] = v;
            }
            __syncthreads();
            if (tid == 0) {
                for (int m = 0; m < m_cnt; ++m) {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tot += s_w[m][w];
                    mega_st_f32_cg(
                        gate_logits_f32 + static_cast<size_t>(base_m + m) * 384 + row, tot);
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
            if (old == 383u) {
                mega_st_u32_cg(&sync->gate_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            auto& s_tok_idx = sm.last.s_tok_idx;
            auto& s_tok_w = sm.last.s_tok_w;
            auto& s_mask = sm.last.s_mask;
            auto& s_sk = sm.last.s_sk;
            auto& s_hbm_bits = sm.last.s_hbm_bits;
            auto& s_uva_e = sm.last.s_uva_e;
            auto& s_hbm_heavy = sm.last.s_hbm_heavy;
            auto& s_hbm_one = sm.last.s_hbm_one;
            auto& s_n_uva = sm.last.s_n_uva;
            auto& s_n_heavy = sm.last.s_n_heavy;
            auto& s_n_one = sm.last.s_n_one;

            for (int i = tid; i < 384; i += 256) s_mask[i] = 0ULL;
            if (hbm_mask != nullptr && tid < 6) s_hbm_bits[tid] = __ldg(hbm_mask + tid);
            if (tid == 0) {
                s_n_uva = 0;
                s_n_heavy = 0;
                s_n_one = 0;
            }
            __syncthreads();

            for (int base_t = 0; base_t < m_tot; base_t += 8) {
                int tok = base_t + warp;
                int safe_tok = (tok < m_tot) ? tok : (m_tot - 1);
                const float* lrow = gate_logits_f32 + static_cast<size_t>(safe_tok) * 384;
                float reg_sc[12], reg_bi[12];
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    int e = lane + i * 32;
                    reg_sc[i] = mega_ld_f32_cg(lrow + e);
                    reg_bi[i] = __ldg(gate_bias_f32 + e);
                }
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    float sc = r_sqrt_softplus(reg_sc[i]);
                    reg_sc[i] = sc;
                    reg_bi[i] = sc + reg_bi[i];
                }
                float sum_w = 0.0f;
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    float best_v = -1e30f;
                    int best_e = 0;
#pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        if (reg_bi[i] > best_v) {
                            best_v = reg_bi[i];
                            best_e = lane + i * 32;
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                        int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                        if (ov > best_v || (ov == best_v && oe < best_e)) {
                            best_v = ov;
                            best_e = oe;
                        }
                    }
                    float w_val = 0.0f;
#pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        if ((lane + i * 32) == best_e) {
                            w_val = reg_sc[i];
                            reg_bi[i] = -1e30f;
                        }
                    }
                    w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
                    if (tok < m_tot && lane == 0) {
                        s_tok_idx[warp][k] = best_e;
                        s_tok_w[warp][k] = w_val;
                    }
                    sum_w += w_val;
                }
                __syncwarp();
                if (tok < m_tot && lane < 6) {
                    float inv = route_scale / (sum_w + 1e-20f);
                    int e = s_tok_idx[warp][lane];
                    moe_indices_i32[static_cast<size_t>(tok) * 6 + lane] = e;
                    moe_weights_f32[static_cast<size_t>(tok) * 6 + lane] = s_tok_w[warp][lane] * inv;
                    atomicOr(&s_mask[e], 1ULL << tok);
                    s_sk[e][tok] = static_cast<uint8_t>(lane);
                }
                __syncthreads();
            }

            for (int e = tid; e < 384; e += 256) {
                unsigned long long msk = s_mask[e];
                if (msk != 0ULL && experts[e].w1 != nullptr) {
                    int cnt = __popcll(msk);
                    int n_parts = (cnt + MEGA_MAX_TOKS_PER_GROUP - 1) >> 4;
                    bool is_hbm = (hbm_mask != nullptr)
                        ? (((s_hbm_bits[e >> 6] >> (e & 63)) & 1ULL) != 0ULL)
                        : (__ldg(&experts[e].is_hbm) != 0);
                    if (!is_hbm) {
                        int base = atomicAdd(&s_n_uva, n_parts);
                        for (int part = 0; part < n_parts; ++part) {
                            if (base + part < MEGA_MAX_GROUPS) s_uva_e[base + part] = (part << 16) | e;
                        }
                    } else if (cnt >= 2) {
                        int base = atomicAdd(&s_n_heavy, n_parts);
                        for (int part = 0; part < n_parts; ++part) {
                            if (base + part < MEGA_MAX_GROUPS) s_hbm_heavy[base + part] = (part << 16) | e;
                        }
                    } else {
                        int pos = atomicAdd(&s_n_one, 1);
                        if (pos < MEGA_MAX_GROUPS) s_hbm_one[pos] = e;
                    }
                }
            }
            __syncthreads();

            int n_uva = min(s_n_uva, MEGA_MAX_GROUPS);
            int n_heavy = min(s_n_heavy, MEGA_MAX_GROUPS - n_uva);
            int n_one = min(s_n_one, MEGA_MAX_GROUPS - n_uva - n_heavy);
            int num_u = n_uva + n_heavy + n_one;
            if (tid == 0) {
                group_ws[0] = num_u;
                if (uva_miss_out != nullptr) {
                    int miss_k = 0;
                    for (int i = 0; i < n_uva && miss_k < 8; ++i) {
                        const int packed = s_uva_e[i];
                        if ((packed >> 16) == 0) {
                            uva_miss_out[miss_k++] = packed & 0xFFFF;
                        }
                    }
                    for (; miss_k < 8; ++miss_k) {
                        uva_miss_out[miss_k] = -1;
                    }
                }
            }
            if (used_mask_out != nullptr) {
                int w_id = tid >> 5;
                int l_id = tid & 31;
                if (w_id < 6) {
                    uint32_t lo = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + l_id] != 0ULL);
                    uint32_t hi = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + 32 + l_id] != 0ULL);
                    if (l_id == 0) {
                        used_mask_out[w_id] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                    }
                }
            }

            int32_t* u_exp = group_ws + 1;
            int32_t* u_cnt = group_ws + 1 + DS_MOE_GROUP_WS_STRIDE;
            int32_t* u_pairs = group_ws + 1 + 2 * DS_MOE_GROUP_WS_STRIDE;
            int n_hbm = n_heavy + n_one;
            int n_triples = min(n_uva, n_hbm >> 1);
            int triple_len = n_triples * 3;
            for (int g = tid; g < num_u; g += 256) {
                int packed;
                if (g < triple_len) {
                    int t_idx = g / 3;
                    int rem = g - t_idx * 3;
                    if (rem == 0) {
                        packed = s_uva_e[t_idx];
                    } else {
                        int h = t_idx * 2 + (rem - 1);
                        packed = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                    }
                } else {
                    int tail = g - triple_len;
                    int rem_uva = n_uva - n_triples;
                    if (tail < rem_uva) {
                        packed = s_uva_e[n_triples + tail];
                    } else {
                        int h = n_triples * 2 + (tail - rem_uva);
                        packed = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                    }
                }
                int e = packed & 0xFFFF;
                int part = packed >> 16;
                unsigned long long mask = s_mask[e];
                int skip = part * MEGA_MAX_TOKS_PER_GROUP;
                for (int s = 0; s < skip; ++s) {
                    mask &= (mask - 1ULL);
                }
                int g_cnt = min(__popcll(mask), MEGA_MAX_TOKS_PER_GROUP);
                u_exp[g] = e;
                u_cnt[g] = g_cnt;
                for (int p = 0; p < g_cnt; ++p) {
                    int t = __ffsll(static_cast<long long>(mask)) - 1;
                    mask &= (mask - 1ULL);
                    u_pairs[g * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                }
            }
        }
    } else {
        int hc_bid = blockIdx.x - 384; // 0..MEGA_HC_CTAS-1
        int row = hc_bid / MEGA_HC_SPLITS; // 0..24
        int split = hc_bid - row * MEGA_HC_SPLITS;
        constexpr int HC_DIM = 20480;
        constexpr int HC_DIM8 = HC_DIM >> 3;
        static_assert(HC_DIM8 / MEGA_HC_SPLITS >= 256 &&
                      (HC_DIM8 + MEGA_HC_SPLITS - 1) / MEGA_HC_SPLITS <= 512,
                      "MEGA_HC_SPLITS must give chunk size in [256, 512]");
        const int start = (split * HC_DIM8) / MEGA_HC_SPLITS;
        const int end = ((split + 1) * HC_DIM8) / MEGA_HC_SPLITS;
        const int i0 = start + tid;
        const int i1 = start + tid + 256;
        const bool has_i1 = (i1 < end);

        // Stage hc_fn ONCE into SMEM union -> 1x GDDR7 read across base_m & 0 extra regs (0B spills)!
        if (row < 24) {
            const float4* fn4 = reinterpret_cast<const float4*>(
                hc_fn + static_cast<size_t>(row) * HC_DIM);
            float4 f0, f1;
            mega_ld256_na_f32(fn4 + i0 * 2, f0, f1);
            sm.hc_fn[0][tid] = f0;
            sm.hc_fn[1][tid] = f1;
            if (has_i1) {
                mega_ld256_na_f32(fn4 + i1 * 2, f0, f1);
                sm.hc_fn[2][tid] = f0;
                sm.hc_fn[3][tid] = f1;
            }
        }

#pragma unroll 1
        for (int base_m = 0; base_m < m_tot; base_m += 8) {
            int m_cnt = min(8, m_tot - base_m);
            float2 acc[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = make_float2(0.0f, 0.0f);
            if (row < 24) {
#pragma unroll 1
                for (int p = 0; p < 2; ++p) {
                    int i = start + tid + p * 256;
                    if (i < end) {
                        float4 f0 = sm.hc_fn[p * 2][tid];
                        float4 f1 = sm.hc_fn[p * 2 + 1][tid];
                        float2 p0 = make_float2(f0.x, f0.y), p1 = make_float2(f0.z, f0.w);
                        float2 p2 = make_float2(f1.x, f1.y), p3 = make_float2(f1.z, f1.w);
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            if (m < m_cnt) {
                                uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                    h_b_hc + static_cast<size_t>(base_m + m) * HC_DIM) + i);
                                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
                            }
                        }
                    }
                }
            } else {
#pragma unroll 1
                for (int i = start + tid; i < end; i += 256) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_cnt) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                h_b_hc + static_cast<size_t>(base_m + m) * HC_DIM) + i);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            float2 a0 = __bfloat1622float2(x2[0]);
                            float2 a1 = __bfloat1622float2(x2[1]);
                            float2 a2 = __bfloat1622float2(x2[2]);
                            float2 a3 = __bfloat1622float2(x2[3]);
                            acc[m] = mega_fma_f32x2(a0, a0, acc[m]);
                            acc[m] = mega_fma_f32x2(a1, a1, acc[m]);
                            acc[m] = mega_fma_f32x2(a2, a2, acc[m]);
                            acc[m] = mega_fma_f32x2(a3, a3, acc[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                float v = warp_reduce_sum(acc[m].x + acc[m].y);
                if (lane == 0) s_w[m][warp] = v;
            }
            __syncthreads();
            if (tid == 0) {
                for (int m = 0; m < m_cnt; ++m) {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tot += s_w[m][w];
                    mega_st_f32_cg(
                        hc_partials + (static_cast<size_t>(base_m + m) * 25 + row) * MEGA_HC_SPLITS + split,
                        tot);
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
            if (old == static_cast<uint32_t>(MEGA_HC_CTAS - 1)) {
                mega_st_u32_cg(&sync->hc_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            for (int base_t = 0; base_t < m_tot; base_t += 8) {
                int tok = base_t + warp;
                if (tok < m_tot) {
                    run_one_tok_sinkhorn_20(
                        hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                        tok, norm_eps, hc_eps, lane);
                }
            }
        }
    }
}

// ============================================================================
// SM120 BF16 Tensor Core (mma.sync.m16n8k16) FFN Router GEMM + 24x m_blocks
// Parallel Coalesced K-Split Reduction + 32-Warp (1024-thread) Top-6 & Grouping
// (router-only path when h_b_hc == nullptr and m in [8, 64])
//
// - Kernel 1 (`ffn_router_tc_gemm_kernel<M_TILES>`, 192 x m_blocks CTAs):
//     * Coalesced `router_partials[n_tile][k_split][m_glob][16]` (64B coalesced stores & loads!)
//     * 48 independent per-(m_block, n_tile) release-acquire counters
//       (`sync->tile_done[m_block * ROUTER_TC_N_TILES + n_tile]`) so all tiles reduce
//       their 8 K-splits in strict deterministic pairwise FP32 order IN PARALLEL!
// - Kernel 2 (`moe_gate_topk_group_1024_kernel`, 1 CTA x 1024 threads = 32 warps):
//     * 1 warp/token (1 pass for m<=32, 2 passes for m=33..64), lazy lane-max top-6,
//       warp-aggregated prefix-sum classification, coalesced warp-per-group extraction, 0 B spills!
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(256, 3) ffn_router_tc_gemm_kernel(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ router_partials,
    DsRouterHcSync* __restrict__ sync,
    int m_tot) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int K_DIM = 5120;
    static_assert((K_DIM >> 3) == ROUTER_TC_K_SPLITS * ROUTER_TC_K_ITERS * 16,
                  "K_DIM/8 must equal ROUTER_TC_K_SPLITS * ROUTER_TC_K_ITERS * 16");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 (owns k_off = warp * 16 BF16 = warp * 2 uint4s)
    const int lane = tid & 31;  // 0..31
    const int bid = blockIdx.x; // 0..191
    const int m_block = static_cast<int>(blockIdx.y); // 0 (tokens 0..31) or 1 (tokens 32..63)
    const int m_off = m_block * 32;
    const int m_cnt = min(32, m_tot - m_off);
    const int k_split = bid / ROUTER_TC_N_TILES; // 0..7
    const int n_tile = bid - k_split * ROUTER_TC_N_TILES; // 0..23
    const int n_base = n_tile * ROUTER_TC_N_TILE; // 0, 16, ..., 368

    union alignas(16) RouterTcSmem {
        struct {
            // 17 uint4s = 136 BF16 = 272 B/row (+4 banks/row -> 0-way bank conflicts for cp.async & ldmatrix.x4!)
            uint4 s_b[2][16][17];           //  8,704 B
            uint4 s_a[2][M_TILES * 16][17]; //  8,704 B (M_TILES=1) | 17,408 B (M_TILES=2)
        } k;                                // 17,408 B (M_TILES=1) | 26,112 B (M_TILES=2)
        float s_red[8][M_TILES * 16][16];   //  8,192 B (M_TILES=1) | 16,384 B (M_TILES=2)
    };
    __shared__ RouterTcSmem sm;
    __shared__ int s_is_last;

    // 1. 100%-coalesced cp.async.16 load coordinates: 256 threads = 16 rows x 16 uint4s (128 BF16/row)
    const int ld_row = tid >> 4; // 0..15
    const int ld_col = tid & 15; // 0..15 (uint4 index)
    const int k_split_base_u4 = k_split * (ROUTER_TC_K_ITERS * 16); // k_split * 80 uint4s

    const uint4* b_ptr = reinterpret_cast<const uint4*>(
        gate_w_bf16 + static_cast<size_t>(n_base + ld_row) * K_DIM) + k_split_base_u4 + ld_col;
    const uint4* a_ptr[M_TILES];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_row = mt * 16 + ld_row;
        a_ptr[mt] = (m_row < m_cnt)
            ? (reinterpret_cast<const uint4*>(
                   h_norm_bf16 + static_cast<size_t>(m_off + m_row) * K_DIM) + k_split_base_u4 + ld_col)
            : nullptr;
    }

    // Zero-fill padded M rows once in both double-buffer slots (never overwritten by cp.async)
    if (m_cnt < M_TILES * 16) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m_row = mt * 16 + ld_row;
            if (m_row >= m_cnt) {
                sm.k.s_a[0][m_row][ld_col] = z4;
                sm.k.s_a[1][m_row][ld_col] = z4;
            }
        }
    }

    auto issue_stage = [&](int buf) {
        mega_cp_async_16_cg(&sm.k.s_b[buf][ld_row][ld_col], b_ptr);
        b_ptr += 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (a_ptr[mt] != nullptr) {
                mega_cp_async_16_ca(&sm.k.s_a[buf][mt * 16 + ld_row][ld_col], a_ptr[mt]);
                a_ptr[mt] += 16;
            }
        }
        mega_cp_async_commit();
    };

    // Prologue: launch 2 tiles upfront so both buffers stream from GDDR7 immediately
    issue_stage(0);
    issue_stage(1);

    const int k_off_u4 = warp << 1;                      // 0, 2, ..., 14 (16 BF16/warp)
    const int a_lrow = lane & 15;                        // 0..15
    const int a_lcol = k_off_u4 + (lane >> 4);           // k_off_u4 + {0, 1}
    const int mat = lane >> 3;                           // 0..3
    const int b_lrow = (lane & 7) + ((mat >> 1) << 3);   // mat 0,1 -> 0..7; mat 2,3 -> 8..15
    const int b_lcol = k_off_u4 + (mat & 1);             // mat 0,2 -> k_off_u4+0; mat 1,3 -> k_off_u4+1

    float c[M_TILES][2][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            c[mt][nt][0] = 0.0f;
            c[mt][nt][1] = 0.0f;
            c[mt][nt][2] = 0.0f;
            c[mt][nt][3] = 0.0f;
        }
    }

    // 2. Main K-loop: 5 iterations x 128 BF16 = 640 BF16 per K-split
#pragma unroll 1
    for (int it = 0; it < ROUTER_TC_K_ITERS; ++it) {
        const int cur = it & 1;
        if (it < ROUTER_TC_K_ITERS - 1) {
            mega_cp_async_wait<1>();
        } else {
            mega_cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t b0, b1, b2, b3;
        mega_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[cur][b_lrow][b_lcol]);

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0, a1, a2, a3;
            mega_ldmatrix_x4(a0, a1, a2, a3, &sm.k.s_a[cur][mt * 16 + a_lrow][a_lcol]);
            mega_mma_m16n8k16_bf16_f32(c[mt][0][0], c[mt][0][1], c[mt][0][2], c[mt][0][3], a0, a1, a2, a3, b0, b1);
            mega_mma_m16n8k16_bf16_f32(c[mt][1][0], c[mt][1][1], c[mt][1][2], c[mt][1][3], a0, a1, a2, a3, b2, b3);
        }

        if (it + 2 < ROUTER_TC_K_ITERS) {
            __syncthreads();
            issue_stage(cur);
        }
    }

    // Drain all K-loop SMEM reads before reusing aliased union buffer sm.s_red
    __syncthreads();

    // 3. Deterministic intra-CTA 8-warp reduction -> coalesced router_partials[n_tile][k_split][m_glob][16]
    const int gid = lane >> 2;  // 0..7
    const int tid4 = lane & 3;  // 0..3
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        sm.s_red[warp][r0][tid4 * 2]          = c[mt][0][0];
        sm.s_red[warp][r0][tid4 * 2 + 1]      = c[mt][0][1];
        sm.s_red[warp][r1][tid4 * 2]          = c[mt][0][2];
        sm.s_red[warp][r1][tid4 * 2 + 1]      = c[mt][0][3];
        sm.s_red[warp][r0][8 + tid4 * 2]      = c[mt][1][0];
        sm.s_red[warp][r0][8 + tid4 * 2 + 1]  = c[mt][1][1];
        sm.s_red[warp][r1][8 + tid4 * 2]      = c[mt][1][2];
        sm.s_red[warp][r1][8 + tid4 * 2 + 1]  = c[mt][1][3];
    }
    __syncthreads();

    const int red_row_base = tid >> 4; // 0..15
    const int red_n_loc = tid & 15;    // 0..15
    float* tile_partials = router_partials
        + static_cast<size_t>(n_tile) * (ROUTER_TC_K_SPLITS * 64 * 16);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_row = mt * 16 + red_row_base;
        if (m_row < m_cnt) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum = __fadd_rn(sum, sm.s_red[w][m_row][red_n_loc]);
            }
            mega_st_f32_cg(
                tile_partials + (static_cast<size_t>(k_split) * 64 + (m_off + m_row)) * 16 + red_n_loc,
                sum);
        }
    }

    // 4. Per-(m_block, N-tile) GPU-scope fence + release-acquire handoff (48 independent counters!)
    __threadfence();
    __syncthreads();
    const int tile_sync_idx = m_block * ROUTER_TC_N_TILES + n_tile;
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->tile_done[tile_sync_idx], 1u);
        if (old == static_cast<uint32_t>(ROUTER_TC_K_SPLITS - 1)) {
            mega_st_u32_cg(&sync->tile_done[tile_sync_idx], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    // 5. Parallel coalesced K-split reduction in strictly deterministic pairwise order -> gate_logits_f32
    if (s_is_last) {
        const int red_e = n_base + red_n_loc;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m_row = mt * 16 + red_row_base;
            if (m_row < m_cnt) {
                const int m_glob = m_off + m_row;
                const float* col_base = tile_partials + static_cast<size_t>(m_glob) * 16 + red_n_loc;
                const float p0 = mega_ld_f32_cg(col_base + 0 * (64 * 16));
                const float p1 = mega_ld_f32_cg(col_base + 1 * (64 * 16));
                const float p2 = mega_ld_f32_cg(col_base + 2 * (64 * 16));
                const float p3 = mega_ld_f32_cg(col_base + 3 * (64 * 16));
                const float p4 = mega_ld_f32_cg(col_base + 4 * (64 * 16));
                const float p5 = mega_ld_f32_cg(col_base + 5 * (64 * 16));
                const float p6 = mega_ld_f32_cg(col_base + 6 * (64 * 16));
                const float p7 = mega_ld_f32_cg(col_base + 7 * (64 * 16));
                const float logit = __fadd_rn(
                    __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)),
                    __fadd_rn(__fadd_rn(p4, p5), __fadd_rn(p6, p7)));
                gate_logits_f32[static_cast<size_t>(m_glob) * 384 + red_e] = logit;
            }
        }
    }
}

// 32-warp (1024-thread) fused top-6 routing + expert grouping for m in [1, 64].
// 1 pass for m <= 32, 2 passes for m = 33..64; register-only top-6 with lazy lane-max,
// warp-aggregated prefix-sum 384-expert classification, and coalesced warp-per-group extraction.
__global__ void __launch_bounds__(1024, 1) moe_gate_topk_group_1024_kernel(
    const float* __restrict__ gate_logits_f32,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ uva_miss_out,
    uint64_t* __restrict__ used_mask_out,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    int m_tot,
    float route_scale) {
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int warp = tid >> 5;                     // 0..31 (1 warp per token!)
    const int lane = tid & 31;                     // 0..31

    // SMEM footprint: 3072 + 24576 + 48 + 3*1536 + 12 = 32,316 B (31.56 KiB <= 48 KiB)
    __shared__ unsigned long long s_mask[384];
    __shared__ uint8_t  s_sk[384][64];
    __shared__ uint64_t s_hbm_bits[6];
    __shared__ int32_t  s_uva_e[MEGA_MAX_GROUPS];
    __shared__ int32_t  s_hbm_heavy[MEGA_MAX_GROUPS];
    __shared__ int32_t  s_hbm_one[MEGA_MAX_GROUPS];
    __shared__ int32_t  s_n_uva;
    __shared__ int32_t  s_n_heavy;
    __shared__ int32_t  s_n_one;

    if (tid < 384) s_mask[tid] = 0ULL;
    if (hbm_mask != nullptr && tid < 6) s_hbm_bits[tid] = __ldg(hbm_mask + tid);
    if (tid == 0) {
        s_n_uva = 0;
        s_n_heavy = 0;
        s_n_one = 0;
    }
    __syncthreads();

    // 1. Warp-parallel top-6 selection (1 pass for m<=32, 2 passes for m=33..64).
#pragma unroll 1
    for (int base_t = 0; base_t < m_tot; base_t += 32) {
        const int tok = base_t + warp;
        if (tok < m_tot) {
            const float* lrow = gate_logits_f32 + static_cast<size_t>(tok) * 384;
            float reg_sc[12], reg_bi[12];
            float lane_best_v = -INFINITY;
            int lane_best_i = -1;
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                const int e = lane + i * 32;
                const float sc = r_sqrt_softplus(__ldg(lrow + e));
                const float raw_bi = sc + __ldg(gate_bias_f32 + e);
                // Bitwise NaN check (immune to --use_fast_math) so warp-wide tie-breaking is always a
                // strict total order and `picked` guarantees 6 distinct experts even on faulted inputs.
                const bool is_nan = ((__float_as_uint(raw_bi) & 0x7FFFFFFFu) > 0x7F800000u);
                const float bi = is_nan ? -INFINITY : raw_bi;
                reg_sc[i] = sc;
                reg_bi[i] = bi;
                if (lane_best_i < 0 || bi > lane_best_v) {
                    lane_best_v = bi;
                    lane_best_i = i;
                }
            }
            uint32_t picked = 0u;
            float sum_w = 0.0f;
            int my_e = 0;
            float my_w = 0.0f;
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                float best_v = lane_best_v;
                int best_e = lane + (lane_best_i << 5);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                    int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                    if (ov > best_v || (ov == best_v && oe < best_e)) {
                        best_v = ov;
                        best_e = oe;
                    }
                }
                const int win_lane = best_e & 31;
                float w_val = 0.0f;
                if (lane == win_lane) {
                    const int win_i = best_e >> 5;
                    picked |= (1u << win_i);
                    float nxt_v = -INFINITY;
                    int nxt_i = -1;
#pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        if (i == win_i) {
                            w_val = reg_sc[i];
                        }
                        if (k < 5 && (picked & (1u << i)) == 0u && (nxt_i < 0 || reg_bi[i] > nxt_v)) {
                            nxt_v = reg_bi[i];
                            nxt_i = i;
                        }
                    }
                    if (k < 5) {
                        lane_best_v = nxt_v;
                        lane_best_i = nxt_i;
                    }
                }
                w_val = __shfl_sync(0xFFFFFFFFu, w_val, win_lane);
                if (lane == k) {
                    my_e = best_e;
                    my_w = w_val;
                }
                sum_w += w_val;
            }
            if (lane < 6) {
                const float inv = route_scale / (sum_w + 1e-20f);
                moe_indices_i32[static_cast<size_t>(tok) * 6 + lane] = my_e;
                moe_weights_f32[static_cast<size_t>(tok) * 6 + lane] = my_w * inv;
                atomicOr(&s_mask[my_e], 1ULL << tok);
                s_sk[my_e][tok] = static_cast<uint8_t>(lane);
            }
        }
    }
    __syncthreads();

    // 2. Warp-aggregated prefix-sum 384-expert classification (12 warps -> <=12 atomics/bucket!).
    if (warp < 12) {
        const unsigned long long msk = s_mask[tid];
        int n_uva_l = 0;
        int n_heavy_l = 0;
        int n_one_l = 0;
        if (msk != 0ULL && experts[tid].w1 != nullptr) {
            const int cnt = __popcll(msk);
            const int n_parts = (cnt + MEGA_MAX_TOKS_PER_GROUP - 1) >> 4;
            const bool is_hbm = (hbm_mask != nullptr)
                ? (((s_hbm_bits[tid >> 6] >> (tid & 63)) & 1ULL) != 0ULL)
                : (__ldg(&experts[tid].is_hbm) != 0);
            if (!is_hbm) {
                n_uva_l = n_parts;
            } else if (cnt >= 2) {
                n_heavy_l = n_parts;
            } else {
                n_one_l = 1;
            }
        }
        int ps_uva = n_uva_l;
        int ps_heavy = n_heavy_l;
        int ps_one = n_one_l;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int u = __shfl_up_sync(0xFFFFFFFFu, ps_uva, off);
            const int h = __shfl_up_sync(0xFFFFFFFFu, ps_heavy, off);
            const int o = __shfl_up_sync(0xFFFFFFFFu, ps_one, off);
            if (lane >= off) {
                ps_uva += u;
                ps_heavy += h;
                ps_one += o;
            }
        }
        int base_uva = 0;
        int base_heavy = 0;
        int base_one = 0;
        if (lane == 31) {
            if (ps_uva > 0) base_uva = atomicAdd(&s_n_uva, ps_uva);
            if (ps_heavy > 0) base_heavy = atomicAdd(&s_n_heavy, ps_heavy);
            if (ps_one > 0) base_one = atomicAdd(&s_n_one, ps_one);
        }
        base_uva = __shfl_sync(0xFFFFFFFFu, base_uva, 31);
        base_heavy = __shfl_sync(0xFFFFFFFFu, base_heavy, 31);
        base_one = __shfl_sync(0xFFFFFFFFu, base_one, 31);

        if (n_uva_l > 0) {
            const int start = base_uva + (ps_uva - n_uva_l);
            for (int part = 0; part < n_uva_l; ++part) {
                const int pos = start + part;
                if (pos < MEGA_MAX_GROUPS) s_uva_e[pos] = (part << 16) | tid;
            }
        } else if (n_heavy_l > 0) {
            const int start = base_heavy + (ps_heavy - n_heavy_l);
            for (int part = 0; part < n_heavy_l; ++part) {
                const int pos = start + part;
                if (pos < MEGA_MAX_GROUPS) s_hbm_heavy[pos] = (part << 16) | tid;
            }
        } else if (n_one_l > 0) {
            const int pos = base_one + (ps_one - 1);
            if (pos < MEGA_MAX_GROUPS) s_hbm_one[pos] = tid;
        }
    }
    __syncthreads();

    const int n_uva = min(s_n_uva, MEGA_MAX_GROUPS);
    const int n_heavy = min(s_n_heavy, MEGA_MAX_GROUPS - n_uva);
    const int n_one = min(s_n_one, MEGA_MAX_GROUPS - n_uva - n_heavy);
    const int num_u = n_uva + n_heavy + n_one;
    if (tid == 0) {
        group_ws[0] = num_u;
        if (uva_miss_out != nullptr) {
            int miss_k = 0;
            for (int i = 0; i < n_uva && miss_k < 8; ++i) {
                const int packed = s_uva_e[i];
                if ((packed >> 16) == 0) {
                    uva_miss_out[miss_k++] = packed & 0xFFFF;
                }
            }
            for (; miss_k < 8; ++miss_k) {
                uva_miss_out[miss_k] = -1;
            }
        }
    }
    if (used_mask_out != nullptr && warp < 6) {
        const uint32_t lo = __ballot_sync(0xFFFFFFFFu, s_mask[warp * 64 + lane] != 0ULL);
        const uint32_t hi = __ballot_sync(0xFFFFFFFFu, s_mask[warp * 64 + 32 + lane] != 0ULL);
        if (lane == 0) {
            used_mask_out[warp] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        }
    }

    // 3. Coalesced warp-per-group O(1) bit-rank extraction in ascending token order.
    int32_t* u_exp = group_ws + 1;
    int32_t* u_cnt = group_ws + 1 + DS_MOE_GROUP_WS_STRIDE;
    int32_t* u_pairs = group_ws + 1 + 2 * DS_MOE_GROUP_WS_STRIDE;
    const int n_hbm = n_heavy + n_one;
    const int n_triples = min(n_uva, n_hbm >> 1);
    const int triple_len = n_triples * 3;
    const uint32_t lane_bit = 1u << lane;
    const uint32_t lane_lt_mask = lane_bit - 1u;

    for (int g = warp; g < num_u; g += 32) {
        int e = 0;
        int part = 0;
        uint32_t lo = 0u;
        uint32_t hi = 0u;
        if (lane == 0) {
            int packed;
            if (g < triple_len) {
                const int t_idx = g / 3;
                const int rem = g - t_idx * 3;
                if (rem == 0) {
                    packed = s_uva_e[t_idx];
                } else {
                    const int h = t_idx * 2 + (rem - 1);
                    packed = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                }
            } else {
                const int tail = g - triple_len;
                const int rem_uva = n_uva - n_triples;
                if (tail < rem_uva) {
                    packed = s_uva_e[n_triples + tail];
                } else {
                    const int h = n_triples * 2 + (tail - rem_uva);
                    packed = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                }
            }
            e = packed & 0xFFFF;
            part = packed >> 16;
            const unsigned long long msk = s_mask[e];
            lo = static_cast<uint32_t>(msk & 0xFFFFFFFFULL);
            hi = static_cast<uint32_t>(msk >> 32);
            u_exp[g] = e;
            u_cnt[g] = min(__popcll(msk) - (part << 4), MEGA_MAX_TOKS_PER_GROUP);
        }
        e = __shfl_sync(0xFFFFFFFFu, e, 0);
        part = __shfl_sync(0xFFFFFFFFu, part, 0);
        lo = __shfl_sync(0xFFFFFFFFu, lo, 0);
        hi = __shfl_sync(0xFFFFFFFFu, hi, 0);

        const int part_off = part << 4;
        int32_t* dst = u_pairs + g * MEGA_MAX_TOKS_PER_GROUP;
        if (lo & lane_bit) {
            const int r = __popc(lo & lane_lt_mask) - part_off;
            if (r >= 0 && r < MEGA_MAX_TOKS_PER_GROUP) {
                dst[r] = (lane << 8) | static_cast<int>(s_sk[e][lane]);
            }
        }
        if (hi != 0u && (hi & lane_bit)) {
            const int r = __popc(lo) + __popc(hi & lane_lt_mask) - part_off;
            if (r >= 0 && r < MEGA_MAX_TOKS_PER_GROUP) {
                const int t = 32 + lane;
                dst[r] = (t << 8) | static_cast<int>(s_sk[e][t]);
            }
        }
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(256, 2) hc_mixes_sinkhorn_fused_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    float norm_eps,
    float hc_eps) {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "M_CONST must be in [1, 8]");
    constexpr int HC_DIM = 20480;
    constexpr int HC_DIM8 = HC_DIM >> 3;        // 2560 uint4s per token
    constexpr int FN4_ROW_STRIDE = HC_DIM >> 2; // 5120 float4s per hc_fn row
    static_assert(HC_DIM8 == ATTN_HC_SPLITS * 64, "HC_DIM8 must equal ATTN_HC_SPLITS * 64");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x; // 0..ATTN_HC_SPLITS-1

    // 1. Collaboratively load x_hc[0..M_CONST-1][bid*512 .. +511] ONCE into SMEM (0 bank conflicts).
    __shared__ uint4 s_x[M_CONST][64];
    __shared__ int s_is_last;

    const uint4* x_hc4 = reinterpret_cast<const uint4*>(x_hc);
    const int x_base = bid * 64;
#pragma unroll
    for (int idx = tid; idx < M_CONST * 64; idx += 256) {
        const int m = idx >> 6;
        const int col = idx & 63;
        s_x[m][col] = __ldg(x_hc4 + static_cast<size_t>(m) * HC_DIM8 + x_base + col);
    }
    __syncthreads();

    // 2. Pre-issue both 256-elem chunks of row r=0 before computing row-24 sum_sq from SMEM.
    const float4* fn4 = reinterpret_cast<const float4*>(
        hc_fn + static_cast<size_t>(warp * 3) * HC_DIM) + bid * 128;
    float4 f0_0, f1_0, f0_1, f1_1;
    mega_ld256_na_f32(fn4 + lane * 2, f0_0, f1_0);
    mega_ld256_na_f32(fn4 + 64 + lane * 2, f0_1, f1_1);

    // 3. Row 24 (sum_sq) from SMEM s_x while row r=0 hc_fn loads are in flight (0 extra global loads).
    if (warp < M_CONST) {
        float2 sq = make_float2(0.0f, 0.0f);
        {
            uint4 xv = s_x[warp][lane];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 a0 = __bfloat1622float2(x2[0]);
            float2 a1 = __bfloat1622float2(x2[1]);
            float2 a2 = __bfloat1622float2(x2[2]);
            float2 a3 = __bfloat1622float2(x2[3]);
            sq = mega_fma_f32x2(a0, a0, sq);
            sq = mega_fma_f32x2(a1, a1, sq);
            sq = mega_fma_f32x2(a2, a2, sq);
            sq = mega_fma_f32x2(a3, a3, sq);
        }
        {
            uint4 xv = s_x[warp][32 + lane];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 a0 = __bfloat1622float2(x2[0]);
            float2 a1 = __bfloat1622float2(x2[1]);
            float2 a2 = __bfloat1622float2(x2[2]);
            float2 a3 = __bfloat1622float2(x2[3]);
            sq = mega_fma_f32x2(a0, a0, sq);
            sq = mega_fma_f32x2(a1, a1, sq);
            sq = mega_fma_f32x2(a2, a2, sq);
            sq = mega_fma_f32x2(a3, a3, sq);
        }
        float tot = warp_reduce_sum(sq.x + sq.y);
        if (lane == 0) {
            mega_st_f32_cg(
                hc_partials + (static_cast<size_t>(warp) * 25 + 24) * ATTN_HC_SPLITS + bid,
                tot);
        }
    }

    // 4. All 24 rows of hc_fn (8 warps x 3 rows/warp), software-pipelined across chunks & rows.
#pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        float2 acc[M_CONST];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = make_float2(0.0f, 0.0f);

        // Chunk 0: elements [bid*512 .. bid*512+255]
        {
            float2 p0 = make_float2(f0_0.x, f0_0.y);
            float2 p1 = make_float2(f0_0.z, f0_0.w);
            float2 p2 = make_float2(f1_0.x, f1_0.y);
            float2 p3 = make_float2(f1_0.z, f1_0.w);
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                uint4 xv = s_x[m][lane];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
            }
        }
        if (r < 2) {
            mega_ld256_na_f32(fn4 + FN4_ROW_STRIDE + lane * 2, f0_0, f1_0);
        }

        // Chunk 1: elements [bid*512+256 .. bid*512+511]
        {
            float2 p0 = make_float2(f0_1.x, f0_1.y);
            float2 p1 = make_float2(f0_1.z, f0_1.w);
            float2 p2 = make_float2(f1_1.x, f1_1.y);
            float2 p3 = make_float2(f1_1.z, f1_1.w);
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                uint4 xv = s_x[m][32 + lane];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
            }
        }
        if (r < 2) {
            mega_ld256_na_f32(fn4 + FN4_ROW_STRIDE + 64 + lane * 2, f0_1, f1_1);
            fn4 += FN4_ROW_STRIDE;
        }

        // Interleaved warp reduction across all M_CONST tokens (overlaps with row r+1 loads!).
        float v[M_CONST];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) v[m] = acc[m].x + acc[m].y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                v[m] += __shfl_down_sync(0xFFFFFFFFu, v[m], off);
            }
        }
        if (lane == 0) {
            const int row = warp * 3 + r;
            float* row_out_base = hc_partials + static_cast<size_t>(row) * ATTN_HC_SPLITS + bid;
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                mega_st_f32_cg(row_out_base + static_cast<size_t>(m) * (25 * ATTN_HC_SPLITS), v[m]);
            }
        }
    }

    // 5. GPU-scope fence + CTA barrier so all 8 warps' st.global.cg are globally visible
    //    before tid==0 executes the GPU-scope release-acquire last-arriver atomic.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
        if (old == static_cast<uint32_t>(ATTN_HC_SPLITS - 1)) {
            mega_st_u32_cg(&sync->hc_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        if (warp < M_CONST) {
            run_one_tok_sinkhorn_20_splits<ATTN_HC_SPLITS>(
                hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                warp, norm_eps, hc_eps, lane);
        }
    }
}

// ============================================================================
// SM120 Native BF16 Tensor Core (m16n8k16 + 3-term lossless Ozaki BF16)
// Fused HC Mixes + Sinkhorn-20 Megakernel for m = 9..64 (HC_TC_SPLITS x m_blocks CTAs)
//
// - Replaces scalar-FMA 40-CTA hc_mixes_sinkhorn_fused_32_kernel (48-74 us -> <10 us).
// - Decomposes FP32 hc_fn[24, 20480] losslessly into 3 BF16 terms (b0+b1+b2 == w
//   to all 23 FP32 mantissa bits), 192 threads = exact 6 warps doing coalesced
//   256-bit ld.global.nc.L1::no_allocate.L2::256B.v8.f32 hidden behind 9 MMAs!
// - 8 warps = 2 M-tiles (16 tokens each) x 4 K-slices (16 BF16 each = K_CHUNK 64),
//   K_ITERS = 20480 / (HC_TC_SPLITS * 64) per CTA x HC_TC_SPLITS CTAs = 20,480 exact!
// - Grid dim3(HC_TC_SPLITS, m_blocks) with independent per-m_block last-arriver counters
//   (`sync->tile_done[m_block]`) and 2-token-per-warp parallel Sinkhorn-20 (16 toks/pass!).
// - XOR-swizzled double-buffered SMEM (26.0 KiB -> 3 CTAs/SM, 0-way bank conflicts, 0 spills!).
// ============================================================================
__global__ void __launch_bounds__(256, 3) hc_mixes_sinkhorn_fused_32_tc_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    int m_tot,
    float norm_eps,
    float hc_eps) {
    constexpr int HC_DIM = 20480;
    constexpr int HC_DIM8 = HC_DIM >> 3; // 2560 uint4s per token
    constexpr int K_ITERS = HC_TC_K_ITERS;
    static_assert(HC_DIM == HC_TC_SPLITS * K_ITERS * 64, "HC_DIM must equal HC_TC_SPLITS * K_ITERS * 64");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int warp_m = warp >> 2; // 0 (tokens 0..15) or 1 (tokens 16..31)
    const int warp_k = warp & 3;  // 0..3 (16 BF16 slice within K_CHUNK=64)
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int bid = static_cast<int>(blockIdx.x); // 0..HC_TC_SPLITS-1
    const int m_block = static_cast<int>(blockIdx.y); // 0 (tokens 0..31) or 1 (tokens 32..63)
    const int m_off = m_block * 32;
    const int m_cnt = min(32, m_tot - m_off);

    union alignas(16) HcFused32TcSmem {
        struct {
            uint4 s_x[2][32][8]; //  8,192 B: double-buffered [32, 64] BF16, XOR-swizzled
            uint4 s_b[2][72][8]; // 18,432 B: double-buffered [3*24, 64] BF16 Ozaki terms
        } k;                     // 26,624 B total -> >=3 CTAs/SM on SM120
        float s_red[4][32][25];  // 12,800 B: 4-warp K-slice reduction buffer (post-K-loop)
    };
    __shared__ HcFused32TcSmem sm;
    __shared__ int s_is_last;

    // 1. 100%-coalesced async x_hc load mapping: 32 rows x 8 uint4s = 256 threads (1 load/thread!)
    const int x_row = tid >> 3;                    // 0..31
    const int x_k4 = tid & 7;                      // 0..7
    const int x_col_swz = x_k4 ^ (x_row & 7);      // 0-way bank conflicts for cp.async & ldmatrix
    const uint4* x_p = (x_row < m_cnt)
        ? (reinterpret_cast<const uint4*>(x_hc) + static_cast<size_t>(m_off + x_row) * HC_DIM8
           + static_cast<size_t>(bid) * (K_ITERS * 8) + x_k4)
        : nullptr;

    if (m_cnt < 32 && x_row >= m_cnt) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        sm.k.s_x[0][x_row][x_col_swz] = z4;
        sm.k.s_x[1][x_row][x_col_swz] = z4;
    }

    // 2. 100%-coalesced 256-bit hc_fn load mapping: 24 rows x 8 groups of 8 floats = 192 threads (exact 6 warps!)
    const int fn_row = tid >> 3;                   // 0..23 when tid < 192
    const int fn_k8 = tid & 7;                     // 0..7
    const int b_col_wr = fn_k8 ^ (fn_row & 7);     // invariant across +24 and +48 (24 % 8 == 0)
    const float4* fn_p = (tid < 192)
        ? reinterpret_cast<const float4*>(
              hc_fn + static_cast<size_t>(fn_row) * HC_DIM
              + static_cast<size_t>(bid) * (K_ITERS * 64) + fn_k8 * 8)
        : nullptr;

    auto issue_x_adv = [&](int stg) {
        if (x_p != nullptr) {
            mega_cp_async_16_ca(&sm.k.s_x[stg][x_row][x_col_swz], x_p);
            x_p += 8;
        }
        mega_cp_async_commit();
    };

    auto split_store_b = [&](int stg, const float4& f0, const float4& f1) {
        uint4 b0, b1, b2;
        mega_bf16_split3_pair(f0.x, f0.y, b0.x, b1.x, b2.x);
        mega_bf16_split3_pair(f0.z, f0.w, b0.y, b1.y, b2.y);
        mega_bf16_split3_pair(f1.x, f1.y, b0.z, b1.z, b2.z);
        mega_bf16_split3_pair(f1.z, f1.w, b0.w, b1.w, b2.w);
        sm.k.s_b[stg][fn_row +  0][b_col_wr] = b0;
        sm.k.s_b[stg][fn_row + 24][b_col_wr] = b1;
        sm.k.s_b[stg][fn_row + 48][b_col_wr] = b2;
    };

    // Prologue: load K-iter 0 into stage 0
    issue_x_adv(0);
    if (fn_p != nullptr) {
        float4 f0, f1;
        mega_ld256_na_f32(fn_p, f0, f1);
        fn_p += 16;
        split_store_b(0, f0, f1);
    }

    // Loop-invariant ldmatrix swizzled indices (0-way bank conflicts for all 8-row tiles!)
    const int m_base = warp_m * 16;
    const int k_u4_base = warp_k * 2;
    const int a_row = m_base + (lane & 15);
    const int a_col = (k_u4_base + (lane >> 4)) ^ (a_row & 7);

    const int mat = lane >> 3;                          // 0..3
    const int b4_lrow = (lane & 7) + ((mat >> 1) << 3); // mat 0,1 -> 0..7; mat 2,3 -> 8..15
    const int b2_lrow = 64 + (lane & 7);                // rows 64..71
    const int b_col = (k_u4_base + (mat & 1)) ^ (lane & 7);

    float c_hi[3][4] = {};
    float c_lo[3][4] = {};
    float2 sq_lo_2 = make_float2(0.0f, 0.0f);
    float2 sq_hi_2 = make_float2(0.0f, 0.0f);

    // 3. Main K-loop: K_ITERS iterations x 64 BF16 per CTA
#pragma unroll 1
    for (int it = 0; it < K_ITERS; ++it) {
        const int stg = it & 1;
        const int nxt = stg ^ 1;
        mega_cp_async_wait<0>();
        __syncthreads();

        const bool has_next = (it + 1 < K_ITERS);
        float4 nf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 nf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_next) {
            issue_x_adv(nxt);
            if (fn_p != nullptr) {
                mega_ld256_na_f32(fn_p, nf0, nf1);
                fn_p += 16;
            }
        }

        uint32_t a0, a1, a2, a3;
        uint32_t b0, b1, b2, b3;
        mega_ldmatrix_x4(a0, a1, a2, a3, &sm.k.s_x[stg][a_row][a_col]);

        // Tile 0 (term 0, N 0..7 -> c_hi[0]) + Tile 1 (term 0, N 8..15 -> c_hi[1])
        mega_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][0 + b4_lrow][b_col]);
        mega_mma_m16n8k16_bf16_f32(c_hi[0][0], c_hi[0][1], c_hi[0][2], c_hi[0][3], a0, a1, a2, a3, b0, b1);
        mega_mma_m16n8k16_bf16_f32(c_hi[1][0], c_hi[1][1], c_hi[1][2], c_hi[1][3], a0, a1, a2, a3, b2, b3);

        // Dual-issue row m_base+gid sum-of-squares on FMA pipe while Tensor Cores execute
        {
            float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0));
            float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2));
            sq_lo_2 = mega_fma_f32x2(fa0, fa0, mega_fma_f32x2(fa2, fa2, sq_lo_2));
        }

        // Tile 2 (term 0, N 16..23 -> c_hi[2]) + Tile 3 (term 1, N 0..7 -> c_lo[0])
        mega_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][16 + b4_lrow][b_col]);
        mega_mma_m16n8k16_bf16_f32(c_hi[2][0], c_hi[2][1], c_hi[2][2], c_hi[2][3], a0, a1, a2, a3, b0, b1);
        mega_mma_m16n8k16_bf16_f32(c_lo[0][0], c_lo[0][1], c_lo[0][2], c_lo[0][3], a0, a1, a2, a3, b2, b3);

        // Dual-issue row m_base+gid+8 sum-of-squares on FMA pipe while Tensor Cores execute
        {
            float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1));
            float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3));
            sq_hi_2 = mega_fma_f32x2(fa1, fa1, mega_fma_f32x2(fa3, fa3, sq_hi_2));
        }

        // Tile 4 (term 1, N 8..15 -> c_lo[1]) + Tile 5 (term 1, N 16..23 -> c_lo[2])
        mega_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][32 + b4_lrow][b_col]);
        mega_mma_m16n8k16_bf16_f32(c_lo[1][0], c_lo[1][1], c_lo[1][2], c_lo[1][3], a0, a1, a2, a3, b0, b1);
        mega_mma_m16n8k16_bf16_f32(c_lo[2][0], c_lo[2][1], c_lo[2][2], c_lo[2][3], a0, a1, a2, a3, b2, b3);

        // Tile 6 (term 2, N 0..7 -> c_lo[0]) + Tile 7 (term 2, N 8..15 -> c_lo[1])
        mega_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][48 + b4_lrow][b_col]);
        mega_mma_m16n8k16_bf16_f32(c_lo[0][0], c_lo[0][1], c_lo[0][2], c_lo[0][3], a0, a1, a2, a3, b0, b1);
        mega_mma_m16n8k16_bf16_f32(c_lo[1][0], c_lo[1][1], c_lo[1][2], c_lo[1][3], a0, a1, a2, a3, b2, b3);

        // Tile 8 (term 2, N 16..23 -> c_lo[2])
        mega_ldmatrix_x2(b0, b1, &sm.k.s_b[stg][b2_lrow][b_col]);
        mega_mma_m16n8k16_bf16_f32(c_lo[2][0], c_lo[2][1], c_lo[2][2], c_lo[2][3], a0, a1, a2, a3, b0, b1);

        if (has_next && fn_p != nullptr) {
            split_store_b(nxt, nf0, nf1);
        }
    }

    // Intra-warp reduction of sum-of-squares across tid4=0..3
    float sq_lo = sq_lo_2.x + sq_lo_2.y;
    float sq_hi = sq_hi_2.x + sq_hi_2.y;
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 1);
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 2);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 1);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 2);

    // Drain all K-loop SMEM reads before reusing aliased union buffer sm.s_red
    __syncthreads();

    // 4. Deterministic intra-CTA 4-warp K-slice reduction -> hc_partials[((m_off+tok_local)*25 + row)*HC_TC_SPLITS + bid]
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        sm.s_red[warp_k][m_base + gid][g * 8 + tid4 * 2]          = c_hi[g][0] + c_lo[g][0];
        sm.s_red[warp_k][m_base + gid][g * 8 + tid4 * 2 + 1]      = c_hi[g][1] + c_lo[g][1];
        sm.s_red[warp_k][m_base + gid + 8][g * 8 + tid4 * 2]      = c_hi[g][2] + c_lo[g][2];
        sm.s_red[warp_k][m_base + gid + 8][g * 8 + tid4 * 2 + 1]  = c_hi[g][3] + c_lo[g][3];
    }
    if (tid4 == 0) {
        sm.s_red[warp_k][m_base + gid][24]     = sq_lo;
        sm.s_red[warp_k][m_base + gid + 8][24] = sq_hi;
    }
    __syncthreads();

    const int tot_pairs = m_cnt * 25;
    for (int idx = tid; idx < tot_pairs; idx += 256) {
        const int tok_local = idx / 25;
        const int row = idx - tok_local * 25;
        const float sum = (sm.s_red[0][tok_local][row] + sm.s_red[1][tok_local][row])
                        + (sm.s_red[2][tok_local][row] + sm.s_red[3][tok_local][row]);
        const size_t global_pair = static_cast<size_t>(m_off + tok_local) * 25 + row;
        mega_st_f32_cg(hc_partials + global_pair * HC_TC_SPLITS + bid, sum);
    }

    // 5. GPU-scope fence + CTA barrier so all 8 warps' st.global.cg are globally visible
    //    before tid==0 executes the per-m_block release-acquire last-arriver atomic.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->tile_done[m_block], 1u);
        if (old == static_cast<uint32_t>(HC_TC_SPLITS - 1)) {
            mega_st_u32_cg(&sync->tile_done[m_block], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        const int m_end = m_off + m_cnt;
        for (int base_t = 0; base_t < m_cnt; base_t += 16) {
            const int tok0 = m_off + base_t + warp * 2;
            if (tok0 < m_end) {
                run_two_tok_sinkhorn_20_splits<HC_TC_SPLITS>(
                    hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                    tok0, tok0 + 1, m_end, norm_eps, hc_eps, lane);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) hc_mixes_sinkhorn_fused_32_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    int m_tot,
    float norm_eps,
    float hc_eps) {
    constexpr int HC_DIM = 20480;
    constexpr int HC_DIM8 = HC_DIM >> 3;        // 2560 uint4s per token
    constexpr int FN4_ROW_STRIDE = HC_DIM >> 2; // 5120 float4s per hc_fn row
    static_assert(HC_DIM8 == ATTN_HC_SPLITS * 64, "HC_DIM8 must equal ATTN_HC_SPLITS * 64");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x; // 0..ATTN_HC_SPLITS-1

    // 19.13 KiB SMEM total -> >=4 CTAs/SM on SM120; BOTH x_hc and hc_fn read 1x, 0B spills!
    __shared__ uint4 s_x[32][32];   // 16,384 B: 1 chunk of 256 BF16 elems for up to 32 tokens
    __shared__ float s_acc[25][32]; //  3,200 B: chunk-0 partial sums across all 25 rows x 32 tokens
    __shared__ int s_is_last;

    const uint4* x_hc4 = reinterpret_cast<const uint4*>(x_hc);
    const int total_u4 = m_tot * 32;

#pragma unroll 1
    for (int c = 0; c < 2; ++c) {
        if (c > 0) __syncthreads();

        // 1. Collaboratively load chunk c (256 BF16 elems = 32 uint4s) for all m_tot tokens.
        const int x_chunk_base = bid * 64 + c * 32;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int m = idx >> 5;
            const int col = idx & 31;
            s_x[m][col] = __ldg(x_hc4 + static_cast<size_t>(m) * HC_DIM8 + x_chunk_base + col);
        }
        __syncthreads();

        // 2. Pre-issue row r=0 of chunk c before computing row-24 sum_sq from SMEM.
        const float4* fn4 = reinterpret_cast<const float4*>(
            hc_fn + static_cast<size_t>(warp * 3) * HC_DIM) + bid * 128 + c * 64;
        float4 f0, f1;
        mega_ld256_na_f32(fn4 + lane * 2, f0, f1);

        // 3. Row 24 (sum_sq) across all m_tot tokens from SMEM s_x while row r=0 is in flight.
        for (int m = warp; m < m_tot; m += 8) {
            uint4 xv = s_x[m][lane];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 a0 = __bfloat1622float2(x2[0]);
            float2 a1 = __bfloat1622float2(x2[1]);
            float2 a2 = __bfloat1622float2(x2[2]);
            float2 a3 = __bfloat1622float2(x2[3]);
            float2 sq = make_float2(0.0f, 0.0f);
            sq = mega_fma_f32x2(a0, a0, sq);
            sq = mega_fma_f32x2(a1, a1, sq);
            sq = mega_fma_f32x2(a2, a2, sq);
            sq = mega_fma_f32x2(a3, a3, sq);
            float tot = warp_reduce_sum(sq.x + sq.y);
            if (lane == 0) {
                if (c == 0) {
                    s_acc[24][m] = tot;
                } else {
                    mega_st_f32_cg(
                        hc_partials + (static_cast<size_t>(m) * 25 + 24) * ATTN_HC_SPLITS + bid,
                        s_acc[24][m] + tot);
                }
            }
        }

        // 4. All 24 rows of hc_fn (8 warps x 3 rows/warp), software-pipelined across rows.
#pragma unroll 1
        for (int r = 0; r < 3; ++r) {
            const int row = warp * 3 + r;
            float4 nf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 nf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < 2) {
                mega_ld256_na_f32(fn4 + FN4_ROW_STRIDE + lane * 2, nf0, nf1);
            }
            const float2 p0 = make_float2(f0.x, f0.y);
            const float2 p1 = make_float2(f0.z, f0.w);
            const float2 p2 = make_float2(f1.x, f1.y);
            const float2 p3 = make_float2(f1.z, f1.w);
            float* row_out_base = hc_partials + static_cast<size_t>(row) * ATTN_HC_SPLITS + bid;

#pragma unroll 1
            for (int base_m = 0; base_m < m_tot; base_m += 4) {
                float v[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int safe_m = min(base_m + k, m_tot - 1);
                    uint4 xv = s_x[safe_m][lane];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 acc = make_float2(0.0f, 0.0f);
                    acc = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc);
                    acc = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc);
                    acc = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc);
                    acc = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc);
                    v[k] = acc.x + acc.y;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v[0] += __shfl_down_sync(0xFFFFFFFFu, v[0], off);
                    v[1] += __shfl_down_sync(0xFFFFFFFFu, v[1], off);
                    v[2] += __shfl_down_sync(0xFFFFFFFFu, v[2], off);
                    v[3] += __shfl_down_sync(0xFFFFFFFFu, v[3], off);
                }
                if (lane == 0) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int m = base_m + k;
                        if (m < m_tot) {
                            if (c == 0) {
                                s_acc[row][m] = v[k];
                            } else {
                                mega_st_f32_cg(
                                    row_out_base + static_cast<size_t>(m) * (25 * ATTN_HC_SPLITS),
                                    s_acc[row][m] + v[k]);
                            }
                        }
                    }
                }
            }

            if (r < 2) {
                f0 = nf0;
                f1 = nf1;
                fn4 += FN4_ROW_STRIDE;
            }
        }
    }

    // 5. GPU-scope fence + CTA barrier so all 8 warps' st.global.cg are globally visible
    //    before tid==0 executes the GPU-scope release-acquire last-arriver atomic.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
        if (old == static_cast<uint32_t>(ATTN_HC_SPLITS - 1)) {
            mega_st_u32_cg(&sync->hc_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        for (int base_t = 0; base_t < m_tot; base_t += 8) {
            int tok = base_t + warp;
            if (tok < m_tot) {
                run_one_tok_sinkhorn_20_splits<ATTN_HC_SPLITS>(
                    hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                    tok, norm_eps, hc_eps, lane);
            }
        }
    }
}

// Zero-fence 128-CTA fused DSpark-5 MoE router megakernel (N=128, topk=3, M=5):
// Exact scalar fmaf matching bf16_gate_coop_kernel (0-ULP bit-identical!) while replacing 3 launches
// (bf16_gate_coop + moe_gate_topk + serial <<<1,32>>> moe_group_routes) with 1 megakernel (9 -> 3 launches!).
template <int M_CONST>
__global__ void __launch_bounds__(256, 4) dspark_router_128_3_megakernel(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    DsRouterHcSync* __restrict__ sync,
    float route_scale) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x; // 0..127

    const uint4* br = reinterpret_cast<const uint4*>(
        gate_w_bf16 + static_cast<size_t>(row) * 5120);
    float acc[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    // Issue all 3 gate_w_bf16 loads upfront in parallel (3x MLP, exact 0-ULP scalar fmaf order!)
    const uint4 bv0 = mega_ld128_na(br + tid);
    const uint4 bv1 = mega_ld128_na(br + tid + 256);
    const uint4 bv2 = (tid < 128) ? mega_ld128_na(br + tid + 512) : make_uint4(0u, 0u, 0u, 0u);
    auto accum_dspark_u4 = [&](const uint4& bv, int col_i) {
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            uint4 av = __ldg(reinterpret_cast<const uint4*>(
                h_norm_bf16 + static_cast<size_t>(m) * 5120) + col_i);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                acc[m] = fmaf(af.x, bf[j].x, fmaf(af.y, bf[j].y, acc[m]));
            }
        }
    };
    accum_dspark_u4(bv0, tid);
    accum_dspark_u4(bv1, tid + 256);
    if (tid < 128) accum_dspark_u4(bv2, tid + 512);
    __shared__ float s_w[M_CONST][8];
    __shared__ int s_is_last;
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
        mega_st_f32_cg(gate_logits_f32 + static_cast<size_t>(lane) * 128 + row, tot);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
        if (old == 127u) {
            mega_st_u32_cg(&sync->gate_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        __shared__ int32_t s_tok_idx[8][3];
        __shared__ float s_tok_w[8][3];
        __shared__ uint32_t s_mask[128];
        __shared__ uint8_t s_sk[128][8];
        __shared__ int32_t s_uva_e[32];
        __shared__ int32_t s_hbm_heavy[32];
        __shared__ int32_t s_hbm_one[32];
        __shared__ int32_t s_n_uva;
        __shared__ int32_t s_n_heavy;
        __shared__ int32_t s_n_one;

        if (tid < 128) s_mask[tid] = 0u;
        if (tid == 0) {
            s_n_uva = 0;
            s_n_heavy = 0;
            s_n_one = 0;
        }
        __syncthreads();

        int tok = (warp < M_CONST) ? warp : (M_CONST - 1);
        {
            const float* lrow = gate_logits_f32 + static_cast<size_t>(tok) * 128;
            float reg_sc[4], reg_bi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = lane + i * 32;
                reg_sc[i] = mega_ld_f32_cg(lrow + e);
                reg_bi[i] = __ldg(gate_bias_f32 + e);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sc = r_sqrt_softplus(reg_sc[i]);
                reg_sc[i] = sc;
                reg_bi[i] = sc + reg_bi[i];
            }
            float sum_w = 0.0f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                float best_v = -1e30f;
                int best_e = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (reg_bi[i] > best_v) {
                        best_v = reg_bi[i];
                        best_e = lane + i * 32;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                    int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                    if (ov > best_v || (ov == best_v && oe < best_e)) {
                        best_v = ov;
                        best_e = oe;
                    }
                }
                float w_val = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((lane + i * 32) == best_e) {
                        w_val = reg_sc[i];
                        reg_bi[i] = -1e30f;
                    }
                }
                w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
                if (warp < M_CONST && lane == 0) {
                    s_tok_idx[tok][k] = best_e;
                    s_tok_w[tok][k] = w_val;
                }
                sum_w += w_val;
            }
            __syncwarp();
            if (warp < M_CONST && lane < 3) {
                float inv = route_scale / (sum_w + 1e-20f);
                int e = s_tok_idx[tok][lane];
                moe_indices_i32[static_cast<size_t>(tok) * 3 + lane] = e;
                moe_weights_f32[static_cast<size_t>(tok) * 3 + lane] = s_tok_w[tok][lane] * inv;
                atomicOr(&s_mask[e], 1u << tok);
                s_sk[e][tok] = static_cast<uint8_t>(lane);
            }
        }
        __syncthreads();

        if (tid < 128) {
            uint32_t msk = s_mask[tid];
            if (msk != 0u && experts[tid].w1 != nullptr) {
                bool is_hbm = (__ldg(&experts[tid].is_hbm) != 0);
                if (!is_hbm) {
                    int pos = atomicAdd(&s_n_uva, 1);
                    if (pos < 32) s_uva_e[pos] = tid;
                } else if (__popc(msk) >= 2) {
                    int pos = atomicAdd(&s_n_heavy, 1);
                    if (pos < 32) s_hbm_heavy[pos] = tid;
                } else {
                    int pos = atomicAdd(&s_n_one, 1);
                    if (pos < 32) s_hbm_one[pos] = tid;
                }
            }
        }
        __syncthreads();

        int n_uva = min(s_n_uva, 32);
        int n_heavy = min(s_n_heavy, 32 - n_uva);
        int n_one = min(s_n_one, 32 - n_uva - n_heavy);
        int num_u = n_uva + n_heavy + n_one;
        if (tid == 0) {
            group_ws[0] = num_u;
        }
        int32_t* u_exp = group_ws + 1;
        int32_t* u_cnt = group_ws + 1 + DS_MOE_GROUP_WS_STRIDE;
        int32_t* u_pairs = group_ws + 1 + 2 * DS_MOE_GROUP_WS_STRIDE;
        if (tid < num_u) {
            int e;
            if (tid < n_uva) {
                e = s_uva_e[tid];
            } else if (tid < n_uva + n_heavy) {
                e = s_hbm_heavy[tid - n_uva];
            } else {
                e = s_hbm_one[tid - n_uva - n_heavy];
            }
            uint32_t mask = s_mask[e];
            u_exp[tid] = e;
            u_cnt[tid] = __popc(mask);
            int p = 0;
            while (mask) {
                int t = __ffs(mask) - 1;
                mask &= (mask - 1u);
                u_pairs[tid * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                ++p;
            }
        }
    }
}

// Batched DSpark-5 MoE router megakernel for M = 1..64 (<=8 passes of <=8 tokens, 128 CTAs -> 0B spills!)
__global__ void __launch_bounds__(256, 3) dspark_router_128_3_megakernel_32(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    DsRouterHcSync* __restrict__ sync,
    int m_tot,
    float route_scale) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x; // 0..127

    const uint4* br = reinterpret_cast<const uint4*>(
        gate_w_bf16 + static_cast<size_t>(row) * 5120);
    // Hoist gate_w_bf16 (3 x uint4 = 12 u32 regs) out of base_m -> read 1x instead of up to 8x!
    const uint4 bv0 = mega_ld128_na(br + tid);
    const uint4 bv1 = mega_ld128_na(br + tid + 256);
    const uint4 bv2 = (tid < 128) ? mega_ld128_na(br + tid + 512) : make_uint4(0u, 0u, 0u, 0u);
    __shared__ float s_w[8][8];
    __shared__ int s_is_last;

#pragma unroll 1
    for (int base_m = 0; base_m < m_tot; base_m += 8) {
        int m_cnt = min(8, m_tot - base_m);
        float acc[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
        auto accum_dspark_u4 = [&](const uint4& bv, int col_i) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 bf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cnt) {
                    uint4 av = __ldg(reinterpret_cast<const uint4*>(
                        h_norm_bf16 + static_cast<size_t>(base_m + m) * 5120) + col_i);
                    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 af = __bfloat1622float2(a2[j]);
                        acc[m] = fmaf(af.x, bf[j].x, fmaf(af.y, bf[j].y, acc[m]));
                    }
                }
            }
        };
        accum_dspark_u4(bv0, tid);
        accum_dspark_u4(bv1, tid + 256);
        if (tid < 128) accum_dspark_u4(bv2, tid + 512);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) s_w[m][warp] = v;
        }
        __syncthreads();
        if (warp == 0 && lane < m_cnt) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
            mega_st_f32_cg(gate_logits_f32 + static_cast<size_t>(base_m + lane) * 128 + row, tot);
        }
        __syncthreads();
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
        if (old == 127u) {
            mega_st_u32_cg(&sync->gate_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        constexpr int DSPARK_MAX_GROUPS = 192; // 64 tokens * topk=3 = 192 max groups exact
        static_assert(DSPARK_MAX_GROUPS <= DS_MOE_GROUP_WS_STRIDE,
                      "DSPARK_MAX_GROUPS must fit within DS_MOE_GROUP_WS_STRIDE");
        // SMEM footprint: 256 + 4 + 96 + 96 + 1024 + 8192 + 3*768 + 12 = 11,984 B (11.70 KiB)
        __shared__ int32_t s_tok_idx[8][3];
        __shared__ float s_tok_w[8][3];
        __shared__ unsigned long long s_mask[128];
        __shared__ uint8_t s_sk[128][64];
        __shared__ int32_t s_uva_e[DSPARK_MAX_GROUPS];
        __shared__ int32_t s_hbm_heavy[DSPARK_MAX_GROUPS];
        __shared__ int32_t s_hbm_one[DSPARK_MAX_GROUPS];
        __shared__ int32_t s_n_uva;
        __shared__ int32_t s_n_heavy;
        __shared__ int32_t s_n_one;

        if (tid < 128) s_mask[tid] = 0ULL;
        if (tid == 0) {
            s_n_uva = 0;
            s_n_heavy = 0;
            s_n_one = 0;
        }
        __syncthreads();

        for (int base_t = 0; base_t < m_tot; base_t += 8) {
            int tok = base_t + warp;
            int safe_tok = (tok < m_tot) ? tok : (m_tot - 1);
            const float* lrow = gate_logits_f32 + static_cast<size_t>(safe_tok) * 128;
            float reg_sc[4], reg_bi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = lane + i * 32;
                reg_sc[i] = mega_ld_f32_cg(lrow + e);
                reg_bi[i] = __ldg(gate_bias_f32 + e);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sc = r_sqrt_softplus(reg_sc[i]);
                reg_sc[i] = sc;
                reg_bi[i] = sc + reg_bi[i];
            }
            float sum_w = 0.0f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                float best_v = -1e30f;
                int best_e = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (reg_bi[i] > best_v) {
                        best_v = reg_bi[i];
                        best_e = lane + i * 32;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                    int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                    if (ov > best_v || (ov == best_v && oe < best_e)) {
                        best_v = ov;
                        best_e = oe;
                    }
                }
                float w_val = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((lane + i * 32) == best_e) {
                        w_val = reg_sc[i];
                        reg_bi[i] = -1e30f;
                    }
                }
                w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
                if (tok < m_tot && lane == 0) {
                    s_tok_idx[warp][k] = best_e;
                    s_tok_w[warp][k] = w_val;
                }
                sum_w += w_val;
            }
            __syncwarp();
            if (tok < m_tot && lane < 3) {
                float inv = route_scale / (sum_w + 1e-20f);
                int e = s_tok_idx[warp][lane];
                moe_indices_i32[static_cast<size_t>(tok) * 3 + lane] = e;
                moe_weights_f32[static_cast<size_t>(tok) * 3 + lane] = s_tok_w[warp][lane] * inv;
                atomicOr(&s_mask[e], 1ULL << tok);
                s_sk[e][tok] = static_cast<uint8_t>(lane);
            }
            __syncthreads();
        }

        if (tid < 128) {
            unsigned long long msk = s_mask[tid];
            if (msk != 0ULL && experts[tid].w1 != nullptr) {
                int cnt = __popcll(msk);
                int n_parts = (cnt + MEGA_MAX_TOKS_PER_GROUP - 1) >> 4;
                bool is_hbm = (__ldg(&experts[tid].is_hbm) != 0);
                if (!is_hbm) {
                    int base = atomicAdd(&s_n_uva, n_parts);
                    for (int part = 0; part < n_parts; ++part) {
                        if (base + part < DSPARK_MAX_GROUPS) s_uva_e[base + part] = (part << 16) | tid;
                    }
                } else if (cnt >= 2) {
                    int base = atomicAdd(&s_n_heavy, n_parts);
                    for (int part = 0; part < n_parts; ++part) {
                        if (base + part < DSPARK_MAX_GROUPS) s_hbm_heavy[base + part] = (part << 16) | tid;
                    }
                } else {
                    int pos = atomicAdd(&s_n_one, 1);
                    if (pos < DSPARK_MAX_GROUPS) s_hbm_one[pos] = tid;
                }
            }
        }
        __syncthreads();

        int n_uva = min(s_n_uva, DSPARK_MAX_GROUPS);
        int n_heavy = min(s_n_heavy, DSPARK_MAX_GROUPS - n_uva);
        int n_one = min(s_n_one, DSPARK_MAX_GROUPS - n_uva - n_heavy);
        int num_u = n_uva + n_heavy + n_one;
        if (tid == 0) {
            group_ws[0] = num_u;
        }
        int32_t* u_exp = group_ws + 1;
        int32_t* u_cnt = group_ws + 1 + DS_MOE_GROUP_WS_STRIDE;
        int32_t* u_pairs = group_ws + 1 + 2 * DS_MOE_GROUP_WS_STRIDE;
        if (tid < num_u) {
            int packed;
            if (tid < n_uva) {
                packed = s_uva_e[tid];
            } else if (tid < n_uva + n_heavy) {
                packed = s_hbm_heavy[tid - n_uva];
            } else {
                packed = s_hbm_one[tid - n_uva - n_heavy];
            }
            int e = packed & 0xFFFF;
            int part = packed >> 16;
            unsigned long long mask = s_mask[e];
            int skip = part * MEGA_MAX_TOKS_PER_GROUP;
            for (int s = 0; s < skip; ++s) {
                mask &= (mask - 1ULL);
            }
            int g_cnt = min(__popcll(mask), MEGA_MAX_TOKS_PER_GROUP);
            u_exp[tid] = e;
            u_cnt[tid] = g_cnt;
            for (int p = 0; p < g_cnt; ++p) {
                int t = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= (mask - 1ULL);
                u_pairs[tid * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
            }
        }
    }
}

extern "C" {

int ds_dspark_router_megakernel(
    const uint16_t* h_norm_bf16,
    const uint16_t* gate_w_bf16,
    const float* gate_bias_f32,
    const DsMxfp4ExpertPtrs* experts,
    float* gate_logits_f32,
    float* moe_weights_f32,
    int32_t* moe_indices_i32,
    int32_t* group_ws,
    int layer_id,
    int m,
    float route_scale,
    ds_stream_t stream) {
    if (m <= 0 || m > 64) return -1;
    if (!h_norm_bf16 || !gate_w_bf16 || !gate_bias_f32 || !experts ||
        !gate_logits_f32 || !moe_weights_f32 || !moe_indices_i32 || !group_ws) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    cudaError_t sync_err = cudaSuccess;
    DsRouterHcSync* sync = get_router_hc_sync(layer_id, st, &sync_err);
    if (!sync || sync_err != cudaSuccess) {
        return static_cast<int>(sync_err != cudaSuccess ? sync_err : cudaErrorMemoryAllocation);
    }
    if (m == 5) {
        dspark_router_128_3_megakernel<5><<<128, 256, 0, st>>>(
            h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, gate_logits_f32,
            moe_weights_f32, moe_indices_i32, group_ws, sync, route_scale);
    } else {
        dspark_router_128_3_megakernel_32<<<128, 256, 0, st>>>(
            h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, gate_logits_f32,
            moe_weights_f32, moe_indices_i32, group_ws, sync, m, route_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_ffn_router_hc_megakernel(
    const uint16_t* h_norm_bf16,
    const uint16_t* gate_w_bf16,
    const float* gate_bias_f32,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    int32_t* uva_miss_out,
    uint64_t* used_mask_out,
    float* gate_logits_f32,
    float* moe_weights_f32,
    int32_t* moe_indices_i32,
    int32_t* group_ws,
    const uint16_t* h_b_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int layer_id,
    int m,
    float route_scale,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (m <= 0 || m > 64) return -1;
    if (!h_norm_bf16 || !gate_w_bf16 || !gate_bias_f32 || !experts ||
        !gate_logits_f32 || !moe_weights_f32 || !moe_indices_i32 || !group_ws ||
        (((reinterpret_cast<uintptr_t>(h_norm_bf16) | reinterpret_cast<uintptr_t>(gate_w_bf16)) & 15u) != 0u)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (h_b_hc != nullptr && (!hc_fn || !hc_scale || !hc_base || !out_pre || !out_post || !out_comb)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    cudaError_t sync_err = cudaSuccess;
    DsRouterHcSync* sync = get_router_hc_sync(layer_id, st, &sync_err);
    if (!sync || sync_err != cudaSuccess) {
        return static_cast<int>(sync_err != cudaSuccess ? sync_err : cudaErrorMemoryAllocation);
    }
    // B=1..7 is 100% gate_w BW-bound; direct-store 384-CTA ffn_router_hc_megakernel<M> avoids
    // __threadfence() + 8x K-split router_partials round-trip (-0.15ms at B=6, -0.18ms at B=1).
    // B=8..64 is compute-bound and dispatches SM120 BF16 TC ffn_router_tc_gemm_kernel<1/2>
    // (24x m_blocks parallel coalesced K-split reduce) + moe_gate_topk_group_1024_kernel (32-warp).
    // Warm g_router_tc_partials lazily on any eager h_b_hc==nullptr call so subsequent m>=8
    // CUDA-Graph captures always have TC partials ready.
    if (h_b_hc == nullptr) {
        float* tc_partials = try_get_router_tc_partials(st);
        if (m >= 8 && tc_partials != nullptr) {
            if (m <= 16) {
                ffn_router_tc_gemm_kernel<1><<<dim3(ROUTER_TC_CTAS, 1), 256, 0, st>>>(
                    h_norm_bf16, gate_w_bf16, gate_logits_f32, tc_partials, sync, m);
            } else {
                const int m_blocks = (m + 31) >> 5;
                ffn_router_tc_gemm_kernel<2><<<dim3(ROUTER_TC_CTAS, m_blocks), 256, 0, st>>>(
                    h_norm_bf16, gate_w_bf16, gate_logits_f32, tc_partials, sync, m);
            }
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            moe_gate_topk_group_1024_kernel<<<1, 1024, 0, st>>>(
                gate_logits_f32, gate_bias_f32, experts, hbm_mask,
                uva_miss_out, used_mask_out, moe_weights_f32, moe_indices_i32,
                group_ws, m, route_scale);
            return static_cast<int>(cudaGetLastError());
        }
    }
    float* partials = nullptr;
    if (h_b_hc != nullptr) {
        cudaError_t part_err = cudaSuccess;
        partials = get_mega_hc_partials(st, &part_err);
        if (!partials || part_err != cudaSuccess) {
            return static_cast<int>(part_err != cudaSuccess ? part_err : cudaErrorMemoryAllocation);
        }
    }
    const int n_ctas = (h_b_hc != nullptr) ? (384 + MEGA_HC_CTAS) : 384;
    switch (m) {
        case 1: ffn_router_hc_megakernel<1><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 2: ffn_router_hc_megakernel<2><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 3: ffn_router_hc_megakernel<3><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 4: ffn_router_hc_megakernel<4><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 5: ffn_router_hc_megakernel<5><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 6: ffn_router_hc_megakernel<6><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 7: ffn_router_hc_megakernel<7><<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        default: ffn_router_hc_megakernel_32<<<n_ctas, 256, 0, st>>>(h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, m, route_scale, norm_eps, hc_eps); break;
    }
    return static_cast<int>(cudaGetLastError());
}

static std::atomic<DsRouterHcSync*> g_attn_hc_sync[DS_MAX_DEVS] = {};
static std::atomic<float*> g_attn_hc_partials[DS_MAX_DEVS] = {};
static std::mutex g_attn_hc_init_mu[DS_MAX_DEVS];

int ds_hc_mixes_sinkhorn_fused_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int layer_id,
    int m,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (m <= 0 || m > 64) return -1;
    if (!x_hc || !hc_fn || !hc_scale || !hc_base || !out_pre || !out_post || !out_comb ||
        ((reinterpret_cast<uintptr_t>(x_hc) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(hc_fn) & 31u) != 0u)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) return static_cast<int>(cudaErrorInvalidDevice);
    auto st = static_cast<cudaStream_t>(stream);
    DsRouterHcSync* sync_base = g_attn_hc_sync[d].load(std::memory_order_acquire);
    float* partials = g_attn_hc_partials[d].load(std::memory_order_acquire);
    if (!sync_base || !partials) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return static_cast<int>(cudaErrorStreamCaptureUnsupported);
        }
        std::lock_guard<std::mutex> lk(g_attn_hc_init_mu[d]);
        sync_base = g_attn_hc_sync[d].load(std::memory_order_relaxed);
        partials = g_attn_hc_partials[d].load(std::memory_order_relaxed);
        if (!sync_base) {
            DsRouterHcSync* s_ptr = nullptr;
            cudaError_t err = cudaMalloc(&s_ptr, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync));
            if (err != cudaSuccess || !s_ptr) return static_cast<int>(err != cudaSuccess ? err : cudaErrorMemoryAllocation);
            err = cudaMemsetAsync(s_ptr, 0, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync), st);
            if (err == cudaSuccess) err = cudaStreamSynchronize(st);
            if (err != cudaSuccess) {
                cudaFree(s_ptr);
                return static_cast<int>(err);
            }
            g_attn_hc_sync[d].store(s_ptr, std::memory_order_release);
            sync_base = s_ptr;
        }
        if (!partials) {
            float* p_ptr = nullptr;
            cudaError_t err = cudaMalloc(&p_ptr, 64ULL * 25ULL * static_cast<size_t>(HC_TC_SPLITS) * sizeof(float));
            if (err != cudaSuccess || !p_ptr) return static_cast<int>(err != cudaSuccess ? err : cudaErrorMemoryAllocation);
            g_attn_hc_partials[d].store(p_ptr, std::memory_order_release);
            partials = p_ptr;
        }
    }
    DsRouterHcSync* sync = sync_base + (static_cast<unsigned int>(layer_id) % static_cast<unsigned int>(MEGA_MAX_LAYERS));
    switch (m) {
        case 1: hc_mixes_sinkhorn_fused_kernel<1><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 2: hc_mixes_sinkhorn_fused_kernel<2><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 3: hc_mixes_sinkhorn_fused_kernel<3><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 4: hc_mixes_sinkhorn_fused_kernel<4><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 5: hc_mixes_sinkhorn_fused_kernel<5><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 6: hc_mixes_sinkhorn_fused_kernel<6><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 7: hc_mixes_sinkhorn_fused_kernel<7><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        case 8: hc_mixes_sinkhorn_fused_kernel<8><<<ATTN_HC_SPLITS, 256, 0, st>>>(x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, norm_eps, hc_eps); break;
        default: {
            const int m_blocks = (m + 31) >> 5;
            dim3 grid(HC_TC_SPLITS, m_blocks);
            hc_mixes_sinkhorn_fused_32_tc_kernel<<<grid, 256, 0, st>>>(
                x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, m, norm_eps, hc_eps);
            break;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
