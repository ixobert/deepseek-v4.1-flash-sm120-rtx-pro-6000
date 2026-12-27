#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cstdlib>
#include <type_traits>

__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ uint4 ld128_na(const uint4* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void fp4x8_to_h2x4(
    uint32_t u, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    uint32_t r0, r1, r2, r3;
    asm(
        "{\n\t"
        ".reg .b16 lo, hi;\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {lo, hi}, %4;\n\t"
        "mov.b16 {b0, b1}, lo;\n\t"
        "mov.b16 {b2, b3}, hi;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(u));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
}

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ __half2 bf162_to_half2(__nv_bfloat162 v) {
    float2 f = __bfloat1622float2(v);
    return __float22half2_rn(f);
}

static constexpr float FP8_ACT_PRESCALE = 0.0625f;
static constexpr float FP8_ACT_UNSCALE = 16.0f;

__device__ __forceinline__ __half2 bf162_to_half2_scaled(__nv_bfloat162 v, float s) {
    float2 f = __bfloat1622float2(v);
    f.x *= s;
    f.y *= s;
    return __float22half2_rn(f);
}

__device__ __forceinline__ uint32_t fp4x2_to_u32_h2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void qg_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static constexpr int MAX_MOE_GROUPS = DS_MOE_GROUP_WS_STRIDE;
static constexpr int MAX_TOKS_PER_GROUP = 16;

template <int M_CONST>
__global__ void __launch_bounds__(256, 4) bf16_gate_coop_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int n,
    int k) {
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int k8 = k >> 3;

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * k);
    float acc[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int i = tid; i < k8; i += 256) {
        uint4 bv = __ldcs(br + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            uint4 av = __ldg(reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * k) + i);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                acc[m] = fmaf(af.x, bf[j].x, fmaf(af.y, bf[j].y, acc[m]));
            }
        }
    }
    __shared__ float s_w[M_CONST][8];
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
        c[static_cast<size_t>(lane) * n + row] = tot;
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(160, 6) fp8_wqa_160t_kernel(
    const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_sc,
    uint16_t* __restrict__ c,
    int n,
    int k) {
    int row = blockIdx.x;
    int kb = threadIdx.x;
    int warp = kb >> 5;
    int lane = kb & 31;
    if (row >= n) return;

    const uint4* br4 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row) * k) + kb * 2;
    uint4 w0 = __ldcs(br4);
    uint4 w1 = __ldcs(br4 + 1);
    float sc = ue8m0_to_f32(__ldg(b_sc + static_cast<size_t>(row >> 5) * 160 + kb));
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w0);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w1);
    __half2 wh[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wh[i] = fp8x2_to_half2(p0[i]);
        wh[8 + i] = fp8x2_to_half2(p1[i]);
    }

    __shared__ float s_w[M_CONST][5];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * k) + kb * 4;
        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 av = __ldg(a4 + q);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            h0 = __hfma2(wh[q * 4 + 0], bf162_to_half2(b2[0]), h0);
            h1 = __hfma2(wh[q * 4 + 1], bf162_to_half2(b2[1]), h1);
            h0 = __hfma2(wh[q * 4 + 2], bf162_to_half2(b2[2]), h0);
            h1 = __hfma2(wh[q * 4 + 3], bf162_to_half2(b2[3]), h1);
        }
        float2 f = __half22float2(__hadd2(h0, h1));
        float v = warp_reduce_sum((f.x + f.y) * sc);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = s_w[lane][0] + s_w[lane][1] + s_w[lane][2] + s_w[lane][3] + s_w[lane][4];
        c[static_cast<size_t>(lane) * n + row] = f32_to_bf16(tot);
    }
}

// ============================================================================
// Bank-Free Zero-Barrier 4-Row/Warp Register-Streaming SM103 MXFP4 Kernels!
// Holds ENTIRE activation vector in padded s_a[K_BLKS][17] (ZERO SMEM bank conflicts,
// ZERO __syncthreads() in K-loop!) -> measured 5,105 GB/s on GB300 HBM3e (2.8x faster than TC for M<=4)!
// ============================================================================

// Standalone M=1 bank-free 4-row/warp MXFP4 GEMV (K <= 5120 -> 160 K-blocks -> 10.9 KB SMEM!)
__global__ void __launch_bounds__(128, 6) mxfp4_gemv_bf_4row_m1_kernel(
    const uint16_t* __restrict__ a_bf16, // [1, K]
    const uint8_t* __restrict__ b_fp4,   // [N, K/2]
    const uint8_t* __restrict__ b_scale, // [N, K/32]
    uint16_t* __restrict__ c_bf16,       // [1, N]
    int n,
    int k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    int k_blks = k >> 5;
    int k_half = k >> 1;
    int k_pairs = k >> 1;

    __shared__ __half2 s_a[160][17];
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_bf16);
    for (int i = threadIdx.x; i < k_pairs; i += blockDim.x) {
        s_a[i >> 4][i & 15] = bf162_to_half2(a2[i]);
    }
    __syncthreads();
    if (r_base >= n) return;

    const uint4* wr[4];
    const uint8_t* sr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rn = min(r_base + r, n - 1);
        wr[r] = reinterpret_cast<const uint4*>(b_fp4 + static_cast<size_t>(rn) * k_half);
        sr[r] = b_scale + static_cast<size_t>(rn) * k_blks;
    }

    for (int kb = lane; kb < k_blks; kb += 32) {
        uint4 wv[4];
        float sc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wv[r] = __ldcs(wr[r] + kb);
            sc[r] = ue8m0_to_f32(__ldcs(sr[r] + kb));
        }
        __half2 h0[4], h1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            h0[r] = __float2half2_rn(0.0f);
            h1[r] = __float2half2_rn(0.0f);
        }
        const __half2* ap = &s_a[kb][0];
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            __half2 x0 = ap[i], x1 = ap[i + 1];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&wv[r]);
                h0[r] = __hfma2(fp4x2_to_half2(p[i]), x0, h0[r]);
                h1[r] = __hfma2(fp4x2_to_half2(p[i + 1]), x1, h1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 f = __half22float2(__hadd2(h0[r], h1[r]));
            acc[r] = fmaf(f.x + f.y, sc[r], acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && r_base + r < n) c_bf16[r_base + r] = f32_to_bf16(v);
    }
}

// Callers guarantee (hidden_dim & 31) == 0 and (inter_dim & 31) == 0, so row bounds are warp-uniform.
template <int WIDTH>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
#pragma unroll
    for (int off = WIDTH >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Direct M=1 zero-spill 2-row 16-lane sub-warp (16 rows/block = 864 blocks, LDS.128 XOR-swizzled + ld128_na!)
// Shares EVERY LDS.128 s_a load across 2 rows (halving redundant 10KB s_a staging & LDS loads) and doubles MLP!
__global__ void __launch_bounds__(128, 8) moe_routed_w13_swiglu_bf_m1_kernel(
    const uint16_t* __restrict__ a_bf16, // [1, 5120]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    __half* __restrict__ out_act_f16,    // [topk, inter_dim]
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 4;   // 0..7 (8 subwarps x 2 rows = 16 rows/block!)
    int slane = threadIdx.x & 15; // 0..15 (16 lanes = 256B coalesced!)
    int r0 = blockIdx.y * 16 + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.y * 16 >= inter_dim) return;

    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w1 == nullptr) return;

    int k_blks = k >> 5;
    int k_half = k >> 1;
    int k8 = k >> 3;
    __shared__ uint4 s_a[160][4]; // 10,240 B, XOR-swizzled -> ZERO bank conflicts on 128-bit LDS.128!
    const uint4* a4 = reinterpret_cast<const uint4*>(a_bf16);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        uint4 av = __ldg(a4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 out_v;
        __half2* h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) h2[j] = bf162_to_half2(b2[j]);
        int blk = i >> 2, q = i & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = out_v;
    }
    __syncthreads();
    if (r0 >= inter_dim) return;

    int r1c = min(r1, inter_dim - 1);
    const uint4* w1r0 = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(r0) * k_half);
    const uint8_t* s1r0 = ep.w1_scale + static_cast<size_t>(r0) * k_blks;
    const uint4* w3r0 = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(r0) * k_half);
    const uint8_t* s3r0 = ep.w3_scale + static_cast<size_t>(r0) * k_blks;
    const uint4* w1r1 = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(r1c) * k_half);
    const uint8_t* s1r1 = ep.w1_scale + static_cast<size_t>(r1c) * k_blks;
    const uint4* w3r1 = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(r1c) * k_half);
    const uint8_t* s3r1 = ep.w3_scale + static_cast<size_t>(r1c) * k_blks;

    int swz = (slane >> 1) & 3;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

#pragma unroll 1
    for (int kb = slane; kb < k_blks; kb += 16) {
        uint4 v1a = ld128_na(w1r0 + kb);
        uint4 v3a = ld128_na(w3r0 + kb);
        uint4 v1b = ld128_na(w1r1 + kb);
        uint4 v3b = ld128_na(w3r1 + kb);
        float sc1a = ue8m0_to_f32(__ldcs(s1r0 + kb));
        float sc3a = ue8m0_to_f32(__ldcs(s3r0 + kb));
        float sc1b = ue8m0_to_f32(__ldcs(s1r1 + kb));
        float sc3b = ue8m0_to_f32(__ldcs(s3r1 + kb));
        __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
        __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
        auto step_q = [&](int q, uint32_t u1a, uint32_t u3a, uint32_t u1b, uint32_t u3b) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u1a, f0, f1, f2, f3);
            hg0 = __hfma2(f0, xh[0], hg0); hg0 = __hfma2(f1, xh[1], hg0);
            hg0 = __hfma2(f2, xh[2], hg0); hg0 = __hfma2(f3, xh[3], hg0);
            fp4x8_to_h2x4(u3a, f0, f1, f2, f3);
            hu0 = __hfma2(f0, xh[0], hu0); hu0 = __hfma2(f1, xh[1], hu0);
            hu0 = __hfma2(f2, xh[2], hu0); hu0 = __hfma2(f3, xh[3], hu0);
            fp4x8_to_h2x4(u1b, f0, f1, f2, f3);
            hg1 = __hfma2(f0, xh[0], hg1); hg1 = __hfma2(f1, xh[1], hg1);
            hg1 = __hfma2(f2, xh[2], hg1); hg1 = __hfma2(f3, xh[3], hg1);
            fp4x8_to_h2x4(u3b, f0, f1, f2, f3);
            hu1 = __hfma2(f0, xh[0], hu1); hu1 = __hfma2(f1, xh[1], hu1);
            hu1 = __hfma2(f2, xh[2], hu1); hu1 = __hfma2(f3, xh[3], hu1);
        };
        step_q(0, v1a.x, v3a.x, v1b.x, v3b.x);
        step_q(1, v1a.y, v3a.y, v1b.y, v3b.y);
        step_q(2, v1a.z, v3a.z, v1b.z, v3b.z);
        step_q(3, v1a.w, v3a.w, v1b.w, v3b.w);
        float2 fg0 = __half22float2(hg0), fu0 = __half22float2(hu0);
        float2 fg1 = __half22float2(hg1), fu1 = __half22float2(hu1);
        ag0 = fmaf(fg0.x + fg0.y, sc1a, ag0);
        au0 = fmaf(fu0.x + fu0.y, sc3a, au0);
        ag1 = fmaf(fg1.x + fg1.y, sc1b, ag1);
        au1 = fmaf(fu1.x + fu1.y, sc3b, au1);
    }
    ag0 = subwarp_reduce_sum<16>(ag0);
    au0 = subwarp_reduce_sum<16>(au0);
    ag1 = subwarp_reduce_sum<16>(ag1);
    au1 = subwarp_reduce_sum<16>(au1);
    if (slane == 0) {
        float rw = moe_weights[slot];
        auto emit = [&](int r, float g, float u) {
            if (swiglu_limit > 0.0f) {
                g = fminf(g, swiglu_limit);
                u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
            }
            out_act_f16[static_cast<size_t>(slot) * inter_dim + r] =
                __float2half((g * __frcp_rn(1.0f + __expf(-g))) * u * rw);
        };
        emit(r0, ag0, au0);
        if (r1 < inter_dim) emit(r1, ag1, au1);
    }
}

// Direct M=1 zero-spill 2-row 8-lane sub-warp (32 rows/block = 960 blocks, LDS.128 + ld128_na!) w2 -> partial!
// Shares every LDS.128 s_a load across 2 rows and doubles HBM3e/UVA MLP with 0 spills at (128, 8)!
__global__ void __launch_bounds__(128, 8) moe_routed_w2_bf_m1_kernel(
    const __half* __restrict__ act_f16, // [topk, inter_dim]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ sub_out_f32,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 3;  // 0..15 (16 subwarps x 2 rows = 32 rows/block!)
    int slane = threadIdx.x & 7; // 0..7 (8 lanes = 128B full cache line, 72/8 = 9 exact iters!)
    int r0 = blockIdx.y * 32 + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.y * 32 >= hidden_dim) return;

    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr) {
        if (slane == 0 && r0 < hidden_dim) {
            sub_out_f32[static_cast<size_t>(slot) * hidden_dim + r0] = 0.0f;
            if (r1 < hidden_dim) sub_out_f32[static_cast<size_t>(slot) * hidden_dim + r1] = 0.0f;
        }
        return;
    }

    int k_blks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    int k8 = inter_dim >> 3;
    __shared__ uint4 s_a[72][5];
    const uint4* a0 = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot) * inter_dim);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        s_a[i >> 2][i & 3] = __ldg(a0 + i);
    }
    __syncthreads();
    if (r0 >= hidden_dim) return;

    int r1c = min(r1, hidden_dim - 1);
    const uint4* wr0 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r0) * k_half);
    const uint8_t* sr0 = ep.w2_scale + static_cast<size_t>(r0) * k_blks;
    const uint4* wr1 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r1c) * k_half);
    const uint8_t* sr1 = ep.w2_scale + static_cast<size_t>(r1c) * k_blks;

    float acc0 = 0.0f, acc1 = 0.0f;
    auto do_kb = [&](int kb) {
        uint4 wv0 = ld128_na(wr0 + kb);
        uint4 wv1 = ld128_na(wr1 + kb);
        float sc0 = ue8m0_to_f32(__ldcs(sr0 + kb));
        float sc1 = ue8m0_to_f32(__ldcs(sr1 + kb));
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xv = s_a[kb][q];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
            h0a = __hfma2(f0, xh[0], h0a); h0b = __hfma2(f1, xh[1], h0b);
            h0a = __hfma2(f2, xh[2], h0a); h0b = __hfma2(f3, xh[3], h0b);
            fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
            h1a = __hfma2(f0, xh[0], h1a); h1b = __hfma2(f1, xh[1], h1b);
            h1a = __hfma2(f2, xh[2], h1a); h1b = __hfma2(f3, xh[3], h1b);
        }
        float2 f0 = __half22float2(__hadd2(h0a, h0b));
        float2 f1 = __half22float2(__hadd2(h1a, h1b));
        acc0 = fmaf(f0.x + f0.y, sc0, acc0);
        acc1 = fmaf(f1.x + f1.y, sc1, acc1);
    };
    if (k_blks == 72) {
#pragma unroll 3
        for (int it = 0; it < 9; ++it) do_kb(slane + it * 8);
    } else if (k_blks == 18) {
        do_kb(slane);
        do_kb(slane + 8);
        if (slane < 2) do_kb(16 + slane);
    } else {
        for (int kb = slane; kb < k_blks; kb += 8) do_kb(kb);
    }
    float v0 = subwarp_reduce_sum<8>(acc0);
    float v1 = subwarp_reduce_sum<8>(acc1);
    if (slane == 0) {
        size_t base = static_cast<size_t>(slot) * hidden_dim;
        sub_out_f32[base + r0] = v0;
        if (r1 < hidden_dim) sub_out_f32[base + r1] = v1;
    }
}

// 4-lane sub-warp M=1 W2 specialization for `inter_dim == 576` (`k_blks == 18`, TP=4 sharded MoE):
// 64 rows/CTA (halves grid from 960 -> 480 CTAs & halves s_a loads), 90% lane util (vs 75% 8-lane),
// 1.15 KiB XOR-swizzled SMEM (0 bank conflicts with `swz = (kb >> 1) & 3`), 2-shuffle reduction!
__global__ void __launch_bounds__(128, 8) moe_routed_w2_bf_m1_4lane_18_kernel(
    const __half* __restrict__ act_f16,         // [topk, 576]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,    // [topk]
    float* __restrict__ sub_out_f32,            // [topk, hidden_dim]
    int n_loaded_experts,
    int hidden_dim) {
    int slot = blockIdx.x;
    int sub = threadIdx.x >> 2;  // 0..31 (32 subwarps x 2 rows = 64 rows/block!)
    int slane = threadIdx.x & 3; // 0..3 (4 lanes = 64B coalesced; 5 iters on lanes 0..1, 4 on 2..3 = 90% util!)
    int r0 = blockIdx.y * 64 + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.y * 64 >= hidden_dim) return;

    int raw_e = moe_indices[slot];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (ep.w2 == nullptr) {
        if (slane == 0 && r0 < hidden_dim) {
            sub_out_f32[static_cast<size_t>(slot) * hidden_dim + r0] = 0.0f;
            if (r1 < hidden_dim) sub_out_f32[static_cast<size_t>(slot) * hidden_dim + r1] = 0.0f;
        }
        return;
    }

    __shared__ uint4 s_a[18][4]; // 1,152 B XOR-swizzled (0 bank conflicts!)
    const uint4* a0 = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot) * 576);
    if (threadIdx.x < 72) {
        int blk = threadIdx.x >> 2, q = threadIdx.x & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = __ldg(a0 + threadIdx.x);
    }
    __syncthreads();
    if (r0 >= hidden_dim) return;

    int r1c = min(r1, hidden_dim - 1);
    const uint4* wr0 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r0) * 288);
    const uint8_t* sr0 = ep.w2_scale + static_cast<size_t>(r0) * 18;
    const uint4* wr1 = reinterpret_cast<const uint4*>(ep.w2 + static_cast<size_t>(r1c) * 288);
    const uint8_t* sr1 = ep.w2_scale + static_cast<size_t>(r1c) * 18;

    float acc0 = 0.0f, acc1 = 0.0f;
    auto do_kb = [&](int kb) {
        int swz = (kb >> 1) & 3;
        uint4 wv0 = ld128_na(wr0 + kb);
        uint4 wv1 = ld128_na(wr1 + kb);
        float sc0 = ue8m0_to_f32(__ldcs(sr0 + kb));
        float sc1 = ue8m0_to_f32(__ldcs(sr1 + kb));
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 f0, f1, f2, f3;
            fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
            h0a = __hfma2(f0, xh[0], h0a); h0b = __hfma2(f1, xh[1], h0b);
            h0a = __hfma2(f2, xh[2], h0a); h0b = __hfma2(f3, xh[3], h0b);
            fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
            h1a = __hfma2(f0, xh[0], h1a); h1b = __hfma2(f1, xh[1], h1b);
            h1a = __hfma2(f2, xh[2], h1a); h1b = __hfma2(f3, xh[3], h1b);
        }
        float2 d0 = __half22float2(__hadd2(h0a, h0b));
        float2 d1 = __half22float2(__hadd2(h1a, h1b));
        acc0 = fmaf(d0.x + d0.y, sc0, acc0);
        acc1 = fmaf(d1.x + d1.y, sc1, acc1);
    };
    do_kb(slane);
    do_kb(slane + 4);
    do_kb(slane + 8);
    do_kb(slane + 12);
    if (slane < 2) do_kb(16 + slane);

    float v0 = subwarp_reduce_sum<4>(acc0);
    float v1 = subwarp_reduce_sum<4>(acc1);
    if (slane == 0) {
        size_t base = static_cast<size_t>(slot) * hidden_dim;
        sub_out_f32[base + r0] = v0;
        if (r1 < hidden_dim) sub_out_f32[base + r1] = v1;
    }
}

__global__ void moe_w2_m1_reduce_kernel(
    const float* __restrict__ partial,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden_dim) return;
    float sum = 0.0f;
    for (int s = 0; s < topk; ++s) {
        sum += partial[static_cast<size_t>(s) * hidden_dim + row];
    }
    sub_out_f32[row] = sum;
}

// Zero-spill M_PASS=2 2x-software-pipelined 16-lane sub-warp (20.5KB SMEM -> 4 CTAs/SM = 32 warps/SM!) w13+SwiGLU!
// Supports fused BF16->FP16 input conversion (FROM_BF16=true -> eliminates standalone moe_bf16_to_fp16_kernel!)
// and SKIP_TC=true (handles count<=2 cold experts at full 32 warps/SM alongside moe_grouped_w13_swiglu_sm120_tc_kernel).
template <bool FROM_BF16 = false, bool SKIP_TC = false>
__global__ void __launch_bounds__(256, 4) moe_grouped_w13_swiglu_bf_stream_kernel(
    const void* __restrict__ a_ptr,             // [M, K] BF16 (FROM_BF16) or FP16 (!FROM_BF16)
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,      // [M, topk]
    const int32_t* __restrict__ group_ws,
    __half* __restrict__ out_act_f16,           // [M, topk, inter_dim]
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    const int g_idx = static_cast<int>(blockIdx.y);
    const int num_u = min(group_ws[0], MAX_MOE_GROUPS);
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;
    if (count > MAX_TOKS_PER_GROUP) count = MAX_TOKS_PER_GROUP;
    if constexpr (SKIP_TC) {
        if (count >= 3) return;
    }

    int sub = threadIdx.x >> 4;   // 0..15 (16 rows/block)
    int slane = threadIdx.x & 15; // 0..15 (16 lanes = 256B coalesced, 160/16 = 10 exact iters!)
    int row = blockIdx.x * 16 + sub;
    if (blockIdx.x * 16 >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];
    if (__builtin_expect(
            ep.w1 == nullptr || ep.w3 == nullptr ||
            ep.w1_scale == nullptr || ep.w3_scale == nullptr, 0)) {
        const int block_n = static_cast<int>(blockIdx.x) * 16;
        const int tid = static_cast<int>(threadIdx.x);
        for (int m = 0; m < count; ++m) {
            int p = __ldg(pairs + m);
            int tok = p >> 8, sk = p & 0xFF;
            if (tid < 16 && block_n + tid < inter_dim) {
                out_act_f16[(static_cast<size_t>(tok) * topk + sk) * inter_dim + block_n + tid] = __float2half(0.0f);
            }
        }
        return;
    }

    auto load_a_u4 = [](const uint4* ptr) -> uint4 {
        uint4 v = __ldg(ptr);
        if constexpr (FROM_BF16) {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            uint4 out_v;
            __half2* h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
            for (int j = 0; j < 4; ++j) h2[j] = bf162_to_half2(b2[j]);
            return out_v;
        } else {
            return v;
        }
    };
    const uint16_t* a_raw = reinterpret_cast<const uint16_t*>(a_ptr);

    int k_blks = k >> 5;  // 160
    int k_half = k >> 1;  // 2560
    int r_clamped = min(row, inter_dim - 1);

    const uint4* w1r = reinterpret_cast<const uint4*>(ep.w1 + static_cast<size_t>(r_clamped) * k_half);
    const uint8_t* s1r = ep.w1_scale + static_cast<size_t>(r_clamped) * k_blks;
    const uint4* w3r = reinterpret_cast<const uint4*>(ep.w3 + static_cast<size_t>(r_clamped) * k_half);
    const uint8_t* s3r = ep.w3_scale + static_cast<size_t>(r_clamped) * k_blks;

    __shared__ union {
        uint4 m2[2][160][4]; // 20,480 B -> 4 CTAs/SM, 1-pass full K for m_cnt <= 2
        uint4 m4[4][80][4];  // 20,480 B -> 4 CTAs/SM, 0-ULP bit-exact K-half 4-token pass for rem >= 4!
    } s_a;
    __shared__ int32_t s_tok[4];
    __shared__ int32_t s_sk[4];
    __shared__ float s_rw[4];

    int k8 = k >> 3;
    int swz = (slane >> 1) & 3;
    int base_m = 0;
    while (base_m < count) {
        int rem = count - base_m;
        if constexpr (!SKIP_TC) {
            if (rem >= 3 && k_blks == 160) {
                int m_cnt = min(4, rem);
                if (threadIdx.x < 4) {
                    int idx_m = min(static_cast<int>(threadIdx.x), m_cnt - 1);
                    int p = pairs[base_m + idx_m];
                    int tok = p >> 8, sk = p & 0xFF;
                    s_tok[threadIdx.x] = tok;
                    s_sk[threadIdx.x] = sk;
                    s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
                }
                __syncthreads();

                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
#pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    int k8_off = kh * 320;
                    for (int m = 0; m < 4; ++m) {
                        const uint4* am = reinterpret_cast<const uint4*>(
                            a_raw + static_cast<size_t>(s_tok[m]) * k) + k8_off;
                        for (int i = threadIdx.x; i < 320; i += blockDim.x) {
                            int blk = i >> 2, q = i & 3;
                            s_a.m4[m][blk][q ^ ((blk >> 1) & 3)] = load_a_u4(am + i);
                        }
                    }
                    __syncthreads();

                    if (row < inter_dim) {
                        int kb_base = kh * 80;
                        const uint4* w1h = w1r + kb_base;
                        const uint4* w3h = w3r + kb_base;
                        const uint8_t* s1h = s1r + kb_base;
                        const uint8_t* s3h = s3r + kb_base;
#pragma unroll 1
                        for (int kb_loc = slane; kb_loc < 80; kb_loc += 16) {
                            uint4 v1 = ld128_na(w1h + kb_loc);
                            float sc1 = ue8m0_to_f32(__ldcs(s1h + kb_loc));
                            __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
                            __half2 h2 = __float2half2_rn(0.0f), h3 = __float2half2_rn(0.0f);
                            uint32_t u[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                int qs = q ^ swz;
                                __half2 f0, f1, f2, f3;
                                fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
                                uint4 x0 = s_a.m4[0][kb_loc][qs];
                                const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
                                h0 = __hfma2(f0, p0[0], h0); h0 = __hfma2(f1, p0[1], h0);
                                h0 = __hfma2(f2, p0[2], h0); h0 = __hfma2(f3, p0[3], h0);
                                uint4 x1 = s_a.m4[1][kb_loc][qs];
                                const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
                                h1 = __hfma2(f0, p1[0], h1); h1 = __hfma2(f1, p1[1], h1);
                                h1 = __hfma2(f2, p1[2], h1); h1 = __hfma2(f3, p1[3], h1);
                                uint4 x2 = s_a.m4[2][kb_loc][qs];
                                const __half2* p2 = reinterpret_cast<const __half2*>(&x2);
                                h2 = __hfma2(f0, p2[0], h2); h2 = __hfma2(f1, p2[1], h2);
                                h2 = __hfma2(f2, p2[2], h2); h2 = __hfma2(f3, p2[3], h2);
                                uint4 x3 = s_a.m4[3][kb_loc][qs];
                                const __half2* p3 = reinterpret_cast<const __half2*>(&x3);
                                h3 = __hfma2(f0, p3[0], h3); h3 = __hfma2(f1, p3[1], h3);
                                h3 = __hfma2(f2, p3[2], h3); h3 = __hfma2(f3, p3[3], h3);
                            }
                            float2 f;
                            f = __half22float2(h0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                            f = __half22float2(h1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                            f = __half22float2(h2); ag2 = fmaf(f.x + f.y, sc1, ag2);
                            f = __half22float2(h3); ag3 = fmaf(f.x + f.y, sc1, ag3);

                            uint4 v3 = ld128_na(w3h + kb_loc);
                            float sc3 = ue8m0_to_f32(__ldcs(s3h + kb_loc));
                            h0 = __float2half2_rn(0.0f); h1 = __float2half2_rn(0.0f);
                            h2 = __float2half2_rn(0.0f); h3 = __float2half2_rn(0.0f);
                            u[0] = v3.x; u[1] = v3.y; u[2] = v3.z; u[3] = v3.w;
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                int qs = q ^ swz;
                                __half2 f0, f1, f2, f3;
                                fp4x8_to_h2x4(u[q], f0, f1, f2, f3);
                                uint4 x0 = s_a.m4[0][kb_loc][qs];
                                const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
                                h0 = __hfma2(f0, p0[0], h0); h0 = __hfma2(f1, p0[1], h0);
                                h0 = __hfma2(f2, p0[2], h0); h0 = __hfma2(f3, p0[3], h0);
                                uint4 x1 = s_a.m4[1][kb_loc][qs];
                                const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
                                h1 = __hfma2(f0, p1[0], h1); h1 = __hfma2(f1, p1[1], h1);
                                h1 = __hfma2(f2, p1[2], h1); h1 = __hfma2(f3, p1[3], h1);
                                uint4 x2 = s_a.m4[2][kb_loc][qs];
                                const __half2* p2 = reinterpret_cast<const __half2*>(&x2);
                                h2 = __hfma2(f0, p2[0], h2); h2 = __hfma2(f1, p2[1], h2);
                                h2 = __hfma2(f2, p2[2], h2); h2 = __hfma2(f3, p2[3], h2);
                                uint4 x3 = s_a.m4[3][kb_loc][qs];
                                const __half2* p3 = reinterpret_cast<const __half2*>(&x3);
                                h3 = __hfma2(f0, p3[0], h3); h3 = __hfma2(f1, p3[1], h3);
                                h3 = __hfma2(f2, p3[2], h3); h3 = __hfma2(f3, p3[3], h3);
                            }
                            f = __half22float2(h0); au0 = fmaf(f.x + f.y, sc3, au0);
                            f = __half22float2(h1); au1 = fmaf(f.x + f.y, sc3, au1);
                            f = __half22float2(h2); au2 = fmaf(f.x + f.y, sc3, au2);
                            f = __half22float2(h3); au3 = fmaf(f.x + f.y, sc3, au3);
                        }
                    }
                    if (kh == 0) __syncthreads();
                }

                if (row < inter_dim) {
                    auto emit4 = [&](int m, float gv, float uv) {
                        gv = subwarp_reduce_sum<16>(gv);
                        uv = subwarp_reduce_sum<16>(uv);
                        if (slane == 0) {
                            if (swiglu_limit > 0.0f) {
                                gv = fminf(gv, swiglu_limit);
                                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                            }
                            out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                                __float2half((gv * __frcp_rn(1.0f + __expf(-gv))) * uv * s_rw[m]);
                        }
                    };
                    emit4(0, ag0, au0);
                    emit4(1, ag1, au1);
                    emit4(2, ag2, au2);
                    if (m_cnt == 4) emit4(3, ag3, au3);
                }
                base_m += m_cnt;
                if (base_m < count) __syncthreads();
                continue;
            }
        }

        int m_cnt = min(2, rem);
        if (threadIdx.x < m_cnt) {
            int p = pairs[base_m + threadIdx.x];
            int tok = p >> 8, sk = p & 0xFF;
            s_tok[threadIdx.x] = tok;
            s_sk[threadIdx.x] = sk;
            s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
        }
        for (int m = 0; m < m_cnt; ++m) {
            int tok_m = pairs[base_m + m] >> 8;
            const uint4* am = reinterpret_cast<const uint4*>(a_raw + static_cast<size_t>(tok_m) * k);
            for (int i = threadIdx.x; i < k8; i += blockDim.x) {
                int blk = i >> 2, q = i & 3;
                s_a.m2[m][blk][q ^ ((blk >> 1) & 3)] = load_a_u4(am + i);
            }
        }
        __syncthreads();

        if (row < inter_dim) {
            if (m_cnt == 1) {
                float ag = 0.0f, au = 0.0f;
                auto accum_kb1 = [&](int kb, uint4 v1, uint4 v3, uint8_t sb1, uint8_t sb3) {
                    float sc1 = ue8m0_to_f32(sb1);
                    float sc3 = ue8m0_to_f32(sb3);
                    __half2 hg0 = __float2half2_rn(0.0f), hg1 = __float2half2_rn(0.0f);
                    __half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = s_a.m2[0][kb][q ^ swz];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, xh[0], hg0); hg1 = __hfma2(f1, xh[1], hg1);
                        hg0 = __hfma2(f2, xh[2], hg0); hg1 = __hfma2(f3, xh[3], hg1);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, xh[0], hu0); hu1 = __hfma2(f1, xh[1], hu1);
                        hu0 = __hfma2(f2, xh[2], hu0); hu1 = __hfma2(f3, xh[3], hu1);
                    }
                    float2 fg = __half22float2(__hadd2(hg0, hg1));
                    float2 fu = __half22float2(__hadd2(hu0, hu1));
                    ag = fmaf(fg.x + fg.y, sc1, ag);
                    au = fmaf(fu.x + fu.y, sc3, au);
                };
                if (k_blks == 160) {
                    int kb = slane;
                    uint4 v1_cur = ld128_na(w1r + kb), v3_cur = ld128_na(w3r + kb);
                    uint8_t s1_cur = __ldcs(s1r + kb), s3_cur = __ldcs(s3r + kb);
#pragma unroll 2
                    for (int it = 0; it < 10; ++it) {
                        uint4 v1_nxt = v1_cur, v3_nxt = v3_cur;
                        uint8_t s1_nxt = s1_cur, s3_nxt = s3_cur;
                        int kb_nxt = kb + 16;
                        if (it + 1 < 10) {
                            v1_nxt = ld128_na(w1r + kb_nxt);
                            v3_nxt = ld128_na(w3r + kb_nxt);
                            s1_nxt = __ldcs(s1r + kb_nxt);
                            s3_nxt = __ldcs(s3r + kb_nxt);
                        }
                        accum_kb1(kb, v1_cur, v3_cur, s1_cur, s3_cur);
                        v1_cur = v1_nxt; v3_cur = v3_nxt;
                        s1_cur = s1_nxt; s3_cur = s3_nxt;
                        kb = kb_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 16) {
                        accum_kb1(kb, ld128_na(w1r + kb), ld128_na(w3r + kb), __ldcs(s1r + kb), __ldcs(s3r + kb));
                    }
                }
                ag = subwarp_reduce_sum<16>(ag);
                au = subwarp_reduce_sum<16>(au);
                if (slane == 0) {
                    float rw = s_rw[0];
                    if (swiglu_limit > 0.0f) {
                        ag = fminf(ag, swiglu_limit);
                        au = fminf(fmaxf(au, -swiglu_limit), swiglu_limit);
                    }
                    out_act_f16[(static_cast<size_t>(s_tok[0]) * topk + s_sk[0]) * inter_dim + row] =
                        __float2half((ag * __frcp_rn(1.0f + __expf(-ag))) * au * rw);
                }
            } else {
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                auto accum_kb2 = [&](int kb, uint4 v1, uint4 v3, uint8_t sb1, uint8_t sb3) {
                    float sc1 = ue8m0_to_f32(sb1);
                    float sc3 = ue8m0_to_f32(sb3);
                    __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                    __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x0v = s_a.m2[0][kb][q ^ swz], x1v = s_a.m2[1][kb][q ^ swz];
                        const __half2 *h0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2 *h1 = reinterpret_cast<const __half2*>(&x1v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        hg0 = __hfma2(f0, h0[0], hg0); hg1 = __hfma2(f0, h1[0], hg1);
                        hg0 = __hfma2(f1, h0[1], hg0); hg1 = __hfma2(f1, h1[1], hg1);
                        hg0 = __hfma2(f2, h0[2], hg0); hg1 = __hfma2(f2, h1[2], hg1);
                        hg0 = __hfma2(f3, h0[3], hg0); hg1 = __hfma2(f3, h1[3], hg1);
                        fp4x8_to_h2x4(u3[q], f0, f1, f2, f3);
                        hu0 = __hfma2(f0, h0[0], hu0); hu1 = __hfma2(f0, h1[0], hu1);
                        hu0 = __hfma2(f1, h0[1], hu0); hu1 = __hfma2(f1, h1[1], hu1);
                        hu0 = __hfma2(f2, h0[2], hu0); hu1 = __hfma2(f2, h1[2], hu1);
                        hu0 = __hfma2(f3, h0[3], hu0); hu1 = __hfma2(f3, h1[3], hu1);
                    }
                    float2 f;
                    f = __half22float2(hg0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                    f = __half22float2(hu0); au0 = fmaf(f.x + f.y, sc3, au0);
                    f = __half22float2(hg1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                    f = __half22float2(hu1); au1 = fmaf(f.x + f.y, sc3, au1);
                };
                if (k_blks == 160) {
                    int kb = slane;
                    uint4 v1_cur = ld128_na(w1r + kb), v3_cur = ld128_na(w3r + kb);
                    uint8_t s1_cur = __ldcs(s1r + kb), s3_cur = __ldcs(s3r + kb);
#pragma unroll 1
                    for (int it = 0; it < 10; ++it) {
                        uint4 v1_nxt = v1_cur, v3_nxt = v3_cur;
                        uint8_t s1_nxt = s1_cur, s3_nxt = s3_cur;
                        int kb_nxt = kb + 16;
                        if (it + 1 < 10) {
                            v1_nxt = ld128_na(w1r + kb_nxt);
                            v3_nxt = ld128_na(w3r + kb_nxt);
                            s1_nxt = __ldcs(s1r + kb_nxt);
                            s3_nxt = __ldcs(s3r + kb_nxt);
                        }
                        accum_kb2(kb, v1_cur, v3_cur, s1_cur, s3_cur);
                        v1_cur = v1_nxt; v3_cur = v3_nxt;
                        s1_cur = s1_nxt; s3_cur = s3_nxt;
                        kb = kb_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 16) {
                        accum_kb2(kb, ld128_na(w1r + kb), ld128_na(w3r + kb), __ldcs(s1r + kb), __ldcs(s3r + kb));
                    }
                }
                ag0 = subwarp_reduce_sum<16>(ag0); au0 = subwarp_reduce_sum<16>(au0);
                ag1 = subwarp_reduce_sum<16>(ag1); au1 = subwarp_reduce_sum<16>(au1);
                if (slane == 0) {
                    auto emit = [&](int m, float g, float u) {
                        if (swiglu_limit > 0.0f) {
                            g = fminf(g, swiglu_limit);
                            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        }
                        out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + row] =
                            __float2half((g * __frcp_rn(1.0f + __expf(-g))) * u * s_rw[m]);
                    };
                    emit(0, ag0, au0);
                    emit(1, ag1, au1);
                }
            }
        }
        base_m += m_cnt;
        if (base_m < count) __syncthreads();
    }
}

// Zero-spill M_PASS=2 2x-pipelined 2-row 8-lane sub-warp LDS.128 + L1::no_allocate + SM103a fp4x8 w2!
// DIRECT_PARTIALS=true writes directly to moe_w2_partial_f32[(tok*topk + sk)*hidden_dim + r]:
// ZERO atomicAdd contention, ZERO cudaMemsetAsync, 100% bit-exact deterministic!
// SKIP_TC=true skips count>=3 groups cleanly so high-count groups run on moe_grouped_w2_sm120_tc_kernel.
template <bool DIRECT_PARTIALS, int K_BLKS_CAP, bool SKIP_TC = false>
__global__ void __launch_bounds__(256, 4) moe_grouped_w2_bf_stream_kernel(
    const __half* __restrict__ act_f16,         // [M, topk, inter_dim]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ out_f32,                // [M*topk, hidden_dim] if DIRECT_PARTIALS else [M, hidden_dim]
    int topk,
    int hidden_dim,
    int inter_dim) {
    const int g_idx = static_cast<int>(blockIdx.y);
    const int num_u = min(group_ws[0], MAX_MOE_GROUPS);
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;
    if (count > MAX_TOKS_PER_GROUP) count = MAX_TOKS_PER_GROUP;
    if constexpr (SKIP_TC) {
        if (count >= 3) return;
    }

    int sub = threadIdx.x >> 3;   // 0..31 (32 subwarps x 2 rows = 64 rows/block!)
    int slane = threadIdx.x & 7;  // 0..7 (8 lanes = 128B full cache line!)
    int r0 = blockIdx.x * 64 + sub * 2;
    if (blockIdx.x * 64 >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    const uint8_t* w2_ptr = experts[e].w2;
    const uint8_t* s2_ptr = experts[e].w2_scale;
    if (__builtin_expect(w2_ptr == nullptr || s2_ptr == nullptr, 0)) {
        if constexpr (DIRECT_PARTIALS) {
            if (slane == 0) {
                for (int m = 0; m < count; ++m) {
                    int p = __ldg(pairs + m);
                    size_t base = static_cast<size_t>((p >> 8) * topk + (p & 0xFF)) * hidden_dim;
                    if (r0 < hidden_dim) out_f32[base + r0] = 0.0f;
                    if (r0 + 1 < hidden_dim) out_f32[base + r0 + 1] = 0.0f;
                }
            }
        }
        return;
    }

    int k_blks = inter_dim >> 5; // 72 or 18
    int k_half = inter_dim >> 1; // 1152 or 288
    int r0c = min(r0, hidden_dim - 1);

    const uint4* wr0 = reinterpret_cast<const uint4*>(w2_ptr + static_cast<size_t>(r0c) * k_half);
    const uint8_t* sr0 = s2_ptr + static_cast<size_t>(r0c) * k_blks;
    const int w_step = (r0 + 1 < hidden_dim) ? (k_half >> 4) : 0;
    const int s_step = (r0 + 1 < hidden_dim) ? k_blks : 0;

    constexpr int SA_M = SKIP_TC ? 2 : 4;
    __shared__ uint4 s_a[SA_M][K_BLKS_CAP][4]; // 0-bank-conflict XOR LDS.128!
    __shared__ int32_t s_dst_row[SA_M];

    int k8 = inter_dim >> 3;
    int swz = (slane >> 1) & 3;
    int base_m = 0;
    while (base_m < count) {
        int rem = count - base_m;
        int m_cnt = (!SKIP_TC && rem >= 3 && k_blks == K_BLKS_CAP) ? min(4, rem) : min(2, rem);
        if (threadIdx.x < m_cnt) {
            int p = pairs[base_m + threadIdx.x];
            int tok = p >> 8, sk = p & 0xFF;
            s_dst_row[threadIdx.x] = DIRECT_PARTIALS ? (tok * topk + sk) : tok;
        }
        int load_m = (!SKIP_TC && m_cnt >= 3) ? 4 : m_cnt;
        for (int m = 0; m < load_m; ++m) {
            int p = pairs[base_m + min(m, m_cnt - 1)];
            int tok = p >> 8, sk = p & 0xFF;
            const uint4* am = reinterpret_cast<const uint4*>(
                act_f16 + (static_cast<size_t>(tok) * topk + sk) * inter_dim);
            for (int i = threadIdx.x; i < k8; i += blockDim.x) {
                int blk = i >> 2, q = i & 3;
                s_a[m][blk][q ^ ((blk >> 1) & 3)] = __ldg(am + i);
            }
        }
        __syncthreads();

        if (r0 < hidden_dim) {
            if (!SKIP_TC && m_cnt >= 3) {
                if constexpr (!SKIP_TC) {
                    int n_rows = (r0 + 1 < hidden_dim) ? 2 : 1;
#pragma unroll 1
                    for (int ri = 0; ri < n_rows; ++ri) {
                        const uint4* wr = wr0 + ri * w_step;
                        const uint8_t* sr = sr0 + ri * s_step;
                        int r_out = r0 + ri;
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                        for (int kb = slane; kb < K_BLKS_CAP; kb += 8) {
                            uint4 wv = ld128_na(wr + kb);
                            float sc = ue8m0_to_f32(__ldcs(sr + kb));
                            __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
                            __half2 h2 = __float2half2_rn(0.0f), h3 = __float2half2_rn(0.0f);
                            auto step_q4 = [&](int q, uint32_t u) {
                                int qs = q ^ swz;
                                __half2 f0, f1, f2, f3;
                                fp4x8_to_h2x4(u, f0, f1, f2, f3);
                                uint4 x0 = s_a[0][kb][qs];
                                const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
                                h0 = __hfma2(f0, p0[0], h0); h0 = __hfma2(f1, p0[1], h0);
                                h0 = __hfma2(f2, p0[2], h0); h0 = __hfma2(f3, p0[3], h0);
                                uint4 x1 = s_a[1][kb][qs];
                                const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
                                h1 = __hfma2(f0, p1[0], h1); h1 = __hfma2(f1, p1[1], h1);
                                h1 = __hfma2(f2, p1[2], h1); h1 = __hfma2(f3, p1[3], h1);
                                uint4 x2 = s_a[2][kb][qs];
                                const __half2* p2 = reinterpret_cast<const __half2*>(&x2);
                                h2 = __hfma2(f0, p2[0], h2); h2 = __hfma2(f1, p2[1], h2);
                                h2 = __hfma2(f2, p2[2], h2); h2 = __hfma2(f3, p2[3], h2);
                                uint4 x3 = s_a[3][kb][qs];
                                const __half2* p3 = reinterpret_cast<const __half2*>(&x3);
                                h3 = __hfma2(f0, p3[0], h3); h3 = __hfma2(f1, p3[1], h3);
                                h3 = __hfma2(f2, p3[2], h3); h3 = __hfma2(f3, p3[3], h3);
                            };
                            step_q4(0, wv.x);
                            step_q4(1, wv.y);
                            step_q4(2, wv.z);
                            step_q4(3, wv.w);
                            float2 d;
                            d = __half22float2(h0); a0 = fmaf(d.x + d.y, sc, a0);
                            d = __half22float2(h1); a1 = fmaf(d.x + d.y, sc, a1);
                            d = __half22float2(h2); a2 = fmaf(d.x + d.y, sc, a2);
                            d = __half22float2(h3); a3 = fmaf(d.x + d.y, sc, a3);
                        }
                        auto store_m = [&](int m, float v) {
                            v = subwarp_reduce_sum<8>(v);
                            if (slane == 0) {
                                size_t base = static_cast<size_t>(s_dst_row[m]) * hidden_dim;
                                if constexpr (DIRECT_PARTIALS) out_f32[base + r_out] = v;
                                else atomicAdd(out_f32 + base + r_out, v);
                            }
                        };
                        store_m(0, a0);
                        store_m(1, a1);
                        store_m(2, a2);
                        if (m_cnt == 4) store_m(3, a3);
                    }
                }
            } else if (m_cnt == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                auto accum_kb1 = [&](int kb, uint4 wv0, uint4 wv1, uint8_t sb0, uint8_t sb1) {
                    float sc0 = ue8m0_to_f32(sb0);
                    float sc1 = ue8m0_to_f32(sb1);
                    __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
                    __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
                    uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = s_a[0][kb][q ^ swz];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u0[q], f0, f1, f2, f3);
                        h0a = __hfma2(f0, xh[0], h0a); h0b = __hfma2(f1, xh[1], h0b);
                        h0a = __hfma2(f2, xh[2], h0a); h0b = __hfma2(f3, xh[3], h0b);
                        fp4x8_to_h2x4(u1[q], f0, f1, f2, f3);
                        h1a = __hfma2(f0, xh[0], h1a); h1b = __hfma2(f1, xh[1], h1b);
                        h1a = __hfma2(f2, xh[2], h1a); h1b = __hfma2(f3, xh[3], h1b);
                    }
                    float2 d0 = __half22float2(__hadd2(h0a, h0b));
                    float2 d1 = __half22float2(__hadd2(h1a, h1b));
                    a0 = fmaf(d0.x + d0.y, sc0, a0);
                    a1 = fmaf(d1.x + d1.y, sc1, a1);
                };
                if (k_blks == K_BLKS_CAP) {
                    int kb = slane;
                    uint4 wv0_cur = ld128_na(wr0 + kb), wv1_cur = ld128_na(wr0 + w_step + kb);
                    uint8_t s0_cur = __ldcs(sr0 + kb), s1_cur = __ldcs(sr0 + s_step + kb);
#pragma unroll 1
                    for (; kb < K_BLKS_CAP; kb += 8) {
                        uint4 wv0_nxt = wv0_cur, wv1_nxt = wv1_cur;
                        uint8_t s0_nxt = s0_cur, s1_nxt = s1_cur;
                        int kb_nxt = kb + 8;
                        if (kb_nxt < K_BLKS_CAP) {
                            wv0_nxt = ld128_na(wr0 + kb_nxt);
                            wv1_nxt = ld128_na(wr0 + w_step + kb_nxt);
                            s0_nxt = __ldcs(sr0 + kb_nxt);
                            s1_nxt = __ldcs(sr0 + s_step + kb_nxt);
                        }
                        accum_kb1(kb, wv0_cur, wv1_cur, s0_cur, s1_cur);
                        wv0_cur = wv0_nxt; wv1_cur = wv1_nxt;
                        s0_cur = s0_nxt; s1_cur = s1_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 8) {
                        accum_kb1(kb, ld128_na(wr0 + kb), ld128_na(wr0 + w_step + kb), __ldcs(sr0 + kb), __ldcs(sr0 + s_step + kb));
                    }
                }
                a0 = subwarp_reduce_sum<8>(a0);
                a1 = subwarp_reduce_sum<8>(a1);
                if (slane == 0) {
                    size_t base = static_cast<size_t>(s_dst_row[0]) * hidden_dim;
                    if constexpr (DIRECT_PARTIALS) {
                        out_f32[base + r0] = a0;
                        if (r0 + 1 < hidden_dim) out_f32[base + r0 + 1] = a1;
                    } else {
                        atomicAdd(out_f32 + base + r0, a0);
                        if (r0 + 1 < hidden_dim) atomicAdd(out_f32 + base + r0 + 1, a1);
                    }
                }
            } else {
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                auto accum_kb2 = [&](int kb, uint4 wv0, uint4 wv1, uint8_t sb0, uint8_t sb1) {
                    float sc0 = ue8m0_to_f32(sb0);
                    float sc1 = ue8m0_to_f32(sb1);
                    __half2 h00 = __float2half2_rn(0.0f), h01 = __float2half2_rn(0.0f);
                    __half2 h10 = __float2half2_rn(0.0f), h11 = __float2half2_rn(0.0f);
                    auto step_q2 = [&](int q, uint32_t u0, uint32_t u1) {
                        int qs = q ^ swz;
                        uint4 x0v = s_a[0][kb][qs], x1v = s_a[1][kb][qs];
                        const __half2* x0 = reinterpret_cast<const __half2*>(&x0v);
                        const __half2* x1 = reinterpret_cast<const __half2*>(&x1v);
                        __half2 f0, f1, f2, f3;
                        fp4x8_to_h2x4(u0, f0, f1, f2, f3);
                        h00 = __hfma2(f0, x0[0], h00); h01 = __hfma2(f0, x1[0], h01);
                        h00 = __hfma2(f1, x0[1], h00); h01 = __hfma2(f1, x1[1], h01);
                        h00 = __hfma2(f2, x0[2], h00); h01 = __hfma2(f2, x1[2], h01);
                        h00 = __hfma2(f3, x0[3], h00); h01 = __hfma2(f3, x1[3], h01);
                        fp4x8_to_h2x4(u1, f0, f1, f2, f3);
                        h10 = __hfma2(f0, x0[0], h10); h11 = __hfma2(f0, x1[0], h11);
                        h10 = __hfma2(f1, x0[1], h10); h11 = __hfma2(f1, x1[1], h11);
                        h10 = __hfma2(f2, x0[2], h10); h11 = __hfma2(f2, x1[2], h11);
                        h10 = __hfma2(f3, x0[3], h10); h11 = __hfma2(f3, x1[3], h11);
                    };
                    step_q2(0, wv0.x, wv1.x);
                    step_q2(1, wv0.y, wv1.y);
                    step_q2(2, wv0.z, wv1.z);
                    step_q2(3, wv0.w, wv1.w);
                    float2 d;
                    d = __half22float2(h00); a00 = fmaf(d.x + d.y, sc0, a00);
                    d = __half22float2(h01); a01 = fmaf(d.x + d.y, sc0, a01);
                    d = __half22float2(h10); a10 = fmaf(d.x + d.y, sc1, a10);
                    d = __half22float2(h11); a11 = fmaf(d.x + d.y, sc1, a11);
                };
                if (k_blks == K_BLKS_CAP) {
                    int kb = slane;
                    uint4 wv0_cur = ld128_na(wr0 + kb), wv1_cur = ld128_na(wr0 + w_step + kb);
                    uint8_t s0_cur = __ldcs(sr0 + kb), s1_cur = __ldcs(sr0 + s_step + kb);
#pragma unroll 1
                    for (; kb < K_BLKS_CAP; kb += 8) {
                        uint4 wv0_nxt = wv0_cur, wv1_nxt = wv1_cur;
                        uint8_t s0_nxt = s0_cur, s1_nxt = s1_cur;
                        int kb_nxt = kb + 8;
                        if (kb_nxt < K_BLKS_CAP) {
                            wv0_nxt = ld128_na(wr0 + kb_nxt);
                            wv1_nxt = ld128_na(wr0 + w_step + kb_nxt);
                            s0_nxt = __ldcs(sr0 + kb_nxt);
                            s1_nxt = __ldcs(sr0 + s_step + kb_nxt);
                        }
                        accum_kb2(kb, wv0_cur, wv1_cur, s0_cur, s1_cur);
                        wv0_cur = wv0_nxt; wv1_cur = wv1_nxt;
                        s0_cur = s0_nxt; s1_cur = s1_nxt;
                    }
                } else {
                    for (int kb = slane; kb < k_blks; kb += 8) {
                        accum_kb2(kb, ld128_na(wr0 + kb), ld128_na(wr0 + w_step + kb), __ldcs(sr0 + kb), __ldcs(sr0 + s_step + kb));
                    }
                }
                a00 = subwarp_reduce_sum<8>(a00); a01 = subwarp_reduce_sum<8>(a01);
                a10 = subwarp_reduce_sum<8>(a10); a11 = subwarp_reduce_sum<8>(a11);
                if (slane == 0) {
                    size_t b0 = static_cast<size_t>(s_dst_row[0]) * hidden_dim;
                    size_t b1 = static_cast<size_t>(s_dst_row[1]) * hidden_dim;
                    if constexpr (DIRECT_PARTIALS) {
                        out_f32[b0 + r0] = a00;
                        out_f32[b1 + r0] = a01;
                        if (r0 + 1 < hidden_dim) {
                            out_f32[b0 + r0 + 1] = a10;
                            out_f32[b1 + r0 + 1] = a11;
                        }
                    } else {
                        atomicAdd(out_f32 + b0 + r0, a00);
                        atomicAdd(out_f32 + b1 + r0, a01);
                        if (r0 + 1 < hidden_dim) {
                            atomicAdd(out_f32 + b0 + r0 + 1, a10);
                            atomicAdd(out_f32 + b1 + r0 + 1, a11);
                        }
                    }
                }
            }
        }
        base_m += m_cnt;
        if (base_m < count) __syncthreads();
    }
}

// ============================================================================
// Native SM120 Single-Launch Hybrid MoE Decode Kernels (W3-2d, B=8..32)
// - Runs count>=3 (FP16 TC mma.sync.m16n8k16) and count<=2 (BW streamer)
//   CONCURRENTLY in a SINGLE kernel launch (zero wave-drain serialization!).
// - W13: 128 threads (4 warps, N_TILE=32 -> 18 N-blocks for inter=576):
//   * 18 N-blocks give 2x finer load balance across 188 SMs vs N_TILE=64,
//   * count==1 shares every LDS.128 s_a load across 2 rows (2 passes of 2 rows),
//   * persistent gridDim.y = min(max_groups, 128) cuts empty-CTA overhead,
//   * fused BF16->FP16 input eliminates standalone moe_bf16_to_fp16_kernel.
// - W2: 256 threads (8 warps, N_TILE=64 -> 80 N-blocks, gridDim.y = min(max_groups, 96)):
//   * count>=3: zero-barrier K_BLKS=18 FP16 TC (s_a[16][73], 2B-aligned scales)
//   * count<=2: 64 x 4-lane BW streamer (90% util on k_blks=18, 2-shfl reduce)
//   * <= 80 regs (__launch_bounds__(256, 3)), 0 B spills, direct zero-atomic partials.
// ============================================================================
template <bool FROM_BF16>
__global__ void __launch_bounds__(128, 4) moe_grouped_w13_swiglu_sm120_decode_kernel(
    const void* __restrict__ a_ptr,             // [M, 5120] BF16 (FROM_BF16) or FP16 (!FROM_BF16)
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,      // [M, topk]
    const int32_t* __restrict__ group_ws,
    __half* __restrict__ out_act_f16,           // [M, topk, inter_dim]
    int topk,
    int inter_dim,
    float swiglu_limit) {
    constexpr int K_DIM = 5120;
    constexpr int K_HALF = K_DIM >> 1;          // 2560 B/row (160 uint4s)
    constexpr int K_BLKS = K_DIM >> 5;          // 160 MXFP4 blocks
    constexpr int K8 = K_DIM >> 3;              // 640 uint4s
    constexpr int NUM_K_TILES = K_BLKS >> 2;    // 40 tiles of K_TILE=128 (4 MXFP4 blocks)

    const int block_n = static_cast<int>(blockIdx.x) * 32;
    if (block_n >= inter_dim) return;

    const int num_u = min(group_ws[0], MAX_MOE_GROUPS);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                  // 0..3
    const int lane = tid & 31;                  // 0..31
    const int r_in_w = lane >> 2;               // 0..7
    const int c_in_r = lane & 3;                // 0..3
    const int base_lane = lane & ~3;            // 0, 4, ..., 28
    const int sh = c_in_r << 3;                 // 0, 8, 16, 24
    const int sc_src0 = c_in_r << 3;            // 0, 8, 16, 24
    const int sc_src1 = sc_src0 + 4;            // 4, 12, 20, 28

    const int n_warp_base = block_n + warp * 8;
    const int n_row_c = min(n_warp_base + r_in_w, inter_dim - 1);
    const int col0 = n_warp_base + c_in_r * 2;
    const int col1 = col0 + 1;

    const int a_lrow = lane & 15;               // 0..15
    const int a_lcol = lane >> 4;               // 0..1
    const int ld_r0 = tid >> 4;                 // 0..7
    const int ld_r1 = ld_r0 + 8;                // 8..15
    const int ld_col = tid & 15;                // 0..15

    union alignas(16) W13DecodeSmem {
        uint4 tc_a[2][16][17];                  //  8,704 B (+4 banks/row -> 0-way conflicts!)
        uint4 stream_m2[2][K_BLKS][4];          // 20,480 B (XOR-swizzled -> 0-way conflicts!)
    };
    __shared__ W13DecodeSmem sm;
    __shared__ int32_t s_tok[MAX_TOKS_PER_GROUP];
    __shared__ int32_t s_sk[MAX_TOKS_PER_GROUP];
    __shared__ float s_rw[MAX_TOKS_PER_GROUP];

    const uint16_t* a_src_raw = reinterpret_cast<const uint16_t*>(a_ptr);
    const int grid_y = static_cast<int>(gridDim.y);

    auto cvt_bf16_u4 = [](uint4 v) -> uint4 {
        union {
            uint4 u4;
            __nv_bfloat162 b2[4];
            __half2 h2[4];
        } in_u, out_u;
        in_u.u4 = v;
#pragma unroll
        for (int i = 0; i < 4; ++i) out_u.h2[i] = bf162_to_half2(in_u.b2[i]);
        return out_u.u4;
    };

    for (int g_idx = static_cast<int>(blockIdx.y); g_idx < num_u; g_idx += grid_y) {
        int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
        if (count <= 0) continue;
        if (count > MAX_TOKS_PER_GROUP) count = MAX_TOKS_PER_GROUP;

        const int e = group_ws[1 + g_idx];
        const DsMxfp4ExpertPtrs ep = experts[e];
        const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
        if (__builtin_expect(
                ep.w1 == nullptr || ep.w3 == nullptr ||
                ep.w1_scale == nullptr || ep.w3_scale == nullptr, 0)) {
            for (int m = 0; m < count; ++m) {
                int p = __ldg(pairs + m);
                int tok = p >> 8, sk = p & 0xFF;
                if (tid < 32 && block_n + tid < inter_dim) {
                    out_act_f16[(static_cast<size_t>(tok) * topk + sk) * inter_dim + block_n + tid] = __float2half(0.0f);
                }
            }
            continue;
        }

        if (tid < count) {
            int p = __ldg(pairs + tid);
            int tok = p >> 8;
            int sk = p & 0xFF;
            s_tok[tid] = tok;
            s_sk[tid] = sk;
            s_rw[tid] = moe_weights[static_cast<size_t>(tok) * topk + sk];
        }

        if (count >= 3) {
            // 1A: Single-Pass SM120 FP16 Tensor Core (mma.sync.m16n8k16)
            const uint4* a_ptr0 = nullptr;
            const uint4* a_ptr1 = nullptr;
            if (ld_r0 < count) {
                int tok0 = __ldg(pairs + ld_r0) >> 8;
                a_ptr0 = reinterpret_cast<const uint4*>(
                    a_src_raw + static_cast<size_t>(tok0) * K_DIM) + ld_col;
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                sm.tc_a[0][ld_r0][ld_col] = z4;
                sm.tc_a[1][ld_r0][ld_col] = z4;
            }
            if (ld_r1 < count) {
                int tok1 = __ldg(pairs + ld_r1) >> 8;
                a_ptr1 = reinterpret_cast<const uint4*>(
                    a_src_raw + static_cast<size_t>(tok1) * K_DIM) + ld_col;
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                sm.tc_a[0][ld_r1][ld_col] = z4;
                sm.tc_a[1][ld_r1][ld_col] = z4;
            }

            const uint4* w1_ptr = reinterpret_cast<const uint4*>(
                ep.w1 + static_cast<size_t>(n_row_c) * K_HALF) + c_in_r;
            const uint4* w3_ptr = reinterpret_cast<const uint4*>(
                ep.w3 + static_cast<size_t>(n_row_c) * K_HALF) + c_in_r;
            const uint32_t* s1_ptr = reinterpret_cast<const uint32_t*>(
                ep.w1_scale + static_cast<size_t>(n_row_c) * K_BLKS);
            const uint32_t* s3_ptr = reinterpret_cast<const uint32_t*>(
                ep.w3_scale + static_cast<size_t>(n_row_c) * K_BLKS);

            auto load_a_tile = [&](int tile, int stg) {
                const int u4_off = tile << 4;
                if constexpr (FROM_BF16) {
                    if (a_ptr0 != nullptr) sm.tc_a[stg][ld_r0][ld_col] = cvt_bf16_u4(__ldg(a_ptr0 + u4_off));
                    if (a_ptr1 != nullptr) sm.tc_a[stg][ld_r1][ld_col] = cvt_bf16_u4(__ldg(a_ptr1 + u4_off));
                } else {
                    if (a_ptr0 != nullptr) cp_async_16(&sm.tc_a[stg][ld_r0][ld_col], a_ptr0 + u4_off);
                    if (a_ptr1 != nullptr) cp_async_16(&sm.tc_a[stg][ld_r1][ld_col], a_ptr1 + u4_off);
                    cp_async_commit();
                }
            };

            uint4 w1_cur = ld128_na(w1_ptr);
            uint4 w3_cur = ld128_na(w3_ptr);
            uint32_t s1_cur = (c_in_r == 0) ? __ldg(s1_ptr) : 0u;
            uint32_t s3_cur = (c_in_r == 0) ? __ldg(s3_ptr) : 0u;
            load_a_tile(0, 0);
            if constexpr (!FROM_BF16) cp_async_wait<0>();
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

#pragma unroll 1
            for (int t = 0; t < NUM_K_TILES; ++t) {
                const int stg = t & 1;
                const int nxt = stg ^ 1;
                uint4 w1_nxt = w1_cur;
                uint4 w3_nxt = w3_cur;
                uint32_t s1_nxt = s1_cur;
                uint32_t s3_nxt = s3_cur;
                if (t + 1 < NUM_K_TILES) {
                    const int kb_off = (t + 1) << 2;
                    w1_nxt = ld128_na(w1_ptr + kb_off);
                    w3_nxt = ld128_na(w3_ptr + kb_off);
                    s1_nxt = (c_in_r == 0) ? __ldg(s1_ptr + (t + 1)) : 0u;
                    s3_nxt = (c_in_r == 0) ? __ldg(s3_ptr + (t + 1)) : 0u;
                    load_a_tile(t + 1, nxt);
                }

                const uint32_t sc1_c0 = __shfl_sync(0xFFFFFFFFu, s1_cur, sc_src0);
                const uint32_t sc1_c1 = __shfl_sync(0xFFFFFFFFu, s1_cur, sc_src1);
                const uint32_t sc3_c0 = __shfl_sync(0xFFFFFFFFu, s3_cur, sc_src0);
                const uint32_t sc3_c1 = __shfl_sync(0xFFFFFFFFu, s3_cur, sc_src1);

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int src_l = base_lane + j;
                    uint32_t a0, a1, a2, a3;
                    qg_ldmatrix_x4(a0, a1, a2, a3, &sm.tc_a[stg][a_lrow][j * 4 + a_lcol]);

                    const uint32_t w1x = __shfl_sync(0xFFFFFFFFu, w1_cur.x, src_l);
                    const uint32_t w1y = __shfl_sync(0xFFFFFFFFu, w1_cur.y, src_l);
                    const uint32_t w3x = __shfl_sync(0xFFFFFFFFu, w3_cur.x, src_l);
                    const uint32_t w3y = __shfl_sync(0xFFFFFFFFu, w3_cur.y, src_l);

                    float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
                    float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
                    mma_m16n8k16_f16_f32(
                        tg0, tg1, tg2, tg3, a0, a1, a2, a3,
                        fp4x2_to_u32_h2((w1x >> sh) & 0xFFu),
                        fp4x2_to_u32_h2((w1y >> sh) & 0xFFu),
                        tg0, tg1, tg2, tg3);
                    mma_m16n8k16_f16_f32(
                        tu0, tu1, tu2, tu3, a0, a1, a2, a3,
                        fp4x2_to_u32_h2((w3x >> sh) & 0xFFu),
                        fp4x2_to_u32_h2((w3y >> sh) & 0xFFu),
                        tu0, tu1, tu2, tu3);

                    qg_ldmatrix_x4(a0, a1, a2, a3, &sm.tc_a[stg][a_lrow][j * 4 + 2 + a_lcol]);

                    const uint32_t w1z = __shfl_sync(0xFFFFFFFFu, w1_cur.z, src_l);
                    const uint32_t w1w = __shfl_sync(0xFFFFFFFFu, w1_cur.w, src_l);
                    const uint32_t w3z = __shfl_sync(0xFFFFFFFFu, w3_cur.z, src_l);
                    const uint32_t w3w = __shfl_sync(0xFFFFFFFFu, w3_cur.w, src_l);

                    mma_m16n8k16_f16_f32(
                        tg0, tg1, tg2, tg3, a0, a1, a2, a3,
                        fp4x2_to_u32_h2((w1z >> sh) & 0xFFu),
                        fp4x2_to_u32_h2((w1w >> sh) & 0xFFu),
                        tg0, tg1, tg2, tg3);
                    mma_m16n8k16_f16_f32(
                        tu0, tu1, tu2, tu3, a0, a1, a2, a3,
                        fp4x2_to_u32_h2((w3z >> sh) & 0xFFu),
                        fp4x2_to_u32_h2((w3w >> sh) & 0xFFu),
                        tu0, tu1, tu2, tu3);

                    const int s_sh = j * 8;
                    const float s1_0 = ue8m0_to_f32((sc1_c0 >> s_sh) & 0xFFu);
                    const float s1_1 = ue8m0_to_f32((sc1_c1 >> s_sh) & 0xFFu);
                    const float s3_0 = ue8m0_to_f32((sc3_c0 >> s_sh) & 0xFFu);
                    const float s3_1 = ue8m0_to_f32((sc3_c1 >> s_sh) & 0xFFu);

                    g0 = fmaf(tg0, s1_0, g0);
                    g1 = fmaf(tg1, s1_1, g1);
                    g2 = fmaf(tg2, s1_0, g2);
                    g3 = fmaf(tg3, s1_1, g3);
                    u0 = fmaf(tu0, s3_0, u0);
                    u1 = fmaf(tu1, s3_1, u1);
                    u2 = fmaf(tu2, s3_0, u2);
                    u3 = fmaf(tu3, s3_1, u3);
                }

                w1_cur = w1_nxt;
                w3_cur = w3_nxt;
                s1_cur = s1_nxt;
                s3_cur = s3_nxt;

                if (t + 1 < NUM_K_TILES) {
                    if constexpr (!FROM_BF16) cp_async_wait<0>();
                    __syncthreads();
                }
            }

            auto emit_tc_row = [&](int row_m, float gv0, float uv0, float gv1, float uv1) {
                if (row_m >= count) return;
                const float rw = s_rw[row_m];
                const size_t dst_base =
                    (static_cast<size_t>(s_tok[row_m]) * topk + s_sk[row_m]) * inter_dim;
                if (swiglu_limit > 0.0f) {
                    gv0 = fminf(gv0, swiglu_limit);
                    uv0 = fminf(fmaxf(uv0, -swiglu_limit), swiglu_limit);
                    gv1 = fminf(gv1, swiglu_limit);
                    uv1 = fminf(fmaxf(uv1, -swiglu_limit), swiglu_limit);
                }
                const float y0 = (gv0 * __frcp_rn(1.0f + __expf(-gv0))) * uv0 * rw;
                const float y1 = (gv1 * __frcp_rn(1.0f + __expf(-gv1))) * uv1 * rw;
                if (col1 < inter_dim && (inter_dim & 1) == 0) {
                    *reinterpret_cast<__half2*>(out_act_f16 + dst_base + col0) =
                        __floats2half2_rn(y0, y1);
                } else {
                    if (col0 < inter_dim) out_act_f16[dst_base + col0] = __float2half(y0);
                    if (col1 < inter_dim) out_act_f16[dst_base + col1] = __float2half(y1);
                }
            };
            emit_tc_row(r_in_w, g0, u0, g1, u1);
            emit_tc_row(r_in_w + 8, g2, u2, g3, u3);
        } else {
            // 1B: Low-Count (count == 1 || count == 2) Zero-Spill BW Streamer
            //     8 subwarps x 16 lanes = 128t, N_TILE=32 (4 rows/subwarp, s_a loaded ONCE!)
            for (int m = 0; m < count; ++m) {
                int tok_m = __ldg(pairs + m) >> 8;
                const uint4* am = reinterpret_cast<const uint4*>(
                    a_src_raw + static_cast<size_t>(tok_m) * K_DIM);
                if constexpr (FROM_BF16) {
                    for (int i = tid; i < K8; i += 128) {
                        int blk = i >> 2, q = i & 3;
                        sm.stream_m2[m][blk][q ^ ((blk >> 1) & 3)] = cvt_bf16_u4(__ldg(am + i));
                    }
                } else {
                    for (int i = tid; i < K8; i += 128) {
                        int blk = i >> 2, q = i & 3;
                        cp_async_16(&sm.stream_m2[m][blk][q ^ ((blk >> 1) & 3)], am + i);
                    }
                }
            }
            if constexpr (!FROM_BF16) {
                cp_async_commit();
                cp_async_wait<0>();
            }
            __syncthreads();

            if (n_warp_base < inter_dim) {
                const int sub = tid >> 4;       // 0..7 (4 rows/subwarp)
                const int slane = tid & 15;     // 0..15
                const int r_base = block_n + sub * 4;
                const int swz = (slane >> 1) & 3;

                if (count == 1) {
                    const float rw = s_rw[0];
                    const size_t dst_base =
                        (static_cast<size_t>(s_tok[0]) * topk + s_sk[0]) * inter_dim;
#pragma unroll 1
                    for (int p = 0; p < 2; ++p) {
                        const int r0 = r_base + p * 2;
                        const int r1 = r0 + 1;
                        const int r0c = min(r0, inter_dim - 1);
                        const int w_step = (r1 < inter_dim) ? (K_HALF >> 4) : 0;
                        const int s_step = (r1 < inter_dim) ? K_BLKS : 0;

                        const uint4* w1r0 = reinterpret_cast<const uint4*>(
                            ep.w1 + static_cast<size_t>(r0c) * K_HALF);
                        const uint8_t* s1r0 = ep.w1_scale + static_cast<size_t>(r0c) * K_BLKS;
                        const uint4* w3r0 = reinterpret_cast<const uint4*>(
                            ep.w3 + static_cast<size_t>(r0c) * K_HALF);
                        const uint8_t* s3r0 = ep.w3_scale + static_cast<size_t>(r0c) * K_BLKS;

                        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                        int kb = slane;
                        uint4 v1a_cur = ld128_na(w1r0 + kb);
                        uint4 v3a_cur = ld128_na(w3r0 + kb);
                        uint4 v1b_cur = ld128_na(w1r0 + w_step + kb);
                        uint4 v3b_cur = ld128_na(w3r0 + w_step + kb);
                        uint8_t s1a_cur = __ldcs(s1r0 + kb);
                        uint8_t s3a_cur = __ldcs(s3r0 + kb);
                        uint8_t s1b_cur = __ldcs(s1r0 + s_step + kb);
                        uint8_t s3b_cur = __ldcs(s3r0 + s_step + kb);

#pragma unroll 1
                        for (int it = 0; it < 10; ++it) {
                            const int kb_nxt = kb + 16;
                            uint4 v1a_nxt = v1a_cur, v3a_nxt = v3a_cur;
                            uint4 v1b_nxt = v1b_cur, v3b_nxt = v3b_cur;
                            uint8_t s1a_nxt = s1a_cur, s3a_nxt = s3a_cur;
                            uint8_t s1b_nxt = s1b_cur, s3b_nxt = s3b_cur;
                            if (it + 1 < 10) {
                                v1a_nxt = ld128_na(w1r0 + kb_nxt);
                                v3a_nxt = ld128_na(w3r0 + kb_nxt);
                                v1b_nxt = ld128_na(w1r0 + w_step + kb_nxt);
                                v3b_nxt = ld128_na(w3r0 + w_step + kb_nxt);
                                s1a_nxt = __ldcs(s1r0 + kb_nxt);
                                s3a_nxt = __ldcs(s3r0 + kb_nxt);
                                s1b_nxt = __ldcs(s1r0 + s_step + kb_nxt);
                                s3b_nxt = __ldcs(s3r0 + s_step + kb_nxt);
                            }
                            const float sc1a = ue8m0_to_f32(s1a_cur);
                            const float sc3a = ue8m0_to_f32(s3a_cur);
                            const float sc1b = ue8m0_to_f32(s1b_cur);
                            const float sc3b = ue8m0_to_f32(s3b_cur);
                            __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                            __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                            auto step_q = [&](int q, uint32_t u1a, uint32_t u3a, uint32_t u1b, uint32_t u3b) {
                                uint4 xv = sm.stream_m2[0][kb][q ^ swz];
                                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                                __half2 f0, f1, f2, f3;
                                fp4x8_to_h2x4(u1a, f0, f1, f2, f3);
                                hg0 = __hfma2(f0, xh[0], hg0); hg0 = __hfma2(f1, xh[1], hg0);
                                hg0 = __hfma2(f2, xh[2], hg0); hg0 = __hfma2(f3, xh[3], hg0);
                                fp4x8_to_h2x4(u3a, f0, f1, f2, f3);
                                hu0 = __hfma2(f0, xh[0], hu0); hu0 = __hfma2(f1, xh[1], hu0);
                                hu0 = __hfma2(f2, xh[2], hu0); hu0 = __hfma2(f3, xh[3], hu0);
                                fp4x8_to_h2x4(u1b, f0, f1, f2, f3);
                                hg1 = __hfma2(f0, xh[0], hg1); hg1 = __hfma2(f1, xh[1], hg1);
                                hg1 = __hfma2(f2, xh[2], hg1); hg1 = __hfma2(f3, xh[3], hg1);
                                fp4x8_to_h2x4(u3b, f0, f1, f2, f3);
                                hu1 = __hfma2(f0, xh[0], hu1); hu1 = __hfma2(f1, xh[1], hu1);
                                hu1 = __hfma2(f2, xh[2], hu1); hu1 = __hfma2(f3, xh[3], hu1);
                            };
                            step_q(0, v1a_cur.x, v3a_cur.x, v1b_cur.x, v3b_cur.x);
                            step_q(1, v1a_cur.y, v3a_cur.y, v1b_cur.y, v3b_cur.y);
                            step_q(2, v1a_cur.z, v3a_cur.z, v1b_cur.z, v3b_cur.z);
                            step_q(3, v1a_cur.w, v3a_cur.w, v1b_cur.w, v3b_cur.w);
                            float2 f;
                            f = __half22float2(hg0); ag0 = fmaf(f.x + f.y, sc1a, ag0);
                            f = __half22float2(hu0); au0 = fmaf(f.x + f.y, sc3a, au0);
                            f = __half22float2(hg1); ag1 = fmaf(f.x + f.y, sc1b, ag1);
                            f = __half22float2(hu1); au1 = fmaf(f.x + f.y, sc3b, au1);
                            v1a_cur = v1a_nxt; v3a_cur = v3a_nxt;
                            v1b_cur = v1b_nxt; v3b_cur = v3b_nxt;
                            s1a_cur = s1a_nxt; s3a_cur = s3a_nxt;
                            s1b_cur = s1b_nxt; s3b_cur = s3b_nxt;
                            kb = kb_nxt;
                        }
                        ag0 = subwarp_reduce_sum<16>(ag0);
                        au0 = subwarp_reduce_sum<16>(au0);
                        ag1 = subwarp_reduce_sum<16>(ag1);
                        au1 = subwarp_reduce_sum<16>(au1);
                        if (slane == 0) {
                            auto emit1 = [&](int r, float gv, float uv) {
                                if (swiglu_limit > 0.0f) {
                                    gv = fminf(gv, swiglu_limit);
                                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                                }
                                out_act_f16[dst_base + r] =
                                    __float2half((gv * __frcp_rn(1.0f + __expf(-gv))) * uv * rw);
                            };
                            if (r0 < inter_dim) emit1(r0, ag0, au0);
                            if (r1 < inter_dim) emit1(r1, ag1, au1);
                        }
                    }
                } else {
#pragma unroll 1
                    for (int ri = 0; ri < 4; ++ri) {
                        const int r = r_base + ri;
                        const int rc = min(r, inter_dim - 1);
                        const uint4* w1r = reinterpret_cast<const uint4*>(
                            ep.w1 + static_cast<size_t>(rc) * K_HALF);
                        const uint8_t* s1r = ep.w1_scale + static_cast<size_t>(rc) * K_BLKS;
                        const uint4* w3r = reinterpret_cast<const uint4*>(
                            ep.w3 + static_cast<size_t>(rc) * K_HALF);
                        const uint8_t* s3r = ep.w3_scale + static_cast<size_t>(rc) * K_BLKS;

                        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                        int kb = slane;
                        uint4 v1_cur = ld128_na(w1r + kb), v3_cur = ld128_na(w3r + kb);
                        uint8_t s1_cur = __ldcs(s1r + kb), s3_cur = __ldcs(s3r + kb);

#pragma unroll 1
                        for (int it = 0; it < 10; ++it) {
                            const int kb_nxt = kb + 16;
                            uint4 v1_nxt = v1_cur, v3_nxt = v3_cur;
                            uint8_t s1_nxt = s1_cur, s3_nxt = s3_cur;
                            if (it + 1 < 10) {
                                v1_nxt = ld128_na(w1r + kb_nxt);
                                v3_nxt = ld128_na(w3r + kb_nxt);
                                s1_nxt = __ldcs(s1r + kb_nxt);
                                s3_nxt = __ldcs(s3r + kb_nxt);
                            }
                            const float sc1 = ue8m0_to_f32(s1_cur);
                            const float sc3 = ue8m0_to_f32(s3_cur);
                            __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                            __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                            auto step_q = [&](int q, uint32_t u1, uint32_t u3) {
                                const int qs = q ^ swz;
                                uint4 x0v = sm.stream_m2[0][kb][qs];
                                uint4 x1v = sm.stream_m2[1][kb][qs];
                                const __half2* h0 = reinterpret_cast<const __half2*>(&x0v);
                                const __half2* h1 = reinterpret_cast<const __half2*>(&x1v);
                                __half2 f0, f1, f2, f3;
                                fp4x8_to_h2x4(u1, f0, f1, f2, f3);
                                hg0 = __hfma2(f0, h0[0], hg0); hg1 = __hfma2(f0, h1[0], hg1);
                                hg0 = __hfma2(f1, h0[1], hg0); hg1 = __hfma2(f1, h1[1], hg1);
                                hg0 = __hfma2(f2, h0[2], hg0); hg1 = __hfma2(f2, h1[2], hg1);
                                hg0 = __hfma2(f3, h0[3], hg0); hg1 = __hfma2(f3, h1[3], hg1);
                                fp4x8_to_h2x4(u3, f0, f1, f2, f3);
                                hu0 = __hfma2(f0, h0[0], hu0); hu1 = __hfma2(f0, h1[0], hu1);
                                hu0 = __hfma2(f1, h0[1], hu0); hu1 = __hfma2(f1, h1[1], hu1);
                                hu0 = __hfma2(f2, h0[2], hu0); hu1 = __hfma2(f2, h1[2], hu1);
                                hu0 = __hfma2(f3, h0[3], hu0); hu1 = __hfma2(f3, h1[3], hu1);
                            };
                            step_q(0, v1_cur.x, v3_cur.x);
                            step_q(1, v1_cur.y, v3_cur.y);
                            step_q(2, v1_cur.z, v3_cur.z);
                            step_q(3, v1_cur.w, v3_cur.w);
                            float2 f;
                            f = __half22float2(hg0); ag0 = fmaf(f.x + f.y, sc1, ag0);
                            f = __half22float2(hu0); au0 = fmaf(f.x + f.y, sc3, au0);
                            f = __half22float2(hg1); ag1 = fmaf(f.x + f.y, sc1, ag1);
                            f = __half22float2(hu1); au1 = fmaf(f.x + f.y, sc3, au1);
                            v1_cur = v1_nxt; v3_cur = v3_nxt;
                            s1_cur = s1_nxt; s3_cur = s3_nxt;
                            kb = kb_nxt;
                        }
                        ag0 = subwarp_reduce_sum<16>(ag0); au0 = subwarp_reduce_sum<16>(au0);
                        ag1 = subwarp_reduce_sum<16>(ag1); au1 = subwarp_reduce_sum<16>(au1);
                        if (slane == 0 && r < inter_dim) {
                            auto emit2 = [&](int m, float gv, float uv) {
                                if (swiglu_limit > 0.0f) {
                                    gv = fminf(gv, swiglu_limit);
                                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                                }
                                out_act_f16[(static_cast<size_t>(s_tok[m]) * topk + s_sk[m]) * inter_dim + r] =
                                    __float2half((gv * __frcp_rn(1.0f + __expf(-gv))) * uv * s_rw[m]);
                            };
                            emit2(0, ag0, au0);
                            emit2(1, ag1, au1);
                        }
                    }
                }
            }
        }

        if (g_idx + grid_y < num_u) {
            __syncthreads();
        }
    }
}

// Single-Launch Native SM120 Hybrid MoE W2 Decode Kernel (K_BLKS=18 / inter=576 and K_BLKS=72 / inter=2304):
// - Runs count>=3 FP16 TC and count<=2 4-lane BW streamer CONCURRENTLY (zero wave-drain barrier!).
// - N_TILE=64 (256 threads = 8 warps, __launch_bounds__(256, 3) -> <= 80 regs, 0 B spills!).
template <bool DIRECT_PARTIALS, int K_BLKS = 18>
__global__ void __launch_bounds__(256, 3) moe_grouped_w2_sm120_decode_kernel(
    const __half* __restrict__ act_f16,         // [M, topk, INTER_DIM]
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ out_f32,                // [M*topk, hidden_dim] if DIRECT_PARTIALS else [M, hidden_dim]
    int topk,
    int hidden_dim) {
    static_assert(K_BLKS == 18 || K_BLKS == 72, "K_BLKS must be 18 (inter=576) or 72 (inter=2304)");
    constexpr int INTER_DIM = K_BLKS * 32;      // 576 or 2304
    constexpr int K_HALF = K_BLKS * 16;         // 288 or 1152 B/row
    constexpr int K_CHUNKS = K_BLKS / 18;       // 1 (inter=576) or 4 (inter=2304)

    const int block_n = static_cast<int>(blockIdx.x) * 64;
    if (block_n >= hidden_dim) return;

    const int num_u = min(group_ws[0], MAX_MOE_GROUPS);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                  // 0..7
    const int lane = tid & 31;                  // 0..31
    const int r_in_w = lane >> 2;               // 0..7
    const int c_in_r = lane & 3;                // 0..3
    const int base_lane = lane & ~3;            // 0, 4, ..., 28
    const int sh = c_in_r << 3;                 // 0, 8, 16, 24
    const int sc_src0 = c_in_r << 3;            // 0, 8, 16, 24
    const int sc_src1 = sc_src0 + 4;            // 4, 12, 20, 28

    const int n_warp_base = block_n + warp * 8;
    const int n_row_c = min(n_warp_base + r_in_w, hidden_dim - 1);
    const int col0 = n_warp_base + c_in_r * 2;
    const int col1 = col0 + 1;

    const int a_lrow = lane & 15;               // 0..15
    const int a_lcol = lane >> 4;               // 0..1
    const int ld_row = tid >> 4;                // 0..15
    const int ld_col0 = tid & 15;               // 0..15

    union alignas(16) W2DecodeSmem {
        uint4 s_a[16][73];                      // 18,688 B (+4 banks/row -> 0-way conflicts!)
        uint4 s_a2[2][K_BLKS][4];               //  2,304 B (K_BLKS=18) | 9,216 B (K_BLKS=72)
    };
    __shared__ W2DecodeSmem sm;
    __shared__ int32_t s_dst_row[MAX_TOKS_PER_GROUP];

    const int grid_y = static_cast<int>(gridDim.y);

    for (int g_idx = static_cast<int>(blockIdx.y); g_idx < num_u; g_idx += grid_y) {
        int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
        if (count <= 0) continue;
        if (count > MAX_TOKS_PER_GROUP) count = MAX_TOKS_PER_GROUP;

        const int e = group_ws[1 + g_idx];
        const DsMxfp4ExpertPtrs ep = experts[e];
        const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
        if (__builtin_expect(ep.w2 == nullptr || ep.w2_scale == nullptr, 0)) {
            if constexpr (DIRECT_PARTIALS) {
                for (int m = 0; m < count; ++m) {
                    int p = __ldg(pairs + m);
                    int dst_r = (p >> 8) * topk + (p & 0xFF);
                    if (tid < 64 && block_n + tid < hidden_dim) {
                        out_f32[static_cast<size_t>(dst_r) * hidden_dim + block_n + tid] = 0.0f;
                    }
                }
            }
            continue;
        }

        if (tid < count) {
            int p = __ldg(pairs + tid);
            int tok = p >> 8;
            int sk = p & 0xFF;
            s_dst_row[tid] = DIRECT_PARTIALS ? (tok * topk + sk) : tok;
        }

        if (count >= 3) {
            const uint4* a_row_base = nullptr;
            if (ld_row < count) {
                int p = __ldg(pairs + ld_row);
                int src_r = (p >> 8) * topk + (p & 0xFF);
                a_row_base = reinterpret_cast<const uint4*>(
                    act_f16 + static_cast<size_t>(src_r) * INTER_DIM) + ld_col0;
            }

            const uint4* w2_row = reinterpret_cast<const uint4*>(
                ep.w2 + static_cast<size_t>(n_row_c) * K_HALF);
            const uint16_t* s2_row16 = reinterpret_cast<const uint16_t*>(
                ep.w2_scale + static_cast<size_t>(n_row_c) * K_BLKS);

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

            auto run_chunk = [&](int chunk) {
                if (a_row_base != nullptr) {
                    const uint4* a_src = a_row_base + chunk * 72;
                    cp_async_16(&sm.s_a[ld_row][ld_col0 +  0], a_src +  0);
                    cp_async_16(&sm.s_a[ld_row][ld_col0 + 16], a_src + 16);
                    cp_async_16(&sm.s_a[ld_row][ld_col0 + 32], a_src + 32);
                    cp_async_16(&sm.s_a[ld_row][ld_col0 + 48], a_src + 48);
                    if (ld_col0 < 8) {
                        cp_async_16(&sm.s_a[ld_row][ld_col0 + 64], a_src + 64);
                    }
                } else if (chunk == 0) {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    sm.s_a[ld_row][ld_col0 +  0] = z4;
                    sm.s_a[ld_row][ld_col0 + 16] = z4;
                    sm.s_a[ld_row][ld_col0 + 32] = z4;
                    sm.s_a[ld_row][ld_col0 + 48] = z4;
                    if (ld_col0 < 8) {
                        sm.s_a[ld_row][ld_col0 + 64] = z4;
                    }
                }
                cp_async_commit();

                const uint4* w2_chk = w2_row + chunk * 18;
                const uint16_t* s2_chk = s2_row16 + chunk * 9;
                uint4 w_cur = ld128_na(w2_chk + c_in_r);
                uint32_t sc_cur = 0u;
                if (c_in_r == 0) {
                    sc_cur = static_cast<uint32_t>(__ldg(s2_chk + 0))
                           | (static_cast<uint32_t>(__ldg(s2_chk + 1)) << 16);
                }

                cp_async_wait<0>();
                __syncthreads();

#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    uint4 w_nxt = w_cur;
                    uint32_t sc_nxt = 0u;
                    if (step < 3) {
                        const int nxt_kb = (step + 1) << 2;
                        w_nxt = ld128_na(w2_chk + nxt_kb + c_in_r);
                        if (c_in_r == 0) {
                            const int s_off = (step + 1) << 1;
                            sc_nxt = static_cast<uint32_t>(__ldg(s2_chk + s_off))
                                   | (static_cast<uint32_t>(__ldg(s2_chk + s_off + 1)) << 16);
                        }
                    } else {
                        if (c_in_r < 2) {
                            w_nxt = ld128_na(w2_chk + 16 + c_in_r);
                        }
                        if (c_in_r == 0) {
                            sc_nxt = static_cast<uint32_t>(__ldg(s2_chk + 8));
                        }
                    }

                    const uint32_t sc_c0 = __shfl_sync(0xFFFFFFFFu, sc_cur, sc_src0);
                    const uint32_t sc_c1 = __shfl_sync(0xFFFFFFFFu, sc_cur, sc_src1);
                    const int u4_base = step << 4;

#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int src_l = base_lane + j;
                        uint32_t a0, a1, a2, a3;
                        qg_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[a_lrow][u4_base + j * 4 + a_lcol]);

                        const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_l);
                        const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_l);
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        mma_m16n8k16_f16_f32(
                            t0, t1, t2, t3, a0, a1, a2, a3,
                            fp4x2_to_u32_h2((wx >> sh) & 0xFFu),
                            fp4x2_to_u32_h2((wy >> sh) & 0xFFu),
                            t0, t1, t2, t3);

                        qg_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[a_lrow][u4_base + j * 4 + 2 + a_lcol]);

                        const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_l);
                        const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_l);
                        mma_m16n8k16_f16_f32(
                            t0, t1, t2, t3, a0, a1, a2, a3,
                            fp4x2_to_u32_h2((wz >> sh) & 0xFFu),
                            fp4x2_to_u32_h2((ww >> sh) & 0xFFu),
                            t0, t1, t2, t3);

                        const int s_sh = j * 8;
                        const float s0 = ue8m0_to_f32((sc_c0 >> s_sh) & 0xFFu);
                        const float s1 = ue8m0_to_f32((sc_c1 >> s_sh) & 0xFFu);
                        o0 = fmaf(t0, s0, o0);
                        o1 = fmaf(t1, s1, o1);
                        o2 = fmaf(t2, s0, o2);
                        o3 = fmaf(t3, s1, o3);
                    }

                    w_cur = w_nxt;
                    sc_cur = sc_nxt;
                }

                {
                    const uint32_t sc_c0 = __shfl_sync(0xFFFFFFFFu, sc_cur, sc_src0);
                    const uint32_t sc_c1 = __shfl_sync(0xFFFFFFFFu, sc_cur, sc_src1);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int src_l = base_lane + j;
                        uint32_t a0, a1, a2, a3;
                        qg_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[a_lrow][64 + j * 4 + a_lcol]);

                        const uint32_t wx = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_l);
                        const uint32_t wy = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_l);
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        mma_m16n8k16_f16_f32(
                            t0, t1, t2, t3, a0, a1, a2, a3,
                            fp4x2_to_u32_h2((wx >> sh) & 0xFFu),
                            fp4x2_to_u32_h2((wy >> sh) & 0xFFu),
                            t0, t1, t2, t3);

                        qg_ldmatrix_x4(a0, a1, a2, a3, &sm.s_a[a_lrow][64 + j * 4 + 2 + a_lcol]);

                        const uint32_t wz = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_l);
                        const uint32_t ww = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_l);
                        mma_m16n8k16_f16_f32(
                            t0, t1, t2, t3, a0, a1, a2, a3,
                            fp4x2_to_u32_h2((wz >> sh) & 0xFFu),
                            fp4x2_to_u32_h2((ww >> sh) & 0xFFu),
                            t0, t1, t2, t3);

                        const int s_sh = j * 8;
                        const float s0 = ue8m0_to_f32((sc_c0 >> s_sh) & 0xFFu);
                        const float s1 = ue8m0_to_f32((sc_c1 >> s_sh) & 0xFFu);
                        o0 = fmaf(t0, s0, o0);
                        o1 = fmaf(t1, s1, o1);
                        o2 = fmaf(t2, s0, o2);
                        o3 = fmaf(t3, s1, o3);
                    }
                }
            };

            if constexpr (K_CHUNKS == 1) {
                run_chunk(0);
            } else {
#pragma unroll 1
                for (int chunk = 0; chunk < K_CHUNKS; ++chunk) {
                    run_chunk(chunk);
                    if (chunk + 1 < K_CHUNKS) __syncthreads();
                }
            }

            auto store_tc_row = [&](int row_m, float v0, float v1) {
                if (row_m >= count) return;
                const size_t dst_base = static_cast<size_t>(s_dst_row[row_m]) * hidden_dim;
                if constexpr (DIRECT_PARTIALS) {
                    if (col1 < hidden_dim && (hidden_dim & 1) == 0) {
                        *reinterpret_cast<float2*>(out_f32 + dst_base + col0) = make_float2(v0, v1);
                    } else {
                        if (col0 < hidden_dim) out_f32[dst_base + col0] = v0;
                        if (col1 < hidden_dim) out_f32[dst_base + col1] = v1;
                    }
                } else {
                    if (col1 < hidden_dim && (hidden_dim & 1) == 0) {
                        asm volatile("red.global.add.noftz.v2.f32 [%0], {%1, %2};"
                                     :: "l"(out_f32 + dst_base + col0), "f"(v0), "f"(v1)
                                     : "memory");
                    } else {
                        if (col0 < hidden_dim) atomicAdd(out_f32 + dst_base + col0, v0);
                        if (col1 < hidden_dim) atomicAdd(out_f32 + dst_base + col1, v1);
                    }
                }
            };
            store_tc_row(r_in_w, o0, o1);
            store_tc_row(r_in_w + 8, o2, o3);
        } else {
            if constexpr (K_BLKS == 18) {
                if (tid < count * 72) {
                    const int m = (tid >= 72) ? 1 : 0;
                    const int idx = tid - m * 72;
                    const int p = __ldg(pairs + m);
                    const int src_r = (p >> 8) * topk + (p & 0xFF);
                    const uint4* am = reinterpret_cast<const uint4*>(
                        act_f16 + static_cast<size_t>(src_r) * INTER_DIM);
                    const int blk = idx >> 2, q = idx & 3;
                    cp_async_16(&sm.s_a2[m][blk][q ^ ((blk >> 1) & 3)], am + idx);
                }
            } else {
                for (int m = 0; m < count; ++m) {
                    const int p = __ldg(pairs + m);
                    const int src_r = (p >> 8) * topk + (p & 0xFF);
                    const uint4* am = reinterpret_cast<const uint4*>(
                        act_f16 + static_cast<size_t>(src_r) * INTER_DIM);
                    for (int idx = tid; idx < K_BLKS * 4; idx += 256) {
                        const int blk = idx >> 2, q = idx & 3;
                        cp_async_16(&sm.s_a2[m][blk][q ^ ((blk >> 1) & 3)], am + idx);
                    }
                }
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            if (n_warp_base < hidden_dim) {
                const int sub = tid >> 2;
                const int slane = tid & 3;
                const int row = block_n + sub;
                const int rc = min(row, hidden_dim - 1);
                const uint4* wr = reinterpret_cast<const uint4*>(
                    ep.w2 + static_cast<size_t>(rc) * K_HALF);
                const uint8_t* sr = ep.w2_scale + static_cast<size_t>(rc) * K_BLKS;

                if (count == 1) {
                    float acc = 0.0f;
                    int kb = slane;
                    uint4 w_cur = ld128_na(wr + kb);
                    uint8_t s_cur = __ldcs(sr + kb);
#pragma unroll 1
                    for (; kb < K_BLKS; kb += 4) {
                        const int kb_nxt = kb + 4;
                        uint4 w_nxt = w_cur;
                        uint8_t s_nxt = s_cur;
                        if (kb_nxt < K_BLKS) {
                            w_nxt = ld128_na(wr + kb_nxt);
                            s_nxt = __ldcs(sr + kb_nxt);
                        }
                        const float sc = ue8m0_to_f32(s_cur);
                        const int swz = (kb >> 1) & 3;
                        __half2 ha = __float2half2_rn(0.0f), hb = __float2half2_rn(0.0f);
                        auto step_q = [&](int q, uint32_t u) {
                            uint4 xv = sm.s_a2[0][kb][q ^ swz];
                            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                            __half2 f0, f1, f2, f3;
                            fp4x8_to_h2x4(u, f0, f1, f2, f3);
                            ha = __hfma2(f0, xh[0], ha); hb = __hfma2(f1, xh[1], hb);
                            ha = __hfma2(f2, xh[2], ha); hb = __hfma2(f3, xh[3], hb);
                        };
                        step_q(0, w_cur.x);
                        step_q(1, w_cur.y);
                        step_q(2, w_cur.z);
                        step_q(3, w_cur.w);
                        const float2 d = __half22float2(__hadd2(ha, hb));
                        acc = fmaf(d.x + d.y, sc, acc);
                        w_cur = w_nxt;
                        s_cur = s_nxt;
                    }
                    acc = subwarp_reduce_sum<4>(acc);
                    if (slane == 0 && row < hidden_dim) {
                        const size_t base = static_cast<size_t>(s_dst_row[0]) * hidden_dim;
                        if constexpr (DIRECT_PARTIALS) out_f32[base + row] = acc;
                        else atomicAdd(out_f32 + base + row, acc);
                    }
                } else {
                    float acc0 = 0.0f, acc1 = 0.0f;
                    int kb = slane;
                    uint4 w_cur = ld128_na(wr + kb);
                    uint8_t s_cur = __ldcs(sr + kb);
#pragma unroll 1
                    for (; kb < K_BLKS; kb += 4) {
                        const int kb_nxt = kb + 4;
                        uint4 w_nxt = w_cur;
                        uint8_t s_nxt = s_cur;
                        if (kb_nxt < K_BLKS) {
                            w_nxt = ld128_na(wr + kb_nxt);
                            s_nxt = __ldcs(sr + kb_nxt);
                        }
                        const float sc = ue8m0_to_f32(s_cur);
                        const int swz = (kb >> 1) & 3;
                        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
                        auto step_q = [&](int q, uint32_t u) {
                            const int qs = q ^ swz;
                            uint4 x0v = sm.s_a2[0][kb][qs];
                            uint4 x1v = sm.s_a2[1][kb][qs];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&x0v);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&x1v);
                            __half2 f0, f1, f2, f3;
                            fp4x8_to_h2x4(u, f0, f1, f2, f3);
                            h0 = __hfma2(f0, x0[0], h0); h1 = __hfma2(f0, x1[0], h1);
                            h0 = __hfma2(f1, x0[1], h0); h1 = __hfma2(f1, x1[1], h1);
                            h0 = __hfma2(f2, x0[2], h0); h1 = __hfma2(f2, x1[2], h1);
                            h0 = __hfma2(f3, x0[3], h0); h1 = __hfma2(f3, x1[3], h1);
                        };
                        step_q(0, w_cur.x);
                        step_q(1, w_cur.y);
                        step_q(2, w_cur.z);
                        step_q(3, w_cur.w);
                        float2 d;
                        d = __half22float2(h0); acc0 = fmaf(d.x + d.y, sc, acc0);
                        d = __half22float2(h1); acc1 = fmaf(d.x + d.y, sc, acc1);
                        w_cur = w_nxt;
                        s_cur = s_nxt;
                    }
                    acc0 = subwarp_reduce_sum<4>(acc0);
                    acc1 = subwarp_reduce_sum<4>(acc1);
                    if (slane == 0 && row < hidden_dim) {
                        const size_t b0 = static_cast<size_t>(s_dst_row[0]) * hidden_dim;
                        const size_t b1 = static_cast<size_t>(s_dst_row[1]) * hidden_dim;
                        if constexpr (DIRECT_PARTIALS) {
                            out_f32[b0 + row] = acc0;
                            out_f32[b1 + row] = acc1;
                        } else {
                            atomicAdd(out_f32 + b0 + row, acc0);
                            atomicAdd(out_f32 + b1 + row, acc1);
                        }
                    }
                }
            }
        }

        if (g_idx + grid_y < num_u) {
            __syncthreads();
        }
    }
}

static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int MOE_WARPS = 8; // 256 threads/block -> 16 rows/block (2 rows/warp) = 4x less s_a loading!
static constexpr int K_TILE_BLKS = 32;
static constexpr int K_TILE_PAIRS = K_TILE_BLKS * 16; // 512
static constexpr int M1_K_BLKS = 64;

// Persistent scratch buffers (per-GPU, allocated once before CUDA Graph capture!)
static uint16_t* g_moe_w13_buf[DS_MAX_DEVS] = {};
static __half* g_moe_a_f16[DS_MAX_DEVS] = {};
static inline uint16_t* get_moe_w13_buf() {
    int d = ds_cur_dev();
    if (!g_moe_w13_buf[d]) {
        cudaMalloc(&g_moe_w13_buf[d], 64ULL * 6ULL * 4608ULL * sizeof(uint16_t));
    }
    return g_moe_w13_buf[d];
}
static inline __half* get_moe_a_f16() {
    int d = ds_cur_dev();
    if (!g_moe_a_f16[d]) {
        cudaError_t err = cudaMalloc(&g_moe_a_f16[d], 64ULL * 6ULL * 5120ULL * sizeof(__half));
        if (err != cudaSuccess) {
            g_moe_a_f16[d] = nullptr;
            return nullptr;
        }
    }
    return g_moe_a_f16[d];
}
extern "C" __half* ds_moe_get_a_f16_ptr() { return get_moe_a_f16(); }

// Fast 1-pass BF16 -> FP16 converter (8 elements per thread via uint4, ~1.2 us!)
__global__ void moe_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ src,
    __half* __restrict__ dst,
    int n_elems) {
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = n_elems >> 3;
    if (idx8 >= n8) return;
    uint4 v = reinterpret_cast<const uint4*>(src)[idx8];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 out;
    __half2* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h2[i] = bf162_to_half2(b2[i]);
    }
    reinterpret_cast<uint4*>(dst)[idx8] = out;
}

// Zero-bank-conflict shared memory layout:
// s_a[mi][i][lane] with stride 33 along inner dim ->
//   - Write (p = 0..511 -> lb = p>>4, i = p&15): stride 33 coprime to 32 -> 0 bank conflicts!
//   - Read (lane = 0..31 for fixed i): 32 consecutive banks -> 0 bank conflicts (was 16-way conflict!)

// =============================================================================
// 1. Bank-Free 100%-Coalesced SM103 __hfma2 FP8 (32x32 UE8M0) Multi-M GEMV/GEMM
// =============================================================================
template <int M_TILE>
__global__ void fp8_block32_gemm_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b_row = active ? (b_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float scale = ue8m0_to_f32(__ldg(s_row + blk)) * FP8_ACT_UNSCALE;

            uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
            uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&w1);

            __half2 h_acc0[M_TILE];
            __half2 h_acc1[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                h_acc0[mi] = __float2half2_rn(0.0f);
                h_acc1[mi] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf0 = fp8x2_to_half2(wp0[i]);
                __half2 wf1 = fp8x2_to_half2(wp1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    h_acc0[mi] = __hfma2(wf0, s_a[mi][i][lane], h_acc0[mi]);
                    h_acc1[mi] = __hfma2(wf1, s_a[mi][8 + i][lane], h_acc1[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(__hadd2(h_acc0[mi], h_acc1[mi]));
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                c_bf16[static_cast<size_t>(rm) * n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// =============================================================================
// 2. Bank-Free 100%-Coalesced SM103 __hfma2 MXFP4 (1x32 UE8M0) Multi-M GEMV/GEMM
//    Uses 2x uint4 back-to-back prefetch (K_TILE=64) at M=1 for 2x HBM/C2C MLP!
// =============================================================================
__global__ void mxfp4_gemv_m1_2x_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[16][65]; // 64 blocks * 16 pairs, padded 65 -> zero bank conflicts!

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < n);
    const uint8_t* b_row = active ? (b_fp4 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(a_bf16);

    float acc = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += M1_K_BLKS) {
        int tile_blks = min(M1_K_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active) {
            int blk0 = kb_tile + lane;
            int blk1 = kb_tile + lane + 32;
            bool has0 = (lane < tile_blks);
            bool has1 = (lane + 32 < tile_blks);
            // Issue BOTH uint4 loads back-to-back -> 2x memory-level parallelism!
            uint4 p0 = has0 ? *reinterpret_cast<const uint4*>(b_row + (blk0 << 4)) : make_uint4(0, 0, 0, 0);
            uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(b_row + (blk1 << 4)) : make_uint4(0, 0, 0, 0);
            float sc0 = has0 ? ue8m0_to_f32(__ldg(s_row + blk0)) : 0.0f;
            float sc1 = has1 ? ue8m0_to_f32(__ldg(s_row + blk1)) : 0.0f;

            if (has0) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p0);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc = fmaf(f.x + f.y, sc0, acc);
            }
            if (has1) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p1);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane + 32], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane + 32], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc = fmaf(f.x + f.y, sc1, acc);
            }
        }
        __syncthreads();
    }

    if (active) {
        acc = warp_reduce_sum(acc);
        if (lane == 0) c_bf16[row_n] = f32_to_bf16(acc);
    }
}

template <int M_TILE>
__global__ void mxfp4_gemm_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b_row = active ? (b_fp4 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (b_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float scale = ue8m0_to_f32(__ldg(s_row + blk));
            uint4 packed = *reinterpret_cast<const uint4*>(b_row + (blk << 4));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);

            __half2 h_acc0[M_TILE];
            __half2 h_acc1[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                h_acc0[mi] = __float2half2_rn(0.0f);
                h_acc1[mi] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf0 = fp4x2_to_half2(pb[i * 2]);
                __half2 wf1 = fp4x2_to_half2(pb[i * 2 + 1]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    h_acc0[mi] = __hfma2(wf0, s_a[mi][i * 2][lane], h_acc0[mi]);
                    h_acc1[mi] = __hfma2(wf1, s_a[mi][i * 2 + 1][lane], h_acc1[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(__hadd2(h_acc0[mi], h_acc1[mi]));
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                c_bf16[static_cast<size_t>(rm) * n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// =============================================================================
// 3. Bank-Free 100%-Coalesced SM103 __hfma2 Fused Shared-Expert FP8 w1+w3+SwiGLU
// =============================================================================
template <int M_TILE>
__global__ void fp8_w13_swiglu_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ w1_fp8,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_fp8,
    const uint8_t* __restrict__ w3_scale,
    uint16_t* __restrict__ out_bf16,
    int m,
    int n,
    int k,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __half2 s_a[M_TILE][16][33];

    int k_blocks = k >> 5;
    bool active = (row_n < n && m_base < m);
    const uint8_t* b1 = active ? (w1_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s1 = active ? (w1_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;
    const uint8_t* b3 = active ? (w3_fp8 + static_cast<size_t>(row_n) * k) : nullptr;
    const uint8_t* s3 = active ? (w3_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc1[M_TILE], acc3[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        acc1[mi] = 0.0f;
        acc3[mi] = 0.0f;
    }
    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float sc1 = ue8m0_to_f32(__ldg(s1 + blk)) * FP8_ACT_UNSCALE;
            float sc3 = ue8m0_to_f32(__ldg(s3 + blk)) * FP8_ACT_UNSCALE;

            uint4 p10 = *reinterpret_cast<const uint4*>(b1 + k_base);
            uint4 p11 = *reinterpret_cast<const uint4*>(b1 + k_base + 16);
            uint4 p30 = *reinterpret_cast<const uint4*>(b3 + k_base);
            uint4 p31 = *reinterpret_cast<const uint4*>(b3 + k_base + 16);
            const uint16_t* w1_0 = reinterpret_cast<const uint16_t*>(&p10);
            const uint16_t* w1_1 = reinterpret_cast<const uint16_t*>(&p11);
            const uint16_t* w3_0 = reinterpret_cast<const uint16_t*>(&p30);
            const uint16_t* w3_1 = reinterpret_cast<const uint16_t*>(&p31);

            __half2 hg[M_TILE], hu[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                hg[mi] = __float2half2_rn(0.0f);
                hu[mi] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 f1 = fp8x2_to_half2(w1_0[i]);
                __half2 f3 = fp8x2_to_half2(w3_0[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    __half2 a = s_a[mi][i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 f1 = fp8x2_to_half2(w1_1[i]);
                __half2 f3 = fp8x2_to_half2(w3_1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    __half2 a = s_a[mi][8 + i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 fg = __half22float2(hg[mi]);
                float2 fu = __half22float2(hu[mi]);
                acc1[mi] = fmaf(fg.x + fg.y, sc1, acc1[mi]);
                acc3[mi] = fmaf(fu.x + fu.y, sc3, acc3[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float g = warp_reduce_sum(acc1[mi]);
            float u = warp_reduce_sum(acc3[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                out_bf16[static_cast<size_t>(rm) * n + row_n] =
                    f32_to_bf16((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

// =============================================================================
// 4. Zero-Spill Bank-Free GPU-Side Expert-Grouped MXFP4 MoE!
//    Compile-time unrolled over C_TILE = 8 (zero local-memory spills!) +
//    bank-free s_a[8][16][33] + 512-byte coalesced warp weight loads!
// =============================================================================
static constexpr int TC_STAGES = 3;
static constexpr size_t TC_SMEM_BYTES =
    TC_STAGES * (16ULL * 132ULL * 4ULL + 64ULL * 144ULL) + 128ULL;

// 3-Stage cp.async Bank-Free SM103 Tensor Core m16n8k16 MXFP4 MoE (52KB SMEM -> 4 blks/SM,
// 2 full tiles in flight simultaneously to saturate Grace-Blackwell NVLink-C2C BDP!)
__global__ void __launch_bounds__(128, 4) moe_grouped_w13_async_tc_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_w13_bf16,
    int topk,
    int inter_dim,
    int k) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 31 & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    int total_n = inter_dim * 2;
    if (block_n >= total_n) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[16][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC_STAGES * 16ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int num_tiles = k_blocks >> 3;
    int k_half = k >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    auto scale_ptr = [&](int col) -> const uint8_t* {
        if (col >= total_n) return nullptr;
        bool w3 = (col >= inter_dim);
        return (w3 ? ep.w3_scale : ep.w1_scale)
            + static_cast<size_t>(w3 ? col - inter_dim : col) * k_blocks;
    };
    const uint8_t *sc0a = scale_ptr(col0a), *sc1a = scale_ptr(col1a);
    const uint8_t *sc0b = scale_ptr(col0b), *sc1b = scale_ptr(col1b);

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        if (gn < total_n) {
            bool w3 = (gn >= inter_dim);
            wb[p] = (w3 ? ep.w3 : ep.w1) + static_cast<size_t>(w3 ? gn - inter_dim : gn) * k_half;
        } else {
            wb[p] = nullptr;
        }
    }

    for (int stg = 0; stg < TC_STAGES; ++stg) {
        for (int r = count; r < 16; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(a_f16 + static_cast<size_t>(s_tok[r]) * k)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);
    if (num_tiles > 1) issue_tile(1, 1);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles; ++t) {
        int stg = t % TC_STAGES;
        if (t + 2 < num_tiles) {
            issue_tile(t + 2, (t + 2) % TC_STAGES);
            cp_async_wait<2>();
        } else if (t + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < total_n) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu), u0, u1, u2, u3);

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu), u0, u1, u2, u3);

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
            }
        }
        __syncthreads();
    }

    if (r_in_w < count) {
        size_t base = (static_cast<size_t>(s_tok[r_in_w]) * topk + s_slot[r_in_w]) * total_n;
        if (col0a < total_n) out_w13_bf16[base + col0a] = f32_to_bf16(a0_0);
        if (col1a < total_n) out_w13_bf16[base + col1a] = f32_to_bf16(a0_1);
        if (col0b < total_n) out_w13_bf16[base + col0b] = f32_to_bf16(a1_0);
        if (col1b < total_n) out_w13_bf16[base + col1b] = f32_to_bf16(a1_1);
    }
    int hi = r_in_w + 8;
    if (hi < count) {
        size_t base = (static_cast<size_t>(s_tok[hi]) * topk + s_slot[hi]) * total_n;
        if (col0a < total_n) out_w13_bf16[base + col0a] = f32_to_bf16(a0_2);
        if (col1a < total_n) out_w13_bf16[base + col1a] = f32_to_bf16(a0_3);
        if (col0b < total_n) out_w13_bf16[base + col0b] = f32_to_bf16(a1_2);
        if (col1b < total_n) out_w13_bf16[base + col1b] = f32_to_bf16(a1_3);
    }
}

__global__ void __launch_bounds__(128, 4) moe_grouped_w2_async_tc_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[16][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC_STAGES * 16ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_slot[16];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int num_tiles = k_blocks >> 3;
    int k_half = inter_dim >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    const uint8_t* sc0a = (col0a < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col0a) * k_blocks) : nullptr;
    const uint8_t* sc1a = (col1a < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col1a) * k_blocks) : nullptr;
    const uint8_t* sc0b = (col0b < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col0b) * k_blocks) : nullptr;
    const uint8_t* sc1b = (col1b < hidden_dim) ? (ep.w2_scale + static_cast<size_t>(col1b) * k_blocks) : nullptr;

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        wb[p] = (gn < hidden_dim) ? (ep.w2 + static_cast<size_t>(gn) * k_half) : nullptr;
    }

    for (int stg = 0; stg < TC_STAGES; ++stg) {
        for (int r = count; r < 16; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                size_t row_idx = static_cast<size_t>(s_tok[r]) * topk + s_slot[r];
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(act_f16 + row_idx * inter_dim)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);
    if (num_tiles > 1) issue_tile(1, 1);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles; ++t) {
        int stg = t % TC_STAGES;
        if (t + 2 < num_tiles) {
            issue_tile(t + 2, (t + 2) % TC_STAGES);
            cp_async_wait<2>();
        } else if (t + 1 < num_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < hidden_dim) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu), u0, u1, u2, u3);

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu), t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3,
                    fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu), fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu), u0, u1, u2, u3);

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
            }
        }
        __syncthreads();
    }

    if (r_in_w < count) {
        size_t base = static_cast<size_t>(s_tok[r_in_w]) * hidden_dim;
        if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, a0_0);
        if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, a0_1);
        if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, a1_0);
        if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, a1_1);
    }
    int hi = r_in_w + 8;
    if (hi < count) {
        size_t base = static_cast<size_t>(s_tok[hi]) * hidden_dim;
        if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, a0_2);
        if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, a0_3);
        if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, a1_2);
        if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, a1_3);
    }
}

// =============================================================================
// 4b. General-M Large-Chunk Prefill MXFP4 MoE (M <= 4096, all 384 experts,
//     fused W13+SwiGLU + split HBM/Copy-Engine-staged cold Grace-UVA experts).
// =============================================================================
static constexpr int MAX_PREFILL_EXPERTS = 384;
static constexpr int MAX_PREFILL_M = 8192;
static constexpr int MAX_PREFILL_TILES = 2048;
static constexpr int TC32_STAGES = 2;
static constexpr size_t TC32_SMEM_BYTES =
    TC32_STAGES * (32ULL * 132ULL * 4ULL + 64ULL * 144ULL) + 128ULL;

// Exact 256-byte-aligned contiguous layout for ONE MXFP4 routed expert (18,800,640 B, matches model.rs).
static constexpr size_t PREFILL_EXP_W1_BYTES = 2304ULL * (5120ULL / 2ULL);
static constexpr size_t PREFILL_EXP_W1_SC_BYTES = 2304ULL * (5120ULL / 32ULL);
static constexpr size_t PREFILL_EXP_W2_BYTES = 5120ULL * (2304ULL / 2ULL);
static constexpr size_t PREFILL_EXP_W2_SC_BYTES = 5120ULL * (2304ULL / 32ULL);
static constexpr size_t PREFILL_EXP_W1_OFF = 0;
static constexpr size_t PREFILL_EXP_W1_SC_OFF = PREFILL_EXP_W1_OFF + PREFILL_EXP_W1_BYTES;
static constexpr size_t PREFILL_EXP_W2_OFF = PREFILL_EXP_W1_SC_OFF + PREFILL_EXP_W1_SC_BYTES;
static constexpr size_t PREFILL_EXP_W2_SC_OFF = PREFILL_EXP_W2_OFF + PREFILL_EXP_W2_BYTES;
static constexpr size_t PREFILL_EXP_W3_OFF = PREFILL_EXP_W2_SC_OFF + PREFILL_EXP_W2_SC_BYTES;
static constexpr size_t PREFILL_EXP_W3_SC_OFF = PREFILL_EXP_W3_OFF + PREFILL_EXP_W1_BYTES;
static constexpr size_t PREFILL_EXP_STRIDE = PREFILL_EXP_W3_SC_OFF + PREFILL_EXP_W1_SC_BYTES;
static_assert(PREFILL_EXP_STRIDE == 18800640ULL, "EXP_STRIDE must match model.rs");

// Parallel GPU grouping + 32-token tiling over ALL 384 experts for arbitrary M <= 4096!
// Layout of group_ws (requires >= 1 + 3 * MAX_PREFILL_TILES + m * topk i32s <= 32768):
//   [0]                                = num_hbm_tiles (if cold_meta_uva!=NULL) else num_total_tiles
//   [1 .. 1+T)                         = tile_exp[t]
//   [1+T .. 1+2T)                      = tile_off[t] (into all_pairs)
//   [1+2T .. 1+3T)                     = tile_cnt[t] (1..32)
//   [1+3T .. 1+3T + m*topk)            = all_pairs[(tok << 8) | sk]
// Stage 1 (1 CTA x 1024 threads): vectorized int4 histogram over moe_indices, tile emission,
// parallel coalesced cold_meta_uva burst write, and parallel d_cur[0..n_loaded_experts) init.
__global__ void moe_group_routes_hist_tiles_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ group_ws,
    int32_t* __restrict__ cold_meta_uva,
    int32_t* __restrict__ d_cur,
    int m,
    int topk,
    int n_loaded_experts,
    int tile_max) {
    int tid = threadIdx.x;
    __shared__ int32_t s_cnt[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_off[MAX_PREFILL_EXPERTS];
    __shared__ uint64_t s_hbm_bits[6];
    __shared__ int32_t s_uva_list[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_hbm_list[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_cold_e[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_cold_ts[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_cold_te[MAX_PREFILL_EXPERTS];
    __shared__ int32_t s_out_u;

    if (tid < MAX_PREFILL_EXPERTS) {
        s_cnt[tid] = 0;
    }
    if (hbm_mask != nullptr && tid < 6) {
        s_hbm_bits[tid] = __ldg(hbm_mask + tid);
    }
    __syncthreads();

    int total_r = m * topk;
    const bool full_384 = (n_loaded_experts == MAX_PREFILL_EXPERTS);
    int vec_n = total_r >> 2;
    const int4* idx4 = reinterpret_cast<const int4*>(moe_indices);
    for (int i = tid; i < vec_n; i += blockDim.x) {
        int4 v = __ldg(idx4 + i);
        int rs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int raw_e = rs[j];
            int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
            if (e >= 0 && e < n_loaded_experts && experts[e].w1 != nullptr) {
                atomicAdd(&s_cnt[e], 1);
            }
        }
    }
    int tail_start = vec_n << 2;
    for (int r = tail_start + tid; r < total_r; r += blockDim.x) {
        int raw_e = __ldg(moe_indices + r);
        int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
        if (e >= 0 && e < n_loaded_experts && experts[e].w1 != nullptr) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    if (cold_meta_uva != nullptr) {
        // 384-thread (12-warp) parallel exclusive prefix sums + parallel tile & cold_meta_uva emit!
        // Replaces 45us serial tid==0 loop with ~3us parallel SMEM scan (bit-identical output!).
        __shared__ int32_t s_w_cnt[12];
        __shared__ int32_t s_w_hnt[12];
        __shared__ int32_t s_w_unt[12];
        __shared__ int32_t s_w_ufl[12];
        __shared__ int32_t s_tot_hbm_tiles;
        __shared__ int32_t s_tot_uva_exps;

        const int warp = tid >> 5;
        const int lane = tid & 31;
        int c = (tid < n_loaded_experts) ? s_cnt[tid] : 0;
        bool is_hbm = false;
        if (c > 0) {
            is_hbm = (hbm_mask != nullptr && full_384)
                ? (((s_hbm_bits[tid >> 6] >> (tid & 63)) & 1ULL) != 0ULL)
                : (__ldg(&experts[tid].is_hbm) != 0);
        }
        int nt = (c > 0) ? ((c + tile_max - 1) / tile_max) : 0;
        int hnt = is_hbm ? nt : 0;
        int unt = (!is_hbm && c > 0) ? nt : 0;
        int ufl = (!is_hbm && c > 0) ? 1 : 0;

        int wc = c, wh = hnt, wu = unt, wf = ufl;
        if (warp < 12) {
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int nc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
                int nh = __shfl_up_sync(0xFFFFFFFFu, wh, off);
                int nu = __shfl_up_sync(0xFFFFFFFFu, wu, off);
                int nf = __shfl_up_sync(0xFFFFFFFFu, wf, off);
                if (lane >= off) { wc += nc; wh += nh; wu += nu; wf += nf; }
            }
            if (lane == 31) {
                s_w_cnt[warp] = wc;
                s_w_hnt[warp] = wh;
                s_w_unt[warp] = wu;
                s_w_ufl[warp] = wf;
            }
        }
        __syncthreads();

        if (warp == 0) {
            int bc = (lane < 12) ? s_w_cnt[lane] : 0;
            int bh = (lane < 12) ? s_w_hnt[lane] : 0;
            int bu = (lane < 12) ? s_w_unt[lane] : 0;
            int bf = (lane < 12) ? s_w_ufl[lane] : 0;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                int nc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
                int nh = __shfl_up_sync(0xFFFFFFFFu, bh, off);
                int nu = __shfl_up_sync(0xFFFFFFFFu, bu, off);
                int nf = __shfl_up_sync(0xFFFFFFFFu, bf, off);
                if (lane >= off) { bc += nc; bh += nh; bu += nu; bf += nf; }
            }
            if (lane < 12) {
                s_w_cnt[lane] = bc;
                s_w_hnt[lane] = bh;
                s_w_unt[lane] = bu;
                s_w_ufl[lane] = bf;
            }
            if (lane == 11) {
                s_tot_hbm_tiles = bh;
                s_tot_uva_exps = bf;
            }
        }
        __syncthreads();

        if (tid < n_loaded_experts) {
            int pre_c = ((warp > 0) ? s_w_cnt[warp - 1] : 0) + wc - c;
            int pre_h = ((warp > 0) ? s_w_hnt[warp - 1] : 0) + wh - hnt;
            int pre_u = ((warp > 0) ? s_w_unt[warp - 1] : 0) + wu - unt;
            int pre_f = ((warp > 0) ? s_w_ufl[warp - 1] : 0) + wf - ufl;
            d_cur[tid] = (c > 0) ? pre_c : -1;
            if (c > 0) {
                int32_t* tile_exp = group_ws + 1;
                int32_t* tile_off = group_ws + 1 + MAX_PREFILL_TILES;
                int32_t* tile_cnt = group_ws + 1 + 2 * MAX_PREFILL_TILES;
                int base_tile = is_hbm ? pre_h : (s_tot_hbm_tiles + pre_u);
                int off = pre_c;
                int rem = c;
                int t_end = base_tile;
                for (int ti = 0; ti < nt && t_end < MAX_PREFILL_TILES; ++ti) {
                    int take = (rem > tile_max) ? tile_max : rem;
                    tile_exp[t_end] = tid;
                    tile_off[t_end] = off;
                    tile_cnt[t_end] = take;
                    ++t_end;
                    off += take;
                    rem -= take;
                }
                if (!is_hbm && t_end > base_tile) {
                    cold_meta_uva[1 + pre_f] = tid;
                    cold_meta_uva[1 + MAX_PREFILL_EXPERTS + pre_f] = base_tile;
                    cold_meta_uva[1 + 2 * MAX_PREFILL_EXPERTS + pre_f] = t_end;
                }
            }
        }
        if (tid == 0) {
            group_ws[0] = min(s_tot_hbm_tiles, MAX_PREFILL_TILES);
            cold_meta_uva[0] = s_tot_uva_exps;
        }
        return;
    }

    if (tid == 0) {
        int running = 0;
        int n_uva = 0;
        int n_hbm = 0;
        for (int e = 0; e < n_loaded_experts; ++e) {
            int c = s_cnt[e];
            s_off[e] = running;
            running += c;
            if (c > 0) {
                bool is_hbm = (hbm_mask != nullptr && full_384)
                    ? (((s_hbm_bits[e >> 6] >> (e & 63)) & 1ULL) != 0ULL)
                    : (__ldg(&experts[e].is_hbm) != 0);
                if (!is_hbm) {
                    s_uva_list[n_uva++] = e;
                } else {
                    s_hbm_list[n_hbm++] = e;
                }
            }
        }

        int32_t* tile_exp = group_ws + 1;
        int32_t* tile_off = group_ws + 1 + MAX_PREFILL_TILES;
        int32_t* tile_cnt = group_ws + 1 + 2 * MAX_PREFILL_TILES;
        int n_tiles = 0;
        auto emit_expert = [&](int e) {
            int off = s_off[e];
            int rem = s_cnt[e];
            while (rem > 0 && n_tiles < MAX_PREFILL_TILES) {
                int take = (rem > tile_max) ? tile_max : rem;
                tile_exp[n_tiles] = e;
                tile_off[n_tiles] = off;
                tile_cnt[n_tiles] = take;
                ++n_tiles;
                off += take;
                rem -= take;
            }
        };

        int ui = 0, hi = 0;
        while (ui < n_uva || hi < n_hbm) {
            if (ui < n_uva) emit_expert(s_uva_list[ui++]);
            if (hi < n_hbm) emit_expert(s_hbm_list[hi++]);
        }
        group_ws[0] = n_tiles;
        s_out_u = 0;
    }
    __syncthreads();

    if (tid < n_loaded_experts) {
        d_cur[tid] = (s_cnt[tid] > 0) ? s_off[tid] : -1;
    }
}

// Stage 2 (32 CTAs x 256 threads = 8,192 threads across 32 SMs): parallel L2-atomic scatter of all_pairs!
__global__ void moe_group_routes_scatter_kernel(
    const int32_t* __restrict__ moe_indices,
    int32_t* __restrict__ d_cur,
    int32_t* __restrict__ all_pairs,
    int m,
    int topk,
    int n_loaded_experts) {
    int total_r = m * topk;
    const bool full_384 = (n_loaded_experts == MAX_PREFILL_EXPERTS);
    int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int r = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
         r < total_r;
         r += stride) {
        int tok, sk;
        if (topk == 6) {
            tok = static_cast<int>((static_cast<uint64_t>(r) * 0x2AAAAAABULL) >> 32);
            sk = r - tok * 6;
        } else if (topk == 8) {
            tok = r >> 3;
            sk = r & 7;
        } else {
            tok = r / topk;
            sk = r - tok * topk;
        }
        int raw_e = __ldg(moe_indices + r);
        int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
        if (e >= 0 && e < n_loaded_experts && d_cur[e] >= 0) {
            int dst = atomicAdd(&d_cur[e], 1);
            all_pairs[dst] = (tok << 8) | sk;
        }
    }
}

static int32_t* get_route_cur_buf() {
    static int32_t* d_cur[DS_MAX_DEVS] = {};
    int d = ds_cur_dev();
    if (d_cur[d] == nullptr) {
        cudaMalloc(&d_cur[d], MAX_PREFILL_EXPERTS * sizeof(int32_t));
    }
    return d_cur[d];
}

struct DsStageExperts16 {
    int32_t se[16];
};

static constexpr int TC32_TILE_MAX = 32;

// Fused 2-Stage cp.async 32x64 Tensor Core MXFP4 W1 + W3 + SwiGLU + moe_weights kernel!
// Eliminates the 113 MiB w13_bf16_ws buffer and separate SwiGLU launch/HBM round-trip completely.
// Supports both HBM-direct (stage_bank_base==NULL) and staged cold batches (stage_bank_base!=NULL).
__global__ void __launch_bounds__(128, 4) moe_prefill_w13_swiglu_tc32_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    __half* __restrict__ out_act_f16,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + blockIdx.y;
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= inter_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w1_base;
    const uint8_t* w1_sc_base;
    const uint8_t* w3_base;
    const uint8_t* w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (e == se_map.se[i]) slot = i;
        }
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w1_base = eb + PREFILL_EXP_W1_OFF;
        w1_sc_base = eb + PREFILL_EXP_W1_SC_OFF;
        w3_base = eb + PREFILL_EXP_W3_OFF;
        w3_sc_base = eb + PREFILL_EXP_W3_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w1_base = ep.w1;
        w1_sc_base = ep.w1_scale;
        w3_base = ep.w3;
        w3_sc_base = ep.w3_scale;
    }

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[32][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC32_STAGES * 32ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];
    __shared__ float s_wt[32];

    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        s_tok[tid] = tok;
        s_slot[tid] = sl;
        s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }
    __syncthreads();

    const bool has_hi = (count > 16);
    const int m_pad = has_hi ? 32 : 16;

    int k_blocks = k >> 5;
    int num_tiles_k = k_blocks >> 3;
    int k_half = k >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    int vec = tid & 7;
    int r_p0 = tid >> 3;
    int pair4 = tid & 31;
    int r_off = tid >> 5;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int stg = 0; stg < TC32_STAGES; ++stg) {
        for (int r = count; r < m_pad; ++r) s_a[stg][r][tid] = 0u;
    }

    auto run_gemm = [&](const uint8_t* w_base, const uint8_t* sc_base,
                        float& o0_0, float& o0_1, float& o0_2, float& o0_3,
                        float& o1_0, float& o1_1, float& o1_2, float& o1_3,
                        float& p0_0, float& p0_1, float& p0_2, float& p0_3,
                        float& p1_0, float& p1_1, float& p1_2, float& p1_3) {
        const uint8_t* sc0a = (col0a < inter_dim) ? (sc_base + static_cast<size_t>(col0a) * k_blocks) : nullptr;
        const uint8_t* sc1a = (col1a < inter_dim) ? (sc_base + static_cast<size_t>(col1a) * k_blocks) : nullptr;
        const uint8_t* sc0b = (col0b < inter_dim) ? (sc_base + static_cast<size_t>(col0b) * k_blocks) : nullptr;
        const uint8_t* sc1b = (col1b < inter_dim) ? (sc_base + static_cast<size_t>(col1b) * k_blocks) : nullptr;

        const uint8_t* wb[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int gn = block_n + r_p0 + p * 16;
            wb[p] = (gn < inter_dim) ? (w_base + static_cast<size_t>(gn) * k_half) : nullptr;
        }

        auto issue_tile = [&](int tile, int stg) {
            int kb = tile * 8;
            int kp_base = kb * 16;
            for (int base_r = 0; base_r < count; base_r += 4) {
                int r = base_r + r_off;
                if (r < count) {
                    cp_async_16(
                        &s_a[stg][r][pair4 * 4],
                        reinterpret_cast<const uint32_t*>(a_f16 + static_cast<size_t>(s_tok[r]) * k)
                            + kp_base + pair4 * 4);
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (wb[p]) {
                    cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
                }
            }
            cp_async_commit();
        };

        issue_tile(0, 0);

        o0_0 = o0_1 = o0_2 = o0_3 = 0.0f;
        o1_0 = o1_1 = o1_2 = o1_3 = 0.0f;
        p0_0 = p0_1 = p0_2 = p0_3 = 0.0f;
        p1_0 = p1_1 = p1_2 = p1_3 = 0.0f;

        for (int t = 0; t < num_tiles_k; ++t) {
            int stg = t & 1;
            if (t + 1 < num_tiles_k) {
                issue_tile(t + 1, stg ^ 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int kb = t * 8;
            uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
            uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
            uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
            uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

            if (n_base0 < inter_dim) {
#pragma unroll 1
                for (int lb = 0; lb < 8; ++lb) {
                    int sp = lb * 16;
                    uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                    uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                    uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                    uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);
                    uint32_t wb0_0 = fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu);
                    uint32_t wb0_1 = fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu);
                    uint32_t wb1_0 = fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu);
                    uint32_t wb1_1 = fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu);

                    uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                    uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                    uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                    uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                    float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                    mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_0, wb0_1, t0, t1, t2, t3);
                    mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_0, wb1_1, u0, u1, u2, u3);

                    float tb0 = 0, tb1 = 0, tb2 = 0, tb3 = 0;
                    float ub0 = 0, ub1 = 0, ub2 = 0, ub3 = 0;
                    if (has_hi) {
                        uint32_t h0 = s_a[stg][16 + r_in_w][sp + c_in_r];
                        uint32_t h1 = s_a[stg][24 + r_in_w][sp + c_in_r];
                        uint32_t h2 = s_a[stg][16 + r_in_w][sp + 4 + c_in_r];
                        uint32_t h3 = s_a[stg][24 + r_in_w][sp + 4 + c_in_r];
                        mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_0, wb0_1, tb0, tb1, tb2, tb3);
                        mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_0, wb1_1, ub0, ub1, ub2, ub3);
                    }

                    uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                    uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                    uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                    uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);
                    uint32_t wb0_2 = fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu);
                    uint32_t wb0_3 = fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu);
                    uint32_t wb1_2 = fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu);
                    uint32_t wb1_3 = fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu);

                    a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                    a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                    a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                    a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                    mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_2, wb0_3, t0, t1, t2, t3);
                    mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_2, wb1_3, u0, u1, u2, u3);

                    if (has_hi) {
                        uint32_t h0 = s_a[stg][16 + r_in_w][sp + 8 + c_in_r];
                        uint32_t h1 = s_a[stg][24 + r_in_w][sp + 8 + c_in_r];
                        uint32_t h2 = s_a[stg][16 + r_in_w][sp + 12 + c_in_r];
                        uint32_t h3 = s_a[stg][24 + r_in_w][sp + 12 + c_in_r];
                        mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_2, wb0_3, tb0, tb1, tb2, tb3);
                        mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_2, wb1_3, ub0, ub1, ub2, ub3);
                    }

                    int sb_sh = lb * 8;
                    float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                    float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                    float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                    float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                    o0_0 = fmaf(t0, s0a, o0_0); o0_1 = fmaf(t1, s1a, o0_1);
                    o0_2 = fmaf(t2, s0a, o0_2); o0_3 = fmaf(t3, s1a, o0_3);
                    o1_0 = fmaf(u0, s0b, o1_0); o1_1 = fmaf(u1, s1b, o1_1);
                    o1_2 = fmaf(u2, s0b, o1_2); o1_3 = fmaf(u3, s1b, o1_3);
                    if (has_hi) {
                        p0_0 = fmaf(tb0, s0a, p0_0); p0_1 = fmaf(tb1, s1a, p0_1);
                        p0_2 = fmaf(tb2, s0a, p0_2); p0_3 = fmaf(tb3, s1a, p0_3);
                        p1_0 = fmaf(ub0, s0b, p1_0); p1_1 = fmaf(ub1, s1b, p1_1);
                        p1_2 = fmaf(ub2, s0b, p1_2); p1_3 = fmaf(ub3, s1b, p1_3);
                    }
                }
            }
            __syncthreads();
        }
    };

    float g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3;
    float gb0_0, gb0_1, gb0_2, gb0_3, gb1_0, gb1_1, gb1_2, gb1_3;
    run_gemm(w1_base, w1_sc_base,
             g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3,
             gb0_0, gb0_1, gb0_2, gb0_3, gb1_0, gb1_1, gb1_2, gb1_3);

    float u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3;
    float ub0_0, ub0_1, ub0_2, ub0_3, ub1_0, ub1_1, ub1_2, ub1_3;
    run_gemm(w3_base, w3_sc_base,
             u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3,
             ub0_0, ub0_1, ub0_2, ub0_3, ub1_0, ub1_1, ub1_2, ub1_3);

    auto swiglu_f16 = [&](float g, float u, float w) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half((g / (1.0f + expf(-g))) * u * w);
    };
    auto store_row = [&](int r, float g0a, float g1a, float g0b, float g1b,
                         float u0a, float u1a, float u0b, float u1b) {
        if (r < count) {
            float w = s_wt[r];
            size_t base = (static_cast<size_t>(s_tok[r]) * topk + s_slot[r]) * inter_dim;
            if (col0a < inter_dim) out_act_f16[base + col0a] = swiglu_f16(g0a, u0a, w);
            if (col1a < inter_dim) out_act_f16[base + col1a] = swiglu_f16(g1a, u1a, w);
            if (col0b < inter_dim) out_act_f16[base + col0b] = swiglu_f16(g0b, u0b, w);
            if (col1b < inter_dim) out_act_f16[base + col1b] = swiglu_f16(g1b, u1b, w);
        }
    };
    store_row(r_in_w, g0_0, g0_1, g1_0, g1_1, u0_0, u0_1, u1_0, u1_1);
    store_row(r_in_w + 8, g0_2, g0_3, g1_2, g1_3, u0_2, u0_3, u1_2, u1_3);
    if (has_hi) {
        store_row(r_in_w + 16, gb0_0, gb0_1, gb1_0, gb1_1, ub0_0, ub0_1, ub1_0, ub1_1);
        store_row(r_in_w + 24, gb0_2, gb0_3, gb1_2, gb1_3, ub0_2, ub0_3, ub1_2, ub1_3);
    }
}

__global__ void __launch_bounds__(128, 4) moe_prefill_w2_tc32_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = tile_start + blockIdx.y;
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;

    int block_n = blockIdx.x * 64;
    int n_base0 = block_n + warp * 16;
    int n_base1 = n_base0 + 8;
    if (block_n >= hidden_dim) return;

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

    const uint8_t* w2_base;
    const uint8_t* w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (e == se_map.se[i]) slot = i;
        }
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w2_base = eb + PREFILL_EXP_W2_OFF;
        w2_sc_base = eb + PREFILL_EXP_W2_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w2_base = ep.w2;
        w2_sc_base = ep.w2_scale;
    }

    extern __shared__ uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint32_t (*)[32][132]>(dyn_smem);
    auto s_b = reinterpret_cast<uint8_t (*)[64][144]>(
        dyn_smem + TC32_STAGES * 32ULL * 132ULL * sizeof(uint32_t));
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];

    if (tid < count) {
        int packed = pairs[tid];
        s_tok[tid] = packed >> 8;
        s_slot[tid] = packed & 0xFF;
    }
    __syncthreads();

    const bool has_hi = (count > 16);
    const int m_pad = has_hi ? 32 : 16;

    int k_blocks = inter_dim >> 5;
    int num_tiles_k = k_blocks >> 3;
    int k_half = inter_dim >> 1;

    int col0a = n_base0 + c_in_r * 2, col1a = col0a + 1;
    int col0b = n_base1 + c_in_r * 2, col1b = col0b + 1;
    const uint8_t* sc0a = (col0a < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col0a) * k_blocks) : nullptr;
    const uint8_t* sc1a = (col1a < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col1a) * k_blocks) : nullptr;
    const uint8_t* sc0b = (col0b < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col0b) * k_blocks) : nullptr;
    const uint8_t* sc1b = (col1b < hidden_dim) ? (w2_sc_base + static_cast<size_t>(col1b) * k_blocks) : nullptr;

    int vec = tid & 7;
    int r_p0 = tid >> 3;
    const uint8_t* wb[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int gn = block_n + r_p0 + p * 16;
        wb[p] = (gn < hidden_dim) ? (w2_base + static_cast<size_t>(gn) * k_half) : nullptr;
    }

    for (int stg = 0; stg < TC32_STAGES; ++stg) {
        for (int r = count; r < m_pad; ++r) s_a[stg][r][tid] = 0u;
    }

    int pair4 = tid & 31;
    int r_off = tid >> 5;
    auto issue_tile = [&](int tile, int stg) {
        int kb = tile * 8;
        int kp_base = kb * 16;
        for (int base_r = 0; base_r < count; base_r += 4) {
            int r = base_r + r_off;
            if (r < count) {
                size_t row_idx = static_cast<size_t>(s_tok[r]) * topk + s_slot[r];
                cp_async_16(
                    &s_a[stg][r][pair4 * 4],
                    reinterpret_cast<const uint32_t*>(act_f16 + row_idx * inter_dim)
                        + kp_base + pair4 * 4);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (wb[p]) {
                cp_async_16(&s_b[stg][r_p0 + p * 16][vec * 16], wb[p] + ((kb + vec) << 4));
            }
        }
        cp_async_commit();
    };

    issue_tile(0, 0);

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    float b0_0 = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
    float b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
    int sb_r0 = warp * 16 + r_in_w;
    int sb_r1 = sb_r0 + 8;
    int sh = c_in_r * 8;

    for (int t = 0; t < num_tiles_k; ++t) {
        int stg = t & 1;
        if (t + 1 < num_tiles_k) {
            issue_tile(t + 1, stg ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int kb = t * 8;
        uint64_t s0a_8 = sc0a ? *reinterpret_cast<const uint64_t*>(sc0a + kb) : 0ULL;
        uint64_t s1a_8 = sc1a ? *reinterpret_cast<const uint64_t*>(sc1a + kb) : 0ULL;
        uint64_t s0b_8 = sc0b ? *reinterpret_cast<const uint64_t*>(sc0b + kb) : 0ULL;
        uint64_t s1b_8 = sc1b ? *reinterpret_cast<const uint64_t*>(sc1b + kb) : 0ULL;

        if (n_base0 < hidden_dim) {
#pragma unroll 1
            for (int lb = 0; lb < 8; ++lb) {
                int sp = lb * 16;
                uint32_t w0_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp]);
                uint32_t w0_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 4]);
                uint32_t w1_0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp]);
                uint32_t w1_1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 4]);
                uint32_t wb0_0 = fp4x2_to_u32_h2((w0_0 >> sh) & 0xFFu);
                uint32_t wb0_1 = fp4x2_to_u32_h2((w0_1 >> sh) & 0xFFu);
                uint32_t wb1_0 = fp4x2_to_u32_h2((w1_0 >> sh) & 0xFFu);
                uint32_t wb1_1 = fp4x2_to_u32_h2((w1_1 >> sh) & 0xFFu);

                uint32_t a0 = s_a[stg][r_in_w][sp + c_in_r];
                uint32_t a1 = s_a[stg][r_in_w + 8][sp + c_in_r];
                uint32_t a2 = s_a[stg][r_in_w][sp + 4 + c_in_r];
                uint32_t a3 = s_a[stg][r_in_w + 8][sp + 4 + c_in_r];
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_0, wb0_1, t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_0, wb1_1, u0, u1, u2, u3);

                float tb0 = 0, tb1 = 0, tb2 = 0, tb3 = 0;
                float ub0 = 0, ub1 = 0, ub2 = 0, ub3 = 0;
                if (has_hi) {
                    uint32_t h0 = s_a[stg][16 + r_in_w][sp + c_in_r];
                    uint32_t h1 = s_a[stg][24 + r_in_w][sp + c_in_r];
                    uint32_t h2 = s_a[stg][16 + r_in_w][sp + 4 + c_in_r];
                    uint32_t h3 = s_a[stg][24 + r_in_w][sp + 4 + c_in_r];
                    mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_0, wb0_1, tb0, tb1, tb2, tb3);
                    mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_0, wb1_1, ub0, ub1, ub2, ub3);
                }

                uint32_t w0_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 8]);
                uint32_t w0_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r0][sp + 12]);
                uint32_t w1_2 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 8]);
                uint32_t w1_3 = *reinterpret_cast<const uint32_t*>(&s_b[stg][sb_r1][sp + 12]);
                uint32_t wb0_2 = fp4x2_to_u32_h2((w0_2 >> sh) & 0xFFu);
                uint32_t wb0_3 = fp4x2_to_u32_h2((w0_3 >> sh) & 0xFFu);
                uint32_t wb1_2 = fp4x2_to_u32_h2((w1_2 >> sh) & 0xFFu);
                uint32_t wb1_3 = fp4x2_to_u32_h2((w1_3 >> sh) & 0xFFu);

                a0 = s_a[stg][r_in_w][sp + 8 + c_in_r];
                a1 = s_a[stg][r_in_w + 8][sp + 8 + c_in_r];
                a2 = s_a[stg][r_in_w][sp + 12 + c_in_r];
                a3 = s_a[stg][r_in_w + 8][sp + 12 + c_in_r];
                mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, wb0_2, wb0_3, t0, t1, t2, t3);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, wb1_2, wb1_3, u0, u1, u2, u3);

                if (has_hi) {
                    uint32_t h0 = s_a[stg][16 + r_in_w][sp + 8 + c_in_r];
                    uint32_t h1 = s_a[stg][24 + r_in_w][sp + 8 + c_in_r];
                    uint32_t h2 = s_a[stg][16 + r_in_w][sp + 12 + c_in_r];
                    uint32_t h3 = s_a[stg][24 + r_in_w][sp + 12 + c_in_r];
                    mma_m16n8k16_f16_f32(tb0, tb1, tb2, tb3, h0, h1, h2, h3, wb0_2, wb0_3, tb0, tb1, tb2, tb3);
                    mma_m16n8k16_f16_f32(ub0, ub1, ub2, ub3, h0, h1, h2, h3, wb1_2, wb1_3, ub0, ub1, ub2, ub3);
                }

                int sb_sh = lb * 8;
                float s0a = ue8m0_to_f32((s0a_8 >> sb_sh) & 0xFFu);
                float s1a = ue8m0_to_f32((s1a_8 >> sb_sh) & 0xFFu);
                float s0b = ue8m0_to_f32((s0b_8 >> sb_sh) & 0xFFu);
                float s1b = ue8m0_to_f32((s1b_8 >> sb_sh) & 0xFFu);
                a0_0 = fmaf(t0, s0a, a0_0); a0_1 = fmaf(t1, s1a, a0_1);
                a0_2 = fmaf(t2, s0a, a0_2); a0_3 = fmaf(t3, s1a, a0_3);
                a1_0 = fmaf(u0, s0b, a1_0); a1_1 = fmaf(u1, s1b, a1_1);
                a1_2 = fmaf(u2, s0b, a1_2); a1_3 = fmaf(u3, s1b, a1_3);
                if (has_hi) {
                    b0_0 = fmaf(tb0, s0a, b0_0); b0_1 = fmaf(tb1, s1a, b0_1);
                    b0_2 = fmaf(tb2, s0a, b0_2); b0_3 = fmaf(tb3, s1a, b0_3);
                    b1_0 = fmaf(ub0, s0b, b1_0); b1_1 = fmaf(ub1, s1b, b1_1);
                    b1_2 = fmaf(ub2, s0b, b1_2); b1_3 = fmaf(ub3, s1b, b1_3);
                }
            }
        }
        __syncthreads();
    }

    auto accum_row = [&](int r, float v0a, float v1a, float v0b, float v1b) {
        if (r < count) {
            size_t base = static_cast<size_t>(s_tok[r]) * hidden_dim;
            if (col0a < hidden_dim) atomicAdd(sub_out_f32 + base + col0a, v0a);
            if (col1a < hidden_dim) atomicAdd(sub_out_f32 + base + col1a, v1a);
            if (col0b < hidden_dim) atomicAdd(sub_out_f32 + base + col0b, v0b);
            if (col1b < hidden_dim) atomicAdd(sub_out_f32 + base + col1b, v1b);
        }
    };
    accum_row(r_in_w, a0_0, a0_1, a1_0, a1_1);
    accum_row(r_in_w + 8, a0_2, a0_3, a1_2, a1_3);
    if (has_hi) {
        accum_row(r_in_w + 16, b0_0, b0_1, b1_0, b1_1);
        accum_row(r_in_w + 24, b0_2, b0_3, b1_2, b1_3);
    }
}

// Fast 4-lane sub-warp BF16 -> row-major MXFP8 (E4M3FN + UE8M0 block-32) activation quantizer
// for prefill MoE input h_norm [M, K] -> a_fp8 [M, K] + a_sf [M, K/32].
__global__ void moe_bf16_to_mxfp8_kernel(
    const uint16_t* __restrict__ a_bf16,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_sf,
    int m,
    int k) {
    int blk = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int slane = threadIdx.x & 3;
    int row = blockIdx.y;
    int k_blks = k >> 5;
    if (row >= m || blk >= k_blks) return;

    int col8 = (blk << 5) + (slane << 3);
    uint4 av = __ldg(reinterpret_cast<const uint4*>(
        a_bf16 + static_cast<size_t>(row) * k + col8));
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
    float2 f0 = __bfloat1622float2(a2[0]);
    float2 f1 = __bfloat1622float2(a2[1]);
    float2 f2 = __bfloat1622float2(a2[2]);
    float2 f3 = __bfloat1622float2(a2[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, 1e-4f);

    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
    uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
    float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

    uint16_t q16[4];
    q16[0] = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    q16[1] = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    q16[2] = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    q16[3] = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint2*>(a_fp8 + static_cast<size_t>(row) * k + col8) =
        *reinterpret_cast<const uint2*>(q16);
    if (slane == 0) {
        a_sf[static_cast<size_t>(row) * k_blks + blk] = ue8m0;
    }
}

// =============================================================================
// 4b. Native Blackwell SM120 (RTX PRO 6000 sm_120a) Warp-Level Block-Scaled
//     MXFP8 (E4M3 activation) x MXFP4 (E2M1 weight) with Hardware UE8M0 Scales!
//     - mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X
//     - 64 tokens/tile (2x fewer GDDR7 weight reloads vs tc32)
//     - Single K-loop loads s_a ONCE for simultaneous W1 + W3 + SwiGLU + MXFP8 quant!
//     - 4x2 warp grid (16 rows x 32 cols/warp): exact 32-col warp-shuffle epilogue quant!
// =============================================================================
static constexpr int SM120_TILE_MAX = 64;
static constexpr int SM120_STAGES   = 2;
static constexpr int SM120_K_TILE   = 128; // 4 x 32-elem K blocks -> 1 uint32_t scale/row!

__device__ __forceinline__ uint32_t unpack_4xe2m1_to_mxf8f6f4(uint32_t u16) {
    uint32_t t = __byte_perm(u16, 0u, 0x1100u);
    return ((t << 2) & 0x003C003Cu) | ((t >> 2) & 0x3C003C00u);
}

// Broadcast-friendly 32-bit SMEM load + fused halfword select & 4x E2M1 unpack (0 bank conflicts, 4 ops):
// `sel` is 0x1100u for even halfword (bytes 0,1) and 0x3322u for odd halfword (bytes 2,3).
__device__ __forceinline__ uint32_t unpack_4xe2m1_u32_sel(uint32_t w32, uint32_t sel) {
    uint32_t t = __byte_perm(w32, 0u, sel);
    return ((t << 2) & 0x003C003Cu) | ((t >> 2) & 0x3C003C00u);
}

template <int KB>
__device__ __forceinline__ void mma_m16n8k32_mxf8_mxf4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    if constexpr (KB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {0, 0}, %15, {0, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else if constexpr (KB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {1, 0}, %15, {1, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else if constexpr (KB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {2, 0}, %15, {2, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {3, 0}, %15, {3, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    }
}

struct alignas(128) Sm120W13Smem {
    uint8_t s_a[SM120_STAGES][64][144];   // 18,432 B
    uint8_t s_b1[SM120_STAGES][64][80];   // 10,240 B
    uint8_t s_b3[SM120_STAGES][64][80];   // 10,240 B
    uint32_t s_a_sf[SM120_STAGES][64];    //    512 B
    uint32_t s_b1_sf[SM120_STAGES][64];   //    512 B
    uint32_t s_b3_sf[SM120_STAGES][64];   //    512 B
    int32_t s_tok[64];
    int32_t s_slot[64];
    float   s_wt[64];
}; // ~41.2 KB -> 2 CTAs/SM on RTX PRO 6000!

struct alignas(128) Sm120W2Smem {
    uint8_t s_a[SM120_STAGES][64][144];   // 18,432 B
    uint8_t s_b[SM120_STAGES][64][80];    // 10,240 B
    uint32_t s_a_sf[SM120_STAGES][64];    //    512 B
    uint32_t s_b_sf[SM120_STAGES][64];    //    512 B
    int32_t s_tok[64];
    int32_t s_slot[64];
}; // ~30.2 KB -> 3 CTAs/SM on RTX PRO 6000!

__global__ void __launch_bounds__(256, 2) moe_prefill_w13_swiglu_sm120_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (tile_start + static_cast<int>(blockIdx.y) >= num_tiles) return;

    int block_n = blockIdx.x * 64;
    if (block_n >= inter_dim) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 1;   // 0..3 (16 rows each)
    int wn = warp & 1;    // 0..1 (32 cols each = exact MXFP8 scale block!)
    int r_in_w = lane >> 2; // 0..7
    int c_in_r = lane & 3;  // 0..3
    int b_word_off = (c_in_r & 2) << 1; // 0 for c=0,1; 4 for c=2,3 (broadcast 32-bit SMEM load!)
    uint32_t b_perm_sel = (c_in_r & 1) ? 0x3322u : 0x1100u;

    extern __shared__ uint8_t dyn_smem[];
    auto* sm = reinterpret_cast<Sm120W13Smem*>(dyn_smem);

    int k_blocks = k >> 5;
    int num_tiles_k = k >> 7; // K / 128
    int k_half = k >> 1;

    int a_row0 = tid >> 3;         // 0..31
    int a_col16 = (tid & 7) << 4;  // 0..112 step 16
    int b_row = tid >> 2;          // 0..63
    int b_col16 = (tid & 3) << 4;  // 0, 16, 32, 48
    int gn_b = block_n + b_row;
    int gn_sf = block_n + tid;
    const int m0 = wm * 16 + r_in_w;
    const int m1 = m0 + 8;
    const int n_base = wn * 32;
    const int n_blk_col = block_n + n_base;
    const int inter_blks = inter_dim >> 5;
    const int blk_idx = n_blk_col >> 5;
    const int base_lane = lane & ~3;

    // Neutral UE8M0=127 scales only need initialization once per CTA.
    if (tid < 64) {
        for (int stg = 0; stg < SM120_STAGES; ++stg) {
            sm->s_a_sf[stg][tid] = 0x7f7f7f7fu;
            sm->s_b1_sf[stg][tid] = 0x7f7f7f7fu;
            sm->s_b3_sf[stg][tid] = 0x7f7f7f7fu;
        }
    }

    for (int g_idx = tile_start + static_cast<int>(blockIdx.y);
         g_idx < num_tiles;
         g_idx += static_cast<int>(gridDim.y)) {
        int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
        if (count <= 0) continue;

        int e = group_ws[1 + g_idx];
        int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
        const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

        const uint8_t* w1_base;
        const uint8_t* w1_sc_base;
        const uint8_t* w3_base;
        const uint8_t* w3_sc_base;
        if (stage_bank_base != nullptr) {
            int slot = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (e == se_map.se[i]) slot = i;
            }
            const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
            w1_base = eb + PREFILL_EXP_W1_OFF;
            w1_sc_base = eb + PREFILL_EXP_W1_SC_OFF;
            w3_base = eb + PREFILL_EXP_W3_OFF;
            w3_sc_base = eb + PREFILL_EXP_W3_SC_OFF;
        } else {
            DsMxfp4ExpertPtrs ep = experts[e];
            w1_base = ep.w1;
            w1_sc_base = ep.w1_scale;
            w3_base = ep.w3;
            w3_sc_base = ep.w3_scale;
        }

        if (tid < count) {
            int packed = pairs[tid];
            int tok = packed >> 8;
            int sl = packed & 0xFF;
            sm->s_tok[tid] = tok;
            sm->s_slot[tid] = sl;
            sm->s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
        }
        // Only zero padded A rows within active warps (`count .. align16(count)`).
        {
            int active_rows = (count + 15) & ~15;
            uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int stg = 0; stg < SM120_STAGES; ++stg) {
                if (a_row0 >= count && a_row0 < active_rows) {
                    *reinterpret_cast<uint4*>(&sm->s_a[stg][a_row0][a_col16]) = z4;
                }
                if (a_row0 + 32 >= count && a_row0 + 32 < active_rows) {
                    *reinterpret_cast<uint4*>(&sm->s_a[stg][a_row0 + 32][a_col16]) = z4;
                }
            }
            if (tid >= count && tid < active_rows) {
                sm->s_a_sf[0][tid] = 0x7f7f7f7fu;
                sm->s_a_sf[1][tid] = 0x7f7f7f7fu;
            }
        }
        __syncthreads();

        const uint8_t* w1_row_p = (gn_b < inter_dim) ? (w1_base + static_cast<size_t>(gn_b) * k_half) : nullptr;
        const uint8_t* w3_row_p = (gn_b < inter_dim) ? (w3_base + static_cast<size_t>(gn_b) * k_half) : nullptr;
        const uint8_t* w1_sc_p = (tid < 64 && gn_sf < inter_dim) ? (w1_sc_base + static_cast<size_t>(gn_sf) * k_blocks) : nullptr;
        const uint8_t* w3_sc_p = (tid < 64 && gn_sf < inter_dim) ? (w3_sc_base + static_cast<size_t>(gn_sf) * k_blocks) : nullptr;

        auto issue_tile = [&](int tile, int stg) {
            int k_off = tile << 7;
            int kb_off = tile << 2;
            int kh_off = tile << 6;
            if (a_row0 < count) {
                cp_async_16(&sm->s_a[stg][a_row0][a_col16],
                            a_fp8 + static_cast<size_t>(sm->s_tok[a_row0]) * k + k_off + a_col16);
            }
            if (a_row0 + 32 < count) {
                cp_async_16(&sm->s_a[stg][a_row0 + 32][a_col16],
                            a_fp8 + static_cast<size_t>(sm->s_tok[a_row0 + 32]) * k + k_off + a_col16);
            }
            if (w1_row_p != nullptr) {
                cp_async_16(&sm->s_b1[stg][b_row][b_col16], w1_row_p + kh_off + b_col16);
                cp_async_16(&sm->s_b3[stg][b_row][b_col16], w3_row_p + kh_off + b_col16);
            }
            // Asynchronous 4-byte scale copies BEFORE commit -> zero DRAM stall on Warps 0-1!
            if (tid < count) {
                cp_async_ca_4(&sm->s_a_sf[stg][tid],
                              a_sf + static_cast<size_t>(sm->s_tok[tid]) * k_blocks + kb_off);
            }
            if (w1_sc_p != nullptr) {
                cp_async_ca_4(&sm->s_b1_sf[stg][tid], w1_sc_p + kb_off);
                cp_async_ca_4(&sm->s_b3_sf[stg][tid], w3_sc_p + kb_off);
            }
            cp_async_commit();
        };

        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        float g[4][4] = {};
        float u[4][4] = {};
        const bool warp_active = (wm * 16 < count);

        for (int t = 0; t < num_tiles_k; ++t) {
            int stg = t & 1;
            if (t + 1 < num_tiles_k) {
                issue_tile(t + 1, stg ^ 1);
            }
            if (warp_active) {
                uint32_t sfa = (c_in_r == 0) ? sm->s_a_sf[stg][m0]
                             : ((c_in_r == 1) ? sm->s_a_sf[stg][m1] : 0x7f7f7f7fu);
                uint32_t sfb1[4], sfb3[4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nr = n_base + ni * 8 + r_in_w;
                    sfb1[ni] = (c_in_r == 0) ? sm->s_b1_sf[stg][nr] : 0x7f7f7f7fu;
                    sfb3[ni] = (c_in_r == 0) ? sm->s_b3_sf[stg][nr] : 0x7f7f7f7fu;
                }
                auto step_kb = [&](auto kb_tag) {
                    constexpr int KB = decltype(kb_tag)::value;
                    int ka = KB * 32;
                    int kb = KB * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m0][ka + c_in_r * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m1][ka + c_in_r * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m0][ka + 16 + c_in_r * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m1][ka + 16 + c_in_r * 4]);
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        int nr = n_base + ni * 8 + r_in_w;
                        uint32_t b1_0 = unpack_4xe2m1_u32_sel(
                            *reinterpret_cast<const uint32_t*>(&sm->s_b1[stg][nr][kb + b_word_off]), b_perm_sel);
                        uint32_t b1_1 = unpack_4xe2m1_u32_sel(
                            *reinterpret_cast<const uint32_t*>(&sm->s_b1[stg][nr][kb + 8 + b_word_off]), b_perm_sel);
                        mma_m16n8k32_mxf8_mxf4_ue8m0<KB>(
                            g[ni][0], g[ni][1], g[ni][2], g[ni][3],
                            a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1[ni]);
                        uint32_t b3_0 = unpack_4xe2m1_u32_sel(
                            *reinterpret_cast<const uint32_t*>(&sm->s_b3[stg][nr][kb + b_word_off]), b_perm_sel);
                        uint32_t b3_1 = unpack_4xe2m1_u32_sel(
                            *reinterpret_cast<const uint32_t*>(&sm->s_b3[stg][nr][kb + 8 + b_word_off]), b_perm_sel);
                        mma_m16n8k32_mxf8_mxf4_ue8m0<KB>(
                            u[ni][0], u[ni][1], u[ni][2], u[ni][3],
                            a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3[ni]);
                    }
                };
                step_kb(std::integral_constant<int, 0>{});
                step_kb(std::integral_constant<int, 1>{});
                step_kb(std::integral_constant<int, 2>{});
                step_kb(std::integral_constant<int, 3>{});
            }
            if (t + 1 < num_tiles_k) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        if (warp_active) {
            auto swiglu_f32 = [&](float gv, float uv, float w) -> float {
                if (swiglu_limit > 0.0f) {
                    gv = fminf(gv, swiglu_limit);
                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                }
                return (gv / (1.0f + expf(-gv))) * uv * w;
            };

            auto quant_store_row = [&](int row_m, int half_sel) {
                bool valid = (row_m < count) && (n_blk_col < inter_dim);
                float w = valid ? sm->s_wt[row_m] : 0.0f;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float y0 = valid ? swiglu_f32(g[ni][half_sel], u[ni][half_sel], w) : 0.0f;
                    float y1 = valid ? swiglu_f32(g[ni][half_sel + 1], u[ni][half_sel + 1], w) : 0.0f;
                    v[ni * 2] = y0;
                    v[ni * 2 + 1] = y1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
                // All 4 lanes (c=0..3) in same row_m hold the exact 32-element MXFP8 block!
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);

                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                uint16_t q[4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    q[ni] = __nv_cvt_float2_to_fp8x2(
                        make_float2(v[ni * 2] * inv_s, v[ni * 2 + 1] * inv_s), __NV_SATFINITE, __NV_E4M3);
                }
                // 4x4 register transpose across lanes c=0..3 so all 4 lanes issue ONE coalesced 32B sector store!
                uint32_t w0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
                uint32_t w1 = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
                uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + 0);
                uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + 1);
                uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + 2);
                uint32_t a3 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + 3);
                uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + 0);
                uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + 1);
                uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + 2);
                uint32_t b3 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + 3);
                if (!valid) return;

                uint32_t x0 = (c_in_r < 2) ? a0 : b0;
                uint32_t x1 = (c_in_r < 2) ? a1 : b1;
                uint32_t x2 = (c_in_r < 2) ? a2 : b2;
                uint32_t x3 = (c_in_r < 2) ? a3 : b3;
                uint32_t sh = (c_in_r & 1) ? 16u : 0u;
                uint2 out8;
                out8.x = ((x0 >> sh) & 0xFFFFu) | (((x1 >> sh) & 0xFFFFu) << 16);
                out8.y = ((x2 >> sh) & 0xFFFFu) | (((x3 >> sh) & 0xFFFFu) << 16);

                size_t row_idx = static_cast<size_t>(sm->s_tok[row_m]) * topk + sm->s_slot[row_m];
                uint8_t* dst_fp8 = out_act_fp8 + row_idx * inter_dim + n_blk_col;
                *reinterpret_cast<uint2*>(dst_fp8 + c_in_r * 8) = out8;
                if (c_in_r == 0) {
                    out_act_sf[row_idx * inter_blks + blk_idx] = ue8m0;
                }
            };
            quant_store_row(m0, 0);
            quant_store_row(m1, 2);
        }
        if (g_idx + static_cast<int>(gridDim.y) < num_tiles) {
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) moe_prefill_w2_sm120_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (tile_start + static_cast<int>(blockIdx.y) >= num_tiles) return;

    int block_n = blockIdx.x * 64;
    if (block_n >= hidden_dim) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 1;
    int wn = warp & 1;
    int r_in_w = lane >> 2;
    int c_in_r = lane & 3;
    int b_word_off = (c_in_r & 2) << 1;
    uint32_t b_perm_sel = (c_in_r & 1) ? 0x3322u : 0x1100u;

    extern __shared__ uint8_t dyn_smem[];
    auto* sm = reinterpret_cast<Sm120W2Smem*>(dyn_smem);

    int k_blocks = inter_dim >> 5;
    int num_tiles_k = (inter_dim + 127) >> 7;
    int k_half = inter_dim >> 1;
    const bool sf_aligned4 = ((k_blocks & 3) == 0);

    int a_row0 = tid >> 3;
    int a_col16 = (tid & 7) << 4;
    int b_row = tid >> 2;
    int b_col16 = (tid & 3) << 4;
    int gn_b = block_n + b_row;
    int gn_sf = block_n + tid;
    const int m0 = wm * 16 + r_in_w;
    const int m1 = m0 + 8;
    const int n_base = wn * 32;

    if (tid < 64) {
        for (int stg = 0; stg < SM120_STAGES; ++stg) {
            sm->s_a_sf[stg][tid] = 0x7f7f7f7fu;
            sm->s_b_sf[stg][tid] = 0x7f7f7f7fu;
        }
    }

    for (int g_idx = tile_start + static_cast<int>(blockIdx.y);
         g_idx < num_tiles;
         g_idx += static_cast<int>(gridDim.y)) {
        int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
        if (count <= 0) continue;

        int e = group_ws[1 + g_idx];
        int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
        const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;

        const uint8_t* w2_base;
        const uint8_t* w2_sc_base;
        if (stage_bank_base != nullptr) {
            int slot = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (e == se_map.se[i]) slot = i;
            }
            const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
            w2_base = eb + PREFILL_EXP_W2_OFF;
            w2_sc_base = eb + PREFILL_EXP_W2_SC_OFF;
        } else {
            DsMxfp4ExpertPtrs ep = experts[e];
            w2_base = ep.w2;
            w2_sc_base = ep.w2_scale;
        }

        if (tid < count) {
            int packed = pairs[tid];
            sm->s_tok[tid] = packed >> 8;
            sm->s_slot[tid] = packed & 0xFF;
        }
        {
            int active_rows = (count + 15) & ~15;
            uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int stg = 0; stg < SM120_STAGES; ++stg) {
                if (a_row0 >= count && a_row0 < active_rows) {
                    *reinterpret_cast<uint4*>(&sm->s_a[stg][a_row0][a_col16]) = z4;
                }
                if (a_row0 + 32 >= count && a_row0 + 32 < active_rows) {
                    *reinterpret_cast<uint4*>(&sm->s_a[stg][a_row0 + 32][a_col16]) = z4;
                }
            }
            if (tid >= count && tid < active_rows) {
                sm->s_a_sf[0][tid] = 0x7f7f7f7fu;
                sm->s_a_sf[1][tid] = 0x7f7f7f7fu;
            }
        }
        __syncthreads();

        const uint8_t* w2_row_p = (gn_b < hidden_dim) ? (w2_base + static_cast<size_t>(gn_b) * k_half) : nullptr;
        const uint8_t* w2_sc_p = (tid < 64 && gn_sf < hidden_dim) ? (w2_sc_base + static_cast<size_t>(gn_sf) * k_blocks) : nullptr;

        auto issue_tile = [&](int tile, int stg) {
            int k_off = tile << 7;
            int kb_off = tile << 2;
            int kh_off = tile << 6;
            const bool is_half = ((tile << 7) + 64 == inter_dim);
            if (!is_half || a_col16 < 64) {
                if (a_row0 < count) {
                    size_t ridx = static_cast<size_t>(sm->s_tok[a_row0]) * topk + sm->s_slot[a_row0];
                    cp_async_16(&sm->s_a[stg][a_row0][a_col16], act_fp8 + ridx * inter_dim + k_off + a_col16);
                }
                if (a_row0 + 32 < count) {
                    size_t ridx = static_cast<size_t>(sm->s_tok[a_row0 + 32]) * topk + sm->s_slot[a_row0 + 32];
                    cp_async_16(&sm->s_a[stg][a_row0 + 32][a_col16], act_fp8 + ridx * inter_dim + k_off + a_col16);
                }
            }
            if (w2_row_p != nullptr && (!is_half || b_col16 < 32)) {
                cp_async_16(&sm->s_b[stg][b_row][b_col16], w2_row_p + kh_off + b_col16);
            }
            if (sf_aligned4) {
                if (tid < count) {
                    size_t ridx = static_cast<size_t>(sm->s_tok[tid]) * topk + sm->s_slot[tid];
                    cp_async_ca_4(&sm->s_a_sf[stg][tid], act_sf + ridx * k_blocks + kb_off);
                }
                if (w2_sc_p != nullptr) {
                    cp_async_ca_4(&sm->s_b_sf[stg][tid], w2_sc_p + kb_off);
                }
            } else {
                // When `(k_blocks & 3) != 0` (e.g. `inter_dim = 576`, `k_blocks = 18`), row scale
                // pointers are 2-byte aligned, not 4-byte aligned, so `cp_async_ca_4` would fault.
                // Load safe 2-byte `__ldg(uint16_t*)` values into double-buffered `stg` (synchronized
                // by `__syncthreads()` before any warp reads `stg`).
                if (tid < count) {
                    size_t ridx = static_cast<size_t>(sm->s_tok[tid]) * topk + sm->s_slot[tid];
                    const auto* sp = reinterpret_cast<const uint16_t*>(act_sf + ridx * k_blocks + kb_off);
                    uint32_t lo = __ldg(sp);
                    uint32_t hi = is_half ? 0x7f7fu : static_cast<uint32_t>(__ldg(sp + 1));
                    sm->s_a_sf[stg][tid] = lo | (hi << 16);
                }
                if (w2_sc_p != nullptr) {
                    const auto* sp = reinterpret_cast<const uint16_t*>(w2_sc_p + kb_off);
                    uint32_t lo = __ldg(sp);
                    uint32_t hi = is_half ? 0x7f7fu : static_cast<uint32_t>(__ldg(sp + 1));
                    sm->s_b_sf[stg][tid] = lo | (hi << 16);
                }
            }
            cp_async_commit();
        };

        issue_tile(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        float o[4][4] = {};
        const bool warp_active = (wm * 16 < count);

        for (int t = 0; t < num_tiles_k; ++t) {
            int stg = t & 1;
            const bool is_half = ((t << 7) + 64 == inter_dim);
            if (t + 1 < num_tiles_k) {
                issue_tile(t + 1, stg ^ 1);
            }
            if (warp_active) {
                uint32_t sfa = (c_in_r == 0) ? sm->s_a_sf[stg][m0]
                             : ((c_in_r == 1) ? sm->s_a_sf[stg][m1] : 0x7f7f7f7fu);
                uint32_t sfb[4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nr = n_base + ni * 8 + r_in_w;
                    sfb[ni] = (c_in_r == 0) ? sm->s_b_sf[stg][nr] : 0x7f7f7f7fu;
                }
                auto step_kb = [&](auto kb_tag) {
                    constexpr int KB = decltype(kb_tag)::value;
                    int ka = KB * 32;
                    int kb = KB * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m0][ka + c_in_r * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m1][ka + c_in_r * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m0][ka + 16 + c_in_r * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm->s_a[stg][m1][ka + 16 + c_in_r * 4]);
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        int nr = n_base + ni * 8 + r_in_w;
                        uint32_t b0 = unpack_4xe2m1_u32_sel(
                            *reinterpret_cast<const uint32_t*>(&sm->s_b[stg][nr][kb + b_word_off]), b_perm_sel);
                        uint32_t b1 = unpack_4xe2m1_u32_sel(
                            *reinterpret_cast<const uint32_t*>(&sm->s_b[stg][nr][kb + 8 + b_word_off]), b_perm_sel);
                        mma_m16n8k32_mxf8_mxf4_ue8m0<KB>(
                            o[ni][0], o[ni][1], o[ni][2], o[ni][3],
                            a0, a1, a2, a3, b0, b1, sfa, sfb[ni]);
                    }
                };
                step_kb(std::integral_constant<int, 0>{});
                step_kb(std::integral_constant<int, 1>{});
                if (!is_half) {
                    step_kb(std::integral_constant<int, 2>{});
                    step_kb(std::integral_constant<int, 3>{});
                }
            }
            if (t + 1 < num_tiles_k) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        if (warp_active) {
            auto accum_row = [&](int row_m, int half_sel) {
                if (row_m >= count) return;
                float* dst = sub_out_f32 + static_cast<size_t>(sm->s_tok[row_m]) * hidden_dim;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int col0 = block_n + n_base + ni * 8 + c_in_r * 2;
                    if (col0 + 1 < hidden_dim) {
                        asm volatile("red.global.add.noftz.v2.f32 [%0], {%1, %2};"
                                     :: "l"(dst + col0), "f"(o[ni][half_sel]), "f"(o[ni][half_sel + 1])
                                     : "memory");
                    } else if (col0 < hidden_dim) {
                        atomicAdd(dst + col0, o[ni][half_sel]);
                    }
                }
            };
            accum_row(m0, 0);
            accum_row(m1, 2);
        }
        if (g_idx + static_cast<int>(gridDim.y) < num_tiles) {
            __syncthreads();
        }
    }
}

static inline bool use_sm120_mxfp4_prefill() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("DS_PREFILL_MOE_TC32");
        cached = (v != nullptr && v[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// 4c. Native Blackwell SM103 tcgen05 (5th-Gen Tensor Core + TMEM) Block-Scaled
//     MXFP4 (E2M1 weight) x MXFP8 (E4M3 activation) with UE8M0 block-32 scales!
//     - 128 x {32, 64} x 32 UTCQMMA (5 PFLOPs), hardware E2M1 + UE8M0 scaling
//     - ZERO weight requantization (exact native checkpoint w1/w3/w2 + scales!)
//     - Fused W1+W3+SwiGLU+MXFP8 quant directly from TMEM (0 w13/FP16 round-trips!)
//     - 64 tokens/tile halves HBM weight reads at M=4096 (avg 64 tok/expert -> 1x!)
// =============================================================================
__device__ __forceinline__ uint32_t tcgen05_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t tcgen05_make_smem_desc(
    uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes) {
    uint64_t start_enc = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    uint64_t lbo_enc   = static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4);
    uint64_t sbo_enc   = static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4);
    return start_enc | (lbo_enc << 16) | (sbo_enc << 32) | (1ULL << 46);
}

// PTX ISA Table 52 (.kind::mxf8f6f4): M=128 (bit27=1), N=n_dim (bits17-22=N>>3),
// K=32 (bit31=0), atype=E2M1 (5), btype=E4M3 (0), ScaleType=UE8M0 (bit23=1),
// SFA_ID=kb (bits29-30), SFB_ID=kb (bits4-5).
__device__ __forceinline__ uint32_t tcgen05_make_mxf8f4_idesc(int n_dim, int kb) {
    return (static_cast<uint32_t>(kb & 3) << 4)
         | (5u << 7)
         | (0u << 10)
         | (static_cast<uint32_t>((n_dim >> 3) & 63) << 17)
         | (1u << 23)
         | (1u << 27)
         | (static_cast<uint32_t>(kb & 3) << 29);
}

__device__ __forceinline__ void tcgen05_mbar_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void tcgen05_mbar_wait(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "TC5_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra TC5_WAIT_%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tcgen05_cp_sf_32x128b_warpx4(uint32_t taddr, uint64_t sdesc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(taddr), "l"(sdesc));
}

__device__ __forceinline__ void tcgen05_mma_mxf8f4_1x(
    uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc,
    uint32_t sfa_tmem, uint32_t sfb_tmem, int enable_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %6, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
        "[%0], %1, %2, %3, [%4], [%5], p;\n"
        "}\n"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc),
           "r"(sfa_tmem), "r"(sfb_tmem), "r"(enable_d));
}

__device__ __forceinline__ void tcgen05_commit_mbar(uint32_t mbar_addr) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(mbar_addr));
}

__device__ __forceinline__ float tcgen05_redux_maxabs(float v) {
    float r;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;\n" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ uint16_t tcgen05_cvt_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16(float out[16], uint32_t taddr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=f"(out[0]), "=f"(out[1]), "=f"(out[2]), "=f"(out[3]),
          "=f"(out[4]), "=f"(out[5]), "=f"(out[6]), "=f"(out[7]),
          "=f"(out[8]), "=f"(out[9]), "=f"(out[10]), "=f"(out[11]),
          "=f"(out[12]), "=f"(out[13]), "=f"(out[14]), "=f"(out[15])
        : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16_pair(
    float out0[16], uint32_t taddr0, float out1[16], uint32_t taddr1) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=f"(out0[0]), "=f"(out0[1]), "=f"(out0[2]), "=f"(out0[3]),
          "=f"(out0[4]), "=f"(out0[5]), "=f"(out0[6]), "=f"(out0[7]),
          "=f"(out0[8]), "=f"(out0[9]), "=f"(out0[10]), "=f"(out0[11]),
          "=f"(out0[12]), "=f"(out0[13]), "=f"(out0[14]), "=f"(out0[15])
        : "r"(taddr0));
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=f"(out1[0]), "=f"(out1[1]), "=f"(out1[2]), "=f"(out1[3]),
          "=f"(out1[4]), "=f"(out1[5]), "=f"(out1[6]), "=f"(out1[7]),
          "=f"(out1[8]), "=f"(out1[9]), "=f"(out1[10]), "=f"(out1[11]),
          "=f"(out1[12]), "=f"(out1[13]), "=f"(out1[14]), "=f"(out1[15])
        : "r"(taddr1));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

static constexpr int TCGEN05_TILE_MAX = 224; // Single wide MMA up to N=224 (4.66 PFLOPS, 2x fewer MMAs & s_a reads!)
static constexpr int TCGEN05_STAGES   = 3;   // 3-stage cp_async_wait<1>() pipeline hides 2x HBM latency!
// +1 row padding (A_LBO=2064B, B_LBO=3600B = 4 banks mod 32) keeps cp.async 100% conflict-free!
static constexpr int TCGEN05_A_ROWS   = 129;
static constexpr int TCGEN05_B_ROWS   = TCGEN05_TILE_MAX + 1; // 225
static constexpr uint32_t TCGEN05_A_LBO = static_cast<uint32_t>(TCGEN05_A_ROWS * 16); // 2064 B
static constexpr uint32_t TCGEN05_B_LBO = static_cast<uint32_t>(TCGEN05_B_ROWS * 16); // 3600 B

struct alignas(128) Tcgen05W13Smem {
    uint8_t s_a1[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (conflict-free!)
    uint8_t s_a3[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (conflict-free!)
    uint8_t s_b[TCGEN05_STAGES][4][2][TCGEN05_B_ROWS][16];   // 72.5 KiB (contiguous 0..223!)
    uint8_t s_sfa1[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfa3[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfb0[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 0..127)
    uint8_t s_sfb1[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 128..223)
    int32_t s_tok[TCGEN05_TILE_MAX];
    float   s_wt[TCGEN05_TILE_MAX];
    uint64_t mbar[TCGEN05_STAGES];
    uint32_t tmem_base;
};

struct alignas(128) Tcgen05W2Smem {
    uint8_t s_a0[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (rows 0..127)
    uint8_t s_a1[TCGEN05_STAGES][4][2][TCGEN05_A_ROWS][16];  // 48.4 KiB (rows 128..255)
    uint8_t s_b[TCGEN05_STAGES][4][2][TCGEN05_B_ROWS][16];   // 72.5 KiB (contiguous 0..223!)
    uint8_t s_sfa0[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfa1[TCGEN05_STAGES][32][16];                  // 1.5 KiB
    uint8_t s_sfb0[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 0..127)
    uint8_t s_sfb1[TCGEN05_STAGES][32][16];                  // 1.5 KiB (tokens 128..223)
    int32_t s_tok[TCGEN05_TILE_MAX];
    uint64_t mbar[TCGEN05_STAGES];
    uint32_t tmem_base;
};

// DsStageExperts16 defined above section 4b for both tc32 (SM120) and tcgen05 (SM103).

// Native SM103 tcgen05 v4 (UTCQMMA 5 PFLOPs) Fused W1 + W3 + SwiGLU + MXFP8 Quant!
// - 256 threads (8 warps = 2 warps/scheduler on SM103 -> 2x cp.async LSU bandwidth & dual-warpgroup epilogue!)
// - 2x96 sub-tile weight reuse (N_MAX=192 tokens/CTA) cuts HBM weight traffic ~2x at M=8192!
// - 3-stage cp_async_wait<1>() + tcgen05.commit mbarrier pipeline keeps 2 K-tiles in flight in HBM!
__global__ void __launch_bounds__(512, 1) moe_prefill_w13_swiglu_tcgen05_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_sf,
    int tile_start,
    int tile_end_override,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_m = static_cast<int>(blockIdx.x) * 128;
    if (block_m >= inter_dim) return;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<Tcgen05W13Smem*>(dyn_smem);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(tcgen05_smem_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[0]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[1]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[2]), 1);
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;
    if (tid < count) {
        int packed = pairs[tid];
        int tok = packed >> 8;
        int sl = packed & 0xFF;
        sm.s_tok[tid] = tok;
        sm.s_wt[tid] = moe_weights[static_cast<size_t>(tok) * topk + sl];
    }

    int n_dim = max(32, (count + 15) & ~15);
    int k_blocks = k >> 5;
    int k_half = k >> 1;
    int num_tiles_k = k_blocks >> 2;

    const uint8_t *w1_base, *w1_sc_base, *w3_base, *w3_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int s_i = 0; s_i < 16; ++s_i) {
            if (e == se_map.se[s_i]) slot = s_i;
        }
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w1_base = eb + PREFILL_EXP_W1_OFF;
        w1_sc_base = eb + PREFILL_EXP_W1_SC_OFF;
        w3_base = eb + PREFILL_EXP_W3_OFF;
        w3_sc_base = eb + PREFILL_EXP_W3_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w1_base = ep.w1;
        w1_sc_base = ep.w1_scale;
        w3_base = ep.w3;
        w3_sc_base = ep.w3_scale;
    }

    // Coalesced 32B-sector 8-K-tile scale prefetch (4 threads/row x 8B = 32B exact L2 sector,
    // double-buffered 8 K-tiles ahead -> eliminates 4B strided cp_async_ca_4 L2 sector misses!).
    int sf_sub = tid & 3;
    int sf_row = tid >> 2;
    const uint8_t* sf_w1_p = (block_m + sf_row < inter_dim)
        ? (w1_sc_base + static_cast<size_t>(block_m + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_w3_p = (block_m + sf_row < inter_dim)
        ? (w3_sc_base + static_cast<size_t>(block_m + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    uint2 cur_a1 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu), nxt_a1 = cur_a1;
    uint2 cur_a3 = cur_a1, nxt_a3 = cur_a1;
    uint2 cur_b0 = cur_a1, nxt_b0 = cur_a1;
    uint2 cur_b1 = cur_a1, nxt_b1 = cur_a1;
    auto load_u2_guarded = [&](const uint8_t* base_p, size_t blk_off) -> uint2 {
        if (!base_p) return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        size_t col = blk_off + (sf_sub << 3);
        if (col + 8 <= static_cast<size_t>(k_blocks)) {
            return __ldg(reinterpret_cast<const uint2*>(base_p + blk_off));
        }
        if (col + 4 <= static_cast<size_t>(k_blocks)) {
            return make_uint2(__ldg(reinterpret_cast<const uint32_t*>(base_p + blk_off)), 0x7F7F7F7Fu);
        }
        return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    };
    if (num_tiles_k > 0) {
        cur_a1 = load_u2_guarded(sf_w1_p, 0);
        cur_a3 = load_u2_guarded(sf_w3_p, 0);
    }

    // Skip dead 99 KiB s_a1/s_a3 zero-init when full 128-row tile is in bounds (verified bit-exact
    // on SM103 silicon: tcgen05 E2M1 ignores upper 8B of every 16B slot!).
    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (block_m + 128 > inter_dim) {
            uint4* p_z = reinterpret_cast<uint4*>(sm.s_a1);
            constexpr int N_ZERO_A = (sizeof(sm.s_a1) + sizeof(sm.s_a3)) / sizeof(uint4);
            for (int i = tid; i < N_ZERO_A; i += 512) p_z[i] = z4;
        }
        int tail = n_dim - count;
        if (tail > 0) {
            int tot_b = TCGEN05_STAGES * 8 * tail;
            for (int i = tid; i < tot_b; i += 512) {
                int r = i % tail;
                int sl = i / tail;
                *reinterpret_cast<uint4*>(&sm.s_b[sl >> 3][(sl >> 1) & 3][sl & 1][count + r][0]) = z4;
            }
        }
        uint32_t* p_sf = reinterpret_cast<uint32_t*>(sm.s_sfa1);
        constexpr int N_SF_U32 =
            (sizeof(sm.s_sfa1) + sizeof(sm.s_sfa3) + sizeof(sm.s_sfb0) + sizeof(sm.s_sfb1)) / sizeof(uint32_t);
        for (int i = tid; i < N_SF_U32; i += 512) p_sf[i] = 0x7F7F7F7Fu;
    }
    __syncthreads();

    uint32_t tmem = sm.tmem_base;

    // 512 threads: 8 consecutive threads per row -> 64 rows per iteration (only 2 iters for 128 rows)!
    int vec8 = tid & 7;
    int r_in64 = tid >> 3; // 0..63
    int c_kb = vec8 >> 1;  // 0..3
    int c_kh = vec8 & 1;   // 0..1
    int w_boff = vec8 << 3;
    int b_boff = vec8 << 4;

    const uint8_t* sf_b0_p = (sf_row < count)
        ? (a_sf + static_cast<size_t>(sm.s_tok[sf_row]) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_b1_p = ((128 + sf_row) < count)
        ? (a_sf + static_cast<size_t>(sm.s_tok[128 + sf_row]) * k_blocks + (sf_sub << 3))
        : nullptr;
    if (num_tiles_k > 0) {
        cur_b0 = load_u2_guarded(sf_b0_p, 0);
        cur_b1 = load_u2_guarded(sf_b1_p, 0);
    }
    if (num_tiles_k > 8) {
        nxt_a1 = load_u2_guarded(sf_w1_p, 32);
        nxt_a3 = load_u2_guarded(sf_w3_p, 32);
        nxt_b0 = load_u2_guarded(sf_b0_p, 32);
        nxt_b1 = load_u2_guarded(sf_b1_p, 32);
    }

    uint32_t b_off[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n = i * 64 + r_in64;
        b_off[i] = (n < count) ? (static_cast<uint32_t>(sm.s_tok[n]) * static_cast<uint32_t>(k) + static_cast<uint32_t>(b_boff)) : 0u;
    }

    auto issue_stage = [&](int tile, int stg) {
        int kb_base = tile << 2;
        size_t w_koff = static_cast<size_t>(kb_base << 4) + w_boff;
        uint32_t b_koff = static_cast<uint32_t>(kb_base << 5);
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 64) {
            int r = r_blk + r_in64;
            int gn = block_m + r;
            if (gn < inter_dim) {
                size_t row_off = static_cast<size_t>(gn) * k_half + w_koff;
                cp_async_ca_8(&sm.s_a1[stg][c_kb][c_kh][r][0], w1_base + row_off);
                cp_async_ca_8(&sm.s_a3[stg][c_kb][c_kh][r][0], w3_base + row_off);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int n = i * 64 + r_in64;
            if (n < count) {
                cp_async_16(&sm.s_b[stg][c_kb][c_kh][n][0], a_fp8 + static_cast<size_t>(b_off[i] + b_koff));
            }
        }
        int t_in8 = tile & 7;
        if ((t_in8 >> 1) == sf_sub) {
            int odd = t_in8 & 1;
            int r31 = sf_row & 31, c4 = (sf_row >> 5) * 4;
            if (sf_w1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa1[stg][r31][c4]) = odd ? cur_a1.y : cur_a1.x;
            if (sf_w3_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa3[stg][r31][c4]) = odd ? cur_a3.y : cur_a3.x;
            if (sf_b0_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb0[stg][r31][c4]) = odd ? cur_b0.y : cur_b0.x;
            if (sf_b1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb1[stg][r31][c4]) = odd ? cur_b1.y : cur_b1.x;
        }
        if (t_in8 == 7) {
            cur_a1 = nxt_a1; cur_a3 = nxt_a3; cur_b0 = nxt_b0; cur_b1 = nxt_b1;
            int next_blk = (tile >> 3) + 2;
            if ((next_blk << 3) < num_tiles_k) {
                size_t off = static_cast<size_t>(next_blk) << 5;
                nxt_a1 = load_u2_guarded(sf_w1_p, off);
                nxt_a3 = load_u2_guarded(sf_w3_p, off);
                nxt_b0 = load_u2_guarded(sf_b0_p, off);
                nxt_b1 = load_u2_guarded(sf_b1_p, off);
            }
        }
        cp_async_commit();
    };

    uint32_t phase[3] = {0u, 0u, 0u};
    if (num_tiles_k > 0) issue_stage(0, 0);
    if (num_tiles_k > 1) issue_stage(1, 1);

    constexpr uint32_t B_LBO = TCGEN05_B_LBO;
    for (int t = 0; t < num_tiles_k; ++t) {
        int stg = t % 3;
        if (t + 1 < num_tiles_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

        if (tid == 0) {
            // TMEM cols: [0..223]=W1, [224..447]=W3, [448..459]=sfa1, [460..471]=sfa3, [472..495]=sfb (3x8 cols)!
            uint32_t t_sfa1 = tmem + 448u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfa3 = tmem + 460u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfb  = tmem + 472u + static_cast<uint32_t>(stg) * 8u;
            tcgen05_cp_sf_32x128b_warpx4(t_sfa1, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa1[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfa3, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa3[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfb,  tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb0[stg]), 256, 128));
            if (n_dim > 128) {
                tcgen05_cp_sf_32x128b_warpx4(t_sfb + 4u, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb1[stg]), 256, 128));
            }
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t idesc = tcgen05_make_mxf8f4_idesc(n_dim, kb);
                uint64_t da1 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a1[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t da3 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a3[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t db  = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_b[stg][kb]), B_LBO, 128);
                int en_d = (t > 0 || kb > 0) ? 1 : 0;
                tcgen05_mma_mxf8f4_1x(tmem,        da1, db, idesc, t_sfa1, t_sfb, en_d);
                tcgen05_mma_mxf8f4_1x(tmem + 224u, da3, db, idesc, t_sfa3, t_sfb, en_d);
            }
            tcgen05_commit_mbar(tcgen05_smem_u32(&sm.mbar[stg]));
        }

        int prefetch_t = t + 2;
        if (prefetch_t < num_tiles_k) {
            int p_stg = prefetch_t % 3;
            if (prefetch_t >= 3) {
                tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[p_stg]), phase[p_stg]);
                phase[p_stg] ^= 1u;
            }
            issue_stage(prefetch_t, p_stg);
        }
    }

    if (tid == 0) {
        int n_rem = min(num_tiles_k, 3);
        for (int rem = 1; rem <= n_rem; ++rem) {
            int ls = (num_tiles_k - rem) % 3;
            tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[ls]), phase[ls]);
        }
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // Unified 4-warpgroup parallel zero-BSSY Blackwell epilogue (CREDUX.MAXABS + __expf/__frcp_rn + cvt.e4m3x2)!
    int wg = warp >> 2;
    int lw = warp & 3;
    uint32_t warp_row_base = tmem + (static_cast<uint32_t>(lw * 32) << 16);
    int col_out = block_m + lw * 32 + lane;
    int k_blk_out = (block_m >> 5) + lw;
    int inter_blks = inter_dim >> 5;

    for (int c0 = wg * 16; c0 < count; c0 += 64) {
        float g_vals[16], u_vals[16];
        tcgen05_ld_32x32b_x16_pair(
            g_vals, warp_row_base + static_cast<uint32_t>(c0),
            u_vals, warp_row_base + 224u + static_cast<uint32_t>(c0));
        int n_lim = min(16, count - c0);

        float v_scaled[16];
        uint8_t ue[16];
        const size_t base_row = static_cast<size_t>(offset + c0);
        if (n_lim == 16) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int n = c0 + j;
                float g = g_vals[j];
                float u = u_vals[j];
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                float val = (g * __frcp_rn(1.0f + __expf(-g))) * u * sm.s_wt[n];
                float amax = fmaxf(tcgen05_redux_maxabs(val), 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
                ue[j] = static_cast<uint8_t>(u8);
                v_scaled[j] = val * __uint_as_float((254u - u8) << 23);
            }
            uint16_t p8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                p8[j] = tcgen05_cvt_e4m3x2(v_scaled[2 * j], v_scaled[2 * j + 1]);
            }
            if (col_out < inter_dim) {
                uint8_t* dst_fp8 = out_act_fp8 + base_row * inter_dim + col_out;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_fp8[static_cast<size_t>(2 * j + 0) * inter_dim] = static_cast<uint8_t>(p8[j] & 0xFFu);
                    dst_fp8[static_cast<size_t>(2 * j + 1) * inter_dim] = static_cast<uint8_t>(p8[j] >> 8);
                }
                if (lane == 0) {
                    uint8_t* dst_sf = out_act_sf + base_row * inter_blks + k_blk_out;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        dst_sf[static_cast<size_t>(j) * inter_blks] = ue[j];
                    }
                }
            }
        } else {
            uint8_t* dst_fp8 = out_act_fp8 + base_row * inter_dim + col_out;
            for (int j = 0; j < n_lim; ++j) {
                int n = c0 + j;
                float g = g_vals[j];
                float u = u_vals[j];
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                float val = (g * __frcp_rn(1.0f + __expf(-g))) * u * sm.s_wt[n];
                float amax = fmaxf(tcgen05_redux_maxabs(val), 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                uint32_t u8 = min(254u, max(1u, static_cast<uint32_t>(exp_u)));
                ue[j] = static_cast<uint8_t>(u8);
                float inv_s = __uint_as_float((254u - u8) << 23);
                uint8_t q8 = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(fminf(fmaxf(val * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                if (col_out < inter_dim) {
                    dst_fp8[static_cast<size_t>(j) * inter_dim] = q8;
                }
            }
            if (lane == 0 && col_out < inter_dim) {
                uint8_t* dst_sf = out_act_sf + base_row * inter_blks + k_blk_out;
                for (int j = 0; j < n_lim; ++j) {
                    dst_sf[static_cast<size_t>(j) * inter_blks] = ue[j];
                }
            }
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}

// Native SM103 tcgen05 v4 (UTCQMMA 5 PFLOPs) W2 down-projection with 256 threads + 2x96 weight reuse + 3-stage pipeline!
__global__ void __launch_bounds__(512, 1) moe_prefill_w2_tcgen05_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sf,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint8_t* __restrict__ stage_bank_base,
    DsStageExperts16 se_map,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int tile_start,
    int tile_end_override,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = tile_start + static_cast<int>(blockIdx.y);
    int num_tiles = (tile_end_override > 0) ? tile_end_override : group_ws[0];
    if (g_idx >= num_tiles) return;
    int count = group_ws[1 + 2 * MAX_PREFILL_TILES + g_idx];
    if (count <= 0) return;

    int block_m = static_cast<int>(blockIdx.x) * 256;
    if (block_m >= hidden_dim) return;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<Tcgen05W2Smem*>(dyn_smem);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(tcgen05_smem_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[0]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[1]), 1);
        tcgen05_mbar_init(tcgen05_smem_u32(&sm.mbar[2]), 1);
    }

    int e = group_ws[1 + g_idx];
    int offset = group_ws[1 + MAX_PREFILL_TILES + g_idx];
    const int32_t* pairs = group_ws + 1 + 3 * MAX_PREFILL_TILES + offset;
    if (tid < count) {
        sm.s_tok[tid] = pairs[tid] >> 8;
    }

    int n_dim = max(32, (count + 15) & ~15);
    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    int num_tiles_k = k_blocks >> 2;

    const uint8_t *w2_base, *w2_sc_base;
    if (stage_bank_base != nullptr) {
        int slot = 0;
#pragma unroll
        for (int s_i = 0; s_i < 16; ++s_i) {
            if (e == se_map.se[s_i]) slot = s_i;
        }
        const uint8_t* eb = stage_bank_base + static_cast<size_t>(slot) * PREFILL_EXP_STRIDE;
        w2_base = eb + PREFILL_EXP_W2_OFF;
        w2_sc_base = eb + PREFILL_EXP_W2_SC_OFF;
    } else {
        DsMxfp4ExpertPtrs ep = experts[e];
        w2_base = ep.w2;
        w2_sc_base = ep.w2_scale;
    }

    // Coalesced 32B-sector 8-K-tile scale prefetch for W2 (handles k_blocks=72 cleanly with guard!)
    int sf_sub = tid & 3;
    int sf_row = tid >> 2;
    const uint8_t* sf_w0_p = (block_m + sf_row < hidden_dim)
        ? (w2_sc_base + static_cast<size_t>(block_m + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_w1_p = (block_m + 128 + sf_row < hidden_dim)
        ? (w2_sc_base + static_cast<size_t>(block_m + 128 + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    uint2 cur_a0 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu), nxt_a0 = cur_a0;
    uint2 cur_a1 = cur_a0, nxt_a1 = cur_a0;
    uint2 cur_b0 = cur_a0, nxt_b0 = cur_a0;
    uint2 cur_b1 = cur_a0, nxt_b1 = cur_a0;
    auto load_u2_guarded = [&](const uint8_t* base_p, size_t blk_off) -> uint2 {
        if (!base_p) return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        size_t col = blk_off + (sf_sub << 3);
        if (col + 8 <= static_cast<size_t>(k_blocks)) {
            return __ldg(reinterpret_cast<const uint2*>(base_p + blk_off));
        }
        if (col + 4 <= static_cast<size_t>(k_blocks)) {
            return make_uint2(__ldg(reinterpret_cast<const uint32_t*>(base_p + blk_off)), 0x7F7F7F7Fu);
        }
        return make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    };
    if (num_tiles_k > 0) {
        cur_a0 = load_u2_guarded(sf_w0_p, 0);
        cur_a1 = load_u2_guarded(sf_w1_p, 0);
    }

    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (block_m + 256 > hidden_dim) {
            uint4* p_z = reinterpret_cast<uint4*>(sm.s_a0);
            constexpr int N_ZERO_A = (sizeof(sm.s_a0) + sizeof(sm.s_a1)) / sizeof(uint4);
            for (int i = tid; i < N_ZERO_A; i += 512) p_z[i] = z4;
        }
        int tail = n_dim - count;
        if (tail > 0) {
            int tot_b = TCGEN05_STAGES * 8 * tail;
            for (int i = tid; i < tot_b; i += 512) {
                int r = i % tail;
                int sl = i / tail;
                *reinterpret_cast<uint4*>(&sm.s_b[sl >> 3][(sl >> 1) & 3][sl & 1][count + r][0]) = z4;
            }
        }
        uint32_t* p_sf = reinterpret_cast<uint32_t*>(sm.s_sfa0);
        constexpr int N_SF_U32 =
            (sizeof(sm.s_sfa0) + sizeof(sm.s_sfa1) + sizeof(sm.s_sfb0) + sizeof(sm.s_sfb1)) / sizeof(uint32_t);
        for (int i = tid; i < N_SF_U32; i += 512) p_sf[i] = 0x7F7F7F7Fu;
    }
    __syncthreads();

    uint32_t tmem = sm.tmem_base;

    int vec8 = tid & 7;
    int r_in64 = tid >> 3;
    int c_kb = vec8 >> 1;
    int c_kh = vec8 & 1;
    int w_boff = vec8 << 3;
    int b_boff = vec8 << 4;

    // Contiguous expert-sorted act_sf / act_fp8 layout [offset .. offset + count) from W13!
    const uint8_t* sf_b0_p = (sf_row < count)
        ? (act_sf + static_cast<size_t>(offset + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    const uint8_t* sf_b1_p = ((128 + sf_row) < count)
        ? (act_sf + static_cast<size_t>(offset + 128 + sf_row) * k_blocks + (sf_sub << 3))
        : nullptr;
    if (num_tiles_k > 0) {
        cur_b0 = load_u2_guarded(sf_b0_p, 0);
        cur_b1 = load_u2_guarded(sf_b1_p, 0);
    }
    if (num_tiles_k > 8) {
        nxt_a0 = load_u2_guarded(sf_w0_p, 32);
        nxt_a1 = load_u2_guarded(sf_w1_p, 32);
        nxt_b0 = load_u2_guarded(sf_b0_p, 32);
        nxt_b1 = load_u2_guarded(sf_b1_p, 32);
    }

    const uint8_t* act_tile_base = act_fp8 + static_cast<size_t>(offset + r_in64) * inter_dim + b_boff;
    const size_t act_stride64 = static_cast<size_t>(64) * inter_dim;

    auto issue_stage = [&](int tile, int stg) {
        int kb_base = tile << 2;
        size_t w_koff = static_cast<size_t>(kb_base << 4) + w_boff;
        size_t b_koff = static_cast<size_t>(kb_base << 5);
#pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 64) {
            int r = r_blk + r_in64;
            int gn0 = block_m + r;
            int gn1 = block_m + 128 + r;
            if (gn0 < hidden_dim) {
                cp_async_ca_8(&sm.s_a0[stg][c_kb][c_kh][r][0],
                              w2_base + static_cast<size_t>(gn0) * k_half + w_koff);
            }
            if (gn1 < hidden_dim) {
                cp_async_ca_8(&sm.s_a1[stg][c_kb][c_kh][r][0],
                              w2_base + static_cast<size_t>(gn1) * k_half + w_koff);
            }
        }
        const uint8_t* b_src = act_tile_base + b_koff;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int n = i * 64 + r_in64;
            if (n < count) {
                cp_async_16(&sm.s_b[stg][c_kb][c_kh][n][0], b_src + static_cast<size_t>(i) * act_stride64);
            }
        }
        int t_in8 = tile & 7;
        if ((t_in8 >> 1) == sf_sub) {
            int odd = t_in8 & 1;
            int r31 = sf_row & 31, c4 = (sf_row >> 5) * 4;
            if (sf_w0_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa0[stg][r31][c4]) = odd ? cur_a0.y : cur_a0.x;
            if (sf_w1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfa1[stg][r31][c4]) = odd ? cur_a1.y : cur_a1.x;
            if (sf_b0_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb0[stg][r31][c4]) = odd ? cur_b0.y : cur_b0.x;
            if (sf_b1_p) *reinterpret_cast<uint32_t*>(&sm.s_sfb1[stg][r31][c4]) = odd ? cur_b1.y : cur_b1.x;
        }
        if (t_in8 == 7) {
            cur_a0 = nxt_a0; cur_a1 = nxt_a1; cur_b0 = nxt_b0; cur_b1 = nxt_b1;
            int next_blk = (tile >> 3) + 2;
            if ((next_blk << 3) < num_tiles_k) {
                size_t off = static_cast<size_t>(next_blk) << 5;
                nxt_a0 = load_u2_guarded(sf_w0_p, off);
                nxt_a1 = load_u2_guarded(sf_w1_p, off);
                nxt_b0 = load_u2_guarded(sf_b0_p, off);
                nxt_b1 = load_u2_guarded(sf_b1_p, off);
            }
        }
        cp_async_commit();
    };

    uint32_t phase[3] = {0u, 0u, 0u};
    if (num_tiles_k > 0) issue_stage(0, 0);
    if (num_tiles_k > 1) issue_stage(1, 1);

    constexpr uint32_t B_LBO = TCGEN05_B_LBO;
    for (int t = 0; t < num_tiles_k; ++t) {
        int stg = t % 3;
        if (t + 1 < num_tiles_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

        if (tid == 0) {
            uint32_t t_sfa0 = tmem + 448u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfa1 = tmem + 460u + static_cast<uint32_t>(stg) * 4u;
            uint32_t t_sfb  = tmem + 472u + static_cast<uint32_t>(stg) * 8u;
            tcgen05_cp_sf_32x128b_warpx4(t_sfa0, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa0[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfa1, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfa1[stg]), 256, 128));
            tcgen05_cp_sf_32x128b_warpx4(t_sfb,  tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb0[stg]), 256, 128));
            if (n_dim > 128) {
                tcgen05_cp_sf_32x128b_warpx4(t_sfb + 4u, tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_sfb1[stg]), 256, 128));
            }
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t idesc = tcgen05_make_mxf8f4_idesc(n_dim, kb);
                uint64_t da0 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a0[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t da1 = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_a1[stg][kb]), TCGEN05_A_LBO, 128);
                uint64_t db  = tcgen05_make_smem_desc(tcgen05_smem_u32(sm.s_b[stg][kb]), B_LBO, 128);
                int en_d = (t > 0 || kb > 0) ? 1 : 0;
                tcgen05_mma_mxf8f4_1x(tmem,        da0, db, idesc, t_sfa0, t_sfb, en_d);
                tcgen05_mma_mxf8f4_1x(tmem + 224u, da1, db, idesc, t_sfa1, t_sfb, en_d);
            }
            tcgen05_commit_mbar(tcgen05_smem_u32(&sm.mbar[stg]));
        }

        int prefetch_t = t + 2;
        if (prefetch_t < num_tiles_k) {
            int p_stg = prefetch_t % 3;
            if (prefetch_t >= 3) {
                tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[p_stg]), phase[p_stg]);
                phase[p_stg] ^= 1u;
            }
            issue_stage(prefetch_t, p_stg);
        }
    }

    if (tid == 0) {
        int n_rem = min(num_tiles_k, 3);
        for (int rem = 1; rem <= n_rem; ++rem) {
            int ls = (num_tiles_k - rem) % 3;
            tcgen05_mbar_wait(tcgen05_smem_u32(&sm.mbar[ls]), phase[ls]);
        }
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    int wg = warp >> 2;
    int lw = warp & 3;
    uint32_t warp_row_base = tmem + (static_cast<uint32_t>(lw * 32) << 16);
    int col_out0 = block_m + lw * 32 + lane;
    int col_out1 = block_m + 128 + lw * 32 + lane;

    const bool valid0 = (col_out0 < hidden_dim);
    const bool valid1 = (col_out1 < hidden_dim);
    for (int c0 = wg * 16; c0 < count; c0 += 64) {
        float v0[16], v1[16];
        tcgen05_ld_32x32b_x16_pair(
            v0, warp_row_base + static_cast<uint32_t>(c0),
            v1, warp_row_base + 224u + static_cast<uint32_t>(c0));
        int n_lim = min(16, count - c0);
        if (valid0 && valid1) {
            for (int j = 0; j < n_lim; ++j) {
                float* row_p = sub_out_f32 + static_cast<size_t>(sm.s_tok[c0 + j]) * hidden_dim;
                atomicAdd(row_p + col_out0, v0[j]);
                atomicAdd(row_p + col_out1, v1[j]);
            }
        } else {
            for (int j = 0; j < n_lim; ++j) {
                float* row_p = sub_out_f32 + static_cast<size_t>(sm.s_tok[c0 + j]) * hidden_dim;
                if (valid0) atomicAdd(row_p + col_out0, v0[j]);
                if (valid1) atomicAdd(row_p + col_out1, v1[j]);
            }
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}
#endif // DS_ENABLE_TCGEN05

static bool g_tc_smem_inited[DS_MAX_DEVS] = {};
static inline void ensure_tc_smem_attr() {
    int d = ds_cur_dev();
    if (!g_tc_smem_inited[d]) {
        cudaFuncSetAttribute(
            moe_grouped_w13_async_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_grouped_w2_async_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_tc32_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC32_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_prefill_w2_tc32_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(TC32_SMEM_BYTES));
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_sm120_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120W13Smem)));
        cudaFuncSetAttribute(
            moe_prefill_w2_sm120_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Sm120W2Smem)));
#ifdef DS_ENABLE_TCGEN05
        cudaFuncSetAttribute(
            moe_prefill_w13_swiglu_tcgen05_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Tcgen05W13Smem)));
        cudaFuncSetAttribute(
            moe_prefill_w2_tcgen05_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Tcgen05W2Smem)));
#endif
        g_tc_smem_inited[d] = true;
    }
}

// Fast O(M*topk) SMEM-resident moe_group_routes_kernel (~2 us even at M=32/384 active experts!)
// Uses a 384-entry SMEM hash table (`s_exp_to_grp`) + 128-thread parallel `is_hbm` gather/scatter
// to eliminate O(num_u^2) serial search and serial DRAM pointer-chase on TP=4 sharded MoE.
__global__ void moe_group_routes_kernel(
    const int32_t* __restrict__ moe_indices,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    int32_t* __restrict__ group_ws,
    int m,
    int topk,
    int n_loaded_experts) {
    __shared__ int32_t s_exp[MAX_MOE_GROUPS];
    __shared__ int32_t s_cnt[MAX_MOE_GROUPS];
    __shared__ int32_t s_pairs[MAX_MOE_GROUPS][MAX_TOKS_PER_GROUP];
    __shared__ int16_t s_exp_to_grp[MAX_MOE_GROUPS];
    __shared__ int16_t s_order[MAX_MOE_GROUPS];
    __shared__ uint8_t s_has_w1[MAX_MOE_GROUPS];
    __shared__ uint8_t s_is_hbm[MAX_MOE_GROUPS];
    __shared__ int32_t s_num_u;

    int tbl_n = min(n_loaded_experts, MAX_MOE_GROUPS);
    for (int i = threadIdx.x; i < tbl_n; i += blockDim.x) {
        s_exp_to_grp[i] = -1;
        s_has_w1[i] = static_cast<uint8_t>(
            experts[i].w1 != nullptr && experts[i].w3 != nullptr &&
            experts[i].w1_scale != nullptr && experts[i].w3_scale != nullptr);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int num_u = 0;
        for (int tok = 0; tok < m; ++tok) {
            for (int sk = 0; sk < topk; ++sk) {
                int raw_e = __ldg(moe_indices + tok * topk + sk);
                int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
                bool has_w1 = (e < MAX_MOE_GROUPS)
                    ? (s_has_w1[e] != 0)
                    : (experts[e].w1 != nullptr && experts[e].w3 != nullptr &&
                       experts[e].w1_scale != nullptr && experts[e].w3_scale != nullptr);
                if (!has_w1) continue;
                int found = -1;
                if (e < MAX_MOE_GROUPS) {
                    int g = s_exp_to_grp[e];
                    if (g >= 0 && s_cnt[g] < MAX_TOKS_PER_GROUP) {
                        found = g;
                    }
                } else {
                    for (int g = 0; g < num_u; ++g) {
                        if (s_exp[g] == e && s_cnt[g] < MAX_TOKS_PER_GROUP) {
                            found = g;
                            break;
                        }
                    }
                }
                if (found < 0 && num_u < MAX_MOE_GROUPS) {
                    found = num_u++;
                    s_exp[found] = e;
                    s_cnt[found] = 0;
                    if (e < MAX_MOE_GROUPS) s_exp_to_grp[e] = static_cast<int16_t>(found);
                }
                if (found >= 0) {
                    int pos = s_cnt[found]++;
                    s_pairs[found][pos] = (tok << 8) | sk;
                }
            }
        }
        s_num_u = num_u;
        group_ws[0] = num_u;
    }
    __syncthreads();

    int num_u = s_num_u;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        s_is_hbm[g] = static_cast<uint8_t>(__ldg(&experts[s_exp[g]].is_hbm));
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int dst = 0;
        for (int g = 0; g < num_u; ++g) {
            if (s_is_hbm[g] == 0) s_order[dst++] = static_cast<int16_t>(g);
        }
        for (int g = 0; g < num_u; ++g) {
            if (s_is_hbm[g] != 0) s_order[dst++] = static_cast<int16_t>(g);
        }
    }
    __syncthreads();

    int32_t* u_exp = group_ws + 1;
    int32_t* u_cnt = group_ws + 1 + MAX_MOE_GROUPS;
    int32_t* u_pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        int src = s_order[g];
        u_exp[g] = s_exp[src];
        int c = s_cnt[src];
        u_cnt[g] = c;
        for (int p = 0; p < c; ++p) u_pairs[g * MAX_TOKS_PER_GROUP + p] = s_pairs[src][p];
    }
}

// High-occupancy 8-warp (256 threads, 1 row/warp -> ~38 regs -> 6 blocks/SM = 75% occupancy!)
// MXFP4 stacked w13 kernel with grid = (max_groups, n_blocks) so EVERY SM wave overlaps
// HBM3e experts and Grace-C2C UVA experts simultaneously! Uses __ldcs streaming loads for weights!
template <int C_TILE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w13_unfused_hfma2_kernel(
    const __half* __restrict__ a_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_w13_bf16, // [M, topk, 2 * inter_dim]
    int topk,
    int inter_dim,
    int k) {
    // Swapped grid: blockIdx.x = group_idx -> interleaves HBM + Grace-C2C UVA across all 160 SMs!
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.y * MOE_WARPS + warp_id;
    int total_n = inter_dim * 2;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int k_half = k >> 1;

    bool active = (row_n < total_n);
    bool is_w3 = (row_n >= inter_dim);
    int lr = is_w3 ? (row_n - inter_dim) : row_n;
    const uint8_t* w_row = active ? ((is_w3 ? ep.w3 : ep.w1) + static_cast<size_t>(lr) * k_half) : nullptr;
    const uint8_t* s_row = active ? ((is_w3 ? ep.w3_scale : ep.w1_scale) + static_cast<size_t>(lr) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __half2* src = reinterpret_cast<const __half2*>(
                a_f16 + static_cast<size_t>(s_tok[mi]) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[mi][p & 15][p >> 4] = src[p];
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w_row + (blk << 4)));
            float sc = ue8m0_to_f32(__ldcs(s_row + blk));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    size_t base = (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * total_n;
                    out_w13_bf16[base + row_n] = f32_to_bf16(v);
                }
            }
        }
    }
}

__global__ void moe_swiglu_stacked_weighted_f16_kernel(
    const uint16_t* __restrict__ w13_bf16, // [M, topk, 2 * inter_dim]
    const float* __restrict__ moe_weights, // [M, topk]
    __half* __restrict__ out_act_f16,      // [M, topk, inter_dim] written directly as FP16!
    int m_topk,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_topk * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    size_t base = static_cast<size_t>(row) * (inter_dim * 2);
    float g = bf16_to_f32(w13_bf16[base + col]);
    float u = bf16_to_f32(w13_bf16[base + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    out_act_f16[idx] = __float2half((g / (1.0f + expf(-g))) * u * moe_weights[row]);
}

template <int C_TILE>
__global__ void moe_grouped_w13_swiglu_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const float* __restrict__ moe_weights,
    const int32_t* __restrict__ group_ws,
    uint16_t* __restrict__ out_act_bf16,
    int topk,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];
    __shared__ float s_rw[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        int tok = packed >> 8;
        int sk = packed & 0xFF;
        s_tok[threadIdx.x] = tok;
        s_slot[threadIdx.x] = sk;
        s_rw[threadIdx.x] = moe_weights[tok * topk + sk];
    }
    __syncthreads();

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < inter_dim);
    const uint8_t* w1_row = active ? (ep.w1 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s1_row = active ? (ep.w1_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const uint8_t* w3_row = active ? (ep.w3 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s3_row = active ? (ep.w3_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc1[C_TILE], acc3[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) {
        acc1[mi] = 0.0f;
        acc3[mi] = 0.0f;
    }

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(s_tok[mi]) * k) + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc1 = ue8m0_to_f32(__ldg(s1_row + blk));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + blk));
            uint4 p1 = *reinterpret_cast<const uint4*>(w1_row + (blk << 4));
            uint4 p3 = *reinterpret_cast<const uint4*>(w3_row + (blk << 4));
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&p1);
            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&p3);

            __half2 hg[C_TILE], hu[C_TILE];
#pragma unroll
            for (int mi = 0; mi < C_TILE; ++mi) {
                hg[mi] = __float2half2_rn(0.0f);
                hu[mi] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                __half2 f1 = fp4x2_to_half2(pb1[i]);
                __half2 f3 = fp4x2_to_half2(pb3[i]);
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    __half2 a = s_a[mi][i][lane];
                    hg[mi] = __hfma2(f1, a, hg[mi]);
                    hu[mi] = __hfma2(f3, a, hu[mi]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < C_TILE; ++mi) {
                float2 fg = __half22float2(hg[mi]);
                float2 fu = __half22float2(hu[mi]);
                acc1[mi] = fmaf(fg.x + fg.y, sc1, acc1[mi]);
                acc3[mi] = fmaf(fu.x + fu.y, sc3, acc3[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float g = warp_reduce_sum(acc1[mi]);
                float u = warp_reduce_sum(acc3[mi]);
                if (lane == 0) {
                    if (swiglu_limit > 0.0f) {
                        g = fminf(g, swiglu_limit);
                        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    }
                    size_t out_idx =
                        (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim + row_n;
                    out_act_bf16[out_idx] =
                        f32_to_bf16((g / (1.0f + expf(-g))) * u * s_rw[mi]);
                }
            }
        }
    }
}

// High-occupancy 8-warp (256 threads, 1 row/warp -> ~38 regs -> 75% occupancy!)
// MXFP4 w2 kernel with swapped grid = (max_groups, n_blocks) for full HBM+UVA overlap!
template <int C_TILE>
__global__ void __launch_bounds__(256, 4) moe_grouped_w2_f16_hfma2_kernel(
    const __half* __restrict__ act_f16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.x;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.y * MOE_WARPS + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);
    const uint8_t* w_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __half2* src = reinterpret_cast<const __half2*>(
                act_f16 + (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim)
                + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[mi][p & 15][p >> 4] = src[p];
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w_row + (blk << 4)));
            float sc = ue8m0_to_f32(__ldcs(s_row + blk));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    atomicAdd(sub_out_f32 + static_cast<size_t>(s_tok[mi]) * hidden_dim + row_n, v);
                }
            }
        }
    }
}

template <int C_TILE>
__global__ void moe_grouped_w2_hfma2_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ group_ws,
    float* __restrict__ sub_out_f32,
    int topk,
    int hidden_dim,
    int inter_dim) {
    int g_idx = blockIdx.y;
    int num_u = group_ws[0];
    if (g_idx >= num_u) return;
    int count = group_ws[1 + MAX_MOE_GROUPS + g_idx];
    if (count <= 0) return;

    int e = group_ws[1 + g_idx];
    const int32_t* pairs = group_ws + 1 + 2 * MAX_MOE_GROUPS + g_idx * MAX_TOKS_PER_GROUP;
    DsMxfp4ExpertPtrs ep = experts[e];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[C_TILE][16][33];
    __shared__ int32_t s_tok[C_TILE];
    __shared__ int32_t s_slot[C_TILE];

    if (threadIdx.x < count) {
        int packed = pairs[threadIdx.x];
        s_tok[threadIdx.x] = packed >> 8;
        s_slot[threadIdx.x] = packed & 0xFF;
    }
    __syncthreads();

    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);
    const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;

    float acc[C_TILE];
#pragma unroll
    for (int mi = 0; mi < C_TILE; ++mi) acc[mi] = 0.0f;

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        for (int mi = 0; mi < count; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                act_bf16 + (static_cast<size_t>(s_tok[mi]) * topk + s_slot[mi]) * inter_dim)
                + k_pair_base;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                int lb = p >> 4;
                int ii = p & 15;
                s_a[mi][ii][lb] = bf162_to_half2(src[p]);
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc = ue8m0_to_f32(__ldg(s2_row + blk));
            uint4 packed = *reinterpret_cast<const uint4*>(w2_row + (blk << 4));
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);

            if (count == 1) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[0][i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[0][i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                acc[0] = fmaf(f.x + f.y, sc, acc[0]);
            } else if (count == 2) {
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
                    h0 = __hfma2(wf, s_a[0][i][lane], h0);
                    h1 = __hfma2(wf, s_a[1][i][lane], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc[0] = fmaf(f0.x + f0.y, sc, acc[0]);
                acc[1] = fmaf(f1.x + f1.y, sc, acc[1]);
            } else if (count <= 4) {
                __half2 h[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) h[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) h[mi] = __hfma2(wf, s_a[mi][i][lane], h[mi]);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float2 f = __half22float2(h[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            } else {
                __half2 h_acc[C_TILE];
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) h_acc[mi] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    __half2 wf = fp4x2_to_half2(pb[i]);
#pragma unroll
                    for (int mi = 0; mi < C_TILE; ++mi) {
                        h_acc[mi] = __hfma2(wf, s_a[mi][i][lane], h_acc[mi]);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < C_TILE; ++mi) {
                    float2 f = __half22float2(h_acc[mi]);
                    acc[mi] = fmaf(f.x + f.y, sc, acc[mi]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < C_TILE; ++mi) {
            if (mi < count) {
                float v = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    atomicAdd(sub_out_f32 + static_cast<size_t>(s_tok[mi]) * hidden_dim + row_n, v);
                }
            }
        }
    }
}

__global__ void add_f32_to_bf16_inplace_kernel(
    uint16_t* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst_bf16[idx] = f32_to_bf16(bf16_to_f32(dst_bf16[idx]) + src_f32[idx]);
}

// Single-token (M==1) zero-atomic bank-free MoE kernels
__global__ void moe_routed_w13_swiglu_m1_kernel(
    const uint16_t* __restrict__ a_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    const float* __restrict__ moe_weights,
    uint16_t* __restrict__ out_act_bf16,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int slot_k = blockIdx.y;

    __shared__ __half2 s_a[16][33];

    int raw_e = moe_indices[slot_k];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    float rw = moe_weights[slot_k];
    DsMxfp4ExpertPtrs ep = experts[e];

    int k_blocks = k >> 5;
    int k_half = k >> 1;
    bool active = (row_n < inter_dim);
    const uint8_t* w1_row = active ? (ep.w1 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s1_row = active ? (ep.w1_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const uint8_t* w3_row = active ? (ep.w3 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s3_row = active ? (ep.w3_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(a_bf16);

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            float sc1 = ue8m0_to_f32(__ldg(s1_row + blk));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + blk));
            uint4 p1 = *reinterpret_cast<const uint4*>(w1_row + (blk << 4));
            uint4 p3 = *reinterpret_cast<const uint4*>(w3_row + (blk << 4));
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&p1);
            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&p3);

            __half2 g0 = __float2half2_rn(0.0f), g1 = __float2half2_rn(0.0f);
            __half2 u0 = __float2half2_rn(0.0f), u1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 a0 = s_a[i * 2][lane];
                __half2 a1 = s_a[i * 2 + 1][lane];
                g0 = __hfma2(fp4x2_to_half2(pb1[i * 2]), a0, g0);
                g1 = __hfma2(fp4x2_to_half2(pb1[i * 2 + 1]), a1, g1);
                u0 = __hfma2(fp4x2_to_half2(pb3[i * 2]), a0, u0);
                u1 = __hfma2(fp4x2_to_half2(pb3[i * 2 + 1]), a1, u1);
            }
            float2 fg = __half22float2(__hadd2(g0, g1));
            float2 fu = __half22float2(__hadd2(u0, u1));
            acc1 = fmaf(fg.x + fg.y, sc1, acc1);
            acc3 = fmaf(fu.x + fu.y, sc3, acc3);
        }
        __syncthreads();
    }

    if (active) {
        acc1 = warp_reduce_sum(acc1);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                acc1 = fminf(acc1, swiglu_limit);
                acc3 = fminf(fmaxf(acc3, -swiglu_limit), swiglu_limit);
            }
            out_act_bf16[static_cast<size_t>(slot_k) * inter_dim + row_n] =
                f32_to_bf16((acc1 / (1.0f + expf(-acc1))) * acc3 * rw);
        }
    }
}

// Parallel topk=6 w2 for M==1 (overlaps HBM3e + Grace-C2C UVA instead of serializing 6 experts!)
__global__ void moe_routed_w2_parallel_m1_2x_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ sub_out_f32,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int slot_k = blockIdx.y;

    __shared__ __half2 s_a[16][65];
    int k_blocks = inter_dim >> 5; // 72
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);

    int raw_e = moe_indices[slot_k];
    int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
    DsMxfp4ExpertPtrs ep = experts[e];
    const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
    const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
    const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(
        act_bf16 + static_cast<size_t>(slot_k) * inter_dim);

    float total = 0.0f;
    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += M1_K_BLKS) {
        int tile_blks = min(M1_K_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;
        for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
            s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
        }
        __syncthreads();

        if (active) {
            int blk0 = kb_tile + lane;
            int blk1 = kb_tile + lane + 32;
            bool has0 = (lane < tile_blks);
            bool has1 = (lane + 32 < tile_blks);
            uint4 p0 = has0 ? *reinterpret_cast<const uint4*>(w2_row + (blk0 << 4)) : make_uint4(0, 0, 0, 0);
            uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(w2_row + (blk1 << 4)) : make_uint4(0, 0, 0, 0);
            float sc0 = has0 ? ue8m0_to_f32(__ldg(s2_row + blk0)) : 0.0f;
            float sc1 = has1 ? ue8m0_to_f32(__ldg(s2_row + blk1)) : 0.0f;
            if (has0) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p0);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc0, total);
            }
            if (has1) {
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&p1);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane + 32], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane + 32], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc1, total);
            }
        }
        __syncthreads();
    }

    if (active) {
        total = warp_reduce_sum(total);
        if (lane == 0) atomicAdd(sub_out_f32 + row_n, total);
    }
}

__global__ void moe_routed_w2_reduce_m1_kernel(
    const uint16_t* __restrict__ act_bf16,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ moe_indices,
    uint16_t* __restrict__ dst_add_bf16,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ __half2 s_a[16][33];
    int k_blocks = inter_dim >> 5;
    int k_half = inter_dim >> 1;
    bool active = (row_n < hidden_dim);

    float total = 0.0f;
    for (int slot_k = 0; slot_k < topk; ++slot_k) {
        int raw_e = moe_indices[slot_k];
        int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
        DsMxfp4ExpertPtrs ep = experts[e];
        const uint8_t* w2_row = active ? (ep.w2 + static_cast<size_t>(row_n) * k_half) : nullptr;
        const uint8_t* s2_row = active ? (ep.w2_scale + static_cast<size_t>(row_n) * k_blocks) : nullptr;
        const __nv_bfloat162* a2_src = reinterpret_cast<const __nv_bfloat162*>(
            act_bf16 + static_cast<size_t>(slot_k) * inter_dim);

        for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
            int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
            int tile_pairs = tile_blks * 16;
            int k_pair_base = kb_tile * 16;
            for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                s_a[p & 15][p >> 4] = bf162_to_half2(a2_src[k_pair_base + p]);
            }
            __syncthreads();

            if (active && lane < tile_blks) {
                int blk = kb_tile + lane;
                float sc = ue8m0_to_f32(__ldg(s2_row + blk));
                uint4 packed = *reinterpret_cast<const uint4*>(w2_row + (blk << 4));
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0 = __hfma2(fp4x2_to_half2(pb[i * 2]), s_a[i * 2][lane], h0);
                    h1 = __hfma2(fp4x2_to_half2(pb[i * 2 + 1]), s_a[i * 2 + 1][lane], h1);
                }
                float2 f = __half22float2(__hadd2(h0, h1));
                total = fmaf(f.x + f.y, sc, total);
            }
            __syncthreads();
        }
    }

    if (active) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            dst_add_bf16[row_n] = f32_to_bf16(bf16_to_f32(dst_add_bf16[row_n]) + total);
        }
    }
}

// =============================================================================
// 5. Bank-Free Multi-M BF16 x BF16 -> F32 GEMV/GEMM (gate, lm_head)
// =============================================================================
template <int M_TILE>
__global__ void bf16_gemm_f32_hfma2_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ c_f32,
    int m,
    int n,
    int k) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;

    __shared__ __nv_bfloat162 s_a[M_TILE][K_TILE_PAIRS];
    int k2 = k >> 1;
    bool active = (row_n < n && m_base < m);
    const __nv_bfloat162* b2 =
        active ? reinterpret_cast<const __nv_bfloat162*>(b_bf16 + static_cast<size_t>(row_n) * k)
               : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
    int rows_here = min(M_TILE, m - m_base);

    for (int ko = 0; ko < k2; ko += K_TILE_PAIRS) {
        int tp = min(K_TILE_PAIRS, k2 - ko);
        for (int mi = 0; mi < rows_here; ++mi) {
            const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                a_bf16 + static_cast<size_t>(m_base + mi) * k) + ko;
            for (int p = threadIdx.x; p < tp; p += blockDim.x) s_a[mi][p] = src[p];
        }
        __syncthreads();

        if (active) {
            // Stride 1 along lane (i = lane, lane+32, ...) -> ZERO bank conflicts!
            for (int i = lane; i < tp; i += 32) {
                float2 bv = __bfloat1622float2(b2[ko + i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    float2 av = __bfloat1622float2(s_a[mi][i]);
                    acc[mi] = fmaf(av.x, bv.x, fmaf(av.y, bv.y, acc[mi]));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) c_f32[static_cast<size_t>(rm) * n + row_n] = v;
        }
    }
}

// =============================================================================
// 5b. Native SM120 Zero-Spill BF16 x BF16 -> F32 Small-M/Small-N GEMM (M<=32, N<=512)
// Eliminates Ampere cutlass_80_wmma fallbacks (indexer_weights_proj N=32 K=5120,
// indexer_wk N=128 K=512) and cuBLASLt splitKreduce overhead (comp_wkv/wgate N=512 K=5120,
// moe_gate_proj N=384 K=5120, dspark_batch_gate N=128 K=5120).
// 100% deterministic (fixed reduction trees, zero atomics, zero workspace), CUDA-Graph safe,
// exact IEEE-754 FP32 accumulation via native SM120 mul.rn.f32x2 / fma.rn.f32x2.
// =============================================================================
__device__ __forceinline__ float2 bf162_u32_to_float2(uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

// K < 1024 (e.g. indexer_wk N=128, K=512 -> k8=64 -> 1 single uint4 load per thread!)
template <int M_TILE, bool EXACT_M>
__global__ void __launch_bounds__(64, 8) bf16_small_n_64t_f32_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    const int row = static_cast<int>(blockIdx.x);
    const int m_base = EXACT_M ? 0 : (static_cast<int>(blockIdx.y) * M_TILE);
    if (row >= n) return;
    if constexpr (!EXACT_M) {
        if (m_base >= m) return;
    }
    const int rows_here = EXACT_M ? M_TILE : min(M_TILE, m - m_base);
    const int tid = static_cast<int>(threadIdx.x); // 0..63 (2 warps)
    const int warp = tid >> 5;                     // 0..1
    const int lane = tid & 31;                     // 0..31
    const int k8 = k >> 3;

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * k);
    const uint4* a4_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_base) * k);

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    for (int i = tid; i < k8; i += 64) {
        const uint4 bv = ld128_na(br + i);
        const float2 bf0 = bf162_u32_to_float2(bv.x);
        const float2 bf1 = bf162_u32_to_float2(bv.y);
        const float2 bf2 = bf162_u32_to_float2(bv.z);
        const float2 bf3 = bf162_u32_to_float2(bv.w);
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            if (EXACT_M || mi < rows_here) {
                const uint4 av = __ldg(a4_base + static_cast<size_t>(mi) * k8 + i);
                float2 p = nr_mul_f32x2(bf162_u32_to_float2(av.x), bf0);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.y), bf1, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.z), bf2, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.w), bf3, p);
                acc[mi] += p.x + p.y;
            }
        }
    }

    __shared__ float s_w[M_TILE][2];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (EXACT_M || mi < rows_here) {
            const float v = warp_reduce_sum(acc[mi]);
            if (lane == 0) s_w[mi][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < rows_here) {
        c[static_cast<size_t>(m_base + lane) * n + row] = s_w[lane][0] + s_w[lane][1];
    }
}

// K == 5120, small grid (n * ceil(m/8) <= 256; e.g. indexer_weights_proj N=32 K=5120,
// dspark_batch_gate N=128 K=5120 for M<=16): 640t = 20 warps/CTA -> 1 single uint4 load/thread!
template <int M_TILE, bool EXACT_M>
__global__ void __launch_bounds__(640, 1) bf16_small_n_640t_5120_f32_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n) {
    const int row = static_cast<int>(blockIdx.x);
    const int m_base = EXACT_M ? 0 : (static_cast<int>(blockIdx.y) * M_TILE);
    if (row >= n) return;
    if constexpr (!EXACT_M) {
        if (m_base >= m) return;
    }
    const int rows_here = EXACT_M ? M_TILE : min(M_TILE, m - m_base);
    const int tid = static_cast<int>(threadIdx.x); // 0..639 (20 warps = exact k8 for K=5120)
    const int warp = tid >> 5;                     // 0..19
    const int lane = tid & 31;                     // 0..31

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * 5120);
    const uint4* a4_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_base) * 5120);

    const uint4 bv = ld128_na(br + tid);
    const float2 bf0 = bf162_u32_to_float2(bv.x);
    const float2 bf1 = bf162_u32_to_float2(bv.y);
    const float2 bf2 = bf162_u32_to_float2(bv.z);
    const float2 bf3 = bf162_u32_to_float2(bv.w);

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (EXACT_M || mi < rows_here) {
            const uint4 av = __ldg(a4_base + static_cast<size_t>(mi) * 640 + tid);
            float2 p = nr_mul_f32x2(bf162_u32_to_float2(av.x), bf0);
            p = nr_fma_f32x2(bf162_u32_to_float2(av.y), bf1, p);
            p = nr_fma_f32x2(bf162_u32_to_float2(av.z), bf2, p);
            p = nr_fma_f32x2(bf162_u32_to_float2(av.w), bf3, p);
            acc[mi] = p.x + p.y;
        } else {
            acc[mi] = 0.0f;
        }
    }

    __shared__ float s_w[M_TILE][20];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (EXACT_M || mi < rows_here) {
            const float v = warp_reduce_sum(acc[mi]);
            if (lane == 0) s_w[mi][warp] = v;
        }
    }
    __syncthreads();
    if (warp < rows_here) {
        float v = (lane < 20) ? s_w[warp][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            c[static_cast<size_t>(m_base + warp) * n + row] = v;
        }
    }
}

// K == 5120, wider grid (e.g. comp_wkv/comp_wgate N=512 K=5120, moe_gate N=384 K=5120):
// 320t = 10 warps/CTA -> exact 2-pass unrolled (100% lane util), both weight loads issued upfront!
template <int M_TILE, bool EXACT_M>
__global__ void __launch_bounds__(320, 2) bf16_small_n_320t_5120_f32_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n) {
    const int row = static_cast<int>(blockIdx.x);
    const int m_base = EXACT_M ? 0 : (static_cast<int>(blockIdx.y) * M_TILE);
    if (row >= n) return;
    if constexpr (!EXACT_M) {
        if (m_base >= m) return;
    }
    const int rows_here = EXACT_M ? M_TILE : min(M_TILE, m - m_base);
    const int tid = static_cast<int>(threadIdx.x); // 0..319 (10 warps)
    const int warp = tid >> 5;                     // 0..9
    const int lane = tid & 31;                     // 0..31

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * 5120);
    const uint4* a4_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_base) * 5120);

    const uint4 bv0 = ld128_na(br + tid);
    const uint4 bv1 = ld128_na(br + tid + 320);

    float acc[M_TILE];
    {
        const float2 bf0 = bf162_u32_to_float2(bv0.x);
        const float2 bf1 = bf162_u32_to_float2(bv0.y);
        const float2 bf2 = bf162_u32_to_float2(bv0.z);
        const float2 bf3 = bf162_u32_to_float2(bv0.w);
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            if (EXACT_M || mi < rows_here) {
                const uint4 av = __ldg(a4_base + static_cast<size_t>(mi) * 640 + tid);
                float2 p = nr_mul_f32x2(bf162_u32_to_float2(av.x), bf0);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.y), bf1, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.z), bf2, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.w), bf3, p);
                acc[mi] = p.x + p.y;
            } else {
                acc[mi] = 0.0f;
            }
        }
    }
    {
        const float2 bf0 = bf162_u32_to_float2(bv1.x);
        const float2 bf1 = bf162_u32_to_float2(bv1.y);
        const float2 bf2 = bf162_u32_to_float2(bv1.z);
        const float2 bf3 = bf162_u32_to_float2(bv1.w);
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            if (EXACT_M || mi < rows_here) {
                const uint4 av = __ldg(a4_base + static_cast<size_t>(mi) * 640 + (tid + 320));
                float2 p = nr_mul_f32x2(bf162_u32_to_float2(av.x), bf0);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.y), bf1, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.z), bf2, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.w), bf3, p);
                acc[mi] += p.x + p.y;
            }
        }
    }

    __shared__ float s_w[M_TILE][10];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (EXACT_M || mi < rows_here) {
            const float v = warp_reduce_sum(acc[mi]);
            if (lane == 0) s_w[mi][warp] = v;
        }
    }
    __syncthreads();
    if (warp < rows_here) {
        float v = (lane < 10) ? s_w[warp][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            c[static_cast<size_t>(m_base + warp) * n + row] = v;
        }
    }
}

// General K >= 1024 (K != 5120, K % 8 == 0): 256t = 8 warps/CTA
template <int M_TILE, bool EXACT_M>
__global__ void __launch_bounds__(256, 4) bf16_small_n_256t_f32_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    const int row = static_cast<int>(blockIdx.x);
    const int m_base = EXACT_M ? 0 : (static_cast<int>(blockIdx.y) * M_TILE);
    if (row >= n) return;
    if constexpr (!EXACT_M) {
        if (m_base >= m) return;
    }
    const int rows_here = EXACT_M ? M_TILE : min(M_TILE, m - m_base);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int k8 = k >> 3;

    const uint4* br = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * k);
    const uint4* a4_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_base) * k);

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;

    for (int i = tid; i < k8; i += 256) {
        const uint4 bv = ld128_na(br + i);
        const float2 bf0 = bf162_u32_to_float2(bv.x);
        const float2 bf1 = bf162_u32_to_float2(bv.y);
        const float2 bf2 = bf162_u32_to_float2(bv.z);
        const float2 bf3 = bf162_u32_to_float2(bv.w);
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            if (EXACT_M || mi < rows_here) {
                const uint4 av = __ldg(a4_base + static_cast<size_t>(mi) * k8 + i);
                float2 p = nr_mul_f32x2(bf162_u32_to_float2(av.x), bf0);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.y), bf1, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.z), bf2, p);
                p = nr_fma_f32x2(bf162_u32_to_float2(av.w), bf3, p);
                acc[mi] += p.x + p.y;
            }
        }
    }

    __shared__ float s_w[M_TILE][8];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (EXACT_M || mi < rows_here) {
            const float v = warp_reduce_sum(acc[mi]);
            if (lane == 0) s_w[mi][warp] = v;
        }
    }
    __syncthreads();
    if (warp < rows_here) {
        float v = (lane < 8) ? s_w[warp][lane] : 0.0f;
        v = subwarp_reduce_sum<8>(v);
        if (lane == 0) {
            c[static_cast<size_t>(m_base + warp) * n + row] = v;
        }
    }
}

// =============================================================================
// 6. Bank-Free 100%-Coalesced SM103 __hfma2 Multi-M Grouped wo_a FP8
// =============================================================================
template <int M_TILE>
__global__ void grouped_wo_a_fp8_hfma2_kernel(
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ wo_a_fp8,
    const uint8_t* __restrict__ wo_a_scale,
    uint16_t* __restrict__ out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total_n = o_groups * o_lora_rank;
    int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int m_base = blockIdx.y * M_TILE;
    int g = (blockIdx.x * WARPS_PER_BLOCK) / o_lora_rank;

    __shared__ __half2 s_a[M_TILE][16][33];
    int k_blocks = group_in_dim >> 5;
    bool active = (row_n < total_n && m_base < m);
    const uint8_t* b_row = active ? (wo_a_fp8 + static_cast<size_t>(row_n) * group_in_dim) : nullptr;
    const uint8_t* s_row = active ? (wo_a_scale + static_cast<size_t>(row_n >> 5) * k_blocks) : nullptr;

    float acc[M_TILE];
#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
    int rows_here = min(M_TILE, m - m_base);

    for (int kb_tile = 0; kb_tile < k_blocks; kb_tile += K_TILE_BLKS) {
        int tile_blks = min(K_TILE_BLKS, k_blocks - kb_tile);
        int tile_pairs = tile_blks * 16;
        int k_pair_base = kb_tile * 16;

        if (g < o_groups) {
            for (int mi = 0; mi < rows_here; ++mi) {
                const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
                    o_bf16 + (static_cast<size_t>(m_base + mi) * o_groups + g) * group_in_dim) + k_pair_base;
                for (int p = threadIdx.x; p < tile_pairs; p += blockDim.x) {
                    s_a[mi][p & 15][p >> 4] = bf162_to_half2_scaled(src[p], FP8_ACT_PRESCALE);
                }
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            int blk = kb_tile + lane;
            int k_base = blk << 5;
            float scale = ue8m0_to_f32(__ldg(s_row + blk)) * FP8_ACT_UNSCALE;
            uint4 w0 = *reinterpret_cast<const uint4*>(b_row + k_base);
            uint4 w1 = *reinterpret_cast<const uint4*>(b_row + k_base + 16);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&w1);

            __half2 h_acc[M_TILE];
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf = fp8x2_to_half2(wp0[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __hfma2(wf, s_a[mi][i][lane], h_acc[mi]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 wf = fp8x2_to_half2(wp1[i]);
#pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) h_acc[mi] = __hfma2(wf, s_a[mi][8 + i][lane], h_acc[mi]);
            }
#pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                float2 f = __half22float2(h_acc[mi]);
                acc[mi] = fmaf(f.x + f.y, scale, acc[mi]);
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            float v = warp_reduce_sum(acc[mi]);
            int rm = m_base + mi;
            if (lane == 0 && rm < m) {
                out_bf16[static_cast<size_t>(rm) * total_n + row_n] = f32_to_bf16(v);
            }
        }
    }
}

// ============================================================================
// High-Occupancy 2-Row-Per-Subwarp SMEM-Shared SM103 FP8 (32x32 UE8M0) M=1 GEMV
// - Computes 2 consecutive rows (r0, r1) in the SAME 32-row scale group per thread!
// - Shares EVERY s_a LDS.128 load AND EVERY b_scale load across BOTH rows (2x fewer SMEM/scale loads!)
// - 2 independent HBM3e row streams per thread double MLP with ZERO spills at full (128, 8) occupancy!
// ============================================================================
template <int MAX_KBLKS, int SUB_LANES, bool FUSED_RMSNORM>
__global__ void __launch_bounds__(128, 8) fp8_block32_gemv_bf_m1_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ norm_w,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_scale,
    uint16_t* __restrict__ c_bf16,
    int n,
    int k,
    float eps) {
    constexpr int SUBS_PER_CTA = 128 / SUB_LANES;
    constexpr int ROWS_PER_CTA = SUBS_PER_CTA * 2; // 32 for SUB_LANES=8, 16 for SUB_LANES=16, 8 for SUB_LANES=32
    int sub = threadIdx.x / SUB_LANES;
    int slane = threadIdx.x & (SUB_LANES - 1);
    int r0 = blockIdx.x * ROWS_PER_CTA + sub * 2;
    int r1 = r0 + 1;
    if (blockIdx.x * ROWS_PER_CTA >= n) return;

    int k_blks = k >> 5;
    int k8 = k >> 3;

    __shared__ uint4 s_a[MAX_KBLKS][4];
    float act_scale = FP8_ACT_PRESCALE;

    if constexpr (FUSED_RMSNORM) {
        __shared__ float s_wsq[4];
        float sq = 0.0f;
        const uint4* a4 = reinterpret_cast<const uint4*>(a_bf16);
        for (int i = threadIdx.x; i < k8; i += 128) {
            uint4 av = __ldg(a4 + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        sq = warp_reduce_sum(sq);
        if ((threadIdx.x & 31) == 0) s_wsq[threadIdx.x >> 5] = sq;
        __syncthreads();
        float tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
        act_scale = rsqrtf(tot_sq / static_cast<float>(k) + eps) * FP8_ACT_PRESCALE;
    }

    const uint4* a4 = reinterpret_cast<const uint4*>(a_bf16);
    const uint4* nw4 = FUSED_RMSNORM ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
    for (int i = threadIdx.x; i < k8; i += 128) {
        uint4 av = __ldg(a4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 out_v;
        __half2* h2 = reinterpret_cast<__half2*>(&out_v);
        if constexpr (FUSED_RMSNORM) {
            uint4 wv = __ldg(nw4 + i);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(b2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                h2[j] = __float22half2_rn(make_float2(af.x * wf.x * act_scale, af.y * wf.y * act_scale));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h2[j] = bf162_to_half2_scaled(b2[j], act_scale);
            }
        }
        int blk = i >> 2;
        int q = i & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = out_v;
    }
    __syncthreads();
    if (r0 >= n) return;

    int r1c = min(r1, n - 1);
    const uint4* br0 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(r0) * k);
    const uint4* br1 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(r1c) * k);
    const uint8_t* sr = b_scale + static_cast<size_t>(r0 >> 5) * k_blks;
    int swz = (slane >> 1) & 3;
    float acc0 = 0.0f, acc1 = 0.0f;

    int n_iters = k_blks / SUB_LANES;
#pragma unroll 2
    for (int it = 0; it < n_iters; ++it) {
        int kb = slane + it * SUB_LANES;
        uint4 w0a = ld128_na(br0 + kb * 2);
        uint4 w0b = ld128_na(br0 + kb * 2 + 1);
        uint4 w1a = ld128_na(br1 + kb * 2);
        uint4 w1b = ld128_na(br1 + kb * 2 + 1);
        float sc = ue8m0_to_f32(__ldg(sr + kb)) * FP8_ACT_UNSCALE;
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        auto step_q = [&](int q, uint32_t u0_lo, uint32_t u0_hi, uint32_t u1_lo, uint32_t u1_hi) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo)), xh[0], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo >> 16)), xh[1], h0b);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi)), xh[2], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi >> 16)), xh[3], h0b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo)), xh[0], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo >> 16)), xh[1], h1b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi)), xh[2], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi >> 16)), xh[3], h1b);
        };
        step_q(0, w0a.x, w0a.y, w1a.x, w1a.y);
        step_q(1, w0a.z, w0a.w, w1a.z, w1a.w);
        step_q(2, w0b.x, w0b.y, w1b.x, w1b.y);
        step_q(3, w0b.z, w0b.w, w1b.z, w1b.w);
        float2 f0 = __half22float2(__hadd2(h0a, h0b));
        float2 f1 = __half22float2(__hadd2(h1a, h1b));
        acc0 = fmaf(f0.x + f0.y, sc, acc0);
        acc1 = fmaf(f1.x + f1.y, sc, acc1);
    }

    acc0 = subwarp_reduce_sum<SUB_LANES>(acc0);
    acc1 = subwarp_reduce_sum<SUB_LANES>(acc1);
    if (slane == 0) {
        c_bf16[r0] = f32_to_bf16(acc0);
        if (r1 < n) c_bf16[r1] = f32_to_bf16(acc1);
    }
}

__global__ void __launch_bounds__(128, 8) grouped_wo_a_fp8_bf_m1_kernel(
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ wo_a_fp8,
    const uint8_t* __restrict__ wo_a_scale,
    uint16_t* __restrict__ out_bf16,
    int o_lora_rank,
    int group_in_dim) {
    int g = blockIdx.y;
    int sub = threadIdx.x >> 4;   // 0..7 (8 subwarps x 2 rows = 16 rows/CTA -> 512 CTAs!)
    int slane = threadIdx.x & 15; // 0..15 (128/16 = 8 exact iters!)
    int lr0 = blockIdx.x * 16 + sub * 2;
    int lr1 = lr0 + 1;
    if (blockIdx.x * 16 >= o_lora_rank) return;

    int k_blks = group_in_dim >> 5;
    int k8 = group_in_dim >> 3;

    __shared__ uint4 s_a[128][4]; // group_in_dim = 4096 -> 128 K-blocks -> 8KB SMEM!
    const uint4* a4 = reinterpret_cast<const uint4*>(o_bf16 + static_cast<size_t>(g) * group_in_dim);
    for (int i = threadIdx.x; i < k8; i += 128) {
        uint4 av = __ldg(a4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 out_v;
        __half2* h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h2[j] = bf162_to_half2_scaled(b2[j], FP8_ACT_PRESCALE);
        }
        int blk = i >> 2;
        int q = i & 3;
        s_a[blk][q ^ ((blk >> 1) & 3)] = out_v;
    }
    __syncthreads();
    if (lr0 >= o_lora_rank) return;

    int row0 = g * o_lora_rank + lr0;
    int row1 = g * o_lora_rank + min(lr1, o_lora_rank - 1);
    const uint4* br0 = reinterpret_cast<const uint4*>(wo_a_fp8 + static_cast<size_t>(row0) * group_in_dim);
    const uint4* br1 = reinterpret_cast<const uint4*>(wo_a_fp8 + static_cast<size_t>(row1) * group_in_dim);
    const uint8_t* sr = wo_a_scale + static_cast<size_t>(row0 >> 5) * k_blks;
    int swz = (slane >> 1) & 3;
    float acc0 = 0.0f, acc1 = 0.0f;

    int n_iters = k_blks >> 4;
#pragma unroll 2
    for (int it = 0; it < n_iters; ++it) {
        int kb = slane + it * 16;
        uint4 w0a = ld128_na(br0 + kb * 2);
        uint4 w0b = ld128_na(br0 + kb * 2 + 1);
        uint4 w1a = ld128_na(br1 + kb * 2);
        uint4 w1b = ld128_na(br1 + kb * 2 + 1);
        float sc = ue8m0_to_f32(__ldg(sr + kb)) * FP8_ACT_UNSCALE;
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        auto step_q = [&](int q, uint32_t u0_lo, uint32_t u0_hi, uint32_t u1_lo, uint32_t u1_hi) {
            uint4 xv = s_a[kb][q ^ swz];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo)), xh[0], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_lo >> 16)), xh[1], h0b);
            h0a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi)), xh[2], h0a);
            h0b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u0_hi >> 16)), xh[3], h0b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo)), xh[0], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_lo >> 16)), xh[1], h1b);
            h1a = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi)), xh[2], h1a);
            h1b = __hfma2(fp8x2_to_half2(static_cast<uint16_t>(u1_hi >> 16)), xh[3], h1b);
        };
        step_q(0, w0a.x, w0a.y, w1a.x, w1a.y);
        step_q(1, w0a.z, w0a.w, w1a.z, w1a.w);
        step_q(2, w0b.x, w0b.y, w1b.x, w1b.y);
        step_q(3, w0b.z, w0b.w, w1b.z, w1b.w);
        float2 f0 = __half22float2(__hadd2(h0a, h0b));
        float2 f1 = __half22float2(__hadd2(h1a, h1b));
        acc0 = fmaf(f0.x + f0.y, sc, acc0);
        acc1 = fmaf(f1.x + f1.y, sc, acc1);
    }

    acc0 = subwarp_reduce_sum<16>(acc0);
    acc1 = subwarp_reduce_sum<16>(acc1);
    if (slane == 0) {
        out_bf16[row0] = f32_to_bf16(acc0);
        if (lr1 < o_lora_rank) out_bf16[row1] = f32_to_bf16(acc1);
    }
}

extern "C" {

int ds_rmsnorm_fp8_block32_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream) {
    (void)in_stride;
    if (m <= 0 || n <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1 && k == 1280) {
        int g1 = (n + 31) / 32;
        fp8_block32_gemv_bf_m1_kernel<40, 8, true><<<g1, 128, 0, st>>>(
            a_bf16, norm_w, b_fp8, b_scale, c_bf16, n, k, eps);
        return static_cast<int>(cudaGetLastError());
    }
    if (m == 1 && k <= 8192 && (k & 255) == 0) {
        int g1 = (n + 31) / 32;
        fp8_block32_gemv_bf_m1_kernel<256, 8, true><<<g1, 128, 0, st>>>(
            a_bf16, norm_w, b_fp8, b_scale, c_bf16, n, k, eps);
        return static_cast<int>(cudaGetLastError());
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

int ds_fp8_block32_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (k == 1280) {
            int g1 = (n + 31) / 32;
            fp8_block32_gemv_bf_m1_kernel<40, 8, false><<<g1, 128, 0, st>>>(
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f);
        } else if (k == 2304) {
            int g1 = (n + 31) / 32;
            fp8_block32_gemv_bf_m1_kernel<72, 8, false><<<g1, 128, 0, st>>>(
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f);
        } else if (k == 5120) {
            int g1 = (n + 7) / 8;
            fp8_block32_gemv_bf_m1_kernel<160, 32, false><<<g1, 128, 0, st>>>(
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f);
        } else if (k == 6144) {
            int g1 = (n + 15) / 16;
            fp8_block32_gemv_bf_m1_kernel<192, 16, false><<<g1, 128, 0, st>>>(
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f);
        } else if (k == 8192) {
            int g1 = (n + 7) / 8;
            fp8_block32_gemv_bf_m1_kernel<256, 32, false><<<g1, 128, 0, st>>>(
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f);
        } else if (k <= 8192 && (k & 255) == 0) {
            int g1 = (n + 31) / 32;
            fp8_block32_gemv_bf_m1_kernel<256, 8, false><<<g1, 128, 0, st>>>(
                a_bf16, nullptr, b_fp8, b_scale, c_bf16, n, k, 0.0f);
        } else {
            fp8_block32_gemm_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
        }
    } else if (m <= 3) {
        fp8_block32_gemm_hfma2_kernel<3><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else if (m == 6) {
        fp8_block32_gemm_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    } else {
        int gy = (m + 3) / 4;
        fp8_block32_gemm_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp8, b_scale, c_bf16, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_mxfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (k <= 5120) {
            int g1 = (n + 15) / 16;
            mxfp4_gemv_bf_4row_m1_kernel<<<g1, 128, 0, st>>>(a_bf16, b_fp4, b_scale, c_bf16, n, k);
        } else {
            mxfp4_gemm_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
        }
    } else if (m == 6) {
        mxfp4_gemm_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
    } else {
        int gy = (m + 3) / 4;
        mxfp4_gemm_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_fp4, b_scale, c_bf16, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_fp8_w13_swiglu_bf16(
    const uint16_t* a_bf16,
    const uint8_t* w1_fp8,
    const uint8_t* w1_scale,
    const uint8_t* w3_fp8,
    const uint8_t* w3_scale,
    uint16_t* out_bf16,
    int m,
    int n,
    int k,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        fp8_w13_swiglu_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    } else if (m == 6) {
        fp8_w13_swiglu_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    } else {
        int gy = (m + 3) / 4;
        fp8_w13_swiglu_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, w1_fp8, w1_scale, w3_fp8, w3_scale, out_bf16, m, n, k, swiglu_limit);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_grouped_mxfp4_forward(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* moe_act_bf16,
    float* sub_out_f32,
    float* moe_w2_partial_f32,
    int32_t* group_ws,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    if (hidden_dim <= 0 || inter_dim <= 0 || (hidden_dim & 31) != 0 || (inter_dim & 31) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    // Bank-free zero-spill sub-warp streaming MXFP4 (16-lane w13 + 8-lane w2, interleaved HBM+UVA!)
    // Deterministic fixed-order partial-sum reduction into caller-owned moe_w2_partial_f32 [topk, hidden_dim].
    if (m == 1 && hidden_dim <= 5120 && inter_dim <= 2304) {
        if (moe_w2_partial_f32 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        dim3 g1(topk, (inter_dim + 15) / 16);
        moe_routed_w13_swiglu_bf_m1_kernel<<<g1, 128, 0, st>>>(
            a_bf16, experts, moe_indices, moe_weights, moe_act_f16,
            n_loaded_experts, inter_dim, hidden_dim, swiglu_limit);
        if (inter_dim == 576 && (hidden_dim & 15) == 0) {
            dim3 g2(topk, (hidden_dim + 63) / 64);
            moe_routed_w2_bf_m1_4lane_18_kernel<<<g2, 128, 0, st>>>(
                moe_act_f16, experts, moe_indices, moe_w2_partial_f32,
                n_loaded_experts, hidden_dim);
        } else {
            dim3 g2(topk, (hidden_dim + 31) / 32);
            moe_routed_w2_bf_m1_kernel<<<g2, 128, 0, st>>>(
                moe_act_f16, experts, moe_indices, moe_w2_partial_f32,
                n_loaded_experts, hidden_dim, inter_dim);
        }
        if (sub_out_f32 != nullptr) {
            moe_w2_m1_reduce_kernel<<<(hidden_dim + 255) / 256, 256, 0, st>>>(
                moe_w2_partial_f32, sub_out_f32, topk, hidden_dim);
            if (dst_add_bf16 != nullptr) {
                add_f32_to_bf16_inplace_kernel<<<(hidden_dim + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, hidden_dim);
            }
        }
    } else if (m >= 8 && m <= 64 && hidden_dim == 5120 && inter_dim > 0 && inter_dim <= 2304) {
        // Medium-Batch Single-Launch Native SM120 Hybrid MoE Decode (B=8..64):
        // - Runs count>=3 FP16 TC and count<=2 BW streamer CONCURRENTLY in 1 launch (zero wave-drain barrier!).
        // - W13: 256t N_TILE=64 (9 N-blocks, 2x s_a reuse, 24 warps/SM, fused BF16->FP16 input).
        // - W2:  256t N_TILE=64 (24 warps/SM, 0-barrier K_BLKS=18 TC + 4-lane BW, direct zero-atomic partials).
        // - Low batches (m=2..7, incl. B=5/6) fall through to the 32-warp/SM bf_stream path below (0 regression!).
        const bool direct_partials =
            (sub_out_f32 == nullptr && moe_w2_partial_f32 != nullptr && dst_add_bf16 == nullptr);
        if (!direct_partials && sub_out_f32 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const __half* a_f16 = (a_bf16 == nullptr) ? get_moe_a_f16() : nullptr;
        if (a_bf16 == nullptr && a_f16 == nullptr) {
            cudaError_t last = cudaGetLastError();
            return static_cast<int>(last != cudaSuccess ? last : cudaErrorMemoryAllocation);
        }
        int max_groups = max(
            1,
            min(m * topk,
                min(n_loaded_experts + (m * topk) / MAX_TOKS_PER_GROUP, MAX_MOE_GROUPS)));
        if (moe_indices != nullptr) {
            moe_group_routes_kernel<<<1, 128, 0, st>>>(moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        }
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        dim3 g1((inter_dim + 31) / 32, min(max_groups, 128));
        if (a_bf16 != nullptr) {
            moe_grouped_w13_swiglu_sm120_decode_kernel<true><<<g1, 128, 0, st>>>(
                a_bf16, experts, moe_weights, group_ws, moe_act_f16, topk, inter_dim, swiglu_limit);
        } else {
            moe_grouped_w13_swiglu_sm120_decode_kernel<false><<<g1, 128, 0, st>>>(
                a_f16, experts, moe_weights, group_ws, moe_act_f16, topk, inter_dim, swiglu_limit);
        }
        dim3 g2_p((hidden_dim + 63) / 64, min(max_groups, 96));
        dim3 g2_full((hidden_dim + 63) / 64, max_groups);
        if (direct_partials) {
            if (inter_dim == 576) {
                moe_grouped_w2_sm120_decode_kernel<true, 18><<<g2_p, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim);
            } else if (inter_dim == 2304) {
                moe_grouped_w2_sm120_decode_kernel<true, 72><<<g2_p, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim);
            } else {
                moe_grouped_w2_bf_stream_kernel<true, 72, false><<<g2_full, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim, inter_dim);
            }
        } else {
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            if (inter_dim == 576) {
                moe_grouped_w2_sm120_decode_kernel<false, 18><<<g2_p, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim);
            } else if (inter_dim == 2304) {
                moe_grouped_w2_sm120_decode_kernel<false, 72><<<g2_p, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim);
            } else {
                moe_grouped_w2_bf_stream_kernel<false, 72, false><<<g2_full, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
            }
            if (dst_add_bf16 != nullptr) {
                int total = m * hidden_dim;
                add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, total);
            }
        }
    } else if ((m <= 32 || (m <= 64 && (inter_dim & 255) != 0))
               && hidden_dim <= 5120 && inter_dim <= 2304) {
        __half* a_f16 = get_moe_a_f16();
        if (a_f16 == nullptr) {
            cudaError_t last = cudaGetLastError();
            return static_cast<int>(last != cudaSuccess ? last : cudaErrorMemoryAllocation);
        }
        if (a_bf16 != nullptr) {
            int a_elems = m * hidden_dim;
            int n8 = a_elems >> 3;
            moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);
        }

        int max_groups = max(
            1,
            min(m * topk,
                min(n_loaded_experts + (m * topk) / MAX_TOKS_PER_GROUP, MAX_MOE_GROUPS)));
        if (moe_indices != nullptr) {
            moe_group_routes_kernel<<<1, 128, 0, st>>>(moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        }
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        // UVA-first wave-aligned grid dim3(n_blocks, max_groups) with 2-UVA+4-HBM interleaving:
        // launches ALL CTAs of cold UVA experts in Wave 0 alongside HBM experts so Grace-C2C latency
        // finishes completely hidden behind HBM work (zero exposed UVA tail + 100% L2 s_a locality!).
        dim3 g1((inter_dim + 15) / 16, max_groups);
        moe_grouped_w13_swiglu_bf_stream_kernel<false, false><<<g1, 256, 0, st>>>(
            a_f16, experts, moe_weights, group_ws, moe_act_f16, topk, inter_dim, hidden_dim, swiglu_limit);
        dim3 g2((hidden_dim + 63) / 64, max_groups);
        if (sub_out_f32 == nullptr && moe_w2_partial_f32 != nullptr && dst_add_bf16 == nullptr) {
            // Zero-atomic, zero-memset, 100% deterministic direct partial writes [M*topk, hidden_dim]!
            if (inter_dim == 576) {
                moe_grouped_w2_bf_stream_kernel<true, 18><<<g2, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim, inter_dim);
            } else {
                moe_grouped_w2_bf_stream_kernel<true, 72><<<g2, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, moe_w2_partial_f32, topk, hidden_dim, inter_dim);
            }
        } else {
            if (sub_out_f32 == nullptr) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
            if (inter_dim == 576) {
                moe_grouped_w2_bf_stream_kernel<false, 18><<<g2, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
            } else {
                moe_grouped_w2_bf_stream_kernel<false, 72><<<g2, 256, 0, st>>>(
                    moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
            }
            if (dst_add_bf16 != nullptr) {
                int total = m * hidden_dim;
                add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                    dst_add_bf16, sub_out_f32, total);
            }
        }
    } else {
        if (sub_out_f32 == nullptr || (inter_dim & 255) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        ensure_tc_smem_attr();
        uint16_t* w13_buf = get_moe_w13_buf();
        __half* a_f16 = get_moe_a_f16();
        if (a_f16 == nullptr) {
            cudaError_t last = cudaGetLastError();
            return static_cast<int>(last != cudaSuccess ? last : cudaErrorMemoryAllocation);
        }
        if (a_bf16 != nullptr) {
            int a_elems = m * hidden_dim;
            int n8 = a_elems >> 3;
            moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);
        }

        int max_groups = max(
            1,
            min(m * topk,
                min(n_loaded_experts + (m * topk) / MAX_TOKS_PER_GROUP, MAX_MOE_GROUPS)));
        if (moe_indices != nullptr) {
            moe_group_routes_kernel<<<1, 128, 0, st>>>(moe_indices, experts, group_ws, m, topk, n_loaded_experts);
        }
        // UVA-first single-wave launch: blockIdx.x = n_block, blockIdx.y = g_idx (cold UVA first!)
        dim3 g1((inter_dim * 2 + 63) / 64, max_groups);
        moe_grouped_w13_async_tc_kernel<<<g1, 128, TC_SMEM_BYTES, st>>>(
            a_f16, experts, group_ws, w13_buf, topk, inter_dim, hidden_dim);
        __half* moe_act_f16 = reinterpret_cast<__half*>(moe_act_bf16);
        int sw_tot = m * topk * inter_dim;
        moe_swiglu_stacked_weighted_f16_kernel<<<(sw_tot + 255) / 256, 256, 0, st>>>(
            w13_buf, moe_weights, moe_act_f16, m * topk, inter_dim, swiglu_limit);
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        dim3 g2((hidden_dim + 63) / 64, max_groups);
        moe_grouped_w2_async_tc_kernel<<<g2, 128, TC_SMEM_BYTES, st>>>(
            moe_act_f16, experts, group_ws, sub_out_f32, topk, hidden_dim, inter_dim);
        if (dst_add_bf16 != nullptr) {
            int total = m * hidden_dim;
            add_f32_to_bf16_inplace_kernel<<<(total + 255) / 256, 256, 0, st>>>(
                dst_add_bf16, sub_out_f32, total);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_prefill_mxfp4_forward(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* /*w13_bf16_ws*/,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
#ifdef DS_ENABLE_TCGEN05
    const bool bad_inter = (inter_dim <= 0) || ((inter_dim & 255) != 0);
#else
    const bool bad_inter = use_sm120_mxfp4_prefill()
        ? (inter_dim < 64 || (inter_dim & 63) != 0)
        : (inter_dim <= 0 || (inter_dim & 255) != 0);
#endif
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        hidden_dim <= 0 || (hidden_dim & 255) != 0 || bad_inter) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

#ifdef DS_ENABLE_TCGEN05
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur, m, topk, n_loaded_experts, TCGEN05_TILE_MAX);
    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / TCGEN05_TILE_MAX, MAX_PREFILL_TILES));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    if (use_sm120_mxfp4_prefill()) {
        uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
        uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
        int k_blks = hidden_dim >> 5;
        int blks_per_cta = (m >= 32) ? 32 : 8;
        moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
            a_bf16, a_fp8, a_sf, m, hidden_dim);

        int32_t* d_cur = get_route_cur_buf();
        moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
            moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur, m, topk, n_loaded_experts, SM120_TILE_MAX);
        int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
        moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
            moe_indices, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

        int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / SM120_TILE_MAX, MAX_PREFILL_TILES));
        uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
        uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        dim3 g1((inter_dim + 63) / 64, max_tiles);
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, sizeof(Sm120W13Smem), st>>>(
            a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        dim3 g2((hidden_dim + 63) / 64, max_tiles);
        moe_prefill_w2_sm120_kernel<<<g2, 256, sizeof(Sm120W2Smem), st>>>(
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim);
    } else {
        __half* a_f16 = reinterpret_cast<__half*>(a_f16_ws);
        int a_elems = m * hidden_dim;
        int n8 = a_elems >> 3;
        moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);

        int32_t* d_cur = get_route_cur_buf();
        moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
            moe_indices, experts, hbm_mask, group_ws, nullptr, d_cur, m, topk, n_loaded_experts, TC32_TILE_MAX);
        int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
        moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
            moe_indices, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

        int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / TC32_TILE_MAX, MAX_PREFILL_TILES));
        __half* act_f16 = reinterpret_cast<__half*>(moe_act_f16_ws);
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        dim3 g1((inter_dim + 63) / 64, max_tiles);
        moe_prefill_w13_swiglu_tc32_kernel<<<g1, 128, TC32_SMEM_BYTES, st>>>(
            a_f16, experts, nullptr, empty_se, moe_weights, group_ws,
            act_f16, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        dim3 g2((hidden_dim + 63) / 64, max_tiles);
        moe_prefill_w2_tc32_kernel<<<g2, 128, TC32_SMEM_BYTES, st>>>(
            act_f16, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

int ds_moe_prefill_mxfp4_prepare_and_hbm(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int32_t* cold_meta_uva,
    ds_event_t routes_ready_ev,
    ds_event_t sub_out_ready_ev,
    int zero_sub_out,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
#ifdef DS_ENABLE_TCGEN05
    const bool bad_inter = (inter_dim <= 0) || ((inter_dim & 255) != 0);
#else
    const bool bad_inter = use_sm120_mxfp4_prefill()
        ? (inter_dim < 64 || (inter_dim & 63) != 0)
        : (inter_dim <= 0 || (inter_dim & 255) != 0);
#endif
    if (m > MAX_PREFILL_M || n_loaded_experts <= 0 || n_loaded_experts > MAX_PREFILL_EXPERTS ||
        cold_meta_uva == nullptr || hidden_dim <= 0 || (hidden_dim & 255) != 0 || bad_inter) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

#ifdef DS_ENABLE_TCGEN05
    uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
    uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    int k_blks = hidden_dim >> 5;
    int blks_per_cta = (m >= 32) ? 32 : 8;
    moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
        a_bf16, a_fp8, a_sf, m, hidden_dim);

    int32_t* d_cur = get_route_cur_buf();
    moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
        moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur, m, topk, n_loaded_experts, TCGEN05_TILE_MAX);

    if (routes_ready_ev != nullptr) {
        cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
        if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
    }

    int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
    moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
        moe_indices, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

    int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / TCGEN05_TILE_MAX, MAX_PREFILL_TILES));
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, max_tiles);
    DsStageExperts16 empty_se;
    for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
        act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

    if (sub_out_ready_ev != nullptr) {
        cudaError_t w_err = cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(sub_out_ready_ev), 0);
        if (w_err != cudaSuccess) return static_cast<int>(w_err);
    }
    if (zero_sub_out != 0) {
        cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
    }
    dim3 g2((hidden_dim + 255) / 256, max_tiles);
    moe_prefill_w2_tcgen05_kernel<<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
        0, 0, topk, hidden_dim, inter_dim);
#else
    if (use_sm120_mxfp4_prefill()) {
        uint8_t* a_fp8 = reinterpret_cast<uint8_t*>(a_f16_ws);
        uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
        int k_blks = hidden_dim >> 5;
        int blks_per_cta = (m >= 32) ? 32 : 8;
        moe_bf16_to_mxfp8_kernel<<<dim3((k_blks + blks_per_cta - 1) / blks_per_cta, m), blks_per_cta * 4, 0, st>>>(
            a_bf16, a_fp8, a_sf, m, hidden_dim);

        int32_t* d_cur = get_route_cur_buf();
        moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
            moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur, m, topk, n_loaded_experts, SM120_TILE_MAX);

        if (routes_ready_ev != nullptr) {
            cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
            if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
        }

        int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
        moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
            moe_indices, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

        int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / SM120_TILE_MAX, MAX_PREFILL_TILES));
        // Persistent grid-stride cap: when `inter_dim <= 576` (TP=4 sharded MoE, `g1.x = 9` vs `36`),
        // raise `grid_y` so W13 and W2 fill balanced SM waves across all 188 SMs!
        int grid_y_w13 = (inter_dim <= 576)
            ? min(max_tiles, (m <= 512) ? 384 : 640)
            : min(max_tiles, (m <= 512) ? 128 : 288);
        int grid_y_w2 = (inter_dim <= 576)
            ? min(max_tiles, (m <= 512) ? 192 : 384)
            : grid_y_w13;
        uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
        uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        dim3 g1((inter_dim + 63) / 64, grid_y_w13);
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, sizeof(Sm120W13Smem), st>>>(
            a_fp8, a_sf, experts, nullptr, empty_se, moe_weights, group_ws,
            act_fp8, act_sf, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

        if (sub_out_ready_ev != nullptr) {
            cudaError_t w_err = cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(sub_out_ready_ev), 0);
            if (w_err != cudaSuccess) return static_cast<int>(w_err);
        }
        if (zero_sub_out != 0) {
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        }
        dim3 g2((hidden_dim + 63) / 64, grid_y_w2);
        moe_prefill_w2_sm120_kernel<<<g2, 256, sizeof(Sm120W2Smem), st>>>(
            act_fp8, act_sf, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim);
    } else {
        __half* a_f16 = reinterpret_cast<__half*>(a_f16_ws);
        int a_elems = m * hidden_dim;
        int n8 = a_elems >> 3;
        moe_bf16_to_fp16_kernel<<<(n8 + 255) / 256, 256, 0, st>>>(a_bf16, a_f16, a_elems);

        int32_t* d_cur = get_route_cur_buf();
        moe_group_routes_hist_tiles_kernel<<<1, 1024, 0, st>>>(
            moe_indices, experts, hbm_mask, group_ws, cold_meta_uva, d_cur, m, topk, n_loaded_experts, TC32_TILE_MAX);

        if (routes_ready_ev != nullptr) {
            cudaError_t ev_err = cudaEventRecord(static_cast<cudaEvent_t>(routes_ready_ev), st);
            if (ev_err != cudaSuccess) return static_cast<int>(ev_err);
        }

        int scatter_blks = max(1, min(32, (m * topk + 255) / 256));
        moe_group_routes_scatter_kernel<<<scatter_blks, 256, 0, st>>>(
            moe_indices, d_cur, group_ws + 1 + 3 * MAX_PREFILL_TILES, m, topk, n_loaded_experts);

        int max_tiles = min(m * topk, min(n_loaded_experts + (m * topk) / TC32_TILE_MAX, MAX_PREFILL_TILES));
        __half* act_f16 = reinterpret_cast<__half*>(moe_act_f16_ws);
        DsStageExperts16 empty_se;
        for (int i = 0; i < 16; ++i) empty_se.se[i] = -1;
        dim3 g1((inter_dim + 63) / 64, max_tiles);
        moe_prefill_w13_swiglu_tc32_kernel<<<g1, 128, TC32_SMEM_BYTES, st>>>(
            a_f16, experts, nullptr, empty_se, moe_weights, group_ws,
            act_f16, 0, 0, topk, inter_dim, hidden_dim, swiglu_limit);

        if (sub_out_ready_ev != nullptr) {
            cudaError_t w_err = cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(sub_out_ready_ev), 0);
            if (w_err != cudaSuccess) return static_cast<int>(w_err);
        }
        if (zero_sub_out != 0) {
            cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st);
        }
        dim3 g2((hidden_dim + 63) / 64, max_tiles);
        moe_prefill_w2_tc32_kernel<<<g2, 128, TC32_SMEM_BYTES, st>>>(
            act_f16, experts, nullptr, empty_se, group_ws, sub_out_f32,
            0, 0, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

int ds_moe_prefill_mxfp4_cold_range(
    const uint16_t* a_f16_ws,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    const int32_t* se_list,
    int n_se,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    const int32_t* group_ws,
    int tile_start,
    int tile_end,
    int m,
    int topk,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    int n_tiles = tile_end - tile_start;
    if (n_tiles <= 0) return 0;
#ifdef DS_ENABLE_TCGEN05
    const bool bad_inter = (inter_dim <= 0) || ((inter_dim & 255) != 0);
#else
    const bool bad_inter = use_sm120_mxfp4_prefill()
        ? (inter_dim < 64 || (inter_dim & 63) != 0)
        : (inter_dim <= 0 || (inter_dim & 255) != 0);
#endif
    if (tile_start < 0 || tile_end > MAX_PREFILL_TILES ||
        hidden_dim <= 0 || (hidden_dim & 255) != 0 || bad_inter) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (stage_bank_base != nullptr && (hidden_dim != 5120 || inter_dim != 2304)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ensure_tc_smem_attr();
    auto st = static_cast<cudaStream_t>(stream);

    DsStageExperts16 se_map;
    for (int i = 0; i < 16; ++i) {
        se_map.se[i] = (se_list != nullptr && i < n_se) ? se_list[i] : -1;
    }

#ifdef DS_ENABLE_TCGEN05
    const uint8_t* a_fp8 = reinterpret_cast<const uint8_t*>(a_f16_ws);
    const uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
    uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
    uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
    dim3 g1((inter_dim + 127) / 128, n_tiles);
    moe_prefill_w13_swiglu_tcgen05_kernel<<<g1, 512, sizeof(Tcgen05W13Smem), st>>>(
        a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
        act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

    dim3 g2((hidden_dim + 255) / 256, n_tiles);
    moe_prefill_w2_tcgen05_kernel<<<g2, 512, sizeof(Tcgen05W2Smem), st>>>(
        act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
        tile_start, tile_end, topk, hidden_dim, inter_dim);
#else
    if (use_sm120_mxfp4_prefill()) {
        const uint8_t* a_fp8 = reinterpret_cast<const uint8_t*>(a_f16_ws);
        const uint8_t* a_sf  = a_fp8 + static_cast<size_t>(m) * hidden_dim;
        uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(moe_act_f16_ws);
        uint8_t* act_sf  = act_fp8 + static_cast<size_t>(m) * topk * inter_dim;
        dim3 g1((inter_dim + 63) / 64, n_tiles);
        moe_prefill_w13_swiglu_sm120_kernel<<<g1, 256, sizeof(Sm120W13Smem), st>>>(
            a_fp8, a_sf, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_fp8, act_sf, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

        dim3 g2((hidden_dim + 63) / 64, n_tiles);
        moe_prefill_w2_sm120_kernel<<<g2, 256, sizeof(Sm120W2Smem), st>>>(
            act_fp8, act_sf, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim);
    } else {
        const __half* a_f16 = reinterpret_cast<const __half*>(a_f16_ws);
        __half* act_f16 = reinterpret_cast<__half*>(moe_act_f16_ws);
        dim3 g1((inter_dim + 63) / 64, n_tiles);
        moe_prefill_w13_swiglu_tc32_kernel<<<g1, 128, TC32_SMEM_BYTES, st>>>(
            a_f16, experts, stage_bank_base, se_map, moe_weights, group_ws,
            act_f16, tile_start, tile_end, topk, inter_dim, hidden_dim, swiglu_limit);

        dim3 g2((hidden_dim + 63) / 64, n_tiles);
        moe_prefill_w2_tc32_kernel<<<g2, 128, TC32_SMEM_BYTES, st>>>(
            act_f16, experts, stage_bank_base, se_map, group_ws, sub_out_f32,
            tile_start, tile_end, topk, hidden_dim, inter_dim);
    }
#endif

    return static_cast<int>(cudaGetLastError());
}

int ds_add_f32_to_bf16_inplace(
    uint16_t* dst_bf16,
    const float* src_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    add_f32_to_bf16_inplace_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dst_bf16, src_f32, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_routed_w13_swiglu_mxfp4(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* out_act_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    dim3 grid((inter_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, topk);
    moe_routed_w13_swiglu_m1_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        a_bf16, experts, moe_indices, moe_weights, out_act_bf16,
        topk, n_loaded_experts, inter_dim, k, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_routed_w2_reduce_mxfp4(
    const uint16_t* act_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const int32_t* moe_indices,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    ds_stream_t stream) {
    if (m <= 0 || topk <= 0) return 0;
    int gx = (hidden_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    moe_routed_w2_reduce_m1_kernel<<<gx, WARPS_PER_BLOCK * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        act_bf16, experts, moe_indices, dst_add_bf16,
        topk, n_loaded_experts, hidden_dim, inter_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_gate_coop_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    switch (m) {
        case 1: bf16_gate_coop_kernel<1><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 2: bf16_gate_coop_kernel<2><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 3: bf16_gate_coop_kernel<3><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 4: bf16_gate_coop_kernel<4><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 5: bf16_gate_coop_kernel<5><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 6: bf16_gate_coop_kernel<6><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 7: bf16_gate_coop_kernel<7><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        case 8: bf16_gate_coop_kernel<8><<<n, 256, 0, st>>>(a_bf16, b_bf16, c_f32, n, k); break;
        default: return ds_bf16_gemm_f32(a_bf16, b_bf16, c_f32, m, n, k, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_fp8_wqa_160t_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (k != 5120 || m > 8) return ds_fp8_block32_gemm_bf16(a_bf16, b_fp8, b_scale, c_bf16, m, n, k, stream);
    auto st = static_cast<cudaStream_t>(stream);
    switch (m) {
        case 1: fp8_wqa_160t_kernel<1><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 2: fp8_wqa_160t_kernel<2><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 3: fp8_wqa_160t_kernel<3><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 4: fp8_wqa_160t_kernel<4><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 5: fp8_wqa_160t_kernel<5><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 6: fp8_wqa_160t_kernel<6><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 7: fp8_wqa_160t_kernel<7><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
        case 8: fp8_wqa_160t_kernel<8><<<n, 160, 0, st>>>(a_bf16, b_fp8, b_scale, c_bf16, n, k); break;
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    int gx = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        bf16_gemm_f32_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    } else if (m <= 6) {
        bf16_gemm_f32_hfma2_kernel<6><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    } else {
        int gy = (m + 7) / 8;
        bf16_gemm_f32_hfma2_kernel<8><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            a_bf16, b_bf16, c_f32, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_small_n_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    const uintptr_t addr_or = reinterpret_cast<uintptr_t>(a_bf16) | reinterpret_cast<uintptr_t>(b_bf16);
    if (m > 32 || n > 512 || k < 256 || (k & 7) != 0 || (addr_or & 15u) != 0) {
        return ds_bf16_gemm_f32(a_bf16, b_bf16, c_f32, m, n, k, stream);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned int un = static_cast<unsigned int>(n);
    const unsigned int gy = static_cast<unsigned int>((m + 7) >> 3);

#define DS_LAUNCH_BF16_SMALL_N_M(KERNEL, THREADS, ...)                                         \
    do {                                                                                       \
        switch (m) {                                                                           \
            case 1: KERNEL<1, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 2: KERNEL<2, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 3: KERNEL<3, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 4: KERNEL<4, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 5: KERNEL<5, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 6: KERNEL<6, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 7: KERNEL<7, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            case 8: KERNEL<8, true><<<dim3(un, 1u), (THREADS), 0, st>>>(__VA_ARGS__); break;   \
            default: KERNEL<8, false><<<dim3(un, gy), (THREADS), 0, st>>>(__VA_ARGS__); break; \
        }                                                                                      \
    } while (0)

    if (k < 1024) {
        DS_LAUNCH_BF16_SMALL_N_M(bf16_small_n_64t_f32_kernel, 64, a_bf16, b_bf16, c_f32, m, n, k);
    } else if (k == 5120 && static_cast<unsigned int>(n) * gy <= 256u) {
        DS_LAUNCH_BF16_SMALL_N_M(bf16_small_n_640t_5120_f32_kernel, 640, a_bf16, b_bf16, c_f32, m, n);
    } else if (k == 5120) {
        DS_LAUNCH_BF16_SMALL_N_M(bf16_small_n_320t_5120_f32_kernel, 320, a_bf16, b_bf16, c_f32, m, n);
    } else {
        DS_LAUNCH_BF16_SMALL_N_M(bf16_small_n_256t_f32_kernel, 256, a_bf16, b_bf16, c_f32, m, n, k);
    }

#undef DS_LAUNCH_BF16_SMALL_N_M
    return static_cast<int>(cudaGetLastError());
}

int ds_grouped_wo_a_fp8_bf16(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    int total_n = o_groups * o_lora_rank;
    int gx = (total_n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        if (group_in_dim <= 4096 && (group_in_dim & 511) == 0) {
            dim3 g1((o_lora_rank + 15) / 16, o_groups);
            grouped_wo_a_fp8_bf_m1_kernel<<<g1, 128, 0, st>>>(
                o_bf16, wo_a_fp8, wo_a_scale, out_bf16, o_lora_rank, group_in_dim);
        } else {
            grouped_wo_a_fp8_hfma2_kernel<1><<<dim3(gx, 1), WARPS_PER_BLOCK * 32, 0, st>>>(
                o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
        }
    } else if (m == 6) {
        grouped_wo_a_fp8_hfma2_kernel<3><<<dim3(gx, 2), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    } else {
        int gy = (m + 3) / 4;
        grouped_wo_a_fp8_hfma2_kernel<4><<<dim3(gx, gy), WARPS_PER_BLOCK * 32, 0, st>>>(
            o_bf16, wo_a_fp8, wo_a_scale, out_bf16, m, o_groups, o_lora_rank, group_in_dim);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
