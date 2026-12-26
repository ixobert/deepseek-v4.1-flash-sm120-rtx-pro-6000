#include "ds_common.cuh"
#include "ds_kernels.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}

// 1. In-place bias add: x[n, d] += bias[d]
__global__ void vision_add_bias_bf16_kernel(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    int n,
    int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * d;
    if (idx >= total) return;
    int col = idx % d;
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[col]));
}

// 2. In-place residual add: dst[i] += src[i]
__global__ void vision_add_residual_bf16_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    dst[idx] = f32_to_bf16(bf16_to_f32(dst[idx]) + bf16_to_f32(src[idx]));
}

// 3. RMSNorm [N, D] (D=1024, eps=1e-6) in FP32 matching vision.py:RMSNorm
__global__ void vision_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int n,
    int d,
    float eps) {
    int row = blockIdx.x;
    if (row >= n) return;
    const uint16_t* xr = x + static_cast<size_t>(row) * d;
    uint16_t* orow = out + static_cast<size_t>(row) * d;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sum_sq += v * v;
    }
    // Warp reduce
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

// 4. Split QKV [N, 3*D] -> Q, K, V [H, N, HD] with exact 2D RoPE on Q and K!
// Matches vision.py:get_vision_cos_sin(n_h, n_w, dim=HD/2, theta=10000) + apply_rotary.
__global__ void vision_rope_2d_split_qkv_bf16_kernel(
    const uint16_t* __restrict__ qkv,  // [N, 3 * H * HD]
    uint16_t* __restrict__ q_out,      // [H, N, HD]
    uint16_t* __restrict__ k_out,      // [H, N, HD]
    uint16_t* __restrict__ v_out,      // [H, N, HD]
    int n_h,
    int n_w,
    int n_heads,
    int head_dim,
    float theta) {
    int n = n_h * n_w;
    int tok = blockIdx.x;
    int head = blockIdx.y;
    if (tok >= n || head >= n_heads) return;

    int d_model = n_heads * head_dim;
    int half_hd = head_dim >> 1; // 32
    int qtr_hd = half_hd >> 1;   // 16 (half for hpos, half for wpos)
    int hpos = tok / n_w;
    int wpos = tok % n_w;

    const uint16_t* base = qkv + static_cast<size_t>(tok) * (3 * d_model);
    const uint16_t* q_in = base + head * head_dim;
    const uint16_t* k_in = base + d_model + head * head_dim;
    const uint16_t* v_in = base + 2 * d_model + head * head_dim;

    size_t out_off = (static_cast<size_t>(head) * n + tok) * head_dim;
    uint16_t* qo = q_out + out_off;
    uint16_t* ko = k_out + out_off;
    uint16_t* vo = v_out + out_off;

    int j = threadIdx.x; // 0..half_hd-1 (0..31)
    if (j < half_hd) {
        // First 16 frequencies use hpos, next 16 use wpos:
        // inv_freq[f] = 1.0 / (theta ** (2*f / half_hd))
        int is_w = (j >= qtr_hd) ? 1 : 0;
        int f_idx = is_w ? (j - qtr_hd) : j;
        float pos = static_cast<float>(is_w ? wpos : hpos);
        float exp_arg = static_cast<float>(2 * f_idx) / static_cast<float>(half_hd);
        float freq = pos * powf(theta, -exp_arg);
        float c = cosf(freq);
        float s = sinf(freq);

        float q1 = bf16_to_f32(q_in[j]);
        float q2 = bf16_to_f32(q_in[j + half_hd]);
        qo[j] = f32_to_bf16(q1 * c - q2 * s);
        qo[j + half_hd] = f32_to_bf16(q2 * c + q1 * s);

        float k1 = bf16_to_f32(k_in[j]);
        float k2 = bf16_to_f32(k_in[j + half_hd]);
        ko[j] = f32_to_bf16(k1 * c - k2 * s);
        ko[j + half_hd] = f32_to_bf16(k2 * c + k1 * s);

        vo[j] = v_in[j];
        vo[j + half_hd] = v_in[j + half_hd];
    }
}

__device__ __forceinline__ void vis_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void vis_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void vis_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void vis_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t vis_pack_bf16x2(float f0, float f1) {
    __nv_bfloat162_raw raw = __floats2bfloat162_rn(f0, f1);
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

// 5. SM120 Tensor Core bidirectional online-softmax SDPA for ViT (HD=64, N>=1):
// Q, K, V: [H, N, 64] BF16 -> Out: [N, H*64] BF16.
// Tile: BM=64 queries x BN=32 keys, D=64, 4 warps/CTA (128 threads, 16 Q rows/warp).
// Double-buffered bank-conflict-free SMEM: 2 x (32 x 36 u32) for K and V = 18,432 B (18.0 KiB),
// engineered for 4 CTAs/SM and ZERO register spills (localSizeBytes == 0).
__global__ void __launch_bounds__(128, 4) vision_sdpa_bidirectional_tc_bf16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    int n,
    int n_heads,
    float scale) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int head = static_cast<int>(blockIdx.y);
    if (head >= n_heads) return;

    const int q_row_base = static_cast<int>(blockIdx.x) * 64 + warp * 16;
    const int q_row_lo = q_row_base + gid;
    const int q_row_hi = q_row_base + gid + 8;

    const size_t head_elems = static_cast<size_t>(n) * 64;
    const uint16_t* q_head = q + static_cast<size_t>(head) * head_elems;
    const uint16_t* k_head = k + static_cast<size_t>(head) * head_elems;
    const uint16_t* v_head = v + static_cast<size_t>(head) * head_elems;

    // Load Q[16, 64] permanently into warp MMA A-fragments (16 u32 regs).
    const uint32_t* q_lo_u32 = (q_row_lo < n)
        ? reinterpret_cast<const uint32_t*>(q_head + static_cast<size_t>(q_row_lo) * 64)
        : nullptr;
    const uint32_t* q_hi_u32 = (q_row_hi < n)
        ? reinterpret_cast<const uint32_t*>(q_head + static_cast<size_t>(q_row_hi) * 64)
        : nullptr;

    uint32_t qa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        qa[ks][0] = (q_lo_u32 != nullptr) ? __ldg(q_lo_u32 + ks * 8 + tid4) : 0u;
        qa[ks][1] = (q_hi_u32 != nullptr) ? __ldg(q_hi_u32 + ks * 8 + tid4) : 0u;
        qa[ks][2] = (q_lo_u32 != nullptr) ? __ldg(q_lo_u32 + ks * 8 + 4 + tid4) : 0u;
        qa[ks][3] = (q_hi_u32 != nullptr) ? __ldg(q_hi_u32 + ks * 8 + 4 + tid4) : 0u;
    }

    // Running FP32 O[16, 64] accumulators (32 regs) and online softmax state (4 regs).
    float o_lo[8][2];
    float o_hi[8][2];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_lo[dt][0] = 0.0f;
        o_lo[dt][1] = 0.0f;
        o_hi[dt][0] = 0.0f;
        o_hi[dt][1] = 0.0f;
    }
    float m_max_lo = -INFINITY;
    float m_max_hi = -INFINITY;
    float l_sum_lo = 0.0f;
    float l_sum_hi = 0.0f;

    // Double-buffered SMEM: stride 36 u32 = 144 B (16B-aligned for cp.async.16, 0 bank conflicts
    // for both QK^T u32 loads and PV transposed u16 loads!).
    alignas(16) __shared__ uint32_t s_k[2][32][36];
    alignas(16) __shared__ uint32_t s_v[2][32][36];

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int r0 = tid >> 3;  // 0..15
    const int r1 = r0 + 16;   // 16..31
    const int c4 = tid & 7;   // 0..7 (8 x 16B = 128B = 64 BF16)

    auto load_kv_tile = [&](int tile_k, int buf) {
        uint4* dk0 = reinterpret_cast<uint4*>(s_k[buf][r0]);
        uint4* dv0 = reinterpret_cast<uint4*>(s_v[buf][r0]);
        if (tile_k + r0 < n) {
            const size_t off0 = static_cast<size_t>(tile_k + r0) * 64;
            vis_cp_async_16(dk0 + c4, reinterpret_cast<const uint4*>(k_head + off0) + c4);
            vis_cp_async_16(dv0 + c4, reinterpret_cast<const uint4*>(v_head + off0) + c4);
        } else {
            dk0[c4] = zero4;
            dv0[c4] = zero4;
        }

        uint4* dk1 = reinterpret_cast<uint4*>(s_k[buf][r1]);
        uint4* dv1 = reinterpret_cast<uint4*>(s_v[buf][r1]);
        if (tile_k + r1 < n) {
            const size_t off1 = static_cast<size_t>(tile_k + r1) * 64;
            vis_cp_async_16(dk1 + c4, reinterpret_cast<const uint4*>(k_head + off1) + c4);
            vis_cp_async_16(dv1 + c4, reinterpret_cast<const uint4*>(v_head + off1) + c4);
        } else {
            dk1[c4] = zero4;
            dv1[c4] = zero4;
        }
        vis_cp_async_commit();
    };

    const int num_tiles = (n + 31) >> 5;
    load_kv_tile(0, 0);

    for (int t = 0; t < num_tiles; ++t) {
        const int cur_buf = t & 1;
        const int next_t = t + 1;
        if (next_t < num_tiles) {
            load_kv_tile(next_t * 32, next_t & 1);
            vis_cp_async_wait<1>();
        } else {
            vis_cp_async_wait<0>();
        }
        __syncthreads();

        // 1. QK^T: Q[16, 64] @ K[32, 64]^T -> S[16, 32] across 4 N-tiles of 8 keys.
        const uint32_t (*sk_cur)[36] = s_k[cur_buf];
        float s_lo[4][2];
        float s_hi[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int k_row = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0 = sk_cur[k_row][ks * 8 + tid4];
                uint32_t b1 = sk_cur[k_row][ks * 8 + 4 + tid4];
                vis_mma_m16n8k16_bf16_f32(
                    d0, d1, d2, d3,
                    qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                    b0, b1,
                    d0, d1, d2, d3);
            }
            s_lo[nt][0] = d0;
            s_lo[nt][1] = d1;
            s_hi[nt][0] = d2;
            s_hi[nt][1] = d3;
        }

        // 2. Online softmax over S[16, 32] with exact -INFINITY OOB masking.
        const int tile_k = t * 32;
        float m_tile_lo = -INFINITY;
        float m_tile_hi = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kt0 = tile_k + nt * 8 + tid4 * 2;
            const int kt1 = kt0 + 1;
            s_lo[nt][0] = (kt0 < n) ? (s_lo[nt][0] * scale) : -INFINITY;
            s_lo[nt][1] = (kt1 < n) ? (s_lo[nt][1] * scale) : -INFINITY;
            s_hi[nt][0] = (kt0 < n) ? (s_hi[nt][0] * scale) : -INFINITY;
            s_hi[nt][1] = (kt1 < n) ? (s_hi[nt][1] * scale) : -INFINITY;
            m_tile_lo = fmaxf(m_tile_lo, fmaxf(s_lo[nt][0], s_lo[nt][1]));
            m_tile_hi = fmaxf(m_tile_hi, fmaxf(s_hi[nt][0], s_hi[nt][1]));
        }
        m_tile_lo = fmaxf(m_tile_lo, __shfl_xor_sync(0xFFFFFFFFu, m_tile_lo, 1));
        m_tile_lo = fmaxf(m_tile_lo, __shfl_xor_sync(0xFFFFFFFFu, m_tile_lo, 2));
        m_tile_hi = fmaxf(m_tile_hi, __shfl_xor_sync(0xFFFFFFFFu, m_tile_hi, 1));
        m_tile_hi = fmaxf(m_tile_hi, __shfl_xor_sync(0xFFFFFFFFu, m_tile_hi, 2));

        const float m_new_lo = (t > 0) ? fmaxf(m_max_lo, m_tile_lo) : m_tile_lo;
        const float m_new_hi = (t > 0) ? fmaxf(m_max_hi, m_tile_hi) : m_tile_hi;
        const float alpha_lo = (t > 0) ? expf(m_max_lo - m_new_lo) : 0.0f;
        const float alpha_hi = (t > 0) ? expf(m_max_hi - m_new_hi) : 0.0f;

        l_sum_lo *= alpha_lo;
        l_sum_hi *= alpha_hi;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_lo[dt][0] *= alpha_lo;
            o_lo[dt][1] *= alpha_lo;
            o_hi[dt][0] *= alpha_hi;
            o_hi[dt][1] *= alpha_hi;
        }

        // Compute exp(score - m_new) and pack directly into PV MMA A-fragments (zero shuffles!).
        float p_sum_lo = 0.0f;
        float p_sum_hi = 0.0f;
        uint32_t pa[2][4];
#pragma unroll
        for (int pks = 0; pks < 2; ++pks) {
            const int nt0 = pks * 2;
            const int nt1 = nt0 + 1;
            const int kt00 = tile_k + nt0 * 8 + tid4 * 2;
            const int kt01 = kt00 + 1;
            const int kt10 = tile_k + nt1 * 8 + tid4 * 2;
            const int kt11 = kt10 + 1;

            const float p00_lo = (kt00 < n) ? expf(s_lo[nt0][0] - m_new_lo) : 0.0f;
            const float p01_lo = (kt01 < n) ? expf(s_lo[nt0][1] - m_new_lo) : 0.0f;
            const float p00_hi = (kt00 < n) ? expf(s_hi[nt0][0] - m_new_hi) : 0.0f;
            const float p01_hi = (kt01 < n) ? expf(s_hi[nt0][1] - m_new_hi) : 0.0f;

            const float p10_lo = (kt10 < n) ? expf(s_lo[nt1][0] - m_new_lo) : 0.0f;
            const float p11_lo = (kt11 < n) ? expf(s_lo[nt1][1] - m_new_lo) : 0.0f;
            const float p10_hi = (kt10 < n) ? expf(s_hi[nt1][0] - m_new_hi) : 0.0f;
            const float p11_hi = (kt11 < n) ? expf(s_hi[nt1][1] - m_new_hi) : 0.0f;

            p_sum_lo += (p00_lo + p01_lo) + (p10_lo + p11_lo);
            p_sum_hi += (p00_hi + p01_hi) + (p10_hi + p11_hi);

            pa[pks][0] = vis_pack_bf16x2(p00_lo, p01_lo);
            pa[pks][1] = vis_pack_bf16x2(p00_hi, p01_hi);
            pa[pks][2] = vis_pack_bf16x2(p10_lo, p11_lo);
            pa[pks][3] = vis_pack_bf16x2(p10_hi, p11_hi);
        }
        p_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, p_sum_lo, 1);
        p_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, p_sum_lo, 2);
        p_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, p_sum_hi, 1);
        p_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, p_sum_hi, 2);
        l_sum_lo += p_sum_lo;
        l_sum_hi += p_sum_hi;
        m_max_lo = m_new_lo;
        m_max_hi = m_new_hi;

        // 3. PV: P[16, 32] @ V[32, 64] -> O[16, 64] across 2 K-slices x 8 D-tiles.
        const uint16_t (*sv_u16)[72] = reinterpret_cast<const uint16_t (*)[72]>(s_v[cur_buf]);
#pragma unroll
        for (int pks = 0; pks < 2; ++pks) {
            const int k0 = pks * 16 + tid4 * 2;
            const int k1 = k0 + 8;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = dt * 8 + gid;
                const uint32_t b0 = static_cast<uint32_t>(sv_u16[k0][d_col])
                    | (static_cast<uint32_t>(sv_u16[k0 + 1][d_col]) << 16);
                const uint32_t b1 = static_cast<uint32_t>(sv_u16[k1][d_col])
                    | (static_cast<uint32_t>(sv_u16[k1 + 1][d_col]) << 16);
                vis_mma_m16n8k16_bf16_f32(
                    o_lo[dt][0], o_lo[dt][1], o_hi[dt][0], o_hi[dt][1],
                    pa[pks][0], pa[pks][1], pa[pks][2], pa[pks][3],
                    b0, b1,
                    o_lo[dt][0], o_lo[dt][1], o_hi[dt][0], o_hi[dt][1]);
            }
        }

        if (next_t < num_tiles) {
            __syncthreads();
        }
    }

    // 4. Normalize and store Out[q_row, head * 64 + 0..63] as BF16.
    const float inv_l_lo = (l_sum_lo > 0.0f) ? (1.0f / l_sum_lo) : 0.0f;
    const float inv_l_hi = (l_sum_hi > 0.0f) ? (1.0f / l_sum_hi) : 0.0f;
    const size_t row_stride = static_cast<size_t>(n_heads) * 64;
    const size_t head_col = static_cast<size_t>(head) * 64;

    if (q_row_lo < n) {
        uint32_t* out_lo = reinterpret_cast<uint32_t*>(
            out + static_cast<size_t>(q_row_lo) * row_stride + head_col);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            out_lo[dt * 4 + tid4] = vis_pack_bf16x2(o_lo[dt][0] * inv_l_lo, o_lo[dt][1] * inv_l_lo);
        }
    }
    if (q_row_hi < n) {
        uint32_t* out_hi = reinterpret_cast<uint32_t*>(
            out + static_cast<size_t>(q_row_hi) * row_stride + head_col);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            out_hi[dt * 4 + tid4] = vis_pack_bf16x2(o_hi[dt][0] * inv_l_hi, o_hi[dt][1] * inv_l_hi);
        }
    }
}

// 6. SwiGLU: in[N, 2*I] -> out[N, I] where gate = in[:, :I], up = in[:, I:]
__global__ void vision_swiglu_bf16_kernel(
    const uint16_t* __restrict__ inp,
    uint16_t* __restrict__ out,
    int n,
    int inter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * inter;
    if (idx >= total) return;
    int row = idx / inter;
    int col = idx % inter;
    float g = bf16_to_f32(inp[static_cast<size_t>(row) * (2 * inter) + col]);
    float u = bf16_to_f32(inp[static_cast<size_t>(row) * (2 * inter) + inter + col]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(silu * u);
}

// 7. Exact GELU (matching torch.nn.functional.gelu default approximate='none'):
__global__ void vision_gelu_bf16_kernel(
    uint16_t* __restrict__ x,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = bf16_to_f32(x[idx]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = f32_to_bf16(g);
}

// 8. 3x3 Unfold matching Aligner.forward in vision.py:
// x: [n_h, n_w, D] -> permute(2,0,1) -> pad right/bottom to mult of r=3 -> unfold(3, stride=3) -> [n_llm_h * n_llm_w, D * 9]
// Note: F.unfold orders channels outermost: c * (r*r) + kh * r + kw!
__global__ void vision_unfold_3x3_bf16_kernel(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out,
    int n_h,
    int n_w,
    int d,
    int r) {
    int n_llm_h = (n_h + r - 1) / r;
    int n_llm_w = (n_w + r - 1) / r;
    int out_tok = blockIdx.x;
    if (out_tok >= n_llm_h * n_llm_w) return;
    int oh = out_tok / n_llm_w;
    int ow = out_tok % n_llm_w;

    int rr = r * r;
    int out_dim = d * rr;
    uint16_t* dst = out + static_cast<size_t>(out_tok) * out_dim;

    for (int col = threadIdx.x; col < out_dim; col += blockDim.x) {
        int c = col / rr;
        int rem = col % rr;
        int kh = rem / r;
        int kw = rem % r;
        int ih = oh * r + kh;
        int iw = ow * r + kw;
        uint16_t val = 0; // BF16 0.0
        if (ih < n_h && iw < n_w) {
            val = x[(static_cast<size_t>(ih) * n_w + iw) * d + c];
        }
        dst[col] = val;
    }
}

// 9. Inject encoded image embeddings + delimiters into h_hc [chunk_m, hc_mult, D]
// span_types[i]: 0=IMAGE_START, 1=IMAGE (uses aligner_row[img_idx]), 2=IMAGE_NEW_LINE, 3=IMAGE_END
__global__ void vision_inject_hc_bf16_kernel(
    uint16_t* __restrict__ h_hc,           // [chunk_m, hc_mult, D]
    const uint16_t* __restrict__ aligner,  // [n_img_rows, D]
    const uint16_t* __restrict__ img_start,// [D]
    const uint16_t* __restrict__ img_end,  // [D]
    const uint16_t* __restrict__ img_nl,   // [D]
    const uint8_t* __restrict__ types,     // [span_len]
    const int32_t* __restrict__ img_idxs,  // [span_len] (-1 for delimiters, else row index in aligner)
    int chunk_offset,                      // start index inside h_hc
    int span_len,
    int d,
    int hc_mult) {
    int i = blockIdx.x;
    if (i >= span_len) return;
    uint8_t ty = types[i];
    const uint16_t* src = nullptr;
    if (ty == 0) {
        src = img_start;
    } else if (ty == 2) {
        src = img_nl;
    } else if (ty == 3) {
        src = img_end;
    } else {
        int row = img_idxs[i];
        src = aligner + static_cast<size_t>(row) * d;
    }
    int tok = chunk_offset + i;
    for (int col = threadIdx.x; col < d; col += blockDim.x) {
        uint16_t v = src[col];
        for (int c = 0; c < hc_mult; ++c) {
            h_hc[(static_cast<size_t>(tok) * hc_mult + c) * d + col] = v;
        }
    }
}

} // namespace

extern "C" {

int ds_vision_add_bias_bf16(uint16_t* x, const uint16_t* bias, int n, int d, ds_stream_t stream) {
    int total = n * d;
    if (total <= 0) return 0;
    vision_add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, bias, n, d);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_add_residual_bf16(uint16_t* dst, const uint16_t* src, int total, ds_stream_t stream) {
    if (total <= 0) return 0;
    vision_add_residual_bf16_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, total);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_rmsnorm_bf16(
    const uint16_t* x, const uint16_t* w, uint16_t* out, int n, int d, float eps, ds_stream_t stream) {
    if (n <= 0) return 0;
    vision_rmsnorm_bf16_kernel<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, n, d, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_rope_2d_split_qkv_bf16(
    const uint16_t* qkv, uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    int n_h, int n_w, int n_heads, int head_dim, float theta, ds_stream_t stream) {
    int n = n_h * n_w;
    if (n <= 0) return 0;
    dim3 grid(n, n_heads);
    vision_rope_2d_split_qkv_bf16_kernel<<<grid, head_dim >> 1, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv, q_out, k_out, v_out, n_h, n_w, n_heads, head_dim, theta);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_sdpa_bidirectional_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, ds_stream_t stream) {
    if (n <= 0 || n_heads <= 0) return 0;
    dim3 grid((n + 63) / 64, n_heads);
    vision_sdpa_bidirectional_tc_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q, k, v, out, n, n_heads, scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_sdpa_tc_local_bytes(size_t* out_local_bytes, int* out_num_regs) {
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, vision_sdpa_bidirectional_tc_bf16_kernel);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_local_bytes != nullptr) *out_local_bytes = attr.localSizeBytes;
    if (out_num_regs != nullptr) *out_num_regs = attr.numRegs;
    return 0;
}

int ds_vision_swiglu_bf16(const uint16_t* inp, uint16_t* out, int n, int inter, ds_stream_t stream) {
    int total = n * inter;
    if (total <= 0) return 0;
    vision_swiglu_bf16_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(inp, out, n, inter);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_gelu_bf16(uint16_t* x, int total, ds_stream_t stream) {
    if (total <= 0) return 0;
    vision_gelu_bf16_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, total);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_unfold_3x3_bf16(
    const uint16_t* x, uint16_t* out, int n_h, int n_w, int d, int r, ds_stream_t stream) {
    int n_llm = ((n_h + r - 1) / r) * ((n_w + r - 1) / r);
    if (n_llm <= 0) return 0;
    vision_unfold_3x3_bf16_kernel<<<n_llm, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, out, n_h, n_w, d, r);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_inject_hc_bf16(
    uint16_t* h_hc, const uint16_t* aligner, const uint16_t* img_start, const uint16_t* img_end,
    const uint16_t* img_nl, const uint8_t* types, const int32_t* img_idxs,
    int chunk_offset, int span_len, int d, int hc_mult, ds_stream_t stream) {
    if (span_len <= 0) return 0;
    vision_inject_hc_bf16_kernel<<<span_len, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        h_hc, aligner, img_start, img_end, img_nl, types, img_idxs, chunk_offset, span_len, d, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
