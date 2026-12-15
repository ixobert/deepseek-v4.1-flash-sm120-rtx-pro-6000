#include "d1_kernels.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unordered_map>

namespace {

// Exact 16-byte UUID for RTX PRO 2000 Blackwell: GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00
static constexpr uint8_t RTX2000_UUID_BYTES[16] = {
    0x28, 0x61, 0x93, 0xac, 0x34, 0xa5, 0xbc, 0xf6,
    0x1b, 0x1d, 0x51, 0x6e, 0x18, 0x4c, 0x0e, 0x00,
};

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 b;
    memcpy(&b, &bits, sizeof(b));
    return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    __nv_bfloat16 b = __float2bfloat16(v);
    uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float bf16_round_f32(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

struct LtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct LtCtx {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t ws_bytes = 32ull * 1024 * 1024;
    std::unordered_map<uint64_t, LtPlan> plans;

    void ensure_init() {
        if (!handle) {
            cublasLtCreate(&handle);
            cudaMalloc(&workspace, ws_bytes);
        }
    }
};

LtCtx& lt_ctx() {
    static LtCtx ctx;
    return ctx;
}

uint64_t make_plan_key(int mode, int m, int n, int k) {
    uint64_t h = static_cast<uint64_t>(mode) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(m)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(n)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(k)) * 1099511628211ull;
    return h;
}

bool pick_heuristic_algo(
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    size_t ws_bytes,
    cublasLtMatmulAlgo_t* out_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t res[8];
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle, desc, lA, lB, lC, lC, pref, 8, res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        return false;
    }
    *out_algo = res[0].algo;
    return true;
}

// ---------------------------------------------------------------------------
// Embedding gather: 1 block of 256 threads per token (D = 2048 -> 8 BF16/thread)
// ---------------------------------------------------------------------------
__global__ void embed_gather_bf16_kernel(
    const uint16_t* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    uint16_t* __restrict__ out_bf16,
    int d) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int32_t tok = token_ids[t];
    int vec_d = d >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(
        embed_table + static_cast<size_t>(tok) * d);
    uint4* dst = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<size_t>(t) * d);
    for (int i = tid; i < vec_d; i += blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

// ---------------------------------------------------------------------------
// Exact LFM2 RMSNorm:
//   x32 = x.float()
//   out = (x32 * rsqrt(mean(x32^2) + eps)).to(bf16) * weight
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rmsnorm_row_bf16(
    const uint16_t* __restrict__ src_row,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ dst_row,
    int d,
    float eps) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int vec_d = d >> 3;

    const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_row);

    float sum_sq = 0.0f;
    for (int i = tid; i < vec_d; i += blockDim.x) {
        uint4 v = src4[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, off);
        }
        if (lane == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(d) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < vec_d; i += blockDim.x) {
        uint4 v = src4[i];
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&v);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 out_v;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(pv[j]);
            __nv_bfloat162 normed = __floats2bfloat162_rn(f.x * inv_rms, f.y * inv_rms);
            po[j] = __hmul2(normed, pw[j]);
        }
        dst4[i] = out_v;
    }
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t* __restrict__ out_bf16,
    int d,
    float eps) {
    int t = blockIdx.x;
    rmsnorm_row_bf16(
        x_bf16 + static_cast<size_t>(t) * d,
        weight_bf16,
        out_bf16 + static_cast<size_t>(t) * d,
        d,
        eps);
}

__global__ void gather_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ leaf_indices,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t* __restrict__ out_bf16,
    int d,
    float eps) {
    int i = blockIdx.x;
    int32_t src_t = leaf_indices[i];
    rmsnorm_row_bf16(
        x_bf16 + static_cast<size_t>(src_t) * d,
        weight_bf16,
        out_bf16 + static_cast<size_t>(i) * d,
        d,
        eps);
}

// ---------------------------------------------------------------------------
// Tree-aware ShortConv (L = 3, depthwise, exact BF16 match to lfm2_vl.py):
//   b, c, u = in_proj(x).chunk(3)
//   bu(t) = bf16(b(t) * u(t))
//   z(t) = bf16(w0 * bu(prev2(t)) + w1 * bu(prev1(t)) + w2 * bu(t))
//   out(t) = bf16(c(t) * z(t))
// ---------------------------------------------------------------------------
__global__ void shortconv_tree_bf16_kernel(
    const uint16_t* __restrict__ bcu_bf16,
    const uint16_t* __restrict__ conv_w_bf16,
    uint16_t* __restrict__ out_bf16,
    const int32_t* __restrict__ prev1,
    const int32_t* __restrict__ prev2,
    int d) {
    int t = blockIdx.x;
    int32_t p1 = prev1[t];
    int32_t p2 = prev2[t];
    size_t stride = static_cast<size_t>(d) * 3;
    const uint16_t* row0 = bcu_bf16 + static_cast<size_t>(t) * stride;
    const uint16_t* row1 = (p1 >= 0) ? (bcu_bf16 + static_cast<size_t>(p1) * stride) : nullptr;
    const uint16_t* row2 = (p2 >= 0) ? (bcu_bf16 + static_cast<size_t>(p2) * stride) : nullptr;
    uint16_t* dst = out_bf16 + static_cast<size_t>(t) * d;

    for (int col = threadIdx.x; col < d; col += blockDim.x) {
        float b0 = bf16_to_f32(row0[col]);
        float c0 = bf16_to_f32(row0[d + col]);
        float u0 = bf16_to_f32(row0[2 * d + col]);
        float bu0 = bf16_round_f32(b0 * u0);

        float bu1 = 0.0f;
        if (row1 != nullptr) {
            float b1 = bf16_to_f32(row1[col]);
            float u1 = bf16_to_f32(row1[2 * d + col]);
            bu1 = bf16_round_f32(b1 * u1);
        }

        float bu2 = 0.0f;
        if (row2 != nullptr) {
            float b2 = bf16_to_f32(row2[col]);
            float u2 = bf16_to_f32(row2[2 * d + col]);
            bu2 = bf16_round_f32(b2 * u2);
        }

        float w0 = bf16_to_f32(__ldg(conv_w_bf16 + col * 3 + 0));
        float w1 = bf16_to_f32(__ldg(conv_w_bf16 + col * 3 + 1));
        float w2 = bf16_to_f32(__ldg(conv_w_bf16 + col * 3 + 2));

        float z = bf16_round_f32(w0 * bu2 + w1 * bu1 + w2 * bu0);
        dst[col] = f32_to_bf16(c0 * z);
    }
}

// ---------------------------------------------------------------------------
// Fused per-head QK RMSNorm + half-split FP32 RoPE (head_dim = 64)
// Grid: (T, num_q_heads + num_kv_heads), Block: 32 threads (1 warp)
// ---------------------------------------------------------------------------
__global__ void qk_norm_rope_bf16_kernel(
    uint16_t* __restrict__ q_bf16,
    uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float rope_theta) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x; // 0..31 -> pair (lane, lane + 32)

    bool is_q = (h < num_q_heads);
    uint16_t* ptr = is_q
        ? (q_bf16 + (static_cast<size_t>(t) * num_q_heads + h) * 64)
        : (k_bf16 + (static_cast<size_t>(t) * num_kv_heads + (h - num_q_heads)) * 64);
    const uint16_t* nw = is_q ? q_norm_w : k_norm_w;

    float a = bf16_to_f32(ptr[lane]);
    float b = bf16_to_f32(ptr[lane + 32]);

    float sq = a * a + b * b;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + eps);

    float w_a = bf16_to_f32(__ldg(nw + lane));
    float w_b = bf16_to_f32(__ldg(nw + lane + 32));
    // Match RMSNorm: (x32 * rsqrt).to(bf16) * weight -> bf16
    float na = bf16_round_f32(bf16_round_f32(a * inv_rms) * w_a);
    float nb = bf16_round_f32(bf16_round_f32(b * inv_rms) * w_b);

    // Half-split RoPE in FP32
    float pos = static_cast<float>(positions[t]);
    float inv_freq = powf(rope_theta, -static_cast<float>(2 * lane) / 64.0f);
    float angle = pos * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    float ra = na * c - nb * s;
    float rb = nb * c + na * s;
    ptr[lane] = f32_to_bf16(ra);
    ptr[lane + 32] = f32_to_bf16(rb);
}

// ---------------------------------------------------------------------------
// Tree-aware Flash GQA Attention (head_dim = 64, O(T) VRAM, FP32 online softmax)
// Grid: (ceil(T / 4), num_q_heads), Block: 128 threads (4 warps)
// Each warp owns 1 query token tq and 1 Q head qh (sharing kvh = qh / gqa_ratio).
// All 4 warps cooperatively load K/V tiles of BK=32 into shared memory.
// ---------------------------------------------------------------------------
static constexpr int ATTN_BM = 4;
static constexpr int ATTN_BK = 32;

__global__ void tree_gqa_attn_bf16_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    uint16_t* __restrict__ out_bf16,
    const int32_t* __restrict__ branch_start,
    int trunk_len,
    int t_total,
    int num_q_heads,
    int num_kv_heads,
    float scale) {
    __shared__ uint16_t sK[ATTN_BK][64];
    __shared__ uint16_t sV[ATTN_BK][64];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int qh = blockIdx.y;
    int gqa_ratio = num_q_heads / num_kv_heads;
    int kvh = qh / gqa_ratio;

    int block_q0 = blockIdx.x * ATTN_BM;
    int tq = block_q0 + warp;
    bool q_valid = (tq < t_total);

    int my_bs = 0;
    bool my_is_branch = false;
    float q_lo = 0.0f, q_hi = 0.0f;
    if (q_valid) {
        my_is_branch = (tq >= trunk_len);
        my_bs = my_is_branch ? branch_start[tq] : 0;
        const uint16_t* qp = q_bf16 + (static_cast<size_t>(tq) * num_q_heads + qh) * 64;
        q_lo = bf16_to_f32(qp[lane]);
        q_hi = bf16_to_f32(qp[lane + 32]);
    }

    int block_q_end = min(block_q0 + ATTN_BM - 1, t_total - 1);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    auto run_range = [&](int k_begin, int k_end) {
        for (int k0 = k_begin; k0 < k_end; k0 += ATTN_BK) {
            int tile_len = min(ATTN_BK, k_end - k0);
            // Cooperatively load tile_len x 64 BF16 into sK and sV (128 threads -> 16 BF16/thread via 2x uint4)
            int total_u4 = tile_len * 8; // 64 BF16 = 8 uint4 per key row
            for (int idx = tid; idx < total_u4; idx += 128) {
                int r = idx >> 3;
                int c8 = (idx & 7) << 3;
                size_t kv_off = (static_cast<size_t>(k0 + r) * num_kv_heads + kvh) * 64 + c8;
                *reinterpret_cast<uint4*>(&sK[r][c8]) = __ldg(reinterpret_cast<const uint4*>(k_bf16 + kv_off));
                *reinterpret_cast<uint4*>(&sV[r][c8]) = __ldg(reinterpret_cast<const uint4*>(v_bf16 + kv_off));
            }
            __syncthreads();

            if (q_valid) {
                for (int r = 0; r < tile_len; ++r) {
                    int tk = k0 + r;
                    bool allowed = my_is_branch
                        ? ((tk < trunk_len) || (tk >= my_bs && tk <= tq))
                        : (tk <= tq);
                    if (!allowed) continue;

                    float k_lo = bf16_to_f32(sK[r][lane]);
                    float k_hi = bf16_to_f32(sK[r][lane + 32]);
                    float dot = q_lo * k_lo + q_hi * k_hi;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    }
                    float score = dot * scale;

                    float m_new = fmaxf(m_i, score);
                    float exp_old = isinf(m_i) ? 0.0f : expf(m_i - m_new);
                    float exp_new = expf(score - m_new);
                    float v_lo = bf16_to_f32(sV[r][lane]);
                    float v_hi = bf16_to_f32(sV[r][lane + 32]);
                    acc_lo = acc_lo * exp_old + exp_new * v_lo;
                    acc_hi = acc_hi * exp_old + exp_new * v_hi;
                    l_i = l_i * exp_old + exp_new;
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
    };

    // Pass 1: trunk keys [0, min(trunk_len, block_q_end + 1))
    int trunk_end = min(trunk_len, block_q_end + 1);
    if (trunk_end > 0) {
        run_range(0, trunk_end);
    }

    // Pass 2: branch keys for any branch queries in this block
    if (block_q_end >= trunk_len) {
        int b_first_q = max(block_q0, trunk_len);
        int min_bs = branch_start[b_first_q];
        for (int q_idx = b_first_q + 1; q_idx <= block_q_end; ++q_idx) {
            int bs = branch_start[q_idx];
            if (bs < min_bs) min_bs = bs;
        }
        run_range(min_bs, block_q_end + 1);
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* op = out_bf16 + (static_cast<size_t>(tq) * num_q_heads + qh) * 64;
        op[lane] = f32_to_bf16(acc_lo * inv_l);
        op[lane + 32] = f32_to_bf16(acc_hi * inv_l);
    }
}

// ---------------------------------------------------------------------------
// Fused SwiGLU from packed [T, 2*I] -> [T, I]
// ---------------------------------------------------------------------------
__global__ void swiglu_split_bf16_kernel(
    const uint16_t* __restrict__ gate_up_bf16,
    uint16_t* __restrict__ out_bf16,
    int inter_vec8) {
    int t = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= inter_vec8) return;
    size_t row_in = static_cast<size_t>(t) * (2 * inter_vec8);
    size_t row_out = static_cast<size_t>(t) * inter_vec8;
    const uint4* in4 = reinterpret_cast<const uint4*>(gate_up_bf16);
    uint4* out4 = reinterpret_cast<uint4*>(out_bf16);

    uint4 g4 = in4[row_in + col];
    uint4 u4 = in4[row_in + inter_vec8 + col];
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&g4);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&u4);
    uint4 o4;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&o4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg = __bfloat1622float2(pg[j]);
        float sx = fg.x / (1.0f + expf(-fg.x));
        float sy = fg.y / (1.0f + expf(-fg.y));
        __nv_bfloat162 sb = __floats2bfloat162_rn(sx, sy);
        po[j] = __hmul2(sb, pu[j]);
    }
    out4[row_out + col] = o4;
}

// ---------------------------------------------------------------------------
// Fused per-head QK RMSNorm + RoPE in-place on packed QKV [T, (Hq + 2*Hkv)*64]
// ---------------------------------------------------------------------------
__global__ void qk_norm_rope_qkv_bf16_kernel(
    uint16_t* __restrict__ qkv_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float rope_theta) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    int total_heads = num_q_heads + 2 * num_kv_heads;
    bool is_q = (h < num_q_heads);
    uint16_t* ptr = qkv_bf16 + (static_cast<size_t>(t) * total_heads + h) * 64;
    const uint16_t* nw = is_q ? q_norm_w : k_norm_w;

    float a = bf16_to_f32(ptr[lane]);
    float b = bf16_to_f32(ptr[lane + 32]);
    float sq = a * a + b * b;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + eps);
    float w_a = bf16_to_f32(__ldg(nw + lane));
    float w_b = bf16_to_f32(__ldg(nw + lane + 32));
    float na = bf16_round_f32(bf16_round_f32(a * inv_rms) * w_a);
    float nb = bf16_round_f32(bf16_round_f32(b * inv_rms) * w_b);

    float pos = static_cast<float>(positions[t]);
    float inv_freq = powf(rope_theta, -static_cast<float>(2 * lane) / 64.0f);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    ptr[lane] = f32_to_bf16(na * c - nb * s);
    ptr[lane + 32] = f32_to_bf16(nb * c + na * s);
}

// ---------------------------------------------------------------------------
// SM 12.0 BF16 Tensor Core FlashAttention-2 (mma.sync.aligned.m16n8k16)
// reading directly from packed QKV [T, (Hq + 2*Hkv)*64].
// Grid: (ceil(T / 64), num_q_heads), Block: 128 threads (4 warps, 16 Q/warp).
// Tile: BM=64 (4 warps x 16), BN=32, D=64. Zero O(T^2) VRAM.
// ---------------------------------------------------------------------------
static constexpr int TC_BM = 64;
static constexpr int TC_BN = 32;
static constexpr int TC_STRIDE = 72; // 64 + 8 BF16 padding (bank-conflict free)

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

__global__ void tree_gqa_attn_qkv_bf16_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    uint16_t* __restrict__ out_bf16,
    const int32_t* __restrict__ branch_start,
    int trunk_len,
    int t_total,
    int num_q_heads,
    int num_kv_heads,
    float scale) {
    // 2 * 32 * 72 * 2B = 9,216 B SMEM (high occupancy on SM 12.0)
    __shared__ uint16_t sK[TC_BN][TC_STRIDE];
    __shared__ uint16_t sV[TC_BN][TC_STRIDE];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;      // 0..7 (row within 8-row half)
    int tid_in_group = lane & 3;   // 0..3 (col pair within 8-col tile)

    int qh = blockIdx.y;
    int gqa_ratio = num_q_heads / num_kv_heads;
    int kvh = qh / gqa_ratio;
    int total_heads = num_q_heads + 2 * num_kv_heads;
    int k_head_off = num_q_heads + kvh;
    int v_head_off = num_q_heads + num_kv_heads + kvh;

    int block_q0 = blockIdx.x * TC_BM;
    int warp_q0 = block_q0 + warp * 16;
    int tq0 = warp_q0 + group_id;
    int tq1 = warp_q0 + group_id + 8;
    bool vq0 = (tq0 < t_total);
    bool vq1 = (tq1 < t_total);
    bool br0 = vq0 && (tq0 >= trunk_len);
    bool br1 = vq1 && (tq1 >= trunk_len);
    int bs0 = br0 ? branch_start[tq0] : 0;
    int bs1 = br1 ? branch_start[tq1] : 0;

    // Load Q[16, 64] for this warp directly into MMA A-operand registers:
    // 4 k-blocks of 16 -> q_reg[kb][4]
    uint32_t q_reg[4][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        int c0 = kb * 16 + tid_in_group * 2;
        int c1 = c0 + 8;
        if (vq0) {
            const uint16_t* qp0 = qkv_bf16 + (static_cast<size_t>(tq0) * total_heads + qh) * 64;
            q_reg[kb][0] = *reinterpret_cast<const uint32_t*>(qp0 + c0);
            q_reg[kb][2] = *reinterpret_cast<const uint32_t*>(qp0 + c1);
        } else {
            q_reg[kb][0] = 0u;
            q_reg[kb][2] = 0u;
        }
        if (vq1) {
            const uint16_t* qp1 = qkv_bf16 + (static_cast<size_t>(tq1) * total_heads + qh) * 64;
            q_reg[kb][1] = *reinterpret_cast<const uint32_t*>(qp1 + c0);
            q_reg[kb][3] = *reinterpret_cast<const uint32_t*>(qp1 + c1);
        } else {
            q_reg[kb][1] = 0u;
            q_reg[kb][3] = 0u;
        }
    }

    // Output accumulator O[16, 64] = 8 n8-tiles x 4 floats/thread = 32 floats
    float o_acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f;
        o_acc[j][1] = 0.0f;
        o_acc[j][2] = 0.0f;
        o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    int block_q_end = min(block_q0 + TC_BM - 1, t_total - 1);

    auto run_range = [&](int k_begin, int k_end) {
        for (int k0 = k_begin; k0 < k_end; k0 += TC_BN) {
            int tile_len = min(TC_BN, k_end - k0);
            // Cooperatively load K[tile_len, 64] and V[tile_len, 64] via uint4 (8 BF16)
            int total_u4 = TC_BN * 8;
            for (int idx = tid; idx < total_u4; idx += 128) {
                int r = idx >> 3;
                int c8 = (idx & 7) << 3;
                if (r < tile_len) {
                    size_t k_off = (static_cast<size_t>(k0 + r) * total_heads + k_head_off) * 64 + c8;
                    size_t v_off = (static_cast<size_t>(k0 + r) * total_heads + v_head_off) * 64 + c8;
                    *reinterpret_cast<uint4*>(&sK[r][c8]) = __ldg(reinterpret_cast<const uint4*>(qkv_bf16 + k_off));
                    *reinterpret_cast<uint4*>(&sV[r][c8]) = __ldg(reinterpret_cast<const uint4*>(qkv_bf16 + v_off));
                } else {
                    *reinterpret_cast<uint4*>(&sK[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sV[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            // 1. QK^T: S[16, 32] = Q[16, 64] @ sK[32, 64]^T using 4 n8-tiles x 4 k16-steps
            float s_tile[4][4];
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                int k_row = nb * 8 + group_id;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int col0 = kb * 16 + tid_in_group * 2;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][col0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][col0 + 8]);
                    mma_m16n8k16_bf16(
                        c0, c1, c2, c3,
                        q_reg[kb][0], q_reg[kb][1], q_reg[kb][2], q_reg[kb][3],
                        b0, b1, c0, c1, c2, c3);
                }
                s_tile[nb][0] = c0 * scale;
                s_tile[nb][1] = c1 * scale;
                s_tile[nb][2] = c2 * scale;
                s_tile[nb][3] = c3 * scale;
            }

            // 2. Apply tree causal mask & find row max across 32 columns (4 threads/row)
            float row_m0 = -INFINITY;
            float row_m1 = -INFINITY;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int tk_a = k0 + nb * 8 + tid_in_group * 2;
                int tk_b = tk_a + 1;
                bool ok0a = vq0 && (tk_a < k0 + tile_len) && (br0 ? ((tk_a < trunk_len) || (tk_a >= bs0 && tk_a <= tq0)) : (tk_a <= tq0));
                bool ok0b = vq0 && (tk_b < k0 + tile_len) && (br0 ? ((tk_b < trunk_len) || (tk_b >= bs0 && tk_b <= tq0)) : (tk_b <= tq0));
                bool ok1a = vq1 && (tk_a < k0 + tile_len) && (br1 ? ((tk_a < trunk_len) || (tk_a >= bs1 && tk_a <= tq1)) : (tk_a <= tq1));
                bool ok1b = vq1 && (tk_b < k0 + tile_len) && (br1 ? ((tk_b < trunk_len) || (tk_b >= bs1 && tk_b <= tq1)) : (tk_b <= tq1));

                s_tile[nb][0] = ok0a ? s_tile[nb][0] : -INFINITY;
                s_tile[nb][1] = ok0b ? s_tile[nb][1] : -INFINITY;
                s_tile[nb][2] = ok1a ? s_tile[nb][2] : -INFINITY;
                s_tile[nb][3] = ok1b ? s_tile[nb][3] : -INFINITY;

                row_m0 = fmaxf(row_m0, fmaxf(s_tile[nb][0], s_tile[nb][1]));
                row_m1 = fmaxf(row_m1, fmaxf(s_tile[nb][2], s_tile[nb][3]));
            }
            // Reduce max across 4 threads in the same row (tid_in_group 0..3)
            row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 1));
            row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 2));
            row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 1));
            row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 2));

            // 3. Online softmax update & pack P[16, 32] into BF16 MMA A-operands
            float m0_new = fmaxf(m0, row_m0);
            float m1_new = fmaxf(m1, row_m1);
            float alpha0 = (isinf(m0) || isinf(m0_new)) ? 0.0f : expf(m0 - m0_new);
            float alpha1 = (isinf(m1) || isinf(m1_new)) ? 0.0f : expf(m1 - m1_new);

            l0 *= alpha0;
            l1 *= alpha1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j][0] *= alpha0;
                o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1;
                o_acc[j][3] *= alpha1;
            }

            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            uint32_t p_reg[2][4]; // 2 k16-blocks (32 cols total)
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int nb0 = kb * 2;
                int nb1 = nb0 + 1;
                float p00 = isinf(s_tile[nb0][0]) ? 0.0f : expf(s_tile[nb0][0] - m0_new);
                float p01 = isinf(s_tile[nb0][1]) ? 0.0f : expf(s_tile[nb0][1] - m0_new);
                float p10 = isinf(s_tile[nb0][2]) ? 0.0f : expf(s_tile[nb0][2] - m1_new);
                float p11 = isinf(s_tile[nb0][3]) ? 0.0f : expf(s_tile[nb0][3] - m1_new);

                float q00 = isinf(s_tile[nb1][0]) ? 0.0f : expf(s_tile[nb1][0] - m0_new);
                float q01 = isinf(s_tile[nb1][1]) ? 0.0f : expf(s_tile[nb1][1] - m0_new);
                float q10 = isinf(s_tile[nb1][2]) ? 0.0f : expf(s_tile[nb1][2] - m1_new);
                float q11 = isinf(s_tile[nb1][3]) ? 0.0f : expf(s_tile[nb1][3] - m1_new);

                p_sum0 += p00 + p01 + q00 + q01;
                p_sum1 += p10 + p11 + q10 + q11;

                p_reg[kb][0] = pack_bf16x2(p00, p01);
                p_reg[kb][1] = pack_bf16x2(p10, p11);
                p_reg[kb][2] = pack_bf16x2(q00, q01);
                p_reg[kb][3] = pack_bf16x2(q10, q11);
            }
            p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);

            l0 += p_sum0;
            l1 += p_sum1;
            m0 = m0_new;
            m1 = m1_new;

            // 4. PV: O[16, 64] += P[16, 32] @ sV[32, 64] (8 n8-tiles x 2 k16-steps)
            // Note: MMA B-operand is col-major [k=16, n=8], so b0 packs (sV[r0][col], sV[r0+1][col]).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int v_col = j * 8 + group_id;
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    int r0 = kb * 16 + tid_in_group * 2;
                    uint32_t b0 = static_cast<uint32_t>(sV[r0][v_col]) |
                                  (static_cast<uint32_t>(sV[r0 + 1][v_col]) << 16);
                    uint32_t b1 = static_cast<uint32_t>(sV[r0 + 8][v_col]) |
                                  (static_cast<uint32_t>(sV[r0 + 9][v_col]) << 16);
                    mma_m16n8k16_bf16(
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                        p_reg[kb][0], p_reg[kb][1], p_reg[kb][2], p_reg[kb][3],
                        b0, b1,
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
                }
            }
            __syncthreads();
        }
    };

    int trunk_end = min(trunk_len, block_q_end + 1);
    if (trunk_end > 0) run_range(0, trunk_end);
    if (block_q_end >= trunk_len) {
        int b_first_q = max(block_q0, trunk_len);
        int min_bs = branch_start[b_first_q];
        for (int q_idx = b_first_q + 1; q_idx <= block_q_end; ++q_idx) {
            int bs = branch_start[q_idx];
            if (bs < min_bs) min_bs = bs;
        }
        run_range(min_bs, block_q_end + 1);
    }

    // Write normalized O[16, 64] in BF16
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (vq0) {
        uint16_t* op0 = out_bf16 + (static_cast<size_t>(tq0) * num_q_heads + qh) * 64;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c = j * 8 + tid_in_group * 2;
            *reinterpret_cast<uint32_t*>(op0 + c) = pack_bf16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
    }
    if (vq1) {
        uint16_t* op1 = out_bf16 + (static_cast<size_t>(tq1) * num_q_heads + qh) * 64;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c = j * 8 + tid_in_group * 2;
            *reinterpret_cast<uint32_t*>(op1 + c) = pack_bf16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// ---------------------------------------------------------------------------
// Readout-tokens-only LM head: Grid(n_toks, n_leaves), Block(256)
// Computes exact FP32 dot product of leaves_norm[leaf] and embed_table[tok_id].
// ---------------------------------------------------------------------------
__global__ void readout_logits_f32_kernel(
    const uint16_t* __restrict__ leaves_norm_bf16,
    const uint16_t* __restrict__ embed_table_bf16,
    const int32_t* __restrict__ target_tok_ids,
    float* __restrict__ out_logits_f32,
    int n_toks,
    int d) {
    __shared__ float smem[8];
    int tok_idx = blockIdx.x;
    int leaf_idx = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int vec_d = d >> 3;

    int32_t vocab_id = target_tok_ids[tok_idx];
    const uint4* h4 = reinterpret_cast<const uint4*>(
        leaves_norm_bf16 + static_cast<size_t>(leaf_idx) * d);
    const uint4* w4 = reinterpret_cast<const uint4*>(
        embed_table_bf16 + static_cast<size_t>(vocab_id) * d);

    float sum = 0.0f;
    for (int i = tid; i < vec_d; i += blockDim.x) {
        uint4 hv = h4[i];
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* ph = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(ph[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            sum += fh.x * fw.x + fh.y * fw.y;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
        }
        if (lane == 0) {
            out_logits_f32[static_cast<size_t>(leaf_idx) * n_toks + tok_idx] = total;
        }
    }
}

} // namespace

extern "C" {

int d1_cuda_init_rtx2000(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count != 1) {
        return -2;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    // Strict hardware contract: ONLY bind NVIDIA RTX PRO 2000 Blackwell (SM 12.0 + exact UUID).
    if (prop.major != 12 || prop.minor != 0) {
        return -2;
    }
    if (memcmp(prop.uuid.bytes, RTX2000_UUID_BYTES, 16) != 0) {
        return -2;
    }

    err = cudaSetDevice(0);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_device_id) *out_device_id = 0;
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int d1_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    return static_cast<int>(cudaMemGetInfo(out_free_bytes, out_total_bytes));
}

int d1_cuda_malloc(void** ptr, size_t bytes) {
    return static_cast<int>(cudaMalloc(ptr, bytes));
}

int d1_cuda_free(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int d1_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, d1_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int d1_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, d1_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int d1_cuda_stream_create(d1_stream_t* out_stream) {
    cudaStream_t st = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_stream = static_cast<d1_stream_t>(st);
    return 0;
}

int d1_cuda_stream_destroy(d1_stream_t stream) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int d1_cuda_stream_sync(d1_stream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

const char* d1_cuda_last_error_str(void) {
    return cudaGetErrorString(cudaGetLastError());
}

int d1_cublaslt_bf16_gemm(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float beta,
    d1_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    uint64_t key = make_plan_key(1, m, n, k);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);
        if (!pick_heuristic_algo(
                lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
                lt_ctx().ws_bytes, &plan.algo)) {
            return -101;
        }
        plan.valid = true;
    }

    float alpha = 1.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace, lt_ctx().ws_bytes, st));
}

int d1_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    d1_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    uint64_t key = make_plan_key(2, m, n, k);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_32F, n, m, n);
        if (!pick_heuristic_algo(
                lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
                lt_ctx().ws_bytes, &plan.algo)) {
            return -102;
        }
        plan.valid = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_f32, plan.lC, c_f32, plan.lC,
        &plan.algo, lt_ctx().workspace, lt_ctx().ws_bytes, st));
}

int d1_embed_gather_bf16(
    const uint16_t* embed_table,
    const int32_t* token_ids,
    uint16_t* out_bf16,
    int t,
    int d,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    embed_gather_bf16_kernel<<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        embed_table, token_ids, out_bf16, d);
    return static_cast<int>(cudaGetLastError());
}

int d1_rmsnorm_bf16(
    const uint16_t* x_bf16,
    const uint16_t* weight_bf16,
    uint16_t* out_bf16,
    int t,
    int d,
    float eps,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    rmsnorm_bf16_kernel<<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_bf16, weight_bf16, out_bf16, d, eps);
    return static_cast<int>(cudaGetLastError());
}

int d1_gather_rmsnorm_bf16(
    const uint16_t* x_bf16,
    const int32_t* leaf_indices,
    const uint16_t* weight_bf16,
    uint16_t* out_bf16,
    int n_leaves,
    int d,
    float eps,
    d1_stream_t stream) {
    if (n_leaves <= 0) return 0;
    gather_rmsnorm_bf16_kernel<<<n_leaves, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_bf16, leaf_indices, weight_bf16, out_bf16, d, eps);
    return static_cast<int>(cudaGetLastError());
}

int d1_shortconv_tree_bf16(
    const uint16_t* bcu_bf16,
    const uint16_t* conv_w_bf16,
    uint16_t* out_bf16,
    const int32_t* prev1,
    const int32_t* prev2,
    int t,
    int d,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    shortconv_tree_bf16_kernel<<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        bcu_bf16, conv_w_bf16, out_bf16, prev1, prev2, d);
    return static_cast<int>(cudaGetLastError());
}

int d1_qk_norm_rope_bf16(
    uint16_t* q_bf16,
    uint16_t* k_bf16,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    int t,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float rope_theta,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    dim3 grid(t, num_q_heads + num_kv_heads);
    qk_norm_rope_bf16_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, k_bf16, q_norm_w, k_norm_w, positions, num_q_heads, num_kv_heads, eps, rope_theta);
    return static_cast<int>(cudaGetLastError());
}

int d1_tree_gqa_attn_bf16(
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    uint16_t* out_bf16,
    const int32_t* branch_start,
    int trunk_len,
    int t,
    int num_q_heads,
    int num_kv_heads,
    float scale,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    int blocks_x = (t + ATTN_BM - 1) / ATTN_BM;
    dim3 grid(blocks_x, num_q_heads);
    tree_gqa_attn_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, k_bf16, v_bf16, out_bf16, branch_start, trunk_len, t,
        num_q_heads, num_kv_heads, scale);
    return static_cast<int>(cudaGetLastError());
}

int d1_swiglu_split_bf16(
    const uint16_t* gate_up_bf16,
    uint16_t* out_bf16,
    int t,
    int inter_size,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    int inter_vec8 = inter_size >> 3;
    int threads = 256;
    dim3 grid((inter_vec8 + threads - 1) / threads, t);
    swiglu_split_bf16_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_up_bf16, out_bf16, inter_vec8);
    return static_cast<int>(cudaGetLastError());
}

int d1_qk_norm_rope_qkv_bf16(
    uint16_t* qkv_bf16,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    int t,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float rope_theta,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    dim3 grid(t, num_q_heads + num_kv_heads);
    qk_norm_rope_qkv_bf16_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_bf16, q_norm_w, k_norm_w, positions, num_q_heads, num_kv_heads, eps, rope_theta);
    return static_cast<int>(cudaGetLastError());
}

int d1_tree_gqa_attn_qkv_bf16(
    const uint16_t* qkv_bf16,
    uint16_t* out_bf16,
    const int32_t* branch_start,
    int trunk_len,
    int t,
    int num_q_heads,
    int num_kv_heads,
    float scale,
    d1_stream_t stream) {
    if (t <= 0) return 0;
    int blocks_x = (t + TC_BM - 1) / TC_BM;
    dim3 grid(blocks_x, num_q_heads);
    tree_gqa_attn_qkv_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_bf16, out_bf16, branch_start, trunk_len, t,
        num_q_heads, num_kv_heads, scale);
    return static_cast<int>(cudaGetLastError());
}

int d1_readout_logits_f32(
    const uint16_t* leaves_norm_bf16,
    const uint16_t* embed_table_bf16,
    const int32_t* target_tok_ids,
    float* out_logits_f32,
    int n_leaves,
    int n_toks,
    int d,
    d1_stream_t stream) {
    if (n_leaves <= 0 || n_toks <= 0) return 0;
    dim3 grid(n_toks, n_leaves);
    readout_logits_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        leaves_norm_bf16, embed_table_bf16, target_tok_ids, out_logits_f32, n_toks, d);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
