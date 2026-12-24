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

// 5a. Reference arm (tests only): the scalar kernel that production used until 2026-12-24.
// Bidirectional online-softmax SDPA for ViT (H=16, HD=64):
// Q, K, V: [H, N, 64] BF16 -> Out: [N, H*64] BF16.
// 1 warp (32 threads) per (head, query_tok), 2 elements/lane (64 = 32 * 2), 4 warps/CTA = 128 threads!
__global__ void vision_sdpa_bidirectional_bf16_ref_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    int n,
    int n_heads,
    float scale) {
    int warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_tok = blockIdx.x * 4 + warp_in_cta;
    int head = blockIdx.y;
    if (q_tok >= n || head >= n_heads) return;

    const uint16_t* q_row = q + (static_cast<size_t>(head) * n + q_tok) * 64;
    float q0 = bf16_to_f32(q_row[lane]);
    float q1 = bf16_to_f32(q_row[lane + 32]);

    const uint16_t* k_head = k + static_cast<size_t>(head) * n * 64;
    const uint16_t* v_head = v + static_cast<size_t>(head) * n * 64;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int kt = 0; kt < n; ++kt) {
        const uint16_t* kr = k_head + static_cast<size_t>(kt) * 64;
        float dot = q0 * bf16_to_f32(kr[lane]) + q1 * bf16_to_f32(kr[lane + 32]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float score = dot * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        const uint16_t* vr = v_head + static_cast<size_t>(kt) * 64;
        o0 = o0 * alpha + p * bf16_to_f32(vr[lane]);
        o1 = o1 * alpha + p * bf16_to_f32(vr[lane + 32]);
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* out_row = out + static_cast<size_t>(q_tok) * (n_heads * 64) + head * 64;
    out_row[lane] = f32_to_bf16(o0 * inv_l);
    out_row[lane + 32] = f32_to_bf16(o1 * inv_l);
}

// 5b. Tensor Core bidirectional SDPA for the ViT (HD=64), Q, K, V: [H, N, 64] BF16 -> [N, H*64] BF16.
//
// One block = one head x (NW * 16) queries x all N keys. Each warp owns 16 queries and keeps their Q rows,
// scores, weights and output accumulators in registers; the only thing warps share is the current 64-key
// K/V tile, double-buffered in shared memory by cp.async (one barrier per tile).
//
// Precision: q.k, the weights, their sum and the output accumulators are FP32. mma takes 16-bit operands, so
// each FP32 weight p is split into three BF16 values with p == p1 + p2 + p3 exactly (24 mantissa bits, 8 per
// part) and P.V is three products into the same FP32 accumulator (PARTS = 3).
// The online-softmax offset is an integer power of two: p = 2^(score * log2e - m), m = ceil(max), so
// rescaling the accumulators when the running maximum grows is exact.
constexpr int VSDPA_TILE = 64;      // keys per shared-memory tile
constexpr int VSDPA_CHUNK = 32;     // keys per softmax step (score registers per lane = CHUNK / 2)
constexpr int VSDPA_GROUP = 8;       // tiles summed before they are added to the total (blocked summation)
constexpr int VSDPA_ROW = 64 + 8;   // u16 per tile row; 16 bytes of padding keep ldmatrix free of bank conflicts

__device__ __forceinline__ void vis_mma(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool TRANS>
__device__ __forceinline__ void vis_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* smem) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    if constexpr (TRANS) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
    }
}

// Splits (x0, x1) into PARTS packed BF16 pairs. The first PARTS - 1 parts are truncations (exact), the
// remainder is exact too; with PARTS == 3 the last part also fits BF16 exactly.
template <int PARTS>
__device__ __forceinline__ void vis_split_pair(float x0, float x1, uint32_t (&out)[PARTS]) {
#pragma unroll
    for (int i = 0; i < PARTS; ++i) {
        if (i == PARTS - 1 && PARTS < 3) {
            __nv_bfloat162 b = __floats2bfloat162_rn(x0, x1);
            out[i] = *reinterpret_cast<const uint32_t*>(&b);
        } else {
            uint32_t u0 = __float_as_uint(x0);
            uint32_t u1 = __float_as_uint(x1);
            out[i] = __byte_perm(u0, u1, 0x7632);
            if (i < PARTS - 1) {
                x0 -= __uint_as_float(u0 & 0xFFFF0000u);
                x1 -= __uint_as_float(u1 & 0xFFFF0000u);
            }
        }
    }
}

template <int NW, int PARTS, int MAX_BLOCKS>
__global__ void __launch_bounds__(NW * 32, MAX_BLOCKS) vision_sdpa_tc_bf16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    int n,
    int n_heads,
    float scale) {
    alignas(16) __shared__ uint16_t s_k[2][VSDPA_TILE][VSDPA_ROW];
    alignas(16) __shared__ uint16_t s_v[2][VSDPA_TILE][VSDPA_ROW];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int head = blockIdx.y;
    const int row_lo = (static_cast<int>(blockIdx.x) * NW + warp) * 16 + g;
    const int row_hi = row_lo + 8;
    const bool warp_live = row_lo - g < n;

    const size_t head_off = static_cast<size_t>(head) * n * 64;
    const uint16_t* k_head = k + head_off;
    const uint16_t* v_head = v + head_off;

    uint32_t qa[4][4];
    {
        const uint32_t* q_lo = reinterpret_cast<const uint32_t*>(q + head_off + static_cast<size_t>(row_lo) * 64);
        const uint32_t* q_hi = reinterpret_cast<const uint32_t*>(q + head_off + static_cast<size_t>(row_hi) * 64);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            qa[ks][0] = row_lo < n ? q_lo[ks * 8 + t] : 0u;
            qa[ks][1] = row_hi < n ? q_hi[ks * 8 + t] : 0u;
            qa[ks][2] = row_lo < n ? q_lo[ks * 8 + 4 + t] : 0u;
            qa[ks][3] = row_hi < n ? q_hi[ks * 8 + 4 + t] : 0u;
        }
    }

    // acc sums the current VSDPA_GROUP tiles, tot the finished groups: blocked summation, so an output takes
    // about 32 + n / 512 FP32 additions instead of n / 16, with less rounding error at no measurable cost.
    float acc[8][4], tot[8][4];
#pragma unroll
    for (int d8 = 0; d8 < 8; ++d8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[d8][i] = tot[d8][i] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f; // integer-valued running log2 offsets
    float l_lo = 0.0f, l_hi = 0.0f;     // this lane's share of the normaliser, split like acc / tot
    float lt_lo = 0.0f, lt_hi = 0.0f;

    const float to_log2 = scale * 1.4426950408889634f;
    const int n_tiles = (n + VSDPA_TILE - 1) / VSDPA_TILE;

    auto prefetch = [&](int tile) {
        const int buf = tile & 1;
        constexpr int PER_THREAD = VSDPA_TILE * 8 / (NW * 32);
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            const int idx = i * (NW * 32) + tid;
            const int r = idx >> 3;
            const int c = (idx & 7) * 8;
            const int key = tile * VSDPA_TILE + r;
            uint16_t* dk = &s_k[buf][r][c];
            uint16_t* dv = &s_v[buf][r][c];
            if (key < n) {
                const size_t off = static_cast<size_t>(key) * 64 + c;
                asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n"
                             :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dk))), "l"(k_head + off));
                asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n"
                             :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dv))), "l"(v_head + off));
            } else {
                *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // 2^-shift for an integer-valued shift >= 0 (exact; 0 once it leaves the normal range).
    auto pow2_neg = [](float shift) {
        return shift < 126.0f ? __uint_as_float(static_cast<uint32_t>(127 - static_cast<int>(shift)) << 23) : 0.0f;
    };

    prefetch(0);
    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tile + 1 < n_tiles) {
            prefetch(tile + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (!warp_live) {
            __syncthreads();
            continue;
        }
        const int buf = tile & 1;
        const int mrow = lane & 7;
        const int mat = lane >> 3;

#pragma unroll
        for (int k0 = 0; k0 < VSDPA_TILE; k0 += VSDPA_CHUNK) {
            constexpr int N8 = VSDPA_CHUNK / 8;
            float s[N8][4];
            // Each 16-dim partial of q.k starts from zero in the Tensor Core; the four are added in scalar FP32.
            auto qk = [&](int j, int ks, uint32_t b0, uint32_t b1) {
                float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                vis_mma(z, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
#pragma unroll
                for (int i = 0; i < 4; ++i) s[j][i] = ks == 0 ? z[i] : s[j][i] + z[i];
            };
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int j = 0; j < N8; j += 2) {
                    uint32_t b[4];
                    vis_ldmatrix_x4<false>(
                        b, &s_k[buf][k0 + j * 8 + (mat >> 1) * 8 + mrow][ks * 16 + (mat & 1) * 8]);
                    qk(j, ks, b[0], b[1]);
                    qk(j + 1, ks, b[2], b[3]);
                }
            }

            const int first_key = tile * VSDPA_TILE + k0;
            if (first_key + VSDPA_CHUNK > n) {
#pragma unroll
                for (int j = 0; j < N8; ++j) {
                    const int key = first_key + j * 8 + 2 * t;
                    if (key >= n) s[j][0] = s[j][2] = -1e30f;
                    if (key + 1 >= n) s[j][1] = s[j][3] = -1e30f;
                }
            }

            float mx_lo = -1e30f, mx_hi = -1e30f;
#pragma unroll
            for (int j = 0; j < N8; ++j) {
                mx_lo = fmaxf(mx_lo, fmaxf(s[j][0], s[j][1]));
                mx_hi = fmaxf(mx_hi, fmaxf(s[j][2], s[j][3]));
            }
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xFFFFFFFFu, mx_lo, 1));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xFFFFFFFFu, mx_hi, 1));
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xFFFFFFFFu, mx_lo, 2));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xFFFFFFFFu, mx_hi, 2));
            const float c_lo = ceilf(mx_lo * to_log2);
            const float c_hi = ceilf(mx_hi * to_log2);
            if (c_lo > m_lo || c_hi > m_hi) {
                const float nm_lo = fmaxf(m_lo, c_lo);
                const float nm_hi = fmaxf(m_hi, c_hi);
                const float a_lo = pow2_neg(nm_lo - m_lo);
                const float a_hi = pow2_neg(nm_hi - m_hi);
#pragma unroll
                for (int d8 = 0; d8 < 8; ++d8) {
                    acc[d8][0] *= a_lo;
                    tot[d8][0] *= a_lo;
                    acc[d8][1] *= a_lo;
                    tot[d8][1] *= a_lo;
                    acc[d8][2] *= a_hi;
                    tot[d8][2] *= a_hi;
                    acc[d8][3] *= a_hi;
                    tot[d8][3] *= a_hi;
                }
                l_lo *= a_lo;
                l_hi *= a_hi;
                lt_lo *= a_lo;
                lt_hi *= a_hi;
                m_lo = nm_lo;
                m_hi = nm_hi;
            }

            auto weight = [&](float sc, float m) { return exp2f(__fmaf_rn(sc, to_log2, -m)); };
#pragma unroll
            for (int j = 0; j < N8; ++j) {
                s[j][0] = weight(s[j][0], m_lo);
                s[j][1] = weight(s[j][1], m_lo);
                s[j][2] = weight(s[j][2], m_hi);
                s[j][3] = weight(s[j][3], m_hi);
                l_lo += s[j][0] + s[j][1];
                l_hi += s[j][2] + s[j][3];
            }

            // The score fragment (rows g, g+8; keys 2t, 2t+1 of each 8-key block) is already the A fragment
            // of P for the 16 x 16 product with V: block 2i gives a0/a1, block 2i+1 gives a2/a3.
            // The parts of one 16-key block are chained from zero, smallest first, and the partial is added to
            // the accumulator in scalar FP32: chaining the running accumulator itself through the Tensor Core
            // biases it (its adder truncates) and fails the accuracy gate.
#pragma unroll
            for (int j = 0; j < N8; j += 2) {
                uint32_t a0[PARTS], a1[PARTS], a2[PARTS], a3[PARTS];
                vis_split_pair<PARTS>(s[j][0], s[j][1], a0);
                vis_split_pair<PARTS>(s[j][2], s[j][3], a1);
                vis_split_pair<PARTS>(s[j + 1][0], s[j + 1][1], a2);
                vis_split_pair<PARTS>(s[j + 1][2], s[j + 1][3], a3);
#pragma unroll
                for (int d8 = 0; d8 < 8; d8 += 2) {
                    uint32_t b[4];
                    vis_ldmatrix_x4<true>(
                        b, &s_v[buf][k0 + j * 8 + (mat & 1) * 8 + mrow][(d8 + (mat >> 1)) * 8]);
                    float z0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float z1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int pt = PARTS - 1; pt >= 0; --pt) {
                        vis_mma(z0, a0[pt], a1[pt], a2[pt], a3[pt], b[0], b[1]);
                        vis_mma(z1, a0[pt], a1[pt], a2[pt], a3[pt], b[2], b[3]);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[d8][i] += z0[i];
                        acc[d8 + 1][i] += z1[i];
                    }
                }
            }
        }
        if (tile % VSDPA_GROUP == VSDPA_GROUP - 1 || tile + 1 == n_tiles) {
#pragma unroll
            for (int d8 = 0; d8 < 8; ++d8) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tot[d8][i] += acc[d8][i];
                    acc[d8][i] = 0.0f;
                }
            }
            lt_lo += l_lo;
            lt_hi += l_hi;
            l_lo = l_hi = 0.0f;
        }
        __syncthreads(); // the next prefetch overwrites this tile's buffer
    }

    if (!warp_live) return;
    lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 1);
    lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 1);
    lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 2);
    lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 2);
    const float inv_lo = lt_lo > 0.0f ? 1.0f / lt_lo : 0.0f;
    const float inv_hi = lt_hi > 0.0f ? 1.0f / lt_hi : 0.0f;
    auto emit = [&](int row, float inv, int c) {
        if (row >= n) return;
        uint16_t* dst = out + (static_cast<size_t>(row) * n_heads + head) * 64 + 2 * t;
#pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            __nv_bfloat162 o = __floats2bfloat162_rn(tot[d8][c] * inv, tot[d8][c + 1] * inv);
            *reinterpret_cast<uint32_t*>(dst + d8 * 8) = *reinterpret_cast<const uint32_t*>(&o);
        }
    };
    emit(row_lo, inv_lo, 0);
    emit(row_hi, inv_hi, 2);
}

template <int NW, int PARTS, int MAX_BLOCKS>
int launch_vision_sdpa_tc(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, ds_stream_t stream) {
    dim3 grid((n + NW * 16 - 1) / (NW * 16), n_heads);
    vision_sdpa_tc_bf16_kernel<NW, PARTS, MAX_BLOCKS><<<
        grid, NW * 32, 0, static_cast<cudaStream_t>(stream)>>>(q, k, v, out, n, n_heads, scale);
    return static_cast<int>(cudaGetLastError());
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

int ds_vision_sdpa_bidirectional_bf16_ref(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, ds_stream_t stream) {
    if (n <= 0) return 0;
    dim3 grid((n + 3) / 4, n_heads);
    vision_sdpa_bidirectional_bf16_ref_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q, k, v, out, n, n_heads, scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_vision_sdpa_bidirectional_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, ds_stream_t stream) {
    if (n <= 0) return 0;
    return launch_vision_sdpa_tc<8, 3, 2>(q, k, v, out, n, n_heads, scale, stream);
}

int ds_vision_sdpa_tc_regs(int* regs, int* smem) {
    cudaFuncAttributes at{};
    cudaError_t e = cudaFuncGetAttributes(&at, vision_sdpa_tc_bf16_kernel<8, 3, 2>);
    *regs = at.numRegs;
    *smem = static_cast<int>(at.sharedSizeBytes);
    return static_cast<int>(e);
}

int ds_vision_sdpa_bidirectional_bf16_variant(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, int variant, ds_stream_t stream) {
    if (n <= 0) return 0;
    switch (variant) {
#define V(id, ...) case id: return launch_vision_sdpa_tc<__VA_ARGS__>(q, k, v, out, n, n_heads, scale, stream)
        V(0, 8, 3, 2); // production
        V(1, 4, 3, 2); // half-size blocks, same values
        V(2, 8, 2, 2); // weights as 2 x BF16: faster, fails the accuracy gate
        V(3, 8, 1, 2); // weights rounded to BF16: faster still, fails it badly
#undef V
        default: return -1;
    }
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
