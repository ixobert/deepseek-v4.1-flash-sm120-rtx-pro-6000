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

// 5. Bidirectional online-softmax SDPA for ViT (H=16, HD=64):
// Q, K, V: [H, N, 64] BF16 -> Out: [N, H*64] BF16.
// 1 warp (32 threads) per (head, query_tok), 2 elements/lane (64 = 32 * 2), 4 warps/CTA = 128 threads!
__global__ void vision_sdpa_bidirectional_bf16_kernel(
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
    if (n <= 0) return 0;
    dim3 grid((n + 3) / 4, n_heads);
    vision_sdpa_bidirectional_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q, k, v, out, n, n_heads, scale);
    return static_cast<int>(cudaGetLastError());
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
