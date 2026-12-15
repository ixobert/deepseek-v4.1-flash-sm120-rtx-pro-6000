#include "embed_kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {

int embed_cuda_set_device(int dev) { return static_cast<int>(cudaSetDevice(dev)); }
int embed_cuda_mem_info(size_t* free_b, size_t* total_b) {
    return static_cast<int>(cudaMemGetInfo(free_b, total_b));
}
int embed_cuda_malloc(void** ptr, size_t bytes) { return static_cast<int>(cudaMalloc(ptr, bytes)); }
int embed_cuda_free(void* ptr) { return static_cast<int>(cudaFree(ptr)); }
int embed_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, embed_stream_t st) {
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(st)));
}
int embed_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, embed_stream_t st) {
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st)));
}
int embed_stream_create(embed_stream_t* st) {
    cudaStream_t s = nullptr;
    auto err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *st = static_cast<embed_stream_t>(s);
    return static_cast<int>(err);
}
int embed_stream_sync(embed_stream_t st) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(st)));
}
int embed_stream_destroy(embed_stream_t st) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(st)));
}

int embed_cublas_create(embed_cublas_t* h, embed_stream_t st) {
    cublasHandle_t handle = nullptr;
    auto err = cublasCreate(&handle);
    if (err != CUBLAS_STATUS_SUCCESS) return static_cast<int>(err);
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    err = cublasSetStream(handle, static_cast<cudaStream_t>(st));
    *h = static_cast<embed_cublas_t>(handle);
    return static_cast<int>(err);
}
int embed_cublas_destroy(embed_cublas_t h) {
    return static_cast<int>(cublasDestroy(static_cast<cublasHandle_t>(h)));
}

// C[m, n] = A[m, k] * B[n, k]^T (all row-major BF16, FP32 accumulation)
int embed_gemm_bf16(
    embed_cublas_t h,
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* c,
    int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasGemmEx(
        static_cast<cublasHandle_t>(h),
        CUBLAS_OP_T, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        b, CUDA_R_16BF, k,
        a, CUDA_R_16BF, k,
        &beta,
        c, CUDA_R_16BF, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // extern "C"

__device__ __forceinline__ float bf16_to_f32(uint16_t x) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x));
}
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int d, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t* xr = x + static_cast<size_t>(row) * d;
    uint16_t* yr = y + static_cast<size_t>(row) * d;

    float s = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        s += v * v;
    }
    s = warp_sum(s);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sw[0] = rsqrtf(v / static_cast<float>(d) + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int i = tid; i < d; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]) * inv * bf16_to_f32(w[i]);
        yr[i] = f32_to_bf16(v);
    }
}

extern "C" int embed_rmsnorm_bf16(
    const uint16_t* x, const uint16_t* w, uint16_t* y,
    int rows, int d, float eps, embed_stream_t st) {
    if (rows <= 0) return 0;
    rmsnorm_bf16_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(st)>>>(x, w, y, d, eps);
    return static_cast<int>(cudaGetLastError());
}

// Fused head-wise RMSNorm + NeoX half-split RoPE for Q and K in packed QKV [T, (nq + 2*nkv) * hd]
// Grid: (nq + nkv, seq_len), Block: 64 threads (hd == 128 => 2 elems/thread, half = 64)
__global__ void qkv_qk_norm_rope_kernel(
    uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int nq, int nkv, int hd, float eps) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..63
    int half = hd >> 1;    // 64
    int total_h = nq + 2 * nkv;
    uint16_t* ptr = qkv + (static_cast<size_t>(t) * total_h + h) * hd;
    const uint16_t* nw = (h < nq) ? q_norm_w : k_norm_w;

    float v0 = bf16_to_f32(ptr[tid]);
    float v1 = bf16_to_f32(ptr[tid + half]);
    float sq = v0 * v0 + v1 * v1;
    sq = warp_sum(sq);
    __shared__ float sw[2];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    float tot = sw[0] + sw[1];
    float inv = rsqrtf(tot / static_cast<float>(hd) + eps);

    float n0 = v0 * inv * bf16_to_f32(nw[tid]);
    float n1 = v1 * inv * bf16_to_f32(nw[tid + half]);

    float c = cos_tab[static_cast<size_t>(t) * half + tid];
    float s = sin_tab[static_cast<size_t>(t) * half + tid];
    ptr[tid]        = f32_to_bf16(n0 * c - n1 * s);
    ptr[tid + half] = f32_to_bf16(n1 * c + n0 * s);
}

extern "C" int embed_qkv_qk_norm_rope_bf16(
    uint16_t* qkv,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const float* cos_tab,
    const float* sin_tab,
    int seq_len, int nq, int nkv, int hd, float eps,
    embed_stream_t st) {
    if (seq_len <= 0) return 0;
    dim3 grid(nq + nkv, seq_len);
    qkv_qk_norm_rope_kernel<<<grid, hd >> 1, 0, static_cast<cudaStream_t>(st)>>>(
        qkv, q_norm_w, k_norm_w, cos_tab, sin_tab, nq, nkv, hd, eps);
    return static_cast<int>(cudaGetLastError());
}

// Causal GQA online-softmax attention (1 warp per (q_head, query_pos), 4 elems/lane for D=128)
__global__ void gqa_causal_attn_bf16_kernel(
    const uint16_t* __restrict__ qkv,
    uint16_t* __restrict__ out,
    int seq_len, int nq, int nkv, int hd) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int group = nq / nkv;
    int kvh = qh / group;
    int total_h = nq + 2 * nkv;
    float scale = rsqrtf(static_cast<float>(hd));

    const uint16_t* q_ptr = qkv + (static_cast<size_t>(t) * total_h + qh) * hd;
    float q0 = bf16_to_f32(q_ptr[lane]);
    float q1 = bf16_to_f32(q_ptr[lane + 32]);
    float q2 = bf16_to_f32(q_ptr[lane + 64]);
    float q3 = bf16_to_f32(q_ptr[lane + 96]);

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int s = 0; s <= t; ++s) {
        const uint16_t* k_ptr = qkv + (static_cast<size_t>(s) * total_h + nq + kvh) * hd;
        const uint16_t* v_ptr = qkv + (static_cast<size_t>(s) * total_h + nq + nkv + kvh) * hd;
        float dot = q0 * bf16_to_f32(k_ptr[lane])
                  + q1 * bf16_to_f32(k_ptr[lane + 32])
                  + q2 * bf16_to_f32(k_ptr[lane + 64])
                  + q3 * bf16_to_f32(k_ptr[lane + 96]);
        dot = warp_sum(dot) * scale;

        float m_new = fmaxf(m, dot);
        float exp_old = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * exp_old + p;
        o0 = o0 * exp_old + p * bf16_to_f32(v_ptr[lane]);
        o1 = o1 * exp_old + p * bf16_to_f32(v_ptr[lane + 32]);
        o2 = o2 * exp_old + p * bf16_to_f32(v_ptr[lane + 64]);
        o3 = o3 * exp_old + p * bf16_to_f32(v_ptr[lane + 96]);
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint16_t* o_ptr = out + (static_cast<size_t>(t) * nq + qh) * hd;
    o_ptr[lane]      = f32_to_bf16(o0 * inv_l);
    o_ptr[lane + 32] = f32_to_bf16(o1 * inv_l);
    o_ptr[lane + 64] = f32_to_bf16(o2 * inv_l);
    o_ptr[lane + 96] = f32_to_bf16(o3 * inv_l);
}

extern "C" int embed_gqa_causal_attn_bf16(
    const uint16_t* qkv, uint16_t* out,
    int seq_len, int nq, int nkv, int hd, embed_stream_t st) {
    if (seq_len <= 0) return 0;
    dim3 grid(nq, seq_len);
    gqa_causal_attn_bf16_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(st)>>>(
        qkv, out, seq_len, nq, nkv, hd);
    return static_cast<int>(cudaGetLastError());
}

__global__ void swiglu_packed_bf16_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    int rows, int inter) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * inter;
    if (idx >= total) return;
    int r = static_cast<int>(idx / inter);
    int c = static_cast<int>(idx % inter);
    const uint16_t* row = gate_up + static_cast<size_t>(r) * (2 * inter);
    float g = bf16_to_f32(row[c]);
    float u = bf16_to_f32(row[inter + c]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(silu * u);
}

extern "C" int embed_swiglu_packed_bf16(
    const uint16_t* gate_up, uint16_t* out,
    int rows, int inter, embed_stream_t st) {
    size_t total = static_cast<size_t>(rows) * inter;
    if (total == 0) return 0;
    int blocks = static_cast<int>((total + 255) / 256);
    swiglu_packed_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        gate_up, out, rows, inter);
    return static_cast<int>(cudaGetLastError());
}

__global__ void residual_add_bf16_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
    }
}

extern "C" int embed_residual_add_bf16(
    uint16_t* dst, const uint16_t* src, size_t n, embed_stream_t st) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    residual_add_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(dst, src, n);
    return static_cast<int>(cudaGetLastError());
}
