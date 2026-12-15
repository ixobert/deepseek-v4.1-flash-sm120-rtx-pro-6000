#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* embed_stream_t;
typedef void* embed_cublas_t;

int embed_cuda_set_device(int dev);
int embed_cuda_mem_info(size_t* free_b, size_t* total_b);
int embed_cuda_malloc(void** ptr, size_t bytes);
int embed_cuda_free(void* ptr);
int embed_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, embed_stream_t st);
int embed_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, embed_stream_t st);
int embed_stream_create(embed_stream_t* st);
int embed_stream_sync(embed_stream_t st);
int embed_stream_destroy(embed_stream_t st);

int embed_cublas_create(embed_cublas_t* h, embed_stream_t st);
int embed_cublas_destroy(embed_cublas_t h);
int embed_gemm_bf16(
    embed_cublas_t h,
    const uint16_t* a, // [m, k] row-major BF16
    const uint16_t* b, // [n, k] row-major BF16 (transposed)
    uint16_t* c,       // [m, n] row-major BF16
    int m, int n, int k);

int embed_rmsnorm_bf16(
    const uint16_t* x, const uint16_t* w, uint16_t* y,
    int rows, int d, float eps, embed_stream_t st);

// Fused Q/K head-wise RMSNorm + NeoX half-split RoPE on packed QKV [T, (nq + 2*nkv) * hd]
int embed_qkv_qk_norm_rope_bf16(
    uint16_t* qkv,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const float* cos_tab,
    const float* sin_tab,
    int seq_len, int nq, int nkv, int hd, float eps,
    embed_stream_t st);

// Causal GQA FlashAttention (online softmax, D=128) on packed QKV -> out [T, nq * hd]
int embed_gqa_causal_attn_bf16(
    const uint16_t* qkv,
    uint16_t* out,
    int seq_len, int nq, int nkv, int hd,
    embed_stream_t st);

// Fused SwiGLU on packed [T, 2 * inter] (gate = row[0..inter], up = row[inter..2*inter]) -> [T, inter]
int embed_swiglu_packed_bf16(
    const uint16_t* gate_up, uint16_t* out,
    int rows, int inter, embed_stream_t st);

int embed_residual_add_bf16(
    uint16_t* dst, const uint16_t* src, size_t n, embed_stream_t st);

#ifdef __cplusplus
}
#endif
