#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* d1_stream_t;

// Strict RTX PRO 2000 Blackwell (SM 12.0, UUID GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00) init.
// Refuses to bind any other device (never touches GB300).
int d1_cuda_init_rtx2000(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes);
int d1_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes);
int d1_cuda_malloc(void** ptr, size_t bytes);
int d1_cuda_free(void* ptr);
int d1_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, d1_stream_t stream);
int d1_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, d1_stream_t stream);
int d1_cuda_stream_create(d1_stream_t* out_stream);
int d1_cuda_stream_destroy(d1_stream_t stream);
int d1_cuda_stream_sync(d1_stream_t stream);
const char* d1_cuda_last_error_str(void);

// Row-major BF16 GEMM: C[M, N] = A[M, K] @ B[N, K]^T + beta * C[M, N] (FP32 accumulate -> BF16)
int d1_cublaslt_bf16_gemm(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float beta,
    d1_stream_t stream);

// Row-major BF16 -> FP32 GEMM (leaves-only LM head): C[M, N] = A[M, K] @ B[N, K]^T
int d1_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    d1_stream_t stream);

int d1_embed_gather_bf16(
    const uint16_t* embed_table,
    const int32_t* token_ids,
    uint16_t* out_bf16,
    int t,
    int d,
    d1_stream_t stream);

int d1_rmsnorm_bf16(
    const uint16_t* x_bf16,
    const uint16_t* weight_bf16,
    uint16_t* out_bf16,
    int t,
    int d,
    float eps,
    d1_stream_t stream);

int d1_gather_rmsnorm_bf16(
    const uint16_t* x_bf16,
    const int32_t* leaf_indices,
    const uint16_t* weight_bf16,
    uint16_t* out_bf16,
    int n_leaves,
    int d,
    float eps,
    d1_stream_t stream);

// Tree-aware depthwise causal ShortConv (L=3):
// bcu is [T, 3*D] with [b, c, u] contiguous per token; conv_w is [D, 3].
// prev1[t], prev2[t] give causal predecessor token indices (-1 for zero pad).
int d1_shortconv_tree_bf16(
    const uint16_t* bcu_bf16,
    const uint16_t* conv_w_bf16,
    uint16_t* out_bf16,
    const int32_t* prev1,
    const int32_t* prev2,
    int t,
    int d,
    d1_stream_t stream);

// Fused per-head Q/K RMSNorm + half-split FP32 RoPE (head_dim = 64, 32 Q heads, 8 KV heads)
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
    d1_stream_t stream);

// Tree-aware Flash GQA Attention (head_dim = 64, FP32 online softmax, O(T) VRAM)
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
    d1_stream_t stream);

// Fused SwiGLU from concatenated [T, 2*I] (gate = [0..I], up = [I..2*I]) -> out [T, I]
int d1_swiglu_split_bf16(
    const uint16_t* gate_up_bf16,
    uint16_t* out_bf16,
    int t,
    int inter_size,
    d1_stream_t stream);

// Fused per-head Q/K RMSNorm + half-split FP32 RoPE in-place on packed QKV [T, (Hq + 2*Hkv)*64]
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
    d1_stream_t stream);

// Tree-aware Flash GQA Attention reading directly from packed QKV [T, (Hq + 2*Hkv)*64]
int d1_tree_gqa_attn_qkv_bf16(
    const uint16_t* qkv_bf16,
    uint16_t* out_bf16,
    const int32_t* branch_start,
    int trunk_len,
    int t,
    int num_q_heads,
    int num_kv_heads,
    float scale,
    d1_stream_t stream);

// Exact readout-tokens-only LM head: computes FP32 dot products only for `n_toks` target token IDs
// instead of all 128,000 vocabulary rows (~13,000x less HBM bandwidth!).
int d1_readout_logits_f32(
    const uint16_t* leaves_norm_bf16,
    const uint16_t* embed_table_bf16,
    const int32_t* target_tok_ids,
    float* out_logits_f32,
    int n_leaves,
    int n_toks,
    int d,
    d1_stream_t stream);

#ifdef __cplusplus
}
#endif
