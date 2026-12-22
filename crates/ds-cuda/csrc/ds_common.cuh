#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr int DS_MAX_DEVS = 8;

static inline int ds_cur_dev() {
    int d = 0;
    cudaGetDevice(&d);
    return (d >= 0 && d < DS_MAX_DEVS) ? d : 0;
}

// Fast UE8M0 (float8_e8m0fnu) -> float via single integer shift
__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xFF) return 0.0f;
    if (b == 0) return __uint_as_float(1u << 23) * 0.5f;
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// Native Blackwell SM103 hardware FP8x2 E4M3 -> float2 (single cvt.rn.f16x2.e4m3x2 instruction!)
__device__ __forceinline__ float2 fp8x2_e4m3_to_float2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h2));
}

// Native Blackwell SM103 hardware FP4x2 E2M1 -> float2 (single cvt.rn.f16x2.e2m1x2 instruction!)
// Low nibble -> .x (even k), high nibble -> .y (odd k), matching PyTorch float4_e2m1fn_x2.
__device__ __forceinline__ float2 fp4x2_e2m1_to_float2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 v = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

static constexpr uint32_t DS_INVALID_TOKEN_ID = 0xFFFFFFFFu;

__device__ __forceinline__ bool ds_argmax_better(
    float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) {
    if (cand_i == DS_INVALID_TOKEN_ID || !isfinite(cand_v)) return false;
    if (cur_i == DS_INVALID_TOKEN_ID) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
}

__device__ __forceinline__ float2 nr_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 nr_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t nr_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ void emit_mxfp8_quad_8(
    const __nv_bfloat162* ob2,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    int tok,
    int tid) {
    float2 qf[4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qf[j] = __bfloat1622float2(ob2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(qf[j].x), fabsf(qf[j].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, 1e-4f);
    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
    int ue8m0_i = exp_unbiased + 127;
    if (ue8m0_i < 1) ue8m0_i = 1;
    if (ue8m0_i > 254) ue8m0_i = 254;
    uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

    uint2 packed;
    uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float vx = qf[j].x * inv_scale;
        float vy = qf[j].y * inv_scale;
        uint16_t h;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(vy), "f"(vx));
        ph[j] = h;
    }
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(tok) * 5120)[tid] = packed;
    if ((tid & 3) == 0) {
        out_sf[nr_swizzle_sf_idx(tok, tid >> 2, 160)] = ue8m0;
    }
}
