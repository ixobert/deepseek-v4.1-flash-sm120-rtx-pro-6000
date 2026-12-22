// =============================================================================
// Direct 4-GPU PCIe Gen5 P2P AllReduce for NVIDIA RTX PRO 6000 Blackwell (SM120)
//
// Zero NCCL, 100% CUDA-Graph capturable, 100% deterministic rank-ordered FP32 sum
// (rank 0 + rank 1 + rank 2 + rank 3 -> exact bit-identical outputs on all 4 GPUs!).
//
// SM120 PCIe Gen5 Optimizations:
// - Ring-rotated 1-to-1 bijection (`dst = (rank + step) % ws`) with `step` as the
//   OUTER loop: eliminates 3-to-1 PCIe switch ingress congestion AND preserves full
//   contiguous 128B/256B PCIe write-combining (WC) posted write bursts!
// - Local GDDR7 `ld.acquire.sys` polling (zero non-posted PCIe reads during spin).
// - 2-bank ping-pong (`bank = epoch & 1`) with device-side monotonic epoch: provably
//   race-free across back-to-back CUDA Graph replays.
// - Adaptive One-Shot (decode) + Two-Shot Reduce-Scatter/All-Gather (BF16 & F32)
//   with 8 MiB per-peer slots (64 MiB/GPU -> 4x fewer prefill chunks, 2x less traffic!).
// =============================================================================

#include "ds_common.cuh"
#include "ds_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static constexpr int P2P_MAX_RANKS = 4;
static constexpr int P2P_BANKS = 2;
static constexpr int P2P_MAX_PHASES = 8;
static constexpr int P2P_MAX_CTAS = 48;
static constexpr int P2P_SYNC_CTAS = 16;
// 336 MiB per GPU (2 banks x 4 peers x 42 MiB):
// supports up to 84 MiB (88.08 MB) per Two-Shot chunk -> single chunk for k=4096 exact FP32 FFN (83.9 MB),
// and 2 equal chunks (instead of 3) for k=8192 exact FP32 FFN (167.8 MB)!
static constexpr size_t P2P_SLOT_BYTES = 42ULL * 1024ULL * 1024ULL;
// Empirically tuned (synced 4-GPU CUDA-Graph microbench on 4x RTX PRO 6000 PCIe Gen5 NODE):
// - B=1 (10 KiB): One-Shot wins (8.3 us bf16 / 11.6 us inplace moe_partials, 1 barrier).
// - B=2 (20 KiB): Two-Shot beats One-Shot (14.7/19.6 us vs 17.7/21.5 us inplace bf16/moe_partials).
// - B=5/6 (50-60 KiB): Two-Shot wins by 2.5x-3.0x (17.0/20.4 us bf16, 22.3/24.1 us moe_partials
//   vs 43.1/60.3 us bf16, 55.1/63.5 us moe_partials) because One-Shot triggers PCIe root-complex incast.
static size_t g_p2p_oneshot_max_bytes = 12ULL * 1024ULL;
static size_t g_p2p_sync_step_min_bytes = 96ULL * 1024ULL;

struct P2pPeerTable {
    void*     recv_buf[P2P_MAX_RANKS];   // recv_buf[dst] on GPU dst: [2 banks][4 senders][P2P_SLOT_BYTES]
    uint32_t* arrived[P2P_MAX_RANKS];    // arrived[dst] on GPU dst: [P2P_MAX_PHASES][2 banks][4 senders]
    uint32_t* local_done;                // [P2P_MAX_PHASES] per-GPU CTA arrival counters
    uint32_t* local_epoch;               // [1] per-GPU monotonic epoch counter (device-side, CG-safe!)
    int       rank;
    int       world_size;
};

struct P2pContext {
    int       world_size = 0;
    int       device_ids[P2P_MAX_RANKS] = {-1, -1, -1, -1};
    void*     recv_buf[P2P_MAX_RANKS] = {};
    uint32_t* arrived[P2P_MAX_RANKS] = {};
    uint32_t* local_done[P2P_MAX_RANKS] = {};
    uint32_t* local_epoch[P2P_MAX_RANKS] = {};
    bool      initialized = false;
};

static P2pContext g_p2p;

__device__ __forceinline__ uint32_t p2p_atom_sys_add(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.sys.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void p2p_st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t p2p_ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 p2p_ld128_nc(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 p2p_ld128_cs(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float4 p2p_ld128_f4_cs(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void p2p_st128_cs(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void p2p_st128_wt(uint4* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <bool BACKOFF = false>
__device__ __forceinline__ void p2p_barrier_phase(
    P2pPeerTable& pt,
    int phase,
    int bank,
    uint32_t epoch,
    int n_ctas,
    bool bump_epoch) {
    const int rank = pt.rank;
    const int ws = pt.world_size;
    uint32_t* const* flags = pt.arrived;
    const int phase_off = (phase * P2P_BANKS + bank) * P2P_MAX_RANKS;
    // Every thread in every CTA orders its posted remote PCIe writes (`st.global.wt`) to
    // system scope via `fence.acq_rel.sys` before thread 0 signals CTA arrival on
    // `pt.local_done[phase]` (`atom.global.acq_rel.sys`), and the last CTA publishes to peers via
    // `st.release.sys` (which already carries release-sys semantics without a redundant 2nd fence).
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t old = (n_ctas == 1) ? 0u : p2p_atom_sys_add(&pt.local_done[phase], 1u);
        if (old == static_cast<uint32_t>(n_ctas - 1)) {
            if (n_ctas > 1) pt.local_done[phase] = 0u;
            if (bump_epoch) pt.local_epoch[0] = epoch;
            const int flag_base = phase_off + rank;
#pragma unroll
            for (int step = 1; step < P2P_MAX_RANKS; ++step) {
                if (step < ws) {
                    int p = (rank + step) % ws;
                    p2p_st_release_sys(&flags[p][flag_base], epoch);
                }
            }
            p2p_st_release_sys(&flags[rank][flag_base], epoch);
        }
        const uint32_t* my_flags = &flags[rank][phase_off];
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                while (static_cast<int32_t>(p2p_ld_acquire_sys(&my_flags[p]) - epoch) < 0) {
                    if constexpr (BACKOFF) {
                        __nanosleep(64);
                    }
                }
            }
        }
    }
    __syncthreads();
}

// =============================================================================
// 1. Ring-Bijection One-Shot Push AllReduce (BF16 in/out, optional +residual)
// =============================================================================
__global__ void __launch_bounds__(256, 2) p2p_allreduce_oneshot_bf16_kernel(
    const uint16_t* __restrict__ in_bf16,
    const uint16_t* __restrict__ add_residual_bf16,
    uint16_t* __restrict__ out_bf16,
    P2pPeerTable pt,
    int n_elems) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n8 = n_elems >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(in_bf16);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Ring-bijection outer loop: contiguous WC bursts to one peer at a time, zero ingress clash!
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
        for (int i = bid * 256 + tid; i < n8; i += stride) {
            p2p_st128_wt(dst4 + i, p2p_ld128_nc(src4 + i));
        }
    }
    const int tail_start = n8 << 3;
    if (bid == 0 && tail_start + tid < n_elems) {
        uint16_t v = in_bf16[tail_start + tid];
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            const int p = (rank + step) % ws;
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(
                static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
            dst16[tail_start + tid] = v;
        }
    }

    p2p_barrier_phase(pt, 0, bank, epoch, n_ctas, true);

    // Deterministic fixed rank-order 0+1+2+3 FP32 sum in local GDDR7!
    const uint4* local_in4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p == rank) {
            local_in4[p] = src4;
        } else if (p < ws) {
            local_in4[p] = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_in4[p] = nullptr;
        }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(out_bf16);
    const uint4* res4 = add_residual_bf16 ? reinterpret_cast<const uint4*>(add_residual_bf16) : nullptr;
    for (int i = bid * 256 + tid; i < n8; i += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                uint4 v = p2p_ld128_cs(local_in4[p] + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    acc[2 * j]     += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }
        if (res4 != nullptr) {
            uint4 rv = res4[i];
            const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(rb2[j]);
                acc[2 * j]     += f.x;
                acc[2 * j + 1] += f.y;
            }
        }
        uint4 out_v;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        dst4[i] = out_v;
    }

    if (bid == 0 && tail_start + tid < n_elems) {
        int idx = tail_start + tid;
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) acc += bf16_to_f32(__ldcs(reinterpret_cast<const uint16_t*>(local_in4[p]) + idx));
        }
        if (add_residual_bf16 != nullptr) acc += bf16_to_f32(add_residual_bf16[idx]);
        out_bf16[idx] = f32_to_bf16(acc);
    }
}

// =============================================================================
// 2. Ring-Bijection Two-Shot Push AllReduce (BF16 in/out, 1.5x traffic!)
//    When SYNC_STEPS=true (>96 KB), inserts a 1-to-1 bijection barrier after each
//    ring step so Threadripper PRO PCIe Gen5 root complex runs at 44+ GB/s/GPU
//    (eliminates 3-to-1 incast collapse from 4.8 GB/s -> 44.3 GB/s = 9.3x!).
// =============================================================================
template <bool SYNC_STEPS>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_twoshot_bf16_kernel(
    const uint16_t* __restrict__ in_bf16,
    const uint16_t* __restrict__ add_residual_bf16,
    uint16_t* __restrict__ out_bf16,
    P2pPeerTable pt,
    int n_elems) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n8 = n_elems >> 3;
    const int slice8 = (n8 + ws - 1) / ws;
    const uint4* src4 = reinterpret_cast<const uint4*>(in_bf16);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Phase 1a (Reduce-Scatter): ring-bijection push of slice `dst` to peer `dst`
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int dst = (rank + step) % ws;
        const int start8 = dst * slice8;
        const int end8 = min(n8, start8 + slice8);
        const int len8 = max(0, end8 - start8);
        uint4* dst_ptr = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[dst]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            uint4 v = SYNC_STEPS ? p2p_ld128_cs(src4 + start8 + i) : p2p_ld128_nc(src4 + start8 + i);
            p2p_st128_wt(dst_ptr + i, v);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase<true>(pt, step - 1, bank, epoch, n_ctas, false);
        }
    }

    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase<false>(pt, 0, bank, epoch, n_ctas, false);
    }

    // Phase 1b: Reduce our owned slice `rank` in strict order 0+1+2+3 into local out_bf16!
    const size_t gather_off = P2P_SLOT_BYTES >> 1;
    const int my_start8 = rank * slice8;
    const int my_end8 = min(n8, my_start8 + slice8);
    const int my_len8 = max(0, my_end8 - my_start8);

    const uint4* local_slice4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p == rank) {
            local_slice4[p] = src4 + my_start8;
        } else if (p < ws) {
            local_slice4[p] = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_slice4[p] = nullptr;
        }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(out_bf16);
    const uint4* res4 = add_residual_bf16 ? reinterpret_cast<const uint4*>(add_residual_bf16) : nullptr;
    for (int i = bid * 256 + tid; i < my_len8; i += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                uint4 v = p2p_ld128_cs(local_slice4[p] + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    acc[2 * j]     += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }
        if (res4 != nullptr) {
            uint4 rv = res4[my_start8 + i];
            const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(rb2[j]);
                acc[2 * j]     += f.x;
                acc[2 * j + 1] += f.y;
            }
        }
        uint4 out_v;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        dst4[my_start8 + i] = out_v;
    }

    // Phase 2a (All-Gather): ring-bijection push of reduced owned slice (stays L2 hot in dst4!)
    if constexpr (SYNC_STEPS) {
        __syncthreads();
    }
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* peer_g = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < my_len8; i += stride) {
            p2p_st128_wt(peer_g + i, dst4[my_start8 + i]);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase<true>(pt, 3 + (step - 1), bank, epoch, n_ctas, step == ws - 1);
        }
    }

    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase<false>(pt, 1, bank, epoch, n_ctas, true);
    }

    // Phase 2b: Copy peers' reduced slices from LOCAL GDDR7 recv_buf into out_bf16
    // For SYNC_STEPS (prefill), use 4x ILP + streaming ld.cs/st.cs to saturate GDDR7 without evicting compute L2!
#pragma unroll
    for (int src = 0; src < P2P_MAX_RANKS; ++src) {
        if (src >= ws || src == rank) continue;
        const int start8 = src * slice8;
        const int end8 = min(n8, start8 + slice8);
        const int len8 = max(0, end8 - start8);
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES + gather_off);
        if constexpr (SYNC_STEPS) {
            int i = bid * 256 + tid;
            const int stride4 = stride << 2;
            const int lim4 = len8 - stride * 3;
            for (; i < lim4; i += stride4) {
                uint4 v0 = p2p_ld128_cs(src_ptr + i);
                uint4 v1 = p2p_ld128_cs(src_ptr + i + stride);
                uint4 v2 = p2p_ld128_cs(src_ptr + i + stride * 2);
                uint4 v3 = p2p_ld128_cs(src_ptr + i + stride * 3);
                p2p_st128_cs(dst4 + start8 + i, v0);
                p2p_st128_cs(dst4 + start8 + i + stride, v1);
                p2p_st128_cs(dst4 + start8 + i + stride * 2, v2);
                p2p_st128_cs(dst4 + start8 + i + stride * 3, v3);
            }
            for (; i < len8; i += stride) {
                p2p_st128_cs(dst4 + start8 + i, p2p_ld128_cs(src_ptr + i));
            }
        } else {
            for (int i = bid * 256 + tid; i < len8; i += stride) {
                dst4[start8 + i] = p2p_ld128_cs(src_ptr + i);
            }
        }
    }
}

// =============================================================================
// 3. Ring-Bijection One-Shot Push AllReduce (F32 in/out)
// =============================================================================
__global__ void __launch_bounds__(256, 2) p2p_allreduce_oneshot_f32_kernel(
    const float* __restrict__ in_f32,
    float* __restrict__ out_f32,
    P2pPeerTable pt,
    int n_elems) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n4 = n_elems >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(in_f32);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
        for (int i = bid * 256 + tid; i < n4; i += stride) {
            p2p_st128_wt(dst4 + i, p2p_ld128_nc(src4 + i));
        }
    }
    const int tail_start = n4 << 2;
    if (bid == 0 && tail_start + tid < n_elems) {
        float v = in_f32[tail_start + tid];
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            const int p = (rank + step) % ws;
            reinterpret_cast<float*>(
                static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes
            )[tail_start + tid] = v;
        }
    }

    p2p_barrier_phase(pt, 0, bank, epoch, n_ctas, true);

    const float4* local_in4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p == rank) {
            local_in4[p] = reinterpret_cast<const float4*>(in_f32);
        } else if (p < ws) {
            local_in4[p] = reinterpret_cast<const float4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_in4[p] = nullptr;
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    for (int i = bid * 256 + tid; i < n4; i += stride) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                float4 v = p2p_ld128_f4_cs(local_in4[p] + i);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
        }
        dst4[i] = acc;
    }
    if (bid == 0 && tail_start + tid < n_elems) {
        int idx = tail_start + tid;
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) acc += __ldcs(reinterpret_cast<const float*>(local_in4[p]) + idx);
        }
        out_f32[idx] = acc;
    }
}

// =============================================================================
// 4. Ring-Bijection Two-Shot Push AllReduce (F32 in/out — prefill & DSpark!)
// =============================================================================
template <bool SYNC_STEPS>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_twoshot_f32_kernel(
    const float* __restrict__ in_f32,
    float* __restrict__ out_f32,
    P2pPeerTable pt,
    int n_elems) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n4 = n_elems >> 2;
    const int slice4 = (n4 + ws - 1) / ws;
    const uint4* src4 = reinterpret_cast<const uint4*>(in_f32);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Phase 1a: Ring-bijection reduce-scatter push
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int dst = (rank + step) % ws;
        const int start4 = dst * slice4;
        const int end4 = min(n4, start4 + slice4);
        const int len4 = max(0, end4 - start4);
        uint4* dst_ptr = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[dst]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len4; i += stride) {
            uint4 v = SYNC_STEPS ? p2p_ld128_cs(src4 + start4 + i) : p2p_ld128_nc(src4 + start4 + i);
            p2p_st128_wt(dst_ptr + i, v);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase<true>(pt, step - 1, bank, epoch, n_ctas, false);
        }
    }

    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase<false>(pt, 0, bank, epoch, n_ctas, false);
    }

    // Phase 1b: Reduce owned slice `rank` in strict order 0+1+2+3 (2x ILP + streaming ld.cs for SYNC_STEPS!)
    const size_t gather_off = P2P_SLOT_BYTES >> 1;
    const int my_start4 = rank * slice4;
    const int my_end4 = min(n4, my_start4 + slice4);
    const int my_len4 = max(0, my_end4 - my_start4);

    const float4* local_slice4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p == rank) {
            local_slice4[p] = reinterpret_cast<const float4*>(in_f32) + my_start4;
        } else if (p < ws) {
            local_slice4[p] = reinterpret_cast<const float4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_slice4[p] = nullptr;
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    if constexpr (SYNC_STEPS) {
        int i = bid * 256 + tid;
        const int stride2 = stride << 1;
        const int lim2 = my_len4 - stride;
        for (; i < lim2; i += stride2) {
            float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int p = 0; p < P2P_MAX_RANKS; ++p) {
                if (p < ws) {
                    float4 v0 = p2p_ld128_f4_cs(local_slice4[p] + i);
                    float4 v1 = p2p_ld128_f4_cs(local_slice4[p] + i + stride);
                    acc0.x += v0.x; acc0.y += v0.y; acc0.z += v0.z; acc0.w += v0.w;
                    acc1.x += v1.x; acc1.y += v1.y; acc1.z += v1.z; acc1.w += v1.w;
                }
            }
            dst4[my_start4 + i] = acc0;
            dst4[my_start4 + i + stride] = acc1;
        }
        for (; i < my_len4; i += stride) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int p = 0; p < P2P_MAX_RANKS; ++p) {
                if (p < ws) {
                    float4 v = p2p_ld128_f4_cs(local_slice4[p] + i);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
            }
            dst4[my_start4 + i] = acc;
        }
    } else {
        for (int i = bid * 256 + tid; i < my_len4; i += stride) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int p = 0; p < P2P_MAX_RANKS; ++p) {
                if (p < ws) {
                    float4 v = p2p_ld128_f4_cs(local_slice4[p] + i);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
            }
            dst4[my_start4 + i] = acc;
        }
    }

    // Phase 2a: Ring-bijection All-Gather push
    if constexpr (SYNC_STEPS) {
        __syncthreads();
    }
    const uint4* out_u4 = reinterpret_cast<const uint4*>(out_f32);
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* peer_g = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < my_len4; i += stride) {
            p2p_st128_wt(peer_g + i, out_u4[my_start4 + i]);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase<true>(pt, 3 + (step - 1), bank, epoch, n_ctas, step == ws - 1);
        }
    }

    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase<false>(pt, 1, bank, epoch, n_ctas, true);
    }

    // Phase 2b: Local copy from recv_buf into out_f32 (4x ILP + streaming ld.cs/st.cs for SYNC_STEPS!)
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_f32);
#pragma unroll
    for (int src = 0; src < P2P_MAX_RANKS; ++src) {
        if (src >= ws || src == rank) continue;
        const int start4 = src * slice4;
        const int end4 = min(n4, start4 + slice4);
        const int len4 = max(0, end4 - start4);
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES + gather_off);
        if constexpr (SYNC_STEPS) {
            int i = bid * 256 + tid;
            const int stride4 = stride << 2;
            const int lim4 = len4 - stride * 3;
            for (; i < lim4; i += stride4) {
                uint4 v0 = p2p_ld128_cs(src_ptr + i);
                uint4 v1 = p2p_ld128_cs(src_ptr + i + stride);
                uint4 v2 = p2p_ld128_cs(src_ptr + i + stride * 2);
                uint4 v3 = p2p_ld128_cs(src_ptr + i + stride * 3);
                p2p_st128_cs(dst_u4 + start4 + i, v0);
                p2p_st128_cs(dst_u4 + start4 + i + stride, v1);
                p2p_st128_cs(dst_u4 + start4 + i + stride * 2, v2);
                p2p_st128_cs(dst_u4 + start4 + i + stride * 3, v3);
            }
            for (; i < len4; i += stride) {
                p2p_st128_cs(dst_u4 + start4 + i, p2p_ld128_cs(src_ptr + i));
            }
        } else {
            for (int i = bid * 256 + tid; i < len4; i += stride) {
                dst_u4[start4 + i] = p2p_ld128_cs(src_ptr + i);
            }
        }
    }
}

// =============================================================================
// 4b. Ring-Bijection Two-Shot F32 AllReduce via BF16 Wire Compression!
//     Halves PCIe Gen5 traffic for prefill FFN AllReduce (84 MB -> 42 MB = 1 chunk)
//     while keeping strict deterministic 0+1+2+3 FP32 reduction & FP32 in/out!
// =============================================================================
template <bool SYNC_STEPS>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_twoshot_f32_via_bf16_kernel(
    const float* __restrict__ in_f32,
    float* __restrict__ out_f32,
    P2pPeerTable pt,
    int n_elems) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n8 = n_elems >> 3;
    const int slice8 = (n8 + ws - 1) / ws;
    const float4* src4 = reinterpret_cast<const float4*>(in_f32);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Phase 1a: Pack local FP32 -> BF16 (8 elems -> 1 uint4) and push via 1-to-1 ring bijection
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int dst = (rank + step) % ws;
        const int start8 = dst * slice8;
        const int end8 = min(n8, start8 + slice8);
        const int len8 = max(0, end8 - start8);
        uint4* dst_ptr = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[dst]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            int idx4 = (start8 + i) << 1;
            float4 lo = src4[idx4];
            float4 hi = src4[idx4 + 1];
            uint4 packed;
            __nv_bfloat162* pb2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            pb2[0] = __floats2bfloat162_rn(lo.x, lo.y);
            pb2[1] = __floats2bfloat162_rn(lo.z, lo.w);
            pb2[2] = __floats2bfloat162_rn(hi.x, hi.y);
            pb2[3] = __floats2bfloat162_rn(hi.z, hi.w);
            p2p_st128_wt(dst_ptr + i, packed);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase(pt, step - 1, bank, epoch, n_ctas, false);
        }
    }
    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase(pt, 0, bank, epoch, n_ctas, false);
    }

    // Phase 1b: Reduce owned slice `rank` in strict 0+1+2+3 FP32 order, write out_f32 + packed BF16
    const size_t gather_off = P2P_SLOT_BYTES >> 1;
    const int my_start8 = rank * slice8;
    const int my_end8 = min(n8, my_start8 + slice8);
    const int my_len8 = max(0, my_end8 - my_start8);

    const uint4* peer_bf16[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p != rank && p < ws) {
            peer_bf16[p] = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            peer_bf16[p] = nullptr;
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    uint4* self_g4 = reinterpret_cast<uint4*>(
        static_cast<uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
        + static_cast<size_t>(rank) * P2P_SLOT_BYTES + gather_off);
    for (int i = bid * 256 + tid; i < my_len8; i += stride) {
        int idx4 = (my_start8 + i) << 1;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p >= ws) break;
            if (p == rank) {
                float4 lo = src4[idx4];
                float4 hi = src4[idx4 + 1];
                // Round own local slice identically via BF16 so all 4 GPUs sum identical values!
                __nv_bfloat162 b0 = __floats2bfloat162_rn(lo.x, lo.y);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(lo.z, lo.w);
                __nv_bfloat162 b2 = __floats2bfloat162_rn(hi.x, hi.y);
                __nv_bfloat162 b3 = __floats2bfloat162_rn(hi.z, hi.w);
                float2 f0 = __bfloat1622float2(b0);
                float2 f1 = __bfloat1622float2(b1);
                float2 f2 = __bfloat1622float2(b2);
                float2 f3 = __bfloat1622float2(b3);
                acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
                acc[4] += f2.x; acc[5] += f2.y; acc[6] += f3.x; acc[7] += f3.y;
            } else {
                uint4 v = p2p_ld128_cs(peer_bf16[p] + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    acc[2 * j]     += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }
        uint4 packed;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        self_g4[i] = packed;
        // Write exact unpacked reduced BF16->FP32 to local out_f32 so all 4 GPUs are 100% bit-identical!
        float2 f0 = __bfloat1622float2(ob2[0]);
        float2 f1 = __bfloat1622float2(ob2[1]);
        float2 f2 = __bfloat1622float2(ob2[2]);
        float2 f3 = __bfloat1622float2(ob2[3]);
        dst4[idx4]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst4[idx4 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }

    // Phase 2a: Ring-bijection All-Gather push of reduced BF16 slice
    if constexpr (SYNC_STEPS) {
        __syncthreads();
    }
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* peer_g = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < my_len8; i += stride) {
            p2p_st128_wt(peer_g + i, self_g4[i]);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase(pt, 3 + (step - 1), bank, epoch, n_ctas, step == ws - 1);
        }
    }
    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase(pt, 1, bank, epoch, n_ctas, true);
    }

    // Phase 2b: Unpack peers' reduced BF16 slices from local GDDR7 into out_f32
#pragma unroll
    for (int src = 0; src < P2P_MAX_RANKS; ++src) {
        if (src >= ws || src == rank) continue;
        const int start8 = src * slice8;
        const int end8 = min(n8, start8 + slice8);
        const int len8 = max(0, end8 - start8);
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            uint4 v = p2p_ld128_cs(src_ptr + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            int idx4 = (start8 + i) << 1;
            dst4[idx4]     = make_float4(f0.x, f0.y, f1.x, f1.y);
            dst4[idx4 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
}

// =============================================================================
// 5. Fused Zero-Atomic EP MoE Partials + P2P AllReduce (BF16 in/out for Backbone)
//    Reads ONLY EP-owned slots `(moe_indices[row, sk] % ws) == rank` in fixed
//    ascending `sk = 0..topk-1` order, fuses `shared_bf16 + sum(owned partials)`,
//    and AllReduces across all 4 GPUs in 1 launch (eliminates 40 memsets + 40
//    add launches + all atomicAdd non-determinism!).
// =============================================================================
__device__ __forceinline__ uint4 p2p_combine_shared_and_owned_partials_bf16(
    const uint4* __restrict__ shared4,
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    int elem8_idx,
    int hidden_dim8,
    int topk,
    int rank,
    int ws) {
    const int row = elem8_idx / hidden_dim8;
    const int col8 = elem8_idx - row * hidden_dim8;
    uint4 sv = p2p_ld128_nc(shared4 + elem8_idx);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float acc[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(sb2[j]);
        acc[2 * j]     = f.x;
        acc[2 * j + 1] = f.y;
    }
    const int hidden_dim = hidden_dim8 << 3;
    const int col = col8 << 3;
    const int idx_base = row * topk;
    for (int sk = 0; sk < topk; ++sk) {
        int raw_e = __ldg(moe_indices + idx_base + sk);
        if (raw_e >= 0 && (raw_e % ws) == rank) {
            const float* pbase = moe_partials_f32 + static_cast<size_t>(idx_base + sk) * hidden_dim + col;
            float4 p0 = __ldg(reinterpret_cast<const float4*>(pbase));
            float4 p1 = __ldg(reinterpret_cast<const float4*>(pbase + 4));
            acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
            acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
        }
    }
    uint4 out_v;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    }
    return out_v;
}

__global__ void __launch_bounds__(256, 2) p2p_allreduce_oneshot_bf16_moe_partials_kernel(
    const uint16_t* __restrict__ shared_bf16,
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    uint16_t* __restrict__ out_bf16,
    P2pPeerTable pt,
    int n_elems,
    int hidden_dim,
    int topk) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n8 = n_elems >> 3;
    const int hidden_dim8 = hidden_dim >> 3;
    const uint4* shared4 = reinterpret_cast<const uint4*>(shared_bf16);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;
    uint4* self_stage4 = reinterpret_cast<uint4*>(
        static_cast<uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes + sender_off_bytes);

    // Combine local shared_w2 + owned EP partials once into L2-hot local staging slot so
    // the ring-bijection outer `step` loop below issues pure contiguous 128B/256B PCIe WC
    // bursts to one peer BAR at a time (interleaving 3 peer BARs per thread fragments WC
    // buffers and regresses latency by +1.8..+12.6 us on SM120 PCIe Gen5 NODE).
    for (int i = bid * 256 + tid; i < n8; i += stride) {
        self_stage4[i] = p2p_combine_shared_and_owned_partials_bf16(
            shared4, moe_partials_f32, moe_indices, i, hidden_dim8, topk, rank, ws);
    }
    // Ring-bijection outer loop push from L2-hot local staging slot to peers!
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
        for (int i = bid * 256 + tid; i < n8; i += stride) {
            p2p_st128_wt(dst4 + i, self_stage4[i]);
        }
    }

    p2p_barrier_phase(pt, 0, bank, epoch, n_ctas, true);

    const uint4* local_in4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p < ws) {
            local_in4[p] = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_in4[p] = nullptr;
        }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(out_bf16);
    for (int i = bid * 256 + tid; i < n8; i += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                uint4 v = p2p_ld128_cs(local_in4[p] + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    acc[2 * j]     += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }
        uint4 out_v;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        dst4[i] = out_v;
    }
}

template <bool SYNC_STEPS>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_twoshot_bf16_moe_partials_kernel(
    const uint16_t* __restrict__ shared_bf16,
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    uint16_t* __restrict__ out_bf16,
    P2pPeerTable pt,
    int n_elems,
    int hidden_dim,
    int topk) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n8 = n_elems >> 3;
    const int hidden_dim8 = hidden_dim >> 3;
    const int slice8 = (n8 + ws - 1) / ws;
    const uint4* shared4 = reinterpret_cast<const uint4*>(shared_bf16);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Phase 1a: Ring-bijection fused combine + reduce-scatter push!
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int dst = (rank + step) % ws;
        const int start8 = dst * slice8;
        const int end8 = min(n8, start8 + slice8);
        const int len8 = max(0, end8 - start8);
        uint4* dst_ptr = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[dst]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            uint4 comb = p2p_combine_shared_and_owned_partials_bf16(
                shared4, moe_partials_f32, moe_indices, start8 + i, hidden_dim8, topk, rank, ws);
            p2p_st128_wt(dst_ptr + i, comb);
        }
        if constexpr (SYNC_STEPS) {
            if (step < ws - 1) {
                p2p_barrier_phase(pt, step - 1, bank, epoch, n_ctas, false);
            }
        }
    }

    // Compute our own slice `rank` locally into self staging slot BEFORE final Phase-1 barrier!
    const int my_start8 = rank * slice8;
    const int my_end8 = min(n8, my_start8 + slice8);
    const int my_len8 = max(0, my_end8 - my_start8);
    uint4* self_slice4 = reinterpret_cast<uint4*>(
        static_cast<uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
        + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
    for (int i = bid * 256 + tid; i < my_len8; i += stride) {
        self_slice4[i] = p2p_combine_shared_and_owned_partials_bf16(
            shared4, moe_partials_f32, moe_indices, my_start8 + i, hidden_dim8, topk, rank, ws);
    }

    p2p_barrier_phase(pt, SYNC_STEPS ? (ws - 2) : 0, bank, epoch, n_ctas, false);

    // Phase 1b: Reduce owned slice `rank` in strict order 0+1+2+3
    const size_t gather_off = P2P_SLOT_BYTES >> 1;
    const uint4* local_slice4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p < ws) {
            local_slice4[p] = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_slice4[p] = nullptr;
        }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(out_bf16);
    for (int i = bid * 256 + tid; i < my_len8; i += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                uint4 v = p2p_ld128_cs(local_slice4[p] + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    acc[2 * j]     += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }
        uint4 out_v;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        dst4[my_start8 + i] = out_v;
    }

    // Phase 2a: Ring-bijection All-Gather push
    if constexpr (SYNC_STEPS) {
        __syncthreads();
    }
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* peer_g = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < my_len8; i += stride) {
            p2p_st128_wt(peer_g + i, dst4[my_start8 + i]);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase(pt, 3 + (step - 1), bank, epoch, n_ctas, step == ws - 1);
        }
    }

    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase(pt, 1, bank, epoch, n_ctas, true);
    }

    // Phase 2b: Local copy from recv_buf into out_bf16
#pragma unroll
    for (int src = 0; src < P2P_MAX_RANKS; ++src) {
        if (src >= ws || src == rank) continue;
        const int start8 = src * slice8;
        const int end8 = min(n8, start8 + slice8);
        const int len8 = max(0, end8 - start8);
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            dst4[start8 + i] = p2p_ld128_cs(src_ptr + i);
        }
    }
}

// =============================================================================
// 6. Fused Zero-Atomic EP MoE Partials -> F32 Two-Shot AllReduce (DSpark B=5!)
// =============================================================================
__device__ __forceinline__ float4 p2p_sum_owned_partials_f32(
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    int elem4_idx,
    int hidden_dim4,
    int topk,
    int rank,
    int ws) {
    const int row = elem4_idx / hidden_dim4;
    const int col4 = elem4_idx - row * hidden_dim4;
    const int hidden_dim = hidden_dim4 << 2;
    const int col = col4 << 2;
    const int idx_base = row * topk;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int sk = 0; sk < topk; ++sk) {
        int raw_e = __ldg(moe_indices + idx_base + sk);
        if (raw_e >= 0 && (raw_e % ws) == rank) {
            float4 p = __ldg(reinterpret_cast<const float4*>(
                moe_partials_f32 + static_cast<size_t>(idx_base + sk) * hidden_dim + col));
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
    }
    return acc;
}

template <bool SYNC_STEPS>
__global__ void __launch_bounds__(256, 2) p2p_allreduce_twoshot_f32_moe_partials_kernel(
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ out_f32,
    P2pPeerTable pt,
    int n_elems,
    int hidden_dim,
    int topk) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n4 = n_elems >> 2;
    const int hidden_dim4 = hidden_dim >> 2;
    const int slice4 = (n4 + ws - 1) / ws;
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Phase 1a: Ring-bijection reduce-scatter push of summed local EP partials
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int dst = (rank + step) % ws;
        const int start4 = dst * slice4;
        const int end4 = min(n4, start4 + slice4);
        const int len4 = max(0, end4 - start4);
        uint4* dst_ptr = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[dst]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len4; i += stride) {
            float4 v = p2p_sum_owned_partials_f32(
                moe_partials_f32, moe_indices, start4 + i, hidden_dim4, topk, rank, ws);
            p2p_st128_wt(dst_ptr + i, *reinterpret_cast<const uint4*>(&v));
        }
        if constexpr (SYNC_STEPS) {
            if (step < ws - 1) {
                p2p_barrier_phase(pt, step - 1, bank, epoch, n_ctas, false);
            }
        }
    }

    const int my_start4 = rank * slice4;
    const int my_end4 = min(n4, my_start4 + slice4);
    const int my_len4 = max(0, my_end4 - my_start4);
    float4* self_slice4 = reinterpret_cast<float4*>(
        static_cast<uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
        + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
    for (int i = bid * 256 + tid; i < my_len4; i += stride) {
        self_slice4[i] = p2p_sum_owned_partials_f32(
            moe_partials_f32, moe_indices, my_start4 + i, hidden_dim4, topk, rank, ws);
    }

    p2p_barrier_phase(pt, SYNC_STEPS ? (ws - 2) : 0, bank, epoch, n_ctas, false);

    // Phase 1b: Reduce owned slice `rank` in strict order 0+1+2+3
    const size_t gather_off = P2P_SLOT_BYTES >> 1;
    const float4* local_slice4[P2P_MAX_RANKS];
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p < ws) {
            local_slice4[p] = reinterpret_cast<const float4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            local_slice4[p] = nullptr;
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    for (int i = bid * 256 + tid; i < my_len4; i += stride) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                float4 v = p2p_ld128_f4_cs(local_slice4[p] + i);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
        }
        dst4[my_start4 + i] = acc;
    }

    // Phase 2a: Ring-bijection All-Gather push
    if constexpr (SYNC_STEPS) {
        __syncthreads();
    }
    const uint4* out_u4 = reinterpret_cast<const uint4*>(out_f32);
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* peer_g = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < my_len4; i += stride) {
            p2p_st128_wt(peer_g + i, out_u4[my_start4 + i]);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase(pt, 3 + (step - 1), bank, epoch, n_ctas, step == ws - 1);
        }
    }

    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase(pt, 1, bank, epoch, n_ctas, true);
    }

    // Phase 2b: Local copy from recv_buf into out_f32
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_f32);
#pragma unroll
    for (int src = 0; src < P2P_MAX_RANKS; ++src) {
        if (src >= ws || src == rank) continue;
        const int start4 = src * slice4;
        const int end4 = min(n4, start4 + slice4);
        const int len4 = max(0, end4 - start4);
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < len4; i += stride) {
            dst_u4[start4 + i] = p2p_ld128_cs(src_ptr + i);
        }
    }
}

// =============================================================================
// 7. Ultra-Fast 1-CTA P2P Argmax Reduce (8 bytes/row -> ~6 us!) & Logits AllGather
// =============================================================================
struct alignas(8) P2pArgmaxPair {
    float val;
    uint32_t idx;
};

__device__ __forceinline__ bool p2p_argmax_better(float av, uint32_t ai, float bv, uint32_t bi) {
    if (ai == DS_INVALID_TOKEN_ID || !isfinite(av)) return false;
    if (bi == DS_INVALID_TOKEN_ID || !isfinite(bv)) return true;
    return (av > bv) || (av == bv && ai < bi);
}

__global__ void p2p_argmax_reduce_kernel(
    const float* __restrict__ local_val,
    const uint32_t* __restrict__ local_idx,
    uint32_t* __restrict__ out_global_idx,
    P2pPeerTable pt,
    int m) {
    const int tid = threadIdx.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;

    if (tid < m) {
        P2pArgmaxPair pair{local_val[tid], local_idx[tid]};
        uint64_t packed = *reinterpret_cast<const uint64_t*>(&pair);
        // Write locally into own recv slot
        reinterpret_cast<uint64_t*>(
            static_cast<uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes + sender_off_bytes)[tid] = packed;
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            int p = (rank + step) % ws;
            uint64_t* dst = reinterpret_cast<uint64_t*>(
                static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
            asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(dst + tid), "l"(packed) : "memory");
        }
    }
    p2p_barrier_phase(pt, 0, bank, epoch, 1, true);

    if (tid < m) {
        float best_v = -INFINITY;
        uint32_t best_i = DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                const uint64_t* src64 = reinterpret_cast<const uint64_t*>(
                    static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                    + static_cast<size_t>(p) * P2P_SLOT_BYTES);
                uint64_t raw_cand;
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(raw_cand) : "l"(src64 + tid) : "memory");
                P2pArgmaxPair cand = *reinterpret_cast<const P2pArgmaxPair*>(&raw_cand);
                if (p2p_argmax_better(cand.val, cand.idx, best_v, best_i)) {
                    best_v = cand.val;
                    best_i = cand.idx;
                }
            }
        }
        out_global_idx[tid] = best_i;
    }
}

__global__ void __launch_bounds__(256, 2) p2p_allgather_logits_f32_kernel(
    const float* __restrict__ local_logits,
    float* __restrict__ full_logits_out,
    P2pPeerTable pt,
    int m,
    int local_vocab) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int n4 = (m * local_vocab) >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(local_logits);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
        for (int i = bid * 256 + tid; i < n4; i += stride) {
            p2p_st128_wt(dst4 + i, p2p_ld128_nc(src4 + i));
        }
        p2p_barrier_phase(pt, step - 1, bank, epoch, n_ctas, step == ws - 1);
    }

    const int lv4 = local_vocab >> 2;
    const int fv4 = lv4 * ws;
    uint4* out4 = reinterpret_cast<uint4*>(full_logits_out);
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        if (p >= ws) break;
        const uint4* psrc = (p == rank)
            ? src4
            : reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < n4; i += stride) {
            int row = i / lv4;
            int col4 = i - row * lv4;
            out4[row * fv4 + p * lv4 + col4] = (p == rank) ? psrc[i] : p2p_ld128_cs(psrc + i);
        }
    }
}

// =============================================================================
// 8. Ring-Bijection In-Place Row-Slice P2P AllGather (int32_t, e.g., DP Indexer!)
//    Each rank r has already computed rows [r * chunk_rows .. min(total_rows, (r+1)*chunk_rows))
//    in `buf_i32[total_rows, row_elems]`; pushes via 1-to-1 ring bijection into peers' recv_buf
//    and copies peers' slices into `buf_i32` so all ranks hold bit-exact identical rows!
// =============================================================================
template <bool SYNC_STEPS>
__global__ void __launch_bounds__(256, 2) p2p_allgather_rows_i32_kernel(
    int32_t* __restrict__ buf_i32,
    P2pPeerTable pt,
    int total_rows,
    int row_elems,
    int chunk_rows) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint32_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1u;
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1u);

    const int row4 = row_elems >> 2;
    const int my_r0 = min(total_rows, rank * chunk_rows);
    const int my_r1 = min(total_rows, my_r0 + chunk_rows);
    const int my_n4 = (my_r1 - my_r0) * row4;
    uint4* buf4 = reinterpret_cast<uint4*>(buf_i32);
    const uint4* my_src4 = buf4 + static_cast<size_t>(my_r0) * row4;
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(pt.recv_buf[p]) + bank_off_bytes + sender_off_bytes);
        for (int i = bid * 256 + tid; i < my_n4; i += stride) {
            p2p_st128_wt(dst4 + i, p2p_ld128_nc(my_src4 + i));
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase(pt, step - 1, bank, epoch, n_ctas, step == ws - 1);
        }
    }
    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase(pt, 0, bank, epoch, n_ctas, true);
    }

#pragma unroll
    for (int src = 0; src < P2P_MAX_RANKS; ++src) {
        if (src >= ws || src == rank) continue;
        const int sr0 = min(total_rows, src * chunk_rows);
        const int sr1 = min(total_rows, sr0 + chunk_rows);
        const int sn4 = (sr1 - sr0) * row4;
        const uint4* psrc = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(pt.recv_buf[rank]) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES);
        uint4* pdst = buf4 + static_cast<size_t>(sr0) * row4;
        for (int i = bid * 256 + tid; i < sn4; i += stride) {
            pdst[i] = p2p_ld128_cs(psrc + i);
        }
    }
}

// Single-GPU (world_size == 1) helpers so residual add and MoE partial reduction
// work cleanly without touching P2P barriers or recv_buf staging slots.
__global__ void p2p_bf16_add_residual_ws1_kernel(
    const uint16_t* __restrict__ in_bf16,
    const uint16_t* __restrict__ add_residual_bf16,
    uint16_t* __restrict__ out_bf16,
    int n_elems) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_elems) {
        float v = bf16_to_f32(in_bf16[idx]) + bf16_to_f32(add_residual_bf16[idx]);
        out_bf16[idx] = f32_to_bf16(v);
    }
}

__global__ void p2p_combine_bf16_moe_partials_ws1_kernel(
    const uint16_t* __restrict__ shared_bf16,
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    uint16_t* __restrict__ out_bf16,
    int n8,
    int hidden_dim8,
    int topk) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n8) return;
    const uint4* shared4 = reinterpret_cast<const uint4*>(shared_bf16);
    reinterpret_cast<uint4*>(out_bf16)[i] = p2p_combine_shared_and_owned_partials_bf16(
        shared4, moe_partials_f32, moe_indices, i, hidden_dim8, topk, 0, 1);
}

__global__ void p2p_sum_f32_moe_partials_ws1_kernel(
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ out_f32,
    int n4,
    int hidden_dim4,
    int topk) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n4) return;
    reinterpret_cast<float4*>(out_f32)[i] = p2p_sum_owned_partials_f32(
        moe_partials_f32, moe_indices, i, hidden_dim4, topk, 0, 1);
}

extern "C" {

int ds_p2p_init(const int* device_ids, int world_size) {
    if (world_size <= 0 || world_size > P2P_MAX_RANKS || device_ids == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.initialized && g_p2p.world_size == world_size) {
        bool same = true;
        for (int i = 0; i < world_size; ++i) {
            if (g_p2p.device_ids[i] != device_ids[i]) same = false;
        }
        if (same) return 0;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    for (int i = 0; i < world_size; ++i) {
        cudaError_t err = cudaSetDevice(device_ids[i]);
        if (err != cudaSuccess) {
            cudaSetDevice(prev_dev);
            return static_cast<int>(err);
        }
        for (int j = 0; j < world_size; ++j) {
            if (i == j) continue;
            int can = 0;
            err = cudaDeviceCanAccessPeer(&can, device_ids[i], device_ids[j]);
            if (err != cudaSuccess || !can) {
                cudaSetDevice(prev_dev);
                return -301;
            }
            err = cudaDeviceEnablePeerAccess(device_ids[j], 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                cudaSetDevice(prev_dev);
                return static_cast<int>(err);
            }
            if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        }
    }

    // Allocate symmetric staging slabs & sync flags on each GPU (256 MiB/GPU)
    const size_t total_recv_bytes =
        static_cast<size_t>(P2P_BANKS) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t flag_bytes =
        static_cast<size_t>(P2P_MAX_PHASES) * P2P_BANKS * P2P_MAX_RANKS * sizeof(uint32_t);
    const size_t done_bytes = static_cast<size_t>(P2P_MAX_PHASES) * sizeof(uint32_t);

    for (int i = 0; i < world_size; ++i) {
        cudaSetDevice(device_ids[i]);
        g_p2p.device_ids[i] = device_ids[i];
        cudaError_t err = cudaMalloc(&g_p2p.recv_buf[i], total_recv_bytes);
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        err = cudaMalloc(&g_p2p.arrived[i], flag_bytes);
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        err = cudaMalloc(&g_p2p.local_done[i], done_bytes);
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }
        err = cudaMalloc(&g_p2p.local_epoch[i], sizeof(uint32_t));
        if (err != cudaSuccess) { cudaSetDevice(prev_dev); return static_cast<int>(err); }

        cudaMemset(g_p2p.arrived[i], 0, flag_bytes);
        cudaMemset(g_p2p.local_done[i], 0, done_bytes);
        cudaMemset(g_p2p.local_epoch[i], 0, sizeof(uint32_t));
        cudaDeviceSynchronize();
    }

    if (const char* env = getenv("DS_P2P_ONESHOT_MAX_BYTES")) {
        size_t v = static_cast<size_t>(strtoull(env, nullptr, 10));
        if (v >= 4096) g_p2p_oneshot_max_bytes = (v <= P2P_SLOT_BYTES) ? v : P2P_SLOT_BYTES;
    }
    if (const char* env = getenv("DS_P2P_SYNC_STEP_MIN_BYTES")) {
        size_t v = static_cast<size_t>(strtoull(env, nullptr, 10));
        g_p2p_sync_step_min_bytes = v;
    }

    g_p2p.world_size = world_size;
    g_p2p.initialized = true;
    cudaSetDevice(prev_dev);
    return 0;
}

int ds_p2p_allreduce_bf16(
    int rank,
    const uint16_t* in_bf16,
    const uint16_t* add_residual_bf16,
    uint16_t* out_bf16,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.world_size == 1) {
        auto st = static_cast<cudaStream_t>(stream);
        if (add_residual_bf16 != nullptr) {
            int blocks = (n_elems + 255) / 256;
            p2p_bf16_add_residual_ws1_kernel<<<blocks, 256, 0, st>>>(
                in_bf16, add_residual_bf16, out_bf16, n_elems);
            return static_cast<int>(cudaGetLastError());
        }
        if (in_bf16 != out_bf16) {
            return static_cast<int>(cudaMemcpyAsync(
                out_bf16, in_bf16, static_cast<size_t>(n_elems) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, st));
        }
        return 0;
    }

    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;

    auto st = static_cast<cudaStream_t>(stream);
    const int max_chunk_oneshot = static_cast<int>(P2P_SLOT_BYTES / sizeof(uint16_t));
    const int max_chunk_twoshot = static_cast<int>((P2P_SLOT_BYTES / 2) / sizeof(uint16_t)) * g_p2p.world_size;

    int off = 0;
    while (off < n_elems) {
        int rem = n_elems - off;
        size_t rem_bytes = static_cast<size_t>(rem) * sizeof(uint16_t);
        const uint16_t* res_ptr = add_residual_bf16 ? (add_residual_bf16 + off) : nullptr;
        if (rem_bytes <= g_p2p_oneshot_max_bytes || (rem & 7) != 0) {
            int chunk = min(rem, max_chunk_oneshot);
            int n8 = (chunk + 7) >> 3;
            int ctas = max(1, min(P2P_MAX_CTAS, (n8 + 255) / 256));
            p2p_allreduce_oneshot_bf16_kernel<<<ctas, 256, 0, st>>>(
                in_bf16 + off, res_ptr, out_bf16 + off, pt, chunk);
            off += chunk;
        } else {
            int chunk = min(rem, max_chunk_twoshot) & ~7;
            size_t chunk_bytes = static_cast<size_t>(chunk) * sizeof(uint16_t);
            int n8 = chunk >> 3;
            int slice8 = (n8 + g_p2p.world_size - 1) / g_p2p.world_size;
            if (chunk_bytes >= g_p2p_sync_step_min_bytes) {
                int ctas = max(1, min(P2P_SYNC_CTAS, (slice8 + 255) / 256));
                p2p_allreduce_twoshot_bf16_kernel<true><<<ctas, 256, 0, st>>>(
                    in_bf16 + off, res_ptr, out_bf16 + off, pt, chunk);
            } else {
                int ctas = max(1, min(P2P_MAX_CTAS, (slice8 + 255) / 256));
                p2p_allreduce_twoshot_bf16_kernel<false><<<ctas, 256, 0, st>>>(
                    in_bf16 + off, res_ptr, out_bf16 + off, pt, chunk);
            }
            off += chunk;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allreduce_f32(
    int rank,
    const float* in_f32,
    float* out_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.world_size == 1) {
        if (in_f32 != out_f32) {
            return static_cast<int>(cudaMemcpyAsync(
                out_f32, in_f32, static_cast<size_t>(n_elems) * sizeof(float),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
        }
        return 0;
    }

    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;

    auto st = static_cast<cudaStream_t>(stream);
    const int max_chunk_oneshot = static_cast<int>(P2P_SLOT_BYTES / sizeof(float));
    const int max_chunk_twoshot = static_cast<int>((P2P_SLOT_BYTES / 2) / sizeof(float)) * g_p2p.world_size;

    int off = 0;
    while (off < n_elems) {
        int rem = n_elems - off;
        size_t rem_bytes = static_cast<size_t>(rem) * sizeof(float);
        if (rem_bytes <= g_p2p_oneshot_max_bytes || (rem & 3) != 0) {
            int chunk = min(rem, max_chunk_oneshot);
            int n4 = (chunk + 3) >> 2;
            int ctas = max(1, min(P2P_MAX_CTAS, (n4 + 255) / 256));
            p2p_allreduce_oneshot_f32_kernel<<<ctas, 256, 0, st>>>(
                in_f32 + off, out_f32 + off, pt, chunk);
            off += chunk;
        } else {
            int chunk = min(rem, max_chunk_twoshot) & ~3;
            size_t chunk_bytes = static_cast<size_t>(chunk) * sizeof(float);
            int n4 = chunk >> 2;
            int slice4 = (n4 + g_p2p.world_size - 1) / g_p2p.world_size;
            if (chunk_bytes >= g_p2p_sync_step_min_bytes) {
                int ctas = max(1, min(P2P_SYNC_CTAS, (slice4 + 255) / 256));
                p2p_allreduce_twoshot_f32_kernel<true><<<ctas, 256, 0, st>>>(
                    in_f32 + off, out_f32 + off, pt, chunk);
            } else {
                int ctas = max(1, min(P2P_MAX_CTAS, (slice4 + 255) / 256));
                p2p_allreduce_twoshot_f32_kernel<false><<<ctas, 256, 0, st>>>(
                    in_f32 + off, out_f32 + off, pt, chunk);
            }
            off += chunk;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allreduce_f32_via_bf16(
    int rank,
    const float* in_f32,
    float* out_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    if ((n_elems & 7) != 0) {
        return ds_p2p_allreduce_f32(rank, in_f32, out_f32, n_elems, stream);
    }
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.world_size == 1) {
        if (in_f32 != out_f32) {
            return static_cast<int>(cudaMemcpyAsync(
                out_f32, in_f32, static_cast<size_t>(n_elems) * sizeof(float),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
        }
        return 0;
    }

    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;

    auto st = static_cast<cudaStream_t>(stream);
    const int max_chunk = static_cast<int>((P2P_SLOT_BYTES / 2) / sizeof(uint16_t)) * g_p2p.world_size;
    int off = 0;
    while (off < n_elems) {
        int chunk = min(n_elems - off, max_chunk) & ~7;
        size_t wire_bytes = static_cast<size_t>(chunk) * sizeof(uint16_t);
        int n8 = chunk >> 3;
        int slice8 = (n8 + g_p2p.world_size - 1) / g_p2p.world_size;
        if (wire_bytes >= g_p2p_sync_step_min_bytes) {
            int ctas = max(1, min(P2P_SYNC_CTAS, (slice8 + 255) / 256));
            p2p_allreduce_twoshot_f32_via_bf16_kernel<true><<<ctas, 256, 0, st>>>(
                in_f32 + off, out_f32 + off, pt, chunk);
        } else {
            int ctas = max(1, min(P2P_MAX_CTAS, (slice8 + 255) / 256));
            p2p_allreduce_twoshot_f32_via_bf16_kernel<false><<<ctas, 256, 0, st>>>(
                in_f32 + off, out_f32 + off, pt, chunk);
        }
        off += chunk;
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allreduce_bf16_moe_partials(
    int rank,
    const uint16_t* shared_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    uint16_t* out_bf16,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0 || hidden_dim <= 0) return 0;
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size || topk < 0
        || (hidden_dim & 7) != 0 || shared_bf16 == nullptr || out_bf16 == nullptr
        || (topk > 0 && (moe_partials_f32 == nullptr || moe_indices == nullptr))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t n_elems_sz = static_cast<size_t>(m) * static_cast<size_t>(hidden_dim);
    if (n_elems_sz > static_cast<size_t>(INT32_MAX)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int n_elems = static_cast<int>(n_elems_sz);
    const int n8 = n_elems >> 3;
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.world_size == 1) {
        int blocks = (n8 + 255) / 256;
        p2p_combine_bf16_moe_partials_ws1_kernel<<<blocks, 256, 0, st>>>(
            shared_bf16, moe_partials_f32, moe_indices, out_bf16, n8, hidden_dim >> 3, topk);
        return static_cast<int>(cudaGetLastError());
    }

    const size_t bytes = n_elems_sz * sizeof(uint16_t);
    if (bytes > P2P_SLOT_BYTES) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;

    if (bytes <= g_p2p_oneshot_max_bytes) {
        int ctas = max(1, min(P2P_MAX_CTAS, (n8 + 255) / 256));
        p2p_allreduce_oneshot_bf16_moe_partials_kernel<<<ctas, 256, 0, st>>>(
            shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
    } else {
        int slice8 = (n8 + g_p2p.world_size - 1) / g_p2p.world_size;
        if (static_cast<size_t>(slice8) * sizeof(uint4) > (P2P_SLOT_BYTES >> 1)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (bytes >= g_p2p_sync_step_min_bytes) {
            int ctas = max(1, min(P2P_SYNC_CTAS, (slice8 + 255) / 256));
            p2p_allreduce_twoshot_bf16_moe_partials_kernel<true><<<ctas, 256, 0, st>>>(
                shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
        } else {
            int ctas = max(1, min(P2P_MAX_CTAS, (slice8 + 255) / 256));
            p2p_allreduce_twoshot_bf16_moe_partials_kernel<false><<<ctas, 256, 0, st>>>(
                shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allreduce_f32_moe_partials(
    int rank,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    float* out_f32,
    int m,
    int hidden_dim,
    int topk,
    ds_stream_t stream) {
    if (m <= 0 || hidden_dim <= 0) return 0;
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size || topk < 0
        || (hidden_dim & 3) != 0 || out_f32 == nullptr
        || (topk > 0 && (moe_partials_f32 == nullptr || moe_indices == nullptr))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t n_elems_sz = static_cast<size_t>(m) * static_cast<size_t>(hidden_dim);
    if (n_elems_sz > static_cast<size_t>(INT32_MAX)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int n_elems = static_cast<int>(n_elems_sz);
    const int n4 = n_elems >> 2;
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.world_size == 1) {
        int blocks = (n4 + 255) / 256;
        p2p_sum_f32_moe_partials_ws1_kernel<<<blocks, 256, 0, st>>>(
            moe_partials_f32, moe_indices, out_f32, n4, hidden_dim >> 2, topk);
        return static_cast<int>(cudaGetLastError());
    }

    const size_t bytes = n_elems_sz * sizeof(float);
    const int slice4 = (n4 + g_p2p.world_size - 1) / g_p2p.world_size;
    if (bytes > P2P_SLOT_BYTES
        || static_cast<size_t>(slice4) * sizeof(float4) > (P2P_SLOT_BYTES >> 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;

    if (bytes >= g_p2p_sync_step_min_bytes) {
        int ctas = max(1, min(P2P_SYNC_CTAS, (slice4 + 255) / 256));
        p2p_allreduce_twoshot_f32_moe_partials_kernel<true><<<ctas, 256, 0, st>>>(
            moe_partials_f32, moe_indices, out_f32, pt, n_elems, hidden_dim, topk);
    } else {
        int ctas = max(1, min(P2P_MAX_CTAS, (slice4 + 255) / 256));
        p2p_allreduce_twoshot_f32_moe_partials_kernel<false><<<ctas, 256, 0, st>>>(
            moe_partials_f32, moe_indices, out_f32, pt, n_elems, hidden_dim, topk);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_argmax_reduce(
    int rank,
    const float* local_val,
    const uint32_t* local_idx,
    uint32_t* out_global_idx,
    int m,
    ds_stream_t stream) {
    if (m <= 0 || m > 64) return static_cast<int>(cudaErrorInvalidValue);
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;
    int threads = (m <= 32) ? 32 : 64;
    p2p_argmax_reduce_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        local_val, local_idx, out_global_idx, pt, m);
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allgather_logits_f32(
    int rank,
    const float* local_logits,
    float* full_logits_out,
    int m,
    int local_vocab,
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0 || (local_vocab & 3) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    P2pPeerTable pt{};
    for (int i = 0; i < g_p2p.world_size; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = g_p2p.world_size;
    auto st = static_cast<cudaStream_t>(stream);
    const int max_rows = max(1, static_cast<int>(P2P_SLOT_BYTES / (static_cast<size_t>(local_vocab) * sizeof(float))));
    int full_vocab = local_vocab * g_p2p.world_size;
    int row_off = 0;
    while (row_off < m) {
        int chunk_m = min(m - row_off, max_rows);
        int n4 = (chunk_m * local_vocab) >> 2;
        int ctas = max(1, min(P2P_MAX_CTAS, (n4 + 255) / 256));
        p2p_allgather_logits_f32_kernel<<<ctas, 256, 0, st>>>(
            local_logits + static_cast<size_t>(row_off) * local_vocab,
            full_logits_out + static_cast<size_t>(row_off) * full_vocab,
            pt, chunk_m, local_vocab);
        row_off += chunk_m;
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_allgather_rows_i32(
    int rank,
    int32_t* buf_i32,
    int total_rows,
    int row_elems,
    ds_stream_t stream) {
    if (total_rows <= 0 || row_elems <= 0) return 0;
    if ((row_elems & 3) != 0 || buf_i32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.world_size == 1) {
        return 0;
    }
    const int ws = g_p2p.world_size;
    const int chunk_rows = (total_rows + ws - 1) / ws;
    const size_t max_slice_bytes =
        static_cast<size_t>(chunk_rows) * static_cast<size_t>(row_elems) * sizeof(int32_t);
    if (max_slice_bytes > P2P_SLOT_BYTES) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    P2pPeerTable pt{};
    for (int i = 0; i < ws; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = ws;

    auto st = static_cast<cudaStream_t>(stream);
    const int max_n4 = chunk_rows * (row_elems >> 2);
    if (max_slice_bytes >= g_p2p_sync_step_min_bytes) {
        int ctas = max(1, min(P2P_SYNC_CTAS, (max_n4 + 255) / 256));
        p2p_allgather_rows_i32_kernel<true><<<ctas, 256, 0, st>>>(
            buf_i32, pt, total_rows, row_elems, chunk_rows);
    } else {
        int ctas = max(1, min(P2P_MAX_CTAS, (max_n4 + 255) / 256));
        p2p_allgather_rows_i32_kernel<false><<<ctas, 256, 0, st>>>(
            buf_i32, pt, total_rows, row_elems, chunk_rows);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_set_device(int device_id) {
    return static_cast<int>(cudaSetDevice(device_id));
}

int ds_cuda_get_device_count(int* out_count) {
    return static_cast<int>(cudaGetDeviceCount(out_count));
}

} // extern "C"
