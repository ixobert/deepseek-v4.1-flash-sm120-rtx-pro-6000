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
// Empirically measured on 4x RTX PRO 6000 PCIe Gen5 NODE (CUDA-Graph 100 iters):
//   m=1  ( 126 KiB/rank): 1-bar= 11.38 us vs stag= 19.20 us vs allgather= 25.36 us
//   m=5  ( 631 KiB/rank): 1-bar= 45.49 us vs stag= 53.30 us vs allgather= 63.58 us
//   m=6  ( 758 KiB/rank): 1-bar= 56.06 us vs stag= 61.63 us vs allgather= 71.73 us
//   m=8  (1010 KiB/rank): 1-bar= 72.84 us vs stag= 79.85 us vs allgather= 91.90 us
//   m=16 (2020 KiB/rank): 1-bar=143.72 us vs stag=149.64 us vs allgather=166.91 us
// 1-barrier simultaneous gather beats staggered across all decode/draft shapes up to >2 MiB/rank.
static size_t g_p2p_gather_stagger_min_bytes = 4ULL * 1024ULL * 1024ULL;
static constexpr size_t P2P_ENGRAM_SYNC_STEP_MIN_BYTES = 20ULL * 1024ULL;

struct P2pPeerTable {
    void*     recv_buf[P2P_MAX_RANKS];   // recv_buf[dst] on GPU dst: [2 banks][4 senders][P2P_SLOT_BYTES]
    uint64_t* arrived[P2P_MAX_RANKS];    // arrived[dst] on GPU dst: [P2P_MAX_PHASES][2 banks][4 senders]
    uint32_t* local_done;                // [P2P_MAX_PHASES] per-GPU CTA arrival counters
    uint64_t* local_epoch;               // [1] per-GPU monotonic 64-bit epoch counter (device-side, CG-safe!)
    int       rank;
    int       world_size;
};

struct P2pContext {
    int       world_size = 0;
    int       sm_count = P2P_SYNC_CTAS;
    int       device_ids[P2P_MAX_RANKS] = {-1, -1, -1, -1};
    void*     recv_buf[P2P_MAX_RANKS] = {};
    uint64_t* arrived[P2P_MAX_RANKS] = {};
    uint32_t* local_done[P2P_MAX_RANKS] = {};
    uint64_t* local_epoch[P2P_MAX_RANKS] = {};
    bool      initialized = false;
};

static P2pContext g_p2p;

__device__ __forceinline__ uint32_t p2p_atom_sys_add(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.sys.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void p2p_st_release_sys(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t p2p_ld_acquire_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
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

static_assert(P2P_MAX_RANKS == 4, "p2p_select_* assumes P2P_MAX_RANKS == 4");

// Constant-index `.param` selectors (`c[0x0]` + branchless `selp` tree) avoid taking `&pt.arrived`
// or dynamically indexing `pt.recv_buf[runtime_idx]` / `pt.arrived[runtime_idx]`, which forces
// NVVM `NVPTXLowerArgs` to copy all 88 bytes of `P2pPeerTable` into a `.local` stack frame.
__device__ __forceinline__ void* p2p_select_recv_buf(const P2pPeerTable& pt, int idx) {
    void* p0 = pt.recv_buf[0];
    void* p1 = pt.recv_buf[1];
    void* p2 = pt.recv_buf[2];
    void* p3 = pt.recv_buf[3];
    void* p01 = (idx & 1) ? p1 : p0;
    void* p23 = (idx & 1) ? p3 : p2;
    return (idx & 2) ? p23 : p01;
}

__device__ __forceinline__ uint64_t* p2p_select_arrived(const P2pPeerTable& pt, int idx) {
    uint64_t* p0 = pt.arrived[0];
    uint64_t* p1 = pt.arrived[1];
    uint64_t* p2 = pt.arrived[2];
    uint64_t* p3 = pt.arrived[3];
    uint64_t* p01 = (idx & 1) ? p1 : p0;
    uint64_t* p23 = (idx & 1) ? p3 : p2;
    return (idx & 2) ? p23 : p01;
}

__device__ __forceinline__ void p2p_barrier_signal(
    P2pPeerTable& pt,
    int phase,
    int bank,
    uint64_t epoch,
    int n_ctas,
    bool bump_epoch,
    bool active_writer = true) {
    const int rank = pt.rank;
    const int ws = pt.world_size;
    const int phase_off = (phase * P2P_BANKS + bank) * P2P_MAX_RANKS;
    // Every writer thread in every CTA orders its posted remote PCIe writes (`st.global.wt`) to
    // system scope via `fence.acq_rel.sys` before thread 0 signals CTA arrival on
    // `pt.local_done[phase]` (`atom.global.acq_rel.sys`), and the last CTA publishes to peers via
    // `st.release.sys` (which already carries release-sys semantics without a redundant 2nd fence).
    if (active_writer) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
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
                    p2p_st_release_sys(p2p_select_arrived(pt, p) + flag_base, epoch);
                }
            }
            p2p_st_release_sys(p2p_select_arrived(pt, rank) + flag_base, epoch);
        }
    }
}

template <bool BACKOFF = false>
__device__ __forceinline__ void p2p_barrier_wait(
    P2pPeerTable& pt,
    int phase,
    int bank,
    uint64_t epoch) {
    const int rank = pt.rank;
    const int ws = pt.world_size;
    const int phase_off = (phase * P2P_BANKS + bank) * P2P_MAX_RANKS;
    if (threadIdx.x == 0) {
        const uint64_t* my_flags = p2p_select_arrived(pt, rank) + phase_off;
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p < ws) {
                while (static_cast<int64_t>(p2p_ld_acquire_sys(&my_flags[p]) - epoch) < 0) {
                    if constexpr (BACKOFF) {
                        __nanosleep(64);
                    }
                }
            }
        }
    }
    __syncthreads();
}

template <bool BACKOFF = false>
__device__ __forceinline__ void p2p_barrier_phase(
    P2pPeerTable& pt,
    int phase,
    int bank,
    uint64_t epoch,
    int n_ctas,
    bool bump_epoch,
    bool active_writer = true) {
    p2p_barrier_signal(pt, phase, bank, epoch, n_ctas, bump_epoch, active_writer);
    p2p_barrier_wait<BACKOFF>(pt, phase, bank, epoch);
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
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
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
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
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        } else {
            peer_bf16[p] = nullptr;
        }
    }

    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    uint4* self_g4 = reinterpret_cast<uint4*>(
        static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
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
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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
// 5. Fused Zero-Atomic EP / TP-Sharded MoE Partials + P2P AllReduce (BF16 in/out)
//    When ALL_SLOTS=false (EP): reads owned slots `(moe_indices[row, sk] % ws) == rank`.
//    When ALL_SLOTS=true (TP-sharded MoE): unconditionally sums all `sk = 0..topk-1`
//    slots on every rank (skips `moe_indices` load and modulo branch).
//    Fuses `shared_bf16 + sum(partials)` and AllReduces across all 4 GPUs in 1 launch.
// =============================================================================
template <bool ALL_SLOTS>
__device__ __forceinline__ uint4 p2p_combine_shared_and_owned_partials_bf16_rc(
    const uint4* shared4,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    int row,
    int col8,
    int hidden_dim8,
    int topk,
    int rank,
    int ws) {
    const int elem8_idx = row * hidden_dim8 + col8;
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
        bool take = ALL_SLOTS;
        if constexpr (!ALL_SLOTS) {
            int raw_e = __ldg(moe_indices + idx_base + sk);
            take = (raw_e >= 0 && (raw_e % ws) == rank);
        }
        if (take) {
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

template <bool ALL_SLOTS>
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
    return p2p_combine_shared_and_owned_partials_bf16_rc<ALL_SLOTS>(
        shared4, moe_partials_f32, moe_indices, row, col8, hidden_dim8, topk, rank, ws);
}

template <bool ALL_SLOTS>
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

    const int n8 = n_elems >> 3;
    const int hidden_dim8 = hidden_dim >> 3;
    const uint4* shared4 = reinterpret_cast<const uint4*>(shared_bf16);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;
    uint4* self_stage4 = reinterpret_cast<uint4*>(
        static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes + sender_off_bytes);

    // Combine local shared_w2 + owned EP / TP-sharded partials once into L2-hot local staging slot so
    // the ring-bijection outer `step` loop below issues pure contiguous 128B/256B PCIe WC
    // bursts to one peer BAR at a time (interleaving 3 peer BARs per thread fragments WC
    // buffers and regresses latency by +1.8..+12.6 us on SM120 PCIe Gen5 NODE).
    for (int i = bid * 256 + tid; i < n8; i += stride) {
        self_stage4[i] = p2p_combine_shared_and_owned_partials_bf16<ALL_SLOTS>(
            shared4, moe_partials_f32, moe_indices, i, hidden_dim8, topk, rank, ws);
    }
    // Ring-bijection outer loop push from L2-hot local staging slot to peers!
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int p = (rank + step) % ws;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

template <bool SYNC_STEPS, bool ALL_SLOTS>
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            uint4 comb = p2p_combine_shared_and_owned_partials_bf16<ALL_SLOTS>(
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
        static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
        + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
    for (int i = bid * 256 + tid; i < my_len8; i += stride) {
        self_slice4[i] = p2p_combine_shared_and_owned_partials_bf16<ALL_SLOTS>(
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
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
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
            + static_cast<size_t>(src) * P2P_SLOT_BYTES + gather_off);
        for (int i = bid * 256 + tid; i < len8; i += stride) {
            dst4[start8 + i] = p2p_ld128_cs(src_ptr + i);
        }
    }
}

// =============================================================================
// 6. Fused Zero-Atomic EP / TP-Sharded MoE Partials -> F32 Two-Shot AllReduce
// =============================================================================
template <bool ALL_SLOTS>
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
        bool take = ALL_SLOTS;
        if constexpr (!ALL_SLOTS) {
            int raw_e = __ldg(moe_indices + idx_base + sk);
            take = (raw_e >= 0 && (raw_e % ws) == rank);
        }
        if (take) {
            float4 p = __ldg(reinterpret_cast<const float4*>(
                moe_partials_f32 + static_cast<size_t>(idx_base + sk) * hidden_dim + col));
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
    }
    return acc;
}

template <bool SYNC_STEPS, bool ALL_SLOTS>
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

    const int n4 = n_elems >> 2;
    const int hidden_dim4 = hidden_dim >> 2;
    const int slice4 = (n4 + ws - 1) / ws;
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;

    // Phase 1a: Ring-bijection reduce-scatter push of summed local EP / TP-sharded partials
#pragma unroll
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (step >= ws) break;
        const int dst = (rank + step) % ws;
        const int start4 = dst * slice4;
        const int end4 = min(n4, start4 + slice4);
        const int len4 = max(0, end4 - start4);
        uint4* dst_ptr = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes
            + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < len4; i += stride) {
            float4 v = p2p_sum_owned_partials_f32<ALL_SLOTS>(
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
        static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
        + static_cast<size_t>(rank) * P2P_SLOT_BYTES);
    for (int i = bid * 256 + tid; i < my_len4; i += stride) {
        self_slice4[i] = p2p_sum_owned_partials_f32<ALL_SLOTS>(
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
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
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;

    if (tid < m) {
        P2pArgmaxPair pair{local_val[tid], local_idx[tid]};
        uint64_t packed = *reinterpret_cast<const uint64_t*>(&pair);
        // Write locally into own recv slot
        reinterpret_cast<uint64_t*>(
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes + sender_off_bytes)[tid] = packed;
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            int p = (rank + step) % ws;
            uint64_t* dst = reinterpret_cast<uint64_t*>(
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
                    static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
        for (int i = bid * 256 + tid; i < n4; i += stride) {
            int row = i / lv4;
            int col4 = i - row * lv4;
            out4[row * fv4 + p * lv4 + col4] = (p == rank) ? psrc[i] : p2p_ld128_cs(psrc + i);
        }
    }
}

// =============================================================================
// 7b. Rank-0-Only P2P Logits Gather (FP32) + Tiny Rank-0 u32 Broadcast
//     Eliminates 75% of PCIe traffic and 75% of GDDR7 writes vs all-to-all
//     AllGather: ONLY ranks 1..ws-1 push to Rank 0's recv_buf[0], and ONLY
//     Rank 0 writes full_logits_out[m, ws * local_vocab].
//     - STAGGER=false: 1-barrier simultaneous gather; Rank 0 overlaps copying
//       its own shard (p == 0) behind peer PCIe flight.
//     - STAGGER=true : 1-peer-at-a-time pipelined gather (zero 3-to-1 PCIe
//       root-complex incast); Rank 0 overlaps copying shard (step - 1) behind
//       peer `step`'s full-bandwidth 44+ GB/s push!
// =============================================================================
template <bool STREAMING_LOAD>
__device__ __forceinline__ void p2p_gather_logits_copy_shard(
    const uint4* __restrict__ src4,
    uint4* __restrict__ out4,
    size_t p_off,
    int i0,
    int n4,
    int stride,
    int row0,
    int col0,
    int stride_q,
    int stride_r,
    int lv4,
    int fv4) {
    uint4* dst4 = out4 + p_off;
    int row = row0;
    int col4 = col0;
    for (int i = i0; i < n4; i += stride) {
        uint4 v;
        if constexpr (STREAMING_LOAD) {
            v = p2p_ld128_cs(src4 + i);
        } else {
            v = src4[i];
        }
        dst4[static_cast<size_t>(row) * fv4 + col4] = v;
        row += stride_q;
        col4 += stride_r;
        if (col4 >= lv4) {
            col4 -= lv4;
            ++row;
        }
    }
}

template <bool STAGGER>
__global__ void __launch_bounds__(256, 2) p2p_gather_logits_rank0_f32_kernel(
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

    const int n4 = (m * local_vocab) >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(local_logits);
    uint4* out4 = reinterpret_cast<uint4*>(full_logits_out);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const int stride = n_ctas * 256;
    const int i0 = bid * 256 + tid;
    const int lv4 = local_vocab >> 2;
    const int fv4 = lv4 * ws;

    int row0 = 0;
    int col0 = i0;
    int stride_q = 0;
    int stride_r = stride;
    if (rank == 0 && m > 1) {
        row0 = i0 / lv4;
        col0 = i0 - row0 * lv4;
        stride_q = stride / lv4;
        stride_r = stride - stride_q * lv4;
    }

    if constexpr (!STAGGER) {
        if (rank != 0) {
            uint4* dst4 = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(pt.recv_buf[0]) + bank_off_bytes + sender_off_bytes);
            for (int i = i0; i < n4; i += stride) {
                p2p_st128_wt(dst4 + i, p2p_ld128_nc(src4 + i));
            }
        } else {
            p2p_gather_logits_copy_shard<false>(
                src4, out4, 0, i0, n4, stride, row0, col0, stride_q, stride_r, lv4, fv4);
        }

        // Full-world barrier keeps 2-bank ping-pong race-free across back-to-back CUDA-Graph replays;
        // Rank 0 sets active_writer = false to skip a redundant system-scope fence.
        p2p_barrier_phase<false>(pt, 0, bank, epoch, n_ctas, true, rank != 0);

        if (rank == 0) {
#pragma unroll
            for (int p = 1; p < P2P_MAX_RANKS; ++p) {
                if (p >= ws) break;
                const uint4* psrc = reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(pt.recv_buf[0]) + bank_off_bytes
                    + static_cast<size_t>(p) * P2P_SLOT_BYTES);
                const size_t p_off = static_cast<size_t>(p) * lv4;
                p2p_gather_logits_copy_shard<true>(
                    psrc, out4, p_off, i0, n4, stride, row0, col0, stride_q, stride_r, lv4, fv4);
            }
        }
    } else {
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            if (rank == step) {
                uint4* dst4 = reinterpret_cast<uint4*>(
                    static_cast<uint8_t*>(pt.recv_buf[0]) + bank_off_bytes + sender_off_bytes);
                for (int i = i0; i < n4; i += stride) {
                    p2p_st128_wt(dst4 + i, p2p_ld128_nc(src4 + i));
                }
            } else if (rank == 0) {
                const int prev_p = step - 1;
                if (prev_p == 0) {
                    p2p_gather_logits_copy_shard<false>(
                        src4, out4, 0, i0, n4, stride, row0, col0, stride_q, stride_r, lv4, fv4);
                } else {
                    const uint4* psrc = reinterpret_cast<const uint4*>(
                        static_cast<const uint8_t*>(pt.recv_buf[0]) + bank_off_bytes
                        + static_cast<size_t>(prev_p) * P2P_SLOT_BYTES);
                    const size_t p_off = static_cast<size_t>(prev_p) * lv4;
                    p2p_gather_logits_copy_shard<true>(
                        psrc, out4, p_off, i0, n4, stride, row0, col0, stride_q, stride_r, lv4, fv4);
                }
            }
            p2p_barrier_phase<true>(pt, step - 1, bank, epoch, n_ctas, step == ws - 1, rank == step);
        }

        if (rank == 0) {
            const int last_p = ws - 1;
            const uint4* psrc = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(pt.recv_buf[0]) + bank_off_bytes
                + static_cast<size_t>(last_p) * P2P_SLOT_BYTES);
            const size_t p_off = static_cast<size_t>(last_p) * lv4;
            p2p_gather_logits_copy_shard<true>(
                psrc, out4, p_off, i0, n4, stride, row0, col0, stride_q, stride_r, lv4, fv4);
        }
    }
}

__global__ void __launch_bounds__(256, 1) p2p_broadcast_u32_from_rank0_kernel(
    uint32_t* __restrict__ buf,
    P2pPeerTable pt,
    int n) {
    const int tid = threadIdx.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;

    if (rank == 0) {
        for (int i = tid; i < n; i += blockDim.x) {
            uint32_t v = buf[i];
#pragma unroll
            for (int p = 1; p < P2P_MAX_RANKS; ++p) {
                if (p >= ws) break;
                uint32_t* dst = reinterpret_cast<uint32_t*>(
                    static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes);
                asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(dst + i), "r"(v) : "memory");
            }
        }
    }

    p2p_barrier_phase<false>(pt, 0, bank, epoch, 1, true, rank == 0);

    if (rank != 0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes);
        for (int i = tid; i < n; i += blockDim.x) {
            uint32_t v;
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(src + i) : "memory");
            buf[i] = v;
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

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);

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
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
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
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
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

template <bool ALL_SLOTS>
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
    reinterpret_cast<uint4*>(out_bf16)[i] = p2p_combine_shared_and_owned_partials_bf16<ALL_SLOTS>(
        shared4, moe_partials_f32, moe_indices, i, hidden_dim8, topk, 0, 1);
}

template <bool ALL_SLOTS>
__global__ void p2p_sum_f32_moe_partials_ws1_kernel(
    const float* __restrict__ moe_partials_f32,
    const int32_t* __restrict__ moe_indices,
    float* __restrict__ out_f32,
    int n4,
    int hidden_dim4,
    int topk) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n4) return;
    reinterpret_cast<float4*>(out_f32)[i] = p2p_sum_owned_partials_f32<ALL_SLOTS>(
        moe_partials_f32, moe_indices, i, hidden_dim4, topk, 0, 1);
}

// =============================================================================
// 9. Fused 4-GPU P2P AllReduce + hc_post_pre_rmsnorm_5120 (EXP #14)
//    Fuses 84/86 P2P AllReduces per speculative step directly into the hc_post + hc_pre + RMSNorm
//    (+ optional F16 / MXFP8) epilogue in registers, eliminating sub_out GDDR7 round-trips!
//    - Path 1 (b == 1, 1 CTA x 640t): One-Shot push (bypasses atom.add in barrier).
//    - Path 2 (3 <= b <= 9, <96 KiB, SYNC_STEPS=false, b CTAs x 320t): Hybrid flat Two-Shot
//      (256t P2P 4096B/CTA WC bursts + register-only 2-pass x 320t epilogue, exact s_warp[0..19]).
//    - Path 3 (b == 2 or 10 <= b <= 64, b CTAs x 640t): Token-quarter SMEM Two-Shot
//      (160 uint4s/tok/rank = exact 640 / 4, s_own[160] SMEM, 1-pass 640t epilogue;
//      SYNC_STEPS=true when bytes >= g_p2p_sync_step_min_bytes (96 KiB) to avoid PCIe incast).
//    - 100% bit-exact vs unfused ds_p2p_allreduce_* + ds_hc_post_pre_rmsnorm_5120_bf16.
// =============================================================================
extern "C" __half* ds_moe_get_a_f16_ptr();
extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);
extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

template <bool WRITE_F16, bool WRITE_MXFP8>
__device__ __forceinline__ void p2p_hc_post_pre_rmsnorm_5120_epilogue(
    uint4 su,
    const uint16_t* residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int tok,
    int tid,
    float eps) {
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * 4 * DIM);
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * 4 * DIM);

    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    uint4 r0 = __ldg(rt4 + tid);
    uint4 r1 = __ldg(rt4 + DIM8 + tid);
    uint4 r2 = __ldg(rt4 + 2 * DIM8 + tid);
    uint4 r3 = __ldg(rt4 + 3 * DIM8 + tid);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

    float2 vals[4] = {
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 pk = make_float2(__ldg(post + k), __ldg(post + k));
        float2 c0 = make_float2(__ldg(comb + 0 * 4 + k), __ldg(comb + 0 * 4 + k));
        float2 c1 = make_float2(__ldg(comb + 1 * 4 + k), __ldg(comb + 1 * 4 + k));
        float2 c2 = make_float2(__ldg(comb + 2 * 4 + k), __ldg(comb + 2 * 4 + k));
        float2 c3 = make_float2(__ldg(comb + 3 * 4 + k), __ldg(comb + 3 * 4 + k));
        float2 pmk = make_float2(__ldg(pm + k), __ldg(pm + k));
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, v3[j],
                nr_fma_f32x2(
                    c2, v2[j],
                    nr_fma_f32x2(
                        c1, v1[j],
                        nr_fma_f32x2(c0, v0[j], nr_mul_f32x2(pk, sv[j])))));
            __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
            ob[j] = b_out;
            vals[j] = nr_fma_f32x2(pmk, __bfloat1622float2(b_out), vals[j]);
        }
        dst4[k * DIM8 + tid] = ov;
    }

    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) sq2 = nr_fma_f32x2(vals[j], vals[j], sq2);
    float sum_sq = sq2.x + sq2.y;

    __shared__ float s_warp[20];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM)[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * DIM)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
}

template <bool MOE_PARTIALS, bool ALL_SLOTS, bool WRITE_F16, bool WRITE_MXFP8>
__global__ void __launch_bounds__(640, 1) p2p_allreduce_oneshot_hc_5120_kernel(
    const uint16_t* in_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    __half* out_f16,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    P2pPeerTable pt,
    int topk,
    float eps) {
    const int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    const int rank = pt.rank;
    constexpr int DIM8 = 640;

    __shared__ uint64_t s_epoch;
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;

    const uint4* src4 = reinterpret_cast<const uint4*>(in_bf16);
    uint4 my_val;
    if constexpr (MOE_PARTIALS) {
        my_val = p2p_combine_shared_and_owned_partials_bf16_rc<ALL_SLOTS>(
            src4, moe_partials_f32, moe_indices, 0, tid, DIM8, topk, rank, P2P_MAX_RANKS);
    } else {
        my_val = p2p_ld128_nc(src4 + tid);
    }

    // Ring-bijection outer loop: `#pragma unroll 1` + `__syncthreads()` prevents ptxas from
    // interleaving peer BAR `st.global.wt` across steps (which fragments PCIe WC buffers and
    // triggers 3-to-1 root-complex ingress incast on SM120 PCIe Gen5 NODE).
    __syncthreads();
#pragma unroll 1
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        const int p = (rank + step) % P2P_MAX_RANKS;
        uint4* dst4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes + sender_off_bytes);
        p2p_st128_wt(dst4 + tid, my_val);
        if (step < P2P_MAX_RANKS - 1) __syncthreads();
    }

    p2p_barrier_phase<false>(pt, 0, bank, epoch, 1, true);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < P2P_MAX_RANKS; ++p) {
        uint4 v;
        if (p == rank) {
            v = my_val;
        } else {
            const uint4* peer_in = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                + static_cast<size_t>(p) * P2P_SLOT_BYTES);
            v = p2p_ld128_cs(peer_in + tid);
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            acc[2 * j]     += f.x;
            acc[2 * j + 1] += f.y;
        }
    }
    uint4 su;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&su);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    }

    p2p_hc_post_pre_rmsnorm_5120_epilogue<WRITE_F16, WRITE_MXFP8>(
        su, residual, post_mix, comb_mix, out_hc,
        next_pre_mix, norm_weight, out_norm, out_f16, out_fp8, out_sf,
        0, tid, eps);
}

// Helper for one 320-thread pass (`idx = tid` or `tid + 320`) of the bit-exact 2-pass
// `hc_post_pre_rmsnorm_5120` epilogue (`3 <= b <= 9`): computes `out_hc`, accumulates `out_vals[0..3]`,
// and records the exact 20-warp `s_warp[warp]` (pass 0) / `s_warp[10 + warp]` (pass 1) sum of squares.
__device__ __forceinline__ void p2p_hc_5120_pass1(
    const uint8_t* recv_bg,
    int slice8,
    const uint4* rt4,
    const float2 pk_arr[4],
    const float2 c0_arr[4],
    const float2 c1_arr[4],
    const float2 c2_arr[4],
    const float2 c3_arr[4],
    const float2 pmk_arr[4],
    uint4* dst4,
    float* s_warp,
    int tok,
    int idx,
    int warp_slot,
    int lane,
    float2 out_vals[4]) {
    constexpr int DIM8 = 640;
    const int elem8 = tok * DIM8 + idx;
    int owner = 0;
    int off = elem8;
    if (off >= slice8) { off -= slice8; owner = 1; }
    if (off >= slice8) { off -= slice8; owner = 2; }
    if (off >= slice8) { off -= slice8; owner = 3; }
    const uint4* sp = reinterpret_cast<const uint4*>(
        recv_bg + static_cast<size_t>(owner) * P2P_SLOT_BYTES);
    const uint4 su = p2p_ld128_cs(sp + off);

    const uint4 r0 = __ldg(rt4 + idx);
    const uint4 r1 = __ldg(rt4 + DIM8 + idx);
    const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
    const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
        out_vals[j] = make_float2(0.0f, 0.0f);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3_arr[k], v3[j],
                nr_fma_f32x2(
                    c2_arr[k], v2[j],
                    nr_fma_f32x2(
                        c1_arr[k], v1[j],
                        nr_fma_f32x2(c0_arr[k], v0[j], nr_mul_f32x2(pk_arr[k], sv[j])))));
            __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
            ob[j] = b_out;
            out_vals[j] = nr_fma_f32x2(pmk_arr[k], __bfloat1622float2(b_out), out_vals[j]);
        }
        dst4[k * DIM8 + idx] = ov;
    }

    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sq2 = nr_fma_f32x2(out_vals[j], out_vals[j], sq2);
    }
    float sum_sq = warp_reduce_sum(sq2.x + sq2.y);
    if (lane == 0) s_warp[warp_slot] = sum_sq;
}

template <bool WRITE_F16, bool WRITE_MXFP8>
__device__ __forceinline__ void p2p_hc_5120_pass2(
    const float2 vals[4],
    float inv_rms,
    const uint4* nw4,
    uint4* on4,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int tok,
    int idx) {
    constexpr int DIM = 5120;
    const uint4 wv = __ldg(nw4 + idx);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    on4[idx] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * DIM)[idx] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, idx);
    }
}

// Fast medium-batch (3 <= b <= 9, < 96 KiB, SYNC_STEPS=false) hybrid 320-thread fused Two-Shot kernel:
// - Launches `b` CTAs x `320` threads (10 warps/CTA, 80-93 regs, 84 B SMEM, ZERO register spills!).
// - P2P phases execute with `tid < 256` (`4096 B/CTA` contiguous WC bursts matching standalone
//   `p2p_allreduce_twoshot_bf16`, `stride = b * 256 > b * 160 = slice8`, ZERO early Phase-2 spinners!).
// - `MOE_PARTIALS`: signals Phase-1 peers FIRST via `p2p_barrier_signal`, then overlaps local
//   `my_own_comb` EP combine behind peer PCIe flight latency before `p2p_barrier_wait`!
// - Phase 2b executes a register-only 2-pass x 320-thread epilogue (`320 + 320 = 640`), reproducing
//   the exact 20-warp `s_warp[0..19]` reduction order of `hc_post_pre_rmsnorm_5120_kernel` (100% bit-exact!).
template <bool MOE_PARTIALS, bool ALL_SLOTS, bool WRITE_F16, bool WRITE_MXFP8>
__global__ void __launch_bounds__(320, 2) p2p_allreduce_twoshot_flat_hc_5120_kernel(
    const uint16_t* in_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    const uint16_t* residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    P2pPeerTable pt,
    int topk,
    float eps) {
    const int tid = threadIdx.x; // 0..319
    const int bid = blockIdx.x;  // 0..b-1
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    const int ws = pt.world_size;
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    __shared__ uint64_t s_epoch;
    __shared__ float s_warp[20];
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const size_t gather_off = P2P_SLOT_BYTES >> 1;

    const int slice8 = n_ctas * 160;
    const int stride = n_ctas * 256;
    const int my_i0 = bid * 256 + tid;
    const bool active_t = (tid < 256);
    const bool is_writer = active_t && (my_i0 < slice8);
    const uint4* src4 = reinterpret_cast<const uint4*>(in_bf16);

    // Phase 1a (Reduce-Scatter): exact ring-bijection outer `step` loop (4096 B/CTA WC bursts!)
    if (active_t) {
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            const int dst = (rank + step) % ws;
            const int start8 = dst * slice8;
            uint4* dst_ptr = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes + sender_off_bytes);
            for (int i = my_i0; i < slice8; i += stride) {
                uint4 v;
                if constexpr (MOE_PARTIALS) {
                    v = p2p_combine_shared_and_owned_partials_bf16<ALL_SLOTS>(
                        src4, moe_partials_f32, moe_indices, start8 + i, DIM8, topk, rank, ws);
                } else {
                    v = p2p_ld128_nc(src4 + start8 + i);
                }
                p2p_st128_wt(dst_ptr + i, v);
            }
        }
    }

    const int my_start8 = rank * slice8;
    uint4 my_own_comb = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (MOE_PARTIALS) {
        // Signal Phase-1 peers immediately, then hide local EP / TP-sharded combine behind PCIe flight time!
        p2p_barrier_signal(pt, 0, bank, epoch, n_ctas, false, is_writer);
        if (is_writer) {
            my_own_comb = p2p_combine_shared_and_owned_partials_bf16<ALL_SLOTS>(
                src4, moe_partials_f32, moe_indices, my_start8 + my_i0, DIM8, topk, rank, ws);
        }
        p2p_barrier_wait<false>(pt, 0, bank, epoch);
    } else {
        p2p_barrier_phase<false>(pt, 0, bank, epoch, n_ctas, false, is_writer);
    }

    // Phase 1b + 2a: Reduce owned slice `rank` in strict order 0+1+2+3 into L2-hot `self_g4` & push!
    if (active_t) {
        uint4* self_g4 = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes + sender_off_bytes + gather_off);
        const uint4* local_slice4[P2P_MAX_RANKS];
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            if (p == rank && !MOE_PARTIALS) {
                local_slice4[p] = src4 + my_start8;
            } else {
                local_slice4[p] = reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                    + static_cast<size_t>(p) * P2P_SLOT_BYTES);
            }
        }
        for (int i = my_i0; i < slice8; i += stride) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int p = 0; p < P2P_MAX_RANKS; ++p) {
                uint4 v = (MOE_PARTIALS && p == rank) ? my_own_comb : p2p_ld128_cs(local_slice4[p] + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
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
            self_g4[i] = out_v;
        }

        // Keep L2-paced `self_g4[i]` reads in the ring-bijection push (identical to standalone
        // `p2p_allreduce_twoshot_bf16_kernel`): pushing `out_v` directly from registers regresses
        // `b=6` by `+3.3 us` on SM120 PCIe Gen5 NODE due to faster cross-step root-complex incast
        // (and raises register pressure from 80 -> 96 regs + a 2nd barrier).
#pragma unroll
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            if (step >= ws) break;
            const int p = (rank + step) % ws;
            uint4* peer_g = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
                + sender_off_bytes + gather_off);
            for (int i = my_i0; i < slice8; i += stride) {
                p2p_st128_wt(peer_g + i, self_g4[i]);
            }
        }
    }

    // Signal Phase-2 peers FIRST, preload per-token HC mix scalars while waiting for peer delivery!
    p2p_barrier_signal(pt, 1, bank, epoch, n_ctas, true, is_writer);

    const int tok = bid;
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    float2 pk_arr[4], c0_arr[4], c1_arr[4], c2_arr[4], c3_arr[4], pmk_arr[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        pk_arr[k]  = make_float2(__ldg(post + k), __ldg(post + k));
        c0_arr[k]  = make_float2(__ldg(comb + k), __ldg(comb + k));
        c1_arr[k]  = make_float2(__ldg(comb + 4 + k), __ldg(comb + 4 + k));
        c2_arr[k]  = make_float2(__ldg(comb + 8 + k), __ldg(comb + 8 + k));
        c3_arr[k]  = make_float2(__ldg(comb + 12 + k), __ldg(comb + 12 + k));
        pmk_arr[k] = make_float2(__ldg(pm + k), __ldg(pm + k));
    }

    p2p_barrier_wait<false>(pt, 1, bank, epoch);

    // Phase 2b: Register-only 2-pass x 320-thread bit-exact `hc_post_pre_rmsnorm_5120` epilogue!
    const uint8_t* recv_bg = static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes + gather_off;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float2 vals0[4], vals1[4];
    p2p_hc_5120_pass1(
        recv_bg, slice8, rt4, pk_arr, c0_arr, c1_arr, c2_arr, c3_arr, pmk_arr,
        dst4, s_warp, tok, tid, warp, lane, vals0);
    p2p_hc_5120_pass1(
        recv_bg, slice8, rt4, pk_arr, c0_arr, c1_arr, c2_arr, c3_arr, pmk_arr,
        dst4, s_warp, tok, tid + 320, 10 + warp, lane, vals1);

    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = s_warp[0];
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_weight);
    uint4* on4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM);
    p2p_hc_5120_pass2<WRITE_F16, WRITE_MXFP8>(vals0, inv_rms, nw4, on4, out_f16, out_fp8, out_sf, tok, tid);
    p2p_hc_5120_pass2<WRITE_F16, WRITE_MXFP8>(vals1, inv_rms, nw4, on4, out_f16, out_fp8, out_sf, tok, tid + 320);
}

// Token-quarter SMEM fused Two-Shot kernel (b==2 and 10 <= b <= 64; SYNC_STEPS when bytes >= g_p2p_sync_step_min_bytes):
// Each CTA owns one token `tok = blockIdx.x`, keeping rank's own reduced quarter in `s_own[160]`
// SMEM (zero GDDR7 `self_slice4`/`self_g4` traffic!).
template <bool MOE_PARTIALS, bool ALL_SLOTS, bool SYNC_STEPS, bool WRITE_F16, bool WRITE_MXFP8>
__global__ void __launch_bounds__(640, 1) p2p_allreduce_twoshot_hc_5120_kernel(
    const uint16_t* in_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    __half* out_f16,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    P2pPeerTable pt,
    int topk,
    float eps) {
    const int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    const int tok = blockIdx.x;  // 0..b-1
    const int n_ctas = gridDim.x;
    const int rank = pt.rank;
    constexpr int DIM8 = 640;
    constexpr int Q8 = 160;      // exact 640 / 4 = 160 uint4s/tok/rank

    __shared__ uint64_t s_epoch;
    __shared__ uint4 s_own[Q8];  // 2.5 KiB SMEM for rank's own reduced quarter
    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const size_t gather_off = P2P_SLOT_BYTES >> 1;

    const uint4* src4 = reinterpret_cast<const uint4*>(in_bf16);
    const int tok_in_base8 = tok * DIM8;
    const int tok_slot_base8 = tok * Q8;
    const bool is_writer = (tid < Q8);

#pragma unroll 1
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (is_writer) {
            const int dst = (rank + step) % P2P_MAX_RANKS;
            const int col8 = dst * Q8 + tid;
            uint4 v;
            if constexpr (MOE_PARTIALS) {
                v = p2p_combine_shared_and_owned_partials_bf16_rc<ALL_SLOTS>(
                    src4, moe_partials_f32, moe_indices, tok, col8, DIM8, topk, rank, P2P_MAX_RANKS);
            } else {
                const int elem8 = tok_in_base8 + col8;
                v = SYNC_STEPS ? p2p_ld128_cs(src4 + elem8) : p2p_ld128_nc(src4 + elem8);
            }
            uint4* dst_ptr = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst)) + bank_off_bytes + sender_off_bytes);
            p2p_st128_wt(dst_ptr + tok_slot_base8 + tid, v);
        }
        if constexpr (SYNC_STEPS) {
            if (step < P2P_MAX_RANKS - 1) {
                p2p_barrier_phase<true>(pt, step - 1, bank, epoch, n_ctas, false, is_writer);
            }
        } else {
            if (step < P2P_MAX_RANKS - 1) __syncthreads();
        }
    }

    // Signal Phase-1 peers immediately, then hide local owned-quarter combine behind PCIe flight!
    const int p1_phase = SYNC_STEPS ? (P2P_MAX_RANKS - 2) : 0;
    p2p_barrier_signal(pt, p1_phase, bank, epoch, n_ctas, false, is_writer);

    uint4 my_own_comb = make_uint4(0u, 0u, 0u, 0u);
    if (is_writer) {
        const int my_col8 = rank * Q8 + tid;
        if constexpr (MOE_PARTIALS) {
            my_own_comb = p2p_combine_shared_and_owned_partials_bf16_rc<ALL_SLOTS>(
                src4, moe_partials_f32, moe_indices, tok, my_col8, DIM8, topk, rank, P2P_MAX_RANKS);
        } else {
            my_own_comb = p2p_ld128_cs(src4 + tok_in_base8 + my_col8);
        }
    }

    p2p_barrier_wait<SYNC_STEPS>(pt, p1_phase, bank, epoch);

    uint4 reduced = make_uint4(0u, 0u, 0u, 0u);
    if (is_writer) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < P2P_MAX_RANKS; ++p) {
            uint4 v;
            if (p == rank) {
                v = my_own_comb;
            } else {
                const uint4* peer_in = reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                    + static_cast<size_t>(p) * P2P_SLOT_BYTES);
                v = p2p_ld128_cs(peer_in + tok_slot_base8 + tid);
            }
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     += f.x;
                acc[2 * j + 1] += f.y;
            }
        }
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&reduced);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        }
        s_own[tid] = reduced;
    }

#pragma unroll 1
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (is_writer) {
            const int p = (rank + step) % P2P_MAX_RANKS;
            uint4* peer_g = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(p2p_select_recv_buf(pt, p)) + bank_off_bytes
                + sender_off_bytes + gather_off);
            p2p_st128_wt(peer_g + tok_slot_base8 + tid, reduced);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase<true>(pt, 3 + (step - 1), bank, epoch, n_ctas, step == P2P_MAX_RANKS - 1, is_writer);
        } else {
            if (step < P2P_MAX_RANKS - 1) __syncthreads();
        }
    }
    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase<false>(pt, 1, bank, epoch, n_ctas, true, is_writer);
    }

    const int q = tid / Q8;
    const int qt = tid - q * Q8;
    uint4 su;
    if (q == rank) {
        su = s_own[qt];
    } else {
        const uint4* src_ptr = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
            + static_cast<size_t>(q) * P2P_SLOT_BYTES + gather_off);
        su = p2p_ld128_cs(src_ptr + tok_slot_base8 + qt);
    }

    p2p_hc_post_pre_rmsnorm_5120_epilogue<WRITE_F16, WRITE_MXFP8>(
        su, residual, post_mix, comb_mix, out_hc,
        next_pre_mix, norm_weight, out_norm, out_f16, out_fp8, out_sf,
        tok, tid, eps);
}

template <bool MOE_PARTIALS, bool ALL_SLOTS, bool WRITE_F16, bool WRITE_MXFP8>
static int launch_p2p_allreduce_hc_5120_typed(
    const uint16_t* in_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    __half* dst_f16,
    uint8_t* dst_fp8,
    uint8_t* dst_sf,
    const P2pPeerTable& pt,
    int n_tokens,
    int topk,
    float eps,
    cudaStream_t st) {
    if (n_tokens == 1) {
        p2p_allreduce_oneshot_hc_5120_kernel<MOE_PARTIALS, ALL_SLOTS, WRITE_F16, WRITE_MXFP8>
            <<<1, 640, 0, st>>>(
                in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, pt, topk, eps);
    } else {
        const size_t bytes = static_cast<size_t>(n_tokens) * 5120ULL * sizeof(uint16_t);
        if (bytes >= g_p2p_sync_step_min_bytes) {
            p2p_allreduce_twoshot_hc_5120_kernel<MOE_PARTIALS, ALL_SLOTS, true, WRITE_F16, WRITE_MXFP8>
                <<<n_tokens, 640, 0, st>>>(
                    in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
                    next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, pt, topk, eps);
        } else if (n_tokens >= 3 && n_tokens <= 9) {
            p2p_allreduce_twoshot_flat_hc_5120_kernel<MOE_PARTIALS, ALL_SLOTS, WRITE_F16, WRITE_MXFP8>
                <<<n_tokens, 320, 0, st>>>(
                    in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
                    next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, pt, topk, eps);
        } else {
            p2p_allreduce_twoshot_hc_5120_kernel<MOE_PARTIALS, ALL_SLOTS, false, WRITE_F16, WRITE_MXFP8>
                <<<n_tokens, 640, 0, st>>>(
                    in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
                    next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, pt, topk, eps);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool MOE_PARTIALS, bool ALL_SLOTS>
static int launch_p2p_allreduce_hc_5120(
    int rank,
    const uint16_t* in_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int topk,
    int out_extra,
    float eps,
    ds_stream_t stream) {
    if (!g_p2p.initialized || g_p2p.world_size != P2P_MAX_RANKS
        || rank < 0 || rank >= P2P_MAX_RANKS
        || n_tokens < 1 || n_tokens > 64 || n_tokens > g_p2p.sm_count
        || out_extra < 0 || out_extra > 3
        || in_bf16 == nullptr || residual == nullptr || post_mix == nullptr
        || comb_mix == nullptr || out_hc == nullptr || next_pre_mix == nullptr
        || norm_weight == nullptr || out_norm == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if constexpr (MOE_PARTIALS) {
        if (topk < 0 || (topk > 0 && (moe_partials_f32 == nullptr || (!ALL_SLOTS && moe_indices == nullptr)))) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    P2pPeerTable pt{};
    for (int i = 0; i < P2P_MAX_RANKS; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = P2P_MAX_RANKS;

    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = (out_extra == 1 || out_extra == 3) ? ds_moe_get_a_f16_ptr() : nullptr;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    if (out_extra == 2) ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (out_extra == 3) ds_cublaslt_get_aux_act_ptrs(&dst_fp8, &dst_sf);
    if ((out_extra == 1 || out_extra == 3) && dst_f16 == nullptr) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    if ((out_extra == 2 || out_extra == 3) && (dst_fp8 == nullptr || dst_sf == nullptr)) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }

    if (out_extra == 0) {
        return launch_p2p_allreduce_hc_5120_typed<MOE_PARTIALS, ALL_SLOTS, false, false>(
            in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, pt, n_tokens, topk, eps, st);
    } else if (out_extra == 1) {
        return launch_p2p_allreduce_hc_5120_typed<MOE_PARTIALS, ALL_SLOTS, true, false>(
            in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, nullptr, nullptr, pt, n_tokens, topk, eps, st);
    } else if (out_extra == 2) {
        return launch_p2p_allreduce_hc_5120_typed<MOE_PARTIALS, ALL_SLOTS, false, true>(
            in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, pt, n_tokens, topk, eps, st);
    } else {
        return launch_p2p_allreduce_hc_5120_typed<MOE_PARTIALS, ALL_SLOTS, true, true>(
            in_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, pt, n_tokens, topk, eps, st);
    }
}

// =============================================================================
// 11. Fused TP=4 Sharded Engram Gate (stats + V_r only = 2,608 B/tok, 5x smaller!)
//     - Each rank computes exact FP32 partial (h_sq, k_sq, dot) for K0..K3 over its
//       1280-dim shard (`160` uint4s = 5 warps, zero wasted lanes, zero spills).
//     - Pushes 48B stats + 2560B V_r (256B-aligned contiguous WC bursts) with `step`
//       as the outer ring-bijection loop.
//     - Sums stats in exact ascending rank order 0+1+2+3 for bit-identical gates across
//       all 4 GPUs, then reads V_r once per rank and updates all 4 HC streams in place.
// =============================================================================
__device__ __forceinline__ void engram_sharded_compute_local_stats(
    const uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_tok,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    int tok,
    int rank,
    int tid,
    int warp,
    int lane,
    float (&sh_stats)[12][5]) {
    const uint16_t* x_tok = x_hc + static_cast<size_t>(tok) * (4 * 5120) + rank * 1280;
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const uint4* h4 = reinterpret_cast<const uint4*>(x_tok + static_cast<size_t>(c) * 5120);
        const uint4* k4 = reinterpret_cast<const uint4*>(kv_tok + static_cast<size_t>(c) * 1280);
        const uint4* qw4 = reinterpret_cast<const uint4*>(
            q_weight + static_cast<size_t>(c) * 5120 + rank * 1280);
        const uint4* kw4 = reinterpret_cast<const uint4*>(
            k_weight + static_cast<size_t>(c) * 5120 + rank * 1280);
        uint4 hv = __ldg(h4 + tid);
        uint4 kv = __ldg(k4 + tid);
        uint4 qv = __ldg(qw4 + tid);
        uint4 wv = __ldg(kw4 + tid);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 h_sq2 = make_float2(0.0f, 0.0f);
        float2 k_sq2 = make_float2(0.0f, 0.0f);
        float2 dot2  = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hb[j]);
            float2 kf = __bfloat1622float2(kb[j]);
            float2 w  = nr_mul_f32x2(__bfloat1622float2(qb[j]), __bfloat1622float2(wb[j]));
            h_sq2 = nr_fma_f32x2(hf, hf, h_sq2);
            k_sq2 = nr_fma_f32x2(kf, kf, k_sq2);
            dot2  = nr_fma_f32x2(nr_mul_f32x2(hf, w), kf, dot2);
        }
        float h_sq = warp_reduce_sum(h_sq2.x + h_sq2.y);
        float k_sq = warp_reduce_sum(k_sq2.x + k_sq2.y);
        float dot  = warp_reduce_sum(dot2.x + dot2.y);
        if (lane == 0) {
            sh_stats[c][warp]     = h_sq;
            sh_stats[4 + c][warp] = k_sq;
            sh_stats[8 + c][warp] = dot;
        }
    }
}

template <bool STREAMING_X>
__device__ __forceinline__ void engram_sharded_apply_v_chunk(
    uint16_t* __restrict__ x_tok_base,
    uint4 vv,
    float4 gv,
    int r,
    int tid) {
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
    float2 vf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vf[j] = __bfloat1622float2(vb[j]);
    }
    const float g[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 gc = make_float2(g[c], g[c]);
        uint4* h4 = reinterpret_cast<uint4*>(
            x_tok_base + static_cast<size_t>(c) * 5120 + r * 1280);
        uint4 hv = STREAMING_X ? p2p_ld128_cs(h4 + tid) : h4[tid];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(gc, vf[j], __bfloat1622float2(hb[j]));
            ob[j] = __floats2bfloat162_rn(res.x, res.y);
        }
        if constexpr (STREAMING_X) {
            p2p_st128_cs(h4 + tid, ov);
        } else {
            h4[tid] = ov;
        }
    }
}

template <bool SYNC_STEPS>
__global__ void __launch_bounds__(160, 4) p2p_engram_gate_sharded_small_bf16_kernel(
    uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_proj_shard,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    const uint32_t* __restrict__ token_ids,
    uint32_t dead_token_id,
    P2pPeerTable pt,
    int n_tokens,
    float eps) {
    const int tid = threadIdx.x;   // 0..159 (5 warps, exact 1280 / 8)
    const int tok = blockIdx.x;    // 0..n_tokens-1
    const int n_ctas = gridDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = pt.rank;

    __shared__ uint64_t s_epoch;
    __shared__ float sh_stats[12][5];
    __shared__ alignas(16) float s_stats[12];
    __shared__ alignas(16) float s_sum[12];
    __shared__ alignas(16) float s_gate[4];

    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const size_t v_off_bytes = ((static_cast<size_t>(n_tokens) * 48ULL + 255ULL) & ~255ULL);
    const bool dead = (token_ids != nullptr && __ldg(token_ids + tok) == dead_token_id);

    uint4 my_v = make_uint4(0u, 0u, 0u, 0u);
    if (!dead) {
        const uint16_t* kv_tok = kv_proj_shard + static_cast<size_t>(tok) * 6400;
        engram_sharded_compute_local_stats(
            x_hc, kv_tok, q_weight, k_weight, tok, rank, tid, warp, lane, sh_stats);
        my_v = p2p_ld128_nc(reinterpret_cast<const uint4*>(kv_tok + 4 * 1280) + tid);
        __syncthreads();
        if (warp == 0) {
            if (lane < 12) {
                s_stats[lane] = sh_stats[lane][0] + sh_stats[lane][1] + sh_stats[lane][2]
                              + sh_stats[lane][3] + sh_stats[lane][4];
            }
            __syncwarp();
        }
    }

    // Ring-bijection push with `step` as the outer loop (preserves contiguous PCIe WC bursts).
#pragma unroll 1
    for (int step = 1; step < P2P_MAX_RANKS; ++step) {
        if (!dead) {
            const int dst = (rank + step) % P2P_MAX_RANKS;
            uint8_t* peer_slot = static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst))
                + bank_off_bytes + sender_off_bytes;
            if (tid < 3) {
                uint4 sv = reinterpret_cast<const uint4*>(s_stats)[tid];
                p2p_st128_wt(reinterpret_cast<uint4*>(peer_slot) + static_cast<size_t>(tok) * 3 + tid, sv);
            }
            uint4* peer_v = reinterpret_cast<uint4*>(peer_slot + v_off_bytes)
                + static_cast<size_t>(tok) * 160;
            p2p_st128_wt(peer_v + tid, my_v);
        }
        if constexpr (SYNC_STEPS) {
            p2p_barrier_phase<true>(
                pt, step - 1, bank, epoch, n_ctas, step == P2P_MAX_RANKS - 1, !dead);
        } else if (step < P2P_MAX_RANKS - 1) {
            __syncthreads();
        }
    }
    if constexpr (!SYNC_STEPS) {
        p2p_barrier_phase<false>(pt, 0, bank, epoch, n_ctas, true, !dead);
    }

    if (dead) return;

    // Exact ascending rank-order 0+1+2+3 stats sum -> bit-identical gates on all 4 GPUs!
    if (warp == 0) {
        if (lane < 3) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int r = 0; r < P2P_MAX_RANKS; ++r) {
                float4 v;
                if (r == rank) {
                    v = reinterpret_cast<const float4*>(s_stats)[lane];
                } else {
                    const float4* peer_st = reinterpret_cast<const float4*>(
                        static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                        + static_cast<size_t>(r) * P2P_SLOT_BYTES);
                    v = p2p_ld128_f4_cs(peer_st + static_cast<size_t>(tok) * 3 + lane);
                }
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            reinterpret_cast<float4*>(s_sum)[lane] = acc;
        }
        __syncwarp();
        if (lane < 4) {
            const float th = s_sum[lane];
            const float tk = s_sum[4 + lane];
            const float td = s_sum[8 + lane];
            const float rstd = rsqrtf(th / 5120.0f + eps) * rsqrtf(tk / 5120.0f + eps);
            const float ndot = td * rstd * rsqrtf(5120.0f);
            const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate[lane] = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    const float4 gv = make_float4(s_gate[0], s_gate[1], s_gate[2], s_gate[3]);
    uint16_t* x_tok_base = x_hc + static_cast<size_t>(tok) * (4 * 5120);
#pragma unroll 1
    for (int r = 0; r < P2P_MAX_RANKS; ++r) {
        uint4 vv;
        if (r == rank) {
            vv = my_v;
        } else {
            const uint4* peer_v = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                + static_cast<size_t>(r) * P2P_SLOT_BYTES + v_off_bytes);
            vv = p2p_ld128_cs(peer_v + static_cast<size_t>(tok) * 160 + tid);
        }
        engram_sharded_apply_v_chunk<false>(x_tok_base, vv, gv, r, tid);
    }
}

template <bool SYNC_STEPS>
__global__ void __launch_bounds__(160, 4) p2p_engram_gate_sharded_multi_bf16_kernel(
    uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_proj_shard,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    const uint32_t* __restrict__ token_ids,
    uint32_t dead_token_id,
    P2pPeerTable pt,
    int n_tokens,
    int w_ctas,
    float eps) {
    const int tid = threadIdx.x;   // 0..159
    const int bid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rank = pt.rank;

    __shared__ uint64_t s_epoch;
    __shared__ float sh_stats[12][5];
    __shared__ alignas(16) float s_stats[12];
    __shared__ alignas(16) float s_sum[12];
    __shared__ alignas(16) float s_gate[4];

    if (tid == 0) s_epoch = pt.local_epoch[0] + 1ULL;
    __syncthreads();
    const uint64_t epoch = s_epoch;
    const int bank = static_cast<int>(epoch & 1ULL);
    const size_t bank_off_bytes = static_cast<size_t>(bank) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t sender_off_bytes = static_cast<size_t>(rank) * P2P_SLOT_BYTES;
    const size_t v_off_bytes = ((static_cast<size_t>(n_tokens) * 48ULL + 255ULL) & ~255ULL);

    // Phase 1a: ALL `n_ctas` (up to full GPU SM count) compute local partial stats at full GDDR7 BW!
    const int tok_start = (bid * n_tokens) / n_ctas;
    const int tok_end   = ((bid + 1) * n_tokens) / n_ctas;
    uint8_t* my_slot = static_cast<uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes + sender_off_bytes;
    float4* my_stats = reinterpret_cast<float4*>(my_slot);

    for (int tok = tok_start; tok < tok_end; ++tok) {
        if (token_ids != nullptr && __ldg(token_ids + tok) == dead_token_id) continue;
        const uint16_t* kv_tok = kv_proj_shard + static_cast<size_t>(tok) * 6400;
        engram_sharded_compute_local_stats(
            x_hc, kv_tok, q_weight, k_weight, tok, rank, tid, warp, lane, sh_stats);
        __syncthreads();
        if (warp == 0) {
            if (lane < 12) {
                s_stats[lane] = sh_stats[lane][0] + sh_stats[lane][1] + sh_stats[lane][2]
                              + sh_stats[lane][3] + sh_stats[lane][4];
            }
            __syncwarp();
            if (lane < 3) {
                my_stats[static_cast<size_t>(tok) * 3 + lane] =
                    reinterpret_cast<const float4*>(s_stats)[lane];
            }
        }
        __syncthreads();
    }

    // Local GPU-scope barrier (`phase = 3`) before the `w_ctas` P2P writers read all `my_stats`.
    // Every CTA already read `pt.local_epoch[0]` above, so `w_ctas` cannot bump `local_epoch`
    // before all `n_ctas` CTAs have arrived here.
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    const int local_flag_idx = (3 * P2P_BANKS + bank) * P2P_MAX_RANKS + rank;
    if (tid == 0) {
        uint32_t old = (n_ctas == 1) ? 0u : p2p_atom_sys_add(&pt.local_done[3], 1u);
        if (old == static_cast<uint32_t>(n_ctas - 1)) {
            if (n_ctas > 1) pt.local_done[3] = 0u;
            p2p_st_release_sys(p2p_select_arrived(pt, rank) + local_flag_idx, epoch);
        }
    }

    // Phase 1b: Exactly `w_ctas` (16 for SYNC_STEPS, 48 for 1bar) push giant contiguous PCIe WC bursts!
    constexpr int FINAL_PHASE = SYNC_STEPS ? (P2P_MAX_RANKS - 2) : 0;
    if (bid < w_ctas) {
        if (tid == 0) {
            const uint64_t* local_flag = p2p_select_arrived(pt, rank) + local_flag_idx;
            while (static_cast<int64_t>(p2p_ld_acquire_sys(local_flag) - epoch) < 0) {}
        }
        __syncthreads();

        const int w_tok_start = (bid * n_tokens) / w_ctas;
        const int w_tok_end   = ((bid + 1) * n_tokens) / w_ctas;
        const uint4* local_stats_u4 = reinterpret_cast<const uint4*>(my_slot);
        const int s_start = w_tok_start * 3;
        const int s_end   = w_tok_end * 3;
#pragma unroll 1
        for (int step = 1; step < P2P_MAX_RANKS; ++step) {
            const int dst = (rank + step) % P2P_MAX_RANKS;
            uint8_t* peer_slot = static_cast<uint8_t*>(p2p_select_recv_buf(pt, dst))
                + bank_off_bytes + sender_off_bytes;
            uint4* peer_stats = reinterpret_cast<uint4*>(peer_slot);
            uint4* peer_v = reinterpret_cast<uint4*>(peer_slot + v_off_bytes);

            if (token_ids == nullptr) {
                for (int i = s_start + tid; i < s_end; i += 160) {
                    p2p_st128_wt(peer_stats + i, local_stats_u4[i]);
                }
            } else {
                for (int i = s_start + tid; i < s_end; i += 160) {
                    if (__ldg(token_ids + (i / 3)) != dead_token_id) {
                        p2p_st128_wt(peer_stats + i, local_stats_u4[i]);
                    }
                }
            }
            for (int tok = w_tok_start; tok < w_tok_end; ++tok) {
                if (token_ids != nullptr && __ldg(token_ids + tok) == dead_token_id) continue;
                const uint4* val4 = reinterpret_cast<const uint4*>(
                    kv_proj_shard + static_cast<size_t>(tok) * 6400 + 4 * 1280);
                uint4 v = SYNC_STEPS ? p2p_ld128_cs(val4 + tid) : p2p_ld128_nc(val4 + tid);
                p2p_st128_wt(peer_v + static_cast<size_t>(tok) * 160 + tid, v);
            }

            if constexpr (SYNC_STEPS) {
                p2p_barrier_phase<true>(
                    pt, step - 1, bank, epoch, w_ctas, step == P2P_MAX_RANKS - 1, true);
            } else if (step < P2P_MAX_RANKS - 1) {
                __syncthreads();
            }
        }
        if constexpr (!SYNC_STEPS) {
            p2p_barrier_phase<false>(pt, 0, bank, epoch, w_ctas, true, true);
        }
    } else {
        // Non-writer CTAs wait directly for all 4 GPUs to finish Phase 1b!
        p2p_barrier_wait<SYNC_STEPS>(pt, FINAL_PHASE, bank, epoch);
    }

    // Phase 2: ALL `n_ctas` (up to 188 SMs) run exact rank-ordered 0+1+2+3 stats + V-only x_hc update!
    for (int tok = tok_start; tok < tok_end; ++tok) {
        if (token_ids != nullptr && __ldg(token_ids + tok) == dead_token_id) continue;
        if (warp == 0) {
            if (lane < 3) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < P2P_MAX_RANKS; ++r) {
                    float4 v;
                    if (r == rank) {
                        v = my_stats[static_cast<size_t>(tok) * 3 + lane];
                    } else {
                        const float4* peer_st = reinterpret_cast<const float4*>(
                            static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                            + static_cast<size_t>(r) * P2P_SLOT_BYTES);
                        v = p2p_ld128_f4_cs(peer_st + static_cast<size_t>(tok) * 3 + lane);
                    }
                    acc.x += v.x;
                    acc.y += v.y;
                    acc.z += v.z;
                    acc.w += v.w;
                }
                reinterpret_cast<float4*>(s_sum)[lane] = acc;
            }
            __syncwarp();
            if (lane < 4) {
                const float th = s_sum[lane];
                const float tk = s_sum[4 + lane];
                const float td = s_sum[8 + lane];
                const float rstd = rsqrtf(th / 5120.0f + eps) * rsqrtf(tk / 5120.0f + eps);
                const float ndot = td * rstd * rsqrtf(5120.0f);
                const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
                s_gate[lane] = 1.0f / (1.0f + expf(-signed_sqrt));
            }
        }
        __syncthreads();
        const float4 gv = make_float4(s_gate[0], s_gate[1], s_gate[2], s_gate[3]);
        __syncthreads();

        uint16_t* x_tok_base = x_hc + static_cast<size_t>(tok) * (4 * 5120);
        const uint4* local_val4 = reinterpret_cast<const uint4*>(
            kv_proj_shard + static_cast<size_t>(tok) * 6400 + 4 * 1280);
#pragma unroll 1
        for (int r = 0; r < P2P_MAX_RANKS; ++r) {
            uint4 vv;
            if (r == rank) {
                vv = p2p_ld128_cs(local_val4 + tid);
            } else {
                const uint4* peer_v = reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(p2p_select_recv_buf(pt, rank)) + bank_off_bytes
                    + static_cast<size_t>(r) * P2P_SLOT_BYTES + v_off_bytes);
                vv = p2p_ld128_cs(peer_v + static_cast<size_t>(tok) * 160 + tid);
            }
            engram_sharded_apply_v_chunk<SYNC_STEPS>(x_tok_base, vv, gv, r, tid);
        }
    }
}

static void p2p_free_context(P2pContext& ctx) {
    if (ctx.initialized) {
        for (int r = 0; r < ctx.world_size && r < P2P_MAX_RANKS; ++r) {
            if (ctx.device_ids[r] >= 0 && cudaSetDevice(ctx.device_ids[r]) == cudaSuccess) {
                cudaDeviceSynchronize();
            }
        }
    }
    for (int r = 0; r < P2P_MAX_RANKS; ++r) {
        const bool has_alloc = (ctx.recv_buf[r] != nullptr)
            || (ctx.arrived[r] != nullptr)
            || (ctx.local_done[r] != nullptr)
            || (ctx.local_epoch[r] != nullptr);
        if (has_alloc) {
            if (ctx.device_ids[r] >= 0) {
                cudaSetDevice(ctx.device_ids[r]);
            }
            if (ctx.recv_buf[r] != nullptr) {
                cudaFree(ctx.recv_buf[r]);
                ctx.recv_buf[r] = nullptr;
            }
            if (ctx.arrived[r] != nullptr) {
                cudaFree(ctx.arrived[r]);
                ctx.arrived[r] = nullptr;
            }
            if (ctx.local_done[r] != nullptr) {
                cudaFree(ctx.local_done[r]);
                ctx.local_done[r] = nullptr;
            }
            if (ctx.local_epoch[r] != nullptr) {
                cudaFree(ctx.local_epoch[r]);
                ctx.local_epoch[r] = nullptr;
            }
        }
        ctx.device_ids[r] = -1;
    }
    ctx.world_size = 0;
    ctx.sm_count = P2P_SYNC_CTAS;
    ctx.initialized = false;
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

    int prev_dev = -1;
    const bool has_prev_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);

    // Validate every device and peer-access edge BEFORE tearing down any prior `g_p2p`
    // context so an invalid re-init preserves the working prior context.
    for (int i = 0; i < world_size; ++i) {
        cudaError_t err = cudaSetDevice(device_ids[i]);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            if (has_prev_dev) cudaSetDevice(prev_dev);
            return static_cast<int>(err);
        }
        for (int j = 0; j < world_size; ++j) {
            if (i == j) continue;
            int can = 0;
            err = cudaDeviceCanAccessPeer(&can, device_ids[i], device_ids[j]);
            if (err != cudaSuccess || !can) {
                if (err != cudaSuccess) (void)cudaGetLastError();
                if (has_prev_dev) cudaSetDevice(prev_dev);
                return -301;
            }
            err = cudaDeviceEnablePeerAccess(device_ids[j], 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
                if (has_prev_dev) cudaSetDevice(prev_dev);
                return static_cast<int>(err);
            }
            if (err == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        }
    }

    if (g_p2p.initialized) {
        p2p_free_context(g_p2p);
    }

    // Allocate symmetric staging slabs & sync flags on each GPU (336 MiB/GPU)
    const size_t total_recv_bytes =
        static_cast<size_t>(P2P_BANKS) * P2P_MAX_RANKS * P2P_SLOT_BYTES;
    const size_t flag_bytes =
        static_cast<size_t>(P2P_MAX_PHASES) * P2P_BANKS * P2P_MAX_RANKS * sizeof(uint64_t);
    const size_t done_bytes = static_cast<size_t>(P2P_MAX_PHASES) * sizeof(uint32_t);

    P2pContext next{};
    int min_sm_count = 1024;
    cudaError_t alloc_err = cudaSuccess;
    for (int i = 0; i < world_size; ++i) {
        alloc_err = cudaSetDevice(device_ids[i]);
        if (alloc_err != cudaSuccess) break;
        next.device_ids[i] = device_ids[i];
        int sc = P2P_SYNC_CTAS;
        if (cudaDeviceGetAttribute(&sc, cudaDevAttrMultiProcessorCount, device_ids[i]) == cudaSuccess
            && sc > 0 && sc < min_sm_count) {
            min_sm_count = sc;
        }
        alloc_err = cudaMalloc(&next.recv_buf[i], total_recv_bytes);
        if (alloc_err != cudaSuccess) {
            next.recv_buf[i] = nullptr;
            break;
        }
        alloc_err = cudaMalloc(&next.arrived[i], flag_bytes);
        if (alloc_err != cudaSuccess) {
            next.arrived[i] = nullptr;
            break;
        }
        alloc_err = cudaMalloc(&next.local_done[i], done_bytes);
        if (alloc_err != cudaSuccess) {
            next.local_done[i] = nullptr;
            break;
        }
        alloc_err = cudaMalloc(&next.local_epoch[i], sizeof(uint64_t));
        if (alloc_err != cudaSuccess) {
            next.local_epoch[i] = nullptr;
            break;
        }

        alloc_err = cudaMemset(next.arrived[i], 0, flag_bytes);
        if (alloc_err != cudaSuccess) break;
        alloc_err = cudaMemset(next.local_done[i], 0, done_bytes);
        if (alloc_err != cudaSuccess) break;
        alloc_err = cudaMemset(next.local_epoch[i], 0, sizeof(uint64_t));
        if (alloc_err != cudaSuccess) break;
        alloc_err = cudaDeviceSynchronize();
        if (alloc_err != cudaSuccess) break;
    }

    if (alloc_err != cudaSuccess) {
        p2p_free_context(next);
        if (has_prev_dev) cudaSetDevice(prev_dev);
        return static_cast<int>(alloc_err);
    }

    if (const char* env = getenv("DS_P2P_ONESHOT_MAX_BYTES")) {
        size_t v = static_cast<size_t>(strtoull(env, nullptr, 10));
        if (v >= 4096) g_p2p_oneshot_max_bytes = (v <= P2P_SLOT_BYTES) ? v : P2P_SLOT_BYTES;
    }
    if (const char* env = getenv("DS_P2P_SYNC_STEP_MIN_BYTES")) {
        size_t v = static_cast<size_t>(strtoull(env, nullptr, 10));
        g_p2p_sync_step_min_bytes = v;
    }
    if (const char* env = getenv("DS_P2P_GATHER_STAGGER_MIN_BYTES")) {
        size_t v = static_cast<size_t>(strtoull(env, nullptr, 10));
        g_p2p_gather_stagger_min_bytes = v;
    }

    next.world_size = world_size;
    next.sm_count = (min_sm_count < 1024) ? min_sm_count : P2P_SYNC_CTAS;
    next.initialized = true;
    g_p2p = next;
    if (has_prev_dev) cudaSetDevice(prev_dev);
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
    int all_slots,
    ds_stream_t stream) {
    if (m <= 0 || hidden_dim <= 0) return 0;
    const bool all = (all_slots != 0);
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size || topk < 0
        || (hidden_dim & 7) != 0 || shared_bf16 == nullptr || out_bf16 == nullptr
        || (topk > 0 && (moe_partials_f32 == nullptr || (!all && moe_indices == nullptr)))) {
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
        if (all) {
            p2p_combine_bf16_moe_partials_ws1_kernel<true><<<blocks, 256, 0, st>>>(
                shared_bf16, moe_partials_f32, moe_indices, out_bf16, n8, hidden_dim >> 3, topk);
        } else {
            p2p_combine_bf16_moe_partials_ws1_kernel<false><<<blocks, 256, 0, st>>>(
                shared_bf16, moe_partials_f32, moe_indices, out_bf16, n8, hidden_dim >> 3, topk);
        }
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
        if (all) {
            p2p_allreduce_oneshot_bf16_moe_partials_kernel<true><<<ctas, 256, 0, st>>>(
                shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
        } else {
            p2p_allreduce_oneshot_bf16_moe_partials_kernel<false><<<ctas, 256, 0, st>>>(
                shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
        }
    } else {
        int slice8 = (n8 + g_p2p.world_size - 1) / g_p2p.world_size;
        if (static_cast<size_t>(slice8) * sizeof(uint4) > (P2P_SLOT_BYTES >> 1)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (bytes >= g_p2p_sync_step_min_bytes) {
            int ctas = max(1, min(P2P_SYNC_CTAS, (slice8 + 255) / 256));
            if (all) {
                p2p_allreduce_twoshot_bf16_moe_partials_kernel<true, true><<<ctas, 256, 0, st>>>(
                    shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
            } else {
                p2p_allreduce_twoshot_bf16_moe_partials_kernel<true, false><<<ctas, 256, 0, st>>>(
                    shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
            }
        } else {
            int ctas = max(1, min(P2P_MAX_CTAS, (slice8 + 255) / 256));
            if (all) {
                p2p_allreduce_twoshot_bf16_moe_partials_kernel<false, true><<<ctas, 256, 0, st>>>(
                    shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
            } else {
                p2p_allreduce_twoshot_bf16_moe_partials_kernel<false, false><<<ctas, 256, 0, st>>>(
                    shared_bf16, moe_partials_f32, moe_indices, out_bf16, pt, n_elems, hidden_dim, topk);
            }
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
    int all_slots,
    ds_stream_t stream) {
    if (m <= 0 || hidden_dim <= 0) return 0;
    const bool all = (all_slots != 0);
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size || topk < 0
        || (hidden_dim & 3) != 0 || out_f32 == nullptr
        || (topk > 0 && (moe_partials_f32 == nullptr || (!all && moe_indices == nullptr)))) {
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
        if (all) {
            p2p_sum_f32_moe_partials_ws1_kernel<true><<<blocks, 256, 0, st>>>(
                moe_partials_f32, moe_indices, out_f32, n4, hidden_dim >> 2, topk);
        } else {
            p2p_sum_f32_moe_partials_ws1_kernel<false><<<blocks, 256, 0, st>>>(
                moe_partials_f32, moe_indices, out_f32, n4, hidden_dim >> 2, topk);
        }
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
        if (all) {
            p2p_allreduce_twoshot_f32_moe_partials_kernel<true, true><<<ctas, 256, 0, st>>>(
                moe_partials_f32, moe_indices, out_f32, pt, n_elems, hidden_dim, topk);
        } else {
            p2p_allreduce_twoshot_f32_moe_partials_kernel<true, false><<<ctas, 256, 0, st>>>(
                moe_partials_f32, moe_indices, out_f32, pt, n_elems, hidden_dim, topk);
        }
    } else {
        int ctas = max(1, min(P2P_MAX_CTAS, (slice4 + 255) / 256));
        if (all) {
            p2p_allreduce_twoshot_f32_moe_partials_kernel<false, true><<<ctas, 256, 0, st>>>(
                moe_partials_f32, moe_indices, out_f32, pt, n_elems, hidden_dim, topk);
        } else {
            p2p_allreduce_twoshot_f32_moe_partials_kernel<false, false><<<ctas, 256, 0, st>>>(
                moe_partials_f32, moe_indices, out_f32, pt, n_elems, hidden_dim, topk);
        }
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

int ds_p2p_gather_logits_rank0_mode_f32(
    int rank,
    const float* local_logits,
    float* full_logits_out,
    int m,
    int local_vocab,
    int stagger_mode,
    ds_stream_t stream) {
    if (m <= 0 || local_vocab <= 0 || (local_vocab & 3) != 0 || local_logits == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (static_cast<size_t>(local_vocab) * sizeof(float) > P2P_SLOT_BYTES) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rank == 0 && full_logits_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (g_p2p.world_size == 1) {
        if (local_logits != full_logits_out) {
            return static_cast<int>(cudaMemcpyAsync(
                full_logits_out, local_logits,
                static_cast<size_t>(m) * static_cast<size_t>(local_vocab) * sizeof(float),
                cudaMemcpyDeviceToDevice, st));
        }
        return 0;
    }
    // Enforce 16-byte alignment (for uint4 loads/stores) and disjoint byte intervals on Rank 0 (__restrict__).
    if ((reinterpret_cast<uintptr_t>(local_logits) & 15ULL) != 0ULL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rank == 0) {
        const uintptr_t local_begin = reinterpret_cast<uintptr_t>(local_logits);
        const uintptr_t full_begin = reinterpret_cast<uintptr_t>(full_logits_out);
        if ((full_begin & 15ULL) != 0ULL) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const size_t local_bytes =
            static_cast<size_t>(m) * static_cast<size_t>(local_vocab) * sizeof(float);
        const size_t full_bytes = local_bytes * static_cast<size_t>(g_p2p.world_size);
        if (local_begin > UINTPTR_MAX - local_bytes || full_begin > UINTPTR_MAX - full_bytes) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const uintptr_t local_end = local_begin + local_bytes;
        const uintptr_t full_end = full_begin + full_bytes;
        if (!(local_end <= full_begin || full_end <= local_begin)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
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
    const int max_rows = max(1, static_cast<int>(P2P_SLOT_BYTES / (static_cast<size_t>(local_vocab) * sizeof(float))));
    const int full_vocab = local_vocab * g_p2p.world_size;
    int row_off = 0;
    while (row_off < m) {
        const int chunk_m = min(m - row_off, max_rows);
        const int n4 = (chunk_m * local_vocab) >> 2;
        const size_t per_rank_bytes =
            static_cast<size_t>(chunk_m) * static_cast<size_t>(local_vocab) * sizeof(float);
        const bool use_stagger = (stagger_mode > 0)
            || (stagger_mode < 0 && per_rank_bytes >= g_p2p_gather_stagger_min_bytes);
        const float* chunk_in = local_logits + static_cast<size_t>(row_off) * local_vocab;
        float* chunk_out = (rank == 0)
            ? (full_logits_out + static_cast<size_t>(row_off) * full_vocab)
            : nullptr;
        if (use_stagger) {
            const int ctas = max(1, min(P2P_SYNC_CTAS, (n4 + 255) / 256));
            p2p_gather_logits_rank0_f32_kernel<true><<<ctas, 256, 0, st>>>(
                chunk_in, chunk_out, pt, chunk_m, local_vocab);
        } else {
            const int ctas = max(1, min(P2P_MAX_CTAS, (n4 + 255) / 256));
            p2p_gather_logits_rank0_f32_kernel<false><<<ctas, 256, 0, st>>>(
                chunk_in, chunk_out, pt, chunk_m, local_vocab);
        }
        row_off += chunk_m;
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_p2p_gather_logits_rank0_f32(
    int rank,
    const float* local_logits,
    float* full_logits_out,
    int m,
    int local_vocab,
    ds_stream_t stream) {
    return ds_p2p_gather_logits_rank0_mode_f32(
        rank, local_logits, full_logits_out, m, local_vocab, -1, stream);
}

int ds_p2p_broadcast_u32_from_rank0(
    int rank,
    uint32_t* buf,
    int n,
    ds_stream_t stream) {
    if (n <= 0 || buf == nullptr
        || static_cast<size_t>(n) * sizeof(uint32_t) > P2P_SLOT_BYTES) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!g_p2p.initialized || rank < 0 || rank >= g_p2p.world_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (g_p2p.world_size == 1) {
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
    const int threads = (n <= 32) ? 32 : 256;
    p2p_broadcast_u32_from_rank0_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        buf, pt, n);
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

int ds_p2p_allreduce_bf16_hc_post_pre_rmsnorm_5120(
    int rank,
    const uint16_t* in_bf16,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int out_extra,
    float eps,
    ds_stream_t stream) {
    return launch_p2p_allreduce_hc_5120<false, false>(
        rank, in_bf16, nullptr, nullptr, residual, post_mix, comb_mix, out_hc,
        next_pre_mix, norm_weight, out_norm, n_tokens, 0, out_extra, eps, stream);
}

int ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
    int rank,
    const uint16_t* shared_bf16,
    const float* moe_partials_f32,
    const int32_t* moe_indices,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int topk,
    int all_slots,
    int out_extra,
    float eps,
    ds_stream_t stream) {
    if (all_slots != 0) {
        return launch_p2p_allreduce_hc_5120<true, true>(
            rank, shared_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, n_tokens, topk, out_extra, eps, stream);
    }
    return launch_p2p_allreduce_hc_5120<true, false>(
        rank, shared_bf16, moe_partials_f32, moe_indices, residual, post_mix, comb_mix, out_hc,
        next_pre_mix, norm_weight, out_norm, n_tokens, topk, out_extra, eps, stream);
}

int ds_p2p_engram_gate_sharded_mode_bf16(
    int rank,
    uint16_t* x_hc,
    const uint16_t* kv_proj_shard,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    const uint32_t* token_ids,
    uint32_t dead_token_id,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    int sync_mode,
    ds_stream_t stream) {
    if (!g_p2p.initialized || g_p2p.world_size != P2P_MAX_RANKS
        || rank < 0 || rank >= g_p2p.world_size
        || n_tokens <= 0 || dim != 5120 || hc_mult != 4
        || x_hc == nullptr || kv_proj_shard == nullptr
        || q_weight == nullptr || k_weight == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (((reinterpret_cast<uintptr_t>(x_hc)
          | reinterpret_cast<uintptr_t>(kv_proj_shard)
          | reinterpret_cast<uintptr_t>(q_weight)
          | reinterpret_cast<uintptr_t>(k_weight)) & 15ULL) != 0ULL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    P2pPeerTable pt{};
    for (int i = 0; i < P2P_MAX_RANKS; ++i) {
        pt.recv_buf[i] = g_p2p.recv_buf[i];
        pt.arrived[i]  = g_p2p.arrived[i];
    }
    pt.local_done  = g_p2p.local_done[rank];
    pt.local_epoch = g_p2p.local_epoch[rank];
    pt.rank = rank;
    pt.world_size = P2P_MAX_RANKS;

    auto st = static_cast<cudaStream_t>(stream);
    static constexpr int ENGRAM_MAX_CHUNK_TOKS =
        static_cast<int>((P2P_SLOT_BYTES - 256ULL) / 2608ULL);

    int off = 0;
    while (off < n_tokens) {
        const int chunk = min(n_tokens - off, ENGRAM_MAX_CHUNK_TOKS);
        uint16_t* chunk_x = x_hc + static_cast<size_t>(off) * (4 * 5120);
        const uint16_t* chunk_kv = kv_proj_shard + static_cast<size_t>(off) * 6400;
        const uint32_t* chunk_tids = (token_ids != nullptr) ? (token_ids + off) : nullptr;
        const size_t per_rank_bytes = static_cast<size_t>(chunk) * 2608ULL;
        const bool use_sync_steps = (sync_mode > 0)
            || (sync_mode < 0 && per_rank_bytes >= P2P_ENGRAM_SYNC_STEP_MIN_BYTES);

        if (use_sync_steps) {
            if (chunk <= P2P_SYNC_CTAS) {
                p2p_engram_gate_sharded_small_bf16_kernel<true><<<chunk, 160, 0, st>>>(
                    chunk_x, chunk_kv, q_weight, k_weight, chunk_tids, dead_token_id,
                    pt, chunk, eps);
            } else {
                const int n_ctas = min(chunk, max(P2P_SYNC_CTAS, g_p2p.sm_count));
                const int w_ctas = min(n_ctas, P2P_SYNC_CTAS);
                p2p_engram_gate_sharded_multi_bf16_kernel<true><<<n_ctas, 160, 0, st>>>(
                    chunk_x, chunk_kv, q_weight, k_weight, chunk_tids, dead_token_id,
                    pt, chunk, w_ctas, eps);
            }
        } else {
            if (chunk <= P2P_MAX_CTAS) {
                p2p_engram_gate_sharded_small_bf16_kernel<false><<<chunk, 160, 0, st>>>(
                    chunk_x, chunk_kv, q_weight, k_weight, chunk_tids, dead_token_id,
                    pt, chunk, eps);
            } else {
                const int n_ctas = min(chunk, max(P2P_MAX_CTAS, g_p2p.sm_count));
                const int w_ctas = min(n_ctas, P2P_MAX_CTAS);
                p2p_engram_gate_sharded_multi_bf16_kernel<false><<<n_ctas, 160, 0, st>>>(
                    chunk_x, chunk_kv, q_weight, k_weight, chunk_tids, dead_token_id,
                    pt, chunk, w_ctas, eps);
            }
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        off += chunk;
    }
    return 0;
}

int ds_p2p_engram_gate_sharded_bf16(
    int rank,
    uint16_t* x_hc,
    const uint16_t* kv_proj_shard,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    const uint32_t* token_ids,
    uint32_t dead_token_id,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    return ds_p2p_engram_gate_sharded_mode_bf16(
        rank, x_hc, kv_proj_shard, q_weight, k_weight, token_ids, dead_token_id,
        n_tokens, dim, hc_mult, eps, -1, stream);
}

int ds_cuda_set_device(int device_id) {
    return static_cast<int>(cudaSetDevice(device_id));
}

int ds_cuda_get_device_count(int* out_count) {
    return static_cast<int>(cudaGetDeviceCount(out_count));
}

} // extern "C"
