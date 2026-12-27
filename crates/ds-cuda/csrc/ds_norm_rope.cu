#include "ds_common.cuh"
#include "ds_kernels.h"

#include <stdio.h>
#include <string.h>
#include <atomic>
#include <mutex>

// GPU-first-touch zeroing of hot ATS KV/RoPE ranges so GB300 ATS places hot pages
// directly in 5 TB/s HBM3e (NUMA Node 1) while overflow [N..1M] stays demand-paged on Grace!
__global__ void zero_u16_strided_kernel(
    uint16_t* __restrict__ base,
    size_t slot_stride,
    size_t touch_elems) {
    int slot = blockIdx.y;
    uint4* dst4 = reinterpret_cast<uint4*>(base + static_cast<size_t>(slot) * slot_stride);
    size_t n8 = touch_elems >> 3;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst4[i] = z;
    }
}

__global__ void zero_u8_strided_kernel(
    uint8_t* __restrict__ ptr,
    size_t stride_elems,
    size_t fill_elems) {
    int row = blockIdx.y;
    uint8_t* row_ptr = ptr + static_cast<size_t>(row) * stride_elems;
    uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    size_t head = (16u - (addr & 15u)) & 15u;
    if (head > fill_elems) head = fill_elems;
    if (blockIdx.x == 0 && threadIdx.x < head) {
        row_ptr[threadIdx.x] = 0u;
    }
    size_t rem = fill_elems - head;
    size_t n16 = rem >> 4;
    uint4* dst4 = reinterpret_cast<uint4*>(row_ptr + head);
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n16;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst4[i] = z;
    }
    size_t tail_off = head + (n16 << 4);
    size_t tail = fill_elems - tail_off;
    if (blockIdx.x == 0 && threadIdx.x < tail) {
        row_ptr[tail_off + threadIdx.x] = 0u;
    }
}

extern "C" {

int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        return err == cudaSuccess ? -1 : static_cast<int>(err);
    }

    int chosen = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        // Strict hardware fit: bind NVIDIA Blackwell workstation SM 12.0 (RTX PRO 6000 Blackwell).
        if (prop.major == 12 && prop.minor == 0) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        return -2; // SM 12.0 Blackwell GPU not visible (check CUDA_VISIBLE_DEVICES)
    }

    err = cudaSetDevice(chosen);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_device_id) *out_device_id = chosen;
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    return static_cast<int>(cudaMemGetInfo(out_free_bytes, out_total_bytes));
}

int ds_cuda_malloc(void** ptr, size_t bytes) {
    return static_cast<int>(cudaMalloc(ptr, bytes));
}

int ds_cuda_free(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes) {
    // Zero-copy portable mapped pinned host memory directly addressable by all SM120 GPUs over PCIe UVA.
    return static_cast<int>(cudaHostAlloc(ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
}

int ds_cuda_free_uva_pinned(void* ptr) {
    return static_cast<int>(cudaFreeHost(ptr));
}

int ds_cuda_malloc_managed(void** ptr, size_t bytes) {
    // Demand-paged CUDA Unified Memory for SM120 (replaces GB300 ATS anonymous mmap).
    return static_cast<int>(cudaMallocManaged(ptr, bytes, cudaMemAttachGlobal));
}

int ds_cuda_free_managed(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int ds_cuda_advise_cpu_preferred(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeHost;
    loc.id = 0;
    return static_cast<int>(cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, loc));
}

int ds_cuda_discard_managed_batch(void** ptrs, size_t* sizes, size_t count, ds_stream_t stream) {
    if (!ptrs || !sizes || count == 0) return 0;
    if (!stream) return static_cast<int>(cudaErrorInvalidValue);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    // Stream-ordered UVM discard: frees backing GDDR7/host pages for dead KV ranges without
    // PCIe migration overhead. Requires a non-NULL stream.
    return static_cast<int>(
        cudaMemDiscardBatchAsync(ptrs, sizes, count, 0ULL, static_cast<cudaStream_t>(stream)));
#else
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_default(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(cudaMemsetAsync(dst, val, bytes, static_cast<cudaStream_t>(stream)));
}

int ds_zero_u16_strided(
    uint16_t* base,
    size_t slot_stride,
    size_t touch_elems,
    int n_slots,
    ds_stream_t stream) {
    if (n_slots <= 0 || touch_elems < 8) return 0;
    dim3 grid(256, n_slots);
    zero_u16_strided_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        base, slot_stride, touch_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_zero_u8_strided(
    uint8_t* ptr,
    size_t stride_elems,
    size_t fill_elems,
    int n_rows,
    ds_stream_t stream) {
    if (n_rows <= 0 || fill_elems == 0 || ptr == nullptr) return 0;
    size_t blocks_x = (fill_elems + 4095) >> 12;
    if (blocks_x < 1) blocks_x = 1;
    if (blocks_x > 256) blocks_x = 256;
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(n_rows));
    zero_u8_strided_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ptr, stride_elems, fill_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_stream_create(ds_stream_t* out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_create_priority(ds_stream_t* out_stream, int high_priority) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    int prio = high_priority ? greatest : least;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_destroy(ds_stream_t stream) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_sync(ds_stream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_query(ds_stream_t stream) {
    cudaError_t err = cudaStreamQuery(static_cast<cudaStream_t>(stream));
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    return -static_cast<int>(err);
}

__global__ void wait_uva_flag_u32_kernel(
    const uint32_t* __restrict__ flag_ptr,
    const uint32_t* __restrict__ expected_ptr) {
    uint32_t exp = 0;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(exp) : "l"(expected_ptr));
    while (true) {
        uint32_t cur = 0;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(flag_ptr));
        if (cur == exp) break;
        __nanosleep(64);
    }
}

int ds_wait_uva_flag_u32(
    const uint32_t* flag_ptr,
    const uint32_t* expected_ptr,
    ds_stream_t stream) {
    wait_uva_flag_u32_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(flag_ptr, expected_ptr);
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_device_sync(void) {
    return static_cast<int>(cudaDeviceSynchronize());
}

const char* ds_cuda_last_error_str(void) {
    return cudaGetErrorString(cudaGetLastError());
}

int ds_cuda_event_create(ds_event_t* out_ev) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err == cudaSuccess) *out_ev = static_cast<ds_event_t>(ev);
    return static_cast<int>(err);
}

int ds_cuda_event_destroy(ds_event_t ev) {
    if (!ev) return 0;
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_event_record(ds_event_t ev, ds_stream_t stream) {
    return static_cast<int>(
        cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_event_query(ds_event_t ev) {
    cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(ev));
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    return -static_cast<int>(err);
}

int ds_cuda_event_sync(ds_event_t ev) {
    return static_cast<int>(cudaEventSynchronize(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_stream_wait_event(ds_stream_t stream, ds_event_t ev) {
    return static_cast<int>(
        cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(ev), 0));
}

int ds_cuda_graph_begin_capture(ds_stream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
}

int ds_cuda_graph_end_capture(ds_stream_t stream, ds_graph_exec_t* out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        return static_cast<int>(err);
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
        }
        return static_cast<int>(err);
    }
    *out_exec = static_cast<ds_graph_exec_t>(exec);
    return 0;
}

int ds_cuda_graph_abort_capture(ds_stream_t stream) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (graph != nullptr) {
        cudaGraphDestroy(graph);
    }
    if (err != cudaSuccess) {
        // Drain any sticky thread-local capture error (e.g. cudaErrorStreamCaptureInvalidated)
        // so subsequent kernel launches on this thread are never poisoned.
        (void)cudaGetLastError();
    }
    return static_cast<int>(err);
}

int ds_cuda_graph_launch(ds_graph_exec_t exec, ds_stream_t stream) {
    return static_cast<int>(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_graph_destroy(ds_graph_exec_t exec) {
    if (!exec) return 0;
    return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

} // extern "C"

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------

// Vectorized 128-bit PCIe UVA embedding gather + 4-stream HC expand (`dim % 8 == 0`, `hc_mult == 4`).
// Uses 16-byte `uint4` coalesced reads (512 B/warp PCIe bursts vs 2 B scalar) and streaming
// non-L2-polluting stores (`st.global.cs.v4.u32`) for large prefill (`STREAMING_STORE == true`).
template <bool STREAMING_STORE>
__global__ void embed_expand_hc_vec8_kernel(
    const uint32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ embed_weight,
    uint16_t* __restrict__ out_hc,
    int dim8) {
    const int tok = blockIdx.x;
    const uint32_t tid = __ldg(token_ids + tok);
    const uint4* src4 = reinterpret_cast<const uint4*>(
        embed_weight + static_cast<size_t>(tid) * (static_cast<size_t>(dim8) * 8));
    uint4* dst4 = reinterpret_cast<uint4*>(
        out_hc + static_cast<size_t>(tok) * (static_cast<size_t>(dim8) * 32));

    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        const uint4 v = __ldg(src4 + i);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4* dp = dst4 + static_cast<size_t>(c) * dim8 + i;
            if constexpr (STREAMING_STORE) {
                asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                             :: "l"(dp), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                             : "memory");
            } else {
                *dp = v;
            }
        }
    }
}

__global__ void embed_expand_hc_kernel(
    const uint32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ embed_weight,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult) {
    int tok = blockIdx.x;
    uint32_t tid = token_ids[tok];
    const uint16_t* src = embed_weight + static_cast<size_t>(tid) * dim;
    uint16_t* dst_base = out_hc + static_cast<size_t>(tok) * hc_mult * dim;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        uint16_t v = src[d];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc_mult) {
                dst_base[c * dim + d] = v;
            }
        }
    }
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    int in_stride,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    int dim,
    float eps) {
    int row = blockIdx.x;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * in_stride);
    const uint4* wr4 = reinterpret_cast<const uint4*>(weight);
    uint4* yr4 = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * dim);
    int dim8 = dim >> 3; // 8 BF16 per uint4 (5120 / 8 = 640)

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sum_sq = fmaf(f.x, f.x, sum_sq);
            sum_sq = fmaf(f.y, f.y, sum_sq);
        }
    }

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    float total = (threadIdx.x < n_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        uint4 wv = wr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 yv;
        __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            y2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        yr4[i] = yv;
    }
}

// Parallel Split-K=8 Zero-Atomic SM103 Hyper-Connections + 16-Lane Warp-Parallel Sinkhorn-20!
// Stage 1: Grid (24 * 8 = 192, n_tokens) saturates all 160 SM103 SMs even at B=1!
static constexpr int HC_K_SPLITS = 8;
static constexpr int HC_MAX_SPLITS = 32;
static float* g_hc_partials[DS_MAX_DEVS] = {};
static constexpr size_t HC_PARTIALS_CAP = 8192ULL * 25ULL * HC_MAX_SPLITS;

static inline float* get_hc_partials() {
    int d = ds_cur_dev();
    if (!g_hc_partials[d]) {
        cudaMalloc(&g_hc_partials[d], HC_PARTIALS_CAP * sizeof(float));
    }
    return g_hc_partials[d];
}

__global__ void hc_mixes_dot_splitk_kernel(
    const uint16_t* __restrict__ x_hc, // [N, hc_dim]
    const float* __restrict__ hc_fn,   // [24, hc_dim]
    float* __restrict__ partials,      // [N, 24, HC_K_SPLITS]
    int hc_dim,
    int hc_mult) {
    int row = blockIdx.x / HC_K_SPLITS;
    int split = blockIdx.x % HC_K_SPLITS;
    int tok = blockIdx.y;
    int mix_hc = (2 + hc_mult) * hc_mult;
    if (row >= mix_hc) return;

    int hc_dim8 = hc_dim >> 3;
    int chunk = (hc_dim8 + HC_K_SPLITS - 1) / HC_K_SPLITS;
    int start = split * chunk;
    int end = min(start + chunk, hc_dim8);

    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(row) * hc_dim);

    float acc = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint4 xv = __ldg(x4 + i);
        float4 f0 = fn4[i * 2];
        float4 f1 = fn4[i * 2 + 1];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 a0 = __bfloat1622float2(x2[0]);
        float2 a1 = __bfloat1622float2(x2[1]);
        float2 a2 = __bfloat1622float2(x2[2]);
        float2 a3 = __bfloat1622float2(x2[3]);
        acc = fmaf(a0.x, f0.x, acc);
        acc = fmaf(a0.y, f0.y, acc);
        acc = fmaf(a1.x, f0.z, acc);
        acc = fmaf(a1.y, f0.w, acc);
        acc = fmaf(a2.x, f1.x, acc);
        acc = fmaf(a2.y, f1.y, acc);
        acc = fmaf(a3.x, f1.z, acc);
        acc = fmaf(a3.y, f1.w, acc);
    }

    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            partials[(static_cast<size_t>(tok) * mix_hc + row) * HC_K_SPLITS + split] = tot;
        }
    }
}

// Stage 2: Parallel rsqrt(mean(x_hc^2) + eps) + 16-Lane Warp-Shuffle Sinkhorn-20 (<0.2 us!)
__global__ void hc_sinkhorn_finalize_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int hc_dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int tok = blockIdx.x;
    int mix_hc = (2 + hc_mult) * hc_mult;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    int hc_dim8 = hc_dim >> 3;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < hc_dim8; i += blockDim.x) {
        uint4 xv = x4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }

    __shared__ float s_warp[8];
    __shared__ float s_mixes[24];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    if (threadIdx.x < mix_hc) {
        const float* pr = partials + (static_cast<size_t>(tok) * mix_hc + threadIdx.x) * HC_K_SPLITS;
        float s = 0.0f;
#pragma unroll
        for (int sp = 0; sp < HC_K_SPLITS; ++sp) s += pr[sp];
        s_mixes[threadIdx.x] = s;
    }
    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        float rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrtf(tot / static_cast<float>(hc_dim) + norm_eps), 0);

        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        // Lanes 0..3 compute pre; lanes 4..7 compute post
        if (lane < 4) {
            float p = s_mixes[lane] * rsqrt_val * sc0 + hc_base[lane];
            out_pre[static_cast<size_t>(tok) * hc_mult + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
        } else if (lane < 8) {
            int j = lane - 4;
            float q = s_mixes[4 + j] * rsqrt_val * sc1 + hc_base[4 + j];
            out_post[static_cast<size_t>(tok) * hc_mult + j] = 2.0f / (1.0f + expf(-q));
        }

        // Lanes 0..15 execute 4x4 Sinkhorn-20 completely in parallel via warp butterfly shuffles!
        // j = lane >> 2 (row 0..3), k = lane & 3 (col 0..3)
        float val = (lane < 16) ? (s_mixes[8 + lane] * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

        // Initial row softmax + eps
        float rmax = val;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        val = expf(val - rmax);
        float rsum = val;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        val = val / rsum + hc_eps;

        // First column normalization (bits 2,3 = xor 4, 8)
        float csum = val;
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
        val *= __frcp_rn(csum + hc_eps);

        // Remaining (sinkhorn_iters - 1) row + col normalizations
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rs = val;
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            val *= __frcp_rn(rs + hc_eps);

            float cs = val;
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            val *= __frcp_rn(cs + hc_eps);
        }

        if (lane < 16) {
            out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
        }
    }
}

__device__ __forceinline__ void hc_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void hc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void hc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void hc_bf16_split3_pair(float w0, float w1, uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(w0, w1);
    float2 f0 = __bfloat1622float2(b0);
    float r1x = w0 - f0.x, r1y = w1 - f0.y;
    __nv_bfloat162 b1 = __floats2bfloat162_rn(r1x, r1y);
    float2 f1 = __bfloat1622float2(b1);
    float r2x = r1x - f1.x, r2y = r1y - f1.y;
    __nv_bfloat162 b2 = __floats2bfloat162_rn(r2x, r2y);
    u0 = *reinterpret_cast<const uint32_t*>(&b0);
    u1 = *reinterpret_cast<const uint32_t*>(&b1);
    u2 = *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void hc_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void hc_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

// SM120 Native BF16 Tensor Core (m16n8k16 + ldmatrix) Exact-FP32 (3-term lossless Ozaki BF16) HC Mixes!
// - M_TILE = 128 (256t = 8 warps) or M_TILE = 64 (128t = 4 warps): 1 warp/16 tokens -> ZERO inter-warp reduction!
// - Decomposes FP32 hc_fn[24, hc_dim] losslessly into 3 BF16 terms (b0 + b1 + b2 == w to all 23 mantissa bits)
//   loaded via 100%-coalesced 256-bit ld.global.nc.v8.f32 (96 threads = exact 3 warps, 0 divergence, 8x less L2
//   traffic vs M=16!) with L2 latency hidden behind the 18 BF16 MMAs!
// - Accumulates term 0 in c_hi[3][4] and terms 1+2 in c_lo[3][4]: since |b2| <= 2^-8 |b1| always, c_lo retains
//   >=16 bits of b2 (= 32 bits of w total, 9 bits beyond FP32!) while saving 12 live regs (0B spills at 3 CTAs/SM!).
// - XOR-swizzled double-buffered SMEM (col_u4 ^ ((row >> 1) & 3)): 0-way bank conflicts for cp.async, s_b stores,
//   AND ldmatrix, in only 25.0 KiB (M_TILE=128 -> 3 CTAs/SM in 100 KiB SMEM) / 17.0 KiB (M_TILE=64)!
// - Single __syncthreads() per K_CHUNK=32 iteration with 100% overlapped cp.async & coalesced SPLIT_MAJOR epilogue.
template <int M_TILE>
__global__ void __launch_bounds__(M_TILE * 2, 3) hc_mixes_dot_sq_sm120_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [k_splits, n_tokens, 25] F32 (SPLIT_MAJOR, row 24 = sq!)
    int n_tokens,
    int hc_dim,
    int k_splits) {
    static_assert(M_TILE == 128 || M_TILE == 64, "M_TILE must be 64 or 128");
    constexpr int N_THREADS = M_TILE * 2;
    constexpr int HALF_M = M_TILE / 2;

    const int split = static_cast<int>(blockIdx.x);
    const int tok_base = static_cast<int>(blockIdx.y) * M_TILE;
    const int tok_cnt = min(M_TILE, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 (M_TILE=128) or 0..3 (M_TILE=64), 1 warp per 16 tokens
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tid4 = lane & 3;  // 0..3

    const int num_k_tiles = hc_dim >> 5; // K_CHUNK = 32 BF16 = 4 uint4s
    const int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    const int t_start = split * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, num_k_tiles);

    if (t_start >= t_end) {
        float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
        const int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += N_THREADS) p_dst[idx] = 0.0f;
        return;
    }

    union alignas(16) HcSm120Smem {
        struct {
            uint4 s_x[2][M_TILE][4]; // 16,384 B (M_TILE=128) / 8,192 B (M_TILE=64)
            uint4 s_b[2][72][4];     //  9,216 B (3 Ozaki terms x 24 rows x 32 BF16)
        } k;
        float s_out[M_TILE][25];     // 12,800 B (M_TILE=128) / 6,400 B (M_TILE=64), reused after K-loop
    };
    __shared__ HcSm120Smem sm;

    // 100%-coalesced async x_hc load mapping: 4 uint4s (64B) per row, 2 rows per thread
    const int k4 = tid & 3;        // 0..3
    const int r_sub = tid >> 2;    // 0..HALF_M-1
    const int x_col_swz = k4 ^ ((r_sub >> 1) & 3); // invariant across +HALF_M (HALF_M % 8 == 0)
    const size_t hc_dim8 = static_cast<size_t>(hc_dim >> 3);
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    const size_t x_init_koff = static_cast<size_t>(t_start) << 2;
    const uint4* x_p0 = (r_sub < tok_cnt)
        ? (x4_base + static_cast<size_t>(tok_base + r_sub) * hc_dim8 + x_init_koff + k4)
        : nullptr;
    const uint4* x_p1 = (r_sub + HALF_M < tok_cnt)
        ? (x4_base + static_cast<size_t>(tok_base + r_sub + HALF_M) * hc_dim8 + x_init_koff + k4)
        : nullptr;

    if (tok_cnt < M_TILE) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (r_sub >= tok_cnt) {
            sm.k.s_x[0][r_sub][x_col_swz] = z4;
            sm.k.s_x[1][r_sub][x_col_swz] = z4;
        }
        if (r_sub + HALF_M >= tok_cnt) {
            sm.k.s_x[0][r_sub + HALF_M][x_col_swz] = z4;
            sm.k.s_x[1][r_sub + HALF_M][x_col_swz] = z4;
        }
    }

    // 100%-coalesced 256-bit hc_fn load mapping: 24 rows x 4 groups of 8 floats (128B exact cache line/row)
    const int fn_row = tid >> 2;   // 0..23 active (tid < 96 -> exact 3 warps, 0 divergence!)
    const int fn_k8 = tid & 3;     // 0..3
    const int b_col_wr = fn_k8 ^ ((fn_row >> 1) & 3); // invariant across +24 and +48 (24 % 8 == 0)
    const float* fn_p = (tid < 96)
        ? (hc_fn + static_cast<size_t>(fn_row) * hc_dim + (static_cast<size_t>(t_start) << 5) + fn_k8 * 8)
        : nullptr;

    auto issue_x_adv = [&](int stg) {
        if (x_p0 != nullptr) {
            hc_cp_async_16(&sm.k.s_x[stg][r_sub][x_col_swz], x_p0);
            x_p0 += 4;
        }
        if (x_p1 != nullptr) {
            hc_cp_async_16(&sm.k.s_x[stg][r_sub + HALF_M][x_col_swz], x_p1);
            x_p1 += 4;
        }
        hc_cp_async_commit();
    };

    auto split_store_b = [&](int stg,
                             float w0, float w1, float w2, float w3,
                             float w4, float w5, float w6, float w7) {
        uint4 b0, b1, b2;
        hc_bf16_split3_pair(w0, w1, b0.x, b1.x, b2.x);
        hc_bf16_split3_pair(w2, w3, b0.y, b1.y, b2.y);
        hc_bf16_split3_pair(w4, w5, b0.z, b1.z, b2.z);
        hc_bf16_split3_pair(w6, w7, b0.w, b1.w, b2.w);
        sm.k.s_b[stg][fn_row +  0][b_col_wr] = b0;
        sm.k.s_b[stg][fn_row + 24][b_col_wr] = b1;
        sm.k.s_b[stg][fn_row + 48][b_col_wr] = b2;
    };

    // Prologue: load first K-tile (t_start) into stage 0
    issue_x_adv(0);
    if (fn_p != nullptr) {
        float w0, w1, w2, w3, w4, w5, w6, w7;
        asm volatile(
            "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
            : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3), "=f"(w4), "=f"(w5), "=f"(w6), "=f"(w7)
            : "l"(fn_p));
        fn_p += 32;
        split_store_b(0, w0, w1, w2, w3, w4, w5, w6, w7);
    }

    // Loop-invariant ldmatrix swizzled indices (0-way bank conflicts!)
    const int m_base = warp * 16;
    const int a_row = m_base + (lane & 15);
    const int a_swz = (a_row >> 1) & 3;
    const int a_col0 = (0 | (lane >> 4)) ^ a_swz;
    const int a_col1 = (2 | (lane >> 4)) ^ a_swz;

    const int mat = lane >> 3;                          // 0..3
    const int b4_lrow = (lane & 7) + ((mat >> 1) << 3); // mat 0,1 -> 0..7; mat 2,3 -> 8..15
    const int b2_lrow = 64 + (lane & 7);                // rows 64..71 (valid on all 32 lanes)
    const int b_swz = (lane & 7) >> 1;                  // == ((row >> 1) & 3) for every 8-row aligned tile
    const int b_col0 = (0 | (mat & 1)) ^ b_swz;
    const int b_col1 = (2 | (mat & 1)) ^ b_swz;

    float c_hi[3][4] = {};
    float c_lo[3][4] = {};
    float2 sq_lo_2 = make_float2(0.0f, 0.0f);
    float2 sq_hi_2 = make_float2(0.0f, 0.0f);

    const int n_iters = t_end - t_start;
    for (int it = 0; it < n_iters; ++it) {
        const int stg = it & 1;
        const int nxt = stg ^ 1;
        // Single barrier/iter: guarantees (1) stage `stg` ready to read, (2) all warps done reading `nxt` in it-1!
        hc_cp_async_wait<0>();
        __syncthreads();

        const bool has_next = (it + 1 < n_iters);
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
        if (has_next) {
            issue_x_adv(nxt);
            if (fn_p != nullptr) {
                // Issue 256-bit hc_fn load BEFORE MMAs so L2 latency is hidden behind all 18 Tensor Core MMAs!
                asm volatile(
                    "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
                    : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3), "=f"(w4), "=f"(w5), "=f"(w6), "=f"(w7)
                    : "l"(fn_p));
                fn_p += 32;
            }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ac = (ks == 0) ? a_col0 : a_col1;
            const int bc = (ks == 0) ? b_col0 : b_col1;
            uint32_t a0, a1, a2, a3;
            uint32_t b0, b1, b2, b3;

            hc_ldmatrix_x4(a0, a1, a2, a3, &sm.k.s_x[stg][a_row][ac]);

            // Tile 0 (term 0, N 0..7 -> c_hi[0]) + Tile 1 (term 0, N 8..15 -> c_hi[1])
            hc_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][0 + b4_lrow][bc]);
            hc_mma_m16n8k16_bf16_f32(c_hi[0][0], c_hi[0][1], c_hi[0][2], c_hi[0][3], a0, a1, a2, a3, b0, b1);
            hc_mma_m16n8k16_bf16_f32(c_hi[1][0], c_hi[1][1], c_hi[1][2], c_hi[1][3], a0, a1, a2, a3, b2, b3);

            // Dual-issue row gid sum-of-squares on FMA pipe while Tensor Cores execute
            {
                float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0));
                float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2));
                sq_lo_2 = nr_fma_f32x2(fa0, fa0, nr_fma_f32x2(fa2, fa2, sq_lo_2));
            }

            // Tile 2 (term 0, N 16..23 -> c_hi[2]) + Tile 3 (term 1, N 0..7 -> c_lo[0])
            hc_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][16 + b4_lrow][bc]);
            hc_mma_m16n8k16_bf16_f32(c_hi[2][0], c_hi[2][1], c_hi[2][2], c_hi[2][3], a0, a1, a2, a3, b0, b1);
            hc_mma_m16n8k16_bf16_f32(c_lo[0][0], c_lo[0][1], c_lo[0][2], c_lo[0][3], a0, a1, a2, a3, b2, b3);

            // Dual-issue row gid+8 sum-of-squares on FMA pipe while Tensor Cores execute
            {
                float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1));
                float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3));
                sq_hi_2 = nr_fma_f32x2(fa1, fa1, nr_fma_f32x2(fa3, fa3, sq_hi_2));
            }

            // Tile 4 (term 1, N 8..15 -> c_lo[1]) + Tile 5 (term 1, N 16..23 -> c_lo[2])
            hc_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][32 + b4_lrow][bc]);
            hc_mma_m16n8k16_bf16_f32(c_lo[1][0], c_lo[1][1], c_lo[1][2], c_lo[1][3], a0, a1, a2, a3, b0, b1);
            hc_mma_m16n8k16_bf16_f32(c_lo[2][0], c_lo[2][1], c_lo[2][2], c_lo[2][3], a0, a1, a2, a3, b2, b3);

            // Tile 6 (term 2, N 0..7 -> c_lo[0]) + Tile 7 (term 2, N 8..15 -> c_lo[1])
            hc_ldmatrix_x4(b0, b1, b2, b3, &sm.k.s_b[stg][48 + b4_lrow][bc]);
            hc_mma_m16n8k16_bf16_f32(c_lo[0][0], c_lo[0][1], c_lo[0][2], c_lo[0][3], a0, a1, a2, a3, b0, b1);
            hc_mma_m16n8k16_bf16_f32(c_lo[1][0], c_lo[1][1], c_lo[1][2], c_lo[1][3], a0, a1, a2, a3, b2, b3);

            // Tile 8 (term 2, N 16..23 -> c_lo[2])
            hc_ldmatrix_x2(b0, b1, &sm.k.s_b[stg][b2_lrow][bc]);
            hc_mma_m16n8k16_bf16_f32(c_lo[2][0], c_lo[2][1], c_lo[2][2], c_lo[2][3], a0, a1, a2, a3, b0, b1);
        }

        if (has_next && fn_p != nullptr) {
            split_store_b(nxt, w0, w1, w2, w3, w4, w5, w6, w7);
        }
    }

    // Intra-warp reduction of sum-of-squares across tid4=0..3 (zero inter-warp reduction!)
    float sq_lo = sq_lo_2.x + sq_lo_2.y;
    float sq_hi = sq_hi_2.x + sq_hi_2.y;
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 1);
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 2);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 1);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 2);

    // Drain all K-loop SMEM reads before reusing aliased union buffer sm.s_out
    __syncthreads();

#pragma unroll
    for (int g = 0; g < 3; ++g) {
        sm.s_out[m_base + gid][g * 8 + tid4 * 2]          = c_hi[g][0] + c_lo[g][0];
        sm.s_out[m_base + gid][g * 8 + tid4 * 2 + 1]      = c_hi[g][1] + c_lo[g][1];
        sm.s_out[m_base + gid + 8][g * 8 + tid4 * 2]      = c_hi[g][2] + c_lo[g][2];
        sm.s_out[m_base + gid + 8][g * 8 + tid4 * 2 + 1]  = c_hi[g][3] + c_lo[g][3];
    }
    if (tid4 == 0) {
        sm.s_out[m_base + gid][24]     = sq_lo;
        sm.s_out[m_base + gid + 8][24] = sq_hi;
    }
    __syncthreads();

    // 100%-coalesced SPLIT_MAJOR epilogue store to partials[split, tok_base..tok_base+tok_cnt, 25]
    float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
    const int tot_out = tok_cnt * 25;
    const float* s_flat = &sm.s_out[0][0];
    for (int idx = tid; idx < tot_out; idx += N_THREADS) p_dst[idx] = s_flat[idx];
}

#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// Blackwell SM103 native tcgen05 Exact-FP32 (3-term lossless BF16) HC Mixes
//
// Decomposes FP32 hc_fn[24, hc_dim] losslessly into 3 BF16 terms (b0+b1+b2 == w
// to all 23 FP32 mantissa bits) stacked into one N=72 matrix, executing
// [128, hc_dim] BF16 x [72, hc_dim]^T BF16 on native tcgen05.mma.kind::f16
// (M=128, N=72, K=16, 152 CTAs = exact 1-wave on GB300, 16x less L2 hc_fn
// sector traffic vs M=16, 0 spills, 100% coalesced epilogue).
// =============================================================================

__device__ __forceinline__ uint32_t htc_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t htc_sdesc(uint32_t a, uint32_t lbo, uint32_t sbo) {
    return ((uint64_t)((a & 0x3FFFFu) >> 4))
         | (((uint64_t)((lbo & 0x3FFFFu) >> 4)) << 16)
         | (((uint64_t)((sbo & 0x3FFFFu) >> 4)) << 32)
         | (1ULL << 46);
}

__device__ __forceinline__ uint32_t htc_idesc(int m_dim, int n_dim, int tA, int tB) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((uint32_t)(tA & 1) << 15)
         | ((uint32_t)(tB & 1) << 16)
         | ((uint32_t)((n_dim >> 3) & 63) << 17)
         | ((uint32_t)((m_dim >> 4) & 31) << 24);
}

__device__ __forceinline__ void htc_mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c));
}

__device__ __forceinline__ void htc_mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile(
        "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
        :: "r"(a), "r"(ph) : "memory");
}

__device__ __forceinline__ void htc_mma(uint32_t d, uint64_t da, uint64_t db, uint32_t id, int en) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
        :: "r"(d), "l"(da), "l"(db), "r"(id), "r"(en));
}

__device__ __forceinline__ void htc_commit_mbar(uint32_t a) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void htc_ld16(float o[16], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7]),
          "=f"(o[8]), "=f"(o[9]), "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void htc_ld8(float o[8], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void htc_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

static constexpr uint32_t HTC_X_LBO = 129 * 16; // 2064 B
static constexpr uint32_t HTC_B_LBO = 73 * 16;  // 1168 B

// Alias s_out[128][25] over s_x/s_b (117 KiB -> 101.6 KiB, drops under SM103 carveout cliff for +32 KiB L1!)
struct alignas(128) HcTc5Smem128 {
    union {
        struct {
            uint16_t s_x[2][16][129][8]; // 66,048 B
            uint16_t s_b[2][16][73][8];  // 37,376 B
        } k;
        float s_out[128][25];            // 12,800 B (coalesced epilogue, live only after K-loop drains!)
    } u;
    float    s_sq[128];                  // 512 B
    uint64_t mbar[2];
    uint32_t tmem_base;
};

__global__ void __launch_bounds__(512, 1) hc_mixes_dot_sq_tc5_m128_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [k_splits, n_tokens, 25] F32
    int n_tokens,
    int hc_dim,
    int k_splits) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<HcTc5Smem128*>(raw);

    const int split = blockIdx.x;
    const int tok_base = static_cast<int>(blockIdx.y) * 128;
    const int tok_cnt = min(128, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int num_k_tiles = hc_dim >> 7; // K_CHUNK = 128
    const int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    const int t_start = split * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, num_k_tiles);
    if (t_start >= t_end) {
        float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 512) p_dst[idx] = 0.0f;
        return;
    }

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\n"
                     :: "r"(htc_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        htc_mbar_init(htc_u32(&sm.mbar[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar[1]), 1);
    }
    __syncthreads();
    const uint32_t tmem = sm.tmem_base;
    const uint32_t idesc = htc_idesc(128, 72, 0, 0);

    const int k8 = tid & 15;     // 0..15 (16 x 8 BF16 = 128 BF16 = 256B coalesced)
    const int r_sub = tid >> 4;  // 0..31
    const size_t hc_dim8 = static_cast<size_t>(hc_dim >> 3);
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    const uint4* x_p0 = (r_sub +  0 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub +  0) * hc_dim8 + k8) : nullptr;
    const uint4* x_p1 = (r_sub + 32 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 32) * hc_dim8 + k8) : nullptr;
    const uint4* x_p2 = (r_sub + 64 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 64) * hc_dim8 + k8) : nullptr;
    const uint4* x_p3 = (r_sub + 96 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 96) * hc_dim8 + k8) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int fn_row = tid >> 4; // 0..31 (active < 24 -> 384 threads = 12 warps, 512B/row coalesced)
    const float* fn_base = (fn_row < 24)
        ? (hc_fn + static_cast<size_t>(fn_row) * hc_dim + k8 * 8)
        : nullptr;

    auto issue_x = [&](int kt, int stg) {
        size_t x_koff = static_cast<size_t>(kt) << 4;
        if (x_p0) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub +  0][0], x_p0 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub +  0][0]) = z4;
        if (x_p1) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 32][0], x_p1 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 32][0]) = z4;
        if (x_p2) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 64][0], x_p2 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 64][0]) = z4;
        if (x_p3) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 96][0], x_p3 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 96][0]) = z4;
        hc_cp_async_commit();
    };
    auto load_split_store_b = [&](int kt, int stg) {
        if (fn_base != nullptr) {
            const float* fp = fn_base + (static_cast<size_t>(kt) << 7);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            asm volatile(
                "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
                : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3), "=f"(w4), "=f"(w5), "=f"(w6), "=f"(w7)
                : "l"(fp));
            uint4 b0, b1, b2;
            hc_bf16_split3_pair(w0, w1, b0.x, b1.x, b2.x);
            hc_bf16_split3_pair(w2, w3, b0.y, b1.y, b2.y);
            hc_bf16_split3_pair(w4, w5, b0.z, b1.z, b2.z);
            hc_bf16_split3_pair(w6, w7, b0.w, b1.w, b2.w);
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row +  0][0]) = b0;
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row + 24][0]) = b1;
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row + 48][0]) = b2;
        }
    };

    const int n_iters = t_end - t_start;
    if (n_iters > 0) {
        issue_x(t_start, 0);
        load_split_store_b(t_start, 0);
    }

    uint32_t phase[2] = {0u, 0u};
    // Each thread accumulates x^2 over the EXACT 4 SMEM cells it owns in issue_x -> 100% race-free!
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    auto acc_sq_u4 = [](const uint4& v, float& acc) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float a0 = fmaf(f0.x, f0.x, fmaf(f1.x, f1.x, fmaf(f2.x, f2.x, f3.x * f3.x)));
        float a1 = fmaf(f0.y, f0.y, fmaf(f1.y, f1.y, fmaf(f2.y, f2.y, f3.y * f3.y)));
        acc += (a0 + a1);
    };

    for (int it = 0; it < n_iters; ++it) {
        const int stg = it & 1;
        if (it + 1 < n_iters) {
            if (it >= 1) {
                htc_mbar_wait(htc_u32(&sm.mbar[stg ^ 1]), phase[stg ^ 1]);
                phase[stg ^ 1] ^= 1u;
            }
            issue_x(t_start + it + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        if (tid == 0) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                htc_mma(tmem,
                    htc_sdesc(htc_u32(sm.u.k.s_x[stg][ks * 2]), HTC_X_LBO, 128),
                    htc_sdesc(htc_u32(sm.u.k.s_b[stg][ks * 2]), HTC_B_LBO, 128),
                    idesc, (it > 0 || ks > 0) ? 1 : 0);
            }
            htc_commit_mbar(htc_u32(&sm.mbar[stg]));
        }

        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub +  0][0]), sq0);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 32][0]), sq1);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 64][0]), sq2);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 96][0]), sq3);

        if (it + 1 < n_iters) {
            load_split_store_b(t_start + it + 1, stg ^ 1);
        }
    }

    // Half-warp shuffle reduction across k8=0..15 (lanes 0..15 and 16..31)
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, off);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, off);
        sq2 += __shfl_xor_sync(0xFFFFFFFFu, sq2, off);
        sq3 += __shfl_xor_sync(0xFFFFFFFFu, sq3, off);
    }
    if (k8 == 0) {
        sm.s_sq[r_sub +  0] = sq0;
        sm.s_sq[r_sub + 32] = sq1;
        sm.s_sq[r_sub + 64] = sq2;
        sm.s_sq[r_sub + 96] = sq3;
    }

    int n_rem = min(n_iters, 2);
    for (int rem = 1; rem <= n_rem; ++rem) {
        int ls = (n_iters - rem) & 1;
        htc_mbar_wait(htc_u32(&sm.mbar[ls]), phase[ls]);
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    if (warp < 4) {
        int row = warp * 32 + lane;
        uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp * 32) << 16);
        float c0[16], c1[16], c2[16], c3[16], c4[8];
        htc_ld16(c0, row_tmem + 0u);
        htc_ld16(c1, row_tmem + 16u);
        htc_ld16(c2, row_tmem + 32u);
        htc_ld16(c3, row_tmem + 48u);
        htc_ld8(c4, row_tmem + 64u);
        if (row < tok_cnt) {
            float* dst = sm.u.s_out[row];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[r]      = (c0[r] + c1[8 + r]) + c3[r];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[8 + r]  = (c0[8 + r] + c2[r]) + c3[8 + r];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[16 + r] = (c1[r] + c2[8 + r]) + c4[r];
            dst[24] = sm.s_sq[row];
        }
    }
    __syncthreads();
    float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
    int tot_out = tok_cnt * 25;
    const float* s_flat = &sm.u.s_out[0][0];
    for (int idx = tid; idx < tot_out; idx += 512) p_dst[idx] = s_flat[idx];
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;\n" :: "r"(tmem));
    }
}

static inline void ensure_hc_tc5_smem_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(
            hc_mixes_dot_sq_tc5_m128_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(HcTc5Smem128));
        done = true;
    }
}
#endif // DS_ENABLE_TCGEN05

// Stage 2 (ZERO x_hc reads, ZERO SMEM, ZERO __syncthreads()): 1 warp/token, 4 tokens/CTA!
// Reduces L2-resident partials and runs exact 16-lane warp-shuffle Sinkhorn-20.
template <bool SPLIT_MAJOR = false>
__global__ void __launch_bounds__(128, 8) hc_sinkhorn_finalize_fast_kernel(
    const float* __restrict__ partials, // [n_tokens, 25, k_splits] or [k_splits, n_tokens, 25]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int n_tokens,
    int hc_dim,
    int k_splits,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = static_cast<int>(blockIdx.x) * 4 + warp;
    if (tok >= n_tokens) return;

    float v = 0.0f;
    if (lane < 25) {
        if constexpr (SPLIT_MAJOR) {
            const size_t split_stride = static_cast<size_t>(n_tokens) * 25;
            const float* pr = partials + static_cast<size_t>(tok) * 25 + lane;
            for (int sp = 0; sp < k_splits; ++sp) v += __ldg(pr + static_cast<size_t>(sp) * split_stride);
        } else {
            const float* pr = partials + (static_cast<size_t>(tok) * 25 + lane) * k_splits;
            for (int sp = 0; sp < k_splits; ++sp) v += pr[sp];
        }
    }

    float rsqrt_val = rsqrtf(v / static_cast<float>(hc_dim) + norm_eps);
    rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrt_val, 24);

    float sc0 = hc_scale[0];
    float sc1 = hc_scale[1];
    float sc2 = hc_scale[2];

    if (lane < 4) {
        float p = v * rsqrt_val * sc0 + hc_base[lane];
        out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
    } else if (lane < 8) {
        float q = v * rsqrt_val * sc1 + hc_base[lane];
        out_post[static_cast<size_t>(tok) * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-q));
    }

    // Gather mixes[8..23] into lanes 0..15 via warp shuffle!
    float comb_mix_v = __shfl_sync(0xFFFFFFFFu, v, (lane < 16) ? (8 + lane) : 8);
    float val = (lane < 16) ? (comb_mix_v * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

    // Initial row softmax + eps
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;

    // First column normalization
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);

    // Remaining (sinkhorn_iters - 1) row + col normalizations
    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);

        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }

    if (lane < 16) {
        out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
    }
}

// Fused hc_pre + RMSNorm in 1 kernel!
// Reads x_hc [N, 4, D] once, collapses into registers (holding 20 floats/thread across 256 threads
// for D=5120 -> 20 elements/thread = 10 bf162s!), computes sum_sq, normalizes * weight -> out_norm!
extern "C" __half* ds_moe_get_a_f16_ptr();
extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);
extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

// 1-pass zero-loop 640-thread uint4 hc_pre + RMSNorm for dim=5120 (1 uint4/thread -> 0B stack frame!)
template <bool WRITE_F16, bool WRITE_MXFP8 = false>
__global__ void hc_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * 4 * 5120);
    const float* pm = pre_mix + static_cast<size_t>(tok) * 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * 5120);

    float2 p0 = make_float2(pm[0], pm[0]), p1 = make_float2(pm[1], pm[1]);
    float2 p2 = make_float2(pm[2], pm[2]), p3 = make_float2(pm[3], pm[3]);
    uint4 u0 = __ldg(x4 + tid);
    uint4 u1 = __ldg(x4 + 640 + tid);
    uint4 u2 = __ldg(x4 + 1280 + tid);
    uint4 u3 = __ldg(x4 + 1920 + tid);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

    float2 vals[4];
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = nr_fma_f32x2(
            p3, __bfloat1622float2(b3[j]),
            nr_fma_f32x2(
                p2, __bfloat1622float2(b2[j]),
                nr_fma_f32x2(
                    p1, __bfloat1622float2(b1[j]),
                    nr_mul_f32x2(p0, __bfloat1622float2(b0[j])))));
        vals[j] = a;
        sq2 = nr_fma_f32x2(a, a, sq2);
    }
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
    uint4 wv = __ldg(w4 + tid);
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
    dst4[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * 5120)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
}

// Vectorized uint4 (128-bit, 8 BF16/load) 512-thread hc_pre + RMSNorm (generic fallback)
template <bool WRITE_F16>
__global__ void hc_pre_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    int dim,
    int hc_mult,
    float eps) {
    int tok = blockIdx.x;
    int dim8 = dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * dim);

    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float2 vals[8];
    float sum_sq = 0.0f;
    int cnt = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 u0 = x4[i];
        uint4 u1 = x4[dim8 + i];
        uint4 u2 = x4[2 * dim8 + i];
        uint4 u3 = x4[3 * dim8 + i];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v0 = __bfloat1622float2(b0[j]);
            float2 v1 = __bfloat1622float2(b1[j]);
            float2 v2 = __bfloat1622float2(b2[j]);
            float2 v3 = __bfloat1622float2(b3[j]);
            float ax = fmaf(p3, v3.x, fmaf(p2, v2.x, fmaf(p1, v1.x, p0 * v0.x)));
            float ay = fmaf(p3, v3.y, fmaf(p2, v2.y, fmaf(p1, v1.y, p0 * v0.y)));
            vals[cnt++] = make_float2(ax, ay);
            sum_sq = fmaf(ax, ax, fmaf(ay, ay, sum_sq));
        }
    }

    __shared__ float s_warp[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    uint4* dst_f16_4 = WRITE_F16
        ? reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * dim)
        : nullptr;
    int idx = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 wv = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob, of16;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
        __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = vals[idx++];
            float2 wf = __bfloat1622float2(wb[j]);
            float ox = f.x * inv_rms * wf.x;
            float oy = f.y * inv_rms * wf.y;
            ob2[j] = __floats2bfloat162_rn(ox, oy);
            if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
        }
        dst4[i] = ob;
        if constexpr (WRITE_F16) dst_f16_4[i] = of16;
    }
}

__global__ void hc_pre_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    uint16_t* __restrict__ out,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim2 = dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim2) return;

    const __nv_bfloat162* xt =
        reinterpret_cast<const __nv_bfloat162*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tok) * dim);

    float ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc_mult) {
            float2 v = __bfloat1622float2(xt[c * dim2 + idx]);
            float w = pm[c];
            ax = fmaf(w, v.x, ax);
            ay = fmaf(w, v.y, ay);
        }
    }
    dst[idx] = __floats2bfloat162_rn(ax, ay);
}

template <bool ADD_F32, bool REDUCE_TOPK = false>
__global__ void hc_post_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult,
    int topk_partials = 0) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim8) return;

    const uint4* st4 = (sub_out != nullptr)
        ? reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * dim)
        : nullptr;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * hc_mult * dim);
    const float* post = post_mix + static_cast<size_t>(tok) * hc_mult;
    const float* comb = comb_mix + static_cast<size_t>(tok) * hc_mult * hc_mult;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * hc_mult * dim);

    uint4 su = (st4 != nullptr) ? st4[idx] : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (REDUCE_TOPK) {
        // Deterministic fixed-order 0..topk_partials reduction for MoE partials [M, topk, dim]!
        for (int s = 0; s < topk_partials; ++s) {
            const float4* pf4 = reinterpret_cast<const float4*>(
                sub_out_f32 + (static_cast<size_t>(tok) * topk_partials + s) * dim);
            float4 p0 = __ldg(pf4 + idx * 2);
            float4 p1 = __ldg(pf4 + idx * 2 + 1);
            fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
            fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
        }
    } else if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * dim);
        fa0 = f4[idx * 2];
        fa1 = f4[idx * 2 + 1];
        f4[idx * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 r0 = rt4[idx];
    uint4 r1 = (1 < hc_mult) ? rt4[dim8 + idx] : r0;
    uint4 r2 = (2 < hc_mult) ? rt4[2 * dim8 + idx] : r0;
    uint4 r3 = (3 < hc_mult) ? rt4[3 * dim8 + idx] : r0;
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        if constexpr (ADD_F32 || REDUCE_TOPK) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < hc_mult) {
            float2 pk = make_float2(post[k], post[k]);
            float2 c0 = make_float2(comb[0 * hc_mult + k], comb[0 * hc_mult + k]);
            float c1s = (1 < hc_mult) ? comb[1 * hc_mult + k] : 0.0f;
            float c2s = (2 < hc_mult) ? comb[2 * hc_mult + k] : 0.0f;
            float c3s = (3 < hc_mult) ? comb[3 * hc_mult + k] : 0.0f;
            float2 c1 = make_float2(c1s, c1s), c2 = make_float2(c2s, c2s), c3 = make_float2(c3s, c3s);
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
                ob[j] = __floats2bfloat162_rn(res.x, res.y);
            }
            dst4[k * dim8 + idx] = ov;
        }
    }
}

// Specialized SM103 Blackwell Large-Prefill HC Post-FFN kernel (dim=5120, hc_mult=4, sub_out=NULL):
// - Eliminates 168 MB/layer dead zero-writes to sub_out_f32 (100% overwritten by ds_bf16_to_f32 on next layer!)
// - Uses native Blackwell 256-bit LDG.256 (ld.global.nc.v8.f32) for 100%-coalesced sub_out_f32 loads
// - Uses evict-first STG.EF.128 (st.global.cs.v4.u32) to avoid polluting 114 MiB L2 with 336 MB streaming h_a
// - 640 threads (1 CTA/token, 5x fewer CTAs than 128t grid) + native Blackwell fma.rn.f32x2 (FFMA2)!
__global__ void __launch_bounds__(320, 3) hc_post_prefill_f32_5120_kernel(
    const float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc) {
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;
    const int tok = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x) * 320 + static_cast<int>(threadIdx.x); // 0..639

    const float* f_ptr = sub_out_f32 + static_cast<size_t>(tok) * DIM + idx * 8;
    float s0, s1, s2, s3, s4, s5, s6, s7;
    asm volatile(
        "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(s0), "=f"(s1), "=f"(s2), "=f"(s3), "=f"(s4), "=f"(s5), "=f"(s6), "=f"(s7)
        : "l"(f_ptr));
    const float2 sv[4] = {
        make_float2(s0, s1), make_float2(s2, s3),
        make_float2(s4, s5), make_float2(s6, s7)
    };

    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    const uint4 r0 = __ldg(rt4 + idx);
    const uint4 r1 = __ldg(rt4 + DIM8 + idx);
    const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
    const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));

#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        float pk_s = __ldg(post + k);
        float c0_s = __ldg(comb + k);
        float c1_s = __ldg(comb + 4 + k);
        float c2_s = __ldg(comb + 8 + k);
        float c3_s = __ldg(comb + 12 + k);
        float2 pk = make_float2(pk_s, pk_s);
        float2 c0 = make_float2(c0_s, c0_s);
        float2 c1 = make_float2(c1_s, c1_s);
        float2 c2 = make_float2(c2_s, c2_s);
        float2 c3 = make_float2(c3_s, c3_s);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, __bfloat1622float2(rb3[j]),
                nr_fma_f32x2(
                    c2, __bfloat1622float2(rb2[j]),
                    nr_fma_f32x2(
                        c1, __bfloat1622float2(rb1[j]),
                        nr_fma_f32x2(c0, __bfloat1622float2(rb0[j]), nr_mul_f32x2(pk, sv[j])))));
            ob[j] = __floats2bfloat162_rn(res.x, res.y);
        }
        uint4* dp = dst4 + k * DIM8 + idx;
        asm volatile(
            "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
            :: "l"(dp), "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
    }
}

// Blackwell SM120 640-thread single-pass zero-spill, zero-s_v0-SMEM, STG.CS.128 non-L2-polluting
// fused hc_post_attn + hc_pre_ffn_norm + MXFP8 quant for prefill (add_mode==0, out_extra==4, M>=64).
// Replaces the 320-thread 2-pass kernel (which spilled 112 B/thread under a 64-reg cap and bounced
// 10 KiB of float2 intermediates through SMEM on every token).
__global__ void __launch_bounds__(640, 1) hc_post_pre_rmsnorm_5120_prefill_640_mxfp8_kernel(
    const uint16_t* __restrict__ sub_out,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps) {
    const int tok = blockIdx.x;
    const int idx = threadIdx.x;  // 0..639 (1 pass x 8 BF16 = 5120!)
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    __shared__ float s_warp[20];
    const uint4* st4 = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * DIM);
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));

    const uint4 su = __ldg(st4 + idx);
    const uint4 r0 = __ldg(rt4 + idx);
    const uint4 r1 = __ldg(rt4 + DIM8 + idx);
    const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
    const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 vp[4] = {
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
    };

#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const float2 pk = make_float2(__ldg(post + k), __ldg(post + k));
        const float2 c0 = make_float2(__ldg(comb + k), __ldg(comb + k));
        const float2 c1 = make_float2(__ldg(comb + 4 + k), __ldg(comb + 4 + k));
        const float2 c2 = make_float2(__ldg(comb + 8 + k), __ldg(comb + 8 + k));
        const float2 c3 = make_float2(__ldg(comb + 12 + k), __ldg(comb + 12 + k));
        const float2 pmk = make_float2(__ldg(pm + k), __ldg(pm + k));
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, __bfloat1622float2(rb3[j]),
                nr_fma_f32x2(
                    c2, __bfloat1622float2(rb2[j]),
                    nr_fma_f32x2(
                        c1, __bfloat1622float2(rb1[j]),
                        nr_fma_f32x2(c0, __bfloat1622float2(rb0[j]), nr_mul_f32x2(pk, __bfloat1622float2(sb[j]))))));
            __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
            ob[j] = b_out;
            vp[j] = nr_fma_f32x2(pmk, __bfloat1622float2(b_out), vp[j]);
        }
        uint4* dp = dst4 + k * DIM8 + idx;
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(dp), "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w)
                     : "memory");
    }

    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) sq2 = nr_fma_f32x2(vp[j], vp[j], sq2);

    float sum_sq = warp_reduce_sum(sq2.x + sq2.y);
    const int lane = idx & 31;
    const int warp = idx >> 5;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < 20) ? s_warp[lane] : 0.0f);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    const float2 inv2 = make_float2(s_warp[0], s_warp[0]);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_weight);
    uint4* on4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM);
    const uint4 wv = __ldg(nw4 + idx);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 o = nr_mul_f32x2(nr_mul_f32x2(vp[j], inv2), __bfloat1622float2(wb[j]));
        ob2[j] = __floats2bfloat162_rn(o.x, o.y);
    }
    on4[idx] = ob;
    emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, idx);
}

// Fused 640-thread Cross-Operator / Cross-Layer Megakernel:
//   hc_post (+ optional MoE F32/6-partial add) + hc_pre + RMSNorm (+ optional F16 or MXFP8 quant)!
// Eliminates 78 kernel launches and 78 x 40KB*B HBM/L2 round-trips per step (100% bit-exact!).
template <bool ADD_F32, bool REDUCE_TOPK, bool WRITE_F16, bool WRITE_MXFP8>
__global__ void hc_post_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int topk_partials,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    const uint4* st4 = (sub_out != nullptr)
        ? reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * DIM)
        : nullptr;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * 4 * DIM);
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * 4 * DIM);

    uint4 su = (st4 != nullptr) ? __ldg(st4 + tid) : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (REDUCE_TOPK) {
        const size_t base_t = static_cast<size_t>(tok) * topk_partials * DIM;
        if (topk_partials == 6) {
            const float4* b0 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 0 * DIM);
            const float4* b1 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 1 * DIM);
            const float4* b2 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 2 * DIM);
            const float4* b3 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 3 * DIM);
            const float4* b4 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 4 * DIM);
            const float4* b5 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 5 * DIM);
            float4 p00 = __ldg(b0 + tid * 2), p01 = __ldg(b0 + tid * 2 + 1);
            float4 p10 = __ldg(b1 + tid * 2), p11 = __ldg(b1 + tid * 2 + 1);
            float4 p20 = __ldg(b2 + tid * 2), p21 = __ldg(b2 + tid * 2 + 1);
            float4 p30 = __ldg(b3 + tid * 2), p31 = __ldg(b3 + tid * 2 + 1);
            float4 p40 = __ldg(b4 + tid * 2), p41 = __ldg(b4 + tid * 2 + 1);
            float4 p50 = __ldg(b5 + tid * 2), p51 = __ldg(b5 + tid * 2 + 1);
            fa0.x = (((((p00.x + p10.x) + p20.x) + p30.x) + p40.x) + p50.x);
            fa0.y = (((((p00.y + p10.y) + p20.y) + p30.y) + p40.y) + p50.y);
            fa0.z = (((((p00.z + p10.z) + p20.z) + p30.z) + p40.z) + p50.z);
            fa0.w = (((((p00.w + p10.w) + p20.w) + p30.w) + p40.w) + p50.w);
            fa1.x = (((((p01.x + p11.x) + p21.x) + p31.x) + p41.x) + p51.x);
            fa1.y = (((((p01.y + p11.y) + p21.y) + p31.y) + p41.y) + p51.y);
            fa1.z = (((((p01.z + p11.z) + p21.z) + p31.z) + p41.z) + p51.z);
            fa1.w = (((((p01.w + p11.w) + p21.w) + p31.w) + p41.w) + p51.w);
        } else if (topk_partials == 3) {
            const float4* b0 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 0 * DIM);
            const float4* b1 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 1 * DIM);
            const float4* b2 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 2 * DIM);
            float4 p00 = __ldg(b0 + tid * 2), p01 = __ldg(b0 + tid * 2 + 1);
            float4 p10 = __ldg(b1 + tid * 2), p11 = __ldg(b1 + tid * 2 + 1);
            float4 p20 = __ldg(b2 + tid * 2), p21 = __ldg(b2 + tid * 2 + 1);
            fa0.x = (p00.x + p10.x) + p20.x;
            fa0.y = (p00.y + p10.y) + p20.y;
            fa0.z = (p00.z + p10.z) + p20.z;
            fa0.w = (p00.w + p10.w) + p20.w;
            fa1.x = (p01.x + p11.x) + p21.x;
            fa1.y = (p01.y + p11.y) + p21.y;
            fa1.z = (p01.z + p11.z) + p21.z;
            fa1.w = (p01.w + p11.w) + p21.w;
        } else {
            for (int s = 0; s < topk_partials; ++s) {
                const float4* pf4 = reinterpret_cast<const float4*>(
                    sub_out_f32 + base_t + static_cast<size_t>(s) * DIM);
                float4 p0 = __ldg(pf4 + tid * 2);
                float4 p1 = __ldg(pf4 + tid * 2 + 1);
                fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
                fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
            }
        }
    } else if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * DIM);
        fa0 = f4[tid * 2];
        fa1 = f4[tid * 2 + 1];
        f4[tid * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[tid * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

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
        if constexpr (ADD_F32 || REDUCE_TOPK) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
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

__global__ void engram_gate_kernel(
    uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_proj,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    const uint32_t* __restrict__ token_ids,
    uint32_t dead_token_id,
    int dim,
    int hc_mult,
    float eps) {
    // Grid: (n_tokens, hc_mult)
    int tok = blockIdx.x;
    if (token_ids != nullptr && __ldg(token_ids + tok) == dead_token_id) {
        // Image-span tokens have engram_mask = False (gate = 0 -> x_hc untouched).
        return;
    }
    int c = blockIdx.y;
    uint16_t* h_ptr = x_hc + (static_cast<size_t>(tok) * hc_mult + c) * dim;
    const uint16_t* kv_tok = kv_proj + static_cast<size_t>(tok) * (hc_mult + 1) * dim;
    const uint16_t* key_ptr = kv_tok + static_cast<size_t>(c) * dim;
    const uint16_t* val_ptr = kv_tok + static_cast<size_t>(hc_mult) * dim;
    const uint16_t* qw = q_weight + static_cast<size_t>(c) * dim;
    const uint16_t* kw = k_weight + static_cast<size_t>(c) * dim;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    if ((dim & 7) == 0) {
        const int dim8 = dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_ptr);
        const uint4* k4 = reinterpret_cast<const uint4*>(key_ptr);
        const uint4* qw4 = reinterpret_cast<const uint4*>(qw);
        const uint4* kw4 = reinterpret_cast<const uint4*>(kw);
        float2 h_sq2 = make_float2(0.0f, 0.0f);
        float2 k_sq2 = make_float2(0.0f, 0.0f);
        float2 dot2 = make_float2(0.0f, 0.0f);
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 hv = __ldg(h4 + i);
            uint4 kv = __ldg(k4 + i);
            uint4 qv = __ldg(qw4 + i);
            uint4 wv = __ldg(kw4 + i);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb[j]);
                float2 kf = __bfloat1622float2(kb[j]);
                float2 w = nr_mul_f32x2(__bfloat1622float2(qb[j]), __bfloat1622float2(wb[j]));
                h_sq2 = nr_fma_f32x2(hf, hf, h_sq2);
                k_sq2 = nr_fma_f32x2(kf, kf, k_sq2);
                dot2 = nr_fma_f32x2(nr_mul_f32x2(hf, w), kf, dot2);
            }
        }
        h_sq = h_sq2.x + h_sq2.y;
        k_sq = k_sq2.x + k_sq2.y;
        dot = dot2.x + dot2.y;
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = bf16_to_f32(h_ptr[d]);
            float kv = bf16_to_f32(key_ptr[d]);
            float w = bf16_to_f32(qw[d]) * bf16_to_f32(kw[d]);
            h_sq += hv * hv;
            k_sq += kv * kv;
            dot += hv * w * kv;
        }
    }

    __shared__ float sh_h[32], sh_k[32], sh_d[32], s_gate;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    h_sq = warp_reduce_sum(h_sq);
    k_sq = warp_reduce_sum(k_sq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        sh_h[warp] = h_sq;
        sh_k[warp] = k_sq;
        sh_d[warp] = dot;
    }
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    if (warp == 0) {
        float th = (lane < n_warps) ? sh_h[lane] : 0.0f;
        float tk = (lane < n_warps) ? sh_k[lane] : 0.0f;
        float td = (lane < n_warps) ? sh_d[lane] : 0.0f;
        th = warp_reduce_sum(th);
        tk = warp_reduce_sum(tk);
        td = warp_reduce_sum(td);
        if (lane == 0) {
            float rstd = rsqrtf(th / static_cast<float>(dim) + eps)
                       * rsqrtf(tk / static_cast<float>(dim) + eps);
            float ndot = td * rstd * rsqrtf(static_cast<float>(dim));
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    float g = s_gate;
    if ((dim & 7) == 0) {
        const int dim8 = dim >> 3;
        uint4* h4 = reinterpret_cast<uint4*>(h_ptr);
        const uint4* v4 = reinterpret_cast<const uint4*>(val_ptr);
        const float2 g2 = make_float2(g, g);
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 hv = h4[i];
            uint4 vv = __ldg(v4 + i);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 r = nr_fma_f32x2(g2, __bfloat1622float2(vb[j]), __bfloat1622float2(hb[j]));
                ob[j] = __floats2bfloat162_rn(r.x, r.y);
            }
            h4[i] = ov;
        }
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = bf16_to_f32(h_ptr[d]);
            float vv = bf16_to_f32(val_ptr[d]);
            h_ptr[d] = f32_to_bf16(hv + g * vv);
        }
    }
}

// Coalesced 1-CTA-per-token 256-thread (8-warp) RoPE for rope_dim==64: loads pos & cos_sin once per
// warp and rotates all n_heads via 32-bit bfloat162 loads/stores (32x fewer CTAs than (n_tokens, n_heads)).
__global__ void __launch_bounds__(256, 4) rope_bf16_tok_r64_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int inverse) {
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 (pair)
    const int pos = __ldg(pos_ids + tok);
    const float2 cs = __ldg(reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(pos) * 64) + lane);
    const float c = cs.x;
    const float s = inverse ? -cs.y : cs.y;
    const int offset = head_dim - 64;
    uint16_t* tok_base = x + static_cast<size_t>(tok) * n_heads * head_dim + offset + lane * 2;
    for (int head = warp; head < n_heads; head += 8) {
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(tok_base + static_cast<size_t>(head) * head_dim);
        float2 f = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    }
}

__global__ void rope_bf16_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    int half_rd = rope_dim >> 1;
    int pair = threadIdx.x;
    if (pair >= half_rd) return;

    int pos = pos_ids[tok];
    const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
    float c = cs[pair * 2];
    float s = cs[pair * 2 + 1];
    if (inverse) s = -s;

    int offset = head_dim - rope_dim;
    uint16_t* p = x + (static_cast<size_t>(tok) * n_heads + head) * head_dim + offset + pair * 2;
    float x0 = bf16_to_f32(p[0]);
    float x1 = bf16_to_f32(p[1]);
    p[0] = f32_to_bf16(x0 * c - x1 * s);
    p[1] = f32_to_bf16(x0 * s + x1 * c);
}

__global__ void kv_norm_rope_write_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ dst_kv_cur,
    uint16_t* __restrict__ window_kv_slot0,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(
        dst_kv_cur + static_cast<size_t>(tok) * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        d2[tid] = normed;
        if (tok == 0 && window_kv_slot0 != nullptr) {
            reinterpret_cast<__nv_bfloat162*>(window_kv_slot0)[tid] = normed;
        }
    }
}

// Per-sequence strided kv_norm + RoPE + scatter directly into window_kv[seq_slot][pos % window_size]
__global__ void kv_norm_rope_scatter_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ window_kv_layer,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            window_kv_layer + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * head_dim);
        dst2[tid] = normed;
    }
}

// DeepSeek-V4.1 Compressor: ratio=1 RMSNorm(wkv(x)) or ratio=2 softmax-gated 2-token pool + RMSNorm!
// Supports causal multi-token chunks (B<=64 consecutive tokens of same seq_slot) and zero-cost rollback
// via 32-slot even-pair ring buffer in kv_state_f32/sc_state_f32 ([max_batch, 32, head_dim]).
static constexpr int COMP_STATE_RING = 32;

template <bool WRITE_STATE>
__global__ void compressor_pool_norm_bf16_kernel(
    const float* __restrict__ comp_kv_f32,
    const float* __restrict__ comp_sc_f32,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ kv_state_f32,
    float* __restrict__ sc_state_f32,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (256 pairs = 512 dims)
    int dim2 = head_dim >> 1;
    int pos = pos_ids[tok];
    if constexpr (!WRITE_STATE) {
        if (compress_ratio == 2 && (pos & 1) == 0) return;
    }
    int seq_slot = seq_slots[tok];

    float2 kv_val = (tid < dim2)
        ? reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok) * head_dim)[tid]
        : make_float2(0.0f, 0.0f);

    if (compress_ratio == 2) {
        float2 sc_val = (tid < dim2)
            ? reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok) * head_dim)[tid]
            : make_float2(0.0f, 0.0f);
        int slot = pos & 1;
        int pair_ring = (pos >> 1) & (COMP_STATE_RING - 1);
        size_t state_off = (static_cast<size_t>(seq_slot) * COMP_STATE_RING + pair_ring) * head_dim;
        if (slot == 0) {
            if constexpr (WRITE_STATE) {
                // Small batches (n_tokens <= 62, incl. all decode/DSpark verify steps):
                // every even pair in a sequence maps to a distinct pair_ring mod 32, so writing
                // directly into the 32-slot rollback ring is race-free and supports rollback.
                if (tid < dim2) {
                    reinterpret_cast<float2*>(kv_state_f32 + state_off)[tid] = kv_val;
                    reinterpret_cast<float2*>(sc_state_f32 + state_off)[tid] = sc_val;
                }
            }
            return; // Wait for 2nd token of pair!
        }
        if (tid < dim2) {
            float2 k0, s0;
            // If even partner (pos - 1) is in the same causal multi-token batch at tok - 1, read directly!
            if (tok > 0 && seq_slots[tok - 1] == seq_slot && pos_ids[tok - 1] == pos - 1) {
                k0 = reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok - 1) * head_dim)[tid];
                s0 = reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok - 1) * head_dim)[tid];
            } else {
                k0 = reinterpret_cast<const float2*>(kv_state_f32 + state_off)[tid];
                s0 = reinterpret_cast<const float2*>(sc_state_f32 + state_off)[tid];
            }
            // Softmax over [s0, kv_sc] independently per dimension
            float mx = fmaxf(s0.x, sc_val.x);
            float e0x = expf(s0.x - mx), e1x = expf(sc_val.x - mx);
            float px = (e0x * k0.x + e1x * kv_val.x) / (e0x + e1x);
            float my = fmaxf(s0.y, sc_val.y);
            float e0y = expf(s0.y - my), e1y = expf(sc_val.y - my);
            float py = (e0y * k0.y + e1y * kv_val.y) / (e0y + e1y);
            // Match model.py: kv.to(bf16) before norm
            __nv_bfloat162 b = __floats2bfloat162_rn(px, py);
            kv_val = __bfloat1622float2(b);
        }
    } else if (tid < dim2) {
        __nv_bfloat162 b = __floats2bfloat162_rn(kv_val.x, kv_val.y);
        kv_val = __bfloat1622float2(b);
    }

    float sq = kv_val.x * kv_val.x + kv_val.y * kv_val.y;
    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
        float2 wf = __bfloat1622float2(w2[tid]);
        reinterpret_cast<__nv_bfloat162*>(out_latent_bf16 + static_cast<size_t>(tok) * head_dim)[tid] =
            __floats2bfloat162_rn(kv_val.x * inv_rms * wf.x, kv_val.y * inv_rms * wf.y);
    }
}

// Companion epilogue for n_tokens > 62 (compress_ratio == 2): runs on the same stream strictly
// after read-only compressor_pool_norm_bf16_kernel<false> so trailing dangling even tokens
// (`!partner_in_batch`) never race with CTA tok=0 on aliased pair_ring = (pos >> 1) & 31 slots.
__global__ void compressor_persist_dangling_even_kernel(
    const float* __restrict__ comp_kv_f32,
    const float* __restrict__ comp_sc_f32,
    float* __restrict__ kv_state_f32,
    float* __restrict__ sc_state_f32,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    int n_tokens,
    int head_dim) {
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    for (int tok = static_cast<int>(blockIdx.x); tok < n_tokens; tok += static_cast<int>(gridDim.x)) {
        int pos = pos_ids[tok];
        if ((pos & 1) != 0) continue;
        int seq_slot = seq_slots[tok];
        bool partner_in_batch = (tok + 1 < n_tokens
            && seq_slots[tok + 1] == seq_slot
            && pos_ids[tok + 1] == pos + 1);
        if (partner_in_batch) continue;
        if (tid < dim2) {
            int pair_ring = (pos >> 1) & (COMP_STATE_RING - 1);
            size_t state_off = (static_cast<size_t>(seq_slot) * COMP_STATE_RING + pair_ring) * head_dim;
            reinterpret_cast<float2*>(kv_state_f32 + state_off)[tid] =
                reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok) * head_dim)[tid];
            reinterpret_cast<float2*>(sc_state_f32 + state_off)[tid] =
                reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok) * head_dim)[tid];
        }
    }
}

// Appends index_k (k_norm + RoPE -> index_k_cache) AND RoPE'd compressed latent (-> compress_kv_cache)!
__global__ void indexer_append_k_and_rope_latent_bf16_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ index_k_cache,
    uint16_t* __restrict__ compress_kv_cache,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % compress_ratio) != 0) return;

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) return;
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1)
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(
            index_k_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * index_head_dim);
        kdst[tid] = kn;
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255)
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        __nv_bfloat162* cdst = reinterpret_cast<__nv_bfloat162*>(
            compress_kv_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * head_dim);
        cdst[tid] = lv;
    }
}

// Appends official native FP4 KV caches:
// - index_k (128 dims -> MXFP4 E2M1 + block-32 UE8M0 scale, matching official kernel.py:165-166)
// - compress_kv (512 dims -> NVFP4 E2M1 + block-16 FP8 E4M3FN scale, matching official kernel.py:162-163)
__global__ void __launch_bounds__(256, 4) indexer_append_k_and_rope_latent_fp4_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ index_k_fp4,
    uint8_t* __restrict__ index_k_sf,
    uint8_t* __restrict__ compress_kv_fp4,
    uint8_t* __restrict__ compress_kv_sf,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (pos < 0 || ((pos + 1) % compress_ratio) != 0) return;

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) return;
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;
    const size_t slot_off = static_cast<size_t>(seq_slot) * max_comp_len + comp_slot;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1) -> MXFP4 block-32 UE8M0
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();

    if (tid < 64) {
        float2 kf = make_float2(0.0f, 0.0f);
        if (tid < kdim2) {
            float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
            const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
            float2 wf = __bfloat1622float2(kw2[tid]);
            __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
            int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
            if (tid >= k_rope_start) {
                int pair = tid - k_rope_start;
                float c = cs[pair * 2], s = cs[pair * 2 + 1];
                float2 nf = __bfloat1622float2(kn);
                kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
            }
            kf = __bfloat1622float2(kn);
        }
        // Half-warp (16 threads = 32 elems = 1 MXFP4 block) absmax reduction
        float amax = fmaxf(fabsf(kf.x), fabsf(kf.y));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        if (tid < kdim2) {
            constexpr float MXFP4_FLOOR = 6.0f * 1.1754943508222875e-38f; // 6 * 2^-126
            amax = fmaxf(amax, MXFP4_FLOOR);
            float scaled = __fmul_rn(amax, 1.0f / 6.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
            uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(253, exp_u + 127)));
            float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
            float q0 = fminf(fmaxf(kf.x * inv_s, -6.0f), 6.0f);
            float q1 = fminf(fmaxf(kf.y * inv_s, -6.0f), 6.0f);
            uint8_t packed = static_cast<uint8_t>(
                __nv_cvt_float2_to_fp4x2(make_float2(q0, q1), __NV_E2M1, cudaRoundNearest));
            index_k_fp4[slot_off * static_cast<size_t>(kdim2) + tid] = packed;
            if ((tid & 15) == 0) {
                index_k_sf[slot_off * static_cast<size_t>(index_head_dim >> 5) + (tid >> 4)] = ue8m0;
            }
        }
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255) -> NVFP4 block-16 FP8 E4M3FN
    int hdim2 = head_dim >> 1; // 256
    float2 lf = make_float2(0.0f, 0.0f);
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 rf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(rf.x * c - rf.y * s, rf.x * s + rf.y * c);
        }
        lf = __bfloat1622float2(lv);
    }
    // 8-thread group (8 pairs = 16 elems = 1 NVFP4 block) absmax reduction
    float lamax = fmaxf(fabsf(lf.x), fabsf(lf.y));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        lamax = fmaxf(lamax, __shfl_xor_sync(0xFFFFFFFFu, lamax, off));
    }
    if (tid < hdim2) {
        constexpr float NVFP4_FLOOR = 6.0f * (1.0f / 512.0f); // 6 * 2^-9
        lamax = fmaxf(lamax, NVFP4_FLOOR);
        float raw_s = fminf(__fdiv_rn(lamax, 6.0f), 448.0f);
        uint8_t sf_bits = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3));
        float s_actual = fp8x2_e4m3_to_float2(static_cast<uint16_t>(sf_bits)).x;
        float q0 = fminf(fmaxf(__fdiv_rn(lf.x, s_actual), -6.0f), 6.0f);
        float q1 = fminf(fmaxf(__fdiv_rn(lf.y, s_actual), -6.0f), 6.0f);
        uint8_t packed = static_cast<uint8_t>(
            __nv_cvt_float2_to_fp4x2(make_float2(q0, q1), __NV_E2M1, cudaRoundNearest));
        compress_kv_fp4[slot_off * static_cast<size_t>(hdim2) + tid] = packed;
        if ((tid & 7) == 0) {
            compress_kv_sf[slot_off * static_cast<size_t>(head_dim >> 4) + (tid >> 3)] = sf_bits;
        }
    }
}

__global__ void build_window_topk_idxs_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (t >= window_size) return;
    int pos = pos_ids[tok];
    topk_idxs[static_cast<size_t>(tok) * window_size + t] = (t <= pos) ? ((pos - t) % ring_cap) : -1;
}

// Extract h.mean(dim=2) from [B, hc_mult, dim] into out_main_hidden[tok, target_slot, dim] for DSpark!
__global__ void extract_hc_mean_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    uint16_t* __restrict__ out_main_hidden,
    int target_slot,
    int n_targets,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim8) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    uint4 u0 = __ldg(x4 + idx);
    uint4 u1 = __ldg(x4 + dim8 + idx);
    uint4 u2 = __ldg(x4 + 2 * dim8 + idx);
    uint4 u3 = __ldg(x4 + 3 * dim8 + idx);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        float2 f2 = __bfloat1622float2(b2[j]);
        float2 f3 = __bfloat1622float2(b3[j]);
        ob[j] = __floats2bfloat162_rn(
            (f0.x + f1.x + f2.x + f3.x) * 0.25f,
            (f0.y + f1.y + f2.y + f3.y) * 0.25f);
    }
    uint4* dst4 = reinterpret_cast<uint4*>(
        out_main_hidden + (static_cast<size_t>(tok) * n_targets + target_slot) * dim);
    dst4[idx] = ov;
}

// Build DSpark-5 bidirectional block attention indices:
// slots [0..window_size) = window_kv_cache ring slots (pos - t) % ring_cap for t <= pos (else -1),
// slots [window_size..window_size+block_size) = ring_cap + 0..block_size (self KV of all block_size draft tokens!).
__global__ void build_dspark_topk_idxs_kernel(
    const int32_t* __restrict__ start_pos_ptr,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int block_size) {
    int b_tok = blockIdx.x;
    int t = threadIdx.x;
    int row_stride = window_size + block_size;
    if (t >= row_stride) return;
    int start_pos = start_pos_ptr[0];
    int32_t* out_row = topk_idxs + static_cast<size_t>(b_tok) * row_stride;
    if (t < window_size) {
        out_row[t] = (t <= start_pos) ? ((start_pos - t) % ring_cap) : -1;
    } else {
        out_row[t] = ring_cap + (t - window_size);
    }
}

__global__ void build_dspark_topk_idxs_batch_kernel(
    const int32_t* __restrict__ start_pos_arr,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int block_size) {
    int b_tok = blockIdx.x;
    int stream_idx = b_tok / block_size;
    int t = threadIdx.x;
    int row_stride = window_size + block_size;
    if (t >= row_stride) return;
    int start_pos = start_pos_arr[stream_idx];
    int32_t* out_row = topk_idxs + static_cast<size_t>(b_tok) * row_stride;
    if (t < window_size) {
        out_row[t] = (t <= start_pos) ? ((start_pos - t) % ring_cap) : -1;
    } else {
        out_row[t] = ring_cap + stream_idx * block_size + (t - window_size);
    }
}

// DSpark Markov head: logits[v] += dot(markov_embed[prev_tok], markov_head[v]) + fused stage1 argmax!
static constexpr int DSPARK_AM_BLOCKS = 752; // Exact 4 CTAs/SM x 188 SMs on RTX PRO 6000 SM120!
static std::atomic<float*> g_dspark_am_val_arr[DS_MAX_DEVS] = {};
static std::atomic<uint32_t*> g_dspark_am_idx_arr[DS_MAX_DEVS] = {};
static std::atomic<uint32_t*> g_dspark_am_done_arr[DS_MAX_DEVS] = {};
static std::mutex g_dspark_am_mu[DS_MAX_DEVS];

static inline cudaError_t ensure_dspark_am(
    cudaStream_t st, float** val, uint32_t** idx, uint32_t** done) {
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) return cudaErrorInvalidDevice;
    uint32_t* d_ptr = g_dspark_am_done_arr[d].load(std::memory_order_acquire);
    if (d_ptr != nullptr) {
        *val = g_dspark_am_val_arr[d].load(std::memory_order_relaxed);
        *idx = g_dspark_am_idx_arr[d].load(std::memory_order_relaxed);
        *done = d_ptr;
        return cudaSuccess;
    }
    std::lock_guard<std::mutex> lock(g_dspark_am_mu[d]);
    d_ptr = g_dspark_am_done_arr[d].load(std::memory_order_relaxed);
    if (d_ptr == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t cap_err = cudaStreamIsCapturing(st, &cap);
        if (cap_err != cudaSuccess) return cap_err;
        if (cap != cudaStreamCaptureStatusNone) {
            return cudaErrorStreamCaptureUnsupported;
        }
        float* v_ptr = nullptr;
        uint32_t* i_ptr = nullptr;
        uint32_t* dn_ptr = nullptr;
        cudaError_t err = cudaMalloc(&v_ptr, 16 * DSPARK_AM_BLOCKS * sizeof(float));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&i_ptr, 16 * DSPARK_AM_BLOCKS * sizeof(uint32_t));
        if (err != cudaSuccess) {
            cudaFree(v_ptr);
            return err;
        }
        err = cudaMalloc(&dn_ptr, sizeof(uint32_t));
        if (err != cudaSuccess) {
            cudaFree(i_ptr);
            cudaFree(v_ptr);
            return err;
        }
        err = cudaMemsetAsync(dn_ptr, 0, sizeof(uint32_t), st);
        if (err == cudaSuccess) err = cudaStreamSynchronize(st);
        if (err != cudaSuccess) {
            cudaFree(dn_ptr);
            cudaFree(i_ptr);
            cudaFree(v_ptr);
            return err;
        }
        g_dspark_am_val_arr[d].store(v_ptr, std::memory_order_relaxed);
        g_dspark_am_idx_arr[d].store(i_ptr, std::memory_order_relaxed);
        g_dspark_am_done_arr[d].store(dn_ptr, std::memory_order_release);
        d_ptr = dn_ptr;
    }
    *val = g_dspark_am_val_arr[d].load(std::memory_order_relaxed);
    *idx = g_dspark_am_idx_arr[d].load(std::memory_order_relaxed);
    *done = d_ptr;
    return cudaSuccess;
}

// Zero-CE-blocking Compute-Engine expert table + HBM mask patcher (~1.5us over ATS UVA).
// Never touches the hardware H2D Copy Engine, eliminating 500-700us head-of-line blocking behind swap_stream!
__global__ void patch_expert_tables_kernel(
    const DsExpertPtrPatch* __restrict__ ptr_patches,
    int n_ptr,
    const DsMaskPatch* __restrict__ mask_patches,
    int n_mask) {
    int tid = threadIdx.x;
    if (tid < n_ptr) {
        ptr_patches[tid].dst[0] = ptr_patches[tid].val;
    }
    if (tid < n_mask * 6) {
        int m = tid / 6;
        int w = tid - m * 6;
        mask_patches[m].dst[w] = mask_patches[m].bits[w];
    }
}

// Zero-branch, 640-CTA (4 CTAs/SM), 2x-pipelined SM103 L1::no_allocate.L2::256B 1-launch fused Markov argmax!
// Eliminates Stage-2 kernel launch (10 -> 5 launches) & L1 pollution while remaining 100% bit-exact!
__global__ void __launch_bounds__(256, 4) dspark_markov_add_argmax_s1_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    uint32_t* __restrict__ out_tok_ptr,
    int vocab,
    int rank) {
    __shared__ float s_emb[256];
    uint32_t prev_tok = prev_tok_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    if (threadIdx.x < rank) {
        s_emb[threadIdx.x] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * rank + threadIdx.x));
    }
    __syncthreads();

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;
    int total_warps = gridDim.x * 8;
    int w_global = blockIdx.x * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * rank) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * rank) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(v);
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (ds_argmax_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (ds_argmax_better(fv, fi, pv, pi)) { pv = fv; pi = fi; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) out_tok_ptr[0] = ri;
        }
    }
}

__global__ void dspark_markov_argmax_s2_kernel(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_tok_ptr,
    int n_blocks) {
    int tid = threadIdx.x;
    float v = (tid < n_blocks) ? part_val[tid] : -1e30f;
    uint32_t i = (tid < n_blocks) ? part_idx[tid] : 0xFFFFFFFFu;
    int warp = tid >> 5;
    int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    __shared__ float s_v[16];
    __shared__ uint32_t s_i[16];
    if (lane == 0) { s_v[warp] = v; s_i[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        float rv = (lane < 16) ? s_v[lane] : -1e30f;
        uint32_t ri = (lane < 16) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) out_tok_ptr[0] = ri;
    }
}

// (g_dspark_am_done_arr declared per-device above)
static constexpr int DSPARK_PRUNED_BLOCKS = 188; // Exact 1 CTA/SM on RTX PRO 6000 SM120!

// 100% mathematically bit-exact Cauchy-Schwarz pruned + fused 1-launch DSpark Markov argmax!
// Precomputed m_head_norm[v] = ||m_head[v]||_2 * 1.001 + 1e-4 guarantees |dot(e, h_v)| <= e_norm * m_head_norm[v].
// Starting from valid lower bound LB = logits[v0] + dot(e, m_head[v0]), skips >99% of 66.2MB m_head reads
// while evaluating every surviving candidate with the EXACT same 32-lane uint4 dot product & tie-break!
template <bool WRITE_VAL>
__global__ void __launch_bounds__(256, 4) dspark_markov_pruned_argmax_kernel(
    const float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const float* __restrict__ m_head_norm,
    const uint32_t* __restrict__ prev_tok_ptr,
    const uint32_t* __restrict__ base_v0_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    float* __restrict__ out_val_ptr,
    uint32_t* __restrict__ out_tok_ptr,
    int local_vocab,
    int full_vocab,
    uint32_t vocab_offset) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_emb[256];
    __shared__ float s_ew[8];
    __shared__ float s_e_norm;
    __shared__ float s_lb;
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;

    uint32_t prev_tok = prev_tok_ptr[0];
    uint32_t v0 = base_v0_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(full_vocab) || v0 >= static_cast<uint32_t>(local_vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if constexpr (WRITE_VAL) out_val_ptr[0] = -INFINITY;
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    float ev = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    s_emb[tid] = ev;
    float w_sq = warp_reduce_sum(ev * ev);
    if (lane == 0) s_ew[warp] = w_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? s_ew[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            s_e_norm = sqrtf(tot) * 1.001f + 1e-4f;
        }
    } else if (warp == 1) {
        const uint4* h4 = reinterpret_cast<const uint4*>(
            m_head + static_cast<size_t>(v0) * 256);
        uint4 hv = __ldg(h4 + lane);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
        int base = lane * 8;
        float dot0 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h2[j]);
            dot0 = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot0));
        }
        dot0 = warp_reduce_sum(dot0);
        if (lane == 0) {
            s_lb = __ldg(logits_row + v0) + dot0;
        }
    }
    __syncthreads();

    float e_norm = s_e_norm;
    float best_v = s_lb;
    uint32_t best_i = v0;
    if (!isfinite(e_norm) || !isfinite(best_v)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if constexpr (WRITE_VAL) out_val_ptr[0] = -INFINITY;
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }

    int total_warps = gridDim.x * 8;
    int w_global = blockIdx.x * 8 + warp;
    for (int v_base = w_global * 32; v_base < local_vocab; v_base += total_warps * 32) {
        int v = v_base + lane;
        bool pass = false;
        float lv_base = -INFINITY;
        if (v < local_vocab) {
            lv_base = __ldg(logits_row + v);
            float hn = __ldg(m_head_norm + v);
            pass = isfinite(lv_base) && isfinite(hn) && (fmaf(e_norm, hn, lv_base) >= best_v);
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            int wl = __ffs(mask) - 1;
            mask &= (mask - 1u);
            int cand_v = __shfl_sync(0xFFFFFFFFu, v, wl);
            float cand_logit = __shfl_sync(0xFFFFFFFFu, lv_base, wl);
            const uint4* h4 = reinterpret_cast<const uint4*>(
                m_head + static_cast<size_t>(cand_v) * 256);
            uint4 hv = __ldg(h4 + lane);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = cand_logit + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(cand_v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(cand_v);
                }
            }
            best_v = __shfl_sync(0xFFFFFFFFu, best_v, 0);
        }
    }

    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(rv) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(ri) : "memory");
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        if (tid < static_cast<int>(gridDim.x)) {
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(pv) : "l"(part_val + tid) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(pi) : "l"(part_idx + tid) : "memory");
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) {
            s_bv[warp] = pv;
            s_bi[warp] = pi;
        }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) {
                if constexpr (WRITE_VAL) out_val_ptr[0] = rv;
                out_tok_ptr[0] = (ri == DS_INVALID_TOKEN_ID) ? ri : (ri + vocab_offset);
            }
        }
    }
}

__device__ __forceinline__ uint32_t indexer_score_to_key(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void idx_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void idx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void idx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void indexer_mma_m16n8k16_bf16_f32(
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

// Q-tiled SM103/SM120 BF16->FP32 Tensor Core Lightning Indexer Stage 1 (H=32, D=128).
// Each warp owns 1 Q token (holding all 32 heads in registers across 2x 16-head halves),
// so a CTA processes Q_TILE (8 or 16) Q tokens simultaneously.
// - Per-CTA slot-grouped shared K sweeps: active warps sharing a seq_slot (popcount >= 2, and
//   grp_max_clen <= shared_limit in CANDIDATES_MODE) are grouped into compact slot groups
//   s_grp_slot[0..s_num_grps). For each group, all Q_TILE warps cooperatively stream each 32-key
//   K_idx tile ONCE into 4-stage bank-conflict-free SMEM s_k[4][32][68] via cp.async while only
//   warps belonging to that group run MMA + score writes (100% bit-exact parity with
//   indexer_score_tc_32x128_kernel, eliminating redundant PCIe/C2C index_k reads even in
//   mixed-slot B>=2 DSpark verify batches!).
// - Per-token fallback (singleton active warps OR CANDIDATES_MODE groups with grp_max_clen >
//   shared_limit): ungrouped active warps score their own K stream in lockstep with zero barriers.
template <bool CANDIDATES_MODE, int Q_TILE, bool DIRECT_KEY_SCORES = false>
__global__ void __launch_bounds__(Q_TILE * 32, (Q_TILE == 8 ? 2 : 1))
indexer_score_tc_qtiled_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint16_t* __restrict__ index_k_cache,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    const int q_base = static_cast<int>(blockIdx.x) * Q_TILE;
    const int q_count = min(Q_TILE, n_tokens - q_base);
    if (q_count <= 0) return;

    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ int s_slots[Q_TILE];
    __shared__ int s_clens[Q_TILE];
    __shared__ int s_grp_slot[Q_TILE / 2];
    __shared__ int s_grp_max_clen[Q_TILE / 2];
    __shared__ int s_warp_is_grouped[Q_TILE];
    __shared__ int s_num_grps;
    __shared__ int s_any_active;
    __shared__ int s_any_ungrouped;
    __shared__ int s_max_grp_clen;

    if (tid < Q_TILE) {
        if (tid < q_count) {
            int pos = pos_ids[q_base + tid];
            int clen = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
            s_slots[tid] = seq_slots[q_base + tid];
            s_clens[tid] = clen;
        } else {
            s_slots[tid] = -1;
            s_clens[tid] = 0;
        }
        s_warp_is_grouped[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int shared_limit = 0;
        if constexpr (CANDIDATES_MODE) {
            int64_t lim = DIRECT_KEY_SCORES
                ? (static_cast<int64_t>(cand_topk_blocks) * 48)
                : (static_cast<int64_t>(cand_topk_blocks) * 8);
            int64_t ss = static_cast<int64_t>(score_stride);
            shared_limit = static_cast<int>((lim < ss) ? lim : ss);
        }

        int act = 0;
        int n_grps = 0;
        int max_g_clen = 0;
        int any_ungrp = 0;

        for (int i = 0; i < q_count; ++i) {
            int cl_i = s_clens[i];
            if (cl_i <= index_topk) continue;
            act = 1;
            int sl_i = s_slots[i];

            bool seen = false;
            for (int p = 0; p < i; ++p) {
                if (s_clens[p] > index_topk && s_slots[p] == sl_i) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;

            int cnt = 1;
            int mx_cl = cl_i;
            for (int j = i + 1; j < q_count; ++j) {
                int cl_j = s_clens[j];
                if (cl_j > index_topk && s_slots[j] == sl_i) {
                    ++cnt;
                    if (cl_j > mx_cl) mx_cl = cl_j;
                }
            }

            bool ok_group = (cnt >= 2);
            if constexpr (CANDIDATES_MODE) {
                if (mx_cl > shared_limit) ok_group = false;
            }
            if (ok_group) {
                s_grp_slot[n_grps] = sl_i;
                s_grp_max_clen[n_grps] = mx_cl;
                if (mx_cl > max_g_clen) max_g_clen = mx_cl;
                ++n_grps;
                s_warp_is_grouped[i] = 1;
                for (int j = i + 1; j < q_count; ++j) {
                    if (s_clens[j] > index_topk && s_slots[j] == sl_i) {
                        s_warp_is_grouped[j] = 1;
                    }
                }
            } else {
                any_ungrp = 1;
            }
        }

        s_num_grps = n_grps;
        s_any_active = act;
        s_any_ungrouped = any_ungrp;
        s_max_grp_clen = max_g_clen;
    }
    __syncthreads();

    if (!s_any_active) return;
    if (!s_any_ungrouped && k_split * 32 >= s_max_grp_clen) return;

    const int tok = q_base + warp;
    const int my_clen = (warp < q_count) ? s_clens[warp] : 0;
    const bool warp_active = (warp < q_count) && (my_clen > index_topk);
    const bool warp_grouped = warp_active && (s_warp_is_grouped[warp] != 0);

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w0_lo = 0.0f, w0_hi = 0.0f, w1_lo = 0.0f, w1_hi = 0.0f;
    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    uint32_t qb0[8], qb1[8], qb2[8], qb3[8];
    float* scores = nullptr;

    if (warp_active) {
        const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
        w0_lo = __ldg(w_row + gid) * scale;
        w0_hi = __ldg(w_row + gid + 8) * scale;
        w1_lo = __ldg(w_row + 16 + gid) * scale;
        w1_hi = __ldg(w_row + 24 + gid) * scale;

        const uint32_t* q0_lo = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid) * 128);
        const uint32_t* q0_hi = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid + 8) * 128);
        const uint32_t* q1_lo = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 16 + gid) * 128);
        const uint32_t* q1_hi = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 24 + gid) * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q0_lo + ks * 8 + tid4);
            qa2[ks] = __ldg(q0_lo + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q0_hi + ks * 8 + tid4);
            qa3[ks] = __ldg(q0_hi + ks * 8 + 4 + tid4);
            qb0[ks] = __ldg(q1_lo + ks * 8 + tid4);
            qb2[ks] = __ldg(q1_lo + ks * 8 + 4 + tid4);
            qb1[ks] = __ldg(q1_hi + ks * 8 + tid4);
            qb3[ks] = __ldg(q1_hi + ks * 8 + 4 + tid4);
        }
        scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    }

    const int num_grps = s_num_grps;
    if (num_grps > 0) {
        // 4-stage cp.async bank-conflict-free SMEM: 4 x 32 x 68 u32 = 34,816 B (<48KB static SMEM, 0 occupancy loss!)
        // MUST be alignas(16) because preceding int shared metadata may not be 16B-aligned
        // and cp.async.16 / uint4 stores require strict 16-byte SMEM alignment!
        alignas(16) __shared__ uint32_t s_k[4][32][68];
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        const int t_first = k_split * 32;
        const int step = k_splits * 32;

        for (int g = 0; g < num_grps; ++g) {
            const int grp_max_clen = s_grp_max_clen[g];
            if (t_first >= grp_max_clen) continue;

            const int grp_slot = s_grp_slot[g];
            const bool my_in_grp = warp_grouped && (s_slots[warp] == grp_slot);
            const uint16_t* k_seq = index_k_cache + static_cast<size_t>(grp_slot) * max_comp_len * 128;

            auto load_k_tile = [&](int t_base, int buf) {
#pragma unroll
                for (int idx = tid; idx < 512; idx += Q_TILE * 32) {
                    int r = idx >> 4;   // 0..31
                    int c4 = idx & 15;  // 0..15 (16 x 16B = 256B = 128 BF16)
                    uint4* dst4 = reinterpret_cast<uint4*>(s_k[buf][r]);
                    if (t_base + r < grp_max_clen) {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            k_seq + static_cast<size_t>(t_base + r) * 128);
                        idx_cp_async_16(dst4 + c4, src4 + c4);
                    } else {
                        dst4[c4] = zero4;
                    }
                }
                idx_cp_async_commit();
            };

            load_k_tile(t_first, 0);
            if (t_first + step < grp_max_clen) load_k_tile(t_first + step, 1);
            if (t_first + 2 * step < grp_max_clen) load_k_tile(t_first + 2 * step, 2);

            int iter = 0;
            for (int t_base = t_first; t_base < grp_max_clen; t_base += step, ++iter) {
                int cur_buf = iter & 3;
                int t_prefetch = t_base + 3 * step;
                if (t_prefetch < grp_max_clen) {
                    if (iter > 0) __syncthreads();
                    load_k_tile(t_prefetch, (iter + 3) & 3);
                    idx_cp_async_wait<3>();
                } else if (t_base + 2 * step < grp_max_clen) {
                    idx_cp_async_wait<2>();
                } else if (t_base + step < grp_max_clen) {
                    idx_cp_async_wait<1>();
                } else {
                    idx_cp_async_wait<0>();
                }
                __syncthreads();

                if (my_in_grp && t_base < my_clen) {
                    const uint32_t (*k_cur)[68] = s_k[cur_buf];
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int sub_t = t_base + sub * 8;
                        if (sub_t >= my_clen) break;

                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            uint32_t b0 = k_cur[sub * 8 + gid][ks * 8 + tid4];
                            uint32_t b1 = k_cur[sub * 8 + gid][ks * 8 + 4 + tid4];
                            indexer_mma_m16n8k16_bf16_f32(
                                d0, d1, d2, d3,
                                qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                                b0, b1,
                                d0, d1, d2, d3);
                            indexer_mma_m16n8k16_bf16_f32(
                                e0, e1, e2, e3,
                                qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                                b0, b1,
                                e0, e1, e2, e3);
                        }

                        float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                        float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                        float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                        float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                        if (gid == 0) {
                            int o0 = sub_t + tid4 * 2;
                            int o1 = o0 + 1;
                            if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                            if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                        }
                    }
                }
            }
            // Drain async copies and synchronize CTA before next group reuses s_k.
            idx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Per-token lockstep direct-__ldg path (singleton warps OR CANDIDATES_MODE > shared_limit).
    if (!warp_active || warp_grouped) return;

    const uint16_t* my_k_seq = index_k_cache + static_cast<size_t>(s_slots[warp]) * max_comp_len * 128;
    bool my_use_cands = false;
    if constexpr (CANDIDATES_MODE) {
        my_use_cands = (my_clen > cand_topk_blocks * 8);
    }
    const int total_tiles = my_use_cands ? cand_topk_blocks : ((my_clen + 7) >> 3);
    const int32_t* c_row = my_use_cands
        ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks)
        : nullptr;

    for (int tile = k_split; tile < total_tiles; tile += k_splits) {
        int blk_id = my_use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        bool row_valid = (blk_id >= 0) && ((t_base + gid) < my_clen);
        const uint32_t* k_row = row_valid
            ? reinterpret_cast<const uint32_t*>(my_k_seq + static_cast<size_t>(t_base + gid) * 128)
            : nullptr;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = row_valid ? __ldg(k_row + ks * 8 + tid4) : 0u;
            uint32_t b1 = row_valid ? __ldg(k_row + ks * 8 + 4 + tid4) : 0u;
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                b0, b1,
                d0, d1, d2, d3);
            indexer_mma_m16n8k16_bf16_f32(
                e0, e1, e2, e3,
                qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                b0, b1,
                e0, e1, e2, e3);
        }

        float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
        float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

        float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
        float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

        if (gid == 0) {
            if (my_use_cands && !DIRECT_KEY_SCORES) {
                int o0 = tile * 8 + tid4 * 2;
                int o1 = o0 + 1;
                scores[o0] = (blk_id >= 0 && t_base + tid4 * 2 < my_clen) ? (s0_lo + s0_hi) : -INFINITY;
                scores[o1] = (blk_id >= 0 && t_base + tid4 * 2 + 1 < my_clen) ? (s1_lo + s1_hi) : -INFINITY;
            } else {
                int o0 = t_base + tid4 * 2;
                int o1 = o0 + 1;
                if (blk_id >= 0 && o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                if (blk_id >= 0 && o1 < my_clen) scores[o1] = s1_lo + s1_hi;
            }
        }
    }
}

// Multi-CTA SM103 BF16->FP32 Tensor Core Lightning Indexer Stage 1 (H=32, D=128).
// Holds Q[32, 128] permanently in registers across 2 warps (warp 0: heads 0..15, warp 1: heads 16..31),
// tiles K[t..t+8, 128] through bank-conflict-free SMEM s_k[8][68], and computes all 32x8 dot products
// via 8 mma.m16n8k16 instructions + in-register ReLU*weight + 3-shuffle head reduction.
__global__ void __launch_bounds__(64, 8) indexer_score_tc_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint16_t* __restrict__ index_k_cache,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    int tok = blockIdx.y;
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk || static_cast<int>(blockIdx.x) * 8 >= compress_len) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int seq_slot = seq_slots[tok];

    int h_lo = warp * 16 + gid;
    int h_hi = h_lo + 8;

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w_lo = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_lo) * scale;
    float w_hi = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_hi) * scale;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128);

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
        a2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        a1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
        a3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
    }

    const uint16_t* k_seq = index_k_cache + static_cast<size_t>(seq_slot) * max_comp_len * 128;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    // 68 uint32_t = 272 bytes (17 * 16B): 16-byte aligned rows + zero SMEM bank conflicts across gid=0..7!
    alignas(16) __shared__ uint32_t s_k[8][68];
    __shared__ float s_wsum[2][8];

    int load_r = tid >> 3;
    int load_c4 = tid & 7;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int t_base = static_cast<int>(blockIdx.x) * 8;
         t_base < compress_len;
         t_base += static_cast<int>(gridDim.x) * 8) {
        uint4* dst4 = reinterpret_cast<uint4*>(s_k[load_r]);
        if (t_base + load_r < compress_len) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                k_seq + static_cast<size_t>(t_base + load_r) * 128);
            dst4[load_c4] = __ldg(src4 + load_c4);
            dst4[load_c4 + 8] = __ldg(src4 + load_c4 + 8);
        } else {
            dst4[load_c4] = zero4;
            dst4[load_c4 + 8] = zero4;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = s_k[gid][ks * 8 + tid4];
            uint32_t b1 = s_k[gid][ks * 8 + 4 + tid4];
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                a0[ks], a1[ks], a2[ks], a3[ks],
                b0, b1,
                d0, d1, d2, d3);
        }

        float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
        float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            s_wsum[warp][tid4 * 2] = s0;
            s_wsum[warp][tid4 * 2 + 1] = s1;
        }
        __syncthreads();

        if (tid < 8 && (t_base + tid) < compress_len) {
            scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
        }
    }
}

// Fast exact 2-pass 12-bit (4096-bucket) vectorized float4 Radix Top-K + 0-global-read SMEM finish.
// Cuts global score reads 2.5x (5 passes -> 2 passes), cand_block loads 8x (1 per 8 floats),
// accumulates exact ±0.0f in a per-thread register (0 SMEM atomics, 0 bank conflicts, 0 warp votes
// inside the hot loop; flushed once per warp after Pass 0), uses predicated SMEM atomicAdd for
// non-zero buckets (avoiding SM120 __match_any_sync & __ballot_sync overhead), unions hist[4096]
// with tie_k/tie_i (17.2 KiB SMEM -> 4 CTAs/SM), short-circuits all-zero tie buckets in O(1), and
// scales across all 188 SMs for small decode batches via self-cleaning CUDA-Graph-safe multi-CTA
// split mode (32K L2 tie buffer).
static constexpr int IDX_RADIX12_BUCKETS       = 4096;
static constexpr int IDX_RADIX12_TIE_CAP       = 2048;
static constexpr int IDX_SPLIT_GLOBAL_TIE_CAP  = 32768;
static constexpr int IDX_SPLIT_MAX_TOKS        = 8;

struct alignas(128) IdxRadix12Smem {
    union {
        uint32_t hist[IDX_RADIX12_BUCKETS]; // 16 KiB (Pass 0 + idx_find_best_b12 only)
        struct {
            uint32_t tie_k[IDX_RADIX12_TIE_CAP]; // 8 KiB (Pass 1 + SMEM tie finish)
            int32_t  tie_i[IDX_RADIX12_TIE_CAP]; // 8 KiB (Pass 1 + SMEM tie finish + bitonic sort)
        };
    };
    uint32_t hist8[256]; // 1 KiB (disjoint 8-bit histogram for tie-finish passes)
    uint32_t warp_tot[8];
    uint32_t best_b;
    uint32_t gt_cnt;
    uint32_t tie_cnt;
    uint32_t zero_cnt;
    uint32_t tie_w;
    uint32_t out_cnt;
    int      is_last;
}; // 17.2 KiB static SMEM -> 4-5 CTAs/SM on SM120 (100 KiB SMEM), zero dynamic smem attribute (CUDA-Graph safe)

struct alignas(128) IdxSplitTokState {
    uint32_t out_cnt;
    uint32_t tie_w;
    uint32_t done;
    uint32_t zero_cnt;
    uint32_t _pad[28];
};

struct alignas(128) IdxSplitWorkspace {
    uint32_t         hist[IDX_SPLIT_MAX_TOKS][IDX_RADIX12_BUCKETS];      // 128 KiB
    uint32_t         tie_k[IDX_SPLIT_MAX_TOKS][IDX_SPLIT_GLOBAL_TIE_CAP]; // 1.00 MiB
    int32_t          tie_i[IDX_SPLIT_MAX_TOKS][IDX_SPLIT_GLOBAL_TIE_CAP]; // 1.00 MiB
    IdxSplitTokState state[IDX_SPLIT_MAX_TOKS];                           // 1 KiB
}; // ~2.13 MiB/GPU total; allocated lazily ONCE outside capture, self-reset to 0 by last CTA

static std::atomic<IdxSplitWorkspace*> g_idx_split_ws[DS_MAX_DEVS] = {};
static std::mutex g_idx_split_ws_mu[DS_MAX_DEVS];

static inline IdxSplitWorkspace* try_get_idx_split_ws(cudaStream_t st) {
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) return nullptr;
    IdxSplitWorkspace* ws = g_idx_split_ws[d].load(std::memory_order_acquire);
    if (ws) return ws;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_idx_split_ws_mu[d]);
    ws = g_idx_split_ws[d].load(std::memory_order_relaxed);
    if (ws) return ws;
    IdxSplitWorkspace* ptr = nullptr;
    if (cudaMalloc(&ptr, sizeof(IdxSplitWorkspace)) != cudaSuccess || !ptr) {
        cudaGetLastError();
        return nullptr;
    }
    if (cudaMemsetAsync(ptr, 0, sizeof(IdxSplitWorkspace), st) != cudaSuccess
        || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaFree(ptr);
        cudaGetLastError();
        return nullptr;
    }
    g_idx_split_ws[d].store(ptr, std::memory_order_release);
    return ptr;
}

// Fast 12-bit histogram update: exact ±0.0f (key == 0x80000000u, bucket 2048) accumulates purely in
// a per-thread register (0 SMEM atomics, 0 bank conflicts, 0 warp votes inside the hot loop);
// non-zero keys execute a single predicated SMEM atomicAdd. Flushed once per warp after Pass 0 via
// idx_hist12_flush_zeros() into both s_hist[2048u] and s_zero_cnt.
__device__ __forceinline__ void idx_hist12_add_key(
    uint32_t* s_hist, uint32_t& z_local, uint32_t key) {
    if (key == 0x80000000u) {
        ++z_local;
    } else {
        atomicAdd(&s_hist[key >> 20], 1u);
    }
}

__device__ __forceinline__ void idx_hist12_flush_zeros(
    uint32_t* s_hist, uint32_t* s_zero_cnt, uint32_t z_local) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        z_local += __shfl_down_sync(0xFFFFFFFFu, z_local, off);
    }
    if ((threadIdx.x & 31) == 0 && z_local != 0u) {
        atomicAdd(&s_hist[2048u], z_local);
        atomicAdd(s_zero_cnt, z_local);
    }
}

__device__ __forceinline__ uint32_t idx_ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int32_t idx_ld_cg_s32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void idx_st_cg_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void idx_st_cg_s32(int32_t* p, int32_t v) {
    asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void idx_st_cg_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <int N_POW2>
__device__ __forceinline__ void idx_smem_bitonic_sort_asc(int32_t* s_sort, int tid) {
    static_assert(N_POW2 >= 512 && (N_POW2 & (N_POW2 - 1)) == 0, "N_POW2 must be power of 2 >= 512");
    constexpr int PAIRS_PER_T = N_POW2 / 512;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int p = 0; p < PAIRS_PER_T; ++p) {
                int pair = tid + p * 256;
                int i0 = ((pair & ~(j - 1)) << 1) | (pair & (j - 1));
                int i1 = i0 | j;
                int32_t v0 = s_sort[i0];
                int32_t v1 = s_sort[i1];
                bool asc = ((i0 & k) == 0);
                if ((v0 > v1) == asc) {
                    s_sort[i0] = v1;
                    s_sort[i1] = v0;
                }
            }
            __syncthreads();
        }
    }
}

template <bool USE_CG>
__device__ __forceinline__ void idx_sort_out_smem(
    int32_t* s_sort,
    int32_t* out_dst,
    int out_w,
    int target_k,
    int tid) {
    if (out_w > 1 && target_k <= IDX_RADIX12_TIE_CAP) {
        auto load_val = [&](int idx) -> int32_t {
            if (idx >= out_w) return 0x7FFFFFFF;
            int32_t v = USE_CG ? idx_ld_cg_s32(out_dst + idx) : out_dst[idx];
            return (v < 0) ? 0x7FFFFFFF : v;
        };
        if (target_k <= 512) {
            s_sort[tid] = load_val(tid);
            s_sort[tid + 256] = load_val(tid + 256);
            __syncthreads();
            idx_smem_bitonic_sort_asc<512>(s_sort, tid);
            if (tid < target_k) {
                int32_t v = s_sort[tid];
                out_dst[tid] = (v == 0x7FFFFFFF) ? -1 : v;
            }
            if (tid + 256 < target_k) {
                int32_t v = s_sort[tid + 256];
                out_dst[tid + 256] = (v == 0x7FFFFFFF) ? -1 : v;
            }
        } else if (target_k <= 1024) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = tid + c * 256;
                s_sort[idx] = load_val(idx);
            }
            __syncthreads();
            idx_smem_bitonic_sort_asc<1024>(s_sort, tid);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = tid + c * 256;
                if (idx < target_k) {
                    int32_t v = s_sort[idx];
                    out_dst[idx] = (v == 0x7FFFFFFF) ? -1 : v;
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                int idx = tid + c * 256;
                s_sort[idx] = load_val(idx);
            }
            __syncthreads();
            idx_smem_bitonic_sort_asc<2048>(s_sort, tid);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                int idx = tid + c * 256;
                if (idx < target_k) {
                    int32_t v = s_sort[idx];
                    out_dst[idx] = (v == 0x7FFFFFFF) ? -1 : v;
                }
            }
        }
    } else {
        for (int t = out_w + tid; t < target_k; t += 256) {
            out_dst[t] = -1;
        }
    }
}

__device__ __forceinline__ void idx_find_best_b12(
    IdxRadix12Smem& sm, int target_k, int tid, int warp, int lane) {
    uint32_t loc_sum = 0u;
    const int rev_base = 4095 - tid * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        loc_sum += sm.hist[rev_base - j];
    }
    uint32_t w_inc = loc_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += n;
    }
    if (lane == 31) sm.warp_tot[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) sm.warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
    const uint32_t grp_inc = blk_pre + w_inc;
    const uint32_t grp_exc = grp_inc - loc_sum;
    if (grp_exc < static_cast<uint32_t>(target_k) && grp_inc >= static_cast<uint32_t>(target_k)) {
        uint32_t acc = grp_exc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t c = sm.hist[rev_base - j];
            if (acc + c >= static_cast<uint32_t>(target_k)) {
                sm.best_b = static_cast<uint32_t>(rev_base - j);
                sm.gt_cnt = acc;
                sm.tie_cnt = c;
                break;
            }
            acc += c;
        }
    }
}

__device__ __forceinline__ void idx_find_best_b8(
    IdxRadix12Smem& sm, int rem, int tid, int warp, int lane) {
    uint32_t cnt = sm.hist8[255 - tid];
    uint32_t wi = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
        if (lane >= off) wi += n;
    }
    if (lane == 31) sm.warp_tot[warp] = wi;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) sm.warp_tot[lane] = wt;
    }
    __syncthreads();
    uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
    uint32_t inc = bp + wi;
    uint32_t exc = inc - cnt;
    if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
        sm.best_b = static_cast<uint32_t>(255 - tid);
        sm.gt_cnt = exc;
    }
    __syncthreads();
}

constexpr int IDX_SPLIT_MIN_CLEN = 32768;

template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
__device__ __forceinline__ void indexer_topk_radix12_single_cta_body(
    IdxRadix12Smem& sm,
    int tok,
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos_ids[tok];
    const int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    for (int w = tid; w < window_size; w += 256) {
        out_row[w] = (w <= pos) ? ((pos - w) % ring_cap) : -1;
    }

    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (index_topk <= 0 || compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += 256) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    const bool use_cands = HAS_CANDS && (compress_len > cand_topk_blocks * 8);
    const int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = HAS_CANDS ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks) : nullptr;

    if (scan_len <= index_topk) {
        for (int t = tid; t < index_topk; t += 256) {
            if (t < scan_len) {
                int orig_t = t;
                if constexpr (HAS_CANDS) {
                    if (use_cands) {
                        int blk = __ldg(c_row + (t >> 3));
                        orig_t = (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                    }
                }
                out_row[window_size + t] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            } else {
                out_row[window_size + t] = -1;
            }
        }
        return;
    }

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    // Zero 4096-bucket histogram (16 uint32/thread = 4 uint4 stores) + zero counter
    uint4* h4 = reinterpret_cast<uint4*>(sm.hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h4[i * 256 + tid] = z4;
    }
    if (tid == 0) sm.zero_cnt = 0u;
    __syncthreads();

    // PASS 0: Vectorized float4 12-bit histogram (register-accumulated ±0.0f + predicated SMEM atomicAdd)
    uint32_t z_local = 0u;
    if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
        if (use_cands) {
            for (int b = tid; b < cand_topk_blocks; b += 256) {
                int blk = __ldg(c_row + b);
                int base = blk * 8;
                if (aligned4 && blk >= 0 && base + 8 <= compress_len) {
                    float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + base));
                    float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + base + 4));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v0.x));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v0.y));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v0.z));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v0.w));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v1.x));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v1.y));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v1.z));
                    idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v1.w));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int orig_t = base + j;
                        float v = (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                        idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v));
                    }
                }
            }
        } else if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.x));
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.y));
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.z));
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.w));
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(__ldg(scores + t)));
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(__ldg(scores + t)));
            }
        }
    } else {
        if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.x));
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.y));
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.z));
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(v.w));
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(__ldg(scores + t)));
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(__ldg(scores + t)));
            }
        }
    }
    idx_hist12_flush_zeros(sm.hist, &sm.zero_cnt, z_local);
    __syncthreads();

    idx_find_best_b12(sm, index_topk, tid, warp, lane);
    if (tid == 0) {
        sm.out_cnt = 0u;
        sm.tie_w = 0u;
    }
    __syncthreads();

    const uint32_t best_b = sm.best_b;
    const uint32_t total_ties = sm.tie_cnt;
    const uint32_t zero_cnt = sm.zero_cnt;
    const int rem_needed = index_topk - static_cast<int>(sm.gt_cnt);
    const bool exact_zero_tie = (rem_needed > 0 && best_b == 2048u && zero_cnt == total_ties);
    const bool collect_smem_ties = (!exact_zero_tie && total_ties <= static_cast<uint32_t>(IDX_RADIX12_TIE_CAP));

    // PASS 1: Single vectorized scan — direct emit for b12 > best_b, SMEM collect for b12 == best_b
    // (sm.hist is dead after __syncthreads() above, so sm.tie_k/sm.tie_i union is safe to write).
    auto process_elem = [&](float val, int orig_t) {
        uint32_t k = indexer_score_to_key(val);
        uint32_t b12 = k >> 20;
        if (b12 > best_b) {
            uint32_t p = atomicAdd(&sm.out_cnt, 1u);
            if (p < static_cast<uint32_t>(index_topk)) {
                out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            }
        } else if (b12 == best_b && collect_smem_ties) {
            uint32_t tp = atomicAdd(&sm.tie_w, 1u);
            if (tp < static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)) {
                sm.tie_k[tp] = k;
                sm.tie_i[tp] = orig_t;
            }
        }
    };

    if constexpr (HAS_CANDS) {
        if (use_cands) {
            for (int b = tid; b < cand_topk_blocks; b += 256) {
                int blk = __ldg(c_row + b);
                int orig_base = (blk >= 0) ? (blk * 8) : compress_len;
                if constexpr (FULL_SCORE_STRIDE) {
                    if (aligned4 && blk >= 0 && orig_base + 8 <= compress_len) {
                        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + orig_base));
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + orig_base + 4));
                        process_elem(v0.x, orig_base + 0); process_elem(v0.y, orig_base + 1);
                        process_elem(v0.z, orig_base + 2); process_elem(v0.w, orig_base + 3);
                        process_elem(v1.x, orig_base + 4); process_elem(v1.y, orig_base + 5);
                        process_elem(v1.z, orig_base + 6); process_elem(v1.w, orig_base + 7);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            int orig_t = orig_base + j;
                            float v = (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                            process_elem(v, (blk >= 0) ? orig_t : compress_len);
                        }
                    }
                } else {
                    int s_base = b * 8;
                    if (aligned4) {
                        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + s_base));
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + s_base + 4));
                        process_elem(v0.x, orig_base + 0); process_elem(v0.y, orig_base + 1);
                        process_elem(v0.z, orig_base + 2); process_elem(v0.w, orig_base + 3);
                        process_elem(v1.x, orig_base + 4); process_elem(v1.y, orig_base + 5);
                        process_elem(v1.z, orig_base + 6); process_elem(v1.w, orig_base + 7);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            process_elem(__ldg(scores + s_base + j), orig_base + j);
                        }
                    }
                }
            }
        } else if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                int base = i << 2;
                process_elem(v.x, base + 0); process_elem(v.y, base + 1);
                process_elem(v.z, base + 2); process_elem(v.w, base + 3);
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                process_elem(__ldg(scores + t), t);
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                process_elem(__ldg(scores + t), t);
            }
        }
    } else {
        if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                int base = i << 2;
                process_elem(v.x, base + 0); process_elem(v.y, base + 1);
                process_elem(v.z, base + 2); process_elem(v.w, base + 3);
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                process_elem(__ldg(scores + t), t);
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                process_elem(__ldg(scores + t), t);
            }
        }
    }
    __syncthreads();

    // Fast path: O(1) exact-zero short-circuit OR 0-global-read SMEM finish (sm.hist8)
    uint32_t asc_tie_thresh = 0u;
    int asc_tie_rem = 0;
    bool need_asc_tie_scan = false;
    if (exact_zero_tie) {
        asc_tie_thresh = 0x80000000u;
        asc_tie_rem = rem_needed;
        need_asc_tie_scan = true;
    } else if (rem_needed > 0 && collect_smem_ties) {
        const int n_ties = static_cast<int>(min(sm.tie_w, static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)));
        if (n_ties <= rem_needed) {
            const int base_out = static_cast<int>(sm.out_cnt);
            for (int i = tid; i < n_ties; i += 256) {
                int p = base_out + i;
                if (p < index_topk) {
                    int orig_t = sm.tie_i[i];
                    out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                }
            }
            if (tid == 0) {
                sm.out_cnt = min(static_cast<uint32_t>(index_topk), static_cast<uint32_t>(base_out + n_ties));
            }
            __syncthreads();
        } else {
            uint32_t prefix = best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = rem_needed;
            const int shifts[3] = {12, 4, 0};
            const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = bmasks[pass];
                sm.hist8[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < n_ties; i += 256) {
                    uint32_t k = sm.tie_k[i];
                    if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
                }
                __syncthreads();
                idx_find_best_b8(sm, rem, tid, warp, lane);
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
            const uint32_t thresh = prefix;
            const uint32_t eq_cnt = sm.hist8[sm.best_b];
            for (int i = tid; i < n_ties; i += 256) {
                if (sm.tie_k[i] > thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(index_topk)) {
                        int orig_t = sm.tie_i[i];
                        out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                    }
                }
            }
            __syncthreads();
            if (eq_cnt <= static_cast<uint32_t>(rem)) {
                for (int i = tid; i < n_ties; i += 256) {
                    if (sm.tie_k[i] == thresh) {
                        uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                        if (p < static_cast<uint32_t>(index_topk)) {
                            int orig_t = sm.tie_i[i];
                            out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                        }
                    }
                }
                __syncthreads();
            } else if (rem > 0) {
                asc_tie_thresh = thresh;
                asc_tie_rem = rem;
                need_asc_tie_scan = true;
            }
        }
    } else if (rem_needed > 0) {
        // Rare exact global fallback when > 2048 non-zero elements share the exact same top 12 bits
        uint32_t prefix = best_b << 20;
        uint32_t pmask = 0xFFF00000u;
        int rem = rem_needed;
        const int shifts[3] = {12, 4, 0};
        const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
        auto load_s = [&](int t) -> float {
            if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    int orig_t = blk * 8 + (t & 7);
                    return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                }
            }
            return __ldg(scores + t);
        };
        auto get_orig_t = [&](int t) -> int {
            if constexpr (HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    return (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                }
            }
            return t;
        };
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = bmasks[pass];
            sm.hist8[tid] = 0u;
            __syncthreads();
            for (int t = tid; t < scan_len; t += 256) {
                uint32_t k = indexer_score_to_key(load_s(t));
                if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            idx_find_best_b8(sm, rem, tid, warp, lane);
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_cnt = sm.hist8[sm.best_b];
        for (int t = tid; t < scan_len; t += 256) {
            uint32_t k = indexer_score_to_key(load_s(t));
            if ((k >> 20) == best_b && k > thresh) {
                uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                if (p < static_cast<uint32_t>(index_topk)) {
                    int orig_t = get_orig_t(t);
                    out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                }
            }
        }
        __syncthreads();
        if (eq_cnt <= static_cast<uint32_t>(rem)) {
            for (int t = tid; t < scan_len; t += 256) {
                uint32_t k = indexer_score_to_key(load_s(t));
                if (k == thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(index_topk)) {
                        int orig_t = get_orig_t(t);
                        out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                    }
                }
            }
            __syncthreads();
        } else if (rem > 0) {
            asc_tie_thresh = thresh;
            asc_tie_rem = rem;
            need_asc_tie_scan = true;
        }
    }

    // Deterministic ascending tie-break scan (only runs when multiple indices tie exactly at thresh
    // and exceed remaining top-K capacity, e.g. all-equal scores).
    if (need_asc_tie_scan && asc_tie_rem > 0) {
        auto load_s = [&](int t) -> float {
            if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    int orig_t = blk * 8 + (t & 7);
                    return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                }
            }
            return __ldg(scores + t);
        };
        auto get_orig_t = [&](int t) -> int {
            if constexpr (HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    return (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                }
            }
            return t;
        };
        int eq_taken = 0;
        const int base_out = static_cast<int>(sm.out_cnt);
        const unsigned lane_lt_mask = (1u << lane) - 1u;
        for (int base = 0; base < scan_len && eq_taken < asc_tie_rem; base += 256) {
            int t = base + tid;
            int is_eq = 0;
            if (t < scan_len) {
                uint32_t k = indexer_score_to_key(load_s(t));
                if (k == asc_tie_thresh) is_eq = 1;
            }
            unsigned ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
            int w_pre = __popc(ballot & lane_lt_mask);
            if (lane == 0) sm.warp_tot[warp] = static_cast<uint32_t>(__popc(ballot));
            __syncthreads();
            int b_pre = w_pre;
            int chunk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) b_pre += static_cast<int>(sm.warp_tot[w]);
                chunk += static_cast<int>(sm.warp_tot[w]);
            }
            if (is_eq && (eq_taken + b_pre) < asc_tie_rem) {
                int p = base_out + eq_taken + b_pre;
                if (p < index_topk) {
                    int orig_t = get_orig_t(t);
                    out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                }
            }
            eq_taken += chunk;
            __syncthreads();
        }
        if (tid == 0) {
            sm.out_cnt = min(
                static_cast<uint32_t>(index_topk),
                static_cast<uint32_t>(base_out + min(eq_taken, asc_tie_rem)));
        }
        __syncthreads();
    }

    const int out_w = static_cast<int>(min(sm.out_cnt, static_cast<uint32_t>(index_topk)));
    idx_sort_out_smem<false>(sm.tie_i, out_row + window_size, out_w, index_topk, tid);
}

template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix12_v2_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    __shared__ IdxRadix12Smem sm;
    indexer_topk_radix12_single_cta_body<FULL_SCORE_STRIDE, HAS_CANDS>(
        sm, static_cast<int>(blockIdx.x), pos_ids, score_scratch, cand_blocks, topk_idxs,
        window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
}

// Multi-CTA split Radix-12 Top-K Kernel 1 (Histogram):
// grid = (S, n_tokens), block = 256. Each CTA builds a 4096-bucket SMEM histogram (register-accumulated
// ±0.0f + predicated atomicAdd) over its disjoint slice and flushes only non-zero buckets to ws->hist[tok].
template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix12_split_hist_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    IdxSplitWorkspace* __restrict__ ws,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    __shared__ uint32_t s_hist[IDX_RADIX12_BUCKETS];
    __shared__ uint32_t s_zero_cnt;

    const int split_id = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;

    const int pos = pos_ids[tok];
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (index_topk <= 0 || compress_len <= index_topk || compress_len <= IDX_SPLIT_MIN_CLEN) return;

    const bool use_cands = HAS_CANDS && (compress_len > cand_topk_blocks * 8);
    const int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    if (scan_len <= index_topk) return;

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = HAS_CANDS ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks) : nullptr;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    uint4* h4 = reinterpret_cast<uint4*>(s_hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h4[i * 256 + tid] = z4;
    }
    if (tid == 0) s_zero_cnt = 0u;
    __syncthreads();

    uint32_t z_local = 0u;
    if constexpr (HAS_CANDS) {
        if (use_cands) {
            const int blk_per = (cand_topk_blocks + num_splits - 1) / num_splits;
            const int b_begin = min(cand_topk_blocks, split_id * blk_per);
            const int b_end = min(cand_topk_blocks, b_begin + blk_per);
            for (int b = b_begin + tid; b < b_end; b += 256) {
                if constexpr (FULL_SCORE_STRIDE) {
                    int blk = __ldg(c_row + b);
                    int base = blk * 8;
                    if (aligned4 && blk >= 0 && base + 8 <= compress_len) {
                        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + base));
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + base + 4));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.x));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.y));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.z));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.w));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.x));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.y));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.z));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.w));
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            int orig_t = base + j;
                            float v = (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                            idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v));
                        }
                    }
                } else {
                    int s_base = b * 8;
                    if (aligned4) {
                        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + s_base));
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + s_base + 4));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.x));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.y));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.z));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v0.w));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.x));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.y));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.z));
                        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v1.w));
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(__ldg(scores + s_base + j)));
                        }
                    }
                }
            }
        } else if (aligned4) {
            const int n4 = scan_len >> 2;
            const int n4_per = (n4 + num_splits - 1) / num_splits;
            const int i4_begin = min(n4, split_id * n4_per);
            const int i4_end = min(n4, i4_begin + n4_per);
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = i4_begin + tid; i < i4_end; i += 256) {
                float4 v = __ldg(s4 + i);
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.x));
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.y));
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.z));
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.w));
            }
            if (split_id == 0) {
                for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                    idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(__ldg(scores + t)));
                }
            }
        } else {
            const int t_per = (scan_len + num_splits - 1) / num_splits;
            const int t_begin = min(scan_len, split_id * t_per);
            const int t_end = min(scan_len, t_begin + t_per);
            for (int t = t_begin + tid; t < t_end; t += 256) {
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(__ldg(scores + t)));
            }
        }
    } else {
        if (aligned4) {
            const int n4 = scan_len >> 2;
            const int n4_per = (n4 + num_splits - 1) / num_splits;
            const int i4_begin = min(n4, split_id * n4_per);
            const int i4_end = min(n4, i4_begin + n4_per);
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = i4_begin + tid; i < i4_end; i += 256) {
                float4 v = __ldg(s4 + i);
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.x));
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.y));
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.z));
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(v.w));
            }
            if (split_id == 0) {
                for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                    idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(__ldg(scores + t)));
                }
            }
        } else {
            const int t_per = (scan_len + num_splits - 1) / num_splits;
            const int t_begin = min(scan_len, split_id * t_per);
            const int t_end = min(scan_len, t_begin + t_per);
            for (int t = t_begin + tid; t < t_end; t += 256) {
                idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(__ldg(scores + t)));
            }
        }
    }
    idx_hist12_flush_zeros(s_hist, &s_zero_cnt, z_local);
    __syncthreads();

    uint32_t* g_hist_tok = ws->hist[tok];
    for (int b = tid; b < IDX_RADIX12_BUCKETS; b += 256) {
        uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(&g_hist_tok[b], c);
        }
    }
    if (tid == 0 && s_zero_cnt != 0u) {
        atomicAdd(&ws->state[tok].zero_cnt, s_zero_cnt);
    }
}

// Multi-CTA split Radix-12 Top-K Kernel 2 (Emit + Last-Arriver Tie-Finish + Sort + Self-Clean):
// grid = (S, n_tokens), block = 256. Unconditionally resets ws->hist[tok] and ws->state[tok] to 0.
template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix12_split_emit_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    IdxSplitWorkspace* __restrict__ ws,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    __shared__ IdxRadix12Smem sm;

    const int split_id = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos = pos_ids[tok];
    const int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (compress_len <= IDX_SPLIT_MIN_CLEN) {
        if (split_id == 0) {
            indexer_topk_radix12_single_cta_body<FULL_SCORE_STRIDE, HAS_CANDS>(
                sm, tok, pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
        }
        return;
    }
    if (index_topk <= 0 || compress_len <= index_topk) {
        if (split_id == 0) {
            for (int w = tid; w < window_size; w += 256) {
                out_row[w] = (w <= pos) ? ((pos - w) % ring_cap) : -1;
            }
            for (int t = tid; t < index_topk; t += 256) {
                out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
            }
        }
        return;
    }

    const bool use_cands = HAS_CANDS && (compress_len > cand_topk_blocks * 8);
    const int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = HAS_CANDS ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks) : nullptr;

    if (scan_len <= index_topk) {
        if (split_id == 0) {
            for (int w = tid; w < window_size; w += 256) {
                out_row[w] = (w <= pos) ? ((pos - w) % ring_cap) : -1;
            }
            for (int t = tid; t < index_topk; t += 256) {
                if (t < scan_len) {
                    int orig_t = t;
                    if constexpr (HAS_CANDS) {
                        if (use_cands) {
                            int blk = __ldg(c_row + (t >> 3));
                            orig_t = (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                        }
                    }
                    out_row[window_size + t] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
                } else {
                    out_row[window_size + t] = -1;
                }
            }
        }
        return;
    }

    uint32_t* g_hist_tok = ws->hist[tok];
    const uint4* gh4 = reinterpret_cast<const uint4*>(g_hist_tok);
    uint4* sh4 = reinterpret_cast<uint4*>(sm.hist);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sh4[i * 256 + tid] = gh4[i * 256 + tid];
    }
    __syncthreads();

    idx_find_best_b12(sm, index_topk, tid, warp, lane);
    __syncthreads();

    const uint32_t best_b = sm.best_b;
    const uint32_t total_ties = sm.tie_cnt;
    const int rem_needed = index_topk - static_cast<int>(sm.gt_cnt);

    IdxSplitTokState* st_tok = &ws->state[tok];
    const uint32_t zero_cnt = idx_ld_cg_u32(&st_tok->zero_cnt);
    const bool exact_zero_tie = (rem_needed > 0 && best_b == 2048u && zero_cnt == total_ties);
    const bool collect_global_ties =
        (!exact_zero_tie && total_ties <= static_cast<uint32_t>(IDX_SPLIT_GLOBAL_TIE_CAP));
    uint32_t* g_tie_k_tok = ws->tie_k[tok];
    int32_t* g_tie_i_tok = ws->tie_i[tok];
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    auto process_elem = [&](float val, int orig_t) {
        uint32_t k = indexer_score_to_key(val);
        uint32_t b12 = k >> 20;
        if (b12 > best_b) {
            uint32_t p = atomicAdd(&st_tok->out_cnt, 1u);
            if (p < static_cast<uint32_t>(index_topk)) {
                idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
            }
        } else if (b12 == best_b && collect_global_ties) {
            uint32_t tp = atomicAdd(&st_tok->tie_w, 1u);
            if (tp < static_cast<uint32_t>(IDX_SPLIT_GLOBAL_TIE_CAP)) {
                idx_st_cg_u32(g_tie_k_tok + tp, k);
                idx_st_cg_s32(g_tie_i_tok + tp, orig_t);
            }
        }
    };

    if constexpr (HAS_CANDS) {
        if (use_cands) {
            const int blk_per = (cand_topk_blocks + num_splits - 1) / num_splits;
            const int b_begin = min(cand_topk_blocks, split_id * blk_per);
            const int b_end = min(cand_topk_blocks, b_begin + blk_per);
            for (int b = b_begin + tid; b < b_end; b += 256) {
                int blk = __ldg(c_row + b);
                int orig_base = (blk >= 0) ? (blk * 8) : compress_len;
                if constexpr (FULL_SCORE_STRIDE) {
                    if (aligned4 && blk >= 0 && orig_base + 8 <= compress_len) {
                        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + orig_base));
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + orig_base + 4));
                        process_elem(v0.x, orig_base + 0); process_elem(v0.y, orig_base + 1);
                        process_elem(v0.z, orig_base + 2); process_elem(v0.w, orig_base + 3);
                        process_elem(v1.x, orig_base + 4); process_elem(v1.y, orig_base + 5);
                        process_elem(v1.z, orig_base + 6); process_elem(v1.w, orig_base + 7);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            int orig_t = orig_base + j;
                            float v = (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                            process_elem(v, (blk >= 0) ? orig_t : compress_len);
                        }
                    }
                } else {
                    int s_base = b * 8;
                    if (aligned4) {
                        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + s_base));
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + s_base + 4));
                        process_elem(v0.x, orig_base + 0); process_elem(v0.y, orig_base + 1);
                        process_elem(v0.z, orig_base + 2); process_elem(v0.w, orig_base + 3);
                        process_elem(v1.x, orig_base + 4); process_elem(v1.y, orig_base + 5);
                        process_elem(v1.z, orig_base + 6); process_elem(v1.w, orig_base + 7);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            process_elem(__ldg(scores + s_base + j), orig_base + j);
                        }
                    }
                }
            }
        } else if (aligned4) {
            const int n4 = scan_len >> 2;
            const int n4_per = (n4 + num_splits - 1) / num_splits;
            const int i4_begin = min(n4, split_id * n4_per);
            const int i4_end = min(n4, i4_begin + n4_per);
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = i4_begin + tid; i < i4_end; i += 256) {
                float4 v = __ldg(s4 + i);
                int base = i << 2;
                process_elem(v.x, base + 0); process_elem(v.y, base + 1);
                process_elem(v.z, base + 2); process_elem(v.w, base + 3);
            }
            if (split_id == 0) {
                for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                    process_elem(__ldg(scores + t), t);
                }
            }
        } else {
            const int t_per = (scan_len + num_splits - 1) / num_splits;
            const int t_begin = min(scan_len, split_id * t_per);
            const int t_end = min(scan_len, t_begin + t_per);
            for (int t = t_begin + tid; t < t_end; t += 256) {
                process_elem(__ldg(scores + t), t);
            }
        }
    } else {
        if (aligned4) {
            const int n4 = scan_len >> 2;
            const int n4_per = (n4 + num_splits - 1) / num_splits;
            const int i4_begin = min(n4, split_id * n4_per);
            const int i4_end = min(n4, i4_begin + n4_per);
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = i4_begin + tid; i < i4_end; i += 256) {
                float4 v = __ldg(s4 + i);
                int base = i << 2;
                process_elem(v.x, base + 0); process_elem(v.y, base + 1);
                process_elem(v.z, base + 2); process_elem(v.w, base + 3);
            }
            if (split_id == 0) {
                for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                    process_elem(__ldg(scores + t), t);
                }
            }
        } else {
            const int t_per = (scan_len + num_splits - 1) / num_splits;
            const int t_begin = min(scan_len, split_id * t_per);
            const int t_end = min(scan_len, t_begin + t_per);
            for (int t = t_begin + tid; t < t_end; t += 256) {
                process_elem(__ldg(scores + t), t);
            }
        }
    }

    // GPU-scope release of all CTA writes before last-arriver election
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(&st_tok->done) : "memory");
        sm.is_last = (old == static_cast<uint32_t>(num_splits - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sm.is_last) return;

    // Last CTA: populate window slots, capture counters, and UNCONDITIONALLY self-clean ws->hist/state
    for (int w = tid; w < window_size; w += 256) {
        out_row[w] = (w <= pos) ? ((pos - w) % ring_cap) : -1;
    }
    if (tid == 0) {
        sm.out_cnt = idx_ld_cg_u32(&st_tok->out_cnt);
        sm.tie_w = idx_ld_cg_u32(&st_tok->tie_w);
    }
    __syncthreads();

    uint4* gh4_dst = reinterpret_cast<uint4*>(g_hist_tok);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        idx_st_cg_u4(gh4_dst + i * 256 + tid, z4);
    }
    if (tid == 0) {
        idx_st_cg_u32(&st_tok->out_cnt, 0u);
        idx_st_cg_u32(&st_tok->tie_w, 0u);
        idx_st_cg_u32(&st_tok->done, 0u);
        idx_st_cg_u32(&st_tok->zero_cnt, 0u);
    }

    uint32_t asc_tie_thresh = 0u;
    int asc_tie_rem = 0;
    bool need_asc_tie_scan = false;
    if (exact_zero_tie) {
        asc_tie_thresh = 0x80000000u;
        asc_tie_rem = rem_needed;
        need_asc_tie_scan = true;
    } else if (rem_needed > 0 && total_ties <= static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)) {
        const int n_ties = static_cast<int>(min(sm.tie_w, static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)));
        for (int i = tid; i < n_ties; i += 256) {
            sm.tie_k[i] = idx_ld_cg_u32(g_tie_k_tok + i);
            sm.tie_i[i] = idx_ld_cg_s32(g_tie_i_tok + i);
        }
        __syncthreads();
        if (n_ties <= rem_needed) {
            const int base_out = static_cast<int>(sm.out_cnt);
            for (int i = tid; i < n_ties; i += 256) {
                int p = base_out + i;
                if (p < index_topk) {
                    int orig_t = sm.tie_i[i];
                    idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                }
            }
            if (tid == 0) {
                sm.out_cnt = min(static_cast<uint32_t>(index_topk), static_cast<uint32_t>(base_out + n_ties));
            }
            __syncthreads();
        } else {
            uint32_t prefix = best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = rem_needed;
            const int shifts[3] = {12, 4, 0};
            const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = bmasks[pass];
                sm.hist8[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < n_ties; i += 256) {
                    uint32_t k = sm.tie_k[i];
                    if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
                }
                __syncthreads();
                idx_find_best_b8(sm, rem, tid, warp, lane);
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
            const uint32_t thresh = prefix;
            const uint32_t eq_cnt = sm.hist8[sm.best_b];
            for (int i = tid; i < n_ties; i += 256) {
                if (sm.tie_k[i] > thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(index_topk)) {
                        int orig_t = sm.tie_i[i];
                        idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                    }
                }
            }
            __syncthreads();
            if (eq_cnt <= static_cast<uint32_t>(rem)) {
                for (int i = tid; i < n_ties; i += 256) {
                    if (sm.tie_k[i] == thresh) {
                        uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                        if (p < static_cast<uint32_t>(index_topk)) {
                            int orig_t = sm.tie_i[i];
                            idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                        }
                    }
                }
                __syncthreads();
            } else if (rem > 0) {
                asc_tie_thresh = thresh;
                asc_tie_rem = rem;
                need_asc_tie_scan = true;
            }
        }
    } else if (rem_needed > 0 && collect_global_ties) {
        // L2-hot global tie-buffer finish (2048 < total_ties <= 32768): avoids 5x full score-array rescans!
        const int n_ties = static_cast<int>(min(sm.tie_w, static_cast<uint32_t>(IDX_SPLIT_GLOBAL_TIE_CAP)));
        if (n_ties <= rem_needed) {
            const int base_out = static_cast<int>(sm.out_cnt);
            for (int i = tid; i < n_ties; i += 256) {
                int p = base_out + i;
                if (p < index_topk) {
                    int orig_t = idx_ld_cg_s32(g_tie_i_tok + i);
                    idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                }
            }
            if (tid == 0) {
                sm.out_cnt = min(static_cast<uint32_t>(index_topk), static_cast<uint32_t>(base_out + n_ties));
            }
            __syncthreads();
        } else {
            uint32_t prefix = best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = rem_needed;
            const int shifts[3] = {12, 4, 0};
            const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = bmasks[pass];
                sm.hist8[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < n_ties; i += 256) {
                    uint32_t k = idx_ld_cg_u32(g_tie_k_tok + i);
                    if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
                }
                __syncthreads();
                idx_find_best_b8(sm, rem, tid, warp, lane);
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
            const uint32_t thresh = prefix;
            const uint32_t eq_cnt = sm.hist8[sm.best_b];
            for (int i = tid; i < n_ties; i += 256) {
                if (idx_ld_cg_u32(g_tie_k_tok + i) > thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(index_topk)) {
                        int orig_t = idx_ld_cg_s32(g_tie_i_tok + i);
                        idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                    }
                }
            }
            __syncthreads();
            if (eq_cnt <= static_cast<uint32_t>(rem)) {
                for (int i = tid; i < n_ties; i += 256) {
                    if (idx_ld_cg_u32(g_tie_k_tok + i) == thresh) {
                        uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                        if (p < static_cast<uint32_t>(index_topk)) {
                            int orig_t = idx_ld_cg_s32(g_tie_i_tok + i);
                            idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                        }
                    }
                }
                __syncthreads();
            } else if (rem > 0) {
                asc_tie_thresh = thresh;
                asc_tie_rem = rem;
                need_asc_tie_scan = true;
            }
        }
    } else if (rem_needed > 0) {
        uint32_t prefix = best_b << 20;
        uint32_t pmask = 0xFFF00000u;
        int rem = rem_needed;
        const int shifts[3] = {12, 4, 0};
        const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
        auto load_s = [&](int t) -> float {
            if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    int orig_t = blk * 8 + (t & 7);
                    return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                }
            }
            return __ldg(scores + t);
        };
        auto get_orig_t = [&](int t) -> int {
            if constexpr (HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    return (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                }
            }
            return t;
        };
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = bmasks[pass];
            sm.hist8[tid] = 0u;
            __syncthreads();
            for (int t = tid; t < scan_len; t += 256) {
                uint32_t k = indexer_score_to_key(load_s(t));
                if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            idx_find_best_b8(sm, rem, tid, warp, lane);
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_cnt = sm.hist8[sm.best_b];
        for (int t = tid; t < scan_len; t += 256) {
            uint32_t k = indexer_score_to_key(load_s(t));
            if ((k >> 20) == best_b && k > thresh) {
                uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                if (p < static_cast<uint32_t>(index_topk)) {
                    int orig_t = get_orig_t(t);
                    idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                }
            }
        }
        __syncthreads();
        if (eq_cnt <= static_cast<uint32_t>(rem)) {
            for (int t = tid; t < scan_len; t += 256) {
                uint32_t k = indexer_score_to_key(load_s(t));
                if (k == thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(index_topk)) {
                        int orig_t = get_orig_t(t);
                        idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                    }
                }
            }
            __syncthreads();
        } else if (rem > 0) {
            asc_tie_thresh = thresh;
            asc_tie_rem = rem;
            need_asc_tie_scan = true;
        }
    }

    if (need_asc_tie_scan && asc_tie_rem > 0) {
        auto load_s = [&](int t) -> float {
            if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    int orig_t = blk * 8 + (t & 7);
                    return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                }
            }
            return __ldg(scores + t);
        };
        auto get_orig_t = [&](int t) -> int {
            if constexpr (HAS_CANDS) {
                if (use_cands) {
                    int blk = __ldg(c_row + (t >> 3));
                    return (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                }
            }
            return t;
        };
        int eq_taken = 0;
        const int base_out = static_cast<int>(sm.out_cnt);
        const unsigned lane_lt_mask = (1u << lane) - 1u;
        for (int base = 0; base < scan_len && eq_taken < asc_tie_rem; base += 256) {
            int t = base + tid;
            int is_eq = 0;
            if (t < scan_len) {
                uint32_t k = indexer_score_to_key(load_s(t));
                if (k == asc_tie_thresh) is_eq = 1;
            }
            unsigned ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
            int w_pre = __popc(ballot & lane_lt_mask);
            if (lane == 0) sm.warp_tot[warp] = static_cast<uint32_t>(__popc(ballot));
            __syncthreads();
            int b_pre = w_pre;
            int chunk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) b_pre += static_cast<int>(sm.warp_tot[w]);
                chunk += static_cast<int>(sm.warp_tot[w]);
            }
            if (is_eq && (eq_taken + b_pre) < asc_tie_rem) {
                int p = base_out + eq_taken + b_pre;
                if (p < index_topk) {
                    int orig_t = get_orig_t(t);
                    idx_st_cg_s32(out_row + window_size + p, (orig_t < compress_len) ? (ring_cap + orig_t) : -1);
                }
            }
            eq_taken += chunk;
            __syncthreads();
        }
        if (tid == 0) {
            sm.out_cnt = min(
                static_cast<uint32_t>(index_topk),
                static_cast<uint32_t>(base_out + min(eq_taken, asc_tie_rem)));
        }
        __syncthreads();
    }

    const int out_w = static_cast<int>(min(sm.out_cnt, static_cast<uint32_t>(index_topk)));
    idx_sort_out_smem<true>(sm.tie_i, out_row + window_size, out_w, index_topk, tid);
}

template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
static inline void launch_indexer_topk_radix12(
    const int32_t* pos_ids,
    const float* score_scratch,
    const int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks,
    cudaStream_t st) {
    // Multi-CTA split Radix-12 only wins on small decode batches (n_tokens <= 8) with full-scan
    // (!HAS_CANDS) at >64K context (compress_len > 32768) where 1 CTA/tok leaves >95% of SMs idle.
    // For HAS_CANDS=true (<=8,192 keys) or n_tokens > 8, single-CTA radix12_v2 avoids 2nd launch
    // and multi-MB global ws->hist traffic.
    if constexpr (!HAS_CANDS) {
        const int S = (n_tokens <= 8 && max_comp_len > IDX_SPLIT_MIN_CLEN)
            ? min(64, max(1, 188 / n_tokens))
            : 1;
        IdxSplitWorkspace* ws = (S >= 2 && n_tokens <= IDX_SPLIT_MAX_TOKS && index_topk <= IDX_RADIX12_TIE_CAP)
            ? try_get_idx_split_ws(st)
            : nullptr;
        if (ws) {
            dim3 grid(S, n_tokens);
            indexer_topk_radix12_split_hist_kernel<FULL_SCORE_STRIDE, HAS_CANDS><<<grid, 256, 0, st>>>(
                pos_ids, score_scratch, cand_blocks, ws,
                index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            indexer_topk_radix12_split_emit_kernel<FULL_SCORE_STRIDE, HAS_CANDS><<<grid, 256, 0, st>>>(
                pos_ids, score_scratch, cand_blocks, ws, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            return;
        }
    }
    indexer_topk_radix12_v2_kernel<FULL_SCORE_STRIDE, HAS_CANDS><<<n_tokens, 256, 0, st>>>(
        pos_ids, score_scratch, cand_blocks, topk_idxs,
        window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
}

// Fast exact 4-pass 8-bit MSB radix histogram Top-K selection + single ascending-order compaction pass.
// Exact bit-for-bit parity with ordered IEEE-754 key DESC + tie-break index ASC + sorted output ASC.
__global__ void __launch_bounds__(256, 4) indexer_topk_radix8_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size) mapped into [0..ring_cap)
    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = index_topk;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        if (pass == 0) {
            int clen4 = compress_len >> 2;
            const float4* scores4 = reinterpret_cast<const float4*>(scores);
            for (int t4 = tid; t4 < clen4; t4 += 256) {
                float4 v = __ldg(scores4 + t4);
                atomicAdd(&s_hist[(indexer_score_to_key(v.x) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.y) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.z) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.w) >> 24) & 0xFFu], 1u);
            }
            for (int t = (clen4 << 2) + tid; t < compress_len; t += 256) {
                uint32_t k = indexer_score_to_key(__ldg(scores + t));
                atomicAdd(&s_hist[(k >> 24) & 0xFFu], 1u);
            }
        } else {
            for (int t = tid; t < compress_len; t += 256) {
                uint32_t k = indexer_score_to_key(__ldg(scores + t));
                if ((k & prefix_mask) == prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel descending inclusive prefix sum across 256 buckets (255 down to 0)
        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order
    for (int base = 0; base < compress_len && out_written < index_topk; base += 256) {
        int t = base + tid;
        uint32_t k = (t < compress_len) ? indexer_score_to_key(__ldg(scores + t)) : 0u;
        int is_gt = (t < compress_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < compress_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = ring_cap + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += 256) {
        out_row[window_size + t] = -1;
    }
}

// Level-1 candidate block selection (Layer 20, exact match to inference/model.py:select_candidate_blocks):
// Computes max score per `cand_block_size` (8) compressed positions, pins the newest partial block
// `last = (compress_len - 1) / 8` to +inf, and selects the top `cand_topk_blocks` (2048) blocks in
// strictly ascending block-index order into `cand_blocks[tok, 0..cand_topk_blocks]`.
__global__ void __launch_bounds__(256, 4) indexer_select_candidate_blocks_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    float* __restrict__ cand_block_scores,
    int32_t* __restrict__ cand_blocks,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= cand_topk_blocks * cand_block_size) return;

    int num_blocks = (compress_len + cand_block_size - 1) / cand_block_size;
    if (num_blocks > max_cand_blocks) num_blocks = max_cand_blocks;
    int last_blk = (compress_len - 1) / cand_block_size;

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    float* blk_scores = cand_block_scores + static_cast<size_t>(tok) * cand_block_stride;
    int32_t* out_blocks = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;

    for (int b = tid; b < num_blocks; b += 256) {
        if (b == last_blk) {
            blk_scores[b] = INFINITY;
        } else {
            int base = b * cand_block_size;
            int end = min(base + cand_block_size, compress_len);
            float mv = -INFINITY;
            for (int t = base; t < end; ++t) {
                float sv = __ldg(scores + t);
                if (!isnan(sv) && sv > mv) mv = sv;
            }
            blk_scores[b] = mv;
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = cand_topk_blocks;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < num_blocks; b += 256) {
            uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
            if ((k & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < num_blocks && out_written < cand_topk_blocks; base += 256) {
        int b = base + tid;
        uint32_t k = (b < num_blocks) ? indexer_score_to_key(__ldg(blk_scores + b)) : 0u;
        int is_gt = (b < num_blocks && k > thresh_key) ? 1 : 0;
        int is_eq = (b < num_blocks && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < cand_topk_blocks) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < cand_topk_blocks) out_blocks[p] = b;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
}

__device__ __forceinline__ float idx_cand_blk8_max(
    const float* __restrict__ scores,
    int b,
    int last_blk,
    int compress_len,
    bool aligned4) {
    if (b == last_blk) return INFINITY;
    const int base = b << 3;
    if (aligned4 && base + 8 <= compress_len) {
        float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + base));
        float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + base + 4));
        float a0 = fmaxf(v0.x, v0.y);
        float a1 = fmaxf(v0.z, v0.w);
        float a2 = fmaxf(v1.x, v1.y);
        float a3 = fmaxf(v1.z, v1.w);
        float mv = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
        return isnan(mv) ? -INFINITY : mv;
    }
    int end = min(base + 8, compress_len);
    float mv = -INFINITY;
    for (int t = base; t < end; ++t) {
        float sv = __ldg(scores + t);
        if (!isnan(sv) && sv > mv) mv = sv;
    }
    return mv;
}

// Fast single-CTA Radix-12 candidate block selector for cand_block_size == 8 && cand_topk_blocks <= 2048.
// Fuses vectorized 2x float4 block-max into Pass 0's 12-bit histogram (register-accumulated ±0.0f
// + predicated atomicAdd), then runs 1-pass emit + 0-global-read SMEM tie-finish + in-SMEM ascending bitonic sort.
__global__ void __launch_bounds__(256, 4) indexer_select_cand_radix12_v2_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    float* __restrict__ cand_block_scores,
    int32_t* __restrict__ cand_blocks,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks) {
    __shared__ IdxRadix12Smem sm;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos = pos_ids[tok];
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (compress_len <= cand_topk_blocks * 8) return;

    int num_blocks = (compress_len + 7) >> 3;
    if (num_blocks > max_cand_blocks) num_blocks = max_cand_blocks;
    const int last_blk = (compress_len - 1) >> 3;

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    float* blk_scores = cand_block_scores + static_cast<size_t>(tok) * cand_block_stride;
    int32_t* out_blocks = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    if (num_blocks <= cand_topk_blocks) {
        for (int b = tid; b < cand_topk_blocks; b += 256) {
            if (b < num_blocks) {
                blk_scores[b] = idx_cand_blk8_max(scores, b, last_blk, compress_len, aligned4);
                out_blocks[b] = b;
            } else {
                out_blocks[b] = -1;
            }
        }
        return;
    }

    uint4* h4 = reinterpret_cast<uint4*>(sm.hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h4[i * 256 + tid] = z4;
    }
    if (tid == 0) sm.zero_cnt = 0u;
    __syncthreads();

    // PASS 0: Fused vectorized block-max + write blk_scores + 12-bit histogram
    uint32_t z_local = 0u;
    for (int b = tid; b < num_blocks; b += 256) {
        float mv = idx_cand_blk8_max(scores, b, last_blk, compress_len, aligned4);
        blk_scores[b] = mv;
        idx_hist12_add_key(sm.hist, z_local, indexer_score_to_key(mv));
    }
    idx_hist12_flush_zeros(sm.hist, &sm.zero_cnt, z_local);
    __syncthreads();

    idx_find_best_b12(sm, cand_topk_blocks, tid, warp, lane);
    if (tid == 0) {
        sm.out_cnt = 0u;
        sm.tie_w = 0u;
    }
    __syncthreads();

    const uint32_t best_b = sm.best_b;
    const uint32_t total_ties = sm.tie_cnt;
    const uint32_t zero_cnt = sm.zero_cnt;
    const int rem_needed = cand_topk_blocks - static_cast<int>(sm.gt_cnt);
    const bool exact_zero_tie = (rem_needed > 0 && best_b == 2048u && zero_cnt == total_ties);
    const bool collect_smem_ties = (!exact_zero_tie && total_ties <= static_cast<uint32_t>(IDX_RADIX12_TIE_CAP));

    // PASS 1: Vectorized scan over L2-hot blk_scores (plain loads: written by this CTA above)
    auto process_blk = [&](float val, int b) {
        uint32_t k = indexer_score_to_key(val);
        uint32_t b12 = k >> 20;
        if (b12 > best_b) {
            uint32_t p = atomicAdd(&sm.out_cnt, 1u);
            if (p < static_cast<uint32_t>(cand_topk_blocks)) {
                out_blocks[p] = b;
            }
        } else if (b12 == best_b && collect_smem_ties) {
            uint32_t tp = atomicAdd(&sm.tie_w, 1u);
            if (tp < static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)) {
                sm.tie_k[tp] = k;
                sm.tie_i[tp] = b;
            }
        }
    };

    const bool blk_aligned4 = ((reinterpret_cast<uintptr_t>(blk_scores) & 15u) == 0u);
    if (blk_aligned4) {
        const int nb4 = num_blocks >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(blk_scores);
        for (int i = tid; i < nb4; i += 256) {
            float4 v = b4[i];
            int base = i << 2;
            process_blk(v.x, base + 0); process_blk(v.y, base + 1);
            process_blk(v.z, base + 2); process_blk(v.w, base + 3);
        }
        for (int b = (nb4 << 2) + tid; b < num_blocks; b += 256) {
            process_blk(blk_scores[b], b);
        }
    } else {
        for (int b = tid; b < num_blocks; b += 256) {
            process_blk(blk_scores[b], b);
        }
    }
    __syncthreads();

    uint32_t asc_tie_thresh = 0u;
    int asc_tie_rem = 0;
    bool need_asc_tie_scan = false;
    if (exact_zero_tie) {
        asc_tie_thresh = 0x80000000u;
        asc_tie_rem = rem_needed;
        need_asc_tie_scan = true;
    } else if (rem_needed > 0 && collect_smem_ties) {
        const int n_ties = static_cast<int>(min(sm.tie_w, static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)));
        if (n_ties <= rem_needed) {
            const int base_out = static_cast<int>(sm.out_cnt);
            for (int i = tid; i < n_ties; i += 256) {
                int p = base_out + i;
                if (p < cand_topk_blocks) out_blocks[p] = sm.tie_i[i];
            }
            if (tid == 0) {
                sm.out_cnt = min(static_cast<uint32_t>(cand_topk_blocks), static_cast<uint32_t>(base_out + n_ties));
            }
            __syncthreads();
        } else {
            uint32_t prefix = best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = rem_needed;
            const int shifts[3] = {12, 4, 0};
            const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = bmasks[pass];
                sm.hist8[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < n_ties; i += 256) {
                    uint32_t k = sm.tie_k[i];
                    if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
                }
                __syncthreads();
                idx_find_best_b8(sm, rem, tid, warp, lane);
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
            const uint32_t thresh = prefix;
            const uint32_t eq_cnt = sm.hist8[sm.best_b];
            for (int i = tid; i < n_ties; i += 256) {
                if (sm.tie_k[i] > thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(cand_topk_blocks)) out_blocks[p] = sm.tie_i[i];
                }
            }
            __syncthreads();
            if (eq_cnt <= static_cast<uint32_t>(rem)) {
                for (int i = tid; i < n_ties; i += 256) {
                    if (sm.tie_k[i] == thresh) {
                        uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                        if (p < static_cast<uint32_t>(cand_topk_blocks)) out_blocks[p] = sm.tie_i[i];
                    }
                }
                __syncthreads();
            } else if (rem > 0) {
                asc_tie_thresh = thresh;
                asc_tie_rem = rem;
                need_asc_tie_scan = true;
            }
        }
    } else if (rem_needed > 0) {
        uint32_t prefix = best_b << 20;
        uint32_t pmask = 0xFFF00000u;
        int rem = rem_needed;
        const int shifts[3] = {12, 4, 0};
        const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = bmasks[pass];
            sm.hist8[tid] = 0u;
            __syncthreads();
            for (int b = tid; b < num_blocks; b += 256) {
                uint32_t k = indexer_score_to_key(blk_scores[b]);
                if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            idx_find_best_b8(sm, rem, tid, warp, lane);
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_cnt = sm.hist8[sm.best_b];
        for (int b = tid; b < num_blocks; b += 256) {
            uint32_t k = indexer_score_to_key(blk_scores[b]);
            if ((k >> 20) == best_b && k > thresh) {
                uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                if (p < static_cast<uint32_t>(cand_topk_blocks)) out_blocks[p] = b;
            }
        }
        __syncthreads();
        if (eq_cnt <= static_cast<uint32_t>(rem)) {
            for (int b = tid; b < num_blocks; b += 256) {
                uint32_t k = indexer_score_to_key(blk_scores[b]);
                if (k == thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(cand_topk_blocks)) out_blocks[p] = b;
                }
            }
            __syncthreads();
        } else if (rem > 0) {
            asc_tie_thresh = thresh;
            asc_tie_rem = rem;
            need_asc_tie_scan = true;
        }
    }

    if (need_asc_tie_scan && asc_tie_rem > 0) {
        int eq_taken = 0;
        const int base_out = static_cast<int>(sm.out_cnt);
        const unsigned lane_lt_mask = (1u << lane) - 1u;
        for (int base = 0; base < num_blocks && eq_taken < asc_tie_rem; base += 256) {
            int b = base + tid;
            int is_eq = 0;
            if (b < num_blocks) {
                uint32_t k = indexer_score_to_key(blk_scores[b]);
                if (k == asc_tie_thresh) is_eq = 1;
            }
            unsigned ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
            int w_pre = __popc(ballot & lane_lt_mask);
            if (lane == 0) sm.warp_tot[warp] = static_cast<uint32_t>(__popc(ballot));
            __syncthreads();
            int b_pre = w_pre;
            int chunk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) b_pre += static_cast<int>(sm.warp_tot[w]);
                chunk += static_cast<int>(sm.warp_tot[w]);
            }
            if (is_eq && (eq_taken + b_pre) < asc_tie_rem) {
                int p = base_out + eq_taken + b_pre;
                if (p < cand_topk_blocks) out_blocks[p] = b;
            }
            eq_taken += chunk;
            __syncthreads();
        }
        if (tid == 0) {
            sm.out_cnt = min(
                static_cast<uint32_t>(cand_topk_blocks),
                static_cast<uint32_t>(base_out + min(eq_taken, asc_tie_rem)));
        }
        __syncthreads();
    }

    const int out_w = static_cast<int>(min(sm.out_cnt, static_cast<uint32_t>(cand_topk_blocks)));
    idx_sort_out_smem<false>(sm.tie_i, out_blocks, out_w, cand_topk_blocks, tid);
}

// Multi-CTA split Radix-12 candidate block selection Kernel 1 (Fused Block-Max + Histogram):
// grid = (S, n_tokens), block = 256.
__global__ void __launch_bounds__(256, 4) indexer_select_cand_radix12_split_hist_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    float* __restrict__ cand_block_scores,
    IdxSplitWorkspace* __restrict__ ws,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks) {
    __shared__ uint32_t s_hist[IDX_RADIX12_BUCKETS];
    __shared__ uint32_t s_zero_cnt;

    const int split_id = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;

    const int pos = pos_ids[tok];
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (compress_len <= cand_topk_blocks * 8) return;

    int num_blocks = (compress_len + 7) >> 3;
    if (num_blocks > max_cand_blocks) num_blocks = max_cand_blocks;
    const int last_blk = (compress_len - 1) >> 3;

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    float* blk_scores = cand_block_scores + static_cast<size_t>(tok) * cand_block_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    const int nb4 = num_blocks >> 2;
    const int nb4_per = (nb4 + num_splits - 1) / num_splits;
    const int b4_begin = min(nb4, split_id * nb4_per);
    const int b4_end = min(nb4, b4_begin + nb4_per);
    const int b_begin = b4_begin << 2;
    const int b_end = (split_id == num_splits - 1) ? num_blocks : (b4_end << 2);

    if (num_blocks <= cand_topk_blocks) {
        for (int b = b_begin + tid; b < b_end; b += 256) {
            blk_scores[b] = idx_cand_blk8_max(scores, b, last_blk, compress_len, aligned4);
        }
        return;
    }

    uint4* h4 = reinterpret_cast<uint4*>(s_hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h4[i * 256 + tid] = z4;
    }
    if (tid == 0) s_zero_cnt = 0u;
    __syncthreads();

    uint32_t z_local = 0u;
    for (int b = b_begin + tid; b < b_end; b += 256) {
        float mv = idx_cand_blk8_max(scores, b, last_blk, compress_len, aligned4);
        blk_scores[b] = mv;
        idx_hist12_add_key(s_hist, z_local, indexer_score_to_key(mv));
    }
    idx_hist12_flush_zeros(s_hist, &s_zero_cnt, z_local);
    __syncthreads();

    uint32_t* g_hist_tok = ws->hist[tok];
    for (int b = tid; b < IDX_RADIX12_BUCKETS; b += 256) {
        uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(&g_hist_tok[b], c);
        }
    }
    if (tid == 0 && s_zero_cnt != 0u) {
        atomicAdd(&ws->state[tok].zero_cnt, s_zero_cnt);
    }
}

// Multi-CTA split Radix-12 candidate block selection Kernel 2 (Emit + Tie-Finish + Bitonic Sort + Self-Clean):
// grid = (S, n_tokens), block = 256. Unconditionally resets ws->hist[tok] and ws->state[tok] to 0.
__global__ void __launch_bounds__(256, 4) indexer_select_cand_radix12_split_emit_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ cand_block_scores,
    IdxSplitWorkspace* __restrict__ ws,
    int32_t* __restrict__ cand_blocks,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks) {
    __shared__ IdxRadix12Smem sm;

    const int split_id = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos = pos_ids[tok];
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (compress_len <= cand_topk_blocks * 8) return;

    int num_blocks = (compress_len + 7) >> 3;
    if (num_blocks > max_cand_blocks) num_blocks = max_cand_blocks;
    int32_t* out_blocks = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
    if (num_blocks <= cand_topk_blocks) {
        if (split_id == 0) {
            for (int b = tid; b < cand_topk_blocks; b += 256) {
                out_blocks[b] = (b < num_blocks) ? b : -1;
            }
        }
        return;
    }

    uint32_t* g_hist_tok = ws->hist[tok];
    const uint4* gh4 = reinterpret_cast<const uint4*>(g_hist_tok);
    uint4* sh4 = reinterpret_cast<uint4*>(sm.hist);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sh4[i * 256 + tid] = gh4[i * 256 + tid];
    }
    __syncthreads();

    idx_find_best_b12(sm, cand_topk_blocks, tid, warp, lane);
    __syncthreads();

    const uint32_t best_b = sm.best_b;
    const uint32_t total_ties = sm.tie_cnt;
    const int rem_needed = cand_topk_blocks - static_cast<int>(sm.gt_cnt);

    const float* blk_scores = cand_block_scores + static_cast<size_t>(tok) * cand_block_stride;
    IdxSplitTokState* st_tok = &ws->state[tok];
    const uint32_t zero_cnt = idx_ld_cg_u32(&st_tok->zero_cnt);
    const bool exact_zero_tie = (rem_needed > 0 && best_b == 2048u && zero_cnt == total_ties);
    const bool collect_global_ties =
        (!exact_zero_tie && total_ties <= static_cast<uint32_t>(IDX_SPLIT_GLOBAL_TIE_CAP));
    uint32_t* g_tie_k_tok = ws->tie_k[tok];
    int32_t* g_tie_i_tok = ws->tie_i[tok];

    auto process_blk = [&](float val, int b) {
        uint32_t k = indexer_score_to_key(val);
        uint32_t b12 = k >> 20;
        if (b12 > best_b) {
            uint32_t p = atomicAdd(&st_tok->out_cnt, 1u);
            if (p < static_cast<uint32_t>(cand_topk_blocks)) {
                idx_st_cg_s32(out_blocks + p, b);
            }
        } else if (b12 == best_b && collect_global_ties) {
            uint32_t tp = atomicAdd(&st_tok->tie_w, 1u);
            if (tp < static_cast<uint32_t>(IDX_SPLIT_GLOBAL_TIE_CAP)) {
                idx_st_cg_u32(g_tie_k_tok + tp, k);
                idx_st_cg_s32(g_tie_i_tok + tp, b);
            }
        }
    };

    const int nb4 = num_blocks >> 2;
    const int nb4_per = (nb4 + num_splits - 1) / num_splits;
    const int b4_begin = min(nb4, split_id * nb4_per);
    const int b4_end = min(nb4, b4_begin + nb4_per);
    const bool blk_aligned4 = ((reinterpret_cast<uintptr_t>(blk_scores) & 15u) == 0u);
    if (blk_aligned4) {
        const float4* b4 = reinterpret_cast<const float4*>(blk_scores);
        for (int i = b4_begin + tid; i < b4_end; i += 256) {
            float4 v = __ldg(b4 + i);
            int base = i << 2;
            process_blk(v.x, base + 0); process_blk(v.y, base + 1);
            process_blk(v.z, base + 2); process_blk(v.w, base + 3);
        }
        if (split_id == num_splits - 1) {
            for (int b = (nb4 << 2) + tid; b < num_blocks; b += 256) {
                process_blk(__ldg(blk_scores + b), b);
            }
        }
    } else {
        const int b_begin = b4_begin << 2;
        const int b_end = (split_id == num_splits - 1) ? num_blocks : (b4_end << 2);
        for (int b = b_begin + tid; b < b_end; b += 256) {
            process_blk(__ldg(blk_scores + b), b);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(&st_tok->done) : "memory");
        sm.is_last = (old == static_cast<uint32_t>(num_splits - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sm.is_last) return;

    if (tid == 0) {
        sm.out_cnt = idx_ld_cg_u32(&st_tok->out_cnt);
        sm.tie_w = idx_ld_cg_u32(&st_tok->tie_w);
    }
    __syncthreads();

    // Unconditionally self-clean ws->hist[tok] and ws->state[tok] before tie-finish branches
    uint4* gh4_dst = reinterpret_cast<uint4*>(g_hist_tok);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        idx_st_cg_u4(gh4_dst + i * 256 + tid, z4);
    }
    if (tid == 0) {
        idx_st_cg_u32(&st_tok->out_cnt, 0u);
        idx_st_cg_u32(&st_tok->tie_w, 0u);
        idx_st_cg_u32(&st_tok->done, 0u);
        idx_st_cg_u32(&st_tok->zero_cnt, 0u);
    }

    uint32_t asc_tie_thresh = 0u;
    int asc_tie_rem = 0;
    bool need_asc_tie_scan = false;
    if (exact_zero_tie) {
        asc_tie_thresh = 0x80000000u;
        asc_tie_rem = rem_needed;
        need_asc_tie_scan = true;
    } else if (rem_needed > 0 && total_ties <= static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)) {
        const int n_ties = static_cast<int>(min(sm.tie_w, static_cast<uint32_t>(IDX_RADIX12_TIE_CAP)));
        for (int i = tid; i < n_ties; i += 256) {
            sm.tie_k[i] = idx_ld_cg_u32(g_tie_k_tok + i);
            sm.tie_i[i] = idx_ld_cg_s32(g_tie_i_tok + i);
        }
        __syncthreads();
        if (n_ties <= rem_needed) {
            const int base_out = static_cast<int>(sm.out_cnt);
            for (int i = tid; i < n_ties; i += 256) {
                int p = base_out + i;
                if (p < cand_topk_blocks) idx_st_cg_s32(out_blocks + p, sm.tie_i[i]);
            }
            if (tid == 0) {
                sm.out_cnt = min(static_cast<uint32_t>(cand_topk_blocks), static_cast<uint32_t>(base_out + n_ties));
            }
            __syncthreads();
        } else {
            uint32_t prefix = best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = rem_needed;
            const int shifts[3] = {12, 4, 0};
            const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = bmasks[pass];
                sm.hist8[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < n_ties; i += 256) {
                    uint32_t k = sm.tie_k[i];
                    if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
                }
                __syncthreads();
                idx_find_best_b8(sm, rem, tid, warp, lane);
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
            const uint32_t thresh = prefix;
            const uint32_t eq_cnt = sm.hist8[sm.best_b];
            for (int i = tid; i < n_ties; i += 256) {
                if (sm.tie_k[i] > thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(cand_topk_blocks)) idx_st_cg_s32(out_blocks + p, sm.tie_i[i]);
                }
            }
            __syncthreads();
            if (eq_cnt <= static_cast<uint32_t>(rem)) {
                for (int i = tid; i < n_ties; i += 256) {
                    if (sm.tie_k[i] == thresh) {
                        uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                        if (p < static_cast<uint32_t>(cand_topk_blocks)) idx_st_cg_s32(out_blocks + p, sm.tie_i[i]);
                    }
                }
                __syncthreads();
            } else if (rem > 0) {
                asc_tie_thresh = thresh;
                asc_tie_rem = rem;
                need_asc_tie_scan = true;
            }
        }
    } else if (rem_needed > 0 && collect_global_ties) {
        // L2-hot global tie-buffer finish (2048 < total_ties <= 32768)
        const int n_ties = static_cast<int>(min(sm.tie_w, static_cast<uint32_t>(IDX_SPLIT_GLOBAL_TIE_CAP)));
        if (n_ties <= rem_needed) {
            const int base_out = static_cast<int>(sm.out_cnt);
            for (int i = tid; i < n_ties; i += 256) {
                int p = base_out + i;
                if (p < cand_topk_blocks) idx_st_cg_s32(out_blocks + p, idx_ld_cg_s32(g_tie_i_tok + i));
            }
            if (tid == 0) {
                sm.out_cnt = min(static_cast<uint32_t>(cand_topk_blocks), static_cast<uint32_t>(base_out + n_ties));
            }
            __syncthreads();
        } else {
            uint32_t prefix = best_b << 20;
            uint32_t pmask = 0xFFF00000u;
            int rem = rem_needed;
            const int shifts[3] = {12, 4, 0};
            const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                int sh = shifts[pass];
                uint32_t bm = bmasks[pass];
                sm.hist8[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < n_ties; i += 256) {
                    uint32_t k = idx_ld_cg_u32(g_tie_k_tok + i);
                    if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
                }
                __syncthreads();
                idx_find_best_b8(sm, rem, tid, warp, lane);
                prefix |= (sm.best_b << sh);
                pmask |= (bm << sh);
                rem -= static_cast<int>(sm.gt_cnt);
            }
            const uint32_t thresh = prefix;
            const uint32_t eq_cnt = sm.hist8[sm.best_b];
            for (int i = tid; i < n_ties; i += 256) {
                if (idx_ld_cg_u32(g_tie_k_tok + i) > thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(cand_topk_blocks)) {
                        idx_st_cg_s32(out_blocks + p, idx_ld_cg_s32(g_tie_i_tok + i));
                    }
                }
            }
            __syncthreads();
            if (eq_cnt <= static_cast<uint32_t>(rem)) {
                for (int i = tid; i < n_ties; i += 256) {
                    if (idx_ld_cg_u32(g_tie_k_tok + i) == thresh) {
                        uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                        if (p < static_cast<uint32_t>(cand_topk_blocks)) {
                            idx_st_cg_s32(out_blocks + p, idx_ld_cg_s32(g_tie_i_tok + i));
                        }
                    }
                }
                __syncthreads();
            } else if (rem > 0) {
                asc_tie_thresh = thresh;
                asc_tie_rem = rem;
                need_asc_tie_scan = true;
            }
        }
    } else if (rem_needed > 0) {
        uint32_t prefix = best_b << 20;
        uint32_t pmask = 0xFFF00000u;
        int rem = rem_needed;
        const int shifts[3] = {12, 4, 0};
        const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = bmasks[pass];
            sm.hist8[tid] = 0u;
            __syncthreads();
            for (int b = tid; b < num_blocks; b += 256) {
                uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
                if ((k & pmask) == prefix) atomicAdd(&sm.hist8[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            idx_find_best_b8(sm, rem, tid, warp, lane);
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_cnt = sm.hist8[sm.best_b];
        for (int b = tid; b < num_blocks; b += 256) {
            uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
            if ((k >> 20) == best_b && k > thresh) {
                uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                if (p < static_cast<uint32_t>(cand_topk_blocks)) idx_st_cg_s32(out_blocks + p, b);
            }
        }
        __syncthreads();
        if (eq_cnt <= static_cast<uint32_t>(rem)) {
            for (int b = tid; b < num_blocks; b += 256) {
                uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
                if (k == thresh) {
                    uint32_t p = atomicAdd(&sm.out_cnt, 1u);
                    if (p < static_cast<uint32_t>(cand_topk_blocks)) idx_st_cg_s32(out_blocks + p, b);
                }
            }
            __syncthreads();
        } else if (rem > 0) {
            asc_tie_thresh = thresh;
            asc_tie_rem = rem;
            need_asc_tie_scan = true;
        }
    }

    if (need_asc_tie_scan && asc_tie_rem > 0) {
        int eq_taken = 0;
        const int base_out = static_cast<int>(sm.out_cnt);
        const unsigned lane_lt_mask = (1u << lane) - 1u;
        for (int base = 0; base < num_blocks && eq_taken < asc_tie_rem; base += 256) {
            int b = base + tid;
            int is_eq = 0;
            if (b < num_blocks) {
                uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
                if (k == asc_tie_thresh) is_eq = 1;
            }
            unsigned ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
            int w_pre = __popc(ballot & lane_lt_mask);
            if (lane == 0) sm.warp_tot[warp] = static_cast<uint32_t>(__popc(ballot));
            __syncthreads();
            int b_pre = w_pre;
            int chunk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) b_pre += static_cast<int>(sm.warp_tot[w]);
                chunk += static_cast<int>(sm.warp_tot[w]);
            }
            if (is_eq && (eq_taken + b_pre) < asc_tie_rem) {
                int p = base_out + eq_taken + b_pre;
                if (p < cand_topk_blocks) idx_st_cg_s32(out_blocks + p, b);
            }
            eq_taken += chunk;
            __syncthreads();
        }
        if (tid == 0) {
            sm.out_cnt = min(
                static_cast<uint32_t>(cand_topk_blocks),
                static_cast<uint32_t>(base_out + min(eq_taken, asc_tie_rem)));
        }
        __syncthreads();
    }

    const int out_w = static_cast<int>(min(sm.out_cnt, static_cast<uint32_t>(cand_topk_blocks)));
    idx_sort_out_smem<true>(sm.tie_i, out_blocks, out_w, cand_topk_blocks, tid);
}

static inline void launch_indexer_select_candidate_blocks(
    const int32_t* pos_ids,
    const float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int n_tokens,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    cudaStream_t st) {
    if (cand_block_size == 8 && cand_topk_blocks > 0 && cand_topk_blocks <= IDX_RADIX12_TIE_CAP) {
        const int S = (n_tokens <= 8 && max_comp_len > IDX_SPLIT_MIN_CLEN)
            ? min(64, max(1, 188 / n_tokens))
            : 1;
        IdxSplitWorkspace* ws = (S >= 2 && n_tokens <= IDX_SPLIT_MAX_TOKS)
            ? try_get_idx_split_ws(st)
            : nullptr;
        if (ws) {
            dim3 grid(S, n_tokens);
            indexer_select_cand_radix12_split_hist_kernel<<<grid, 256, 0, st>>>(
                pos_ids, score_scratch, cand_block_scores, ws,
                compress_ratio, max_comp_len, score_stride,
                max_cand_blocks, cand_block_stride, cand_topk_blocks);
            indexer_select_cand_radix12_split_emit_kernel<<<grid, 256, 0, st>>>(
                pos_ids, cand_block_scores, ws, cand_blocks,
                compress_ratio, max_comp_len,
                max_cand_blocks, cand_block_stride, cand_topk_blocks);
        } else {
            indexer_select_cand_radix12_v2_kernel<<<n_tokens, 256, 0, st>>>(
                pos_ids, score_scratch, cand_block_scores, cand_blocks,
                compress_ratio, max_comp_len, score_stride,
                max_cand_blocks, cand_block_stride, cand_topk_blocks);
        }
    } else {
        indexer_select_candidate_blocks_kernel<<<n_tokens, 256, 0, st>>>(
            pos_ids, score_scratch, cand_block_scores, cand_blocks,
            compress_ratio, max_comp_len, score_stride, max_cand_blocks, cand_block_stride,
            cand_topk_blocks, cand_block_size);
    }
}

// Level-2 Tensor Core Lightning Indexer Stage 1 (Layers 24, 28, 32, 36):
// When `compress_len > cand_topk_blocks * 8`, scores ONLY the `cand_topk_blocks` 8-position blocks
// selected by Layer 20 (64x faster at 1M context, 100% exact reference model parity!).
__global__ void __launch_bounds__(64, 8) indexer_score_tc_32x128_candidates_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint16_t* __restrict__ index_k_cache,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    int tok = blockIdx.y;
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) return;

    bool use_cands = (compress_len > cand_topk_blocks * 8);
    int total_tiles = use_cands ? cand_topk_blocks : ((compress_len + 7) >> 3);
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int seq_slot = seq_slots[tok];

    int h_lo = warp * 16 + gid;
    int h_hi = h_lo + 8;

    const float scale = 1.0f / 64.0f;
    float w_lo = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_lo) * scale;
    float w_hi = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_hi) * scale;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128);

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
        a2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        a1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
        a3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
    }

    const uint16_t* k_seq = index_k_cache + static_cast<size_t>(seq_slot) * max_comp_len * 128;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    alignas(16) __shared__ uint32_t s_k[8][68];
    __shared__ float s_wsum[2][8];

    int load_r = tid >> 3;
    int load_c4 = tid & 7;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int tile = static_cast<int>(blockIdx.x);
         tile < total_tiles;
         tile += static_cast<int>(gridDim.x)) {
        int blk_id = use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        uint4* dst4 = reinterpret_cast<uint4*>(s_k[load_r]);
        if (blk_id >= 0 && t_base + load_r < compress_len) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                k_seq + static_cast<size_t>(t_base + load_r) * 128);
            dst4[load_c4] = __ldg(src4 + load_c4);
            dst4[load_c4 + 8] = __ldg(src4 + load_c4 + 8);
        } else {
            dst4[load_c4] = zero4;
            dst4[load_c4 + 8] = zero4;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = s_k[gid][ks * 8 + tid4];
            uint32_t b1 = s_k[gid][ks * 8 + 4 + tid4];
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                a0[ks], a1[ks], a2[ks], a3[ks],
                b0, b1,
                d0, d1, d2, d3);
        }

        float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
        float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            s_wsum[warp][tid4 * 2] = s0;
            s_wsum[warp][tid4 * 2 + 1] = s1;
        }
        __syncthreads();

        if (tid < 8) {
            int out_idx = tile * 8 + tid;
            if (use_cands) {
                scores[out_idx] = (blk_id >= 0 && t_base + tid < compress_len) ? (s_wsum[0][tid] + s_wsum[1][tid]) : -INFINITY;
            } else if (blk_id >= 0 && t_base + tid < compress_len) {
                scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
            }
        }
    }
}

// =============================================================================
// Native SM120 `mxf4` Tensor Core Lightning Indexer (H=32, D=128)
// Uses native `mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X`
// with zero-SMEM on-the-fly MXFP4 Q quantization (block-32 UE8M0) in warp prologue
// and 4-stage cp.async shared K_fp4 + K_sf (only 10.75 KiB SMEM!).
// =============================================================================

__device__ __forceinline__ void idx_cp_async_4(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

template <int K_HALF>
__device__ __forceinline__ void indexer_mma_m16n8k64_mxf4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    if constexpr (K_HALF == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {0, 0}, %15, {0, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "%14, {2, 0}, %15, {2, 0};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "r"(sfb));
    }
}

__device__ __forceinline__ uint32_t idx_quant_q_blk32_mxfp4(
    const uint4* __restrict__ blk4_ptr,
    int tid4,
    uint8_t& out_ue8m0) {
    uint4 v = __ldg(blk4_ptr + tid4);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]);
    float2 f3 = __bfloat1622float2(b2[3]);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    constexpr float MXFP4_FLOOR = 6.0f * 1.1754943508222875e-38f;
    amax = fmaxf(amax, MXFP4_FLOOR);
    float scaled = __fmul_rn(amax, 1.0f / 6.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(253, exp_u + 127)));
    out_ue8m0 = ue8m0;
    float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
    uint8_t p0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(f0.x * inv_s, -6.0f), 6.0f), fminf(fmaxf(f0.y * inv_s, -6.0f), 6.0f)),
        __NV_E2M1, cudaRoundNearest));
    uint8_t p1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(f1.x * inv_s, -6.0f), 6.0f), fminf(fmaxf(f1.y * inv_s, -6.0f), 6.0f)),
        __NV_E2M1, cudaRoundNearest));
    uint8_t p2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(f2.x * inv_s, -6.0f), 6.0f), fminf(fmaxf(f2.y * inv_s, -6.0f), 6.0f)),
        __NV_E2M1, cudaRoundNearest));
    uint8_t p3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(f3.x * inv_s, -6.0f), 6.0f), fminf(fmaxf(f3.y * inv_s, -6.0f), 6.0f)),
        __NV_E2M1, cudaRoundNearest));
    return static_cast<uint32_t>(p0)
         | (static_cast<uint32_t>(p1) << 8)
         | (static_cast<uint32_t>(p2) << 16)
         | (static_cast<uint32_t>(p3) << 24);
}

__device__ __forceinline__ uint32_t idx_quant_q_row128_mxfp4(
    const uint16_t* __restrict__ q_row_bf16,
    int tid4,
    uint32_t& out_k0_b0,
    uint32_t& out_k0_b1,
    uint32_t& out_k1_b0,
    uint32_t& out_k1_b1) {
    const uint4* r4 = reinterpret_cast<const uint4*>(q_row_bf16);
    uint8_t s0, s1, s2, s3;
    out_k0_b0 = idx_quant_q_blk32_mxfp4(r4 + 0, tid4, s0);
    out_k0_b1 = idx_quant_q_blk32_mxfp4(r4 + 4, tid4, s1);
    out_k1_b0 = idx_quant_q_blk32_mxfp4(r4 + 8, tid4, s2);
    out_k1_b1 = idx_quant_q_blk32_mxfp4(r4 + 12, tid4, s3);
    return static_cast<uint32_t>(s0)
         | (static_cast<uint32_t>(s1) << 8)
         | (static_cast<uint32_t>(s2) << 16)
         | (static_cast<uint32_t>(s3) << 24);
}

template <bool CANDIDATES_MODE, int Q_TILE, bool DIRECT_KEY_SCORES = false>
__global__ void __launch_bounds__(Q_TILE * 32, (Q_TILE == 8 ? 2 : 1))
indexer_score_mxfp4_qtiled_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint8_t* __restrict__ index_k_fp4,
    const uint8_t* __restrict__ index_k_sf,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    const int q_base = static_cast<int>(blockIdx.x) * Q_TILE;
    const int q_count = min(Q_TILE, n_tokens - q_base);
    if (q_count <= 0) return;

    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ int s_slots[Q_TILE];
    __shared__ int s_clens[Q_TILE];
    __shared__ int s_grp_slot[Q_TILE / 2];
    __shared__ int s_grp_max_clen[Q_TILE / 2];
    __shared__ int s_warp_is_grouped[Q_TILE];
    __shared__ int s_num_grps;
    __shared__ int s_any_active;
    __shared__ int s_any_ungrouped;
    __shared__ int s_max_grp_clen;

    if (tid < Q_TILE) {
        if (tid < q_count) {
            int pos = pos_ids[q_base + tid];
            int clen = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
            s_slots[tid] = seq_slots[q_base + tid];
            s_clens[tid] = clen;
        } else {
            s_slots[tid] = -1;
            s_clens[tid] = 0;
        }
        s_warp_is_grouped[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int shared_limit = 0;
        if constexpr (CANDIDATES_MODE) {
            int64_t lim = DIRECT_KEY_SCORES
                ? (static_cast<int64_t>(cand_topk_blocks) * 48)
                : (static_cast<int64_t>(cand_topk_blocks) * 8);
            int64_t ss = static_cast<int64_t>(score_stride);
            shared_limit = static_cast<int>((lim < ss) ? lim : ss);
        }

        int act = 0;
        int n_grps = 0;
        int max_g_clen = 0;
        int any_ungrp = 0;

        for (int i = 0; i < q_count; ++i) {
            int cl_i = s_clens[i];
            if (cl_i <= index_topk) continue;
            act = 1;
            int sl_i = s_slots[i];

            bool seen = false;
            for (int p = 0; p < i; ++p) {
                if (s_clens[p] > index_topk && s_slots[p] == sl_i) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;

            int cnt = 1;
            int mx_cl = cl_i;
            for (int j = i + 1; j < q_count; ++j) {
                int cl_j = s_clens[j];
                if (cl_j > index_topk && s_slots[j] == sl_i) {
                    ++cnt;
                    if (cl_j > mx_cl) mx_cl = cl_j;
                }
            }

            bool ok_group = (cnt >= 2);
            if constexpr (CANDIDATES_MODE) {
                if (mx_cl > shared_limit) ok_group = false;
            }
            if (ok_group) {
                s_grp_slot[n_grps] = sl_i;
                s_grp_max_clen[n_grps] = mx_cl;
                if (mx_cl > max_g_clen) max_g_clen = mx_cl;
                ++n_grps;
                s_warp_is_grouped[i] = 1;
                for (int j = i + 1; j < q_count; ++j) {
                    if (s_clens[j] > index_topk && s_slots[j] == sl_i) {
                        s_warp_is_grouped[j] = 1;
                    }
                }
            } else {
                any_ungrp = 1;
            }
        }

        s_num_grps = n_grps;
        s_any_active = act;
        s_any_ungrouped = any_ungrp;
        s_max_grp_clen = max_g_clen;
    }
    __syncthreads();

    constexpr int KEY_TILE = (Q_TILE >= 20) ? 64 : 32;
    if (!s_any_active) return;
    if (!s_any_ungrouped && k_split * KEY_TILE >= s_max_grp_clen) return;

    const int tok = q_base + warp;
    const int my_clen = (warp < q_count) ? s_clens[warp] : 0;
    const bool warp_active = (warp < q_count) && (my_clen > index_topk);
    const bool warp_grouped = warp_active && (s_warp_is_grouped[warp] != 0);

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w0_lo = 0.0f, w0_hi = 0.0f, w1_lo = 0.0f, w1_hi = 0.0f;
    uint32_t qa0[2] = {0u, 0u}, qa1[2] = {0u, 0u}, qa2[2] = {0u, 0u}, qa3[2] = {0u, 0u};
    uint32_t qb0[2] = {0u, 0u}, qb1[2] = {0u, 0u}, qb2[2] = {0u, 0u}, qb3[2] = {0u, 0u};
    uint32_t sfa0 = 0x7f7f7f7fu;
    uint32_t sfa1 = 0x7f7f7f7fu;
    float* scores = nullptr;
    bool scores_aligned2 = false;

    if (warp_active) {
        const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
        w0_lo = __ldg(w_row + gid) * scale;
        w0_hi = __ldg(w_row + gid + 8) * scale;
        w1_lo = __ldg(w_row + 16 + gid) * scale;
        w1_hi = __ldg(w_row + 24 + gid) * scale;

        const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * 32 * 128;
        uint32_t sf0_lo = idx_quant_q_row128_mxfp4(
            q_tok + static_cast<size_t>(gid) * 128, tid4, qa0[0], qa2[0], qa0[1], qa2[1]);
        uint32_t sf0_hi = idx_quant_q_row128_mxfp4(
            q_tok + static_cast<size_t>(gid + 8) * 128, tid4, qa1[0], qa3[0], qa1[1], qa3[1]);
        sfa0 = (tid4 == 0) ? sf0_lo : ((tid4 == 1) ? sf0_hi : 0x7f7f7f7fu);

        uint32_t sf1_lo = idx_quant_q_row128_mxfp4(
            q_tok + static_cast<size_t>(16 + gid) * 128, tid4, qb0[0], qb2[0], qb0[1], qb2[1]);
        uint32_t sf1_hi = idx_quant_q_row128_mxfp4(
            q_tok + static_cast<size_t>(24 + gid) * 128, tid4, qb1[0], qb3[0], qb1[1], qb3[1]);
        sfa1 = (tid4 == 0) ? sf1_lo : ((tid4 == 1) ? sf1_hi : 0x7f7f7f7fu);

        scores = score_scratch + static_cast<size_t>(tok) * score_stride;
        scores_aligned2 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u);
    }

    const int num_grps = s_num_grps;
    if (num_grps > 0) {
        // 4-stage 2-ahead bank-conflict-free SMEM: KEY_TILE=64 (21 KiB) for prefill Q_TILE=20,
        // KEY_TILE=32 (10.5 KiB) for decode Q_TILE=8/16 so all 94..376 k_splits stay busy at 6K-64K.
        // Single __syncthreads() per tile: (iter+2)&3 == (iter-2)&3 is provably free of all readers
        // after iter-1's barrier while slower warps read (iter-1)&3 != (iter+2)&3.
        alignas(16) __shared__ uint32_t s_k_fp4[4][KEY_TILE][20];
        alignas(16) __shared__ uint32_t s_k_sf[4][KEY_TILE];
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        const int t_first = k_split * KEY_TILE;
        const int step = k_splits * KEY_TILE;

        for (int g = 0; g < num_grps; ++g) {
            const int grp_max_clen = s_grp_max_clen[g];
            if (t_first >= grp_max_clen) continue;

            const int grp_slot = s_grp_slot[g];
            const bool my_in_grp = warp_grouped && (s_slots[warp] == grp_slot);
            const uint8_t* k_fp4_seq = index_k_fp4 + static_cast<size_t>(grp_slot) * max_comp_len * 64;
            const uint8_t* k_sf_seq = index_k_sf + static_cast<size_t>(grp_slot) * max_comp_len * 4;
            const bool sf_aligned16 = ((reinterpret_cast<uintptr_t>(k_sf_seq) & 15u) == 0u);

            auto load_k_tile = [&](int t_base, int buf) {
                constexpr int FP4_THREADS = KEY_TILE * 4;      // 256 for 64-key, 128 for 32-key
                constexpr int SF_VEC_THREADS = KEY_TILE >> 2;  // 16 for 64-key, 8 for 32-key
                if (tid < FP4_THREADS) {
                    int r = tid >> 2;
                    int c4 = tid & 3;
                    uint4* dst4 = reinterpret_cast<uint4*>(s_k_fp4[buf][r]);
                    if (t_base + r < grp_max_clen) {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            k_fp4_seq + static_cast<size_t>(t_base + r) * 64);
                        idx_cp_async_16(dst4 + c4, src4 + c4);
                    } else {
                        dst4[c4] = zero4;
                    }
                } else if (sf_aligned16 && t_base + KEY_TILE <= grp_max_clen) {
                    if (tid < FP4_THREADS + SF_VEC_THREADS) {
                        int q = tid - FP4_THREADS;
                        idx_cp_async_16(
                            reinterpret_cast<uint4*>(s_k_sf[buf]) + q,
                            reinterpret_cast<const uint4*>(k_sf_seq + static_cast<size_t>(t_base) * 4) + q);
                    }
                } else if (tid < FP4_THREADS + KEY_TILE) {
                    int r = tid - FP4_THREADS;
                    if (t_base + r < grp_max_clen) {
                        idx_cp_async_4(&s_k_sf[buf][r], k_sf_seq + static_cast<size_t>(t_base + r) * 4);
                    } else {
                        s_k_sf[buf][r] = 0x7f7f7f7fu;
                    }
                }
                idx_cp_async_commit();
            };

            load_k_tile(t_first, 0);
            if (t_first + step < grp_max_clen) load_k_tile(t_first + step, 1);

            int iter = 0;
            for (int t_base = t_first; t_base < grp_max_clen; t_base += step, ++iter) {
                const int cur_buf = iter & 3;
                const int t_prefetch = t_base + 2 * step;
                if (t_prefetch < grp_max_clen) {
                    load_k_tile(t_prefetch, (iter + 2) & 3);
                    idx_cp_async_wait<2>();
                } else if (t_base + step < grp_max_clen) {
                    idx_cp_async_wait<1>();
                } else {
                    idx_cp_async_wait<0>();
                }
                __syncthreads();

                if (my_in_grp && t_base < my_clen) {
                    const uint32_t (*k_cur)[20] = s_k_fp4[cur_buf];
                    const uint32_t* k_sf_cur = s_k_sf[cur_buf];
#pragma unroll 1
                    for (int sub = 0; sub < (KEY_TILE >> 3); ++sub) {
                        int sub_t = t_base + sub * 8;
                        if (sub_t >= my_clen) break;

                        const int kr = sub * 8 + gid;
                        const uint32_t sfb = (tid4 == 0) ? k_sf_cur[kr] : 0x7f7f7f7fu;

                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                        {
                            uint32_t b0 = k_cur[kr][tid4];
                            uint32_t b1 = k_cur[kr][4 + tid4];
                            indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                                d0, d1, d2, d3, qa0[0], qa1[0], qa2[0], qa3[0], b0, b1, sfa0, sfb);
                            indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                                e0, e1, e2, e3, qb0[0], qb1[0], qb2[0], qb3[0], b0, b1, sfa1, sfb);
                        }
                        {
                            uint32_t b0 = k_cur[kr][8 + tid4];
                            uint32_t b1 = k_cur[kr][12 + tid4];
                            indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                                d0, d1, d2, d3, qa0[1], qa1[1], qa2[1], qa3[1], b0, b1, sfa0, sfb);
                            indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                                e0, e1, e2, e3, qb0[1], qb1[1], qb2[1], qb3[1], b0, b1, sfa1, sfb);
                        }

                        // Combine 16-head halves BEFORE warp reduction: halves shuffles 12 -> 6!
                        float s0 = (fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi)
                                 + (fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi);
                        float s1 = (fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi)
                                 + (fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi);
                        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
                        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
                        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
                        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

                        if (gid == 0) {
                            int o0 = sub_t + tid4 * 2;
                            int o1 = o0 + 1;
                            if (o1 < my_clen && scores_aligned2) {
                                *reinterpret_cast<float2*>(scores + o0) = make_float2(s0, s1);
                            } else {
                                if (o0 < my_clen) scores[o0] = s0;
                                if (o1 < my_clen) scores[o1] = s1;
                            }
                        }
                    }
                }
            }
            idx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Per-token lockstep direct-__ldg path (singleton warps OR CANDIDATES_MODE > shared_limit).
    if (!warp_active || warp_grouped) return;

    const uint8_t* my_k_fp4_seq = index_k_fp4 + static_cast<size_t>(s_slots[warp]) * max_comp_len * 64;
    const uint8_t* my_k_sf_seq = index_k_sf + static_cast<size_t>(s_slots[warp]) * max_comp_len * 4;
    bool my_use_cands = false;
    if constexpr (CANDIDATES_MODE) {
        my_use_cands = (my_clen > cand_topk_blocks * 8);
    }
    const int total_tiles = my_use_cands ? cand_topk_blocks : ((my_clen + 7) >> 3);
    const int32_t* c_row = my_use_cands
        ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks)
        : nullptr;

    for (int tile = k_split; tile < total_tiles; tile += k_splits) {
        int blk_id = my_use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        bool row_valid = (blk_id >= 0) && ((t_base + gid) < my_clen);
        const uint32_t* k_row = row_valid
            ? reinterpret_cast<const uint32_t*>(my_k_fp4_seq + static_cast<size_t>(t_base + gid) * 64)
            : nullptr;
        uint32_t sfb = (tid4 == 0)
            ? (row_valid
                ? __ldg(reinterpret_cast<const uint32_t*>(my_k_sf_seq + static_cast<size_t>(t_base + gid) * 4))
                : 0x7f7f7f7fu)
            : 0x7f7f7f7fu;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        {
            uint32_t b0 = row_valid ? __ldg(k_row + tid4) : 0u;
            uint32_t b1 = row_valid ? __ldg(k_row + 4 + tid4) : 0u;
            indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                d0, d1, d2, d3, qa0[0], qa1[0], qa2[0], qa3[0], b0, b1, sfa0, sfb);
            indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                e0, e1, e2, e3, qb0[0], qb1[0], qb2[0], qb3[0], b0, b1, sfa1, sfb);
        }
        {
            uint32_t b0 = row_valid ? __ldg(k_row + 8 + tid4) : 0u;
            uint32_t b1 = row_valid ? __ldg(k_row + 12 + tid4) : 0u;
            indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                d0, d1, d2, d3, qa0[1], qa1[1], qa2[1], qa3[1], b0, b1, sfa0, sfb);
            indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                e0, e1, e2, e3, qb0[1], qb1[1], qb2[1], qb3[1], b0, b1, sfa1, sfb);
        }

        float s0 = (fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi)
                 + (fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi);
        float s1 = (fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi)
                 + (fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            if (my_use_cands && !DIRECT_KEY_SCORES) {
                int o0 = tile * 8 + tid4 * 2;
                float v0 = (blk_id >= 0 && t_base + tid4 * 2 < my_clen) ? s0 : -INFINITY;
                float v1 = (blk_id >= 0 && t_base + tid4 * 2 + 1 < my_clen) ? s1 : -INFINITY;
                if (scores_aligned2) {
                    *reinterpret_cast<float2*>(scores + o0) = make_float2(v0, v1);
                } else {
                    scores[o0] = v0;
                    scores[o0 + 1] = v1;
                }
            } else if (blk_id >= 0) {
                int o0 = t_base + tid4 * 2;
                int o1 = o0 + 1;
                if (o1 < my_clen && scores_aligned2) {
                    *reinterpret_cast<float2*>(scores + o0) = make_float2(s0, s1);
                } else {
                    if (o0 < my_clen) scores[o0] = s0;
                    if (o1 < my_clen) scores[o1] = s1;
                }
            }
        }
    }
}

// Fast B=1 SM120 MXFP4 scorer: 4 warps (128 threads), 4-stage 2-ahead 32-key cp.async pipeline,
// 1 __syncthreads() per 32 keys (8x fewer barriers), zero s_wsum, 6 shuffles/8 keys, float2 stores.
__global__ void __launch_bounds__(128, 4) indexer_score_mxfp4_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint8_t* __restrict__ index_k_fp4,
    const uint8_t* __restrict__ index_k_sf,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    const int tok = static_cast<int>(blockIdx.y);
    const int pos = pos_ids[tok];
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    const int t_first = static_cast<int>(blockIdx.x) * 32;
    if (compress_len <= index_topk || t_first >= compress_len) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int seq_slot = seq_slots[tok];

    const float scale = 1.0f / 64.0f;
    const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
    const float w0_lo = __ldg(w_row + gid) * scale;
    const float w0_hi = __ldg(w_row + gid + 8) * scale;
    const float w1_lo = __ldg(w_row + 16 + gid) * scale;
    const float w1_hi = __ldg(w_row + 24 + gid) * scale;

    uint32_t qa0[2], qa1[2], qa2[2], qa3[2];
    uint32_t qb0[2], qb1[2], qb2[2], qb3[2];
    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * 32 * 128;
    uint32_t sf0_lo = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(gid) * 128, tid4, qa0[0], qa2[0], qa0[1], qa2[1]);
    uint32_t sf0_hi = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(gid + 8) * 128, tid4, qa1[0], qa3[0], qa1[1], qa3[1]);
    const uint32_t sfa0 = (tid4 == 0) ? sf0_lo : ((tid4 == 1) ? sf0_hi : 0x7f7f7f7fu);

    uint32_t sf1_lo = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(16 + gid) * 128, tid4, qb0[0], qb2[0], qb0[1], qb2[1]);
    uint32_t sf1_hi = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(24 + gid) * 128, tid4, qb1[0], qb3[0], qb1[1], qb3[1]);
    const uint32_t sfa1 = (tid4 == 0) ? sf1_lo : ((tid4 == 1) ? sf1_hi : 0x7f7f7f7fu);

    const uint8_t* k_fp4_seq = index_k_fp4 + static_cast<size_t>(seq_slot) * max_comp_len * 64;
    const uint8_t* k_sf_seq = index_k_sf + static_cast<size_t>(seq_slot) * max_comp_len * 4;
    const bool sf_aligned16 = ((reinterpret_cast<uintptr_t>(k_sf_seq) & 15u) == 0u);
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const bool scores_aligned2 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u);

    alignas(16) __shared__ uint32_t s_k_fp4[4][32][20];
    alignas(16) __shared__ uint32_t s_k_sf[4][32];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int step = static_cast<int>(gridDim.x) * 32;

    auto load_k_tile = [&](int t_base, int buf) {
        int r = tid >> 2;  // 0..31
        int c4 = tid & 3;  // 0..3
        uint4* dst4 = reinterpret_cast<uint4*>(s_k_fp4[buf][r]);
        if (t_base + r < compress_len) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                k_fp4_seq + static_cast<size_t>(t_base + r) * 64);
            idx_cp_async_16(dst4 + c4, src4 + c4);
        } else {
            dst4[c4] = zero4;
        }
        if (sf_aligned16 && t_base + 32 <= compress_len) {
            if (tid < 8) {
                idx_cp_async_16(
                    reinterpret_cast<uint4*>(s_k_sf[buf]) + tid,
                    reinterpret_cast<const uint4*>(k_sf_seq + static_cast<size_t>(t_base) * 4) + tid);
            }
        } else if (tid < 32) {
            if (t_base + tid < compress_len) {
                idx_cp_async_4(&s_k_sf[buf][tid], k_sf_seq + static_cast<size_t>(t_base + tid) * 4);
            } else {
                s_k_sf[buf][tid] = 0x7f7f7f7fu;
            }
        }
        idx_cp_async_commit();
    };

    load_k_tile(t_first, 0);
    if (t_first + step < compress_len) load_k_tile(t_first + step, 1);

    int iter = 0;
    for (int t_base = t_first; t_base < compress_len; t_base += step, ++iter) {
        const int cur_buf = iter & 3;
        const int t_prefetch = t_base + 2 * step;
        if (t_prefetch < compress_len) {
            load_k_tile(t_prefetch, (iter + 2) & 3);
            idx_cp_async_wait<2>();
        } else if (t_base + step < compress_len) {
            idx_cp_async_wait<1>();
        } else {
            idx_cp_async_wait<0>();
        }
        __syncthreads();

        const int sub_t = t_base + warp * 8;
        if (sub_t < compress_len) {
            const int kr = warp * 8 + gid;
            const uint32_t sfb = (tid4 == 0) ? s_k_sf[cur_buf][kr] : 0x7f7f7f7fu;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            {
                uint32_t b0 = s_k_fp4[cur_buf][kr][tid4];
                uint32_t b1 = s_k_fp4[cur_buf][kr][4 + tid4];
                indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                    d0, d1, d2, d3, qa0[0], qa1[0], qa2[0], qa3[0], b0, b1, sfa0, sfb);
                indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                    e0, e1, e2, e3, qb0[0], qb1[0], qb2[0], qb3[0], b0, b1, sfa1, sfb);
            }
            {
                uint32_t b0 = s_k_fp4[cur_buf][kr][8 + tid4];
                uint32_t b1 = s_k_fp4[cur_buf][kr][12 + tid4];
                indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                    d0, d1, d2, d3, qa0[1], qa1[1], qa2[1], qa3[1], b0, b1, sfa0, sfb);
                indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                    e0, e1, e2, e3, qb0[1], qb1[1], qb2[1], qb3[1], b0, b1, sfa1, sfb);
            }

            float s0 = (fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi)
                     + (fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi);
            float s1 = (fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi)
                     + (fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

            if (gid == 0) {
                int o0 = sub_t + tid4 * 2;
                int o1 = o0 + 1;
                if (o1 < compress_len && scores_aligned2) {
                    *reinterpret_cast<float2*>(scores + o0) = make_float2(s0, s1);
                } else {
                    if (o0 < compress_len) scores[o0] = s0;
                    if (o1 < compress_len) scores[o1] = s1;
                }
            }
        }
    }
}

// Fast B=1 SM120 MXFP4 candidate scorer: 4 independent warps/CTA (0 SMEM, 0 __syncthreads()),
// lockstep __ldg + 6 shuffles/8 keys + float2 stores.
__global__ void __launch_bounds__(128, 4) indexer_score_mxfp4_32x128_candidates_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint8_t* __restrict__ index_k_fp4,
    const uint8_t* __restrict__ index_k_sf,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    const int tok = static_cast<int>(blockIdx.y);
    const int pos = pos_ids[tok];
    const int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (compress_len <= index_topk) return;

    const bool use_cands = (compress_len > cand_topk_blocks * 8);
    const int total_tiles = use_cands ? cand_topk_blocks : ((compress_len + 7) >> 3);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int tile_first = static_cast<int>(blockIdx.x) * 4 + warp;
    if (tile_first >= total_tiles) return;

    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int seq_slot = seq_slots[tok];

    const float scale = 1.0f / 64.0f;
    const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
    const float w0_lo = __ldg(w_row + gid) * scale;
    const float w0_hi = __ldg(w_row + gid + 8) * scale;
    const float w1_lo = __ldg(w_row + 16 + gid) * scale;
    const float w1_hi = __ldg(w_row + 24 + gid) * scale;

    uint32_t qa0[2], qa1[2], qa2[2], qa3[2];
    uint32_t qb0[2], qb1[2], qb2[2], qb3[2];
    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * 32 * 128;
    uint32_t sf0_lo = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(gid) * 128, tid4, qa0[0], qa2[0], qa0[1], qa2[1]);
    uint32_t sf0_hi = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(gid + 8) * 128, tid4, qa1[0], qa3[0], qa1[1], qa3[1]);
    const uint32_t sfa0 = (tid4 == 0) ? sf0_lo : ((tid4 == 1) ? sf0_hi : 0x7f7f7f7fu);

    uint32_t sf1_lo = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(16 + gid) * 128, tid4, qb0[0], qb2[0], qb0[1], qb2[1]);
    uint32_t sf1_hi = idx_quant_q_row128_mxfp4(
        q_tok + static_cast<size_t>(24 + gid) * 128, tid4, qb1[0], qb3[0], qb1[1], qb3[1]);
    const uint32_t sfa1 = (tid4 == 0) ? sf1_lo : ((tid4 == 1) ? sf1_hi : 0x7f7f7f7fu);

    const uint8_t* k_fp4_seq = index_k_fp4 + static_cast<size_t>(seq_slot) * max_comp_len * 64;
    const uint8_t* k_sf_seq = index_k_sf + static_cast<size_t>(seq_slot) * max_comp_len * 4;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const bool scores_aligned2 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u);
    const int tile_step = static_cast<int>(gridDim.x) * 4;

    for (int tile = tile_first; tile < total_tiles; tile += tile_step) {
        int blk_id = use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        bool row_valid = (blk_id >= 0) && ((t_base + gid) < compress_len);
        const uint32_t* k_row = row_valid
            ? reinterpret_cast<const uint32_t*>(k_fp4_seq + static_cast<size_t>(t_base + gid) * 64)
            : nullptr;
        uint32_t sfb = (tid4 == 0)
            ? (row_valid
                ? __ldg(reinterpret_cast<const uint32_t*>(k_sf_seq + static_cast<size_t>(t_base + gid) * 4))
                : 0x7f7f7f7fu)
            : 0x7f7f7f7fu;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        {
            uint32_t b0 = row_valid ? __ldg(k_row + tid4) : 0u;
            uint32_t b1 = row_valid ? __ldg(k_row + 4 + tid4) : 0u;
            indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                d0, d1, d2, d3, qa0[0], qa1[0], qa2[0], qa3[0], b0, b1, sfa0, sfb);
            indexer_mma_m16n8k64_mxf4_ue8m0<0>(
                e0, e1, e2, e3, qb0[0], qb1[0], qb2[0], qb3[0], b0, b1, sfa1, sfb);
        }
        {
            uint32_t b0 = row_valid ? __ldg(k_row + 8 + tid4) : 0u;
            uint32_t b1 = row_valid ? __ldg(k_row + 12 + tid4) : 0u;
            indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                d0, d1, d2, d3, qa0[1], qa1[1], qa2[1], qa3[1], b0, b1, sfa0, sfb);
            indexer_mma_m16n8k64_mxf4_ue8m0<1>(
                e0, e1, e2, e3, qb0[1], qb1[1], qb2[1], qb3[1], b0, b1, sfa1, sfb);
        }

        float s0 = (fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi)
                 + (fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi);
        float s1 = (fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi)
                 + (fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            if (use_cands) {
                int o0 = tile * 8 + tid4 * 2;
                float v0 = (blk_id >= 0 && t_base + tid4 * 2 < compress_len) ? s0 : -INFINITY;
                float v1 = (blk_id >= 0 && t_base + tid4 * 2 + 1 < compress_len) ? s1 : -INFINITY;
                if (scores_aligned2) {
                    *reinterpret_cast<float2*>(scores + o0) = make_float2(v0, v1);
                } else {
                    scores[o0] = v0;
                    scores[o0 + 1] = v1;
                }
            } else if (blk_id >= 0) {
                int o0 = t_base + tid4 * 2;
                int o1 = o0 + 1;
                if (o1 < compress_len && scores_aligned2) {
                    *reinterpret_cast<float2*>(scores + o0) = make_float2(s0, s1);
                } else {
                    if (o0 < compress_len) scores[o0] = s0;
                    if (o1 < compress_len) scores[o1] = s1;
                }
            }
        }
    }
}

// Generic scalar fallback Stage-1 MXFP4 indexer scorer for non-32x128 shapes.
__global__ void __launch_bounds__(256, 4) indexer_score_mxfp4_generic_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint8_t* __restrict__ index_k_fp4,
    const uint8_t* __restrict__ index_k_sf,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int index_n_heads,
    int index_head_dim) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ids[tok];
    int compress_len = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
    if (compress_len <= index_topk) return;

    int seq_slot = seq_slots[tok];
    int k_fp4_dim = index_head_dim >> 1;
    int k_sf_dim = index_head_dim >> 5;
    float scale = rsqrtf(static_cast<float>(index_head_dim * index_n_heads));
    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * index_n_heads * index_head_dim;
    const float* w_tok = w_idx_f32 + static_cast<size_t>(tok) * index_n_heads;
    const uint8_t* k_fp4_seq = index_k_fp4 + static_cast<size_t>(seq_slot) * max_comp_len * k_fp4_dim;
    const uint8_t* k_sf_seq = index_k_sf + static_cast<size_t>(seq_slot) * max_comp_len * k_sf_dim;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    constexpr float MXFP4_FLOOR = 6.0f * 1.1754943508222875e-38f;
    for (int t = tid; t < compress_len; t += blockDim.x) {
        const uint8_t* kf_row = k_fp4_seq + static_cast<size_t>(t) * k_fp4_dim;
        const uint8_t* ks_row = k_sf_seq + static_cast<size_t>(t) * k_sf_dim;
        float total = 0.0f;
        for (int h = 0; h < index_n_heads; ++h) {
            const uint16_t* q_row = q_tok + static_cast<size_t>(h) * index_head_dim;
            float dot = 0.0f;
            for (int blk = 0; blk < k_sf_dim; ++blk) {
                int d0 = blk * 32;
                float q_amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    q_amax = fmaxf(q_amax, fabsf(bf16_to_f32(q_row[d0 + i])));
                }
                q_amax = fmaxf(q_amax, MXFP4_FLOOR);
                float scaled = __fmul_rn(q_amax, 1.0f / 6.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                uint8_t q_ue = static_cast<uint8_t>(max(1, min(253, exp_u + 127)));
                float q_inv_s = __uint_as_float(static_cast<uint32_t>(254 - q_ue) << 23);
                float bdot = 0.0f;
                for (int p = 0; p < 16; ++p) {
                    float q0 = fminf(fmaxf(bf16_to_f32(q_row[d0 + p * 2]) * q_inv_s, -6.0f), 6.0f);
                    float q1 = fminf(fmaxf(bf16_to_f32(q_row[d0 + p * 2 + 1]) * q_inv_s, -6.0f), 6.0f);
                    uint8_t qp = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(q0, q1), __NV_E2M1, cudaRoundNearest));
                    float2 qf = fp4x2_e2m1_to_float2(qp);
                    float2 kf = fp4x2_e2m1_to_float2(kf_row[blk * 16 + p]);
                    bdot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, bdot));
                }
                uint8_t k_ue = ks_row[blk];
                if (bdot != 0.0f && k_ue != 0xFFu) {
                    dot += ldexpf(bdot, static_cast<int>(q_ue) + static_cast<int>(k_ue) - 254);
                }
            }
            total = fmaf(fmaxf(dot, 0.0f), w_tok[h] * scale, total);
        }
        scores[t] = total;
    }
}

// Level-2 Radix Top-K Stage 2 (Layers 24, 28, 32, 36):
// Maps selected candidate positions back to strictly ascending original compressed slots.
#ifdef DS_ENABLE_TCGEN05
// =============================================================================
// Blackwell SM103 native tcgen05 BF16 Lightning Indexer (M=128, N=256)
//
// Shares K[128 keys, 128 dims] across Q_TILE=8 query tokens (N=8*32=256 heads)
// via native tcgen05.mma.cta_group::1.kind::f16 (double-buffered 512-col TMEM +
// 3-stage cp.async.ca SMEM), overlapping ReLU*weight head reduction (0 shuffles,
// 100% coalesced 128B score writes) behind the next tile's tcgen05 MMA.
// =============================================================================

__device__ __forceinline__ void itc_cp16_ca(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(htc_u32(s)), "l"(g));
}

__device__ __forceinline__ void itc_ld32(float o[32], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(o[0]),  "=f"(o[1]),  "=f"(o[2]),  "=f"(o[3]),
          "=f"(o[4]),  "=f"(o[5]),  "=f"(o[6]),  "=f"(o[7]),
          "=f"(o[8]),  "=f"(o[9]),  "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15]),
          "=f"(o[16]), "=f"(o[17]), "=f"(o[18]), "=f"(o[19]),
          "=f"(o[20]), "=f"(o[21]), "=f"(o[22]), "=f"(o[23]),
          "=f"(o[24]), "=f"(o[25]), "=f"(o[26]), "=f"(o[27]),
          "=f"(o[28]), "=f"(o[29]), "=f"(o[30]), "=f"(o[31])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

static constexpr uint32_t IDX_TC5_K128_LBO = 129 * 16; // 2064 B
static constexpr uint32_t IDX_TC5_Q256_LBO = 257 * 16; // 4112 B

struct alignas(128) IdxTc5SharedSmem {
    uint16_t s_q[16][257][8];    // 65,792 B (8 tokens x 32 heads x 128 dims)
    uint16_t s_k[3][16][129][8]; // 99,072 B (3 stages x 128 keys x 128 dims)
    float    s_w[8][32];         // 1,024 B
    int      s_clens[8];
    int      s_slots[8];
    int      s_pass_slots[8];
    int      s_pass_max_clen[8];
    int      s_n_slot_passes;
    int      s_max_clen;
    int      s_any_active;
    uint64_t mbar_mma[2];
    uint64_t mbar_kfree[3];
    uint32_t tmem_base;
};

__global__ void __launch_bounds__(512, 1)
indexer_score_tc5_shared_m128n256_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint16_t* __restrict__ index_k_cache,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<IdxTc5SharedSmem*>(raw);

    const int q_base = static_cast<int>(blockIdx.x) * 8;
    const int q_count = min(8, n_tokens - q_base);
    if (q_count <= 0) return;
    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, lw = warp & 3;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(htc_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        htc_mbar_init(htc_u32(&sm.mbar_mma[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_mma[1]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[1]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[2]), 1);
        int slot0 = seq_slots[q_base], same = 1, mx = 0, act = 0;
        for (int i = 0; i < 8; ++i) {
            int cl = 0;
            int sl = slot0;
            if (i < q_count) {
                sl = seq_slots[q_base + i];
                if (sl != slot0) same = 0;
                int pos = pos_ids[q_base + i];
                cl = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
            }
            sm.s_slots[i] = sl;
            sm.s_clens[i] = cl;
            if (cl > mx) mx = cl;
            if (cl > index_topk) act = 1;
        }
        sm.s_max_clen = mx;
        sm.s_any_active = act;
        if (same) {
            sm.s_n_slot_passes = act ? 1 : 0;
            sm.s_pass_slots[0] = slot0;
            sm.s_pass_max_clen[0] = mx;
        } else {
            int n_passes = 0;
            for (int i = 0; i < q_count; ++i) {
                int cl = sm.s_clens[i];
                if (cl <= index_topk) continue;
                int sl = sm.s_slots[i];
                int found = -1;
                for (int j = 0; j < n_passes; ++j) {
                    if (sm.s_pass_slots[j] == sl) {
                        found = j;
                        break;
                    }
                }
                if (found >= 0) {
                    if (cl > sm.s_pass_max_clen[found]) sm.s_pass_max_clen[found] = cl;
                } else {
                    sm.s_pass_slots[n_passes] = sl;
                    sm.s_pass_max_clen[n_passes] = cl;
                    ++n_passes;
                }
            }
            sm.s_n_slot_passes = n_passes;
        }
    }
    __syncthreads();
    const uint32_t tmem = sm.tmem_base;
    if (!sm.s_any_active || k_split * 128 >= sm.s_max_clen) {
        __syncthreads();
        if (warp == 0) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
        }
        return;
    }

    const float scale = 1.0f / 64.0f;
    if (tid < 256) {
        int qi = tid >> 5, hi = tid & 31;
        sm.s_w[qi][hi] = (qi < q_count) ? (__ldg(w_idx_f32 + static_cast<size_t>(q_base + qi) * 32 + hi) * scale) : 0.0f;
    }

    const int k8 = tid & 15;
    const int r_sub = tid >> 4;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_idx_bf16 + static_cast<size_t>(q_base) * 32 * 128);
    #pragma unroll
    for (int rb = 0; rb < 256; rb += 32) {
        int row = rb + r_sub;
        int qi = row >> 5;
        if (qi < q_count) {
            itc_cp16_ca(&sm.s_q[k8][row][0], q4_base + static_cast<size_t>(row) * 16 + k8);
        } else {
            *reinterpret_cast<uint4*>(&sm.s_q[k8][row][0]) = zero4;
        }
    }
    hc_cp_async_commit();
    __syncthreads();

    const int q0_l = wg * 2, q1_l = wg * 2 + 1;
    const int cl0 = sm.s_clens[q0_l], cl1 = sm.s_clens[q1_l];
    const bool q0_valid = (q0_l < q_count) && (cl0 > index_topk);
    const bool q1_valid = (q1_l < q_count) && (cl1 > index_topk);
    float w0[32], w1[32];
    #pragma unroll
    for (int h = 0; h < 32; ++h) { w0[h] = sm.s_w[q0_l][h]; w1[h] = sm.s_w[q1_l][h]; }
    float* sc0 = q0_valid ? (score_scratch + static_cast<size_t>(q_base + q0_l) * score_stride) : nullptr;
    float* sc1 = q1_valid ? (score_scratch + static_cast<size_t>(q_base + q1_l) * score_stride) : nullptr;

    const uint32_t idesc = htc_idesc(128, 256, 0, 0);
    const uint32_t row_off_tmem = (static_cast<uint32_t>(lw * 32) << 16) + static_cast<uint32_t>(wg * 64);
    const int k_local = lw * 32 + lane;
    const int t_first = k_split * 128;
    const int t_step = k_splits * 128;

    uint32_t ph_mma[2] = {0u, 0u};
    uint32_t ph_kfree[3] = {0u, 0u, 0u};
    const int n_slot_passes = sm.s_n_slot_passes;

    for (int sp = 0; sp < n_slot_passes; ++sp) {
        const int cur_slot = sm.s_pass_slots[sp];
        const int max_clen = sm.s_pass_max_clen[sp];
        if (t_first >= max_clen) continue;

        const bool act0 = q0_valid && (sm.s_slots[q0_l] == cur_slot);
        const bool act1 = q1_valid && (sm.s_slots[q1_l] == cur_slot);
        const uint4* k_seq4 = reinterpret_cast<const uint4*>(
            index_k_cache + static_cast<size_t>(cur_slot) * max_comp_len * 128);
        auto load_k128 = [&](int t_base, int stg) {
            #pragma unroll
            for (int rb = 0; rb < 128; rb += 32) {
                int r = rb + r_sub;
                if (t_base + r < max_clen) {
                    itc_cp16_ca(&sm.s_k[stg][k8][r][0], k_seq4 + static_cast<size_t>(t_base + r) * 16 + k8);
                } else {
                    *reinterpret_cast<uint4*>(&sm.s_k[stg][k8][r][0]) = zero4;
                }
            }
            hc_cp_async_commit();
        };

        const int n_iters = (max_clen - t_first + t_step - 1) / t_step;

        load_k128(t_first, 0);
        if (n_iters > 1) load_k128(t_first + t_step, 1);

        if (n_iters > 1) hc_cp_async_wait<1>();
        else hc_cp_async_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        if (tid == 0) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                htc_mma(tmem + 0u,
                    htc_sdesc(htc_u32(sm.s_k[0][ks * 2]), IDX_TC5_K128_LBO, 128),
                    htc_sdesc(htc_u32(sm.s_q[ks * 2]), IDX_TC5_Q256_LBO, 128),
                    idesc, (ks > 0) ? 1 : 0);
            }
            htc_commit_mbar(htc_u32(&sm.mbar_mma[0]));
            htc_commit_mbar(htc_u32(&sm.mbar_kfree[0]));
        }

        for (int it = 0; it < n_iters; ++it) {
            const int tbuf = it & 1;
            const int nxt_tbuf = tbuf ^ 1;
            const int nxt_it = it + 1;
            const int p_it = it + 2;

            if (p_it < n_iters) {
                int p_stg = p_it % 3;
                if (p_it >= 3) {
                    htc_mbar_wait(htc_u32(&sm.mbar_kfree[p_stg]), ph_kfree[p_stg]);
                    ph_kfree[p_stg] ^= 1u;
                }
                load_k128(t_first + p_it * t_step, p_stg);
            }

            htc_mbar_wait(htc_u32(&sm.mbar_mma[tbuf]), ph_mma[tbuf]);
            ph_mma[tbuf] ^= 1u;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if (nxt_it < n_iters) {
                if (p_it < n_iters) hc_cp_async_wait<1>();
                else hc_cp_async_wait<0>();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
                if (tid == 0) {
                    int n_stg = nxt_it % 3;
                    uint32_t dst_t = tmem + static_cast<uint32_t>(nxt_tbuf * 256);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        htc_mma(dst_t,
                            htc_sdesc(htc_u32(sm.s_k[n_stg][ks * 2]), IDX_TC5_K128_LBO, 128),
                            htc_sdesc(htc_u32(sm.s_q[ks * 2]), IDX_TC5_Q256_LBO, 128),
                            idesc, (ks > 0) ? 1 : 0);
                    }
                    htc_commit_mbar(htc_u32(&sm.mbar_mma[nxt_tbuf]));
                    htc_commit_mbar(htc_u32(&sm.mbar_kfree[n_stg]));
                }
            }

            const int t_idx = t_first + it * t_step + k_local;
            const uint32_t cur_base = tmem + static_cast<uint32_t>(tbuf * 256) + row_off_tmem;
            if (act0) {
                float d[32];
                itc_ld32(d, cur_base);
                float s = 0.0f;
                #pragma unroll
                for (int h = 0; h < 32; ++h) s = fmaf(fmaxf(d[h], 0.0f), w0[h], s);
                if (t_idx < cl0) sc0[t_idx] = s;
            }
            if (act1) {
                float d[32];
                itc_ld32(d, cur_base + 32u);
                float s = 0.0f;
                #pragma unroll
                for (int h = 0; h < 32; ++h) s = fmaf(fmaxf(d[h], 0.0f), w1[h], s);
                if (t_idx < cl1) sc1[t_idx] = s;
            }
            if (it + 2 < n_iters) __syncthreads();
        }

        if (sp + 1 < n_slot_passes) {
            // Drain remaining mbar_kfree arrivals and wait for all warpgroup TMEM loads
            // before the next distinct sequence slot overwrites s_k and tmem.
            int drain_start = max(0, n_iters - 3);
            for (int d_it = drain_start; d_it < n_iters; ++d_it) {
                int d_stg = d_it % 3;
                htc_mbar_wait(htc_u32(&sm.mbar_kfree[d_stg]), ph_kfree[d_stg]);
                ph_kfree[d_stg] ^= 1u;
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}

static inline void ensure_idx_tc5_smem_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(
            indexer_score_tc5_shared_m128n256_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(IdxTc5SharedSmem));
        done = true;
    }
}
#endif // DS_ENABLE_TCGEN05

template <bool FULL_SCORE_STRIDE = false>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix8_candidates_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    bool use_cands = (compress_len > cand_topk_blocks * 8);
    int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;

    auto load_cand_score = [&](int t) -> float {
        if constexpr (FULL_SCORE_STRIDE) {
            if (use_cands) {
                int blk = __ldg(c_row + (t >> 3));
                int orig_t = blk * 8 + (t & 7);
                return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
            }
        }
        return __ldg(scores + t);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = index_topk;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int t = tid; t < scan_len; t += 256) {
            uint32_t k = indexer_score_to_key(load_cand_score(t));
            if ((k & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < scan_len && out_written < index_topk; base += 256) {
        int t = base + tid;
        uint32_t k = (t < scan_len) ? indexer_score_to_key(load_cand_score(t)) : 0u;
        int is_gt = (t < scan_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < scan_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) {
                int orig_t = use_cands ? (__ldg(c_row + (t >> 3)) * 8 + (t & 7)) : t;
                out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            }
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += 256) {
        out_row[window_size + t] = -1;
    }
}

__global__ void indexer_score_topk_bf16_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const uint16_t* __restrict__ index_k_cache,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size)
    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % window_size) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk (<= 512)
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (window_size + t) : -1;
        }
        return;
    }

    // 3. Full DeepSeek-V4.1 Lightning Indexer scoring when compress_len > index_topk
    __shared__ float s_w[32];
    if (tid < index_n_heads) {
        float scale = rsqrtf(static_cast<float>(index_head_dim * index_n_heads));
        s_w[tid] = w_idx_f32[static_cast<size_t>(tok) * index_n_heads + tid] * scale;
    }
    __syncthreads();

    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * index_n_heads * index_head_dim;
    const uint16_t* k_seq = index_k_cache + static_cast<size_t>(seq_slot) * max_comp_len * index_head_dim;
    float* scores = score_scratch + static_cast<size_t>(tok) * max_comp_len;

    int warp = tid >> 5;
    int lane = tid & 31; // 1 lane per index head (32 heads!)
    int n_warps = blockDim.x >> 5;

    for (int t = warp; t < compress_len; t += n_warps) {
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_seq + static_cast<size_t>(t) * index_head_dim);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(q_tok + static_cast<size_t>(lane) * index_head_dim);
        float dot = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 64; ++j) {
            float2 qf = __bfloat1622float2(q2[j]);
            float2 kf = __bfloat1622float2(k2[j]);
            dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot));
        }
        float contrib = fmaxf(dot, 0.0f) * s_w[lane];
        float sc = warp_reduce_sum(contrib);
        if (lane == 0) {
            scores[t] = sc;
        }
    }
    __syncthreads();

    // Order-preserving IEEE-754 float -> uint32_t mapping:
    //   NaN -> 0 (strictly below -inf), -0.0f normalized to +0.0f.
    auto score_to_key = [](float f) -> uint32_t {
        if (isnan(f)) return 0u;
        uint32_t u = __float_as_uint(f);
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    // Exact 32-bit radix selection of the K-th largest ordered IEEE-754 key (zero atomics,
    // exact for arbitrary dynamic range, single-ULP gaps, negative/Inf/NaN, and ties).
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];
    __shared__ int s_cnt_gt;
    uint32_t thresh_key = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint32_t cand = thresh_key | (1u << bit);
        int c = 0;
        for (int t = tid; t < compress_len; t += blockDim.x) {
            if (score_to_key(scores[t]) >= cand) ++c;
        }
        c = static_cast<int>(warp_reduce_sum(static_cast<float>(c)));
        if (lane == 0) s_warp_a[warp] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
            s_cnt_gt = tot;
        }
        __syncthreads();
        if (s_cnt_gt >= index_topk) thresh_key = cand;
    }

    // Count strictly-greater keys so equal-key ties only fill remaining slots up to index_topk.
    int gt_local = 0;
    for (int t = tid; t < compress_len; t += blockDim.x) {
        if (score_to_key(scores[t]) > thresh_key) ++gt_local;
    }
    gt_local = static_cast<int>(warp_reduce_sum(static_cast<float>(gt_local)));
    if (lane == 0) s_warp_a[warp] = gt_local;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
        s_cnt_gt = tot;
    }
    __syncthreads();

    int ties_allowed = max(0, index_topk - s_cnt_gt);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order (matches model.py .sort()).
    for (int base = 0; base < compress_len && out_written < index_topk; base += blockDim.x) {
        int t = base + tid;
        uint32_t k = (t < compress_len) ? score_to_key(scores[t]) : 0u;
        int is_gt = (t < compress_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < compress_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = window_size + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += blockDim.x) {
        out_row[window_size + t] = -1;
    }
}

extern "C" {

int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,
    const uint16_t* embed_weight,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if ((dim & 7) == 0 && hc_mult == 4
        && (reinterpret_cast<uintptr_t>(embed_weight) & 15u) == 0
        && (reinterpret_cast<uintptr_t>(out_hc) & 15u) == 0) {
        int dim8 = dim >> 3;
        int threads = (dim8 >= 640) ? 320 : ((dim8 >= 256) ? 256 : 128);
        if (n_tokens >= 64) {
            embed_expand_hc_vec8_kernel<true><<<n_tokens, threads, 0, st>>>(
                token_ids, embed_weight, out_hc, dim8);
        } else {
            embed_expand_hc_vec8_kernel<false><<<n_tokens, threads, 0, st>>>(
                token_ids, embed_weight, out_hc, dim8);
        }
    } else {
        embed_expand_hc_kernel<<<n_tokens, 256, 0, st>>>(
            token_ids, embed_weight, out_hc, dim, hc_mult);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_strided_bf16(
    const uint16_t* x,
    int in_stride,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    int threads = (dim >= 1024) ? 256 : 128;
    rmsnorm_bf16_kernel<<<n_rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, in_stride, weight, y, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    return ds_rmsnorm_strided_bf16(x, dim, weight, y, n_rows, dim, eps, stream);
}

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    float* partials = get_hc_partials();
    int hc_dim = dim * hc_mult;
#ifdef DS_ENABLE_TCGEN05
    if (n_tokens >= 128 && n_tokens <= 8192 && hc_mult == 4 && (hc_dim & 127) == 0) {
        ensure_hc_tc5_smem_attr();
        int n_m_tiles = (n_tokens + 127) >> 7;
        int max_k_tiles = hc_dim >> 7;
        int k_splits = min(HC_MAX_SPLITS, min(max_k_tiles, max(1, 152 / n_m_tiles)));
        dim3 dot_grid(k_splits, n_m_tiles);
        hc_mixes_dot_sq_tc5_m128_kernel<<<dot_grid, 512, sizeof(HcTc5Smem128), st>>>(
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        hc_sinkhorn_finalize_fast_kernel<true><<<(n_tokens + 3) / 4, 128, 0, st>>>(
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
#else
    if (n_tokens >= 128 && n_tokens <= 8192 && hc_mult == 4 && hc_dim > 0 && (hc_dim & 31) == 0
        && (reinterpret_cast<uintptr_t>(hc_fn) & 31ULL) == 0ULL) {
        int n_m_tiles = (n_tokens + 127) >> 7;
        int max_k_tiles = hc_dim >> 5;
        // 564 = 3 CTAs/SM x 188 SM120 SMs (0 tail wave; e.g. M=4096 -> 17 x 32 = 544 CTAs)
        int k_splits = min(HC_MAX_SPLITS, min(max_k_tiles, max(1, 564 / n_m_tiles)));
        dim3 dot_grid(k_splits, n_m_tiles);
        hc_mixes_dot_sq_sm120_kernel<128><<<dot_grid, 256, 0, st>>>(
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        hc_sinkhorn_finalize_fast_kernel<true><<<(n_tokens + 3) / 4, 128, 0, st>>>(
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
#endif
    if (n_tokens >= 17 && n_tokens <= 8192 && hc_mult == 4 && hc_dim > 0 && (hc_dim & 31) == 0
        && (reinterpret_cast<uintptr_t>(hc_fn) & 31ULL) == 0ULL) {
        int n_m_tiles = (n_tokens + 63) >> 6;
        int max_k_tiles = hc_dim >> 5;
        int k_splits = min(HC_MAX_SPLITS, min(max_k_tiles, max(1, 564 / n_m_tiles)));
        dim3 dot_grid(k_splits, n_m_tiles);
        hc_mixes_dot_sq_sm120_kernel<64><<<dot_grid, 128, 0, st>>>(
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        hc_sinkhorn_finalize_fast_kernel<true><<<(n_tokens + 3) / 4, 128, 0, st>>>(
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
    int mix_hc = (2 + hc_mult) * hc_mult;
    dim3 dot_grid(mix_hc * HC_K_SPLITS, n_tokens);
    hc_mixes_dot_splitk_kernel<<<dot_grid, 128, 0, st>>>(
        x_hc, hc_fn, partials, hc_dim, hc_mult);
    hc_sinkhorn_finalize_kernel<<<n_tokens, 256, 0, st>>>(
        x_hc, partials, hc_scale, hc_base, out_pre, out_post, out_comb,
        hc_dim, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (dim == 5120 && hc_mult == 4) {
        hc_pre_rmsnorm_5120_kernel<false, false><<<n_tokens, 640, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, nullptr, nullptr, eps);
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16_and_moe_f16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = ds_moe_get_a_f16_ptr();
    if (dim == 5120 && hc_mult == 4) {
        hc_pre_rmsnorm_5120_kernel<true, false><<<n_tokens, 640, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, dst_f16, nullptr, nullptr, eps);
    } else {
        hc_pre_rmsnorm_bf16_kernel<true><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, dst_f16, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_mxfp8_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (dim == 5120 && hc_mult == 4) {
        hc_pre_rmsnorm_5120_kernel<false, true><<<n_tokens, 640, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dst_fp8, dst_sf, eps);
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    uint16_t* out,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim2 = dim >> 1;
    dim3 grid((dim2 + 255) / 256, n_tokens);
    hc_pre_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, pre_mix, out, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_bf16(
    const uint16_t* sub_out,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, nullptr, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_f32_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (sub_out == nullptr && dim == 5120 && hc_mult == 4 && n_tokens >= 32) {
        dim3 grid(2, n_tokens);
        hc_post_prefill_f32_5120_kernel<<<grid, 320, 0, st>>>(
            sub_out_f32, residual, post_mix, comb_mix, out_hc);
        return static_cast<int>(cudaGetLastError());
    }
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<true><<<grid, 128, 0, st>>>(
        sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_moe_partials_bf16(
    const uint16_t* sub_out,
    const float* moe_w2_partial_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int topk,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, 1);
    hc_post_kernel<false, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, const_cast<float*>(moe_w2_partial_f32), residual, post_mix, comb_mix, out_hc, dim, hc_mult, topk);
    return static_cast<int>(cudaGetLastError());
}

__global__ void bf16_to_f32_vec8_kernel(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int n_vec8) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    uint4 sv = __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]);
    float2 f3 = __bfloat1622float2(b2[3]);
    float4* d4 = reinterpret_cast<float4*>(dst_f32);
    d4[idx * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
    d4[idx * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

int ds_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    int n_vec8 = n_elems >> 3;
    if (n_vec8 > 0) {
        bf16_to_f32_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            src_bf16, dst_f32, n_vec8);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_moe_partials_batch_bf16(
    const uint16_t* sub_out,
    const float* moe_w2_partial_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int topk,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, const_cast<float*>(moe_w2_partial_f32), residual, post_mix, comb_mix, out_hc, dim, hc_mult, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_pre_rmsnorm_5120_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int add_mode,
    int topk_partials,
    int out_extra,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = (out_extra == 1 || out_extra == 3) ? ds_moe_get_a_f16_ptr() : nullptr;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    if (out_extra == 2) ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (out_extra == 3 || out_extra == 4) ds_cublaslt_get_aux_act_ptrs(&dst_fp8, &dst_sf);

    if (add_mode == 0 && out_extra == 0) {
        hc_post_pre_rmsnorm_5120_kernel<false, false, false, false><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, 0, eps);
    } else if (add_mode == 0 && out_extra == 1) {
        hc_post_pre_rmsnorm_5120_kernel<false, false, true, false><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, nullptr, nullptr, 0, eps);
    } else if (add_mode == 0 && out_extra == 2) {
        hc_post_pre_rmsnorm_5120_kernel<false, false, false, true><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps);
    } else if (add_mode == 0 && out_extra == 3) {
        hc_post_pre_rmsnorm_5120_kernel<false, false, true, true><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, 0, eps);
    } else if (add_mode == 0 && out_extra == 4) {
        if (n_tokens >= 64 && sub_out != nullptr) {
            hc_post_pre_rmsnorm_5120_prefill_640_mxfp8_kernel<<<n_tokens, 640, 0, st>>>(
                sub_out, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, dst_fp8, dst_sf, eps);
        } else {
            hc_post_pre_rmsnorm_5120_kernel<false, false, false, true><<<n_tokens, 640, 0, st>>>(
                sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps);
        }
    } else if (add_mode == 1 && out_extra == 0) {
        hc_post_pre_rmsnorm_5120_kernel<true, false, false, false><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, 0, eps);
    } else if (add_mode == 1 && out_extra == 2) {
        hc_post_pre_rmsnorm_5120_kernel<true, false, false, true><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps);
    } else if (add_mode == 2 && out_extra == 0) {
        hc_post_pre_rmsnorm_5120_kernel<false, true, false, false><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, topk_partials, eps);
    } else if (add_mode == 2 && out_extra == 2) {
        hc_post_pre_rmsnorm_5120_kernel<false, true, false, true><<<n_tokens, 640, 0, st>>>(
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, topk_partials, eps);
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_gate_bf16(
    uint16_t* x_hc,
    const uint16_t* kv_proj,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    dim3 grid(n_tokens, hc_mult);
    engram_gate_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, kv_proj, q_weight, k_weight, nullptr, 0u, dim, hc_mult, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_gate_masked_bf16(
    uint16_t* x_hc,
    const uint16_t* kv_proj,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    const uint32_t* token_ids,
    uint32_t dead_token_id,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    dim3 grid(n_tokens, hc_mult);
    engram_gate_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, kv_proj, q_weight, k_weight, token_ids, dead_token_id, dim, hc_mult, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rope_bf16(
    uint16_t* x,
    const float* cos_sin,
    const int32_t* pos_ids,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0) return 0;
    if (!x || !cos_sin || !pos_ids) return static_cast<int>(cudaErrorInvalidValue);
    if (rope_dim == 64 && head_dim >= 64 && (head_dim & 1) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(cos_sin) & 7u) == 0u)) {
        rope_bf16_tok_r64_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x, cos_sin, pos_ids, n_heads, head_dim, inverse);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(n_tokens, n_heads);
    rope_bf16_kernel<<<grid, rope_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        x, cos_sin, pos_ids, n_heads, head_dim, rope_dim, inverse);
    return static_cast<int>(cudaGetLastError());
}

int ds_kv_norm_rope_write_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* dst_kv_cur,
    uint16_t* window_kv_slot0,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    kv_norm_rope_write_strided_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, window_kv_slot0, head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_kv_norm_rope_scatter_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* window_kv_layer,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    kv_norm_rope_scatter_strided_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, seq_slots, window_kv_layer,
        window_size, head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

__global__ void prefill_window_kv_copy_ring_kernel(
    const uint16_t* __restrict__ src_ring,
    uint16_t* __restrict__ dst_ring,
    int first_pos,
    int count,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim) {
    int i = blockIdx.x;
    if (i >= count) return;
    int pos = first_pos + i;
    int src_slot = pos % src_ring_cap;
    int dst_slot = pos % dst_ring_cap;
    int dim8 = head_dim >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ring + static_cast<size_t>(src_slot) * head_dim);
    uint4* d4 = reinterpret_cast<uint4*>(dst_ring + static_cast<size_t>(dst_slot) * head_dim);
    for (int j = threadIdx.x; j < dim8; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

int ds_prefill_window_kv_prepare_bf16(
    const uint16_t* src_ring_slot,
    uint16_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream) {
    int count = min(start_pos, copy_prev);
    if (count <= 0) return 0;
    int first_pos = start_pos - count;
    prefill_window_kv_copy_ring_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_ring_slot, dst_prefill_ring, first_pos, count, src_ring_cap, dst_ring_cap, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_prefill_window_kv_commit_bf16(
    const uint16_t* src_prefill_ring,
    uint16_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int count = min(n_tokens, dst_ring_cap);
    int first_pos = start_pos + n_tokens - count;
    prefill_window_kv_copy_ring_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_prefill_ring, dst_ring_slot, first_pos, count, src_ring_cap, dst_ring_cap, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_compressor_pool_norm_bf16(
    const float* comp_kv_f32,
    const float* comp_sc_f32,
    const uint16_t* norm_w,
    float* kv_state_f32,
    float* sc_state_f32,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (compress_ratio == 2 && n_tokens > COMP_STATE_RING * 2 - 2) {
        // Large / packed prefill batches (>62 tokens) can alias pair_ring = (pos >> 1) & 31
        // between CTA tok=0 (odd read) and CTA tok=L-1 (dangling even write). Keep pass 1
        // strictly read-only on kv_state_f32/sc_state_f32, then persist dangling even tokens
        // in pass 2 on the same stream.
        compressor_pool_norm_bf16_kernel<false><<<n_tokens, 256, 0, st>>>(
            comp_kv_f32, comp_sc_f32, norm_w, kv_state_f32, sc_state_f32,
            pos_ids, seq_slots, out_latent_bf16, n_tokens, head_dim, compress_ratio, eps);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        int persist_blocks = min(n_tokens, 256);
        compressor_persist_dangling_even_kernel<<<persist_blocks, 256, 0, st>>>(
            comp_kv_f32, comp_sc_f32, kv_state_f32, sc_state_f32,
            pos_ids, seq_slots, n_tokens, head_dim);
        return static_cast<int>(cudaGetLastError());
    }
    compressor_pool_norm_bf16_kernel<true><<<n_tokens, 256, 0, st>>>(
        comp_kv_f32, comp_sc_f32, norm_w, kv_state_f32, sc_state_f32,
        pos_ids, seq_slots, out_latent_bf16, n_tokens, head_dim, compress_ratio, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_bf16(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* index_k_cache,
    uint16_t* compress_kv_cache,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_append_k_and_rope_latent_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_cache, compress_kv_cache, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_fp4(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_fp4,
    uint8_t* index_k_sf,
    uint8_t* compress_kv_fp4,
    uint8_t* compress_kv_sf,
    int n_tokens,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    if (compress_ratio <= 0 || index_k_fp4 == nullptr || index_k_sf == nullptr ||
        compress_kv_fp4 == nullptr || compress_kv_sf == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    indexer_append_k_and_rope_latent_fp4_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_fp4, index_k_sf, compress_kv_fp4, compress_kv_sf,
        max_comp_len, compress_ratio, head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_window_topk_idxs_ring(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    build_window_topk_idxs_kernel<<<n_tokens, window_size, 0, static_cast<cudaStream_t>(stream)>>>(
        pos_ids, topk_idxs, window_size, ring_cap);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_window_topk_idxs(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    ds_stream_t stream) {
    return ds_build_window_topk_idxs_ring(pos_ids, topk_idxs, n_tokens, window_size, window_size, stream);
}

int ds_indexer_score_topk_candidates_ring_strided_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    if (score_stride <= 0) score_stride = max_comp_len;
    if (cand_block_stride <= 0) cand_block_stride = max_cand_blocks;
    auto st = static_cast<cudaStream_t>(stream);
    if (cand_mode == 0 || cand_block_size != 8 || cand_topk_blocks <= 0 ||
        cand_blocks == nullptr || index_n_heads != 32 || index_head_dim != 128) {
        if (index_n_heads == 32 && index_head_dim == 128) {
            if (n_tokens == 1) {
                dim3 grid_s(188, 1);
                indexer_score_tc_32x128_kernel<<<grid_s, 64, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch,
                    index_topk, compress_ratio, max_comp_len, score_stride);
            } else if (n_tokens <= 8) {
                // B=2..8 (incl. B=6 DSpark-5 verify) on L2/8/14: 6x less index_k traffic across SMs!
                dim3 grid_s(1, 188);
                indexer_score_tc_qtiled_32x128_kernel<false, 8><<<grid_s, 256, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
#ifdef DS_ENABLE_TCGEN05
            } else if (n_tokens >= 32) {
                ensure_idx_tc5_smem_attr();
                int q_tiles = (n_tokens + 7) / 8;
                int k_splits = max(1, 188 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                indexer_score_tc5_shared_m128n256_kernel<<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
#endif
            } else {
                int q_tiles = (n_tokens + 15) / 16;
                int k_splits = max(1, 188 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                indexer_score_tc_qtiled_32x128_kernel<false, 16><<<grid_s, 512, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
            }
            launch_indexer_topk_radix12<false, false>(
                pos_ids, score_scratch, nullptr, topk_idxs, n_tokens, window_size, ring_cap, index_topk,
                compress_ratio, max_comp_len, score_stride, 0, st);
            return static_cast<int>(cudaGetLastError());
        }
        indexer_score_topk_bf16_kernel<<<n_tokens, 256, 0, st>>>(
            q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, topk_idxs,
            window_size, index_topk, compress_ratio, max_comp_len, index_n_heads, index_head_dim);
        return static_cast<int>(cudaGetLastError());
    }
    if (cand_mode == 1) {
        if (n_tokens == 1) {
            dim3 grid_s(188, 1);
            indexer_score_tc_32x128_kernel<<<grid_s, 64, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride);
        } else if (n_tokens <= 8) {
            // L20 full-context indexer: 6x fewer index_k reads!
            dim3 grid_s(1, 188);
            indexer_score_tc_qtiled_32x128_kernel<false, 8><<<grid_s, 256, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
#ifdef DS_ENABLE_TCGEN05
        } else if (n_tokens >= 32) {
            ensure_idx_tc5_smem_attr();
            int q_tiles = (n_tokens + 7) / 8;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc5_shared_m128n256_kernel<<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
#endif
        } else {
            int q_tiles = (n_tokens + 15) / 16;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc_qtiled_32x128_kernel<false, 16><<<grid_s, 512, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
        }
        launch_indexer_select_candidate_blocks(
            pos_ids, score_scratch, cand_block_scores, cand_blocks, n_tokens,
            compress_ratio, max_comp_len, score_stride, max_cand_blocks, cand_block_stride,
            cand_topk_blocks, cand_block_size, st);
        launch_indexer_topk_radix12<false, false>(
            pos_ids, score_scratch, nullptr, topk_idxs, n_tokens, window_size, ring_cap, index_topk,
            compress_ratio, max_comp_len, score_stride, 0, st);
    } else {
#ifdef DS_ENABLE_TCGEN05
        bool can_shared_tc5 = (n_tokens >= 32)
            && ((cand_block_stride <= cand_topk_blocks) || (score_stride > cand_topk_blocks * 8));
#endif
        if (n_tokens == 1) {
            dim3 grid_s(188, 1);
            indexer_score_tc_32x128_candidates_kernel<<<grid_s, 64, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, cand_blocks, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            launch_indexer_topk_radix12<false, true>(
                pos_ids, score_scratch, cand_blocks, topk_idxs, 1,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
        } else if (n_tokens <= 8) {
            dim3 grid_s(1, 188);
            if (score_stride >= max_comp_len) {
                // B=2..8 (incl. B=6 DSpark-5 verify) on L24..39: shared-SMEM up to 96k ctx,
                // seamless candidate-only fallback at 96k..1M ctx, 100% bit-exact via FULL_SCORE_STRIDE!
                indexer_score_tc_qtiled_32x128_kernel<true, 8, true><<<grid_s, 256, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<true, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            } else {
                indexer_score_tc_qtiled_32x128_kernel<true, 8, false><<<grid_s, 256, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<false, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            }
#ifdef DS_ENABLE_TCGEN05
        } else if (can_shared_tc5) {
            ensure_idx_tc5_smem_attr();
            int q_tiles = (n_tokens + 7) / 8;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc5_shared_m128n256_kernel<<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
            launch_indexer_topk_radix12<true, true>(
                pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
#endif
        } else {
            int q_tiles = (n_tokens + 15) / 16;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            if (score_stride >= max_comp_len) {
                indexer_score_tc_qtiled_32x128_kernel<true, 16, true><<<grid_s, 512, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<true, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            } else {
                indexer_score_tc_qtiled_32x128_kernel<true, 16, false><<<grid_s, 512, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<false, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            }
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_score_topk_ring_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, nullptr, nullptr, topk_idxs,
        n_tokens, window_size, ring_cap, index_topk, compress_ratio, max_comp_len, max_comp_len,
        0, 0, 0, 0, 0, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_candidates_ring_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_candidates_ring_strided_mxfp4(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_fp4,
    const uint8_t* index_k_sf,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    if (compress_ratio <= 0 || index_k_fp4 == nullptr || index_k_sf == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (score_stride <= 0) score_stride = max_comp_len;
    if (cand_block_stride <= 0) cand_block_stride = max_cand_blocks;
    auto st = static_cast<cudaStream_t>(stream);
    if (cand_mode == 0 || cand_block_size != 8 || cand_topk_blocks <= 0 ||
        cand_blocks == nullptr || index_n_heads != 32 || index_head_dim != 128) {
        if (index_n_heads == 32 && index_head_dim == 128) {
            if (n_tokens == 1) {
                int k_splits = min(564, max(1, (max_comp_len + 31) / 32));
                dim3 grid_s(k_splits, 1);
                indexer_score_mxfp4_32x128_kernel<<<grid_s, 128, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, score_scratch,
                    index_topk, compress_ratio, max_comp_len, score_stride);
            } else if (n_tokens <= 8) {
                int k_splits = min(376, max(1, (max_comp_len + 7) >> 3));
                dim3 grid_s(1, k_splits);
                indexer_score_mxfp4_qtiled_32x128_kernel<false, 8><<<grid_s, 256, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
            } else if (n_tokens <= 64) {
                int q_tiles = (n_tokens + 15) / 16;
                int k_splits = max(1, 188 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                indexer_score_mxfp4_qtiled_32x128_kernel<false, 16><<<grid_s, 512, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
            } else {
                int q_tiles = (n_tokens + 19) / 20;
                int k_splits = max(1, 188 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                indexer_score_mxfp4_qtiled_32x128_kernel<false, 20><<<grid_s, 640, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
            }
            launch_indexer_topk_radix12<false, false>(
                pos_ids, score_scratch, nullptr, topk_idxs, n_tokens, window_size, ring_cap, index_topk,
                compress_ratio, max_comp_len, score_stride, 0, st);
            return static_cast<int>(cudaGetLastError());
        }
        indexer_score_mxfp4_generic_kernel<<<n_tokens, 256, 0, st>>>(
            q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, score_scratch,
            index_topk, compress_ratio, max_comp_len, score_stride, index_n_heads, index_head_dim);
        launch_indexer_topk_radix12<false, false>(
            pos_ids, score_scratch, nullptr, topk_idxs, n_tokens, window_size, ring_cap, index_topk,
            compress_ratio, max_comp_len, score_stride, 0, st);
        return static_cast<int>(cudaGetLastError());
    }
    if (cand_mode == 1) {
        if (n_tokens == 1) {
            int k_splits = min(564, max(1, (max_comp_len + 31) / 32));
            dim3 grid_s(k_splits, 1);
            indexer_score_mxfp4_32x128_kernel<<<grid_s, 128, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride);
        } else if (n_tokens <= 8) {
            int k_splits = min(376, max(1, (max_comp_len + 7) >> 3));
            dim3 grid_s(1, k_splits);
            indexer_score_mxfp4_qtiled_32x128_kernel<false, 8><<<grid_s, 256, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
        } else if (n_tokens <= 64) {
            int q_tiles = (n_tokens + 15) / 16;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_mxfp4_qtiled_32x128_kernel<false, 16><<<grid_s, 512, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
        } else {
            int q_tiles = (n_tokens + 19) / 20;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_mxfp4_qtiled_32x128_kernel<false, 20><<<grid_s, 640, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
        }
        launch_indexer_select_candidate_blocks(
            pos_ids, score_scratch, cand_block_scores, cand_blocks, n_tokens,
            compress_ratio, max_comp_len, score_stride, max_cand_blocks, cand_block_stride,
            cand_topk_blocks, cand_block_size, st);
        launch_indexer_topk_radix12<false, false>(
            pos_ids, score_scratch, nullptr, topk_idxs, n_tokens, window_size, ring_cap, index_topk,
            compress_ratio, max_comp_len, score_stride, 0, st);
    } else {
        if (n_tokens == 1) {
            int max_tiles = max(cand_topk_blocks, (max_comp_len + 7) >> 3);
            int k_splits = min(376, max(1, (max_tiles + 3) / 4));
            dim3 grid_s(k_splits, 1);
            indexer_score_mxfp4_32x128_candidates_kernel<<<grid_s, 128, 0, st>>>(
                q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            launch_indexer_topk_radix12<false, true>(
                pos_ids, score_scratch, cand_blocks, topk_idxs, 1,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
        } else if (n_tokens <= 8) {
            int k_splits = min(376, max(1, max((max_comp_len + 7) >> 3, cand_topk_blocks)));
            dim3 grid_s(1, k_splits);
            if (score_stride >= max_comp_len) {
                indexer_score_mxfp4_qtiled_32x128_kernel<true, 8, true><<<grid_s, 256, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<true, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            } else {
                indexer_score_mxfp4_qtiled_32x128_kernel<true, 8, false><<<grid_s, 256, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<false, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            }
        } else if (n_tokens <= 64) {
            int q_tiles = (n_tokens + 15) / 16;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            if (score_stride >= max_comp_len) {
                indexer_score_mxfp4_qtiled_32x128_kernel<true, 16, true><<<grid_s, 512, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<true, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            } else {
                indexer_score_mxfp4_qtiled_32x128_kernel<true, 16, false><<<grid_s, 512, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<false, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            }
        } else {
            int q_tiles = (n_tokens + 19) / 20;
            int k_splits = max(1, 188 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            if (score_stride >= max_comp_len) {
                indexer_score_mxfp4_qtiled_32x128_kernel<true, 20, true><<<grid_s, 640, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<true, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            } else {
                indexer_score_mxfp4_qtiled_32x128_kernel<true, 20, false><<<grid_s, 640, 0, st>>>(
                    q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, cand_blocks, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
                launch_indexer_topk_radix12<false, true>(
                    pos_ids, score_scratch, cand_blocks, topk_idxs, n_tokens,
                    window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks, st);
            }
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_score_topk_candidates_ring_mxfp4(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_fp4,
    const uint8_t* index_k_sf,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_mxfp4(
        q_idx_bf16, w_idx_f32, index_k_fp4, index_k_sf, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_ring_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, topk_idxs,
        n_tokens, window_size, window_size, index_topk, compress_ratio, max_comp_len,
        index_n_heads, index_head_dim, stream);
}

int ds_extract_hc_mean_bf16(
    const uint16_t* x_hc,
    uint16_t* out_main_hidden,
    int target_slot,
    int n_targets,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    extract_hc_mean_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, out_main_hidden, target_slot, n_targets, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_dspark_topk_idxs(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    ds_stream_t stream) {
    int row_stride = window_size + block_size;
    int threads = ((row_stride + 31) / 32) * 32;
    build_dspark_topk_idxs_kernel<<<block_size, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        start_pos_ptr, topk_idxs, window_size, ring_cap, block_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_dspark_topk_idxs_batch(
    const int32_t* start_pos_arr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    int nb,
    ds_stream_t stream) {
    if (nb <= 0 || block_size <= 0) return 0;
    int row_stride = window_size + block_size;
    int threads = ((row_stride + 31) / 32) * 32;
    build_dspark_topk_idxs_batch_kernel<<<nb * block_size, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        start_pos_arr, topk_idxs, window_size, ring_cap, block_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_patch_expert_tables(
    const DsExpertPtrPatch* ptr_patches,
    int n_ptr,
    const DsMaskPatch* mask_patches,
    int n_mask,
    ds_stream_t stream) {
    if (n_ptr <= 0 && n_mask <= 0) return 0;
    int need = max(n_ptr, n_mask * 6);
    int threads = ((need + 31) / 32) * 32;
    if (threads > 256) threads = 256;
    patch_expert_tables_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        ptr_patches, n_ptr, mask_patches, n_mask);
    return static_cast<int>(cudaGetLastError());
}

int ds_dspark_markov_add_argmax_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    float* am_val = nullptr;
    uint32_t* am_idx = nullptr;
    uint32_t* am_done = nullptr;
    cudaError_t am_err = ensure_dspark_am(st, &am_val, &am_idx, &am_done);
    if (am_err != cudaSuccess) return static_cast<int>(am_err);
    dspark_markov_add_argmax_s1_kernel<<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
        logits_row, m_embed, m_head, prev_tok_ptr, am_val, am_idx,
        am_done, out_tok_ptr, vocab, rank);
    return static_cast<int>(cudaGetLastError());
}

int ds_dspark_markov_pruned_argmax_f32(
    const float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const float* m_head_norm,
    const uint32_t* prev_tok_ptr,
    const uint32_t* base_v0_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (rank != 256 || m_head_norm == nullptr || base_v0_ptr == nullptr) {
        return ds_dspark_markov_add_argmax_f32(
            const_cast<float*>(logits_row), m_embed, m_head, prev_tok_ptr, out_tok_ptr, vocab, rank, stream);
    }
    float* am_val = nullptr;
    uint32_t* am_idx = nullptr;
    uint32_t* am_done = nullptr;
    cudaError_t am_err = ensure_dspark_am(st, &am_val, &am_idx, &am_done);
    if (am_err != cudaSuccess) return static_cast<int>(am_err);
    dspark_markov_pruned_argmax_kernel<false><<<DSPARK_PRUNED_BLOCKS, 256, 0, st>>>(
        logits_row, m_embed, m_head, m_head_norm, prev_tok_ptr, base_v0_ptr,
        am_val, am_idx, am_done, nullptr, out_tok_ptr, vocab, vocab, 0u);
    return static_cast<int>(cudaGetLastError());
}

int ds_dspark_markov_pruned_argmax_val_idx_f32(
    const float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const float* m_head_norm,
    const uint32_t* prev_tok_ptr,
    const uint32_t* base_v0_ptr,
    float* out_val_ptr,
    uint32_t* out_tok_ptr,
    int local_vocab,
    int full_vocab,
    uint32_t vocab_offset,
    int rank,
    ds_stream_t stream) {
    if (rank != 256 || m_head_norm == nullptr || base_v0_ptr == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    float* am_val = nullptr;
    uint32_t* am_idx = nullptr;
    uint32_t* am_done = nullptr;
    cudaError_t am_err = ensure_dspark_am(st, &am_val, &am_idx, &am_done);
    if (am_err != cudaSuccess) return static_cast<int>(am_err);
    dspark_markov_pruned_argmax_kernel<true><<<DSPARK_PRUNED_BLOCKS, 256, 0, st>>>(
        logits_row, m_embed, m_head, m_head_norm, prev_tok_ptr, base_v0_ptr,
        am_val, am_idx, am_done, out_val_ptr, out_tok_ptr, local_vocab, full_vocab, vocab_offset);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// ============================================================================
// SM103 On-GPU Exact FP32 Temperature + Nucleus Top-P Categorical Sampler
// ============================================================================
// 1 CTA (512 threads = 16 warps) per sequence row. Uses FP64 reduction sums for
// zero accumulation drift across V=129,280 and 26-step L2-resident bisection for
// exact nucleus top-p threshold without O(V log V) sorting or D2H logits copies.
// Preserves INVALID_TOKEN_ID (0xFFFFFFFF) on all-NaN / all-(-inf) rows.

namespace {

constexpr int SAMPLE_THREADS = 512;
constexpr int SAMPLE_WARPS = SAMPLE_THREADS / 32;
constexpr int HIST_BINS = 256;
constexpr float HIST_RANGE = 24.0f;

struct DsDistMeta {
    float max_val;
    float inv_t;
    float tau;
    uint32_t argmax_idx;
    double nuc_sum;
};

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem_warp) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? smem_warp[lane] : 0.0;
        wv = warp_sum_f64(wv);
        if (lane == 0) smem_warp[0] = wv;
    }
    __syncthreads();
    total = smem_warp[0];
    return total;
}

__device__ __forceinline__ void block_max_min_idx(
    const float* __restrict__ row,
    int vocab,
    float& out_max,
    uint32_t& out_argmax,
    float& out_min,
    float* s_max,
    uint32_t* s_idx,
    float* s_min) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    float lmin = INFINITY;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            if (v > lmax || lidx == 0xFFFFFFFFu) {
                lmax = v;
                lidx = static_cast<uint32_t>(i);
            }
            if (v < lmin) lmin = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        float on = __shfl_xor_sync(0xFFFFFFFFu, lmin, off);
        if (oi != 0xFFFFFFFFu && (lidx == 0xFFFFFFFFu || om > lmax || (om == lmax && oi < lidx))) {
            lmax = om;
            lidx = oi;
        }
        if (on < lmin) lmin = on;
    }
    if (lane == 0) {
        s_max[warp] = lmax;
        s_idx[warp] = lidx;
        s_min[warp] = lmin;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < SAMPLE_WARPS) ? s_max[lane] : -INFINITY;
        uint32_t wi = (lane < SAMPLE_WARPS) ? s_idx[lane] : 0xFFFFFFFFu;
        float wn = (lane < SAMPLE_WARPS) ? s_min[lane] : INFINITY;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            float on = __shfl_xor_sync(0xFFFFFFFFu, wn, off);
            if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || om > wm || (om == wm && oi < wi))) {
                wm = om;
                wi = oi;
            }
            if (on < wn) wn = on;
        }
        if (lane == 0) {
            s_max[0] = wm;
            s_idx[0] = wi;
            s_min[0] = wn;
        }
    }
    __syncthreads();
    out_max = s_max[0];
    out_argmax = s_idx[0];
    out_min = s_min[0];
}

__device__ __forceinline__ uint32_t block_categorical_draw(
    const float* __restrict__ row,
    int vocab,
    float max_val,
    float inv_t,
    float tau,
    double nuc_sum,
    float u,
    uint32_t fallback_idx,
    double* s_th,
    double* s_warp,
    uint32_t* s_out_tok) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double th_sum = 0.0;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v) && v >= tau) {
            th_sum += static_cast<double>(expf((v - max_val) * inv_t));
        }
    }
    // Inclusive scan across 512 threads using 16 warps
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < SAMPLE_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < SAMPLE_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double warp_base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = warp_base + val;
    double excl = incl - th_sum;
    s_th[tid] = incl;
    if (tid == 0) *s_out_tok = fallback_idx;
    __syncthreads();

    double total = s_th[SAMPLE_THREADS - 1];
    double target = static_cast<double>(fminf(fmaxf(u, 0.0f), 0.99999994f)) *
                    ((total > 0.0) ? total : nuc_sum);

    // Exactly one thread owns the interval [excl, incl) containing target.
    if (th_sum > 0.0 && excl <= target && target < incl) {
        double acc = excl;
        uint32_t chosen = fallback_idx;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= tau) {
                acc += static_cast<double>(expf((v - max_val) * inv_t));
                chosen = static_cast<uint32_t>(i);
                if (acc > target) break;
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

// Fast 3-pass exact FP32+FP64 nucleus top-p parameter finder using a 256-bin SMEM histogram
// (replaces 26-pass bisection: ~9x fewer global/L2 passes with exact boundary refinement!).
__device__ __forceinline__ void block_compute_dist_params(
    const float* __restrict__ row,
    int vocab,
    float temp,
    float top_p,
    float& out_max,
    uint32_t& out_argmax,
    float& out_inv_t,
    float& out_tau,
    double& out_nuc_sum,
    float* s_max,
    uint32_t* s_idx,
    float* s_min,
    double* s_warp,
    double* s_hist) {
    int tid = threadIdx.x;
    float min_val;
    block_max_min_idx(row, vocab, out_max, out_argmax, min_val, s_max, s_idx, s_min);
    out_inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
    out_tau = -INFINITY;
    out_nuc_sum = 0.0;
    if (out_argmax == 0xFFFFFFFFu || !isfinite(out_max) || temp <= 1e-4f) {
        return;
    }

    // Pass 2: fused exact FP64 softmax sum + 256-bin probability mass histogram in SMEM.
    if (tid < HIST_BINS) s_hist[tid] = 0.0;
    __syncthreads();

    double lsum = 0.0;
    const bool need_top_p = (top_p > 0.0f && top_p < 0.9999f);
    const float scale_bin = static_cast<float>(HIST_BINS - 1) / HIST_RANGE;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            float d = (out_max - v) * out_inv_t;
            double e = static_cast<double>(expf(-d));
            lsum += e;
            // Skip tail d >= 24.0 (exp(-24)=3.8e-11) to eliminate atomic contention on bin 255!
            if (need_top_p && d < HIST_RANGE) {
                int b = (d <= 0.0f) ? 0 : static_cast<int>(d * scale_bin);
                b = min(b, HIST_BINS - 2);
                atomicAdd(&s_hist[b], e);
            }
        }
    }
    double sum_exp = block_sum_f64(lsum, s_warp);
    if (!(sum_exp > 0.0) || !isfinite(sum_exp)) {
        return;
    }
    out_nuc_sum = sum_exp;
    if (!need_top_p) {
        return;
    }

    // Thread 0 finds the single crossing bin b_star in 256 steps (~0.5 us).
    __shared__ int s_bstar;
    __shared__ double s_prefix_before_bstar;
    if (tid == 0) {
        double target_mass = static_cast<double>(top_p) * sum_exp;
        double cum = 0.0;
        int bstar = HIST_BINS - 1;
        for (int b = 0; b < HIST_BINS; ++b) {
            if (cum + s_hist[b] >= target_mass) {
                bstar = b;
                break;
            }
            cum += s_hist[b];
        }
        s_bstar = bstar;
        s_prefix_before_bstar = cum;
    }
    __syncthreads();

    int bstar = s_bstar;
    if (bstar >= HIST_BINS - 1) {
        // Mass inside [0, HIST_RANGE) is below top_p * sum_exp; keep full support
        // so tau and nuc_sum match identically without clipping tail mass.
        out_tau = -INFINITY;
        out_nuc_sum = sum_exp;
        return;
    }

    // Pass 3: 256-bin sub-histogram inside ONLY the single crossing bin [d_lo, d_hi)
    // (width 24*T/255 -> refined across 256 equal sub-bins to 24*T/65280 = 0.00037*T!).
    float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float sub_scale = static_cast<float>(HIST_BINS) / fmaxf(d_hi - d_lo, 1e-7f);
    if (tid < HIST_BINS) s_hist[tid] = 0.0;
    __syncthreads();

    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            float d = (out_max - v) * out_inv_t;
            if (d >= d_lo && d < d_hi) {
                int sb = static_cast<int>((d - d_lo) * sub_scale);
                sb = max(0, min(HIST_BINS - 1, sb));
                atomicAdd(&s_hist[sb], static_cast<double>(expf(-d)));
            }
        }
    }
    __syncthreads();

    __shared__ float s_tau_final;
    __shared__ double s_nuc_final;
    if (tid == 0) {
        double target_mass = static_cast<double>(top_p) * sum_exp;
        double cum = s_prefix_before_bstar;
        int sstar = HIST_BINS - 1;
        for (int sb = 0; sb < HIST_BINS; ++sb) {
            cum += s_hist[sb];
            if (cum >= target_mass) {
                sstar = sb;
                break;
            }
        }
        float d_cut = (sstar >= HIST_BINS - 1)
            ? d_hi
            : (d_lo + static_cast<float>(sstar + 1) * ((d_hi - d_lo) / static_cast<float>(HIST_BINS)));
        s_tau_final = out_max - d_cut * temp;
        s_nuc_final = cum;
    }
    __syncthreads();
    out_tau = s_tau_final;
    out_nuc_sum = (s_nuc_final > 0.0) ? s_nuc_final : sum_exp;
}

__global__ void __launch_bounds__(SAMPLE_THREADS, 2) sample_top_p_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ rng_u,
    uint32_t* __restrict__ out_ids,
    int vocab) {
    int row_idx = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab);

    __shared__ float s_max[SAMPLE_WARPS];
    __shared__ uint32_t s_idx[SAMPLE_WARPS];
    __shared__ float s_min[SAMPLE_WARPS];
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_th[SAMPLE_THREADS];
    __shared__ double s_hist[HIST_BINS];
    __shared__ uint32_t s_out_tok;

    float temp = temps[row_idx];
    float top_p = top_ps[row_idx];
    float u = rng_u[row_idx];

    float max_val, inv_t, tau;
    uint32_t argmax_idx;
    double nuc_sum;
    block_compute_dist_params(
        row, vocab, temp, top_p, max_val, argmax_idx, inv_t, tau, nuc_sum,
        s_max, s_idx, s_min, s_warp, s_hist);

    if (argmax_idx == 0xFFFFFFFFu || !isfinite(max_val) || temp <= 1e-4f || !(nuc_sum > 0.0)) {
        if (tid == 0) out_ids[row_idx] = argmax_idx;
        return;
    }

    uint32_t chosen = block_categorical_draw(
        row, vocab, max_val, inv_t, tau, nuc_sum, u, argmax_idx, s_th, s_warp, &s_out_tok);
    if (tid == 0) out_ids[row_idx] = chosen;
}

__device__ __forceinline__ uint32_t block_residual_draw(
    const float* __restrict__ target_row,
    const float* __restrict__ draft_row,
    int vocab,
    float max_p, float inv_t, float tau_p, double inv_nuc_p,
    float max_q, float tau_q, double inv_nuc_q,
    float u,
    uint32_t fallback_idx,
    double* s_th,
    double* s_warp,
    uint32_t* s_out_tok) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double th_sum = 0.0;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float vp = target_row[i];
        double p = (isfinite(vp) && vp >= tau_p)
                       ? static_cast<double>(expf((vp - max_p) * inv_t)) * inv_nuc_p
                       : 0.0;
        float vq = draft_row[i];
        double q = (isfinite(vq) && vq >= tau_q)
                       ? static_cast<double>(expf((vq - max_q) * inv_t)) * inv_nuc_q
                       : 0.0;
        double diff = p - q;
        if (diff > 0.0) th_sum += diff;
    }

    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < SAMPLE_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < SAMPLE_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double warp_base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = warp_base + val;
    double excl = incl - th_sum;
    s_th[tid] = incl;
    if (tid == 0) *s_out_tok = fallback_idx;
    __syncthreads();

    double total = s_th[SAMPLE_THREADS - 1];
    // Guard (#61161): if residual mass is numerically zero, fall back to exact target distribution p.
    if (!(total > 1e-9) || !isfinite(total)) {
        return block_categorical_draw(
            target_row, vocab, max_p, inv_t, tau_p, 1.0 / inv_nuc_p, u, fallback_idx,
            s_th, s_warp, s_out_tok);
    }

    double target = static_cast<double>(fminf(fmaxf(u, 0.0f), 0.99999994f)) * total;
    if (th_sum > 0.0 && excl <= target && target < incl) {
        double acc = excl;
        uint32_t chosen = fallback_idx;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float vp = target_row[i];
            double p = (isfinite(vp) && vp >= tau_p)
                           ? static_cast<double>(expf((vp - max_p) * inv_t)) * inv_nuc_p
                           : 0.0;
            float vq = draft_row[i];
            double q = (isfinite(vq) && vq >= tau_q)
                           ? static_cast<double>(expf((vq - max_q) * inv_t)) * inv_nuc_q
                           : 0.0;
            double diff = p - q;
            if (diff > 0.0) {
                acc += diff;
                chosen = static_cast<uint32_t>(i);
                if (acc > target) break;
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

// High-bandwidth in-place Markov bigram add (`logits[v] += dot(m_embed[prev], m_head[v])`)
// for probabilistic DSpark-5 drafting without overwriting draft_logits before verify.
__global__ void __launch_bounds__(256) dspark_markov_add_inplace_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    int vocab,
    int rank) {
    uint32_t prev_tok = prev_tok_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab)) return;

    __shared__ float s_emb[256];
    const uint16_t* emb_row = m_embed + static_cast<size_t>(prev_tok) * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_emb[r] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(emb_row)[r]);
    }
    __syncthreads();

    int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int v = idx; v < vocab; v += stride) {
        const __nv_bfloat16* h_row =
            reinterpret_cast<const __nv_bfloat16*>(m_head + static_cast<size_t>(v) * rank);
        float dot = 0.0f;
        int r = 0;
        for (; r + 3 < rank; r += 4) {
            dot += s_emb[r] * __bfloat162float(h_row[r])
                 + s_emb[r + 1] * __bfloat162float(h_row[r + 1])
                 + s_emb[r + 2] * __bfloat162float(h_row[r + 2])
                 + s_emb[r + 3] * __bfloat162float(h_row[r + 3]);
        }
        for (; r < rank; ++r) {
            dot += s_emb[r] * __bfloat162float(h_row[r]);
        }
        logits_row[v] += dot;
    }
}

// Stage 1 ((2*k_drafts + 1) CTAs in parallel!): compute exact FP64 distribution metadata for
// (k_drafts + 1) target rows (bid = 0..=k_drafts) and k_drafts draft rows (bid = k_drafts+1..2*k_drafts)!
__global__ void __launch_bounds__(SAMPLE_THREADS, 2) dspark_reject_prep_f32_kernel(
    const float* __restrict__ target_logits, // [k_drafts + 1, vocab]
    const float* __restrict__ draft_logits,  // [k_drafts, vocab]
    const float* __restrict__ params,        // [8]: temp, top_p, ...
    DsDistMeta* __restrict__ meta_out,       // [2 * k_drafts + 1]
    int k_drafts,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int n_target = k_drafts + 1;
    const float* row = (bid < n_target)
                           ? (target_logits + static_cast<size_t>(bid) * vocab)
                           : (draft_logits + static_cast<size_t>(bid - n_target) * vocab);

    __shared__ float s_max[SAMPLE_WARPS];
    __shared__ uint32_t s_idx[SAMPLE_WARPS];
    __shared__ float s_min[SAMPLE_WARPS];
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_hist[HIST_BINS];

    float max_val, inv_t, tau;
    uint32_t argmax_idx;
    double nuc_sum;
    block_compute_dist_params(
        row, vocab, params[0], params[1], max_val, argmax_idx, inv_t, tau, nuc_sum,
        s_max, s_idx, s_min, s_warp, s_hist);

    if (tid == 0) {
        meta_out[bid].max_val = max_val;
        meta_out[bid].inv_t = inv_t;
        meta_out[bid].tau = tau;
        meta_out[bid].argmax_idx = argmax_idx;
        meta_out[bid].nuc_sum = nuc_sum;
    }
}

// Stage 2 (1 CTA): O(k_drafts) scalar accept/reject decisions + 1-pass draw on ONLY the winning row!
__global__ void __launch_bounds__(SAMPLE_THREADS, 1) dspark_reject_decide_f32_kernel(
    const float* __restrict__ target_logits, // [k_drafts + 1, vocab]
    const float* __restrict__ draft_logits,  // [k_drafts, vocab]
    const uint32_t* __restrict__ draft_ids,  // [k_drafts]
    const float* __restrict__ params,        // [8]: temp, top_p, u_acc[0..5], u_tail
    const DsDistMeta* __restrict__ meta,     // [2 * k_drafts + 1]
    uint32_t* __restrict__ out_tokens,       // [k_drafts + 1]
    uint32_t* __restrict__ out_count,        // [1] in 1..=(k_drafts + 1)
    int k_drafts,
    int vocab) {
    int tid = threadIdx.x;
    int n_target = k_drafts + 1;
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_th[SAMPLE_THREADS];
    __shared__ uint32_t s_out_tok;
    __shared__ int s_rej_k;
    __shared__ int s_invalid;

    if (tid == 0) {
        int rej_k = k_drafts;
        int invalid = 0;
        for (int k = 0; k < k_drafts; ++k) {
            const DsDistMeta mp = meta[k];
            const DsDistMeta mq = meta[n_target + k];
            if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
                out_tokens[k] = mp.argmax_idx;
                out_count[0] = static_cast<uint32_t>(k + 1);
                rej_k = k;
                invalid = 1;
                break;
            }
            uint32_t x = draft_ids[k];
            bool ok = false;
            if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
                const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
                const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
                float vp = t_row[x];
                float vq = d_row[x];
                double px = (isfinite(vp) && vp >= mp.tau)
                                ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                                : 0.0;
                double qx = (isfinite(vq) && vq >= mq.tau)
                                ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                                : 0.0;
                if (qx > 0.0) {
                    double u_acc = static_cast<double>(fminf(fmaxf(params[2 + k], 0.0f), 0.99999994f));
                    ok = (px >= qx) || (u_acc * qx <= px);
                }
            }
            if (ok) {
                out_tokens[k] = x;
            } else {
                rej_k = k;
                break;
            }
        }
        s_rej_k = rej_k;
        s_invalid = invalid;
    }
    __syncthreads();

    if (s_invalid) return;

    float u_tail = params[7];
    int k = s_rej_k;
    if (k < k_drafts) {
        const DsDistMeta mp = meta[k];
        const DsDistMeta mq = meta[n_target + k];
        const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
        const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
        uint32_t resampled;
        if (mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            resampled = block_residual_draw(
                t_row, d_row, vocab,
                mp.max_val, mp.inv_t, mp.tau, 1.0 / mp.nuc_sum,
                mq.max_val, mq.tau, 1.0 / mq.nuc_sum,
                u_tail, mp.argmax_idx, s_th, s_warp, &s_out_tok);
        } else {
            resampled = block_categorical_draw(
                t_row, vocab, mp.max_val, mp.inv_t, mp.tau, mp.nuc_sum, u_tail, mp.argmax_idx,
                s_th, s_warp, &s_out_tok);
        }
        if (tid == 0) {
            out_tokens[k] = resampled;
            out_count[0] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    // All k_drafts accepted -> draw exact bonus token from target_logits[k_drafts].
    const DsDistMeta mb = meta[k_drafts];
    const float* bonus_row = target_logits + static_cast<size_t>(k_drafts) * vocab;
    uint32_t bonus = mb.argmax_idx;
    if (mb.argmax_idx != 0xFFFFFFFFu && isfinite(mb.max_val) && mb.nuc_sum > 0.0) {
        bonus = block_categorical_draw(
            bonus_row, vocab, mb.max_val, mb.inv_t, mb.tau, mb.nuc_sum, u_tail, mb.argmax_idx,
            s_th, s_warp, &s_out_tok);
    }
    if (tid == 0) {
        out_tokens[k_drafts] = bonus;
        out_count[0] = static_cast<uint32_t>(k_drafts + 1);
    }
}

static DsDistMeta* g_dspark_reject_meta_arr[DS_MAX_DEVS] = {};

static inline DsDistMeta* get_dspark_reject_meta() {
    int d = ds_cur_dev();
    if (!g_dspark_reject_meta_arr[d]) {
        cudaMalloc(&g_dspark_reject_meta_arr[d], 11 * sizeof(DsDistMeta));
    }
    return g_dspark_reject_meta_arr[d];
}

// ============================================================================
// Multi-Block SM103 Parallel Sampler & Rejection Sampler (16..64 CTAs/row!)
// ============================================================================
// Eliminates the 1-SM bottleneck (~2.2ms in dspark_draft_5_prob + ~2.5ms in
// dspark_reject_sample at T>0) by spreading V=129,280 across 64 CTAs (16,384
// threads -> only 8 expf() calls per thread!) while staying 100% CUDA-Graph safe.

// Row layout: [0..64) target verify, [64..128) stream-major stashed draft, [128..192) step-major draft staging.
constexpr int MB_MAX_ROWS = 192;
constexpr int MB_MAX_BLKS = 188;
constexpr int MB_THREADS  = 256;
constexpr int MB_WARPS    = MB_THREADS / 32;
// Exact 2^44 fixed-point scale for expf(-d) in [0, 1]:
//   - Max sum across V=129,280 is 129,280 * 2^44 = 2.27e18 < UINT64_MAX (1.84e19), zero overflow!
//   - 44-bit fractional precision retains full 24-bit FP32 mantissa down to 2^-20 and resolves to 2^-44.
//   - Uses native SM120 integer add.u64 & atom.{shared,global}.add.u64 (eliminates 1:64 FP64 stalls!).
static constexpr float  MB_FX_SCALE_F = 17592186044416.0f;       // 2^44
static constexpr double MB_FX_INV_D   = 1.0 / 17592186044416.0;  // 2^-44
static constexpr unsigned long long MB_RES_EPS_U64 = 17592ULL;   // ~1e-9 * 2^44

struct MbSampleWorkspace {
    float              blk_max[MB_MAX_ROWS * MB_MAX_BLKS];
    uint32_t           blk_idx[MB_MAX_ROWS * MB_MAX_BLKS];
    unsigned long long row_sum[MB_MAX_ROWS];
    unsigned long long row_hist[MB_MAX_ROWS * HIST_BINS];
    unsigned long long row_sub_hist[MB_MAX_ROWS * HIST_BINS];
    int                row_bstar[MB_MAX_ROWS];
    unsigned long long row_prefix_bstar[MB_MAX_ROWS];
    unsigned long long blk_sum[MB_MAX_ROWS * MB_MAX_BLKS];
    DsDistMeta         meta[MB_MAX_ROWS];
    int                rej_k;
    int                rej_invalid;
    int                rej_k_arr[16];
    int                rej_invalid_arr[16];
};

static std::atomic<MbSampleWorkspace*> g_mb_ws_arr[DS_MAX_DEVS] = {};
static std::mutex g_mb_ws_mu[DS_MAX_DEVS];

static inline cudaError_t ensure_mb_ws(cudaStream_t st, MbSampleWorkspace** out) {
    int d = ds_cur_dev();
    if (d < 0 || d >= DS_MAX_DEVS) return cudaErrorInvalidDevice;
    MbSampleWorkspace* ptr = g_mb_ws_arr[d].load(std::memory_order_acquire);
    if (ptr != nullptr) {
        *out = ptr;
        return cudaSuccess;
    }
    std::lock_guard<std::mutex> lock(g_mb_ws_mu[d]);
    ptr = g_mb_ws_arr[d].load(std::memory_order_relaxed);
    if (ptr == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t cap_err = cudaStreamIsCapturing(st, &cap);
        if (cap_err != cudaSuccess) return cap_err;
        if (cap != cudaStreamCaptureStatusNone) {
            return cudaErrorStreamCaptureUnsupported;
        }
        cudaError_t alloc_err = cudaMalloc(&ptr, sizeof(MbSampleWorkspace));
        if (alloc_err != cudaSuccess) return alloc_err;
        g_mb_ws_arr[d].store(ptr, std::memory_order_release);
    }
    *out = ptr;
    return cudaSuccess;
}

__device__ __forceinline__ unsigned long long mb_warp_sum_u64(unsigned long long v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ unsigned long long mb_block_sum_u64(
    unsigned long long v, unsigned long long* s_warp) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = mb_warp_sum_u64(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        unsigned long long wv = (lane < MB_WARPS) ? s_warp[lane] : 0ULL;
        wv = mb_warp_sum_u64(wv);
        if (lane == 0) s_warp[0] = wv;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ float mb_load_param(const float* p, int param_mode, int r) {
    if (param_mode == 1) return p[0];
    if (param_mode == 0) return p[r];
    return p[(r / param_mode) * 8];
}

__device__ __forceinline__ const float* mb_row_ptr(
    const float* a_logits, const float* b_logits, int n_a, int row_idx, int vocab) {
    return (row_idx < n_a)
               ? (a_logits + static_cast<size_t>(row_idx) * vocab)
               : (b_logits + static_cast<size_t>(row_idx - n_a) * vocab);
}

// Step-major BF16 row compaction: dst[(j * nb + s) * row_elems] = src[(s * src_stride_rows + j) * row_elems]
__global__ void compact_rows_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int nb,
    int src_stride_rows,
    int keep_rows,
    int row_elems8) {
    int out_row = static_cast<int>(blockIdx.x);
    int j = out_row / nb;
    int s = out_row - j * nb;
    if (j >= keep_rows) return;
    int in_row = s * src_stride_rows + j;
    const uint4* src4 = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(in_row) * row_elems8;
    uint4* dst4 = reinterpret_cast<uint4*>(dst) + static_cast<size_t>(out_row) * row_elems8;
    for (int i = threadIdx.x; i < row_elems8; i += blockDim.x) {
        dst4[i] = __ldg(src4 + i);
    }
}

// Warp-coalesced 2x-pipelined SM120 Markov bigram add + fused max/argmax + workspace zero!
__global__ void __launch_bounds__(256, 4) dspark_markov_add_max_zero_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    const float* __restrict__ temp_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    MbSampleWorkspace* __restrict__ ws,
    int vocab) {
    uint32_t prev_tok = prev_tok_ptr[0];
    int tid = threadIdx.x;
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0) {
            ws->row_hist[tid] = 0ULL;
            ws->row_sub_hist[tid] = 0ULL;
            if (tid == 0) {
                ws->meta[0].max_val = -INFINITY;
                ws->meta[0].argmax_idx = 0xFFFFFFFFu;
                ws->meta[0].inv_t = 0.0f;
                ws->meta[0].tau = -INFINITY;
                ws->meta[0].nuc_sum = 0.0;
                ws->row_sum[0] = 0ULL;
            }
        }
        return;
    }

    __shared__ float s_emb[256];
    s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * 256) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * 256) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                logits_row[v] = lv;
                uint32_t uv = static_cast<uint32_t>(v);
                if (isfinite(lv) && (best_i == 0xFFFFFFFFu || lv > best_v || (lv == best_v && uv < best_i))) {
                    best_v = lv;
                    best_i = uv;
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }

    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        ws->row_hist[tid] = 0ULL;
        ws->row_sub_hist[tid] = 0ULL;
        float pv = -INFINITY;
        uint32_t pi = 0xFFFFFFFFu;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (fi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || fv > pv || (fv == pv && fi < pi))) {
                pv = fv;
                pi = fi;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (oi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || ov > pv || (ov == pv && oi < pi))) {
                pv = ov;
                pi = oi;
            }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            if (lane == 0) {
                float temp = temp_ptr[0];
                ws->meta[0].max_val = rv;
                ws->meta[0].argmax_idx = ri;
                ws->meta[0].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
                ws->meta[0].tau = -INFINITY;
                ws->meta[0].nuc_sum = 0.0;
                ws->row_sum[0] = 0ULL;
            }
        }
    }
}

// Batched Markov bigram add across `nb` streams (reads 66.2 MB `m_head` ONCE for all `nb` streams!)
template <int MAX_NB>
__global__ void __launch_bounds__(256, 4) dspark_markov_add_max_zero_batch_kernel(
    float* __restrict__ logits_step,   // [nb, vocab]
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks, // [nb]
    const float* __restrict__ temps,        // [nb]
    float* __restrict__ part_val,           // [nb * gridDim.x]
    uint32_t* __restrict__ part_idx,        // [nb * gridDim.x]
    uint32_t* __restrict__ done_counter,
    MbSampleWorkspace* __restrict__ ws,
    int nb,
    int vocab) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_emb[MAX_NB][256];
    __shared__ uint8_t s_valid[MAX_NB];
    for (int s = 0; s < nb; ++s) {
        uint32_t pt = prev_toks[s];
        if (pt < static_cast<uint32_t>(vocab)) {
            s_emb[s][tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * 256 + tid));
            if (tid == 0) s_valid[s] = 1;
        } else {
            s_emb[s][tid] = 0.0f;
            if (tid == 0) s_valid[s] = 0;
        }
    }
    __syncthreads();

    float best_v[MAX_NB];
    uint32_t best_i[MAX_NB];
#pragma unroll
    for (int s = 0; s < MAX_NB; ++s) {
        best_v[s] = -INFINITY;
        best_i[s] = 0xFFFFFFFFu;
    }

    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * 256) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * 256) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            float2 hf0 = __bfloat1622float2(h2[0]);
            float2 hf1 = __bfloat1622float2(h2[1]);
            float2 hf2 = __bfloat1622float2(h2[2]);
            float2 hf3 = __bfloat1622float2(h2[3]);
            int base = lane * 8;
            uint32_t uv = static_cast<uint32_t>(v);
            for (int s = 0; s < nb; ++s) {
                if (!s_valid[s]) continue;
                float dot = fmaf(hf0.x, s_emb[s][base + 0], fmaf(hf0.y, s_emb[s][base + 1], 0.0f));
                dot = fmaf(hf1.x, s_emb[s][base + 2], fmaf(hf1.y, s_emb[s][base + 3], dot));
                dot = fmaf(hf2.x, s_emb[s][base + 4], fmaf(hf2.y, s_emb[s][base + 5], dot));
                dot = fmaf(hf3.x, s_emb[s][base + 6], fmaf(hf3.y, s_emb[s][base + 7], dot));
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float* lrow = logits_step + static_cast<size_t>(s) * vocab;
                    float lv = __ldg(lrow + v) + dot;
                    lrow[v] = lv;
                    if (isfinite(lv) && (best_i[s] == 0xFFFFFFFFu || lv > best_v[s] || (lv == best_v[s] && uv < best_i[s]))) {
                        best_v[s] = lv;
                        best_i[s] = uv;
                    }
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }

    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    int gdx = static_cast<int>(gridDim.x);
    for (int s = 0; s < nb; ++s) {
        if (lane == 0) {
            s_bv[warp] = best_v[s];
            s_bi[warp] = best_i[s];
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t i = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
                if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) {
                    v = ov;
                    i = oi;
                }
            }
            if (lane == 0) {
                int p_off = s * gdx + static_cast<int>(blockIdx.x);
                asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + p_off), "f"(v) : "memory");
                asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + p_off), "r"(i) : "memory");
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gdx - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        for (int s = 0; s < nb; ++s) {
            ws->row_hist[s * HIST_BINS + tid] = 0ULL;
            ws->row_sub_hist[s * HIST_BINS + tid] = 0ULL;
            if (!s_valid[s]) {
                if (tid == 0) {
                    ws->meta[s].max_val = -INFINITY;
                    ws->meta[s].argmax_idx = 0xFFFFFFFFu;
                    ws->meta[s].inv_t = 0.0f;
                    ws->meta[s].tau = -INFINITY;
                    ws->meta[s].nuc_sum = 0.0;
                    ws->row_sum[s] = 0ULL;
                }
                continue;
            }
            float pv = -INFINITY;
            uint32_t pi = 0xFFFFFFFFu;
            int p_base = s * gdx;
            for (int idx = tid; idx < gdx; idx += 256) {
                float fv;
                uint32_t fi;
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + p_base + idx) : "memory");
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + p_base + idx) : "memory");
                if (fi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || fv > pv || (fv == pv && fi < pi))) {
                    pv = fv;
                    pi = fi;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
                if (oi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || ov > pv || (ov == pv && oi < pi))) {
                    pv = ov;
                    pi = oi;
                }
            }
            if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
            __syncthreads();
            if (warp == 0) {
                float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
                uint32_t ri = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                    if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                        rv = ov;
                        ri = oi;
                    }
                }
                if (lane == 0) {
                    float temp = temps[s];
                    ws->meta[s].max_val = rv;
                    ws->meta[s].argmax_idx = ri;
                    ws->meta[s].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
                    ws->meta[s].tau = -INFINITY;
                    ws->meta[s].nuc_sum = 0.0;
                    ws->row_sum[s] = 0ULL;
                }
            }
            __syncthreads();
        }
    }
}

// Sharded Markov bigram add for TP>1: adds dot(m_embed[prev_toks[s]], m_head_shard[v])
// in-place to logits_step[s, 0..local_vocab] with BIT-EXACT FMA + warp_reduce_sum order
// matching dspark_markov_add_max_zero[_batch]_kernel, while reading 4x fewer bytes (16.5 MB/GPU).
template <int MAX_NB>
__global__ void __launch_bounds__(256, 4) dspark_markov_add_local_kernel(
    float* __restrict__ logits_step,          // [nb, local_vocab]
    const uint16_t* __restrict__ m_embed,     // [full_vocab, 256]
    const uint16_t* __restrict__ m_head_shard,// [local_vocab, 256]
    const uint32_t* __restrict__ prev_toks,   // [nb]
    int nb,
    int local_vocab,
    int full_vocab) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if constexpr (MAX_NB == 1) {
        (void)nb;
        uint32_t prev_tok = prev_toks[0];
        if (prev_tok >= static_cast<uint32_t>(full_vocab)) return;

        __shared__ float s_emb[256];
        s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
        __syncthreads();

        int total_warps = static_cast<int>(gridDim.x) * 8;
        int w_global = static_cast<int>(blockIdx.x) * 8 + warp;
        if (w_global < local_vocab) {
            int v = w_global;
            uint4 hv_cur = ld128_na_mk(
                reinterpret_cast<const uint4*>(m_head_shard + static_cast<size_t>(v) * 256) + lane);
            while (v < local_vocab) {
                int v_nxt = v + total_warps;
                uint4 hv_nxt = hv_cur;
                if (v_nxt < local_vocab) {
                    hv_nxt = ld128_na_mk(
                        reinterpret_cast<const uint4*>(m_head_shard + static_cast<size_t>(v_nxt) * 256) + lane);
                }
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
                int base = lane * 8;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(h2[j]);
                    dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    logits_step[v] = __ldg(logits_step + v) + dot;
                }
                hv_cur = hv_nxt;
                v = v_nxt;
            }
        }
    } else {
        __shared__ float s_emb[MAX_NB][256];
        __shared__ uint8_t s_valid[MAX_NB];
        for (int s = 0; s < nb; ++s) {
            uint32_t pt = prev_toks[s];
            if (pt < static_cast<uint32_t>(full_vocab)) {
                s_emb[s][tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(pt) * 256 + tid));
                if (tid == 0) s_valid[s] = 1;
            } else {
                s_emb[s][tid] = 0.0f;
                if (tid == 0) s_valid[s] = 0;
            }
        }
        __syncthreads();

        int total_warps = static_cast<int>(gridDim.x) * 8;
        int w_global = static_cast<int>(blockIdx.x) * 8 + warp;
        if (w_global < local_vocab) {
            int v = w_global;
            uint4 hv_cur = ld128_na_mk(
                reinterpret_cast<const uint4*>(m_head_shard + static_cast<size_t>(v) * 256) + lane);
            while (v < local_vocab) {
                int v_nxt = v + total_warps;
                uint4 hv_nxt = hv_cur;
                if (v_nxt < local_vocab) {
                    hv_nxt = ld128_na_mk(
                        reinterpret_cast<const uint4*>(m_head_shard + static_cast<size_t>(v_nxt) * 256) + lane);
                }
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
                float2 hf0 = __bfloat1622float2(h2[0]);
                float2 hf1 = __bfloat1622float2(h2[1]);
                float2 hf2 = __bfloat1622float2(h2[2]);
                float2 hf3 = __bfloat1622float2(h2[3]);
                int base = lane * 8;
                for (int s = 0; s < nb; ++s) {
                    if (!s_valid[s]) continue;
                    float dot = fmaf(hf0.x, s_emb[s][base + 0], fmaf(hf0.y, s_emb[s][base + 1], 0.0f));
                    dot = fmaf(hf1.x, s_emb[s][base + 2], fmaf(hf1.y, s_emb[s][base + 3], dot));
                    dot = fmaf(hf2.x, s_emb[s][base + 4], fmaf(hf2.y, s_emb[s][base + 5], dot));
                    dot = fmaf(hf3.x, s_emb[s][base + 6], fmaf(hf3.y, s_emb[s][base + 7], dot));
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) {
                        float* lrow = logits_step + static_cast<size_t>(s) * local_vocab;
                        lrow[v] = __ldg(lrow + v) + dot;
                    }
                }
                hv_cur = hv_nxt;
                v = v_nxt;
            }
        }
    }
}

__global__ void __launch_bounds__(256) dspark_markov_add_local_generic_kernel(
    float* __restrict__ logits_step,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head_shard,
    const uint32_t* __restrict__ prev_toks,
    int nb,
    int local_vocab,
    int full_vocab,
    int rank) {
    __shared__ float s_emb[256];
    int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int s = 0; s < nb; ++s) {
        uint32_t prev_tok = prev_toks[s];
        if (prev_tok >= static_cast<uint32_t>(full_vocab)) continue;
        const uint16_t* emb_row = m_embed + static_cast<size_t>(prev_tok) * rank;
        for (int r = threadIdx.x; r < rank; r += blockDim.x) {
            s_emb[r] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(emb_row)[r]);
        }
        __syncthreads();
        float* lrow = logits_step + static_cast<size_t>(s) * local_vocab;
        for (int v = idx; v < local_vocab; v += stride) {
            const __nv_bfloat16* h_row =
                reinterpret_cast<const __nv_bfloat16*>(m_head_shard + static_cast<size_t>(v) * rank);
            float dot = 0.0f;
            int r = 0;
            for (; r + 3 < rank; r += 4) {
                dot += s_emb[r] * __bfloat162float(h_row[r])
                     + s_emb[r + 1] * __bfloat162float(h_row[r + 1])
                     + s_emb[r + 2] * __bfloat162float(h_row[r + 2])
                     + s_emb[r + 3] * __bfloat162float(h_row[r + 3]);
            }
            for (; r < rank; ++r) {
                dot += s_emb[r] * __bfloat162float(h_row[r]);
            }
            lrow[v] += dot;
        }
        __syncthreads();
    }
}

// Stage 1a: dim3(n_blks, n_rows) -> per-block (max, argmax) with float4 LDG.E.128 vectorization
__global__ void __launch_bounds__(MB_THREADS, 4) mb_max_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* row = mb_row_ptr(a_logits, b_logits, n_a, r, vocab);

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    auto upd = [&](float v, uint32_t idx) {
        if (isfinite(v) && (lidx == 0xFFFFFFFFu || v > lmax)) {
            lmax = v;
            lidx = idx;
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            uint32_t base = static_cast<uint32_t>(i4 << 2);
            upd(v4.x, base);
            upd(v4.y, base + 1);
            upd(v4.z, base + 2);
            upd(v4.w, base + 3);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            upd(__ldg(row + i), static_cast<uint32_t>(i));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (oi != 0xFFFFFFFFu && (lidx == 0xFFFFFFFFu || om > lmax || (om == lmax && oi < lidx))) {
            lmax = om;
            lidx = oi;
        }
    }
    __shared__ float s_m[MB_WARPS];
    __shared__ uint32_t s_i[MB_WARPS];
    if (lane == 0) {
        s_m[warp] = lmax;
        s_i[warp] = lidx;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < MB_WARPS) ? s_m[lane] : -INFINITY;
        uint32_t wi = (lane < MB_WARPS) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || om > wm || (om == wm && oi < wi))) {
                wm = om;
                wi = oi;
            }
        }
        if (lane == 0) {
            ws->blk_max[r * MB_MAX_BLKS + bid] = wm;
            ws->blk_idx[r * MB_MAX_BLKS + bid] = wi;
        }
    }
}

// Stage 1b: grid = n_rows, block = 256 -> reduce per-block max + clear hist/sub_hist/row_sum
__global__ void __launch_bounds__(256, 4) mb_max_reduce_zero_kernel(
    const float* __restrict__ temps,
    int param_mode,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    const uint32_t* __restrict__ prev_toks = nullptr,
    int prev_vocab = 0) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    ws->row_hist[r * HIST_BINS + tid] = 0ULL;
    ws->row_sub_hist[r * HIST_BINS + tid] = 0ULL;
    if (tid == 0) {
        if (prev_toks != nullptr && prev_toks[r] >= static_cast<uint32_t>(prev_vocab)) {
            ws->meta[r].max_val = -INFINITY;
            ws->meta[r].argmax_idx = 0xFFFFFFFFu;
            ws->meta[r].inv_t = 0.0f;
            ws->meta[r].tau = -INFINITY;
            ws->meta[r].nuc_sum = 0.0;
            ws->row_sum[r] = 0ULL;
            return;
        }
        float best_m = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (int b = 0; b < n_blks; ++b) {
            float m = ws->blk_max[r * MB_MAX_BLKS + b];
            uint32_t idx = ws->blk_idx[r * MB_MAX_BLKS + b];
            if (idx != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || m > best_m || (m == best_m && idx < best_i))) {
                best_m = m;
                best_i = idx;
            }
        }
        float temp = mb_load_param(temps, param_mode, r);
        ws->meta[r].max_val = best_m;
        ws->meta[r].argmax_idx = best_i;
        ws->meta[r].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
        ws->meta[r].tau = -INFINITY;
        ws->meta[r].nuc_sum = 0.0;
        ws->row_sum[r] = 0ULL;
    }
}

// Stage 2a: dim3(n_blks, n_rows) -> zero-FP64 exact 2^44 fixed-point uint64 sum_exp + 256-bin histogram!
__global__ void __launch_bounds__(MB_THREADS, 4) mb_hist_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    const float* __restrict__ top_ps,
    int param_mode,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) return;

    const float top_p = mb_load_param(top_ps, param_mode, r);
    const bool need_top_p = (top_p > 0.0f && top_p < 0.9999f);
    const float* row = mb_row_ptr(a_logits, b_logits, n_a, r, vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    __shared__ unsigned long long s_hist[HIST_BINS];
    __shared__ unsigned long long s_warp[MB_WARPS];
    if (need_top_p) s_hist[tid] = 0ULL;
    __syncthreads();

    unsigned long long lsum = 0ULL;
    const float scale_bin = static_cast<float>(HIST_BINS - 1) / HIST_RANGE;
    auto proc = [&](float v) {
        if (isfinite(v)) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 30.5f) {
                unsigned long long q = static_cast<unsigned long long>(expf(-d) * MB_FX_SCALE_F);
                lsum += q;
                if (need_top_p && d < HIST_RANGE && q > 0ULL) {
                    int b = (d <= 0.0f) ? 0 : static_cast<int>(d * scale_bin);
                    b = min(b, HIST_BINS - 2);
                    atomicAdd(&s_hist[b], q);
                }
            }
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc(v4.x); proc(v4.y); proc(v4.z); proc(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc(__ldg(row + i));
        }
    }
    unsigned long long bsum = mb_block_sum_u64(lsum, s_warp);
    if (tid == 0 && bsum > 0ULL) {
        atomicAdd(&ws->row_sum[r], bsum);
    }
    if (need_top_p) {
        __syncthreads();
        unsigned long long hv = s_hist[tid];
        if (hv > 0ULL) {
            atomicAdd(&ws->row_hist[r * HIST_BINS + tid], hv);
        }
    }
}

// Stage 2b: grid = n_rows, block = 256 -> parallel 8-warp uint64 prefix scan to pick crossing bin bstar!
__global__ void __launch_bounds__(256, 4) mb_hist_find_bstar_kernel(
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    int param_mode,
    MbSampleWorkspace* __restrict__ ws) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    unsigned long long sum_u64 = ws->row_sum[r];
    if (tid == 0) {
        ws->meta[r].nuc_sum = static_cast<double>(sum_u64) * MB_FX_INV_D;
        ws->row_bstar[r] = -1;
        ws->row_prefix_bstar[r] = 0ULL;
    }
    if (sum_u64 == 0ULL || ws->meta[r].inv_t <= 0.0f) return;

    float top_p = mb_load_param(top_ps, param_mode, r);
    if (!(top_p > 0.0f && top_p < 0.9999f)) return;

    unsigned long long hv = ws->row_hist[r * HIST_BINS + tid];
    unsigned long long val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ unsigned long long s_warp[8];
    __shared__ int s_bstar;
    __shared__ unsigned long long s_prefix;
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        s_bstar = HIST_BINS - 1;
        s_prefix = 0ULL;
    }
    __syncthreads();
    if (warp == 0) {
        unsigned long long wv = (lane < 8) ? s_warp[lane] : 0ULL;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    unsigned long long base = (warp > 0) ? s_warp[warp - 1] : 0ULL;
    unsigned long long incl = base + val;
    unsigned long long excl = incl - hv;
    unsigned long long target = static_cast<unsigned long long>(
        static_cast<double>(top_p) * static_cast<double>(sum_u64));
    if (target == 0ULL) target = 1ULL;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(&s_bstar, tid);
    }
    __syncthreads();
    if (tid == s_bstar) {
        s_prefix = excl;
    }
    __syncthreads();
    if (tid == 0) {
        (void)temps;
        int bstar = s_bstar;
        ws->row_bstar[r] = bstar;
        ws->row_prefix_bstar[r] = s_prefix;
        if (bstar >= HIST_BINS - 1) {
            // Mass in [0, HIST_RANGE) is below top_p * row_sum; include tail mass so
            // tau and nuc_sum (already set to full row_sum) have identical support.
            ws->meta[r].tau = -INFINITY;
        }
    }
}

// Stage 3a: dim3(n_blks, n_rows) -> zero-FP64 fine 256-bin uint64 sub-histogram inside crossing bin bstar
__global__ void __launch_bounds__(MB_THREADS, 4) mb_subhist_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    int bstar = ws->row_bstar[r];
    if (bstar < 0 || bstar >= HIST_BINS - 1) return;

    const DsDistMeta m = ws->meta[r];
    const float* row = mb_row_ptr(a_logits, b_logits, n_a, r, vocab);
    float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float sub_scale = static_cast<float>(HIST_BINS) / fmaxf(d_hi - d_lo, 1e-7f);

    __shared__ unsigned long long s_sub[HIST_BINS];
    s_sub[tid] = 0ULL;
    __syncthreads();

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);
    auto proc_sub = [&](float v) {
        if (isfinite(v)) {
            float d = (m.max_val - v) * m.inv_t;
            if (d >= d_lo && d < d_hi) {
                unsigned long long q = static_cast<unsigned long long>(expf(-d) * MB_FX_SCALE_F);
                if (q > 0ULL) {
                    int sb = static_cast<int>((d - d_lo) * sub_scale);
                    sb = max(0, min(HIST_BINS - 1, sb));
                    atomicAdd(&s_sub[sb], q);
                }
            }
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc_sub(v4.x); proc_sub(v4.y); proc_sub(v4.z); proc_sub(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc_sub(__ldg(row + i));
        }
    }
    __syncthreads();
    unsigned long long hv = s_sub[tid];
    if (hv > 0ULL) {
        atomicAdd(&ws->row_sub_hist[r * HIST_BINS + tid], hv);
    }
}

// Stage 3b: grid = n_rows, block = 256 -> parallel 8-warp uint64 prefix scan to finalize exact tau & nuc_sum!
__global__ void __launch_bounds__(256, 4) mb_subhist_finalize_kernel(
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    int param_mode,
    MbSampleWorkspace* __restrict__ ws,
    int save_slot_base = -1) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int bstar = ws->row_bstar[r];
    if (bstar < 0 || bstar >= HIST_BINS - 1) {
        if (tid == 0 && save_slot_base >= 0) {
            ws->meta[save_slot_base + r] = ws->meta[r];
        }
        return;
    }

    unsigned long long hv = ws->row_sub_hist[r * HIST_BINS + tid];
    unsigned long long val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ unsigned long long s_warp[8];
    __shared__ int s_sstar;
    __shared__ unsigned long long s_cum;
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        s_sstar = HIST_BINS - 1;
        s_cum = 0ULL;
    }
    __syncthreads();
    if (warp == 0) {
        unsigned long long wv = (lane < 8) ? s_warp[lane] : 0ULL;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    unsigned long long base = (warp > 0) ? s_warp[warp - 1] : 0ULL;
    unsigned long long prefix0 = ws->row_prefix_bstar[r];
    unsigned long long incl = prefix0 + base + val;
    unsigned long long excl = incl - hv;
    float top_p = mb_load_param(top_ps, param_mode, r);
    unsigned long long sum_u64 = ws->row_sum[r];
    unsigned long long target = static_cast<unsigned long long>(
        static_cast<double>(top_p) * static_cast<double>(sum_u64));
    if (target == 0ULL) target = 1ULL;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(&s_sstar, tid);
    }
    __syncthreads();
    if (tid == s_sstar) {
        s_cum = incl;
    }
    __syncthreads();
    if (tid == 0) {
        float temp = mb_load_param(temps, param_mode, r);
        float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
        float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
        float d_cut = (s_sstar >= HIST_BINS - 1)
            ? d_hi
            : (d_lo + static_cast<float>(s_sstar + 1) * ((d_hi - d_lo) / static_cast<float>(HIST_BINS)));
        ws->meta[r].tau = ws->meta[r].max_val - d_cut * temp;
        unsigned long long nuc_u64 = (s_cum > 0ULL) ? s_cum : sum_u64;
        ws->meta[r].nuc_sum = static_cast<double>(nuc_u64) * MB_FX_INV_D;
        if (save_slot_base >= 0) {
            ws->meta[save_slot_base + r] = ws->meta[r];
        }
    }
}

// Stage 4a: dim3(n_blks, n_rows) -> zero-FP64 exact uint64 per-block nucleus mass for categorical draw
__global__ void __launch_bounds__(MB_THREADS, 4) mb_sample_sum_kernel(
    const float* __restrict__ logits,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) {
        if (tid == 0) ws->blk_sum[r * MB_MAX_BLKS + bid] = 0ULL;
        return;
    }
    const float* row = logits + static_cast<size_t>(r) * vocab;
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);
    unsigned long long s = 0ULL;
    auto proc_s = [&](float v) {
        if (isfinite(v) && v >= m.tau) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 30.5f) s += static_cast<unsigned long long>(expf(-d) * MB_FX_SCALE_F);
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc_s(v4.x); proc_s(v4.y); proc_s(v4.z); proc_s(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc_s(__ldg(row + i));
        }
    }
    __shared__ unsigned long long s_warp[MB_WARPS];
    unsigned long long bsum = mb_block_sum_u64(s, s_warp);
    if (tid == 0) ws->blk_sum[r * MB_MAX_BLKS + bid] = bsum;
}

// Stage 4b: grid = n_rows, block = 256 -> scan block sums & draw from ONLY the 1 winning block (zero FP64!)
__global__ void __launch_bounds__(MB_THREADS, 4) mb_sample_pick_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ rng_u,
    uint32_t* __restrict__ out_ids,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) {
        if (tid == 0) out_ids[r] = m.argmax_idx;
        return;
    }
    __shared__ int s_win_blk;
    __shared__ unsigned long long s_rem;
    if (tid == 0) {
        unsigned long long tot = 0ULL;
        for (int b = 0; b < n_blks; ++b) tot += ws->blk_sum[r * MB_MAX_BLKS + b];
        if (tot == 0ULL) {
            s_win_blk = -1;
            out_ids[r] = m.argmax_idx;
        } else {
            unsigned long long target = static_cast<unsigned long long>(
                static_cast<double>(fminf(fmaxf(rng_u[r], 0.0f), 0.99999994f))
                * static_cast<double>(tot));
            if (target >= tot) target = tot - 1ULL;
            unsigned long long acc = 0ULL;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                unsigned long long bs = ws->blk_sum[r * MB_MAX_BLKS + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* row = logits + static_cast<size_t>(r) * vocab;
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    unsigned long long th_sum = 0ULL;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float v = __ldg(row + i);
        if (isfinite(v) && v >= m.tau) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 30.5f) th_sum += static_cast<unsigned long long>(expf(-d) * MB_FX_SCALE_F);
        }
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    unsigned long long val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ unsigned long long s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        unsigned long long wv = (lane < MB_WARPS) ? s_warp[lane] : 0ULL;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    unsigned long long base = (warp > 0) ? s_warp[warp - 1] : 0ULL;
    unsigned long long incl = base + val;
    unsigned long long excl = incl - th_sum;
    if (tid == 0) s_out = m.argmax_idx;
    __syncthreads();

    unsigned long long rem = s_rem;
    if (th_sum > 0ULL && excl <= rem && rem < incl) {
        unsigned long long acc = excl;
        uint32_t chosen = m.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float v = __ldg(row + i);
            if (isfinite(v) && v >= m.tau) {
                float d = (m.max_val - v) * m.inv_t;
                unsigned long long w = (d < 30.5f)
                    ? static_cast<unsigned long long>(expf(-d) * MB_FX_SCALE_F)
                    : 0ULL;
                if (w > 0ULL) {
                    acc += w;
                    chosen = static_cast<uint32_t>(i);
                    if (acc > rem) break;
                }
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) out_ids[r] = s_out;
}

// Rejection decision (1 warp, <0.5us) + vectorized zero-FP64 residual/bonus mass sum + 1-block pick!
__global__ void __launch_bounds__(32, 1) mb_reject_decide_scalar_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const uint32_t* __restrict__ draft_ids,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int vocab) {
    if (threadIdx.x != 0) return;
    int n_target = k_drafts + 1;
    int rej_k = k_drafts;
    int invalid = 0;
    for (int k = 0; k < k_drafts; ++k) {
        const DsDistMeta mp = ws->meta[k];
        const DsDistMeta mq = ws->meta[n_target + k];
        if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
            rej_k = k;
            invalid = 1;
            break;
        }
        uint32_t x = draft_ids[k];
        bool ok = false;
        if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
            const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
            float vp = t_row[x];
            float vq = d_row[x];
            double px = (isfinite(vp) && vp >= mp.tau)
                            ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                            : 0.0;
            double qx = (isfinite(vq) && vq >= mq.tau)
                            ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                            : 0.0;
            if (qx > 0.0) {
                double u_acc = static_cast<double>(fminf(fmaxf(params[2 + k], 0.0f), 0.99999994f));
                ok = (px >= qx) || (u_acc * qx <= px);
            }
        }
        if (ok) {
            out_tokens[k] = x;
        } else {
            rej_k = k;
            break;
        }
    }
    ws->rej_k = rej_k;
    ws->rej_invalid = invalid;
}

__global__ void __launch_bounds__(MB_THREADS, 4) mb_reject_tail_sum_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    MbSampleWorkspace* __restrict__ ws,
    int k_drafts,
    int n_blks,
    int vocab) {
    if (ws->rej_invalid) return;
    int bid = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int k = ws->rej_k;
    int n_target = k_drafts + 1;
    const DsDistMeta mp = ws->meta[k];
    const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    unsigned long long s_res = 0ULL;
    unsigned long long s_p = 0ULL;
    if (mp.argmax_idx != 0xFFFFFFFFu && isfinite(mp.max_val) && mp.nuc_sum > 0.0) {
        float inv_p = static_cast<float>(1.0 / mp.nuc_sum);
        if (k < k_drafts) {
            const DsDistMeta mq = ws->meta[n_target + k];
            const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
            bool has_q = (mq.nuc_sum > 0.0 && isfinite(mq.max_val));
            float inv_q = has_q ? static_cast<float>(1.0 / mq.nuc_sum) : 0.0f;
            auto proc_pq = [&](float vp, float vq) {
                float p = (isfinite(vp) && vp >= mp.tau)
                              ? fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f)
                              : 0.0f;
                s_p += static_cast<unsigned long long>(p * MB_FX_SCALE_F);
                if (has_q && p > 0.0f) {
                    float q = (isfinite(vq) && vq >= mq.tau)
                                  ? fminf(expf((vq - mq.max_val) * mp.inv_t) * inv_q, 1.0f)
                                  : 0.0f;
                    if (p > q) {
                        s_res += static_cast<unsigned long long>((p - q) * MB_FX_SCALE_F);
                    }
                }
            };
            if (((start | end) & 3) == 0) {
                const float4* t4 = reinterpret_cast<const float4*>(t_row);
                const float4* d4 = reinterpret_cast<const float4*>(d_row);
                int s4 = start >> 2;
                int e4 = end >> 2;
                for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
                    float4 vp4 = __ldg(t4 + i4);
                    float4 vq4 = has_q ? __ldg(d4 + i4) : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    proc_pq(vp4.x, vq4.x); proc_pq(vp4.y, vq4.y);
                    proc_pq(vp4.z, vq4.z); proc_pq(vp4.w, vq4.w);
                }
            } else {
                for (int i = start + tid; i < end; i += MB_THREADS) {
                    proc_pq(__ldg(t_row + i), has_q ? __ldg(d_row + i) : -INFINITY);
                }
            }
        } else {
            auto proc_p = [&](float vp) {
                if (isfinite(vp) && vp >= mp.tau) {
                    float p = fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f);
                    s_p += static_cast<unsigned long long>(p * MB_FX_SCALE_F);
                }
            };
            if (((start | end) & 3) == 0) {
                const float4* t4 = reinterpret_cast<const float4*>(t_row);
                int s4 = start >> 2;
                int e4 = end >> 2;
                for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
                    float4 vp4 = __ldg(t4 + i4);
                    proc_p(vp4.x); proc_p(vp4.y); proc_p(vp4.z); proc_p(vp4.w);
                }
            } else {
                for (int i = start + tid; i < end; i += MB_THREADS) {
                    proc_p(__ldg(t_row + i));
                }
            }
        }
    }
    __shared__ unsigned long long s_warp[MB_WARPS];
    unsigned long long br = mb_block_sum_u64(s_res, s_warp);
    unsigned long long bp = mb_block_sum_u64(s_p, s_warp);
    if (tid == 0) {
        ws->blk_sum[bid] = br;
        ws->blk_sum[MB_MAX_BLKS + bid] = bp;
    }
}

__global__ void __launch_bounds__(MB_THREADS, 1) mb_reject_tail_pick_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int n_blks,
    int vocab) {
    if (ws->rej_invalid) return;
    int tid = threadIdx.x;
    int k = ws->rej_k;
    int n_target = k_drafts + 1;
    const DsDistMeta mp = ws->meta[k];
    if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
        if (tid == 0) {
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    __shared__ int s_use_res;
    __shared__ int s_win_blk;
    __shared__ unsigned long long s_rem;
    if (tid == 0) {
        unsigned long long tot_res = 0ULL;
        unsigned long long tot_p = 0ULL;
        for (int b = 0; b < n_blks; ++b) {
            tot_res += ws->blk_sum[b];
            tot_p += ws->blk_sum[MB_MAX_BLKS + b];
        }
        int use_res = (k < k_drafts && tot_res > MB_RES_EPS_U64) ? 1 : 0;
        unsigned long long tot = use_res ? tot_res : tot_p;
        int off_b = use_res ? 0 : MB_MAX_BLKS;
        s_use_res = use_res;
        if (tot == 0ULL) {
            s_win_blk = -1;
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
        } else {
            unsigned long long target = static_cast<unsigned long long>(
                static_cast<double>(fminf(fmaxf(params[7], 0.0f), 0.99999994f))
                * static_cast<double>(tot));
            if (target >= tot) target = tot - 1ULL;
            unsigned long long acc = 0ULL;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                unsigned long long bs = ws->blk_sum[off_b + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
    const float* d_row = (k < k_drafts) ? (draft_logits + static_cast<size_t>(k) * vocab) : nullptr;
    const DsDistMeta mq = (k < k_drafts) ? ws->meta[n_target + k] : mp;
    float inv_p = static_cast<float>(1.0 / mp.nuc_sum);
    float inv_q = (s_use_res && mq.nuc_sum > 0.0) ? static_cast<float>(1.0 / mq.nuc_sum) : 0.0f;

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    unsigned long long th_sum = 0ULL;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float vp = __ldg(t_row + i);
        float p = (isfinite(vp) && vp >= mp.tau)
                      ? fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f)
                      : 0.0f;
        float w_f = p;
        if (s_use_res && p > 0.0f) {
            float vq = __ldg(d_row + i);
            float q = (isfinite(vq) && vq >= mq.tau)
                          ? fminf(expf((vq - mq.max_val) * mp.inv_t) * inv_q, 1.0f)
                          : 0.0f;
            w_f = (p > q) ? (p - q) : 0.0f;
        }
        if (w_f > 0.0f) th_sum += static_cast<unsigned long long>(w_f * MB_FX_SCALE_F);
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    unsigned long long val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ unsigned long long s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        unsigned long long wv = (lane < MB_WARPS) ? s_warp[lane] : 0ULL;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    unsigned long long base = (warp > 0) ? s_warp[warp - 1] : 0ULL;
    unsigned long long incl = base + val;
    unsigned long long excl = incl - th_sum;
    if (tid == 0) s_out = mp.argmax_idx;
    __syncthreads();

    unsigned long long rem = s_rem;
    if (th_sum > 0ULL && excl <= rem && rem < incl) {
        unsigned long long acc = excl;
        uint32_t chosen = mp.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float vp = __ldg(t_row + i);
            float p = (isfinite(vp) && vp >= mp.tau)
                          ? fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f)
                          : 0.0f;
            float w_f = p;
            if (s_use_res && p > 0.0f) {
                float vq = __ldg(d_row + i);
                float q = (isfinite(vq) && vq >= mq.tau)
                              ? fminf(expf((vq - mq.max_val) * mp.inv_t) * inv_q, 1.0f)
                              : 0.0f;
                w_f = (p > q) ? (p - q) : 0.0f;
            }
            unsigned long long w = (w_f > 0.0f) ? static_cast<unsigned long long>(w_f * MB_FX_SCALE_F) : 0ULL;
            if (w > 0ULL) {
                acc += w;
                chosen = static_cast<uint32_t>(i);
                if (acc > rem) break;
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) {
        out_tokens[k] = s_out;
        out_count[0] = static_cast<uint32_t>(k + 1);
    }
}

// Batched multi-stream rejection kernels (1 launch across all `nb <= 16` streams!)
__global__ void __launch_bounds__(32, 4) mb_reject_decide_batch_kernel(
    const float* __restrict__ target_logits, // [nb * (k_drafts + 1), vocab]
    const float* __restrict__ draft_logits,  // [nb * k_drafts, vocab]
    const uint32_t* __restrict__ draft_ids,  // [nb * k_drafts]
    const float* __restrict__ params,        // [nb * 8]
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,       // [nb * 6]
    uint32_t* __restrict__ out_count,        // [nb]
    int k_drafts,
    int draft_meta_base,
    int vocab) {
    if (threadIdx.x != 0) return;
    int s = static_cast<int>(blockIdx.x);
    int stride = k_drafts + 1;
    const float* p_row = params + s * 8;
    if (p_row[0] <= 1e-4f) {
        ws->rej_k_arr[s] = k_drafts;
        ws->rej_invalid_arr[s] = 1;
        return;
    }
    const float* t_base = target_logits + static_cast<size_t>(s) * stride * vocab;
    const float* d_base = draft_logits + static_cast<size_t>(s) * k_drafts * vocab;
    const uint32_t* d_ids = draft_ids + s * k_drafts;
    uint32_t* o_toks = out_tokens + s * 6;
    int t_meta_base = s * stride;
    int d_meta_base = draft_meta_base + s * k_drafts;

    int rej_k = k_drafts;
    int invalid = 0;
    for (int k = 0; k < k_drafts; ++k) {
        const DsDistMeta mp = ws->meta[t_meta_base + k];
        const DsDistMeta mq = ws->meta[d_meta_base + k];
        if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
            o_toks[k] = mp.argmax_idx;
            out_count[s] = static_cast<uint32_t>(k + 1);
            rej_k = k;
            invalid = 1;
            break;
        }
        uint32_t x = d_ids[k];
        bool ok = false;
        if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            float vp = t_base[static_cast<size_t>(k) * vocab + x];
            float vq = d_base[static_cast<size_t>(k) * vocab + x];
            double px = (isfinite(vp) && vp >= mp.tau)
                            ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                            : 0.0;
            double qx = (isfinite(vq) && vq >= mq.tau)
                            ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                            : 0.0;
            if (qx > 0.0) {
                double u_acc = static_cast<double>(fminf(fmaxf(p_row[2 + k], 0.0f), 0.99999994f));
                ok = (px >= qx) || (u_acc * qx <= px);
            }
        }
        if (ok) {
            o_toks[k] = x;
        } else {
            rej_k = k;
            break;
        }
    }
    ws->rej_k_arr[s] = rej_k;
    ws->rej_invalid_arr[s] = invalid;
}

__global__ void __launch_bounds__(MB_THREADS, 4) mb_reject_tail_sum_batch_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    MbSampleWorkspace* __restrict__ ws,
    int k_drafts,
    int draft_meta_base,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int s = static_cast<int>(blockIdx.y);
    if (ws->rej_invalid_arr[s]) return;
    int tid = threadIdx.x;
    int stride = k_drafts + 1;
    int k = ws->rej_k_arr[s];
    const DsDistMeta mp = ws->meta[s * stride + k];
    const float* t_row = target_logits + static_cast<size_t>(s * stride + k) * vocab;
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    unsigned long long s_res = 0ULL;
    unsigned long long s_p = 0ULL;
    if (mp.argmax_idx != 0xFFFFFFFFu && isfinite(mp.max_val) && mp.nuc_sum > 0.0) {
        float inv_p = static_cast<float>(1.0 / mp.nuc_sum);
        if (k < k_drafts) {
            const DsDistMeta mq = ws->meta[draft_meta_base + s * k_drafts + k];
            const float* d_row = draft_logits + static_cast<size_t>(s * k_drafts + k) * vocab;
            bool has_q = (mq.nuc_sum > 0.0 && isfinite(mq.max_val));
            float inv_q = has_q ? static_cast<float>(1.0 / mq.nuc_sum) : 0.0f;
            auto proc_pq = [&](float vp, float vq) {
                float p = (isfinite(vp) && vp >= mp.tau)
                              ? fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f)
                              : 0.0f;
                s_p += static_cast<unsigned long long>(p * MB_FX_SCALE_F);
                if (has_q && p > 0.0f) {
                    float q = (isfinite(vq) && vq >= mq.tau)
                                  ? fminf(expf((vq - mq.max_val) * mp.inv_t) * inv_q, 1.0f)
                                  : 0.0f;
                    if (p > q) {
                        s_res += static_cast<unsigned long long>((p - q) * MB_FX_SCALE_F);
                    }
                }
            };
            if (((start | end) & 3) == 0) {
                const float4* t4 = reinterpret_cast<const float4*>(t_row);
                const float4* d4 = reinterpret_cast<const float4*>(d_row);
                int s4 = start >> 2;
                int e4 = end >> 2;
                for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
                    float4 vp4 = __ldg(t4 + i4);
                    float4 vq4 = has_q ? __ldg(d4 + i4) : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    proc_pq(vp4.x, vq4.x); proc_pq(vp4.y, vq4.y);
                    proc_pq(vp4.z, vq4.z); proc_pq(vp4.w, vq4.w);
                }
            } else {
                for (int i = start + tid; i < end; i += MB_THREADS) {
                    proc_pq(__ldg(t_row + i), has_q ? __ldg(d_row + i) : -INFINITY);
                }
            }
        } else {
            auto proc_p = [&](float vp) {
                if (isfinite(vp) && vp >= mp.tau) {
                    float p = fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f);
                    s_p += static_cast<unsigned long long>(p * MB_FX_SCALE_F);
                }
            };
            if (((start | end) & 3) == 0) {
                const float4* t4 = reinterpret_cast<const float4*>(t_row);
                int s4 = start >> 2;
                int e4 = end >> 2;
                for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
                    float4 vp4 = __ldg(t4 + i4);
                    proc_p(vp4.x); proc_p(vp4.y); proc_p(vp4.z); proc_p(vp4.w);
                }
            } else {
                for (int i = start + tid; i < end; i += MB_THREADS) {
                    proc_p(__ldg(t_row + i));
                }
            }
        }
    }
    __shared__ unsigned long long s_warp[MB_WARPS];
    unsigned long long br = mb_block_sum_u64(s_res, s_warp);
    unsigned long long bp = mb_block_sum_u64(s_p, s_warp);
    if (tid == 0) {
        ws->blk_sum[(2 * s) * MB_MAX_BLKS + bid] = br;
        ws->blk_sum[(2 * s + 1) * MB_MAX_BLKS + bid] = bp;
    }
}

__global__ void __launch_bounds__(MB_THREADS, 4) mb_reject_tail_pick_batch_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int draft_meta_base,
    int n_blks,
    int vocab) {
    int s = static_cast<int>(blockIdx.x);
    if (ws->rej_invalid_arr[s]) return;
    int tid = threadIdx.x;
    int stride = k_drafts + 1;
    int k = ws->rej_k_arr[s];
    const DsDistMeta mp = ws->meta[s * stride + k];
    uint32_t* o_toks = out_tokens + s * 6;
    if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
        if (tid == 0) {
            o_toks[k] = mp.argmax_idx;
            out_count[s] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    const int res_base = (2 * s) * MB_MAX_BLKS;
    const int p_base = (2 * s + 1) * MB_MAX_BLKS;
    __shared__ int s_use_res;
    __shared__ int s_win_blk;
    __shared__ unsigned long long s_rem;
    if (tid == 0) {
        unsigned long long tot_res = 0ULL;
        unsigned long long tot_p = 0ULL;
        for (int b = 0; b < n_blks; ++b) {
            tot_res += ws->blk_sum[res_base + b];
            tot_p += ws->blk_sum[p_base + b];
        }
        int use_res = (k < k_drafts && tot_res > MB_RES_EPS_U64) ? 1 : 0;
        unsigned long long tot = use_res ? tot_res : tot_p;
        int off_b = use_res ? res_base : p_base;
        s_use_res = use_res;
        if (tot == 0ULL) {
            s_win_blk = -1;
            o_toks[k] = mp.argmax_idx;
            out_count[s] = static_cast<uint32_t>(k + 1);
        } else {
            unsigned long long target = static_cast<unsigned long long>(
                static_cast<double>(fminf(fmaxf(params[s * 8 + 7], 0.0f), 0.99999994f))
                * static_cast<double>(tot));
            if (target >= tot) target = tot - 1ULL;
            unsigned long long acc = 0ULL;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                unsigned long long bs = ws->blk_sum[off_b + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* t_row = target_logits + static_cast<size_t>(s * stride + k) * vocab;
    const float* d_row = (k < k_drafts)
        ? (draft_logits + static_cast<size_t>(s * k_drafts + k) * vocab)
        : nullptr;
    const DsDistMeta mq = (k < k_drafts) ? ws->meta[draft_meta_base + s * k_drafts + k] : mp;
    float inv_p = static_cast<float>(1.0 / mp.nuc_sum);
    float inv_q = (s_use_res && mq.nuc_sum > 0.0) ? static_cast<float>(1.0 / mq.nuc_sum) : 0.0f;

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    unsigned long long th_sum = 0ULL;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float vp = __ldg(t_row + i);
        float p = (isfinite(vp) && vp >= mp.tau)
                      ? fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f)
                      : 0.0f;
        float w_f = p;
        if (s_use_res && p > 0.0f) {
            float vq = __ldg(d_row + i);
            float q = (isfinite(vq) && vq >= mq.tau)
                          ? fminf(expf((vq - mq.max_val) * mp.inv_t) * inv_q, 1.0f)
                          : 0.0f;
            w_f = (p > q) ? (p - q) : 0.0f;
        }
        if (w_f > 0.0f) th_sum += static_cast<unsigned long long>(w_f * MB_FX_SCALE_F);
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    unsigned long long val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ unsigned long long s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        unsigned long long wv = (lane < MB_WARPS) ? s_warp[lane] : 0ULL;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            unsigned long long prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    unsigned long long base = (warp > 0) ? s_warp[warp - 1] : 0ULL;
    unsigned long long incl = base + val;
    unsigned long long excl = incl - th_sum;
    if (tid == 0) s_out = mp.argmax_idx;
    __syncthreads();

    unsigned long long rem = s_rem;
    if (th_sum > 0ULL && excl <= rem && rem < incl) {
        unsigned long long acc = excl;
        uint32_t chosen = mp.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float vp = __ldg(t_row + i);
            float p = (isfinite(vp) && vp >= mp.tau)
                          ? fminf(expf((vp - mp.max_val) * mp.inv_t) * inv_p, 1.0f)
                          : 0.0f;
            float w_f = p;
            if (s_use_res && p > 0.0f) {
                float vq = __ldg(d_row + i);
                float q = (isfinite(vq) && vq >= mq.tau)
                              ? fminf(expf((vq - mq.max_val) * mp.inv_t) * inv_q, 1.0f)
                              : 0.0f;
                w_f = (p > q) ? (p - q) : 0.0f;
            }
            unsigned long long w = (w_f > 0.0f) ? static_cast<unsigned long long>(w_f * MB_FX_SCALE_F) : 0ULL;
            if (w > 0ULL) {
                acc += w;
                chosen = static_cast<uint32_t>(i);
                if (acc > rem) break;
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) {
        o_toks[k] = s_out;
        out_count[s] = static_cast<uint32_t>(k + 1);
    }
}

__global__ void mb_stash_meta_transpose_kernel(
    MbSampleWorkspace* __restrict__ ws,
    int dst_base,
    int src_base,
    int nb,
    int ks) {
    int idx = threadIdx.x;
    int total = nb * ks;
    DsDistMeta v{};
    int dst_idx = 0;
    if (idx < total) {
        int s = idx / ks;
        int j = idx - s * ks;
        dst_idx = dst_base + s * ks + j;
        v = ws->meta[src_base + j * nb + s];
    }
    __syncthreads();
    if (idx < total) {
        ws->meta[dst_idx] = v;
    }
}

} // namespace

extern "C" int ds_compact_rows_bf16(
    const uint16_t* src,
    uint16_t* dst,
    int nb,
    int src_stride_rows,
    int keep_rows,
    int row_elems,
    ds_stream_t stream) {
    if (nb <= 0 || keep_rows <= 0 || row_elems <= 0 || (row_elems & 7) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int total_rows = nb * keep_rows;
    compact_rows_bf16_kernel<<<total_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, dst, nb, src_stride_rows, keep_rows, row_elems >> 3);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_markov_add_sample_batch_save_meta_f32(
    float* logits_step,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_toks,
    int nb,
    int vocab,
    int rank,
    int save_meta_base,
    ds_stream_t stream) {
    if (nb <= 0 || nb > 16 || vocab <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (save_meta_base >= 0 && (save_meta_base < nb || save_meta_base > MB_MAX_ROWS - nb)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256 && vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        float* am_val = nullptr;
        uint32_t* am_idx = nullptr;
        uint32_t* am_done = nullptr;
        cudaError_t am_err = ensure_dspark_am(st, &am_val, &am_idx, &am_done);
        if (am_err != cudaSuccess) return static_cast<int>(am_err);
        if (nb <= 8) {
            dspark_markov_add_max_zero_batch_kernel<8><<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
                logits_step, m_embed, m_head, prev_toks, temps,
                am_val, am_idx, am_done, ws, nb, vocab);
        } else {
            dspark_markov_add_max_zero_batch_kernel<16><<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
                logits_step, m_embed, m_head, prev_toks, temps,
                am_val, am_idx, am_done, ws, nb, vocab);
        }
        int n_blks = min(MB_MAX_BLKS, max(16, 188 / nb));
        dim3 g(n_blks, nb);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_step, nullptr, nb, top_ps, 0, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<nb, 256, 0, st>>>(temps, top_ps, 0, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_step, nullptr, nb, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<nb, 256, 0, st>>>(temps, top_ps, 0, ws, save_meta_base);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits_step, ws, n_blks, vocab);
        mb_sample_pick_kernel<<<nb, MB_THREADS, 0, st>>>(logits_step, rng_u, out_toks, ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    for (int s = 0; s < nb; ++s) {
        int rc = ds_dspark_markov_add_sample_save_meta_f32(
            logits_step + static_cast<size_t>(s) * vocab,
            m_embed, m_head, prev_toks + s, temps + s, top_ps + s, rng_u + s, out_toks + s,
            vocab, rank, (save_meta_base >= 0) ? (save_meta_base + s) : -1, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" int ds_dspark_markov_add_local_f32(
    float* logits_step,
    const uint16_t* m_embed,
    const uint16_t* m_head_shard,
    const uint32_t* prev_toks,
    int nb,
    int local_vocab,
    int full_vocab,
    int rank,
    ds_stream_t stream) {
    if (nb <= 0 || nb > 16 || local_vocab <= 0 || full_vocab <= 0 || rank <= 0 || rank > 256
        || logits_step == nullptr || m_embed == nullptr || m_head_shard == nullptr
        || prev_toks == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256) {
        int blocks = min(DSPARK_AM_BLOCKS, max(1, (local_vocab + 7) / 8));
        if (nb == 1) {
            dspark_markov_add_local_kernel<1><<<blocks, 256, 0, st>>>(
                logits_step, m_embed, m_head_shard, prev_toks, 1, local_vocab, full_vocab);
        } else if (nb <= 8) {
            dspark_markov_add_local_kernel<8><<<blocks, 256, 0, st>>>(
                logits_step, m_embed, m_head_shard, prev_toks, nb, local_vocab, full_vocab);
        } else {
            dspark_markov_add_local_kernel<16><<<blocks, 256, 0, st>>>(
                logits_step, m_embed, m_head_shard, prev_toks, nb, local_vocab, full_vocab);
        }
        return static_cast<int>(cudaGetLastError());
    }
    int blocks = min(DSPARK_AM_BLOCKS, max(1, (local_vocab + 255) / 256));
    dspark_markov_add_local_generic_kernel<<<blocks, 256, 0, st>>>(
        logits_step, m_embed, m_head_shard, prev_toks, nb, local_vocab, full_vocab, rank);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_sample_top_p_save_meta_f32(
    const float* logits,
    const uint32_t* prev_toks,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_ids,
    int nb,
    int vocab,
    int save_meta_base,
    ds_stream_t stream) {
    if (nb <= 0 || nb > 16 || vocab <= 0
        || logits == nullptr || temps == nullptr || top_ps == nullptr
        || rng_u == nullptr || out_ids == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (save_meta_base >= 0 && (save_meta_base < nb || save_meta_base > MB_MAX_ROWS - nb)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab < 4096) {
        if (save_meta_base >= 0 || prev_toks != nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return ds_sample_top_p_f32(logits, temps, top_ps, rng_u, out_ids, nb, vocab, stream);
    }
    MbSampleWorkspace* ws = nullptr;
    cudaError_t ws_err = ensure_mb_ws(st, &ws);
    if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
    // Exact same n_blks as ds_dspark_markov_add_sample[_batch]_save_meta_f32
    // (188 for nb == 1; min(MB_MAX_BLKS, max(16, 188 / nb)) for nb >= 1) -> 100% bit-exact draw!
    int n_blks = min(MB_MAX_BLKS, max(16, 188 / nb));
    dim3 g(n_blks, nb);
    mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, nb, ws, n_blks, vocab);
    mb_max_reduce_zero_kernel<<<nb, 256, 0, st>>>(temps, 0, ws, n_blks, prev_toks, vocab);
    mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, nb, top_ps, 0, ws, n_blks, vocab);
    mb_hist_find_bstar_kernel<<<nb, 256, 0, st>>>(temps, top_ps, 0, ws);
    mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, nb, ws, n_blks, vocab);
    mb_subhist_finalize_kernel<<<nb, 256, 0, st>>>(temps, top_ps, 0, ws, save_meta_base);
    mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits, ws, n_blks, vocab);
    mb_sample_pick_kernel<<<nb, MB_THREADS, 0, st>>>(logits, rng_u, out_ids, ws, n_blks, vocab);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_stash_draft_meta_transpose(
    int dst_base,
    int src_base,
    int nb,
    int ks,
    ds_stream_t stream) {
    if (nb <= 0 || nb > 64 || ks <= 0 || ks > 64) return 1;
    int count = nb * ks;
    if (dst_base < 0 || src_base < 0 || count <= 0 || count > 64
        || dst_base > MB_MAX_ROWS - count || src_base > MB_MAX_ROWS - count) {
        return 1;
    }
    auto st = static_cast<cudaStream_t>(stream);
    MbSampleWorkspace* ws = nullptr;
    cudaError_t ws_err = ensure_mb_ws(st, &ws);
    if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
    int threads = (count <= 32) ? 32 : 64;
    mb_stash_meta_transpose_kernel<<<1, threads, 0, st>>>(
        ws, dst_base, src_base, nb, ks);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_reject_sample_batch_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int nb,
    int k_drafts,
    int draft_meta_base,
    int vocab,
    ds_stream_t stream) {
    if (nb <= 0 || nb > 16 || k_drafts < 1 || k_drafts > 5) return 1;
    int stride = k_drafts + 1;
    int total_rows = nb * stride;
    if (total_rows > 64 || draft_meta_base < total_rows || draft_meta_base > MB_MAX_ROWS - nb * k_drafts) {
        return 1;
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        int n_blks = min(MB_MAX_BLKS, max(8, 188 / total_rows));
        dim3 g(n_blks, total_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, total_rows, ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<total_rows, 256, 0, st>>>(params, stride, ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, total_rows, params + 1, stride, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<total_rows, 256, 0, st>>>(params, params + 1, stride, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, total_rows, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<total_rows, 256, 0, st>>>(params, params + 1, stride, ws, -1);
        mb_reject_decide_batch_kernel<<<nb, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, ws, out_tokens, out_count,
            k_drafts, draft_meta_base, vocab);
        int tail_blks = min(MB_MAX_BLKS, max(16, 188 / nb));
        dim3 tg(tail_blks, nb);
        mb_reject_tail_sum_batch_kernel<<<tg, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, ws, k_drafts, draft_meta_base, tail_blks, vocab);
        mb_reject_tail_pick_batch_kernel<<<nb, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, ws, out_tokens, out_count,
            k_drafts, draft_meta_base, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    for (int s = 0; s < nb; ++s) {
        int rc = ds_dspark_reject_sample_k_reuse_f32(
            target_logits + static_cast<size_t>(s) * stride * vocab,
            draft_logits + static_cast<size_t>(s) * k_drafts * vocab,
            draft_ids + s * k_drafts,
            params + s * 8,
            out_tokens + s * 6,
            out_count + s,
            k_drafts,
            draft_meta_base + s * k_drafts,
            vocab,
            stream);
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" int ds_sample_top_p_f32(
    const float* logits,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_ids,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (m <= MB_MAX_ROWS && vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        int n_blks = (m == 1) ? 64 : (m <= 4 ? 32 : 16);
        dim3 g(n_blks, m);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<m, 256, 0, st>>>(temps, 0, ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, top_ps, 0, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<m, 256, 0, st>>>(temps, top_ps, 0, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<m, 256, 0, st>>>(temps, top_ps, 0, ws);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits, ws, n_blks, vocab);
        mb_sample_pick_kernel<<<m, MB_THREADS, 0, st>>>(logits, rng_u, out_ids, ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    sample_top_p_f32_kernel<<<m, SAMPLE_THREADS, 0, st>>>(
        logits, temps, top_ps, rng_u, out_ids, vocab);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_markov_add_sample_save_meta_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    const float* temp_ptr,
    const float* top_p_ptr,
    const float* rng_u_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    int save_meta_slot,
    ds_stream_t stream) {
    if (save_meta_slot >= 0 && (save_meta_slot < 1 || save_meta_slot >= MB_MAX_ROWS)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256 && vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        float* am_val = nullptr;
        uint32_t* am_idx = nullptr;
        uint32_t* am_done = nullptr;
        cudaError_t am_err = ensure_dspark_am(st, &am_val, &am_idx, &am_done);
        if (am_err != cudaSuccess) return static_cast<int>(am_err);
        dspark_markov_add_max_zero_kernel<<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
            logits_row, m_embed, m_head, prev_tok_ptr, temp_ptr,
            am_val, am_idx, am_done, ws, vocab);
        int n_blks = 188;
        dim3 g(n_blks, 1);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, nullptr, 1, top_p_ptr, 0, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<1, 256, 0, st>>>(temp_ptr, top_p_ptr, 0, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, nullptr, 1, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<1, 256, 0, st>>>(temp_ptr, top_p_ptr, 0, ws, save_meta_slot);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, ws, n_blks, vocab);
        mb_sample_pick_kernel<<<1, MB_THREADS, 0, st>>>(logits_row, rng_u_ptr, out_tok_ptr, ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    dspark_markov_add_inplace_kernel<<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
        logits_row, m_embed, m_head, prev_tok_ptr, vocab, rank);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return ds_sample_top_p_f32(
        logits_row, temp_ptr, top_p_ptr, rng_u_ptr, out_tok_ptr, 1, vocab, stream);
}

extern "C" int ds_dspark_markov_add_sample_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    const float* temp_ptr,
    const float* top_p_ptr,
    const float* rng_u_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    return ds_dspark_markov_add_sample_save_meta_f32(
        logits_row, m_embed, m_head, prev_tok_ptr, temp_ptr, top_p_ptr, rng_u_ptr, out_tok_ptr,
        vocab, rank, -1, stream);
}

extern "C" int ds_dspark_reject_sample_k_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int vocab,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 5) return 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        int n_rows = 2 * k_drafts + 1;
        int n_blks = min(MB_MAX_BLKS, max(16, 188 / n_rows));
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, params + 1, 1, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, ws);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, ws, out_tokens, out_count, k_drafts, vocab);
        int tail_blks = 188;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, ws, k_drafts, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, ws, out_tokens, out_count, k_drafts, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    DsDistMeta* reject_meta = get_dspark_reject_meta();
    dspark_reject_prep_f32_kernel<<<2 * k_drafts + 1, SAMPLE_THREADS, 0, st>>>(
        target_logits, draft_logits, params, reject_meta, k_drafts, vocab);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    dspark_reject_decide_f32_kernel<<<1, SAMPLE_THREADS, 0, st>>>(
        target_logits, draft_logits, draft_ids, params, reject_meta,
        out_tokens, out_count, k_drafts, vocab);
    return static_cast<int>(cudaGetLastError());
}

// Copy saved batch draft DsDistMeta[draft_meta_base .. +k_drafts] into ws->meta[k_drafts+1 .. +k_drafts]
__global__ void mb_copy_draft_meta_kernel(
    MbSampleWorkspace* __restrict__ ws,
    int dst_base,
    int src_base,
    int k_drafts) {
    int i = threadIdx.x;
    DsDistMeta v{};
    if (i < k_drafts) {
        v = ws->meta[src_base + i];
    }
    __syncthreads();
    if (i < k_drafts) {
        ws->meta[dst_base + i] = v;
    }
}

extern "C" int ds_dspark_stash_draft_meta_from(
    int dst_base,
    int src_base,
    int count,
    ds_stream_t stream) {
    if (dst_base < 0 || src_base < 0 || count <= 0 || count > 64
        || dst_base > MB_MAX_ROWS - count || src_base > MB_MAX_ROWS - count) {
        return 1;
    }
    auto st = static_cast<cudaStream_t>(stream);
    MbSampleWorkspace* ws = nullptr;
    cudaError_t ws_err = ensure_mb_ws(st, &ws);
    if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
    int threads = (count <= 32) ? 32 : 64;
    mb_copy_draft_meta_kernel<<<1, threads, 0, st>>>(ws, dst_base, src_base, count);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_stash_draft_meta(
    int dst_base,
    int k_drafts,
    ds_stream_t stream) {
    return ds_dspark_stash_draft_meta_from(dst_base, 6, k_drafts, stream);
}

extern "C" int ds_dspark_reject_sample_k_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int draft_meta_base,
    int vocab,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 5 || draft_meta_base < k_drafts + 1 || draft_meta_base > MB_MAX_ROWS - k_drafts) return 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        int n_rows = k_drafts + 1;
        int n_blks = min(MB_MAX_BLKS, max(16, 188 / n_rows));
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, params + 1, 1, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, ws, -1);
        mb_copy_draft_meta_kernel<<<1, 32, 0, st>>>(ws, n_rows, draft_meta_base, k_drafts);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, ws, out_tokens, out_count, k_drafts, vocab);
        int tail_blks = 188;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, ws, k_drafts, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, ws, out_tokens, out_count, k_drafts, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, k_drafts, vocab, stream);
}

// Apply per-token bitmask to logits [m, vocab]: sets logits[row, v] = -INFINITY where bit v is 0.
// `mask_bits` has layout [m, (vocab + 31) / 32] (u32 bitset in Grace UVA / HBM).
__global__ void apply_logit_mask_f32_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ mask_bits,
    int vocab,
    int mask_words) {
    int row = static_cast<int>(blockIdx.y);
    int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= vocab) return;
    uint32_t word = mask_bits[static_cast<size_t>(row) * mask_words + (v >> 5)];
    if (((word >> (v & 31)) & 1u) == 0u) {
        logits[static_cast<size_t>(row) * vocab + v] = -INFINITY;
    }
}

extern "C" int ds_apply_logit_mask_f32(
    float* logits,
    const uint32_t* mask_bits,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0) return 0;
    int mask_words = (vocab + 31) >> 5;
    dim3 grid((vocab + 255) / 256, m);
    apply_logit_mask_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, mask_bits, vocab, mask_words);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_reject_sample_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int vocab,
    ds_stream_t stream) {
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, 5, vocab, stream);
}

// B=1 fast path: reuses the 5 exact draft DsDistMeta entries already saved in g_mb_ws->meta[6..11]
// by ds_dspark_markov_add_sample_save_meta_f32, computing only the 6 target rows in 1 single 156-CTA wave!
extern "C" int ds_dspark_reject_sample_b6_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int vocab,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        MbSampleWorkspace* ws = nullptr;
        cudaError_t ws_err = ensure_mb_ws(st, &ws);
        if (ws_err != cudaSuccess) return static_cast<int>(ws_err);
        int n_rows = 6;
        int n_blks = 31; // 6 * 31 = 186 CTAs = 1 full wave on 188 SM120 SMs!
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, 6, ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, 6, params + 1, 1, ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, 6, ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, ws, -1);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, ws, out_tokens, out_count, 5, vocab);
        int tail_blks = 188;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, ws, 5, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, ws, out_tokens, out_count, 5, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, 5, vocab, stream);
}
