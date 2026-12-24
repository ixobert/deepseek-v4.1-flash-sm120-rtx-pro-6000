//! Native CUDA 13.2 SM103 (`sm_103a`) runtime, GB300 ATS device guard,
//! NVLink-C2C UVA pinned arena (`std::alloc::Allocator`), and DeepSeek-V4.1 kernel wrappers.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use anyhow::{Result, bail};
use ds_arena::BumpArena;

/// Raw CUDA/SM103 FFI surfase used by the safe wrappers below.
///
/// Every pointer here is a device (HBM or ATS-coherent Grace UVA) address handed to a kernel in
/// `csrc/`; the types carry no lifetimes, so keeping an allocation alive is the job of the safe
/// wrappers (`DeviceBuf`, `UvaPinnedBuf`, `UvaAtsBuf`) and never of this module.
pub mod ffi {
    use std::ffi::c_void;

    /// Opaque CUDA stream handle (`ds_stream_t`).
    pub type DsStream = *mut c_void;
    /// Opaque CUDA event handle (`ds_event_t`), used for cross-stream fences and stage handoffs.
    pub type DsEvent = *mut c_void;
    /// Opaque captured-graph exec handle (`ds_graph_exec_t`) replayed once per step.
    pub type DsGraphExec = *mut c_void;

    /// Device-side MXFP4 descriptors of one routed expert (W1/W3/W2 planes plus their block scales).
    ///
    /// The struct is the exact `DsMxfp4ExpertPtrs` layout the kernels read, which is why the
    /// residency patcher can flips a single `is_hbm` word and move an expert between HBM and Grace.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMxfp4ExpertPtrs {
        /// Stacked W1 (up) plane, MXFP4 E2M1, `[inter_dim, hidden_dim / 2]` bytes.
        pub w1: *const u8,
        /// E8M0 block-32 scales of the W1 plane.
        pub w1_scale: *const u8,
        /// W2 (down) plane, MXFP4 E2M1, `[hidden_dim, inter_dim / 2]` bytes.
        pub w2: *const u8,
        /// E8M0 block-32 scales of the W2 plane.
        pub w2_scale: *const u8,
        /// Stacked W3 (gate) plane, MXFP4 E2M1, `[inter_dim, hidden_dim / 2]` bytes.
        pub w3: *const u8,
        /// E8M0 block-32 scales of the W3 plane.
        pub w3_scale: *const u8,
        /// Non-zero while the expert sits in HBM, zero while it sits in Grace UVA.
        pub is_hbm: i32,
    }

    // SAFETY: a plain `#[repr(C)]` value holding only device addresses and one residency flag; the
    // buffers it points at are owned by the expert registry, which outlives every copy of this
    // descriptor, and the residency patcher rewrites one descriptor per expert at a time.
    unsafe impl Send for DsMxfp4ExpertPtrs {}
    // SAFETY: shared reference only exposes the read-only pointer words; patching mutates the
    // device-side copy through the kernel, never through `&self`.
    unsafe impl Sync for DsMxfp4ExpertPtrs {}

    /// One pointer-table patching command: `dst` must hold `val` after the patch kernel ran.
    ///
    /// Patching instead of copying is what allows an expert to trade HBM and Grace residency
    /// between two steps of the same request.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsExpertPtrPatch {
        /// Device address of the `DsMxfp4ExpertPtrs` slot to overwrite.
        pub dst: *mut DsMxfp4ExpertPtrs,
        /// Descriptor the slot must hold once the patch kernel completed.
        pub val: DsMxfp4ExpertPtrs,
    }

    // SAFETY: `dst` targets the expert pointer table living in HBM for the whole model lifetime, and
    // the patch list is built by the engine step that owns it, so no second writer exists.
    unsafe impl Send for DsExpertPtrPatch {}
    // SAFETY: the patch kernel writes `dst` on the GPU under the step's stream ordering; host-side
    // sharing only ever reads the descriptor words.
    unsafe impl Sync for DsExpertPtrPatch {}

    /// One HBM-residency mask patch: the 6-word group covering all 384 routed experts of a layer.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMaskPatch {
        /// Device address of the 6-word mask group to overwrite.
        pub dst: *mut u64,
        /// Mask words that replace the group, one bit per expert of the layer.
        pub bits: [u64; 6],
    }

    // SAFETY: the mask group is a long-lived HBM buffer owned by the layer it describes, and the
    // patch list is consumed by exactly one kernel launch built from the same step.
    unsafe impl Send for DsMaskPatch {}
    // SAFETY: writes reach the mask only through the patch kernel under stream ordering; `&self`
    // access reads the mask words without mutating them.
    unsafe impl Sync for DsMaskPatch {}

    /// Host-side NVFP4 descriptor of one routed expert, read by the cuBLASLt `MoE` forward.
    ///
    /// cuBLASLt takes the descriptor array through a host pointer, so these values must stay pinned
    /// for as long as the group GEMM runs.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsNvfp4ExpertPtrs {
        /// Stacked `[2 * inter_dim, hidden_dim / 2]` FP4 W1+W3 plane.
        pub w13: *const u8,
        /// Blackwell 128x4-swizzled UE4M3 scales of the W13 plane.
        pub w13_scale_ue4m3: *const u8,
        /// `[hidden_dim, inter_dim / 2]` FP4 W2 (down) plane.
        pub w2: *const u8,
        /// 128x4-swizzled UE4M3 scales of the W2 plane.
        pub w2_scale_ue4m3: *const u8,
        /// Non-zero while the expert sits in HBM, zero while it sits in Grace UVA.
        pub is_hbm: i32,
    }

    // SAFETY: the descriptors are built into the step arena from the expert registry, which owns
    // every plane they point at for the model lifetime; only the owning step mutates the array.
    unsafe impl Send for DsNvfp4ExpertPtrs {}
    // SAFETY: cuBLASLt reads the descriptor array while the step stream orders it after the build,
    // and shared references never write the descriptor words.
    unsafe impl Sync for DsNvfp4ExpertPtrs {}

    unsafe extern "C" {
        /// Patches the device expert-pointer table and HBM mask bits, so hot and cold experts can trade residency between steps without copying weights.
        pub fn ds_patch_expert_tables(
            ptr_patches: *const DsExpertPtrPatch,
            n_ptr: i32,
            mask_patches: *const DsMaskPatch,
            n_mask: i32,
            stream: DsStream,
        ) -> i32;
        /// Claims the fixed GB300 ATS device, reports its free/total HBM, and must be the first CUDA call of the process.
        pub fn ds_cuda_init_gb300(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Reads the live free/total HBM of the already-claimed device.
        pub fn ds_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        /// Allocates `bytes` of HBM, returning a device pointer in `ptr`.
        pub fn ds_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases an HBM allocation obtained from `ds_cuda_malloc`.
        pub fn ds_cuda_free(ptr: *mut c_void) -> i32;
        /// Allocates zero-copy mapped pinned host memory addressable by SM120 kernels over PCIe UVA.
        pub fn ds_cuda_malloc_uva_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases a mapped pinned host allocation obtained from `ds_cuda_malloc_uva_pinned`.
        pub fn ds_cuda_free_uva_pinned(ptr: *mut c_void) -> i32;
        /// Allocates demand-paged CUDA Unified Memory (`cudaMallocManaged`) for SM120.
        pub fn ds_cuda_malloc_managed(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases a managed allocation obtained from `ds_cuda_malloc_managed`.
        pub fn ds_cuda_free_managed(ptr: *mut c_void) -> i32;
        /// Advises CUDA UVM that a sub-range prefers host RAM residency (`cudaMemLocationTypeHost`).
        pub fn ds_cuda_advise_cpu_preferred(ptr: *const c_void, bytes: usize) -> i32;
        /// Asynchronously discards backing pages for a batch of managed-memory sub-ranges in stream order.
        pub fn ds_cuda_discard_managed_batch(
            ptrs: *mut *mut c_void,
            sizes: *mut usize,
            count: usize,
            stream: DsStream,
        ) -> i32;
        /// Selects the active CUDA device ordinal for the calling thread.
        pub fn ds_cuda_set_device(device_id: i32) -> i32;
        /// Reports the count of visible CUDA devices.
        pub fn ds_cuda_get_device_count(out_count: *mut i32) -> i32;
        /// Enables all-to-all PCIe P2P peer access and allocates symmetric staging slabs on `device_ids[0..world_size]`.
        pub fn ds_p2p_init(device_ids: *const i32, world_size: i32) -> i32;
        /// Direct PCIe P2P BF16 AllReduce (one-shot for decode, two-shot for prefill) with optional fused residual add.
        pub fn ds_p2p_allreduce_bf16(
            rank: i32,
            in_bf16: *const u16,
            add_residual_bf16: *const u16,
            out_bf16: *mut u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Direct PCIe P2P FP32 AllReduce (deterministic rank-ordered sum).
        pub fn ds_p2p_allreduce_f32(
            rank: i32,
            in_f32: *const f32,
            out_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused zero-atomic EP / TP-sharded `MoE` partials + shared BF16 + `PCIe` P2P BF16 `AllReduce`.
        pub fn ds_p2p_allreduce_bf16_moe_partials(
            rank: i32,
            shared_bf16: *const u16,
            moe_partials_f32: *const f32,
            moe_indices: *const i32,
            out_bf16: *mut u16,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            all_slots: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused zero-atomic EP / TP-sharded `MoE` partials -> `PCIe` P2P FP32 Two-Shot `AllReduce`.
        pub fn ds_p2p_allreduce_f32_moe_partials(
            rank: i32,
            moe_partials_f32: *const f32,
            moe_indices: *const i32,
            out_f32: *mut f32,
            m: i32,
            hidden_dim: i32,
            topk: i32,
            all_slots: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused 4-GPU `PCIe` P2P BF16 `AllReduce` + `hc_post_pre_rmsnorm_5120` (zero `sub_out` round-trip).
        pub fn ds_p2p_allreduce_bf16_hc_post_pre_rmsnorm_5120(
            rank: i32,
            in_bf16: *const u16,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused 4-GPU zero-atomic EP / TP-sharded `MoE` partials + shared BF16 P2P `AllReduce` + `hc_post_pre_rmsnorm_5120`.
        pub fn ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
            rank: i32,
            shared_bf16: *const u16,
            moe_partials_f32: *const f32,
            moe_indices: *const i32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            topk: i32,
            all_slots: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Queues a host-to-device copy on `stream` (asynchronous when the source is not cached-pinned).
        pub fn ds_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a deviced-to-host copy on `stream`; the host side must be synced or pinned before it is read.
        pub fn ds_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a deviced-to-device copy on `stream`.
        pub fn ds_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a copy on the default stream, bypassing any capture-visible ordering of the given stream.
        pub fn ds_cuda_memcpy_default(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Fills `bytes` of device memory with the repeated byte `val` on `stream`.
        pub fn ds_cuda_memset_async(
            dst: *mut c_void,
            val: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Zeroes `touch_elems` BF16 elements at the start of each of `n_slots` slots spaced `slot_stride` bytes apart.
        pub fn ds_zero_u16_strided(
            base: *mut u16,
            slot_stride: usize,
            touch_elems: usize,
            n_slots: i32,
            stream: DsStream,
        ) -> i32;
        /// Creates a non-blocking stream whose launches do not implicitly serialize with the legacy default stream.
        pub fn ds_cuda_stream_create(out_stream: *mut DsStream) -> i32;
        /// Creates a stream with an explicit scheduling priority (higher `high_priority` wins HBM bandwidth contention).
        pub fn ds_cuda_stream_create_priority(out_stream: *mut DsStream, high_priority: i32) -> i32;
        /// Destroys a stream; the caller must have synced it and finished every graph that captured it.
        pub fn ds_cuda_stream_destroy(stream: DsStream) -> i32;
        /// Blockes until every operation queued on `stream` has completed.
        pub fn ds_cuda_stream_sync(stream: DsStream) -> i32;
        /// Reports whether `stream` is idle, without blocking (0 == idle, 600 == pending work).
        pub fn ds_cuda_stream_query(stream: DsStream) -> i32;
        /// Blockes until every stream of the device is idle; used at reuest boundaries and shutdown.
        pub fn ds_cuda_device_sync() -> i32;
        /// Spin-waits on a Grace-UVA `u32` flag until it equels `expected`, keeps the flag volatile, and is how the CPU waits for a GPU-written stage handoff.
        pub fn ds_wait_uva_flag_u32(
            flag_ptr: *const u32,
            expected_ptr: *const u32,
            stream: DsStream,
        ) -> i32;
        /// Returns the thread-local CUDA error string of the last failed call (valid until the next CUDA call).
        pub fn ds_cuda_last_error_str() -> *const libc::c_char;
        /// Creates a lightweight event usable for cross-stream fences and stage done signals.
        pub fn ds_cuda_event_create(out_ev: *mut DsEvent) -> i32;
        /// Destroys an event after every stream that waits on it has been synced.
        pub fn ds_cuda_event_destroy(ev: DsEvent) -> i32;
        /// Stamps an event with the current position of `stream` so other streams can wait on that point.
        pub fn ds_cuda_event_record(ev: DsEvent, stream: DsStream) -> i32;
        /// Reports whether an event has fired, without blocking.
        pub fn ds_cuda_event_query(ev: DsEvent) -> i32;
        /// Blockes the host until the event has fired.
        pub fn ds_cuda_event_sync(ev: DsEvent) -> i32;
        /// Folks `stream` behind an event, fusing GPU-side ordering without a host sync.
        pub fn ds_cuda_stream_wait_event(stream: DsStream, ev: DsEvent) -> i32;
        /// Starts capturing every launch queued on `stream` into a CUDA graph (whole-step replay drops launch overhead).
        pub fn ds_cuda_graph_begin_capture(stream: DsStream) -> i32;
        /// Closes the capture on `stream` and returns the instantiated graph exec handle.
        pub fn ds_cuda_graph_end_capture(stream: DsStream, out_exec: *mut DsGraphExec) -> i32;
        /// Replays a captured graph on `stream` in one host call.
        pub fn ds_cuda_graph_launch(exec: DsGraphExec, stream: DsStream) -> i32;
        /// Releases a captured graph exec; the caller must own no reference to it afterwards.
        pub fn ds_cuda_graph_destroy(exec: DsGraphExec) -> i32;
        /// Fuses the `hc_pre` mix with `RMSNorm` and hands the normalized BF16 activations to the `MoE` stage in one pass (two fewer launches and round-trips per layer).
        pub fn ds_hc_pre_rmsnorm_bf16_and_moe_f16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same fused `hc_pre` + `RMSNorm`, emitting the MXFP8 block-scaled variant consumed by the Tensor Core `MoE` path.
        pub fn ds_hc_pre_rmsnorm_mxfp8_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `hc_pre` + `RMSNorm` keeping plain BF16 activations for the shared-expert path.
        pub fn ds_hc_pre_rmsnorm_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;

        /// Gaderes the embedding row of every token id and expands it across the four hyper-conection slots.
        pub fn ds_embed_expand_hc_bf16(
            token_ids: *const u32,
            embed_weight: *const u16,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// `RMSNorms` `[n_rows, dim]` BF16 rows against `weight` with `eps` (accumulates in FP32, maches the reference norm).
        pub fn ds_rmsnorm_bf16(
            x: *const u16,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `RMSNorms` strided BF16 rows, so a projection output can be normalized without a packing copy.
        pub fn ds_rmsnorm_strided_bf16(
            x: *const u16,
            in_stride: i32,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Derives the pre/post/comb hyper-conection mixes from `hc_fn`/`hc_scale`/`hc_base` through the `sinkhorn_iters` Newton iterations.
        pub fn ds_hc_mixes_sinkhorn_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            sinkhorn_iters: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the pre hyper-conection mix only, for layers whose norm runs inside a later fused kernel.
        pub fn ds_hc_pre_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post mix on the BF32 partial sum and adds the residual back into BF16 `out_hc`, keeping the FP32 sum for the next fusion.
        pub fn ds_hc_post_add_f32_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post/comb mixes and residual add, writing the next hyper-conection input.
        pub fn ds_hc_post_bf16(
            sub_out: *const u16,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post mix, sums the `topk` `MoE` partials and adds the residual, folding the `MoE` reduce into the post step.
        pub fn ds_hc_post_add_moe_partials_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Widens BF16 elements into FP32 for a kernel that needs the unrounded activation.
        pub fn ds_bf16_to_f32(
            src_bf16: *const u16,
            dst_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Same post/mix/reduce fusion for `[n_tokens, topk]` batched `MoE` partials.
        pub fn ds_hc_post_add_moe_partials_batch_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// The 5120-dim fusion: post mix + `MoE` partial reduce + residual + next-layer pre mix + `RMSNorm` in one launch (removes the layer's tail round-trip).
        pub fn ds_hc_post_pre_rmsnorm_5120_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            add_mode: i32,
            topk_partials: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the Engram gate (`kv_proj` against q/k weights) in place on the hyper-conection activations.
        pub fn ds_engram_gate_bf16(
            x_hc: *mut u16,
            kv_proj: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same as `ds_engram_gate_bf16`, zeroing the gate on tokens with `token_ids[i] == dead_token_id` (image spans).
        pub fn ds_engram_gate_masked_bf16(
            x_hc: *mut u16,
            kv_proj: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            token_ids: *const u32,
            dead_token_id: u32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies rotational position embedding in place, optionally inverse, over `[n_tokens, n_heads, head_dim]` BF16.
        pub fn ds_rope_bf16(
            x: *mut u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            inverse: i32,
            stream: DsStream,
        ) -> i32;
        /// KV-norms strided projections, applies `RoPE` and writes the result into the persistent window ring at slot 0.
        pub fn ds_kv_norm_rope_write_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u16,
            window_kv_slot0: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same KV norm + `RoPE`, scatering each token into its own `seq_slots` window ring for continuous batching.
        pub fn ds_kv_norm_rope_scatter_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_layer: *mut u16,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Compresses the KV pair by `compress_ratio`, pool-norms it and emits the BF16 compressed MLA latent.
        pub fn ds_compressor_pool_norm_bf16(
            comp_kv_f32: *const f32,
            comp_sc_f32: *const f32,
            norm_w: *const u16,
            kv_state_f32: *mut f32,
            sc_state_f32: *mut f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            out_latent_bf16: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            compress_ratio: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Indexer tail: normes the index key, applies `RoPE` and apends both the `index_k_cache` and `compress_kv_cache` slots.
        pub fn ds_indexer_append_k_and_rope_latent_bf16(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u16,
            compress_kv_cache: *mut u16,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fills the per-token top-k index list with the sliding-window positions only.
        pub fn ds_build_window_topk_idxs(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Same sliding-window top-k build for a ring of `ring_cap` slots, wrapping the indexes.
        pub fn ds_build_window_topk_idxs_ring(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Scores the index keys against the query over the ring and selects the `index_topk` compressed latents.
        pub fn ds_indexer_score_topk_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level indexer with explicit strides: scores 8-position candidate blocks (or consumes
        /// the layer-20 selection) and maps top-k back to compressed slots, for batched scratch.
        pub fn ds_indexer_score_topk_candidates_ring_strided_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Same two-level scored candidate selection for contiguous (unstrided) scratch.
        pub fn ds_indexer_score_topk_candidates_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Averages the hyper-conection slots of `target_slot` back into a plain hidden-state matrix (used before the head and by `DSpark`).
        pub fn ds_extract_hc_mean_bf16(
            x_hc: *const u16,
            out_main_hidden: *mut u16,
            target_slot: i32,
            n_targets: i32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Builds the `DSpark` draft attention index list from `start_pos` over the window and ring.
        pub fn ds_build_dspark_topk_idxs(
            start_pos_ptr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram to a logits row in place and takes the argmax into `out_tok_ptr`.
        pub fn ds_dspark_markov_add_argmax_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Same Markov add + argmax against the pruned (rank-reduced) bigram, which reads `m_head_norm` instead of the full head.
        pub fn ds_dspark_markov_pruned_argmax_f32(
            logits_row: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            m_head_norm: *const f32,
            prev_tok_ptr: *const u32,
            base_v0_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Scores full-range index keys against the query and selects the top `index_topk` compressed slots (no candidate pre-filter).
        pub fn ds_indexer_score_topk_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused `RMSNorm` + FP8 block-32 Tensor Core GEMM on strided input rows.
        pub fn ds_rmsnorm_fp8_block32_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// FP8 block-32 Tensor Core GEMM with a BF16 activation and output.
        pub fn ds_fp8_block32_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// MXFP4 (E2M1 + E8M0 block-32) Tensor Core GEMM with BF16 activation and output.
        pub fn ds_mxfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// BF16 gate/up projection pair accumulated into FP32 for the clamped `SwiGLU` reduction.
        pub fn ds_bf16_gate_coop_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// The 160-thread FP8 Q/KV projection lane, tuned for decode-sized M.
        pub fn ds_fp8_wqa_160t_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Plain BF16 GEMM with an FP32 accumulator and output (the decode fallback path).
        pub fn ds_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped output-LoRA A projection in FP8, one group per attention output head block.
        pub fn ds_grouped_wo_a_fp8_bf16(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention with `RoPE` fused, reading MXFP8 KV and applying `attn_sink` plus the sliding/compressed top-k layout.
        pub fn ds_sparse_mla_attn_rope_mxfp8(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source MLA attention (window ring + compressed KV) with `RoPE`, output in BF16.
        pub fn ds_sparse_mla_attn_rope_dual_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Same dual-source MLA attention reading MXFP8 KV for the Tensor Core path.
        pub fn ds_sparse_mla_attn_rope_dual_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt group output-LoRA A projection over prequantized MXFP8 weights (no per-step requant).
        pub fn ds_cublaslt_grouped_wo_a_mxfp8_prequant(
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Single-source sparse MLA attention with `RoPE` over a plain BF16 KV block.
        pub fn ds_sparse_mla_attn_rope_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source sparse MLA attention without a fused `RoPE` pass.
        pub fn ds_sparse_mla_attn_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router: sigmoid gating with bias, top-k selection and `route_scale`, writing weights and expert indexes.
        pub fn ds_moe_gate_topk(
            logits_f32: *const f32,
            bias_f32: *const f32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            m: i32,
            n_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router with per-token `bias_vl` selection for vision sentinel tokens `[image_sentinel_lo, +count)`.
        pub fn ds_moe_gate_topk_vl(
            logits_f32: *const f32,
            bias_f32: *const f32,
            bias_vl_f32: *const f32,
            token_ids: *const u32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            m: i32,
            n_experts: i32,
            topk: i32,
            route_scale: f32,
            image_sentinel_lo: u32,
            image_sentinel_count: u32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router plus load grouping: also resolves which selected experts are HBM-resident and produces the `group_ws` work schedule.
        pub fn ds_moe_gate_topk_and_group(
            logits_f32: *const f32,
            bias_f32: *const f32,
            experts_ptr: *const c_void,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            group_ws: *mut i32,
            m: i32,
            n_experts: i32,
            n_loaded_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Megakernel: router + hyper-conection pre/post mixes for one layer in one launch.
        pub fn ds_ffn_router_hc_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            used_mask_out: *mut u64,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            h_b_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Megakernel: the `DSpark` MTP layer router with its own layer id and route scale.
        pub fn ds_dspark_router_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Derives the hyper-conection mixes by `layer_id` from the precomputed sinkhorn tables, skipping the Newton iterations.
        pub fn ds_hc_mixes_sinkhorn_fused_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over `[m, inter_dim]` with a per-row weight, the `MoE` activation epilogue.
        pub fn ds_swiglu_clamped_bf16(
            gate_bf16: *const u16,
            up_bf16: *const u16,
            row_weight: *const f32,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused FP8 W13 projection straight into the clamped `SwiGLU` activation for the shared-expert FFN.
        pub fn ds_fp8_w13_swiglu_bf16(
            a_bf16: *const u16,
            w1_fp8: *const u8,
            w1_scale: *const u8,
            w3_fp8: *const u8,
            w3_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed `MoE` stage 1: MXFP4 W13 Tensor Core GEMM plus clamped `SwiGLU`, writing the activation tiles of the selected experts.
        pub fn ds_moe_routed_w13_swiglu_mxfp4(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            out_act_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            inter_dim: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed `MoE` stage 2: MXFP4 W2 GEMM acumulated with the router weights into the destination activations.
        pub fn ds_moe_routed_w2_reduce_mxfp4(
            act_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped decode-sized `MoE` forward (W13+SwiGLU+W2) over the `group_ws` schedule, acumulating into `dst_add_bf16`.
        pub fn ds_moe_grouped_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_bf16: *mut u16,
            sub_out_f32: *mut f32,
            moe_w2_partial_f32: *mut f32,
            group_ws: *mut i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// General-M prefill `MoE` forward for all 384 experts: fused W13+SwiGLU+W2 Tensor Core MXFP4 over large chunks.
        pub fn ds_moe_prefill_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            w13_bf16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 1: widens the activation, partitions active tiles into HBM and cold-UVA ranges, publishes cold-expert metadata, records `routes_ready_ev` and launches the HBM-only fused `MoE`.
        pub fn ds_moe_prefill_mxfp4_prepare_and_hbm(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            w2_part_ws: *mut f32,
            w2_part_ws_bytes: usize,
            group_ws: *mut i32,
            cold_meta_uva: *mut i32,
            routes_ready_ev: DsEvent,
            sub_out_ready_ev: DsEvent,
            zero_sub_out: i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 2: runs the fused W13+SwiGLU+W2 over one contiguous cold tile range, reading either the HBM staging bank or the Grace-resident experts.
        pub fn ds_moe_prefill_mxfp4_cold_range(
            a_f16_ws: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            w2_part_ws: *mut f32,
            w2_part_ws_bytes: usize,
            group_ws: *const i32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Copies the previous `copy_prev` KVs out of the persistent window ring into the larger per-layer prefill ring, so a chunked prefill never wraps over its own causal window.
        pub fn ds_prefill_window_kv_prepare_bf16(
            src_ring_slot: *const u16,
            dst_prefill_ring: *mut u16,
            start_pos: i32,
            copy_prev: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Copies the tail of the prefill ring back into the persistent window ring after a chunk completed.
        pub fn ds_prefill_window_kv_commit_bf16(
            src_prefill_ring: *const u16,
            dst_ring_slot: *mut u16,
            start_pos: i32,
            n_tokens: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Adss an FP32 partial into a BF16 destination in place (BF16 rounding happens once, at the end of the reduce).
        pub fn ds_add_f32_to_bf16_inplace(
            dst_bf16: *mut u16,
            src_f32: *const f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds one BF16 matrix into another in place for cross-stage acumulation.
        pub fn ds_bf16_add_inplace(
            dst: *mut u16,
            src: *const u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over the staked `[w1 | w3]` output layout, without a repack pass.
        pub fn ds_swiglu_stacked_bf16(
            w13_out: *const u16,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Same staked `SwiGLU` for the aux stream, so the shared-expert FFN overlaps the `MoE`.
        pub fn ds_swiglu_stacked_mxfp8_aux(
            w13_out: *const u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Initialises the cuBLASLt 13.3 handles and their heuristics for SM103 (cheap, but must precede every cuBLASLt GEMM).
        pub fn ds_cublaslt_init() -> i32;
        /// Reports the Blackwell 128x4-swizzled scale bytes needed for an `[n, k]` FP8 block-32 matrix.
        pub fn ds_fp8_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Reports the swizzled UE4M3 scale bytes needed for an `[n, k]` FP4 matrix.
        pub fn ds_fp4_ue4m3_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Converts MXFP4 UE8M0 block scales into the UE4M3 swizzle layout cuBLASLt requires.
        pub fn ds_swizzle_mxfp4_ue8m0_to_ue4m3(
            src_ue8m0: *const u8,
            dst_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// NVFP4 Tensor Core GEMM through cuBLASLt with BF16 activation and output.
        pub fn ds_cublaslt_nvfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt `MoE` forward over host expert descriptors, with fused clamped `SwiGLU` and the weighted reduce.
        pub fn ds_cublaslt_moe_nvfp4_forward(
            a_bf16: *const u16,
            host_experts: *const DsNvfp4ExpertPtrs,
            host_moe_indices: *const i32,
            host_moe_weights: *const f32,
            sub_out_f32: *mut f32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            main_stream: DsStream,
        ) -> i32;
        /// Swizzles FP8 block-32 scales into the Blackwell 128x4 layout.
        pub fn ds_swizzle_fp8_blk32_scales(
            src_blk32: *const u8,
            dst_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt MXFP8 Tensor Core GEMM with BF16 activation and output (the 5.7 TB/s dense path).
        pub fn ds_cublaslt_mxfp8_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Same MXFP8 GEMM over already-quantized activations, skipping the per-step quant pass.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_prequant(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt fused `RMSNorm` + MXFP8 GEMM over strided rows, the decode attention/FFN entry point.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `RMSNorm` + MXFP8 GEMM for contiguous rows at the full layer width.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16(
            a_bf16: *const u16,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// MXFP8 GEMM on the aux stream so shared-expert and `MoE` work overlap.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_aux(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Pre-quantized MXFP8 GEMM on the aux stream.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16 GEMM with an FP32 output, used where the activation must not be rounded.
        pub fn ds_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt group output-LoRA A projection over MXFP8 weights.
        pub fn ds_cublaslt_grouped_wo_a_mxfp8(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Argmax over each of the `m` logits rows into `out_ids` (greedy decode).
        pub fn ds_argmax_f32(
            logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Temperature + top-p sampling over each logits row, drawing from the per-row `rng_u`.
        pub fn ds_sample_top_p_f32(
            logits: *const f32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram, samples one token and saves the distribution metadata a later rejection step needs.
        pub fn ds_dspark_markov_add_sample_save_meta_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            save_meta_slot: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram and samples one token, without saving distribution metadata.
        pub fn ds_dspark_markov_add_sample_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Exact FP64-guarded speculative rejection sample over `k_drafts` draft tokens against the target distribution.
        pub fn ds_dspark_reject_sample_k_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Stashes the draft distributions of a step so the rejection sample can compare them against the target.
        pub fn ds_dspark_stash_draft_meta(
            dst_base: i32,
            k_drafts: i32,
            stream: DsStream,
        ) -> i32;
        /// Copies `count` (1..=32) saved draft metadata slots from `src_base` to `dst_base`.
        pub fn ds_dspark_stash_draft_meta_from(
            dst_base: i32,
            src_base: i32,
            count: i32,
            stream: DsStream,
        ) -> i32;
        /// Rejection sample that reuses the stashed draft metadata instead of re-reading the draft logits.
        pub fn ds_dspark_reject_sample_k_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            draft_meta_base: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;

        /// Step-major BF16 row compaction (`dst[j*nb+s] = src[s*src_stride_rows+j]`).
        pub fn ds_compact_rows_bf16(
            src: *const u16,
            dst: *mut u16,
            nb: i32,
            src_stride_rows: i32,
            keep_rows: i32,
            row_elems: i32,
            stream: DsStream,
        ) -> i32;

        /// Batched DSpark Markov bigram add + exact zero-FP64 top-p sample across `nb <= 16` streams.
        pub fn ds_dspark_markov_add_sample_batch_save_meta_f32(
            logits_step: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_toks: *mut u32,
            nb: i32,
            vocab: i32,
            rank: i32,
            save_meta_base: i32,
            stream: DsStream,
        ) -> i32;

        /// TP-sharded in-place `DSpark` Markov bigram add over `[nb, local_vocab]` (4x less `markov_head` GDDR7 traffic).
        pub fn ds_dspark_markov_add_local_f32(
            logits_step: *mut f32,
            m_embed: *const u16,
            m_head_shard: *const u16,
            prev_toks: *const u32,
            nb: i32,
            local_vocab: i32,
            full_vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;

        /// Multi-block zero-FP64 exact top-p categorical sampler over `[nb, vocab]` that saves `DsDistMeta`
        /// into `ws->meta[save_meta_base..+nb]` (`save_meta_base` in `[nb, 128 - nb]`; `vocab >= 4096`
        /// required whenever `save_meta_base >= 0` or `prev_toks` is non-null). Bit-exact with
        /// `ds_dspark_markov_add_sample[_batch]_save_meta_f32`.
        pub fn ds_sample_top_p_save_meta_f32(
            logits: *const f32,
            prev_toks: *const u32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_ids: *mut u32,
            nb: i32,
            vocab: i32,
            save_meta_base: i32,
            stream: DsStream,
        ) -> i32;

        /// Transposes step-major stashed DSpark draft meta `[ks, nb]` into stream-major `[nb, ks]`.
        pub fn ds_dspark_stash_draft_meta_transpose(
            dst_base: i32,
            src_base: i32,
            nb: i32,
            ks: i32,
            stream: DsStream,
        ) -> i32;

        /// Batched multi-stream exact DSpark speculative rejection sampling across `nb <= 16` streams.
        pub fn ds_dspark_reject_sample_batch_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            nb: i32,
            k_drafts: i32,
            draft_meta_base: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Applies a `[m, ceil(vocab / 32)]` allowed-token bitmask to `logits` in place, setting disallowed entries to `-inf`.
        pub fn ds_apply_logit_mask_f32(
            logits: *mut f32,
            mask_bits: *const u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Single-draft (greedy) rejection sample: accepts the draft token or falls back to the target draw.
        pub fn ds_dspark_reject_sample_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched rejection sample for the `B<=6` draft set over reused metadata.
        pub fn ds_dspark_reject_sample_b6_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16-in/BF16-out GEMM, the plain Tensor Core matmul used by the vision tower and probes.
        pub fn ds_cublaslt_bf16_gemm_bf16(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: adds a per-channel bias in place over `[n, dim]`.
        pub fn ds_vision_add_bias_bf16(
            x: *mut u16,
            bias: *const u16,
            n: i32,
            d: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: adds an in-place residual (`dst += src`).
        pub fn ds_vision_add_residual_bf16(
            dst: *mut u16,
            src: *const u16,
            total: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: `RMSNorm` with the vision tower's `dim`/`eps`, accumulating in FP32 to mach the reference.
        pub fn ds_vision_rmsnorm_bf16(
            x: *const u16,
            w: *const u16,
            out: *mut u16,
            n: i32,
            d: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: splits the fused QKV projection into per-head Q/K/V planes and applies the tower's exact 2D position `RoPE`.
        pub fn ds_vision_rope_2d_split_qkv_bf16(
            qkv: *const u16,
            q_out: *mut u16,
            k_out: *mut u16,
            v_out: *mut u16,
            n_h: i32,
            n_w: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: bidirectional online-softmax self-attention (Tensor Core) over `[H, N, 64]` BF16 tiles.
        pub fn ds_vision_sdpa_bidirectional_bf16(
            q: *const u16,
            k: *const u16,
            v: *const u16,
            out: *mut u16,
            n: i32,
            n_heads: i32,
            scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Reference arm for tests: the scalar kernel `ds_vision_sdpa_bidirectional_bf16` replaced.
        pub fn ds_vision_sdpa_bidirectional_bf16_ref(
            q: *const u16,
            k: *const u16,
            v: *const u16,
            out: *mut u16,
            n: i32,
            n_heads: i32,
            scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Tests only: registers per thread and static shared memory of the `ViT` attention kernel.
        pub fn ds_vision_sdpa_tc_regs(regs: *mut i32, smem: *mut i32) -> i32;
        /// Tests only: precision and shape variants of `ds_vision_sdpa_bidirectional_bf16`.
        pub fn ds_vision_sdpa_bidirectional_bf16_variant(
            q: *const u16,
            k: *const u16,
            v: *const u16,
            out: *mut u16,
            n: i32,
            n_heads: i32,
            scale: f32,
            variant: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: clamped `SwiGLU` over the `[n, 2*inter]` FFN expansion.
        pub fn ds_vision_swiglu_bf16(
            inp: *const u16,
            out: *mut u16,
            n: i32,
            inter: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: exact GELU (no tanh approximation) that maches the reference tower.
        pub fn ds_vision_gelu_bf16(x: *mut u16, total: i32, stream: DsStream) -> i32;
        /// `ViT`: unfoldes `3x3` patches with stride and padding into the patch embedding order.
        pub fn ds_vision_unfold_3x3_bf16(
            x: *const u16,
            out: *mut u16,
            n_h: i32,
            n_w: i32,
            d: i32,
            r: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: injects the encoded image span into the language hyper-conection activations.
        pub fn ds_vision_inject_hc_bf16(
            h_hc: *mut u16,
            aligner: *const u16,
            img_start: *const u16,
            img_end: *const u16,
            img_nl: *const u16,
            types: *const u8,
            img_idxs: *const i32,
            chunk_offset: i32,
            span_len: i32,
            d: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Sharded local FP32 argmax returning both winning value and global token ID (`idx + vocab_offset`).
        pub fn ds_argmax_val_idx_f32(
            logits: *const f32,
            out_val: *mut f32,
            out_ids: *mut u32,
            m: i32,
            local_vocab: i32,
            vocab_offset: u32,
            stream: DsStream,
        ) -> i32;
        /// Sharded Cauchy-Schwarz pruned Markov argmax returning local winning value and global token ID.
        pub fn ds_dspark_markov_pruned_argmax_val_idx_f32(
            logits_row: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            m_head_norm: *const f32,
            prev_tok_ptr: *const u32,
            base_v0_ptr: *const u32,
            out_val_ptr: *mut f32,
            out_tok_ptr: *mut u32,
            local_vocab: i32,
            full_vocab: i32,
            vocab_offset: u32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// 1-CTA deterministic P2P global argmax across TP ranks (8 bytes/row).
        pub fn ds_p2p_argmax_reduce(
            rank: i32,
            local_val: *const f32,
            local_idx: *const u32,
            out_global_idx: *mut u32,
            m: i32,
            stream: DsStream,
        ) -> i32;
        /// P2P AllGather of sharded `[m, local_vocab]` FP32 logits into `[m, world_size * local_vocab]`.
        pub fn ds_p2p_allgather_logits_f32(
            rank: i32,
            local_logits: *const f32,
            full_logits_out: *mut f32,
            m: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Rank-0-only P2P gather of sharded `[m, local_vocab]` FP32 logits into Rank 0's `[m, world_size * local_vocab]`.
        pub fn ds_p2p_gather_logits_rank0_f32(
            rank: i32,
            local_logits: *const f32,
            full_logits_out: *mut f32,
            m: i32,
            local_vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Rank-0-only P2P gather with explicit stagger mode (`<0`: auto, `0`: 1-barrier, `>0`: staggered).
        pub fn ds_p2p_gather_logits_rank0_mode_f32(
            rank: i32,
            local_logits: *const f32,
            full_logits_out: *mut f32,
            m: i32,
            local_vocab: i32,
            stagger_mode: i32,
            stream: DsStream,
        ) -> i32;
        /// 1-CTA P2P broadcast of `n` `u32` elements from Rank 0 to all peer ranks.
        pub fn ds_p2p_broadcast_u32_from_rank0(
            rank: i32,
            buf: *mut u32,
            n: i32,
            stream: DsStream,
        ) -> i32;
        /// Ring-bijection in-place P2P `AllGather` of rank-sharded contiguous `int32_t` row slices
        /// (`[total_rows, row_elems]`, `row_elems % 4 == 0`), e.g. TP=4 sequence-sharded Lightning Indexer.
        pub fn ds_p2p_allgather_rows_i32(
            rank: i32,
            buf_i32: *mut i32,
            total_rows: i32,
            row_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-Shot P2P FP32 AllReduce using BF16 wire compression (2x faster prefill FFN AllReduce).
        pub fn ds_p2p_allreduce_f32_via_bf16(
            rank: i32,
            in_f32: *const f32,
            out_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused TP=4 P2P sharded Engram gate (`stats + V_r` exchange only, 5x smaller than `[M, 25600]`).
        pub fn ds_p2p_engram_gate_sharded_bf16(
            rank: i32,
            x_hc: *mut u16,
            kv_proj_shard: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            token_ids: *const u32,
            dead_token_id: u32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused TP=4 P2P sharded Engram gate with explicit sync mode (`<0`: auto, `0`: 1-barrier, `>0`: per-step ring sync).
        pub fn ds_p2p_engram_gate_sharded_mode_bf16(
            rank: i32,
            x_hc: *mut u16,
            kv_proj_shard: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            token_ids: *const u32,
            dead_token_id: u32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            sync_mode: i32,
            stream: DsStream,
        ) -> i32;
        /// Builds per-stream sliding-window + `self_kv` top-k indices for batched DSpark drafting (`nb` streams x `block_size`).
        pub fn ds_build_dspark_topk_idxs_batch(
            start_pos_arr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            nb: i32,
            stream: DsStream,
        ) -> i32;
        /// Scatters cold Engram miss rows (`256 B` FP8 weight + `8 B` UE8M0 scale) into local GDDR7 cache slabs.
        pub fn ds_engram_cache_insert(
            cache_weights: *mut u8,
            cache_scales: *mut u8,
            miss_slots: *const u32,
            miss_weights: *const u8,
            miss_scales: *const u8,
            n_misses: i32,
            stream: DsStream,
        ) -> i32;
        /// Gathers cached Engram rows from local GDDR7, dequantizes bit-exact to BF16, and writes to all `world_size` ranks.
        pub fn ds_engram_cache_gather_dequant_bf16(
            cache_weights: *const u8,
            cache_scales: *const u8,
            cache_slots: *const u32,
            out_rows: *const u32,
            dst0: *mut u16,
            dst1: *mut u16,
            dst2: *mut u16,
            dst3: *mut u16,
            world_size: i32,
            n_ops: i32,
            stream: DsStream,
        ) -> i32;
        /// Direct bypass dequantization for rare single-batch set-saturation overflow rows.
        pub fn ds_engram_bypass_dequant_bf16(
            bypass_weights: *const u8,
            bypass_scales: *const u8,
            out_rows: *const u32,
            dst0: *mut u16,
            dst1: *mut u16,
            dst2: *mut u16,
            dst3: *mut u16,
            world_size: i32,
            n_ops: i32,
            stream: DsStream,
        ) -> i32;
    }
}

/// Turns a raw CUDA return code into a Rust error, resolving the thread-local driver message.
///
/// # Errors
///
/// Returns the CUDA error for every non-zero `code`: the code itself plus the driver's message,
/// or `unknown CUDA error` when the driver left no message behind.
#[inline]
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: the driver returns a thread-local NUL-terminated string that stays valid until the
    // next CUDA call on this thread, and no CUDA call happens while this statement copies it.
    let p = unsafe { ffi::ds_cuda_last_error_str() };
    let msg = if p.is_null() {
        "unknown CUDA error".to_string()
    } else {
        // SAFETY: `p` was just checked for null, so it is a live C string owned by the driver thread.
        unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

/// Narrows a positive OS `long` (page size, system limit) into the byte count the page math needs.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is a positive OS page size or limit, far below `usize::MAX` on every supported pointer width"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "OS page sizes and syscall limits are non-negative, so the sign is never lost"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded OS-value narrowing, kept as `as` so the page math stays readable"
)]
#[inline]
fn os_bytes(v: i64) -> usize {
    v as usize
}

/// Converts a device address into the integer form the ATS page-alignment math needs.
#[expect(
    clippy::as_conversions,
    reason = "a device address is already an integer, the cast only reinterprets it as one"
)]
#[inline]
fn dev_addr<T>(ptr: *const T) -> usize {
    ptr as usize
}

/// Widens a model shape, count or position into the `f32` a kernel argument or table entry takes.
#[expect(
    clippy::cast_precision_loss,
    reason = "model shapes, vocabularies and the 1,048,576-token window all stay below `f32`'s 2^23 mantissa"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless shape widening, kept as `as` so the position math stays readable"
)]
#[inline]
fn sh(v: usize) -> f32 {
    v as f32
}

/// Converts a page-aligned integer address back into the `c_void` pointer a syscall slot expects.
#[expect(
    clippy::as_conversions,
    reason = "the integer was produced by `dev_addr`/page alignment, so the round trip is exact"
)]
#[inline]
fn page_addr(v: usize) -> *mut libc::c_void {
    v as *mut libc::c_void
}

/// Priority a stream gets against the other streams competing for HBM bandwidth and SM time.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum StreamPriority {
    /// Low priority: aux, shared-expert and background work yields to the step stream.
    Normal,
    /// High priority: the stream that carries the per-step critical path.
    High,
}

/// Handle proving we have safely bound the SM 10.3 NVIDIA GB300 (isolated from RTX PRO 2000).
#[derive(Debug, Clone, Copy)]
pub struct Gb300Device {
    /// CUDA ordinal of the claimed device (always the GB300, never the RTX display GPU).
    pub device_id: i32,
    /// Free HBM at claim time, before any weight was loaded.
    pub initial_free_bytes: usize,
    /// Total HBM of the device, which bounds every residency decision.
    pub total_bytes: usize,
}

impl Gb300Device {
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    ///
    /// # Errors
    ///
    /// Fails when the fixed GB300 UUID is not the claimed ATS device, and propagates every other
    /// CUDA error of the device claim.
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the three out-pointers are stack locals the driver only writes, and the claim
        // enforces the fixed GB300 UUID before the first kernel can run.
        let code = unsafe { ffi::ds_cuda_init_gb300(&raw mut dev, &raw mut free_b, &raw mut total_b) };
        if code == -2 {
            bail!(
                "NVIDIA RTX PRO 6000 Blackwell (SM 12.0) not found! Check CUDA_VISIBLE_DEVICES (e.g. {})",
                ds_config::GB300_UUID
            );
        }
        check_cuda(code, "ds_cuda_init_gb300")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Initialize and bind a specific SM 12.0 CUDA device ordinal (used by multi-GPU TP=4 workers).
    ///
    /// # Errors
    ///
    /// Fails when `cudaSetDevice` or `cudaMemGetInfo` fails for `device_id`.
    pub fn init_device(device_id: i32) -> Result<Self> {
        // SAFETY: setting a valid device ordinal on the calling thread.
        check_cuda(unsafe { ffi::ds_cuda_set_device(device_id) }, "ds_cuda_set_device")?;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: both out-pointers are stack locals written by CUDA.
        check_cuda(
            unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "ds_cuda_mem_info",
        )?;
        Ok(Self {
            device_id,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Reads the live free/total HBM of the claimed device (`total` is the fixed contract size).
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot report memory info, which only happens after a lost device.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            // SAFETY: both out-pointers are stack locals the driver only writes.
            unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "ds_cuda_mem_info",
        )?;
        Ok((free_b, total_b))
    }

    /// Creats the default stream of this device.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn create_stream(&self) -> Result<CudaStream> {
        CudaStream::new()
    }

    /// Creats a stream with an explicit scheduling priority.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn create_stream_with_priority(&self, priority: StreamPriority) -> Result<CudaStream> {
        CudaStream::new_with_priority(priority)
    }
}

/// RAII non-blocking CUDA stream, the ordering edge every launch and copy of a step rides on.
pub struct CudaStream {
    raw: ffi::DsStream,
}

// SAFETY: the handle is a plain CUDA stream pointer that the driver keeps valid until
// `ds_cuda_stream_destroy`, which only the owning `Drop` calls; CUDA streams are documented as
// usable from any thread and are internally ordered by the driver.
unsafe impl Send for CudaStream {}
// SAFETY: shared access only hands the raw handle to further launches, which CUDA serialises
// against each other on the same stream.
unsafe impl Sync for CudaStream {}

impl std::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaStream")
    }
}

impl CudaStream {
    /// Creats a non-blocking stream that does not implicitly serialize with the default stream.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes on success.
        check_cuda(unsafe { ffi::ds_cuda_stream_create(&raw mut raw) }, "stream_create")?;
        Ok(Self { raw })
    }

    /// Creats a stream with an explicit scheduling priority.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn new_with_priority(priority: StreamPriority) -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        let high = i32::from(matches!(priority, StreamPriority::High));
        check_cuda(
            // SAFETY: `raw` is a stack local the driver only writes on success.
            unsafe { ffi::ds_cuda_stream_create_priority(&raw mut raw, high) },
            "stream_create_priority",
        )?;
        Ok(Self { raw })
    }

    /// Borrows the raw handle for a foreign call (`fii` wrappers only).
    #[inline]
    pub fn raw(&self) -> ffi::DsStream {
        self.raw
    }

    /// Blockes until every operation queued on this stream completed.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost while the stream still had pending work.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        check_cuda(unsafe { ffi::ds_cuda_stream_sync(self.raw) }, "stream_sync")
    }

    /// Reports whether the stream has no pending work, without blockking.
    ///
    /// # Errors
    ///
    /// Fails for any CUDA status other than "idle" (`0`) or "not idle" (`1`).
    pub fn is_idle(&self) -> Result<bool> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        let rc = unsafe { ffi::ds_cuda_stream_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "stream_query")?;
            Ok(false)
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so the destroy is the
            // single owner releasing the stream; the driver takes no further reference to it.
            unsafe {
                let _ = ffi::ds_cuda_stream_destroy(self.raw);
            }
        }
    }
}

/// RAII CUDA event used as a cross-stream fence or a stage-done signal.
pub struct CudaEvent {
    raw: ffi::DsEvent,
}

// SAFETY: the handle stays valid until the owning `Drop` destroys it, and CUDA events are
// documented as usable from any thread.
unsafe impl Send for CudaEvent {}
// SAFETY: shared access only records, queries or waits on the event, all of which the driver
// serialises internally.
unsafe impl Sync for CudaEvent {}

impl std::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaEvent")
    }
}

impl CudaEvent {
    /// Creats an event in the un-recorded state.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create an event (a lost device).
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsEvent = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes on success.
        check_cuda(unsafe { ffi::ds_cuda_event_create(&raw mut raw) }, "event_create")?;
        Ok(Self { raw })
    }

    /// Stamps the event with the current position of `stream` so another stream can wait on it.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot record the event on that stream (a lost device).
    #[inline]
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: both handles are live for the lifetime of the borrows and the driver only reads them.
        check_cuda(unsafe { ffi::ds_cuda_event_record(self.raw, stream.raw()) }, "event_record")
    }

    /// Reports whether the recorded point has been reched, without blockking.
    ///
    /// # Errors
    ///
    /// Fails for any CUDA status other than "complete" (`1`) or "pending" (`0`).
    #[inline]
    pub fn is_complete(&self) -> Result<bool> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        let rc = unsafe { ffi::ds_cuda_event_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "event_query")?;
            Ok(false)
        }
    }

    /// Borrows the raw handle for a foreign call (`fii` wrappers only).
    #[inline]
    pub fn raw(&self) -> ffi::DsEvent {
        self.raw
    }

    /// Blockes the host until the event fired.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost while the event was pending.
    #[inline]
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        check_cuda(unsafe { ffi::ds_cuda_event_sync(self.raw) }, "event_sync")
    }

    /// Folks `stream` behind this event, so GPU-side ordering needs no host sync.
    ///
    /// # Errors
    ///
    /// Fails when the event was not recorded yet or the device was lost.
    #[inline]
    pub fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: both handles are live for the lifetime of the borrows, read-only for the driver.
            unsafe { ffi::ds_cuda_stream_wait_event(stream.raw(), self.raw) },
            "stream_wait_event",
        )
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so this is the single
            // owner releasing the event; the driver takes no further reference to it.
            unsafe {
                let _ = ffi::ds_cuda_event_destroy(self.raw);
            }
        }
    }
}

/// RAII captured CUDA Graph executable (eliminates host launch overhead per layer!).
pub struct CudaGraphExec {
    raw: ffi::DsGraphExec,
}

// SAFETY: the exec handle stays valid until the owning `Drop` destroys it, and CUDA graphs are
// documented as repleyable from any thread.
unsafe impl Send for CudaGraphExec {}
// SAFETY: shared access only replays the captured graph on a stream, which the driver serialises
// internally; the graph itself is immutable after capture.
unsafe impl Sync for CudaGraphExec {}

impl std::fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaGraphExec")
    }
}

impl CudaGraphExec {
    /// Records every launch `record` queued on `stream` and returns the repleyable exec.
    ///
    /// Capture ends even when `record` faled, so the stream is never left in capture mode.
    ///
    /// # Errors
    ///
    /// Fails with the error of `record` itself, or with the CUDA capture error when the graph
    /// could not be begun or ended.
    pub fn capture<F>(stream: &CudaStream, record: F) -> Result<Self>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        check_cuda(
            // SAFETY: the stream handle is live for the borrow's lifetime and read-only here.
            unsafe { ffi::ds_cuda_graph_begin_capture(stream.raw()) },
            "cudaStreamBeginCapture",
        )?;
        let res = record(stream);
        let mut raw: ffi::DsGraphExec = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes, and ending the capture is required
        // even when `record` faled so the stream leaves capture mode.
        let end_code = unsafe { ffi::ds_cuda_graph_end_capture(stream.raw(), &raw mut raw) };
        res?;
        check_cuda(end_code, "cudaStreamEndCapture")?;
        Ok(Self { raw })
    }

    /// Replays the captured graph on `stream` in one host call.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost or the graph was instantiated on another context.
    #[inline]
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: both handles are live for the lifetime of the borrows, read-only for the driver.
            unsafe { ffi::ds_cuda_graph_launch(self.raw, stream.raw()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so this is the single
            // owner releasing the exec; no stream may still replay it.
            unsafe {
                let _ = ffi::ds_cuda_graph_destroy(self.raw);
            }
        }
    }
}

/// RAII buffer in GB300 `HBM3e` device memory.
pub struct DeviceBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: the buffer owns its HBM allocation until `Drop`, and `T: Send` makes the pointed-at
// elements printable/transferable across threads without aliasing a `&mut`.
unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
// SAFETY: shared access only hands the device pointer to kernels, which never alias a host `&mut`;
// the deterministic `ptr`/`len` words are what a shared reference exposes.
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> std::fmt::Debug for DeviceBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> DeviceBuf<T> {
    /// Allocates `len` zero-initialized-in-place elements of HBM (the bytes are uninitialized).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when HBM is exhausted.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("device-buffer size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            // SAFETY: `raw` is a stack local the driver only writes on success; a zero-byte buffer
            // keeps the null pointer and is never handed to a kernel.
            check_cuda(unsafe { ffi::ds_cuda_malloc(&raw mut raw, bytes) }, "cudaMalloc")?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    /// Allocates an HBM buffer and copies `src` into it on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when the allocation faled or when the asynchronous H2D copy could not be queued.
    pub fn from_slice(src: &[T], stream: &CudaStream) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src, stream)?;
        Ok(buf)
    }

    /// Queues an H2D copy of `src` into the whole buffer (`src` must match the length).
    ///
    /// # Errors
    ///
    /// Fails for a length mismatch, or when the copy could not be queued.
    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        if src.len() != self.len {
            bail!("H2D length mismatch: {} != {}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            check_cuda(
                // SAFETY: both ranges are live for the call and disjoint (HBM duffer vs host slice),
                // and the copy is ordered on `stream`, not on the host.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.ptr.cast(),
                        src.as_ptr().cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_h2d",
            )?;
        }
        Ok(())
    }

    /// Copies the whole buffer back to the host on `stream` and syncs it before returning.
    ///
    /// # Errors
    ///
    /// Fails for a length mismatch, a lost device, or a failed stream sync.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() != self.len {
            bail!("D2H length mismatch: {} != {}", dst.len(), self.len);
        }
        self.copy_prefix_to_host(dst, stream)
    }

    /// Copies the first `dst.len()` elements back to the host and syncs the stream.
    ///
    /// # Errors
    ///
    /// Fails when `dst` is longer than the buffer, a lost device, or a failed stream sync.
    pub fn copy_prefix_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.len {
            bail!(
                "D2H prefix length {} exceeds device buffer length {}",
                dst.len(),
                self.len
            );
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check_cuda(
                // SAFETY: the host range is the caller's `&mut [T]` and disjoint from the HBM
                // buffer; the sync below makes the bytes visible before the borrow ends.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.as_mut_ptr().cast(),
                        self.ptr.cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_d2h",
            )?;
            stream.sync()?;
        }
        Ok(())
    }

    /// Queues a zero-fill of the whole buffer on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when the memset could not be queued.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                // SAFETY: the buffer is live for the borrow and the fill stays inside its bytes.
                unsafe { ffi::ds_cuda_memset_async(self.ptr.cast(), 0, bytes, stream.raw()) },
                "memset_async",
            )?;
        }
        Ok(())
    }

    /// Borrows the read-only device pointer handed to kernels.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write device pointer handed to kernels.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Number of elements the buffer holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the buffer is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `Drop` runs exactly once and the HBM pointer is still owned by this buffer, so
            // no kernel can still reference the allocation we release here.
            unsafe {
                let _ = ffi::ds_cuda_free(self.ptr.cast());
            }
        }
    }
}

/// RAII buffer in Grace `LPDDR5x` coherent NVLink-C2C UVA pinned memory (`cudaHostAllocMapped`).
/// Directly accessible from both Grace Neoverse-V2 CPU cores AND GB300 SM103 GPU kernels!
pub struct UvaPinnedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: the buffer owns its pinned Grace allocation until `Drop`, and `T: Send` makes the
// elements transferable across threads without aliasing a host `&mut`.
unsafe impl<T: Copy + Send> Send for UvaPinnedBuf<T> {}
// SAFETY: shared access only hands the UVA address to kernels or borrows a read-only slice; the
// deterministic `ptr`/`len` words are all a shared reference exposes.
unsafe impl<T: Copy + Sync> Sync for UvaPinnedBuf<T> {}

impl<T: Copy> std::fmt::Debug for UvaPinnedBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvaPinnedBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> UvaPinnedBuf<T> {
    /// Allocates `len` elements of ATS-coherent Grace memory (uninitialised bytes).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when CUDA cannot pin the page range.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("UvaPinnedBuf size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(
                // SAFETY: `raw` is a stack local the driver only writes on success.
                unsafe { ffi::ds_cuda_malloc_uva_pinned(&raw mut raw, bytes) },
                "cudaHostAllocMapped",
            )?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    /// Allocates pinned Grace memory and copies `src` straight into it (both CPUs and the GPU see it).
    ///
    /// # Errors
    ///
    /// Fails when the allocation faled.
    pub fn from_slice(src: &[T]) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(buf)
    }

    /// Borrows the read-only UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Treats the whole allocation as a read-only slice (the Grace CPU side of the buffer).
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: the allocation is owned by `self` for the borrow's lifetime and the length
            // matches it, so the slice covers exactly the pinned range.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Treats the whole allocation as a writeable slice (the Grace CPU side of the buffer).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` proves exclusive access for the borrow, so no other slice of this
            // pinned range can exist at the same time.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements the buffer holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the buffer is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaPinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `Drop` runs exactly once and this buffer still owns the pinned range, so no
            // kernel and no Grace consumer can still reference the pages released here.
            unsafe {
                let _ = ffi::ds_cuda_free_uva_pinned(self.ptr.cast());
            }
        }
    }
}

/// RAII demand-paged Grace `LPDDR5x` buffer backed by anonymous `mmap` + `MADV_HUGEPAGE`.
/// Under `CUDA_DEVICE_MODALITY=ATS` on GB300, Grace CPU and SM103 GPU share unified ATS
/// hardware page tables over NVLink-C2C: reserving multi-GiB KV virtual address space takes
/// microseconds, consumes zero physical RAM until touched, and uses zero `HBM3e`.
pub struct UvaAtsBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    bytes: usize,
}

// SAFETY: the buffer owns its demand-paged Grace mapping until `Drop`, and `T: Send` makes the
// elements transferable across threads without aliasing a host `&mut`.
unsafe impl<T: Copy + Send> Send for UvaAtsBuf<T> {}
// SAFETY: shared access only hands the mapping address to kernels or borrows a read-only slice; a
// shared reference exposes nothing writeable.
unsafe impl<T: Copy + Sync> Sync for UvaAtsBuf<T> {}

impl<T: Copy> std::fmt::Debug for UvaAtsBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvaAtsBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> UvaAtsBuf<T> {
    /// Reservs `len` elements of demand-paged Grace address space (no physical page is faulted yet).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when the anonymous mapping could
    /// not be reserved.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("UvaAtsBuf size overflow"))?;
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid stack out-pointer; `ds_cuda_malloc_managed` reserves demand-paged
        // CUDA Unified Memory accessible from both host CPU and SM120 GPU without ATS hardware.
        let err = unsafe { ffi::ds_cuda_malloc_managed(&raw mut raw, bytes) };
        check_cuda(err, "ds_cuda_malloc_managed")?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            bytes,
        })
    }

    /// Advise an element sub-range `[elem_offset .. elem_offset + elem_count)` to prefer host RAM
    /// residency on SM120 UVM so long-context overflow tails do not evict hot VRAM pages.
    ///
    /// # Errors
    ///
    /// Fails when `cudaMemAdvise` returns a CUDA error.
    pub fn bind_range_node0(&self, elem_offset: usize, elem_count: usize) -> Result<usize> {
        if self.ptr.is_null() || elem_count == 0 || elem_offset >= self.len {
            return Ok(0);
        }
        let clamped_count = elem_count.min(self.len - elem_offset);
        let elem_sz = std::mem::size_of::<T>();
        // SAFETY: `sysconf` only reads this process' page size through a plain syscall.
        let page_sz = os_bytes(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096));
        let base_addr = dev_addr(self.ptr);
        let raw_start = base_addr + elem_offset * elem_sz;
        let raw_end = base_addr + (elem_offset + clamped_count) * elem_sz;
        let aligned_start = raw_start.div_ceil(page_sz) * page_sz;
        let aligned_end = (raw_end / page_sz) * page_sz;
        if aligned_end <= aligned_start {
            return Ok(0);
        }
        let bind_len = aligned_end - aligned_start;
        // SAFETY: `aligned_start..aligned_end` is a page-aligned sub-range inside our live managed
        // allocation.
        let ret = unsafe {
            ffi::ds_cuda_advise_cpu_preferred(page_addr(aligned_start), bind_len)
        };
        check_cuda(ret, "ds_cuda_advise_cpu_preferred")?;
        Ok(bind_len)
    }

    /// Compute a 64 KiB-aligned byte sub-range `[aligned_start, aligned_end)` for
    /// `cudaMemDiscardBatchAsync` covering `[elem_offset .. elem_offset + elem_count)` within
    /// the caller's dead-tail boundary `max_elem_end <= self.len`:
    /// - `aligned_start` is rounded UP to 64 KiB so live hot pages before `elem_offset` are
    ///   never touched.
    /// - `aligned_end` is rounded UP to 64 KiB and clamped DOWN to a 64 KiB boundary
    ///   `<= max_elem_end`, reclaiming any partial final 64 KiB page inside the dead tail while
    ///   guaranteeing adjacent live regions starting at `max_elem_end` are never touched.
    #[must_use]
    pub fn aligned_discard_span(
        &self,
        elem_offset: usize,
        elem_count: usize,
        max_elem_end: usize,
    ) -> Option<(*mut c_void, usize)> {
        if self.ptr.is_null() || elem_count == 0 {
            return None;
        }
        let hard_end_elems = max_elem_end.min(self.len);
        if elem_offset >= hard_end_elems {
            return None;
        }
        let clamped_count = elem_count.min(hard_end_elems - elem_offset);
        let elem_sz = std::mem::size_of::<T>();
        let gran: usize = 65_536; // 64 KiB UVM page granularity (multiple of 4 KiB OS page)
        let base_addr = dev_addr(self.ptr);
        let raw_start = base_addr.checked_add(elem_offset.checked_mul(elem_sz)?)?;
        let raw_end = base_addr.checked_add(
            elem_offset.checked_add(clamped_count)?.checked_mul(elem_sz)?,
        )?;
        let hard_end_addr = base_addr.checked_add(hard_end_elems.checked_mul(elem_sz)?)?;
        let hard_end_aligned = (hard_end_addr / gran) * gran;
        let aligned_start = raw_start.div_ceil(gran).checked_mul(gran)?;
        let aligned_end = raw_end
            .div_ceil(gran)
            .checked_mul(gran)?
            .min(hard_end_aligned);
        if aligned_end <= aligned_start {
            return None;
        }
        Some((page_addr(aligned_start), aligned_end - aligned_start))
    }

    /// Discard a batch of managed-memory byte spans in stream order (`cudaMemDiscardBatchAsync`),
    /// releasing backing GDDR7/host pages for dead KV regions without PCIe migration overhead.
    ///
    /// # Safety
    ///
    /// Every `(ptr, len)` span in `spans` must lie inside a live `cudaMallocManaged` allocation,
    /// and no kernel or host thread may concurrently access any byte of those spans while the
    /// discard executes on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when `cudaMemDiscardBatchAsync` returns a CUDA error.
    pub unsafe fn discard_batch_async(
        spans: &[(*mut c_void, usize)],
        stream: &CudaStream,
    ) -> Result<usize> {
        if spans.is_empty() {
            return Ok(0);
        }
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(spans.len());
        let mut sizes: Vec<usize> = Vec::with_capacity(spans.len());
        let mut total = 0usize;
        for &(p, sz) in spans {
            if !p.is_null() && sz > 0 {
                ptrs.push(p);
                sizes.push(sz);
                total = total.saturating_add(sz);
            }
        }
        if ptrs.is_empty() {
            return Ok(0);
        }
        // SAFETY: caller upholds live managed ranges and stream ordering; `stream` is non-NULL.
        let ret = unsafe {
            ffi::ds_cuda_discard_managed_batch(
                ptrs.as_mut_ptr(),
                sizes.as_mut_ptr(),
                ptrs.len(),
                stream.raw(),
            )
        };
        check_cuda(ret, "ds_cuda_discard_managed_batch")?;
        Ok(total)
    }

    /// Borrows the read-only UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Treats the whole demand-paged range as a read-only slice on the Grace CPU side.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: the mapping is owned by `self` for the borrow's lifetime and `len` matches it,
            // so the slice covers exactly the reserved range (touching it faults the pages in).
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Treats the whole demand-paged range as a writeable slice on the Grace CPU side.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` proves exclusive access for the borrow, so no other slice of this
            // mapping can exist at the same time.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements the mapping holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the mapping is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaAtsBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.bytes > 0 {
            // SAFETY: `Drop` runs exactly once on the live managed allocation we own.
            unsafe {
                let _ = ffi::ds_cuda_free_managed(self.ptr.cast());
            }
        }
    }
}

/// A [`BumpArena`] (`std::alloc::Allocator`) backed by coherent Grace-Blackwell NVLink-C2C UVA
/// pinned memory! Allocations from `&PinnedArena` (`Vec<u16, &BumpArena>`, etc.) can be written by
/// Grace CPU cores (e.g. Engram gather, `pos_ids`, `topk_idxs`) and passed directly to SM103 GPU kernels
/// with zero `cudaMemcpy`.
pub struct PinnedArena {
    arena: BumpArena,
    _backing: UvaPinnedBuf<u8>,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: the arena only hands out bump offsets into the pinned `_backing` mapping it owns, and a
// `PhantomData<*mut ()>` parenthetical keeps the type off the `Sync` path (a bump cursor is not
// safe to share). The backing page range stays pinned for the arena's whole lifetime.
unsafe impl Send for PinnedArena {}

impl std::fmt::Debug for PinnedArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedArena")
            .field("capacity", &self.arena.capacity())
            .field("used_bytes", &self.arena.used_bytes())
            .finish_non_exhaustive()
    }
}

impl PinnedArena {
    /// Creats a coherent Grace arena of at least `capacity_bytes` (rounded up to a 64 KiB page).
    ///
    /// # Errors
    ///
    /// Fails when the pinned Grace allocation faled, which is the only fallible step.
    pub fn new(capacity_bytes: usize) -> Result<Self> {
        let cap = capacity_bytes.max(64 * 1024).next_multiple_of(64 * 1024);
        let backing = UvaPinnedBuf::<u8>::alloc(cap)?;
        let base = NonNull::new(backing.ptr)
            .ok_or_else(|| anyhow::anyhow!("UVA pinned arena backing pointer is null"))?;
        // SAFETY: `backing` stays alive inside `self` and drops AFTER `arena` (field drop order).
        let arena = unsafe { BumpArena::from_raw_parts(base, cap) };
        Ok(Self {
            arena,
            _backing: backing,
            _not_sync: PhantomData,
        })
    }

    /// Resets the bump cursor in O(1), reuseing the same pinned Grace memory.
    #[inline]
    pub fn reset(&mut self) {
        self.arena.reset();
    }
}

impl Deref for PinnedArena {
    type Target = BumpArena;
    #[inline]
    fn deref(&self) -> &BumpArena {
        &self.arena
    }
}

impl DerefMut for PinnedArena {
    #[inline]
    fn deref_mut(&mut self) -> &mut BumpArena {
        &mut self.arena
    }
}

/// Unified GPU-readable weight pointer living in either GB300 `HBM3e` or Grace `LPDDR5x` NVLink-C2C UVA.
#[non_exhaustive]
pub enum TieredBuf<T: Copy> {
    /// Weight plane currently pinned in GB300 HBM.
    Hbm(DeviceBuf<T>),
    /// Weight plane currently staged in ATS-coherent Grace UVA.
    GraceUva(UvaPinnedBuf<T>),
}

impl<T: Copy> std::fmt::Debug for TieredBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hbm(b) => f
                .debug_struct("TieredBuf::Hbm")
                .field("ptr", &b.as_ptr())
                .field("len", &b.len())
                .finish_non_exhaustive(),
            Self::GraceUva(b) => f
                .debug_struct("TieredBuf::GraceUva")
                .field("ptr", &b.as_ptr())
                .field("len", &b.len())
                .finish_non_exhaustive(),
        }
    }
}

impl<T: Copy> TieredBuf<T> {
    /// Borrows the device pointer of the plane, whatever tier it lives in.
    #[inline]
    pub fn gpu_ptr(&self) -> *const T {
        match self {
            Self::Hbm(b) => b.as_ptr(),
            Self::GraceUva(b) => b.as_ptr(),
        }
    }

    /// Number of elements the plane holds.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Hbm(b) => b.len(),
            Self::GraceUva(b) => b.len(),
        }
    }

    /// Reports whether the plane is a zero-length placeholder.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reports whether the plane currently lives in HBM rather than Grace UVA.
    #[inline]
    pub fn is_hbm(&self) -> bool {
        matches!(self, Self::Hbm(_))
    }
}

/// Precompute DeepSeek-V4.1 `YaRN` `RoPE` interleaved `(cos, sin)` table `[max_pos, rope_dim]`.
pub fn precompute_yarn_cos_sin(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf(sh(2 * i) / sh(rope_dim)))
        .collect();
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            sh(rope_dim)
                * (sh(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(sh(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((sh(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut table = vec![0.0f32; max_pos * rope_dim];
    for pos in 0..max_pos {
        let row = &mut table[pos * rope_dim..(pos + 1) * rope_dim];
        for i in 0..half {
            let theta = sh(pos) * freqs[i];
            row[i * 2] = theta.cos();
            row[i * 2 + 1] = theta.sin();
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    // The bodies below spell kernel arguments as model shapes. These helpers keep the documented
    // `as` conversions of the test path in one place instead of on every launch line.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a test shape far below `i32::MAX`"
    )]
    #[expect(
        clippy::cast_possible_wrap,
        reason = "the value is a test shape far below `i32::MAX` on any pointer width"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-shape narrowing"
    )]
    #[inline]
    fn d32(v: usize) -> i32 {
        v as i32
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "the value came from `d32` of a non-negative test shape"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented round trip of a test-shape index"
    )]
    #[inline]
    fn uz(v: i32) -> usize {
        v as usize
    }
    #[expect(
        clippy::as_conversions,
        reason = "a `u32` token id or count always fits `usize` on this target"
    )]
    #[inline]
    fn z32(v: u32) -> usize {
        v as usize
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "test shapes and vocabularies stay below `f64`'s 2^52 mantissa"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented lossless test-shape widening"
    )]
    #[inline]
    fn f64_of(v: usize) -> f64 {
        v as f64
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a floored test sharpness inside the f32 range"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-sharpness narrowing"
    )]
    #[inline]
    fn nar32(v: f64) -> f32 {
        v as f32
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is a 24-bit shifted bit mask, exactly representable in f32"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented exact test-mask widening"
    )]
    #[inline]
    fn u32_sh(v: u32) -> f32 {
        v as f32
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is the top 24 bits of the test rg stream, inside f32's mantissa"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-rg widening"
    )]
    #[inline]
    fn u64_sh(v: u64) -> f32 {
        v as f32
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn gb300_rmsnorm_rope_sinkhorn_and_mxfp4_hbm_vs_uva() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        // 1. PinnedArena (NVLink-C2C UVA Allocator) + RMSNorm verification
        let mut pinned = PinnedArena::new(4 * 1024 * 1024).expect("pinned arena");
        let dim = 5120usize;
        let x_host: Vec<u16> = (0..dim)
            .map(|i| bf16::from_f32(((sh((i) % 17)) - 8.0) * 0.25).to_bits())
            .collect();
        let w_host: Vec<u16> = vec![bf16::from_f32(1.0).to_bits(); dim];
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let mut y_dev = DeviceBuf::<u16>::alloc(dim).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    y_dev.as_mut_ptr(),
                    1,
                    d32(dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "rmsnorm",
        )
        .unwrap();
        let mut y_out = vec![0u16; dim];
        y_dev.copy_to_host(&mut y_out, &stream).unwrap();
        stream.sync().unwrap();

        let mean_sq: f32 = x_host
            .iter()
            .map(|&b| {
                let v = bf16::from_bits(b).to_f32();
                v * v
            })
            .sum::<f32>()
            / sh(dim);
        let inv_rms = (mean_sq + 1e-20).sqrt().recip();
        for i in 0..16 {
            let expected = bf16::from_bits(x_host[i]).to_f32() * inv_rms;
            let got = bf16::from_bits(y_out[i]).to_f32();
            assert!((expected - got).abs() < 2e-2, "rmsnorm mismatch at {i}: {expected} vs {got}");
        }

        // 2. Hyper-Connections Sinkhorn-20 doubly-stochastic verification
        let hc_mult = 4usize;
        let mix_hc = 24usize;
        let hc_dim = hc_mult * dim;
        let x_hc_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); hc_dim], &stream).unwrap();
        let fn_dev = DeviceBuf::from_slice(&vec![0.01f32; mix_hc * hc_dim], &stream).unwrap();
        let sc_dev = DeviceBuf::from_slice(&[1.0f32, 1.0, 1.0], &stream).unwrap();
        let base_dev = DeviceBuf::from_slice(&vec![0.1f32; mix_hc], &stream).unwrap();
        let mut pre_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut post_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut comb_dev = DeviceBuf::<f32>::alloc(hc_mult * hc_mult).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_bf16(
                    x_hc_dev.as_ptr(),
                    fn_dev.as_ptr(),
                    sc_dev.as_ptr(),
                    base_dev.as_ptr(),
                    pre_dev.as_mut_ptr(),
                    post_dev.as_mut_ptr(),
                    comb_dev.as_mut_ptr(),
                    1,
                    d32(dim),
                    d32(hc_mult),
                    20,
                    1e-20,
                    1e-6,
                    stream.raw(),
                )
            },
            "hc_mixes_sinkhorn",
        )
        .unwrap();
        let mut comb = vec![0.0f32; 16];
        comb_dev.copy_to_host(&mut comb, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..4 {
            let rsum: f32 = (0..4).map(|c| comb[r * 4 + c]).sum();
            assert!((rsum - 1.0).abs() < 1e-3, "Sinkhorn row {r} sum = {rsum}");
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| comb[r * 4 + c]).sum();
            assert!((csum - 1.0).abs() < 1e-3, "Sinkhorn col {c} sum = {csum}");
        }

        // 3. MXFP4 GEMV verification from BOTH HBM3e and Grace C2C UVA PinnedArena!
        let n = 64usize;
        let k = 256usize;
        // Pack all FP4 nibbles as 0x22 -> each nibble is 0b0010 = 1.0
        let a_uva = pinned.alloc_slice_copy(&vec![bf16::from_f32(1.0).to_bits(); k]).unwrap();
        let b_host = vec![0x22u8; n * (k / 2)];
        // UE8M0 byte 127 => 2^(127-127) = 1.0
        let s_host = vec![127u8; n * (k / 32)];
        let b_uva = UvaPinnedBuf::from_slice(&b_host).unwrap();
        let s_uva = UvaPinnedBuf::from_slice(&s_host).unwrap();
        let mut c_dev = DeviceBuf::<u16>::alloc(n).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_uva.as_ptr(), // Grace C2C UVA activation!
                    b_uva.as_ptr(), // Grace C2C UVA MXFP4 weight!
                    s_uva.as_ptr(), // Grace C2C UVA UE8M0 scale!
                    c_dev.as_mut_ptr(),
                    1,
                    d32(n),
                    d32(k),
                    stream.raw(),
                )
            },
            "mxfp4_gemm_uva",
        )
        .unwrap();
        let mut c_out = vec![0u16; n];
        c_dev.copy_to_host(&mut c_out, &stream).unwrap();
        stream.sync().unwrap();
        for &v in &c_out {
            assert!((bf16::from_bits(v).to_f32() - sh(k)).abs() < 1e-1);
        }
        pinned.reset();

        // 4. Sparse MLA Attention verification (H=64, D=512, attn_sink)
        let heads = 64usize;
        let hd = 512usize;
        let q_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(0.0).to_bits(); heads * hd], &stream).unwrap();
        let kv_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(2.0).to_bits(); 4 * hd], &stream).unwrap();
        let sink_dev = DeviceBuf::from_slice(&vec![-100.0f32; heads], &stream).unwrap();
        let idxs_dev = DeviceBuf::from_slice(&[0i32, 1, 2, -1], &stream).unwrap();
        let mut o_dev = DeviceBuf::<u16>::alloc(heads * hd).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_sparse_mla_attn_bf16(
                    q_dev.as_ptr(),
                    kv_dev.as_ptr(),
                    sink_dev.as_ptr(),
                    idxs_dev.as_ptr(),
                    o_dev.as_mut_ptr(),
                    1,
                    d32(heads),
                    d32(hd),
                    4,
                    (sh(hd)).sqrt().recip(),
                    stream.raw(),
                )
            },
            "sparse_mla_attn",
        )
        .unwrap();
        let mut o_out = vec![0u16; heads * hd];
        o_dev.copy_to_host(&mut o_out, &stream).unwrap();
        stream.sync().unwrap();
        // With q=0 and sink=-100, uniform weights over 3 valid kv rows (all 2.0) => output == 2.0!
        assert!((bf16::from_bits(o_out[0]).to_f32() - 2.0).abs() < 1e-2);

        // 4b. Full-shape (H=64, D=512, topk=640) Tensor Core Split-KV FlashMLA parity vs FP32 CPU ref
        {
            let (h64, d512, topk640, kv_len) = (64usize, 512usize, 640usize, 700usize);
            let scale = (sh(d512)).sqrt().recip();
            let q_tc: Vec<u16> = (0..h64 * d512)
                .map(|i| bf16::from_f32((sh((i * 17 + 3) % 29) - 14.0) * 0.05).to_bits())
                .collect();
            let kv_tc: Vec<u16> = (0..kv_len * d512)
                .map(|i| bf16::from_f32((sh((i * 31 + 7) % 23) - 11.0) * 0.06).to_bits())
                .collect();
            let sink_tc: Vec<f32> = (0..h64).map(|h| -1.5 + (sh(h)) * 0.05).collect();
            let idxs_tc: Vec<i32> = (0..topk640)
                .map(|t| if t % 19 == 17 { -1 } else { d32((t * 7 + 5) % kv_len) })
                .collect();
            let q_tc_dev = DeviceBuf::from_slice(&q_tc, &stream).unwrap();
            let kv_tc_dev = DeviceBuf::from_slice(&kv_tc, &stream).unwrap();
            let sink_tc_dev = DeviceBuf::from_slice(&sink_tc, &stream).unwrap();
            let idxs_tc_dev = DeviceBuf::from_slice(&idxs_tc, &stream).unwrap();
            let mut o_tc_dev = DeviceBuf::<u16>::alloc(h64 * d512).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_sparse_mla_attn_bf16(
                        q_tc_dev.as_ptr(),
                        kv_tc_dev.as_ptr(),
                        sink_tc_dev.as_ptr(),
                        idxs_tc_dev.as_ptr(),
                        o_tc_dev.as_mut_ptr(),
                        1,
                        d32(h64),
                        d32(d512),
                        d32(topk640),
                        scale,
                        stream.raw(),
                    )
                },
                "sparse_mla_attn_tc_640",
            )
            .unwrap();
            let mut o_tc_out = vec![0u16; h64 * d512];
            o_tc_dev.copy_to_host(&mut o_tc_out, &stream).unwrap();
            stream.sync().unwrap();

            for &h in &[0usize, 15, 16, 31, 47, 63] {
                let mut scores = Vec::with_capacity(topk640);
                let mut max_s = -1e30f32;
                for &idx in &idxs_tc {
                    if idx < 0 {
                        scores.push(-1e30f32);
                        continue;
                    }
                    let mut dot = 0.0f32;
                    let q_off = h * d512;
                    let k_off = (uz(idx)) * d512;
                    for d in 0..d512 {
                        dot += bf16::from_bits(q_tc[q_off + d]).to_f32()
                            * bf16::from_bits(kv_tc[k_off + d]).to_f32();
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut denom = (sink_tc[h] - max_s).exp();
                let mut probs = vec![0.0f32; topk640];
                for (t, &sc) in scores.iter().enumerate() {
                    if idxs_tc[t] >= 0 {
                        let p = (sc - max_s).exp();
                        probs[t] = p;
                        denom += p;
                    }
                }
                let mut max_err = 0.0f32;
                for d in 0..d512 {
                    let mut ref_v = 0.0f32;
                    for (t, &idx) in idxs_tc.iter().enumerate() {
                        if idx >= 0 {
                            ref_v += probs[t] * bf16::from_bits(kv_tc[(uz(idx)) * d512 + d]).to_f32();
                        }
                    }
                    ref_v /= denom;
                    let got = bf16::from_bits(o_tc_out[h * d512 + d]).to_f32();
                    max_err = max_err.max((got - ref_v).abs());
                }
                assert!(
                    max_err < 2e-2,
                    "Tensor Core Split-KV FlashMLA head={h} max_err={max_err} exceeded tolerance"
                );
            }
        }

        // 5. Batched (M=8) FP8 + MXFP4 + Fused Routed MoE numerical accuracy vs FP32 CPU ref
        let (m8, n_inter, k_dim) = (8usize, 64usize, 128usize);
        let a_m8: Vec<u16> = (0..m8 * k_dim)
            .map(|i| bf16::from_f32(((sh((i) % 13)) - 6.0) * 0.1).to_bits())
            .collect();
        let a_m8_dev = DeviceBuf::from_slice(&a_m8, &stream).unwrap();
        // FP8 weights: 0x38 = 1.0 in E4M3FN, scale 127 = 2^0 = 1.0
        let b_fp8_dev = DeviceBuf::from_slice(&vec![0x38u8; n_inter * k_dim], &stream).unwrap();
        let s_fp8_dev = DeviceBuf::from_slice(&vec![127u8; (n_inter / 32) * (k_dim / 32)], &stream).unwrap();
        let mut c_fp8_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_fp8_block32_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_fp8_dev.as_ptr(),
                    c_fp8_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "fp8_m8_check",
        )
        .unwrap();
        let mut c_fp8_out = vec![0u16; m8 * n_inter];
        c_fp8_dev.copy_to_host(&mut c_fp8_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp8_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.25, "fp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }

        // MXFP4 M=8: 0x22 => (1.0, 1.0), scale 127 => 1.0
        let b_fp4_dev = DeviceBuf::from_slice(&vec![0x22u8; n_inter * (k_dim / 2)], &stream).unwrap();
        let s_fp4_dev = DeviceBuf::from_slice(&vec![127u8; n_inter * (k_dim / 32)], &stream).unwrap();
        let mut c_fp4_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_dev.as_ptr(),
                    c_fp4_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "mxfp4_m8_check",
        )
        .unwrap();
        let mut c_fp4_out = vec![0u16; m8 * n_inter];
        c_fp4_dev.copy_to_host(&mut c_fp4_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp4_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.25, "mxfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }

        // 6. SM103 cuBLASLt tcgen05 MXFP8 M=8 exact numerical accuracy check!
                   // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                   // the launch and are synced before any host read of their results.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init").unwrap();
                       // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                       // the launch and are synced before any host read of their results.
        let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_inter), d32(k_dim)) };
        let mut s_sw = DeviceBuf::<u8>::alloc(sw_bytes).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    s_fp8_dev.as_ptr(),
                    s_sw.as_mut_ptr(),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "swizzle_test",
        )
        .unwrap();
        let mut c_lt_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_sw.as_ptr(),
                    c_lt_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_mxfp8_m8_check",
        )
        .unwrap();
        let mut c_lt_out = vec![0u16; m8 * n_inter];
        c_lt_dev.copy_to_host(&mut c_lt_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_lt_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.5, "cublaslt mxfp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }

        // 7. SM103 cuBLASLt tcgen05 NVFP4 (lossless shifted UE8M0 -> UE4M3!) exact accuracy check!
                          // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                          // the launch and are synced before any host read of their results.
        let nv_sw_bytes = unsafe { ffi::ds_fp4_ue4m3_swizzled_scale_bytes(d32(n_inter), d32(k_dim)) };
        let mut s_fp4_sw = DeviceBuf::<u8>::alloc(nv_sw_bytes).unwrap();
        // UE8M0 = 123 => 2^(123-127) = 2^-4 = 0.0625 (right in DeepSeek-V4.1's [119..124] real range!)
        let s_fp4_real = DeviceBuf::from_slice(&vec![123u8; n_inter * (k_dim / 32)], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_swizzle_mxfp4_ue8m0_to_ue4m3(
                    s_fp4_real.as_ptr(),
                    s_fp4_sw.as_mut_ptr(),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "swizzle_nvfp4_test",
        )
        .unwrap();
        let mut c_nv_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_cublaslt_nvfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_sw.as_ptr(),
                    c_nv_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_nvfp4_m8_check",
        )
        .unwrap();
        let mut c_nv_out = vec![0u16; m8 * n_inter];
        c_nv_dev.copy_to_host(&mut c_nv_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum::<f32>()
                * 0.0625f32;
            let got = bf16::from_bits(c_nv_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.35, "cublaslt nvfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn gb300_deterministic_moe_m1_and_indexer_topk_above_512() {
        let _dev = Gb300Device::init().expect("GB300 SM103 ATS init");
        let stream = CudaStream::new().unwrap();

        // 1. M=1 routed MoE W2 deterministic accumulation (6 experts, caller-owned partial buffer).
        // Construct 6 experts whose per-row FP32 W2 contributions exhibit catastrophic cancellation
        // across sum orders: large +ve, tiny +ve, large -ve, tiny +ve, etc.
        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let a_host = vec![bf16::from_f32(1.0).to_bits(); hidden];
        let a_dev = DeviceBuf::from_slice(&a_host, &stream).unwrap();

        // FP4 E2M1 nibble 0x2 = +1.0, 0xA = -1.0; UE8M0 scale = 127 + exp.
        // Choose w1/w3 = +1.0 with UE8M0=115 (2^-12) so gate = up = 5120 * 2^-12 = 1.25 (below swiglu_limit=10).
        // Choose w2 nibbles & scales across the 6 experts to produce order-sensitive FP32 sums:
        let w2_specs: [(u8, u8, f32); 6] = [
            (0x22, 135, 1.0),  // +large
            (0x22, 113, 1.0),  // +tiny (lost when added to +large before -large cancels it!)
            (0xAA, 135, 1.0),  // -large
            (0x22, 113, 1.0),  // +tiny (preserved after cancellation!)
            (0x22, 115, 0.75), // +small
            (0x22, 113, 1.0),  // +tiny
        ];
        let mut w1_bufs = Vec::with_capacity(topk);
        let mut w1_scale_bufs = Vec::with_capacity(topk);
        let mut w2_bufs = Vec::with_capacity(topk);
        let mut w2_scale_bufs = Vec::with_capacity(topk);
        let mut w3_bufs = Vec::with_capacity(topk);
        let mut w3_scale_bufs = Vec::with_capacity(topk);
        let mut ptrs_host = Vec::with_capacity(topk);
        let mut wts_host = Vec::with_capacity(topk);
        for &(w2_byte, w2_sc, rw) in &w2_specs {
            let w1_h = vec![0x22u8; inter * (hidden / 2)];
            let w1_scale_h = vec![115u8; inter * (hidden / 32)];
            let w2_h = vec![w2_byte; hidden * (inter / 2)];
            let w2_scale_h = vec![w2_sc; hidden * (inter / 32)];
            let w3_h = vec![0x22u8; inter * (hidden / 2)];
            let w3_scale_h = vec![115u8; inter * (hidden / 32)];
            let w1 = DeviceBuf::from_slice(&w1_h, &stream).unwrap();
            let w1s = DeviceBuf::from_slice(&w1_scale_h, &stream).unwrap();
            let w2 = DeviceBuf::from_slice(&w2_h, &stream).unwrap();
            let w2s = DeviceBuf::from_slice(&w2_scale_h, &stream).unwrap();
            let w3 = DeviceBuf::from_slice(&w3_h, &stream).unwrap();
            let w3s = DeviceBuf::from_slice(&w3_scale_h, &stream).unwrap();
            stream.sync().unwrap();
            ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1.as_ptr(),
                w1_scale: w1s.as_ptr(),
                w2: w2.as_ptr(),
                w2_scale: w2s.as_ptr(),
                w3: w3.as_ptr(),
                w3_scale: w3s.as_ptr(),
                is_hbm: 1,
            });
            wts_host.push(rw);
            w1_bufs.push(w1);
            w1_scale_bufs.push(w1s);
            w2_bufs.push(w2);
            w2_scale_bufs.push(w2s);
            w3_bufs.push(w3);
            w3_scale_bufs.push(w3s);
        }
        let ptrs_dev = DeviceBuf::from_slice(&ptrs_host, &stream).unwrap();
        let idx_dev = DeviceBuf::from_slice(&[0i32, 1, 2, 3, 4, 5], &stream).unwrap();
        let wts_dev = DeviceBuf::from_slice(&wts_host, &stream).unwrap();
        let mut act_dev = DeviceBuf::<u16>::alloc(topk * inter).unwrap();
        let mut out_f32_dev = DeviceBuf::<f32>::alloc(hidden).unwrap();
        let mut partial_dev = DeviceBuf::<f32>::alloc(topk * hidden).unwrap();
        let mut group_ws_dev = DeviceBuf::<i32>::alloc(8192).unwrap();

        // Null partial buffer must fail cleanly with cudaErrorInvalidValue for M=1.
                      // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                      // the launch and are synced before any host read of their results.
        let null_rc = unsafe {
            ffi::ds_moe_grouped_mxfp4_forward(
                a_dev.as_ptr(),
                ptrs_dev.as_ptr(),
                idx_dev.as_ptr(),
                wts_dev.as_ptr(),
                act_dev.as_mut_ptr(),
                out_f32_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                group_ws_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                1,
                d32(topk),
                d32(topk),
                d32(hidden),
                d32(inter),
                10.0,
                stream.raw(),
            )
        };
        assert_ne!(null_rc, 0, "M=1 with null moe_w2_partial_f32 must return error");

        let mut first_out = vec![0.0f32; hidden];
        let mut cur_out = vec![0.0f32; hidden];
        let mut partial_host = vec![0.0f32; topk * hidden];
        for rep in 0..8 {
            out_f32_dev.zero_async(&stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        idx_dev.as_ptr(),
                        wts_dev.as_ptr(),
                        act_dev.as_mut_ptr(),
                        out_f32_dev.as_mut_ptr(),
                        partial_dev.as_mut_ptr(),
                        group_ws_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        1,
                        d32(topk),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "moe_m1_det",
            )
            .unwrap();
            out_f32_dev.copy_to_host(&mut cur_out, &stream).unwrap();
            if rep == 0 {
                partial_dev.copy_to_host(&mut partial_host, &stream).unwrap();
            }
            stream.sync().unwrap();
            if rep == 0 {
                first_out.copy_from_slice(&cur_out);
                // Verify the 6 partial contributions actually distinguish sum orders in FP32,
                // and that GPU output matches the exact fixed 0..topk sum bit-for-bit!
                let contribs: Vec<f32> = (0..topk).map(|s| partial_host[s * hidden]).collect();
                let fwd_sum: f32 = contribs.iter().copied().fold(0.0f32, |acc, v| acc + v);
                let alt_sum: f32 =
                    contribs[0] + contribs[2] + contribs[1] + contribs[3] + contribs[4] + contribs[5];
                assert_ne!(
                    fwd_sum.to_bits(),
                    alt_sum.to_bits(),
                    "test fixture must distinguish FP32 sum orders: contribs={contribs:?} fwd={fwd_sum} alt={alt_sum}"
                );
                for row in 0..hidden {
                    let expected = (0..topk)
                        .map(|s| partial_host[s * hidden + row])
                        .fold(0.0f32, |acc, v| acc + v);
                    assert_eq!(
                        first_out[row].to_bits(),
                        expected.to_bits(),
                        "M=1 MoE W2 row={row} did not match exact fixed-order 0..topk FP32 sum"
                    );
                }
            } else {
                for i in 0..hidden {
                    assert_eq!(
                        first_out[i].to_bits(),
                        cur_out[i].to_bits(),
                        "M=1 MoE W2 non-deterministic at rep={rep} row={i}"
                    );
                }
            }
        }

        // 2. Indexer exact ordered-FP32 top-512 selection vs independent CPU oracle.
        // Tests: (a) general pos=510/511/512/599, (b) [0, 2^-30, 1, ..., 1] dynamic-range counterexample,
        // (c) single-BF16-ULP gap around 1.0, (d) cutoff tie splitting (>512 ties), (e) all-equal 0.0 scores.
        let win = 128usize;
        let index_topk = 512usize;
        let max_comp = 640usize;
        let n_heads = 32usize;
        let head_dim = 128usize;
        let q_host = vec![bf16::from_f32(1.0).to_bits(); n_heads * head_dim];
        let w_host = vec![1.0f32; n_heads];
        let q_dev = DeviceBuf::from_slice(&q_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let slots_dev = DeviceBuf::from_slice(&[0i32], &stream).unwrap();
        let mut score_dev = DeviceBuf::<f32>::alloc(max_comp).unwrap();
        let mut topk_dev = DeviceBuf::<i32>::alloc(win + index_topk).unwrap();

        let score_to_key = |f: f32| -> u32 {
            if f.is_nan() {
                return 0;
            }
            let mut u = f.to_bits();
            if u == 0x8000_0000 {
                u = 0;
            }
            if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            }
        };

        let mut run_and_verify_indexer = |label: &str, k_vals: &[f32], pos: i32| {
            let comp_len = uz(pos + 1);
            assert!(k_vals.len() >= comp_len && comp_len <= max_comp);
            let mut k_host = vec![0u16; max_comp * head_dim];
            for t in 0..comp_len {
                let b = bf16::from_f32(k_vals[t]).to_bits();
                for j in 0..head_dim {
                    k_host[t * head_dim + j] = b;
                }
            }
            let k_dev = DeviceBuf::from_slice(&k_host, &stream).unwrap();
            let pos_dev = DeviceBuf::from_slice(&[pos], &stream).unwrap();
            let mut first_idxs = vec![0i32; win + index_topk];
            let mut cur_idxs = vec![0i32; win + index_topk];
            let mut gpu_scores = vec![0.0f32; max_comp];
            for rep in 0..4 {
                check_cuda(
                    // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                    // the launch and are synced before any host read of their results.
                    unsafe {
                        ffi::ds_indexer_score_topk_bf16(
                            q_dev.as_ptr(),
                            w_dev.as_ptr(),
                            k_dev.as_ptr(),
                            pos_dev.as_ptr(),
                            slots_dev.as_ptr(),
                            score_dev.as_mut_ptr(),
                            topk_dev.as_mut_ptr(),
                            1,
                            d32(win),
                            d32(index_topk),
                            1,
                            d32(max_comp),
                            d32(n_heads),
                            d32(head_dim),
                            stream.raw(),
                        )
                    },
                    "indexer_topk_det",
                )
                .unwrap();
                topk_dev.copy_to_host(&mut cur_idxs, &stream).unwrap();
                if rep == 0 {
                    score_dev.copy_to_host(&mut gpu_scores, &stream).unwrap();
                }
                stream.sync().unwrap();
                if rep == 0 {
                    first_idxs.copy_from_slice(&cur_idxs);
                } else {
                    assert_eq!(
                        first_idxs, cur_idxs,
                        "indexer topk non-deterministic in case={label} pos={pos} rep={rep}"
                    );
                }
            }
            let got = &first_idxs[win..win + index_topk];
            let expected: Vec<i32> = if comp_len <= index_topk {
                (0..index_topk)
                    .map(|t| if t < comp_len { d32(win + t) } else { -1 })
                    .collect()
            } else {
                // Independent CPU oracle on the exact GPU-computed FP32 scores:
                // sort by (ordered_key DESC, index ASC), take top index_topk, then sort index ASC.
                let mut pairs: Vec<(u32, usize)> = (0..comp_len)
                    .map(|t| (score_to_key(gpu_scores[t]), t))
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut sel: Vec<i32> = pairs[..index_topk]
                    .iter()
                    .map(|&(_, t)| d32(win + t))
                    .collect();
                sel.sort_unstable();
                sel
            };
            assert_eq!(
                got,
                expected.as_slice(),
                "indexer topk mismatch vs CPU oracle in case={label} pos={pos}"
            );
        };

        // Case (a): boundaries 510/511/512/599 with non-monotonic scores
        let general_k: Vec<f32> = (0..600)
            .map(|t| 0.1 + sh((t * 73 + 19) % 600) * 0.002)
            .collect();
        for &pos in &[510i32, 511, 512, 599] {
            run_and_verify_indexer("general", &general_k, pos);
        }

        // Case (b): exact dynamic-range counterexample [0.0, 2^-30, 1.0, ..., 1.0] (len=513)
        let mut tiny_k = vec![1.0f32; 513];
        tiny_k[0] = 0.0;
        tiny_k[1] = 2.0f32.powi(-30);
        run_and_verify_indexer("tiny_2e-30_vs_0", &tiny_k, 512);

        // Case (c): single-BF16-ULP gap around 1.0 (len=513)
        let one_bits = bf16::from_f32(1.0).to_bits();
        let mut ulp_k = vec![bf16::from_bits(one_bits + 2).to_f32(); 513];
        ulp_k[0] = bf16::from_bits(one_bits).to_f32();
        ulp_k[1] = bf16::from_bits(one_bits + 1).to_f32();
        run_and_verify_indexer("single_bf16_ulp", &ulp_k, 512);

        // Case (d): cutoff tie splitting (len=600: 500 > 0.5, 50 == 0.5, 50 < 0.5)
        let mut tie_k = vec![0.25f32; 600];
        for (t, tie) in tie_k.iter_mut().enumerate().take(500) {
            *tie = 1.0 + sh(t) * 0.01;
        }
        for tie in tie_k.iter_mut().take(550).skip(500) {
            *tie = 0.5;
        }
        run_and_verify_indexer("cutoff_tie_split", &tie_k, 599);

        // Case (e): all 600 identical 0.0 scores -> exact 0..512
        let zero_k = vec![0.0f32; 600];
        run_and_verify_indexer("all_zero_600", &zero_k, 599);
    }

    const VIS_HEADS: usize = 16;
    const VIS_HD: usize = 64;

    fn vis_env_list(name: &str, default: &str) -> Vec<i32> {
        std::env::var(name)
            .unwrap_or_else(|_| default.to_owned())
            .split(',')
            .filter_map(|t| t.trim().parse().ok())
            .collect()
    }

    /// Deterministic `[16, n, 64]` BF16 noise in `[-amp, amp]`.
    fn vis_noise(n: usize, salt: u64, amp: f32) -> Vec<u16> {
        let mut st = salt.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..VIS_HEADS * n * VIS_HD)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let u = u16::try_from(st >> 48).unwrap();
                bf16::from_f32((f32::from(u) / 32768.0 - 1.0) * amp).to_bits()
            })
            .collect()
    }

    /// Arm -1 is the scalar reference kernel, -2 the production launcher, >= 0 a variant of the new kernel.
    fn vis_sdpa_launch(
        arm: i32,
        qkv: &[DeviceBuf<u16>; 3],
        out: &mut DeviceBuf<u16>,
        n: usize,
        stream: &CudaStream,
    ) {
        let (q, k, v) = (qkv[0].as_ptr(), qkv[1].as_ptr(), qkv[2].as_ptr());
        let (o, n, h, s) = (out.as_mut_ptr(), d32(n), d32(VIS_HEADS), stream.raw());
        // SAFETY: the four buffers hold `16 * n * 64` BF16 values each and outlive the caller's sync.
        let rc = unsafe {
            match arm {
                -1 => ffi::ds_vision_sdpa_bidirectional_bf16_ref(q, k, v, o, n, h, 0.125, s),
                -2 => ffi::ds_vision_sdpa_bidirectional_bf16(q, k, v, o, n, h, 0.125, s),
                _ => ffi::ds_vision_sdpa_bidirectional_bf16_variant(q, k, v, o, n, h, 0.125, arm, s),
            }
        };
        check_cuda(rc, "vision sdpa").unwrap();
    }

    /// Exact attention in f64 for the query rows `rows`; result `[head][row][64]`.
    fn vis_sdpa_f64(q: &[u16], k: &[u16], v: &[u16], n: usize, rows: &[usize]) -> Vec<Vec<f64>> {
        let head_ref = |h: usize| -> Vec<f64> {
            let conv = |src: &[u16]| -> Vec<f64> {
                src[h * n * VIS_HD..(h + 1) * n * VIS_HD]
                    .iter()
                    .map(|b| bf16::from_bits(*b).to_f64())
                    .collect()
            };
            let (qf, kf, vf) = (conv(q), conv(k), conv(v));
            let mut res = Vec::with_capacity(rows.len() * VIS_HD);
            let mut score = vec![0.0f64; n];
            for &r in rows {
                let qr: &[f64; VIS_HD] = qf[r * VIS_HD..][..VIS_HD].try_into().unwrap();
                for (s, kr) in score.iter_mut().zip(kf.chunks_exact(VIS_HD)) {
                    let kr: &[f64; VIS_HD] = kr.try_into().unwrap();
                    let mut part = [0.0f64; 8];
                    for i in 0..VIS_HD {
                        part[i & 7] += qr[i] * kr[i];
                    }
                    *s = part.iter().sum::<f64>() * 0.125;
                }
                let mx = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut acc = [0.0f64; VIS_HD];
                let mut l = 0.0f64;
                for (s, vr) in score.iter().zip(vf.chunks_exact(VIS_HD)) {
                    let p = (s - mx).exp();
                    l += p;
                    let vr: &[f64; VIS_HD] = vr.try_into().unwrap();
                    for i in 0..VIS_HD {
                        acc[i] += p * vr[i];
                    }
                }
                res.extend(acc.iter().map(|a| a / l));
            }
            res
        };
        let mut out: Vec<Vec<f64>> = Vec::new();
        for lo in (0..VIS_HEADS).step_by(8) {
            std::thread::scope(|sc| {
                let hs: Vec<_> = (lo..lo + 8).map(|h| sc.spawn(move || head_ref(h))).collect();
                out.extend(hs.into_iter().map(|h| h.join().unwrap()));
            });
        }
        out
    }

    /// Prints one `VIS_ACC` line per arm: misrounded elements against the correctly rounded f64 result.
    fn vis_accuracy(label: &str, host: &[Vec<u16>; 3], n: usize, arms: &[i32], stream: &CudaStream) {
        let n_rows = usize::try_from(vis_env_list("KOPT_VIS_ROWS", "256")[0]).unwrap().min(n);
        // Evenly spaced rows that always include the first and the last one.
        let rows: Vec<usize> = (0..n_rows)
            .map(|i| if n_rows == 1 { 0 } else { i * (n - 1) / (n_rows - 1) })
            .collect();
        let want = vis_sdpa_f64(&host[0], &host[1], &host[2], n, &rows);
        let dev = [
            DeviceBuf::from_slice(&host[0], stream).unwrap(),
            DeviceBuf::from_slice(&host[1], stream).unwrap(),
            DeviceBuf::from_slice(&host[2], stream).unwrap(),
        ];
        let mut o_dev = DeviceBuf::<u16>::alloc(host[0].len()).unwrap();
        stream.sync().unwrap();
        // Sign-magnitude BF16 bits as a monotone integer, so a difference counts representable steps.
        let ord = |b: u16| -> i32 {
            let m = i32::from(b & 0x7FFF);
            if b & 0x8000 != 0 { -m } else { m }
        };
        for &arm in arms {
            vis_sdpa_launch(arm, &dev, &mut o_dev, n, stream);
            stream.sync().unwrap();
            let mut got = vec![0u16; host[0].len()];
            o_dev.copy_to_host(&mut got, stream).unwrap();
            stream.sync().unwrap();
            let (mut bad, mut total, mut max_steps, mut max_ulp) = (0usize, 0usize, 0i32, 0.0f64);
            let (mut se, mut sr, mut over1) = (0.0f64, 0.0f64, 0usize);
            // Largest excess over the unavoidable half ulp, in units of the RMS of its own 64-element row:
            // ulp counts explode on elements that cancel to nearly zero, this does not.
            let mut max_excess = 0.0f64;
            for (h, hw) in want.iter().enumerate() {
                for (ri, &r) in rows.iter().enumerate() {
                    let row = &hw[ri * VIS_HD..(ri + 1) * VIS_HD];
                    let rms = (row.iter().map(|x| x * x).sum::<f64>() / 64.0).sqrt();
                    for d in 0..VIS_HD {
                        let w = hw[ri * VIS_HD + d];
                        let g = got[(r * VIS_HEADS + h) * VIS_HD + d];
                        let wb = bf16::from_f64(w).to_bits();
                        let steps = (ord(g) - ord(wb)).abs();
                        total += 1;
                        bad += usize::from(steps != 0);
                        over1 += usize::from(steps > 1);
                        max_steps = max_steps.max(steps);
                        let gf = bf16::from_bits(g).to_f64();
                        assert!(gf.is_finite(), "{label} arm {arm}: non-finite output");
                        let ulp = 2.0f64.powi(i32::from((wb >> 7) & 0xFF).max(1) - 127 - 7);
                        max_ulp = max_ulp.max((gf - w).abs() / ulp);
                        max_excess = max_excess.max(((gf - w).abs() - 0.5 * ulp) / rms);
                        se += (gf - w) * (gf - w);
                        sr += w * w;
                    }
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let frac = bad as f64 / total as f64;
            println!(
                "VIS_ACC {label} n={n} rows={n_rows} arm={arm} misrounded={bad}/{total} frac={frac:.3e} max_steps={max_steps} over1={over1} max_err_ulp={max_ulp:.4} max_excess_per_rms={max_excess:.3e} rel_rms={:.4e}",
                (se / sr).sqrt()
            );
        }
    }

    /// Synthetic Q/K/V. `gain` scales Q; `gain > 1` also ties half of each query to one key, which gives the
    /// peaked attention a trained encoder has.
    fn vis_synth(n: usize, gain: f32) -> [Vec<u16>; 3] {
        let mut q = vis_noise(n, 1, gain);
        let k = vis_noise(n, 2, 1.0);
        let v = vis_noise(n, 3, 1.0);
        if gain > 1.0 {
            for h in 0..VIS_HEADS {
                for r in (0..n).step_by(2) {
                    let src = (h * n + (r * 7 + 3) % n) * VIS_HD;
                    let dst = (h * n + r) * VIS_HD;
                    for i in 0..VIS_HD {
                        let x = bf16::from_bits(q[dst + i]).to_f32() * 0.5
                            + bf16::from_bits(k[src + i]).to_f32() * gain * 0.5;
                        q[dst + i] = bf16::from_f32(x).to_bits();
                    }
                }
            }
        }
        [q, k, v]
    }

    /// Accuracy of the image encoder's attention, old kernel (arm -1) and new (arm -2), against f64.
    #[test]
    fn vis_sdpa_accuracy_synthetic() {
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let arms = vis_env_list("KOPT_VIS_ARMS", "-1,-2");
        for n in vis_env_list("KOPT_VIS_SDPA_N", "1,16,17,33,65,1600,4096,8748") {
            let n = usize::try_from(n).unwrap();
            for gain in [1.0f32, 4.0, 16.0] {
                vis_accuracy(&format!("synth_gain{gain}"), &vis_synth(n, gain), n, &arms, &stream);
            }
        }
    }

    /// The same check on every captured `/out/qkv_<nh>x<nw>_L<layer>.bin` (Q, K, V: `[16, N, 64]` LE u16).
    #[test]
    fn vis_sdpa_accuracy_real() {
        let mut files: Vec<_> = std::fs::read_dir("/out")
            .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        files.retain(|p| {
            p.file_name()
                .and_then(|f| f.to_str())
                .is_some_and(|f| f.starts_with("qkv_") && f.ends_with(".bin"))
        });
        files.sort();
        if files.is_empty() {
            println!("VIS_ACC no /out/qkv_*.bin files, skipped");
            return;
        }
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let arms = vis_env_list("KOPT_VIS_ARMS", "-1,-2");
        let filter = std::env::var("KOPT_VIS_FILE").unwrap_or_default();
        for p in files {
            let name = p.file_stem().unwrap().to_str().unwrap().to_owned();
            if !name.contains(&filter) {
                continue;
            }
            let raw: Vec<u16> = std::fs::read(&p)
                .unwrap()
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let len = raw.len() / 3;
            let n = len / (VIS_HEADS * VIS_HD);
            assert_eq!(raw.len(), 3 * n * VIS_HEADS * VIS_HD, "{name}: size");
            let host = [raw[..len].to_vec(), raw[len..2 * len].to_vec(), raw[2 * len..].to_vec()];
            vis_accuracy(&name, &host, n, &arms, &stream);
        }
    }

    /// Timing only: the image encoder's attention kernel alone, at the patch counts the live engine was
    /// measured at (2026-12-24, `ds-sm120-parity-audit/vision/RESULTS.md`). One call is one layer; an image
    /// runs 32 of them. Arms run interleaved; each arm is timed twice per round (`a`, `b`), so the
    /// difference between its two medians is the A-against-A spread. Asserts nothing about speed.
    #[test]
    fn vis_sdpa_kernel_timing() {
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let arms = vis_env_list("KOPT_VIS_ARMS", "-1,-2");
        let rounds = vis_env_list("KOPT_VIS_ROUNDS", "7")[0];
        let (mut regs, mut smem) = (0i32, 0i32);
        // SAFETY: both pointers are live stack slots.
        check_cuda(unsafe { ffi::ds_vision_sdpa_tc_regs(&raw mut regs, &raw mut smem) }, "attr").unwrap();
        println!("VIS_SDPA kernel regs_per_thread={regs} static_smem_bytes={smem}");
        for n in vis_env_list("KOPT_VIS_SDPA_N", "1600,4096,8296,8649,8748") {
            let n = usize::try_from(n).unwrap();
            let host = vis_synth(n, 4.0);
            let qkv = [
                DeviceBuf::from_slice(&host[0], &stream).unwrap(),
                DeviceBuf::from_slice(&host[1], &stream).unwrap(),
                DeviceBuf::from_slice(&host[2], &stream).unwrap(),
            ];
            let mut o_dev = DeviceBuf::<u16>::alloc(host[0].len()).unwrap();
            stream.sync().unwrap();
            for &arm in &arms {
                vis_sdpa_launch(arm, &qkv, &mut o_dev, n, &stream);
            }
            stream.sync().unwrap();
            let mut ms = vec![[Vec::new(), Vec::new()]; arms.len()];
            for _ in 0..rounds {
                for half in 0..2 {
                    for (slot, &arm) in ms.iter_mut().zip(&arms) {
                        let t = std::time::Instant::now();
                        vis_sdpa_launch(arm, &qkv, &mut o_dev, n, &stream);
                        stream.sync().unwrap();
                        slot[half].push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            for (slot, &arm) in ms.iter_mut().zip(&arms) {
                let med = |v: &mut Vec<f64>| -> f64 {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let (a, b) = (med(&mut slot[0]), med(&mut slot[1]));
                let mut all = [slot[0].as_slice(), slot[1].as_slice()].concat();
                let m = med(&mut all);
                println!(
                    "VIS_SDPA n={n} arm={arm} per_layer_ms median={m:.3} min={:.3} max={:.3} a_vs_a={:.3} x32_layers_ms={:.1}",
                    all[0],
                    all[all.len() - 1],
                    (a - b).abs(),
                    m * 32.0
                );
            }
        }
    }

    #[test]
    fn test_dspark_markov_pruned_argmax_bit_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 16_384usize;
        let rank = 256usize;

        let mut h_embed = vec![0u16; 4 * rank];
        for (i, slot) in h_embed.iter_mut().enumerate() {
            let v = (sh((i * 37 + 11) % 200) - 100.0) * 0.015;
            *slot = bf16::from_f32(v).to_bits();
        }
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (sh((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.01;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();
        let d_prev = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_base = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_ref = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_pruned = DeviceBuf::<u32>::alloc(1).unwrap();

        // Test peaked, near-tie (where markov flips winner!), flat-zero, and negative logits
        let cases: Vec<(&str, Vec<f32>)> = vec![
            ("peaked_flip", {
                let mut l = vec![-12.0f32; vocab];
                l[1234] = 10.0;
                l[7777] = 9.5;
                l[15000] = 9.8;
                l
            }),
            ("near_tie", (0..vocab).map(|v| sh((v * 29) % 100) * 0.01).collect()),
            ("all_zero", vec![0.0f32; vocab]),
            ("all_neg", (0..vocab).map(|v| -500.0 - sh((v * 13) % 50) * 0.1).collect()),
        ];

        for (name, logits) in cases {
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_base.as_ptr().cast_mut(),
                        1,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "base_argmax",
            )
            .unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        d_logits.as_ptr().cast_mut(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_prev.as_ptr(),
                        d_out_ref.as_ptr().cast_mut(),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_ref",
            )
            .unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_markov_pruned_argmax_f32(
                        d_logits.as_ptr(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_head_norm.as_ptr(),
                        d_prev.as_ptr(),
                        d_base.as_ptr(),
                        d_out_pruned.as_ptr().cast_mut(),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_pruned",
            )
            .unwrap();
            let mut ref_id = [0u32; 1];
            let mut pru_id = [0u32; 1];
            d_out_ref.copy_to_host(&mut ref_id, &stream).unwrap();
            d_out_pruned.copy_to_host(&mut pru_id, &stream).unwrap();
            assert_eq!(
                pru_id[0], ref_id[0],
                "pruned markov argmax mismatch in case={name}: got {} expected {}",
                pru_id[0], ref_id[0]
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn test_argmax_and_dspark_markov_invalid_logits_and_chained_oob_safety() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. ds_argmax_f32 two-stage (vocab >= 4096) & single-stage fallback (vocab < 4096):
        //    all-NaN and all-(-inf) must return INVALID_TOKEN_ID (never silently token 0),
        //    and valid values below -1e30f (e.g. -1e35f) must still return the true argmax.
        for vocab in [16_384usize, 512usize] {
            let d_out = DeviceBuf::<u32>::alloc(3).unwrap();
            let mut logits = vec![f32::NAN; 3 * vocab];
            // Row 0: all NaN -> INVALID_TOKEN_ID
            // Row 1: all -inf -> INVALID_TOKEN_ID
            for v in 0..vocab {
                logits[vocab + v] = f32::NEG_INFINITY;
            }
            // Row 2: all -2e35f except index 321 = -1e35f -> 321
            for v in 0..vocab {
                logits[2 * vocab + v] = -2.0e35f32;
            }
            logits[2 * vocab + 321] = -1.0e35f32;
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_out.as_ptr().cast_mut(),
                        3,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "argmax_invalid_cases",
            )
            .unwrap();
            let mut out = [0u32; 3];
            d_out.copy_to_host(&mut out, &stream).unwrap();
            assert_eq!(out[0], INVALID_TOKEN_ID, "vocab={vocab} all-NaN must return INVALID_TOKEN_ID");
            assert_eq!(out[1], INVALID_TOKEN_ID, "vocab={vocab} all--inf must return INVALID_TOKEN_ID");
            assert_eq!(out[2], 321, "vocab={vocab} very negative finite logits must return true argmax");
        }

        // 2. Chained 5-step ds_dspark_markov_add_argmax_f32 (mirrors record_dspark_draft):
        //    step 0 valid -> step 1 all-NaN emits 0xFFFFFFFF -> steps 2..4 read prev_tok=0xFFFFFFFF
        //    and MUST NOT dereference m_embed OOB (CUDA error 700) or corrupt done_counter!
        let vocab = 16_384usize;
        let rank = 256usize;
        let mut h_embed = vec![0u16; vocab * rank];
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (sh((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.005;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                h_embed[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();

        let mut chain_logits = vec![-10.0f32; 5 * vocab];
        chain_logits[1234] = 12.0; // step 0 valid winner
        for v in 0..vocab {
            chain_logits[vocab + v] = f32::NAN; // step 1 all-NaN -> emits INVALID_TOKEN_ID
        }
        chain_logits[2 * vocab + 55] = 12.0; // step 2 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[3 * vocab + 66] = 12.0; // step 3 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[4 * vocab + 77] = 12.0; // step 4 receives prev_tok = INVALID_TOKEN_ID
        let d_chain_logits = DeviceBuf::from_slice(&chain_logits, &stream).unwrap();
        let d_chain_ids = DeviceBuf::from_slice(&[2u32, 0, 0, 0, 0, 0], &stream).unwrap();

        for i in 0..5 {
            // SAFETY: the row starts `i` elements inside a logits buffer this test body owns.
            let row = unsafe { d_chain_logits.as_ptr().cast_mut().add(i * vocab) };
            // SAFETY: the previous-token word sits `i` words inside the same owned id buffer.
            let prev = unsafe { d_chain_ids.as_ptr().add(i) };
            // SAFETY: the output word sits `i + 1` words inside the same owned id buffer.
            let next = unsafe { d_chain_ids.as_ptr().cast_mut().add(i + 1) };
            check_cuda(
                // SAFETY: every pointer was just derived inside a buffer owned by this test body and
                // the whole chain is synced before any host read.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        row,
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        prev,
                        next,
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_chain_step",
            )
            .unwrap();
        }
        stream.sync().expect("chained markov with NaN step must not trigger CUDA error 700");
        let mut chain_out = [0u32; 6];
        d_chain_ids.copy_to_host(&mut chain_out, &stream).unwrap();
        assert_eq!(chain_out[1], 1234, "step 0 valid logits must pick 1234");
        assert_eq!(chain_out[2], INVALID_TOKEN_ID, "step 1 all-NaN must emit INVALID_TOKEN_ID");
        assert_eq!(chain_out[3], INVALID_TOKEN_ID, "step 2 with prev_tok=INVALID must propagate INVALID_TOKEN_ID");
        assert_eq!(chain_out[4], INVALID_TOKEN_ID, "step 3 with prev_tok=INVALID must propagate INVALID_TOKEN_ID");
        assert_eq!(chain_out[5], INVALID_TOKEN_ID, "step 4 with prev_tok=INVALID must propagate INVALID_TOKEN_ID");

        // 3. Pruned Markov with invalid prev_tok and invalid v0 must also fail safely without OOB
        //    and leave done_counter clean for a subsequent healthy call.
        let d_bad_tok = DeviceBuf::from_slice(&[INVALID_TOKEN_ID], &stream).unwrap();
        let d_good_tok = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_pruned_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_bad_tok.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_pruned_bad_prev",
        )
        .unwrap();
        let mut p_out = [0u32; 1];
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(p_out[0], INVALID_TOKEN_ID, "pruned markov bad prev_tok must return INVALID_TOKEN_ID");

        // Follow-up healthy call proves done_counter was not corrupted by early exits.
        let d_base = DeviceBuf::from_slice(&[1234u32], &stream).unwrap();
        let d_ref_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_add_argmax_f32(
                    d_chain_logits.as_ptr().cast_mut(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_ref_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_followup_ref",
        )
        .unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_base.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_followup_pruned",
        )
        .unwrap();
        let mut r_out = [0u32; 1];
        d_ref_out.copy_to_host(&mut r_out, &stream).unwrap();
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(r_out[0], 1234);
        assert_eq!(p_out[0], 1234);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn test_uva_ats_and_two_level_indexer_candidates_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. Verify demand-paged ATS Grace memory (UvaAtsBuf) works seamlessly with SM103 GPU
        //    kernels, ds_cuda_memcpy_default, and CUDA Graph capture/replay!
        let n_comp = 24_005usize; // > 2048 * 8 = 16,384 (exercises two-level candidate filtering + partial last block!)
        let max_comp_len = 32_768usize;
        let max_cand_blocks = max_comp_len / 8;
        let cand_topk_blocks = 2_048usize;
        let index_topk = 512usize;
        let window_size = 128usize;
        let ring_cap = 256usize;
        let d_idx = 128usize;
        let n_heads = 32usize;

        // Allocate 2 slots of ATS-backed index_k [2, max_comp_len, 128]
        let mut ats_index_k = UvaAtsBuf::<u16>::alloc(2 * max_comp_len * d_idx).expect("UvaAtsBuf");
        let slot = 1usize;
        let mut k_scalar = vec![0.0f32; n_comp];
        {
            let slice = ats_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Deterministic varied signal with strong peaks scattered across blocks 0..3000
                // plus weak values in the partial last block (block 3000 = [24000..24005])
                let v = if t >= 24_000 {
                    0.001f32
                } else if t % 17 == 3 {
                    3.0 + sh((t * 31) % 97) * 0.02
                } else {
                    sh((t * 13 + 5) % 200) * 0.01
                };
                let b = bf16::from_f32(v);
                k_scalar[t] = b.to_f32();
                slice[base_slot + t * d_idx] = b.to_bits();
            }
        }

        // Verify ds_cuda_memcpy_default from ATS -> UvaPinnedBuf round-trip
        let mut copy_dst = UvaPinnedBuf::<u16>::alloc(d_idx).unwrap();
        // SAFETY: the source word sits inside the ATS index cache this test body owns and fills.
        let src = unsafe { ats_index_k.as_ptr().add((slot * max_comp_len + 1234) * d_idx).cast() };
        check_cuda(
            // SAFETY: both ranges are owned by this test body and the stream is synced before the
            // host reads the copy back.
            unsafe {
                ffi::ds_cuda_memcpy_default(
                    copy_dst.as_mut_ptr().cast(),
                    src,
                    d_idx * 2,
                    stream.raw(),
                )
            },
            "memcpy_default_ats",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            copy_dst.as_slice()[0],
            ats_index_k.as_slice()[(slot * max_comp_len + 1234) * d_idx]
        );

        // Layer-20 query q20: head 0 has dim0 = 1.0, weight[0] = 64.0 (so score20[t] == k_scalar[t])
        // Layer-24 query q24: head 0 has dim0 = 1.0, head 1 has dim0 = 2.0 -> different weights/scores!
        let mut q20 = vec![0u16; n_heads * d_idx];
        q20[0] = bf16::from_f32(1.0).to_bits();
        let mut w20 = vec![0.0f32; n_heads];
        w20[0] = 64.0;

        // For Layer 24, also put a dim1 signal so Layer 24's ranking differs from Layer 20's!
        let mut k_dim1 = vec![0.0f32; n_comp];
        {
            let slice = ats_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Make partial last block (24000..24005) have HUGE dim1 score so we verify last-block pinning!
                let v1 = if t >= 24_000 {
                    100.0f32
                } else {
                    sh((t * 53 + 11) % 300) * 0.02
                };
                let b1 = bf16::from_f32(v1);
                k_dim1[t] = b1.to_f32();
                slice[base_slot + t * d_idx + 1] = b1.to_bits();
            }
        }
        let mut q24 = vec![0u16; n_heads * d_idx];
        q24[1] = bf16::from_f32(1.0).to_bits(); // head 0 reads dim 1!
        let mut w24 = vec![0.0f32; n_heads];
        w24[0] = 64.0;

        let d_q20 = DeviceBuf::from_slice(&q20, &stream).unwrap();
        let d_score_w20 = DeviceBuf::from_slice(&w20, &stream).unwrap();
        let d_q24 = DeviceBuf::from_slice(&q24, &stream).unwrap();
        let d_score_w24 = DeviceBuf::from_slice(&w24, &stream).unwrap();
        let d_pos = DeviceBuf::from_slice(&[(d32(n_comp - 1))], &stream).unwrap();
        let d_slot = DeviceBuf::from_slice(&[d32(slot)], &stream).unwrap();
        let d_scores = DeviceBuf::<f32>::alloc(max_comp_len).unwrap();
        let d_blk_scores = DeviceBuf::<f32>::alloc(max_cand_blocks).unwrap();
        let d_cand_blocks = DeviceBuf::<i32>::alloc(cand_topk_blocks).unwrap();
        let d_out20 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();
        let d_out24 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();

        // Capture & replay BOTH Level-1 (Layer 20) and Level-2 (Layer 24) inside a CUDA Graph over UvaAtsBuf!
        let record_both = |st: &CudaStream| -> Result<()> {
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q20.as_ptr(),
                        d_score_w20.as_ptr(),
                        ats_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out20.as_ptr().cast_mut(),
                        1,
                        d32(window_size),
                        d32(ring_cap),
                        d32(index_topk),
                        1,
                        d32(max_comp_len),
                        d32(max_cand_blocks),
                        d32(cand_topk_blocks),
                        8,
                        1, // cand_mode=1 (Layer 20 candidate source)
                        d32(n_heads),
                        d32(d_idx),
                        st.raw(),
                    )
                },
                "indexer_l20",
            )?;
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q24.as_ptr(),
                        d_score_w24.as_ptr(),
                        ats_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out24.as_ptr().cast_mut(),
                        1,
                        d32(window_size),
                        d32(ring_cap),
                        d32(index_topk),
                        1,
                        d32(max_comp_len),
                        d32(max_cand_blocks),
                        d32(cand_topk_blocks),
                        8,
                        2, // cand_mode=2 (Layer 24 candidate consumer)
                        d32(n_heads),
                        d32(d_idx),
                        st.raw(),
                    )
                },
                "indexer_l24",
            )?;
            Ok(())
        };
        let graph = CudaGraphExec::capture(&stream, record_both).expect("capture ATS indexer graph");
        graph.launch(&stream).expect("launch ATS indexer graph");
        stream.sync().expect("sync ATS indexer graph");

        let mut got_cands = vec![0i32; cand_topk_blocks];
        let mut got_out24 = vec![0i32; window_size + index_topk];
        d_cand_blocks.copy_to_host(&mut got_cands, &stream).unwrap();
        d_out24.copy_to_host(&mut got_out24, &stream).unwrap();

        // Exact CPU reference matching inference/model.py:select_candidate_blocks + masked_fill + topk
        let num_blocks = n_comp.div_ceil(8);
        let last_blk = (n_comp - 1) / 8;
        let mut blk_pairs: Vec<(f32, usize)> = (0..num_blocks)
            .map(|b| {
                if b == last_blk {
                    (f32::INFINITY, b)
                } else {
                    let s = b * 8;
                    let e = (s + 8).min(n_comp);
                    let mx = k_scalar[s..e]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    (mx, b)
                }
            })
            .collect();
        blk_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_cands: Vec<i32> = blk_pairs[..cand_topk_blocks]
            .iter()
            .map(|&(_, b)| d32(b))
            .collect();
        exp_cands.sort_unstable();
        assert_eq!(got_cands, exp_cands, "Layer 20 candidate blocks must match model.py bit-for-bit");
        assert!(
            got_cands.contains(&(d32(last_blk))),
            "partial last block {last_blk} must be pinned into candidates"
        );

        let mut l24_pairs: Vec<(f32, i32)> = Vec::with_capacity(cand_topk_blocks * 8);
        for &b in &exp_cands {
            let s = (uz(b)) * 8;
            let e = (s + 8).min(n_comp);
            for (t, &kv) in k_dim1.iter().enumerate().take(e).skip(s) {
                l24_pairs.push((kv, d32(t)));
            }
        }
        l24_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_top512: Vec<i32> = l24_pairs[..index_topk]
            .iter()
            .map(|&(_, t)| d32(ring_cap) + t)
            .collect();
        exp_top512.sort_unstable();
        assert_eq!(
            &got_out24[window_size..],
            &exp_top512[..],
            "Layer 24 two-level candidate top-512 must match model.py bit-for-bit"
        );
        // Verify all 5 positions of the pinned partial last block made top-512!
        for t in 24_000..24_005 {
            assert!(
                got_out24[window_size..].contains(&(d32(ring_cap) + t)),
                "pinned partial last block position {t} missing from Layer 24 top-512"
            );
        }
    }

    #[test]
    fn uva_ats_buf_bind_range_node0_works() {
        // 8 MiB demand-paged CUDA Managed buffer: advise trailing 7 MiB host-preferred.
        let n_elems = 4 * 1024 * 1024; // 8 MiB of u16
        let buf = UvaAtsBuf::<u16>::alloc(n_elems).expect("UvaAtsBuf::alloc");
        let hot_elems = 512 * 1024; // 1 MiB
        let bound = buf
            .bind_range_node0(hot_elems, n_elems - hot_elems)
            .expect("cudaMemAdvise(Host) must succeed on SM120");
        assert!(
            bound >= 6 * 1024 * 1024,
            "expected >= 6 MiB advised to Host, got {bound} bytes"
        );
    }

    #[test]
    fn uva_ats_buf_discard_batch_preserves_hot_prefix() {
        let _dev = Gb300Device::init().expect("CUDA device init");
        let stream = CudaStream::new().expect("CUDA stream");
        // 8 MiB managed buffer: 1 MiB hot prefix + 7 MiB discardable tail.
        let n_elems = 4 * 1024 * 1024;
        let hot_elems = 512 * 1024;
        let mut buf = UvaAtsBuf::<u16>::alloc(n_elems).expect("UvaAtsBuf::alloc");
        buf.as_mut_slice()[..hot_elems].fill(0x1234);
        buf.as_mut_slice()[hot_elems..].fill(0x5678);
        let span = buf
            .aligned_discard_span(hot_elems, n_elems - hot_elems, n_elems)
            .expect("aligned_discard_span must produce a valid span");
        let spans = [span];
        // SAFETY: `span` is inside live `buf` and nothing accesses it concurrently.
        let discarded = unsafe { UvaAtsBuf::<u16>::discard_batch_async(&spans, &stream) }
            .expect("cudaMemDiscardBatchAsync must succeed on SM120");
        stream.sync().expect("stream sync after discard");
        assert!(
            discarded >= 6 * 1024 * 1024,
            "expected >= 6 MiB discarded, got {discarded} bytes"
        );
        // Hot prefix must remain bit-exact and untouched.
        assert!(
            buf.as_slice()[..hot_elems].iter().all(|&v| v == 0x1234),
            "hot prefix corrupted by tail discard"
        );
    }

    static P2P_4GPU_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_p2p_4gpu_allreduce_oneshot_twoshot_and_cudagraph() {
        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            // Skip cleanly when invoked with single-GPU CUDA_VISIBLE_DEVICES.
            return;
        }
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init across 4x RTX PRO 6000");

        // Test both One-Shot decode shapes (B=1: 5120 BF16 = 10 KB, B=6: 30720 BF16 = 60 KB)
        // and Two-Shot prefill shape (M=64: 327680 BF16 = 640 KB), plus F32 AllReduce!
        for &(label, n_elems) in &[
            ("oneshot_b1_10kb", 5_120usize),
            ("twoshot_b6_60kb", 6 * 5_120usize),
            ("sync_b16_160kb", 16 * 5_120usize),
            ("sync_m64_640kb", 64 * 5_120usize),
            ("sync_m512_5mb", 512 * 5_120usize),
            ("sync_m4096_40mb", 4096 * 5_120usize),
        ] {
            let mut in_bufs = Vec::with_capacity(4);
            let mut out_bufs = Vec::with_capacity(4);
            let mut streams = Vec::with_capacity(4);
            let mut host_inputs: Vec<Vec<u16>> = Vec::with_capacity(4);
            for rank in 0..4usize {
                check_cuda(
                    // SAFETY: valid device ordinal 0..4.
                    unsafe { ffi::ds_cuda_set_device(d32(rank)) },
                    "set_device",
                )
                .unwrap();
                let st = CudaStream::new().unwrap();
                let h: Vec<u16> = (0..n_elems)
                    .map(|i| {
                        let v = ((i % 29) as f32 - 14.0) * 0.125 + (rank as f32 + 1.0) * 0.5;
                        bf16::from_f32(v).to_bits()
                    })
                    .collect();
                in_bufs.push(DeviceBuf::from_slice(&h, &st).unwrap());
                out_bufs.push(DeviceBuf::<u16>::alloc(n_elems).unwrap());
                st.sync().unwrap();
                streams.push(st);
                host_inputs.push(h);
            }

            // Expected bit-exact FP32 sum in strict rank order 0 + 1 + 2 + 3 -> BF16
            let expected: Vec<u16> = (0..n_elems)
                .map(|i| {
                    let mut acc = 0.0f32;
                    for h in &host_inputs {
                        acc += bf16::from_bits(h[i]).to_f32();
                    }
                    bf16::from_f32(acc).to_bits()
                })
                .collect();

            // Launch simultaneously across all 4 GPUs (warmup + 100 timed iters via CUDA Graph!)
            let mut graphs = Vec::with_capacity(4);
            for rank in 0..4usize {
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device").unwrap();
                let g = CudaGraphExec::capture(&streams[rank], |_| {
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                d32(rank),
                                in_bufs[rank].as_ptr(),
                                std::ptr::null(),
                                out_bufs[rank].as_mut_ptr(),
                                d32(n_elems),
                                streams[rank].raw(),
                            )
                        },
                        "p2p_allreduce_bf16",
                    )
                })
                .expect("capture p2p graph");
                graphs.push(g);
            }
            // Warmup 10 graph replays
            for _ in 0..10 {
                for rank in 0..4usize {
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device").unwrap();
                    graphs[rank].launch(&streams[rank]).unwrap();
                }
            }
            for rank in 0..4usize {
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device").unwrap();
                streams[rank].sync().unwrap();
            }

            // Timed 100 graph replays
            let iters = 100usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                for rank in 0..4usize {
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device").unwrap();
                    graphs[rank].launch(&streams[rank]).unwrap();
                }
            }
            for rank in 0..4usize {
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device").unwrap();
                streams[rank].sync().unwrap();
            }
            let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            eprintln!("P2P 4-GPU {label} (n={n_elems} BF16, CUDA-Graph): {avg_us:.2} us/call");

            // Verify 100% BIT-EXACT equality across ALL 4 GPUs and CPU oracle!
            for rank in 0..4usize {
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device").unwrap();
                let mut got = vec![0u16; n_elems];
                out_bufs[rank].copy_to_host(&mut got, &streams[rank]).unwrap();
                streams[rank].sync().unwrap();
                assert_eq!(
                    got, expected,
                    "P2P 4-GPU {label} rank={rank} mismatch vs exact rank-ordered FP32 oracle"
                );
            }
        }
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "restore_dev0").unwrap();
    }

    struct RestoreDev0;
    impl Drop for RestoreDev0 {
        fn drop(&mut self) {
            // SAFETY: device 0 is always present once `dev_count >= 4` is checked.
            let _ = unsafe { ffi::ds_cuda_set_device(0) };
        }
    }

    fn sync_all_ranks(streams: &[CudaStream]) {
        for (rank, st) in streams.iter().enumerate() {
            // SAFETY: `rank` is in `0..4`, matching `dev_count >= 4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            st.sync().expect("stream sync");
        }
    }

    fn time_4gpu_graphs(graphs: &[CudaGraphExec], streams: &[CudaStream], warmup: usize, iters: usize) -> f64 {
        for _ in 0..warmup {
            for rank in 0..graphs.len() {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                graphs[rank].launch(&streams[rank]).expect("warmup launch");
            }
        }
        sync_all_ranks(streams);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            for rank in 0..graphs.len() {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                graphs[rank].launch(&streams[rank]).expect("timed launch");
            }
        }
        sync_all_ranks(streams);
        t0.elapsed().as_secs_f64() * 1e6 / f64::from(u32::try_from(iters).expect("iters u32"))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeps setup, oracle, graph capture, and verification of both in-place BF16 and MoE-partials AllReduce together per batch size"
    )]
    fn run_p2p_4gpu_inplace_case(m: usize) {
        const HIDDEN: usize = 5_120;
        const TOPK: usize = 6;

        let n_elems = m * HIDDEN;
        let mut h_indices = vec![0i32; m * TOPK];
        for r in 0..m {
            for sk in 0..TOPK {
                h_indices[r * TOPK + sk] = d32((r * 17 + sk * 13 + 3) % 384);
            }
        }
        let mut h_shared_ranks: Vec<Vec<u16>> = Vec::with_capacity(4);
        let mut h_partials_ranks: Vec<Vec<f32>> = Vec::with_capacity(4);
        let mut d_shared = Vec::with_capacity(4);
        let mut d_buf = Vec::with_capacity(4);
        let mut d_partials = Vec::with_capacity(4);
        let mut d_indices = Vec::with_capacity(4);
        let mut streams = Vec::with_capacity(4);

        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let st = CudaStream::new().expect("create stream");
            let hs: Vec<u16> = (0..n_elems)
                .map(|i| {
                    let v = (sh(i % 31) - 15.0) * 0.0625 + (sh(rank) - 1.5) * 0.375;
                    bf16::from_f32(v).to_bits()
                })
                .collect();
            let hp: Vec<f32> = (0..m * TOPK * HIDDEN)
                .map(|i| {
                    let sk = (i / HIDDEN) % TOPK;
                    let col = i % HIDDEN;
                    (sh(col % 19) - 9.0) * 0.03125 * (1.0 + 0.1 * sh(sk))
                        + 0.05 * (sh(rank) + 1.0)
                })
                .collect();
            d_shared.push(DeviceBuf::from_slice(&hs, &st).expect("upload shared"));
            d_buf.push(DeviceBuf::from_slice(&hs, &st).expect("upload buf"));
            d_partials.push(DeviceBuf::from_slice(&hp, &st).expect("upload partials"));
            d_indices.push(DeviceBuf::from_slice(&h_indices, &st).expect("upload indices"));
            st.sync().expect("sync upload");
            streams.push(st);
            h_shared_ranks.push(hs);
            h_partials_ranks.push(hp);
        }

        // 1. In-place `ds_p2p_allreduce_bf16` (src == dst == d_buf) bit-exact oracle:
        let expected_bf16: Vec<u16> = (0..n_elems)
            .map(|i| {
                let mut acc = 0.0f32;
                for h in &h_shared_ranks {
                    acc += bf16::from_bits(h[i]).to_f32();
                }
                bf16::from_f32(acc).to_bits()
            })
            .collect();

        let mut graphs_bf16 = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let g = CudaGraphExec::capture(&streams[rank], |_| {
                check_cuda(
                    // SAFETY: `d_buf` and `d_shared` are non-overlapping `n_elems`-element buffers on `rank`.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            d_buf[rank].as_mut_ptr().cast(),
                            d_shared[rank].as_ptr().cast(),
                            n_elems * std::mem::size_of::<u16>(),
                            streams[rank].raw(),
                        )
                    },
                    "memcpy_d2d_bf16",
                )?;
                check_cuda(
                    // SAFETY: `d_buf` holds `n_elems` BF16 elements on `rank`, all 4 ranks launch in lockstep.
                    unsafe {
                        ffi::ds_p2p_allreduce_bf16(
                            d32(rank),
                            d_buf[rank].as_ptr(),
                            std::ptr::null(),
                            d_buf[rank].as_mut_ptr(),
                            d32(n_elems),
                            streams[rank].raw(),
                        )
                    },
                    "p2p_inplace_bf16",
                )
            })
            .expect("capture inplace bf16 graph");
            graphs_bf16.push(g);
        }
        let bf16_us = time_4gpu_graphs(&graphs_bf16, &streams, 20, 100);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let mut got = vec![0u16; n_elems];
            d_buf[rank].copy_to_host(&mut got, &streams[rank]).expect("d2h bf16");
            assert_eq!(got, expected_bf16, "in-place bf16 mismatch m={m} rank={rank}");
        }

        // 2. In-place `ds_p2p_allreduce_bf16_moe_partials` (shared == out == d_buf) bit-exact oracle:
        let mut rank_combined: Vec<Vec<u16>> = Vec::with_capacity(4);
        for rank in 0..4usize {
            let mut comb = vec![0u16; n_elems];
            for row in 0..m {
                for col in 0..HIDDEN {
                    let idx = row * HIDDEN + col;
                    let mut acc = bf16::from_bits(h_shared_ranks[rank][idx]).to_f32();
                    for sk in 0..TOPK {
                        let raw_e = h_indices[row * TOPK + sk];
                        if raw_e >= 0 && (uz(raw_e) % 4) == rank {
                            acc += h_partials_ranks[rank][(row * TOPK + sk) * HIDDEN + col];
                        }
                    }
                    comb[idx] = bf16::from_f32(acc).to_bits();
                }
            }
            rank_combined.push(comb);
        }
        let expected_moe: Vec<u16> = (0..n_elems)
            .map(|i| {
                let mut acc = 0.0f32;
                for rc in &rank_combined {
                    acc += bf16::from_bits(rc[i]).to_f32();
                }
                bf16::from_f32(acc).to_bits()
            })
            .collect();

        let mut graphs_moe = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let g = CudaGraphExec::capture(&streams[rank], |_| {
                check_cuda(
                    // SAFETY: `d_buf` and `d_shared` are non-overlapping `n_elems`-element buffers on `rank`.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            d_buf[rank].as_mut_ptr().cast(),
                            d_shared[rank].as_ptr().cast(),
                            n_elems * std::mem::size_of::<u16>(),
                            streams[rank].raw(),
                        )
                    },
                    "memcpy_d2d_moe",
                )?;
                check_cuda(
                    // SAFETY: all buffers are sized for `(m, HIDDEN, TOPK)` on `rank` and launched across 4 ranks.
                    unsafe {
                        ffi::ds_p2p_allreduce_bf16_moe_partials(
                            d32(rank),
                            d_buf[rank].as_ptr(),
                            d_partials[rank].as_ptr(),
                            d_indices[rank].as_ptr(),
                            d_buf[rank].as_mut_ptr(),
                            d32(m),
                            d32(HIDDEN),
                            d32(TOPK),
                            0,
                            streams[rank].raw(),
                        )
                    },
                    "p2p_inplace_moe_partials",
                )
            })
            .expect("capture inplace moe partials graph");
            graphs_moe.push(g);
        }
        let moe_us = time_4gpu_graphs(&graphs_moe, &streams, 20, 100);
        eprintln!(
            "P2P 4-GPU synced m={m:2} ({:3} KB): inplace_bf16={bf16_us:.2} us, inplace_moe_partials={moe_us:.2} us",
            n_elems * 2 / 1024
        );
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let mut got = vec![0u16; n_elems];
            d_buf[rank].copy_to_host(&mut got, &streams[rank]).expect("d2h moe");
            assert_eq!(got, expected_moe, "in-place moe_partials mismatch m={m} rank={rank}");
        }
    }

    #[test]
    fn test_p2p_4gpu_inplace_and_moe_partials_oneshot_vs_twoshot_exact() {
        const F32_ELEMS: usize = 5_120;

        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            return;
        }
        let _restore = RestoreDev0;
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init");

        // Sweeps One-Shot (m=1), Two-Shot SYNC_STEPS=false (m=2,5,6), and SYNC_STEPS=true (m=12).
        for &m in &[1usize, 2usize, 5usize, 6usize, 12usize] {
            run_p2p_4gpu_inplace_case(m);
        }

        // Also verify in-place `ds_p2p_allreduce_f32` at B=1 (5120 f32 = 20 KiB, Two-Shot under 12 KiB).
        let mut h_f32_ranks: Vec<Vec<f32>> = Vec::with_capacity(4);
        let mut d_f32 = Vec::with_capacity(4);
        let mut streams = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let st = CudaStream::new().expect("create f32 stream");
            let hf: Vec<f32> = (0..F32_ELEMS)
                .map(|i| (sh(i % 23) - 11.0) * 0.125 + (sh(rank) + 1.0) * 0.375)
                .collect();
            d_f32.push(DeviceBuf::from_slice(&hf, &st).expect("upload f32"));
            st.sync().expect("sync f32 upload");
            streams.push(st);
            h_f32_ranks.push(hf);
        }
        let expected_f32: Vec<f32> = (0..F32_ELEMS)
            .map(|i| {
                let mut acc = 0.0f32;
                for h in &h_f32_ranks {
                    acc += h[i];
                }
                acc
            })
            .collect();
        for rank in 0..4usize {
            check_cuda(
                // SAFETY: `rank` is in `0..4`.
                unsafe { ffi::ds_cuda_set_device(d32(rank)) },
                "set_device",
            )
            .expect("set_device");
            check_cuda(
                // SAFETY: `d_f32` holds `F32_ELEMS` floats on `rank`, all 4 ranks launch in lockstep.
                unsafe {
                    ffi::ds_p2p_allreduce_f32(
                        d32(rank),
                        d_f32[rank].as_ptr(),
                        d_f32[rank].as_mut_ptr(),
                        d32(F32_ELEMS),
                        streams[rank].raw(),
                    )
                },
                "p2p_inplace_f32_b1",
            )
            .expect("launch p2p_inplace_f32_b1");
        }
        sync_all_ranks(&streams);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let mut got = vec![0.0f32; F32_ELEMS];
            d_f32[rank].copy_to_host(&mut got, &streams[rank]).expect("d2h f32");
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "in-place f32 B=1 mismatch rank={rank}"
            );
        }
    }

    unsafe extern "C" {
        fn ds_moe_get_a_f16_ptr() -> *mut u16;
        fn ds_cublaslt_get_main_act_ptrs(out_fp8: *mut *mut u8, out_sf: *mut *mut u8);
        fn ds_cublaslt_get_aux_act_ptrs(out_fp8: *mut *mut u8, out_sf: *mut *mut u8);
    }

    struct ExtraActSnapshot {
        f16: Vec<u16>,
        fp8: Vec<u8>,
        sf: Vec<u8>,
    }

    fn zero_extra_act_buffers(b: usize, out_extra: i32, stream: &CudaStream) {
        const HIDDEN: usize = 5_120;
        const SF_BYTES: usize = 40 * 512; // 128-row tile x 160 col blocks (covers all b <= 32)
        let s = stream.raw();
        if out_extra == 1 || out_extra == 3 {
            // SAFETY: returns per-device persistent MoE FP16 scratch buffer (>= 64 * 6 * 5120 u16).
            let f16_ptr = unsafe { ds_moe_get_a_f16_ptr() };
            check_cuda(
                // SAFETY: `f16_ptr` is live device memory on active GPU for at least `b * HIDDEN` u16s.
                unsafe { ffi::ds_cuda_memset_async(f16_ptr.cast(), 0, b * HIDDEN * 2, s) },
                "zero_extra_f16",
            )
            .expect("zero extra f16");
        }
        if out_extra == 2 || out_extra == 3 {
            let mut fp8_ptr = std::ptr::null_mut();
            let mut sf_ptr = std::ptr::null_mut();
            if out_extra == 2 {
                // SAFETY: out pointers are stack locals; initializes per-device cuBLASLt main scratch.
                unsafe { ds_cublaslt_get_main_act_ptrs(&raw mut fp8_ptr, &raw mut sf_ptr) };
            } else {
                // SAFETY: out pointers are stack locals; initializes per-device cuBLASLt aux scratch.
                unsafe { ds_cublaslt_get_aux_act_ptrs(&raw mut fp8_ptr, &raw mut sf_ptr) };
            }
            check_cuda(
                // SAFETY: `fp8_ptr` is live device memory for at least `b * HIDDEN` bytes.
                unsafe { ffi::ds_cuda_memset_async(fp8_ptr.cast(), 0, b * HIDDEN, s) },
                "zero_extra_fp8",
            )
            .expect("zero extra fp8");
            check_cuda(
                // SAFETY: `sf_ptr` is live device memory for at least `SF_BYTES` scale bytes.
                unsafe { ffi::ds_cuda_memset_async(sf_ptr.cast(), 0, SF_BYTES, s) },
                "zero_extra_sf",
            )
            .expect("zero extra sf");
        }
    }

    fn read_extra_act_buffers(b: usize, out_extra: i32, stream: &CudaStream) -> ExtraActSnapshot {
        const HIDDEN: usize = 5_120;
        const SF_BYTES: usize = 40 * 512;
        let s = stream.raw();
        let mut snap = ExtraActSnapshot {
            f16: Vec::new(),
            fp8: Vec::new(),
            sf: Vec::new(),
        };
        if out_extra == 1 || out_extra == 3 {
            snap.f16.resize(b * HIDDEN, 0u16);
            // SAFETY: returns per-device persistent MoE FP16 scratch buffer.
            let f16_ptr = unsafe { ds_moe_get_a_f16_ptr() };
            check_cuda(
                // SAFETY: `snap.f16` and `f16_ptr` are valid for `b * HIDDEN * 2` bytes.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        snap.f16.as_mut_ptr().cast(),
                        f16_ptr.cast(),
                        b * HIDDEN * 2,
                        s,
                    )
                },
                "d2h_extra_f16",
            )
            .expect("d2h extra f16");
        }
        if out_extra == 2 || out_extra == 3 {
            snap.fp8.resize(b * HIDDEN, 0u8);
            snap.sf.resize(SF_BYTES, 0u8);
            let mut fp8_ptr = std::ptr::null_mut();
            let mut sf_ptr = std::ptr::null_mut();
            if out_extra == 2 {
                // SAFETY: out pointers are stack locals.
                unsafe { ds_cublaslt_get_main_act_ptrs(&raw mut fp8_ptr, &raw mut sf_ptr) };
            } else {
                // SAFETY: out pointers are stack locals.
                unsafe { ds_cublaslt_get_aux_act_ptrs(&raw mut fp8_ptr, &raw mut sf_ptr) };
            }
            check_cuda(
                // SAFETY: `snap.fp8` and `fp8_ptr` are valid for `b * HIDDEN` bytes.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        snap.fp8.as_mut_ptr().cast(),
                        fp8_ptr.cast(),
                        b * HIDDEN,
                        s,
                    )
                },
                "d2h_extra_fp8",
            )
            .expect("d2h extra fp8");
            check_cuda(
                // SAFETY: `snap.sf` and `sf_ptr` are valid for `SF_BYTES` bytes.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        snap.sf.as_mut_ptr().cast(),
                        sf_ptr.cast(),
                        SF_BYTES,
                        s,
                    )
                },
                "d2h_extra_sf",
            )
            .expect("d2h extra sf");
        }
        stream.sync().expect("sync extra snapshot");
        snap
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeps 4-GPU setup, bit-exact unfused-vs-fused verification across all out_extra modes, and synced CUDA-Graph benchmarking together per batch size"
    )]
    fn run_p2p_4gpu_fused_hc_5120_case(b: usize, topk: usize) {
        const HIDDEN: usize = 5_120;
        const HC_MULT: usize = 4;
        const EPS: f32 = 1e-6;

        let n_elems = b * HIDDEN;
        let n_hc = b * HC_MULT * HIDDEN;
        let mut h_indices = vec![0i32; b * topk];
        for r in 0..b {
            for sk in 0..topk {
                h_indices[r * topk + sk] = d32((r * 17 + sk * 13 + 3) % 384);
            }
        }
        let h_residual: Vec<u16> = (0..n_hc)
            .map(|i| bf16::from_f32((sh(i % 41) - 20.0) * 0.03125).to_bits())
            .collect();
        let h_post_mix: Vec<f32> = (0..b * HC_MULT)
            .map(|i| 0.4 + 0.15 * sh(i % 7))
            .collect();
        let h_comb_mix: Vec<f32> = (0..b * HC_MULT * HC_MULT)
            .map(|i| 0.12 + 0.03 * sh((i * 5 + 1) % 11))
            .collect();
        let h_next_pre_mix: Vec<f32> = (0..b * HC_MULT)
            .map(|i| 0.25 + 0.1 * sh((i * 3 + 2) % 9))
            .collect();
        let h_norm_weight: Vec<u16> = (0..HIDDEN)
            .map(|i| bf16::from_f32(0.75 + (sh(i % 23) - 11.0) * 0.05).to_bits())
            .collect();

        let mut streams = Vec::with_capacity(4);
        let mut d_in_bf16 = Vec::with_capacity(4);
        let mut d_sub_out = Vec::with_capacity(4);
        let mut d_partials = Vec::with_capacity(4);
        let mut d_indices = Vec::with_capacity(4);
        let mut d_residual = Vec::with_capacity(4);
        let mut d_post_mix = Vec::with_capacity(4);
        let mut d_comb_mix = Vec::with_capacity(4);
        let mut d_next_pre_mix = Vec::with_capacity(4);
        let mut d_norm_weight = Vec::with_capacity(4);
        let mut d_out_hc = Vec::with_capacity(4);
        let mut d_out_norm = Vec::with_capacity(4);

        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`, matching `dev_count >= 4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let st = CudaStream::new().expect("create stream");
            let h_in: Vec<u16> = (0..n_elems)
                .map(|i| {
                    let v = (sh(i % 31) - 15.0) * 0.0625 + (sh(rank) - 1.5) * 0.375;
                    bf16::from_f32(v).to_bits()
                })
                .collect();
            let h_part: Vec<f32> = (0..b * topk * HIDDEN)
                .map(|i| {
                    let sk = (i / HIDDEN) % topk;
                    let col = i % HIDDEN;
                    (sh(col % 19) - 9.0) * 0.03125 * (1.0 + 0.1 * sh(sk))
                        + 0.05 * (sh(rank) + 1.0)
                })
                .collect();
            d_in_bf16.push(DeviceBuf::from_slice(&h_in, &st).expect("upload in_bf16"));
            d_sub_out.push(DeviceBuf::<u16>::alloc(n_elems).expect("alloc sub_out"));
            d_partials.push(DeviceBuf::from_slice(&h_part, &st).expect("upload partials"));
            d_indices.push(DeviceBuf::from_slice(&h_indices, &st).expect("upload indices"));
            d_residual.push(DeviceBuf::from_slice(&h_residual, &st).expect("upload residual"));
            d_post_mix.push(DeviceBuf::from_slice(&h_post_mix, &st).expect("upload post_mix"));
            d_comb_mix.push(DeviceBuf::from_slice(&h_comb_mix, &st).expect("upload comb_mix"));
            d_next_pre_mix
                .push(DeviceBuf::from_slice(&h_next_pre_mix, &st).expect("upload next_pre_mix"));
            d_norm_weight
                .push(DeviceBuf::from_slice(&h_norm_weight, &st).expect("upload norm_weight"));
            d_out_hc.push(DeviceBuf::<u16>::alloc(n_hc).expect("alloc out_hc"));
            d_out_norm.push(DeviceBuf::<u16>::alloc(n_elems).expect("alloc out_norm"));
            // Eagerly initialize persistent extra-output buffers before any CUDA Graph capture.
            zero_extra_act_buffers(b, 2, &st);
            zero_extra_act_buffers(b, 3, &st);
            st.sync().expect("sync setup");
            streams.push(st);
        }

        // 1. Verify 100% BIT-EXACT equality across out_extra in [0, 1, 2, 3] for BOTH plain BF16 and MoE partials.
        let attn_extra = if b >= 2 { 3 } else { 0 };
        let moe_extra = if b >= 2 { 2 } else { 0 };
        let mut graph_ref_moe_hc = Vec::new();
        let mut graph_ref_moe_norm = Vec::new();
        for &is_moe in &[false, true] {
            let kind = if is_moe { "moe_partials" } else { "bf16" };
            for &out_extra in &[0i32, 1i32, 2i32, 3i32] {
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let s = streams[rank].raw();
                    check_cuda(
                        // SAFETY: `d_out_hc[rank]` has `n_hc` u16s on active GPU.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                d_out_hc[rank].as_mut_ptr().cast(),
                                0,
                                n_hc * 2,
                                s,
                            )
                        },
                        "zero_hc",
                    )
                    .expect("zero hc");
                    check_cuda(
                        // SAFETY: `d_out_norm[rank]` has `n_elems` u16s on active GPU.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                d_out_norm[rank].as_mut_ptr().cast(),
                                0,
                                n_elems * 2,
                                s,
                            )
                        },
                        "zero_norm",
                    )
                    .expect("zero norm");
                    zero_extra_act_buffers(b, out_extra, &streams[rank]);
                }
                // Launch P2P AllReduce across all 4 GPUs back-to-back before queuing another CUDA module
                // so CUDA lazy module loading on rank 0 can never block while rank 0 spins for peers!
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let s = streams[rank].raw();
                    if is_moe {
                        check_cuda(
                            // SAFETY: buffers sized for `(b, HIDDEN, topk)` on `rank`, 4 ranks lockstep.
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16_moe_partials(
                                    d32(rank),
                                    d_in_bf16[rank].as_ptr(),
                                    d_partials[rank].as_ptr(),
                                    d_indices[rank].as_ptr(),
                                    d_sub_out[rank].as_mut_ptr(),
                                    d32(b),
                                    d32(HIDDEN),
                                    d32(topk),
                                    0,
                                    s,
                                )
                            },
                            "unfused_p2p_moe",
                        )
                        .expect("unfused p2p moe");
                    } else {
                        check_cuda(
                            // SAFETY: buffers sized for `n_elems` on `rank`, 4 ranks lockstep.
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16(
                                    d32(rank),
                                    d_in_bf16[rank].as_ptr(),
                                    std::ptr::null(),
                                    d_sub_out[rank].as_mut_ptr(),
                                    d32(n_elems),
                                    s,
                                )
                            },
                            "unfused_p2p_bf16",
                        )
                        .expect("unfused p2p bf16");
                    }
                }
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let s = streams[rank].raw();
                    check_cuda(
                        // SAFETY: buffers sized for `(b, 5120, hc=4)` on `rank`.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                d_sub_out[rank].as_ptr(),
                                std::ptr::null_mut(),
                                d_residual[rank].as_ptr(),
                                d_post_mix[rank].as_ptr(),
                                d_comb_mix[rank].as_ptr(),
                                d_out_hc[rank].as_mut_ptr(),
                                d_next_pre_mix[rank].as_ptr(),
                                d_norm_weight[rank].as_ptr(),
                                d_out_norm[rank].as_mut_ptr(),
                                d32(b),
                                0,
                                0,
                                out_extra,
                                EPS,
                                s,
                            )
                        },
                        "unfused_hc_5120",
                    )
                    .expect("unfused hc 5120");
                }
                sync_all_ranks(&streams);

                let mut ref_hc = Vec::with_capacity(4);
                let mut ref_norm = Vec::with_capacity(4);
                let mut ref_extra = Vec::with_capacity(4);
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let mut hc = vec![0u16; n_hc];
                    let mut nm = vec![0u16; n_elems];
                    d_out_hc[rank]
                        .copy_to_host(&mut hc, &streams[rank])
                        .expect("d2h ref hc");
                    d_out_norm[rank]
                        .copy_to_host(&mut nm, &streams[rank])
                        .expect("d2h ref norm");
                    let ex = read_extra_act_buffers(b, out_extra, &streams[rank]);
                    ref_hc.push(hc);
                    ref_norm.push(nm);
                    ref_extra.push(ex);
                }

                // Now zero outputs and run the FUSED kernel across all 4 ranks back-to-back!
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let s = streams[rank].raw();
                    check_cuda(
                        // SAFETY: `d_out_hc[rank]` has `n_hc` u16s on active GPU.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                d_out_hc[rank].as_mut_ptr().cast(),
                                0,
                                n_hc * 2,
                                s,
                            )
                        },
                        "zero_hc_fused",
                    )
                    .expect("zero hc fused");
                    check_cuda(
                        // SAFETY: `d_out_norm[rank]` has `n_elems` u16s on active GPU.
                        unsafe {
                            ffi::ds_cuda_memset_async(
                                d_out_norm[rank].as_mut_ptr().cast(),
                                0,
                                n_elems * 2,
                                s,
                            )
                        },
                        "zero_norm_fused",
                    )
                    .expect("zero norm fused");
                    zero_extra_act_buffers(b, out_extra, &streams[rank]);
                }
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let s = streams[rank].raw();
                    if is_moe {
                        check_cuda(
                            // SAFETY: all buffers sized for `(b, 5120, hc=4, topk)` on `rank`, 4 ranks lockstep.
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                                    d32(rank),
                                    d_in_bf16[rank].as_ptr(),
                                    d_partials[rank].as_ptr(),
                                    d_indices[rank].as_ptr(),
                                    d_residual[rank].as_ptr(),
                                    d_post_mix[rank].as_ptr(),
                                    d_comb_mix[rank].as_ptr(),
                                    d_out_hc[rank].as_mut_ptr(),
                                    d_next_pre_mix[rank].as_ptr(),
                                    d_norm_weight[rank].as_ptr(),
                                    d_out_norm[rank].as_mut_ptr(),
                                    d32(b),
                                    d32(topk),
                                    0,
                                    out_extra,
                                    EPS,
                                    s,
                                )
                            },
                            "fused_p2p_moe_hc_5120",
                        )
                        .expect("fused p2p moe hc 5120");
                    } else {
                        check_cuda(
                            // SAFETY: all buffers sized for `(b, 5120, hc=4)` on `rank`, 4 ranks lockstep.
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16_hc_post_pre_rmsnorm_5120(
                                    d32(rank),
                                    d_in_bf16[rank].as_ptr(),
                                    d_residual[rank].as_ptr(),
                                    d_post_mix[rank].as_ptr(),
                                    d_comb_mix[rank].as_ptr(),
                                    d_out_hc[rank].as_mut_ptr(),
                                    d_next_pre_mix[rank].as_ptr(),
                                    d_norm_weight[rank].as_ptr(),
                                    d_out_norm[rank].as_mut_ptr(),
                                    d32(b),
                                    out_extra,
                                    EPS,
                                    s,
                                )
                            },
                            "fused_p2p_bf16_hc_5120",
                        )
                        .expect("fused p2p bf16 hc 5120");
                    }
                }
                sync_all_ranks(&streams);

                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    let mut hc = vec![0u16; n_hc];
                    let mut nm = vec![0u16; n_elems];
                    d_out_hc[rank]
                        .copy_to_host(&mut hc, &streams[rank])
                        .expect("d2h got hc");
                    d_out_norm[rank]
                        .copy_to_host(&mut nm, &streams[rank])
                        .expect("d2h got norm");
                    let ex = read_extra_act_buffers(b, out_extra, &streams[rank]);
                    assert_eq!(
                        hc, ref_hc[rank],
                        "out_hc bit-exact mismatch kind={kind} b={b} topk={topk} out_extra={out_extra} rank={rank}"
                    );
                    assert_eq!(
                        nm, ref_norm[rank],
                        "out_norm bit-exact mismatch kind={kind} b={b} topk={topk} out_extra={out_extra} rank={rank}"
                    );
                    assert_eq!(
                        ex.f16, ref_extra[rank].f16,
                        "out_f16 bit-exact mismatch kind={kind} b={b} topk={topk} out_extra={out_extra} rank={rank}"
                    );
                    assert_eq!(
                        ex.fp8, ref_extra[rank].fp8,
                        "out_fp8 bit-exact mismatch kind={kind} b={b} topk={topk} out_extra={out_extra} rank={rank}"
                    );
                    assert_eq!(
                        ex.sf, ref_extra[rank].sf,
                        "out_sf bit-exact mismatch kind={kind} b={b} topk={topk} out_extra={out_extra} rank={rank}"
                    );
                    assert_eq!(
                        hc, ref_hc[0],
                        "cross-rank out_hc mismatch kind={kind} b={b} out_extra={out_extra} rank={rank}"
                    );
                    assert_eq!(
                        nm, ref_norm[0],
                        "cross-rank out_norm mismatch kind={kind} b={b} out_extra={out_extra} rank={rank}"
                    );
                }
                if is_moe && out_extra == moe_extra {
                    graph_ref_moe_hc = ref_hc[0].clone();
                    graph_ref_moe_norm = ref_norm[0].clone();
                }
            }
        }

        // 2. Synced 4-GPU CUDA-Graph timing: unfused pair vs fused kernel!
        let mut g_unfused_bf16 = Vec::with_capacity(4);
        let mut g_fused_bf16 = Vec::with_capacity(4);
        let mut g_unfused_moe = Vec::with_capacity(4);
        let mut g_fused_moe = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            g_unfused_bf16.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: buffers sized for `n_elems` on `rank`.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                d32(rank),
                                d_in_bf16[rank].as_ptr(),
                                std::ptr::null(),
                                d_sub_out[rank].as_mut_ptr(),
                                d32(n_elems),
                                st.raw(),
                            )
                        },
                        "g_unfused_bf16_ar",
                    )?;
                    check_cuda(
                        // SAFETY: buffers sized for `(b, 5120, hc=4)` on `rank`.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                d_sub_out[rank].as_ptr(),
                                std::ptr::null_mut(),
                                d_residual[rank].as_ptr(),
                                d_post_mix[rank].as_ptr(),
                                d_comb_mix[rank].as_ptr(),
                                d_out_hc[rank].as_mut_ptr(),
                                d_next_pre_mix[rank].as_ptr(),
                                d_norm_weight[rank].as_ptr(),
                                d_out_norm[rank].as_mut_ptr(),
                                d32(b),
                                0,
                                0,
                                attn_extra,
                                EPS,
                                st.raw(),
                            )
                        },
                        "g_unfused_bf16_hc",
                    )
                })
                .expect("capture unfused bf16 graph"),
            );
            g_fused_bf16.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: buffers sized for `(b, 5120, hc=4)` on `rank`.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16_hc_post_pre_rmsnorm_5120(
                                d32(rank),
                                d_in_bf16[rank].as_ptr(),
                                d_residual[rank].as_ptr(),
                                d_post_mix[rank].as_ptr(),
                                d_comb_mix[rank].as_ptr(),
                                d_out_hc[rank].as_mut_ptr(),
                                d_next_pre_mix[rank].as_ptr(),
                                d_norm_weight[rank].as_ptr(),
                                d_out_norm[rank].as_mut_ptr(),
                                d32(b),
                                attn_extra,
                                EPS,
                                st.raw(),
                            )
                        },
                        "g_fused_bf16",
                    )
                })
                .expect("capture fused bf16 graph"),
            );
            g_unfused_moe.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: buffers sized for `(b, HIDDEN, topk)` on `rank`.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16_moe_partials(
                                d32(rank),
                                d_in_bf16[rank].as_ptr(),
                                d_partials[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_sub_out[rank].as_mut_ptr(),
                                d32(b),
                                d32(HIDDEN),
                                d32(topk),
                                0,
                                st.raw(),
                            )
                        },
                        "g_unfused_moe_ar",
                    )?;
                    check_cuda(
                        // SAFETY: buffers sized for `(b, 5120, hc=4)` on `rank`.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                d_sub_out[rank].as_ptr(),
                                std::ptr::null_mut(),
                                d_residual[rank].as_ptr(),
                                d_post_mix[rank].as_ptr(),
                                d_comb_mix[rank].as_ptr(),
                                d_out_hc[rank].as_mut_ptr(),
                                d_next_pre_mix[rank].as_ptr(),
                                d_norm_weight[rank].as_ptr(),
                                d_out_norm[rank].as_mut_ptr(),
                                d32(b),
                                0,
                                0,
                                moe_extra,
                                EPS,
                                st.raw(),
                            )
                        },
                        "g_unfused_moe_hc",
                    )
                })
                .expect("capture unfused moe graph"),
            );
            g_fused_moe.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: buffers sized for `(b, 5120, hc=4, topk)` on `rank`.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                                d32(rank),
                                d_in_bf16[rank].as_ptr(),
                                d_partials[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_residual[rank].as_ptr(),
                                d_post_mix[rank].as_ptr(),
                                d_comb_mix[rank].as_ptr(),
                                d_out_hc[rank].as_mut_ptr(),
                                d_next_pre_mix[rank].as_ptr(),
                                d_norm_weight[rank].as_ptr(),
                                d_out_norm[rank].as_mut_ptr(),
                                d32(b),
                                d32(topk),
                                0,
                                moe_extra,
                                EPS,
                                st.raw(),
                            )
                        },
                        "g_fused_moe",
                    )
                })
                .expect("capture fused moe graph"),
            );
        }

        let unfused_bf16_us = time_4gpu_graphs(&g_unfused_bf16, &streams, 20, 100);
        let fused_bf16_us = time_4gpu_graphs(&g_fused_bf16, &streams, 20, 100);
        let unfused_moe_us = time_4gpu_graphs(&g_unfused_moe, &streams, 20, 100);
        let fused_moe_us = time_4gpu_graphs(&g_fused_moe, &streams, 20, 100);

        // Verify 100% bit-exact outputs remain intact after 120 back-to-back CUDA-Graph replays!
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let mut hc = vec![0u16; n_hc];
            let mut nm = vec![0u16; n_elems];
            d_out_hc[rank]
                .copy_to_host(&mut hc, &streams[rank])
                .expect("d2h post-graph hc");
            d_out_norm[rank]
                .copy_to_host(&mut nm, &streams[rank])
                .expect("d2h post-graph norm");
            assert_eq!(
                hc, graph_ref_moe_hc,
                "post-CUDA-Graph replay out_hc mismatch b={b} topk={topk} rank={rank}"
            );
            assert_eq!(
                nm, graph_ref_moe_norm,
                "post-CUDA-Graph replay out_norm mismatch b={b} topk={topk} rank={rank}"
            );
        }

        eprintln!(
            "P2P+HC5120 4-GPU b={b:2} topk={topk}: bf16(ex={attn_extra}) unfused={unfused_bf16_us:.2}us fused={fused_bf16_us:.2}us delta={:+.2}us | moe(ex={moe_extra}) unfused={unfused_moe_us:.2}us fused={fused_moe_us:.2}us delta={:+.2}us",
            fused_bf16_us - unfused_bf16_us,
            fused_moe_us - unfused_moe_us,
        );
    }

    fn assert_p2p_fused_hc_5120_preconditions() {
        // Verify range guards (`n_tokens == 0`, `n_tokens == 33`, `out_extra == 4`) with valid
        // non-null device pointers so range checks are tested independently of null checks.
        // SAFETY: device 0 is valid (`dev_count >= 4`).
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let mut act_buf = DeviceBuf::<u16>::alloc(16).expect("alloc act_buf");
        let mix_buf = DeviceBuf::<f32>::alloc(16).expect("alloc mix_buf");
        let idx_buf = DeviceBuf::<i32>::alloc(16).expect("alloc idx_buf");
        for &(n_tokens, out_extra, label) in &[
            (0i32, 0i32, "n_tokens=0"),
            (33i32, 0i32, "n_tokens=33"),
            (1i32, 4i32, "out_extra=4"),
        ] {
            // SAFETY: invalid range arguments return `cudaErrorInvalidValue` before launching any kernel.
            let rc_bf16 = unsafe {
                ffi::ds_p2p_allreduce_bf16_hc_post_pre_rmsnorm_5120(
                    0,
                    act_buf.as_ptr(),
                    act_buf.as_ptr(),
                    mix_buf.as_ptr(),
                    mix_buf.as_ptr(),
                    act_buf.as_mut_ptr(),
                    mix_buf.as_ptr(),
                    act_buf.as_ptr(),
                    act_buf.as_mut_ptr(),
                    n_tokens,
                    out_extra,
                    1e-6,
                    std::ptr::null_mut(),
                )
            };
            assert_ne!(
                rc_bf16, 0,
                "{label} with valid pointers must return cudaErrorInvalidValue (bf16)"
            );
            // SAFETY: invalid range arguments return `cudaErrorInvalidValue` before launching any kernel.
            let rc_moe = unsafe {
                ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                    0,
                    act_buf.as_ptr(),
                    mix_buf.as_ptr(),
                    idx_buf.as_ptr(),
                    act_buf.as_ptr(),
                    mix_buf.as_ptr(),
                    mix_buf.as_ptr(),
                    act_buf.as_mut_ptr(),
                    mix_buf.as_ptr(),
                    act_buf.as_ptr(),
                    act_buf.as_mut_ptr(),
                    n_tokens,
                    6,
                    0,
                    out_extra,
                    1e-6,
                    std::ptr::null_mut(),
                )
            };
            assert_ne!(
                rc_moe, 0,
                "{label} with valid pointers must return cudaErrorInvalidValue (moe)"
            );
        }
    }

    #[test]
    fn test_p2p_4gpu_fused_hc_post_pre_rmsnorm_5120_exact_and_bench() {
        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            return;
        }
        let _restore = RestoreDev0;
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init");

        assert_p2p_fused_hc_5120_preconditions();

        // Backbone shapes (`topk=6`): One-Shot (b=1), Two-Shot SYNC_STEPS=false (b=2,5,6), SYNC_STEPS=true (b=12).
        for &b in &[1usize, 2usize, 5usize, 6usize, 12usize] {
            run_p2p_4gpu_fused_hc_5120_case(b, 6);
        }
        // DSpark shape (`b=5, topk=3`):
        run_p2p_4gpu_fused_hc_5120_case(5, 3);
    }

    #[test]
    fn test_sample_top_p_f32_exact_and_nan_safe() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 129_280usize;

        // 4 rows:
        //   row 0: greedy (temp=0.0) -> exact argmax (tok 77777)
        //   row 1: narrow nucleus (temp=1.0, top_p=0.50) where tok 10 has prob ~0.64 -> ALWAYS tok 10
        //   row 2: 3-token nucleus (tok 100=3.0, tok 200=2.0, tok 300=1.0, rest=-30.0) at temp=1.0, top_p=0.90
        //          exact probs: e^3/(e^3+e^2+e^1)=0.66524, e^2/...=0.24473 (cum=0.90997 >= 0.90 -> nucleus={100,200}!)
        //   row 3: all-NaN -> INVALID_TOKEN_ID (never silently token 0)
        let mut h_logits = vec![-30.0f32; 4 * vocab];
        h_logits[77_777] = 5.0;
        h_logits[vocab + 10] = 4.0;
        h_logits[vocab + 20] = 3.0;
        h_logits[vocab + 30] = 2.5;
        h_logits[2 * vocab + 100] = 3.0;
        h_logits[2 * vocab + 200] = 2.0;
        h_logits[2 * vocab + 300] = 1.0;
        for v in 0..vocab {
            h_logits[3 * vocab + v] = f32::NAN;
        }
        let d_logits = DeviceBuf::from_slice(&h_logits, &stream).unwrap();
        let mut d_temps = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_top_ps = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_u = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_out = UvaPinnedBuf::<u32>::alloc(4).unwrap();
        d_temps.as_mut_slice().copy_from_slice(&[0.0, 1.0, 1.0, 0.8]);
        d_top_ps.as_mut_slice().copy_from_slice(&[1.0, 0.50, 0.90, 0.95]);

        let mut c100 = 0usize;
        let mut c200 = 0usize;
        let n_draws = 512usize;
        for step in 0..n_draws {
            let u = (sh(step) + 0.5) / sh(n_draws);
            d_u.as_mut_slice().copy_from_slice(&[u, u, u, u]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        d_logits.as_ptr(),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_u.as_ptr(),
                        d_out.as_mut_ptr(),
                        4,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "ds_sample_top_p_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let got = d_out.as_slice();
            assert_eq!(got[0], 77_777, "row 0 greedy must pick argmax");
            assert_eq!(got[1], 10, "row 1 narrow top_p=0.50 must pick top token");
            assert_eq!(got[3], INVALID_TOKEN_ID, "row 3 all-NaN must return INVALID_TOKEN_ID");
            match got[2] {
                100 => c100 += 1,
                200 => c200 += 1,
                other => panic!("row 2 top_p=0.90 sampled outside exact nucleus {{100,200}}: got {other}"),
            }
        }
        // Expected conditional probability of 100 in {100, 200}: e^3 / (e^3 + e^2) = 0.73106
        let p100 = f64_of(c100) / f64_of(n_draws);
        assert!(
            (p100 - 0.73106).abs() < 0.02,
            "row 2 empirical p(100)={p100:.4} (c100={c100}, c200={c200}) deviated from 0.7311"
        );
    }

    #[test]
    fn test_dspark_reject_sample_f32_preserves_target_distribution() {
        // Verify exact Leviathan/Chen rejection sampling over a 3-token support where
        // target p = [0.60, 0.30, 0.10] and skewed draft q = [0.20, 0.50, 0.30].
        // Regardless of q's mismatch, the emitted token at position 0 MUST match target p!
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 1024usize;
        let p_true = [0.60f64, 0.30, 0.10];
        let q_true = [0.20f64, 0.50, 0.30];

        let mut h_target = vec![-40.0f32; 6 * vocab];
        let mut h_draft = vec![-40.0f32; 5 * vocab];
        for k in 0..6 {
            for i in 0..3 {
                h_target[k * vocab + i] = nar32(p_true[i].ln());
            }
        }
        for k in 0..5 {
            for i in 0..3 {
                h_draft[k * vocab + i] = nar32(q_true[i].ln());
            }
        }
        let d_target = DeviceBuf::from_slice(&h_target, &stream).unwrap();
        let d_draft = DeviceBuf::from_slice(&h_draft, &stream).unwrap();
        let mut d_ids = UvaPinnedBuf::<u32>::alloc(5).unwrap();
        let mut d_params = UvaPinnedBuf::<f32>::alloc(8).unwrap();
        let mut d_out_toks = UvaPinnedBuf::<u32>::alloc(6).unwrap();
        let mut d_out_cnt = UvaPinnedBuf::<u32>::alloc(1).unwrap();

        let mut rng: u64 = 0xCAFE_BABE_1234_5678u64;
        let next_u = |s: &mut u64| -> f32 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (u64_sh(z >> 40)) / (u32_sh(1u32 << 24))
        };

        let mut counts = [0usize; 3];
        let n_trials = 1500usize;
        for _ in 0..n_trials {
            // Sample draft[0..5] from q_true
            let ids = d_ids.as_mut_slice();
            for (_, slot) in ids.iter_mut().enumerate().take(5) {
                let u = f64::from(next_u(&mut rng));
                *slot = if u < q_true[0] {
                    0
                } else if u < q_true[0] + q_true[1] {
                    1
                } else {
                    2
                };
            }
            let p = d_params.as_mut_slice();
            p[0] = 1.0; // temp
            p[1] = 1.0; // top_p
            for k in 0..5 {
                p[2 + k] = next_u(&mut rng);
            }
            p[7] = next_u(&mut rng);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_reject_sample_f32(
                        d_target.as_ptr(),
                        d_draft.as_ptr(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_out_toks.as_mut_ptr(),
                        d_out_cnt.as_mut_ptr(),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let cnt = z32(d_out_cnt.as_slice()[0]);
            assert!((1..=6).contains(&cnt));
            let tok0 = z32(d_out_toks.as_slice()[0]);
            assert!(tok0 < 3, "sampled out of support: {tok0}");
            counts[tok0] += 1;
        }
        for i in 0..3 {
            let emp = f64_of(counts[i]) / f64_of(n_trials);
            assert!(
                (emp - p_true[i]).abs() < 0.04,
                "token {i} empirical freq {emp:.4} deviated from exact target {:.4} (counts={counts:?})",
                p_true[i]
            );
        }
    }

    fn cpu_compressor_pair_norm_ref(
        k0: &[f32],
        s0: &[f32],
        k1: &[f32],
        s1: &[f32],
        norm_w: &[u16],
        eps: f32,
    ) -> Vec<u16> {
        let dim = k0.len();
        let mut pooled = vec![0.0f32; dim];
        let mut sum_sq = 0.0f32;
        for d in 0..dim {
            let mx = s0[d].max(s1[d]);
            let e0 = (s0[d] - mx).exp();
            let e1 = (s1[d] - mx).exp();
            let p = e0.mul_add(k0[d], e1 * k1[d]) / (e0 + e1);
            let q = bf16::from_f32(p).to_f32();
            pooled[d] = q;
            sum_sq = q.mul_add(q, sum_sq);
        }
        let inv_rms = (sum_sq / sh(dim) + eps).sqrt().recip();
        (0..dim)
            .map(|d| {
                let wf = bf16::from_bits(norm_w[d]).to_f32();
                bf16::from_f32(pooled[d] * inv_rms * wf).to_bits()
            })
            .collect()
    }

    fn fill_compressor_token_exact(
        seq_slot: usize,
        pos: usize,
        head_dim: usize,
        kv_dst: &mut [f32],
        sc_dst: &mut [f32],
    ) {
        let pair_id = pos >> 1;
        let is_odd = (pos & 1) == 1;
        for d in 0..head_dim {
            let sign = if ((seq_slot * 7 + pair_id * 13 + d * 3) & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            // Exercise all 3 softmax regimes (equal, even-dominant, odd-dominant) while
            // keeping every pooled element at exact +/-2.0 (mean_sq == 4.0, inv_rms == 0.5)
            // so CPU FP32 vs GPU --use_fast_math is provably 0-ULP bit-exact.
            match (seq_slot + pair_id + d) % 3 {
                0 => {
                    kv_dst[d] = if is_odd { sign * 1.0 } else { sign * 3.0 };
                    sc_dst[d] = 0.0;
                }
                1 => {
                    kv_dst[d] = if is_odd { -sign * 6.0 } else { sign * 2.0 };
                    sc_dst[d] = if is_odd { -16.0 } else { 0.0 };
                }
                _ => {
                    kv_dst[d] = if is_odd { sign * 2.0 } else { -sign * 6.0 };
                    sc_dst[d] = if is_odd { 0.0 } else { -16.0 };
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies single-seq odd-offset lengths {64,128,1024} plus packed multi-seq race freedom and dangling-even persistence in one setup"
    )]
    fn test_compressor_pool_norm_odd_offset_race_free() {
        const HEAD_DIM: usize = 512;
        const COMP_RING: usize = 32;
        const MAX_SLOTS: usize = 4;
        const EPS: f32 = 1e-20;
        const REPS: usize = 8;

        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        let w_vals = [0.5f32, 0.75, 1.0, 1.25, 1.5, 1.75];
        let norm_w: Vec<u16> = (0..HEAD_DIM)
            .map(|d| bf16::from_f32(w_vals[d % w_vals.len()]).to_bits())
            .collect();
        let d_norm_w = DeviceBuf::from_slice(&norm_w, &stream).expect("norm_w");

        let mut d_kv_state = DeviceBuf::<f32>::alloc(MAX_SLOTS * COMP_RING * HEAD_DIM).expect("kv_state");
        let mut d_sc_state = DeviceBuf::<f32>::alloc(MAX_SLOTS * COMP_RING * HEAD_DIM).expect("sc_state");

        // 1. Single-sequence odd-offset batches where CTA tok=0 (odd) and CTA tok=L-1 (dangling even)
        //    alias the exact same pair_ring = (pos >> 1) & 31 slot.
        for &(start_pos, len) in &[
            (1usize, 64usize),
            (65, 64),
            (1, 128),
            (65, 1024),
            (1, 2048),
            (65, 4096),
        ] {
            let slot = 0usize;
            let mut seed_kv = vec![0.0f32; HEAD_DIM];
            let mut seed_sc = vec![0.0f32; HEAD_DIM];
            fill_compressor_token_exact(slot, start_pos - 1, HEAD_DIM, &mut seed_kv, &mut seed_sc);

            let mut batch_kv = vec![0.0f32; len * HEAD_DIM];
            let mut batch_sc = vec![0.0f32; len * HEAD_DIM];
            let mut pos_ids = Vec::with_capacity(len);
            let seq_slots = vec![d32(slot); len];
            for t in 0..len {
                let pos = start_pos + t;
                pos_ids.push(d32(pos));
                fill_compressor_token_exact(
                    slot,
                    pos,
                    HEAD_DIM,
                    &mut batch_kv[t * HEAD_DIM..(t + 1) * HEAD_DIM],
                    &mut batch_sc[t * HEAD_DIM..(t + 1) * HEAD_DIM],
                );
            }

            let mut expected_odd = vec![0u16; len * HEAD_DIM];
            for t in 0..len {
                let pos = start_pos + t;
                if (pos & 1) == 1 {
                    let (k0, s0) = if t == 0 {
                        (&seed_kv[..], &seed_sc[..])
                    } else {
                        (
                            &batch_kv[(t - 1) * HEAD_DIM..t * HEAD_DIM],
                            &batch_sc[(t - 1) * HEAD_DIM..t * HEAD_DIM],
                        )
                    };
                    let ref_row = cpu_compressor_pair_norm_ref(
                        k0,
                        s0,
                        &batch_kv[t * HEAD_DIM..(t + 1) * HEAD_DIM],
                        &batch_sc[t * HEAD_DIM..(t + 1) * HEAD_DIM],
                        &norm_w,
                        EPS,
                    );
                    expected_odd[t * HEAD_DIM..(t + 1) * HEAD_DIM].copy_from_slice(&ref_row);
                }
            }

            let d_seed_kv = DeviceBuf::from_slice(&seed_kv, &stream).expect("seed_kv");
            let d_seed_sc = DeviceBuf::from_slice(&seed_sc, &stream).expect("seed_sc");
            let d_seed_pos = DeviceBuf::from_slice(&[d32(start_pos - 1)], &stream).expect("seed_pos");
            let d_seed_slot = DeviceBuf::from_slice(&[d32(slot)], &stream).expect("seed_slot");
            let mut d_seed_out = DeviceBuf::<u16>::alloc(HEAD_DIM).expect("seed_out");

            let d_batch_kv = DeviceBuf::from_slice(&batch_kv, &stream).expect("batch_kv");
            let d_batch_sc = DeviceBuf::from_slice(&batch_sc, &stream).expect("batch_sc");
            let d_pos = DeviceBuf::from_slice(&pos_ids, &stream).expect("pos_ids");
            let d_slots = DeviceBuf::from_slice(&seq_slots, &stream).expect("seq_slots");
            let mut d_out = DeviceBuf::<u16>::alloc(len * HEAD_DIM).expect("out_latent");

            let mut first_run = vec![0u16; len * HEAD_DIM];
            let mut cur_run = vec![0u16; len * HEAD_DIM];

            for rep in 0..REPS {
                d_kv_state.zero_async(&stream).expect("zero kv_state");
                d_sc_state.zero_async(&stream).expect("zero sc_state");
                d_out.zero_async(&stream).expect("zero out");

                check_cuda(
                    // SAFETY: all device buffers are owned by this test and live past stream sync.
                    unsafe {
                        ffi::ds_compressor_pool_norm_bf16(
                            d_seed_kv.as_ptr(),
                            d_seed_sc.as_ptr(),
                            d_norm_w.as_ptr(),
                            d_kv_state.as_mut_ptr(),
                            d_sc_state.as_mut_ptr(),
                            d_seed_pos.as_ptr(),
                            d_seed_slot.as_ptr(),
                            d_seed_out.as_mut_ptr(),
                            1,
                            d32(HEAD_DIM),
                            2,
                            EPS,
                            stream.raw(),
                        )
                    },
                    "compressor_seed_even",
                )
                .expect("seed even launch");

                check_cuda(
                    // SAFETY: all device buffers are owned by this test and live past stream sync.
                    unsafe {
                        ffi::ds_compressor_pool_norm_bf16(
                            d_batch_kv.as_ptr(),
                            d_batch_sc.as_ptr(),
                            d_norm_w.as_ptr(),
                            d_kv_state.as_mut_ptr(),
                            d_sc_state.as_mut_ptr(),
                            d_pos.as_ptr(),
                            d_slots.as_ptr(),
                            d_out.as_mut_ptr(),
                            d32(len),
                            d32(HEAD_DIM),
                            2,
                            EPS,
                            stream.raw(),
                        )
                    },
                    "compressor_odd_batch",
                )
                .expect("odd batch launch");

                d_out.copy_to_host(&mut cur_run, &stream).expect("d2h out");
                stream.sync().expect("sync compressor");

                if rep == 0 {
                    first_run.copy_from_slice(&cur_run);
                } else {
                    assert_eq!(
                        cur_run, first_run,
                        "compressor output diverged across repeated run {rep} (start_pos={start_pos}, len={len})"
                    );
                }
                for t in 0..len {
                    if ((start_pos + t) & 1) == 1 {
                        assert_eq!(
                            &cur_run[t * HEAD_DIM..(t + 1) * HEAD_DIM],
                            &expected_odd[t * HEAD_DIM..(t + 1) * HEAD_DIM],
                            "compressor 0-ULP mismatch at start_pos={start_pos} len={len} tok={t} rep={rep}"
                        );
                    }
                }
            }

            // Verify trailing dangling even token (tok = len - 1) was persisted bit-exact
            // and is consumed cleanly by a follow-up 1-token odd decode step.
            let next_pos = start_pos + len;
            let mut next_kv = vec![0.0f32; HEAD_DIM];
            let mut next_sc = vec![0.0f32; HEAD_DIM];
            fill_compressor_token_exact(slot, next_pos, HEAD_DIM, &mut next_kv, &mut next_sc);
            let exp_next = cpu_compressor_pair_norm_ref(
                &batch_kv[(len - 1) * HEAD_DIM..len * HEAD_DIM],
                &batch_sc[(len - 1) * HEAD_DIM..len * HEAD_DIM],
                &next_kv,
                &next_sc,
                &norm_w,
                EPS,
            );
            let d_next_kv = DeviceBuf::from_slice(&next_kv, &stream).expect("next_kv");
            let d_next_sc = DeviceBuf::from_slice(&next_sc, &stream).expect("next_sc");
            let d_next_pos = DeviceBuf::from_slice(&[d32(next_pos)], &stream).expect("next_pos");
            let mut d_next_out = DeviceBuf::<u16>::alloc(HEAD_DIM).expect("next_out");
            check_cuda(
                // SAFETY: all device buffers are owned by this test and live past stream sync.
                unsafe {
                    ffi::ds_compressor_pool_norm_bf16(
                        d_next_kv.as_ptr(),
                        d_next_sc.as_ptr(),
                        d_norm_w.as_ptr(),
                        d_kv_state.as_mut_ptr(),
                        d_sc_state.as_mut_ptr(),
                        d_next_pos.as_ptr(),
                        d_seed_slot.as_ptr(),
                        d_next_out.as_mut_ptr(),
                        1,
                        d32(HEAD_DIM),
                        2,
                        EPS,
                        stream.raw(),
                    )
                },
                "compressor_followup_odd",
            )
            .expect("followup odd launch");
            let mut got_next = vec![0u16; HEAD_DIM];
            d_next_out.copy_to_host(&mut got_next, &stream).expect("d2h next");
            stream.sync().expect("sync followup");
            assert_eq!(
                got_next, exp_next,
                "persisted dangling-even state mismatch on follow-up odd token (start_pos={start_pos}, len={len})"
            );
        }

        // 2. Packed multi-sequence batch with mixed odd/even 64-token segments across 4 slots.
        let segs: [(usize, usize, usize); 4] = [(0, 1, 64), (1, 2, 64), (2, 65, 64), (3, 3, 64)];
        let total_toks: usize = segs.iter().map(|s| s.2).sum();
        let mut p_kv = vec![0.0f32; total_toks * HEAD_DIM];
        let mut p_sc = vec![0.0f32; total_toks * HEAD_DIM];
        let mut p_pos = Vec::with_capacity(total_toks);
        let mut p_slots = Vec::with_capacity(total_toks);
        let mut p_exp = vec![0u16; total_toks * HEAD_DIM];
        let mut seed_kvs = vec![vec![0.0f32; HEAD_DIM]; MAX_SLOTS];
        let mut seed_scs = vec![vec![0.0f32; HEAD_DIM]; MAX_SLOTS];

        let mut cursor = 0usize;
        for &(slot, start_pos, seg_len) in &segs {
            if (start_pos & 1) == 1 {
                fill_compressor_token_exact(
                    slot,
                    start_pos - 1,
                    HEAD_DIM,
                    &mut seed_kvs[slot],
                    &mut seed_scs[slot],
                );
            }
            for t in 0..seg_len {
                let pos = start_pos + t;
                let g = cursor + t;
                p_pos.push(d32(pos));
                p_slots.push(d32(slot));
                fill_compressor_token_exact(
                    slot,
                    pos,
                    HEAD_DIM,
                    &mut p_kv[g * HEAD_DIM..(g + 1) * HEAD_DIM],
                    &mut p_sc[g * HEAD_DIM..(g + 1) * HEAD_DIM],
                );
            }
            for t in 0..seg_len {
                let pos = start_pos + t;
                let g = cursor + t;
                if (pos & 1) == 1 {
                    let (k0, s0) = if t == 0 {
                        (&seed_kvs[slot][..], &seed_scs[slot][..])
                    } else {
                        (
                            &p_kv[(g - 1) * HEAD_DIM..g * HEAD_DIM],
                            &p_sc[(g - 1) * HEAD_DIM..g * HEAD_DIM],
                        )
                    };
                    let ref_row = cpu_compressor_pair_norm_ref(
                        k0,
                        s0,
                        &p_kv[g * HEAD_DIM..(g + 1) * HEAD_DIM],
                        &p_sc[g * HEAD_DIM..(g + 1) * HEAD_DIM],
                        &norm_w,
                        EPS,
                    );
                    p_exp[g * HEAD_DIM..(g + 1) * HEAD_DIM].copy_from_slice(&ref_row);
                }
            }
            cursor += seg_len;
        }

        let d_p_kv = DeviceBuf::from_slice(&p_kv, &stream).expect("p_kv");
        let d_p_sc = DeviceBuf::from_slice(&p_sc, &stream).expect("p_sc");
        let d_p_pos = DeviceBuf::from_slice(&p_pos, &stream).expect("p_pos");
        let d_p_slots = DeviceBuf::from_slice(&p_slots, &stream).expect("p_slots");
        let mut d_p_out = DeviceBuf::<u16>::alloc(total_toks * HEAD_DIM).expect("p_out");
        let mut got_packed = vec![0u16; total_toks * HEAD_DIM];
        let mut first_packed = vec![0u16; total_toks * HEAD_DIM];
        let mut d_tmp_out = DeviceBuf::<u16>::alloc(HEAD_DIM).expect("tmp_out");

        for rep in 0..REPS {
            d_kv_state.zero_async(&stream).expect("zero kv_state");
            d_sc_state.zero_async(&stream).expect("zero sc_state");
            d_p_out.zero_async(&stream).expect("zero p_out");
            for &(slot, start_pos, _) in &segs {
                if (start_pos & 1) == 1 {
                    let d_skv = DeviceBuf::from_slice(&seed_kvs[slot], &stream).expect("skv");
                    let d_ssc = DeviceBuf::from_slice(&seed_scs[slot], &stream).expect("ssc");
                    let d_sp = DeviceBuf::from_slice(&[d32(start_pos - 1)], &stream).expect("sp");
                    let d_ss = DeviceBuf::from_slice(&[d32(slot)], &stream).expect("ss");
                    check_cuda(
                        // SAFETY: buffers live until stream sync below.
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                d_skv.as_ptr(),
                                d_ssc.as_ptr(),
                                d_norm_w.as_ptr(),
                                d_kv_state.as_mut_ptr(),
                                d_sc_state.as_mut_ptr(),
                                d_sp.as_ptr(),
                                d_ss.as_ptr(),
                                d_tmp_out.as_mut_ptr(),
                                1,
                                d32(HEAD_DIM),
                                2,
                                EPS,
                                stream.raw(),
                            )
                        },
                        "packed_seed_even",
                    )
                    .expect("packed seed launch");
                    stream.sync().expect("sync packed seed");
                }
            }
            check_cuda(
                // SAFETY: all packed batch device buffers stay live until stream sync below.
                unsafe {
                    ffi::ds_compressor_pool_norm_bf16(
                        d_p_kv.as_ptr(),
                        d_p_sc.as_ptr(),
                        d_norm_w.as_ptr(),
                        d_kv_state.as_mut_ptr(),
                        d_sc_state.as_mut_ptr(),
                        d_p_pos.as_ptr(),
                        d_p_slots.as_ptr(),
                        d_p_out.as_mut_ptr(),
                        d32(total_toks),
                        d32(HEAD_DIM),
                        2,
                        EPS,
                        stream.raw(),
                    )
                },
                "packed_compressor_pool_norm",
            )
            .expect("packed launch");
            d_p_out.copy_to_host(&mut got_packed, &stream).expect("d2h packed");
            stream.sync().expect("sync packed");
            if rep == 0 {
                first_packed.copy_from_slice(&got_packed);
            } else {
                assert_eq!(
                    got_packed, first_packed,
                    "packed multi-seq compressor output diverged on rep {rep}"
                );
            }
            for (g, &pos_i32) in p_pos.iter().enumerate() {
                if (pos_i32 & 1) == 1 {
                    assert_eq!(
                        &got_packed[g * HEAD_DIM..(g + 1) * HEAD_DIM],
                        &p_exp[g * HEAD_DIM..(g + 1) * HEAD_DIM],
                        "packed multi-seq 0-ULP mismatch at tok={g} pos={pos_i32} rep={rep}"
                    );
                }
            }
        }
    }

    fn f64_sqrt_softplus_ref(x: f64) -> f64 {
        if x > 35.0 {
            x.sqrt()
        } else if x < -35.0 {
            (0.5 * x).exp()
        } else {
            x.exp().ln_1p().sqrt()
        }
    }

    #[test]
    fn test_moe_gate_sqrt_softplus_sweep_stability() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // Direct raw sqrt_softplus(x) sweep over x in [-40.0, +40.0] (step 0.25 -> 321 points)
        // via moe_gate_topk_kernel with topk=1, route_scale=1.0 (zero normalization!).
        let n_experts = 32usize;
        let mut xs: Vec<f32> = (0..=320).map(|i| 0.25f32.mul_add(sh(i), -40.0f32)).collect();
        xs.extend_from_slice(&[-210.0f32, -3.0e38f32, f32::NEG_INFINITY]);
        let m = xs.len();
        let mut h_logits = vec![-100.0f32; m * n_experts];
        for (row, &x) in xs.iter().enumerate() {
            h_logits[row * n_experts] = x;
        }
        let mut h_bias = vec![0.0f32; n_experts];
        h_bias[0] = 100.0;

        let d_logits = DeviceBuf::from_slice(&h_logits, &stream).expect("logits");
        let d_bias = DeviceBuf::from_slice(&h_bias, &stream).expect("bias");
        let mut d_weights = DeviceBuf::<f32>::alloc(m).expect("weights");
        let mut d_indices = DeviceBuf::<i32>::alloc(m).expect("indices");

        check_cuda(
            // SAFETY: all device buffers are owned by this test and live past stream sync.
            unsafe {
                ffi::ds_moe_gate_topk(
                    d_logits.as_ptr(),
                    d_bias.as_ptr(),
                    d_weights.as_mut_ptr(),
                    d_indices.as_mut_ptr(),
                    d32(m),
                    d32(n_experts),
                    1,
                    1.0,
                    stream.raw(),
                )
            },
            "moe_gate_topk_sweep",
        )
        .expect("moe_gate_topk sweep launch");

        let mut got_w = vec![0.0f32; m];
        let mut got_i = vec![0i32; m];
        d_weights.copy_to_host(&mut got_w, &stream).expect("d2h weights");
        d_indices.copy_to_host(&mut got_i, &stream).expect("d2h indices");
        stream.sync().expect("sync sweep");

        for (row, &x) in xs.iter().enumerate() {
            assert_eq!(got_i[row], 0, "expert 0 must win top-1 at x={x}");
            let got = got_w[row];
            if x <= -210.0 {
                assert!(
                    got.is_finite() && got == 0.0,
                    "sqrt_softplus({x}) must flush cleanly to 0.0 (never NaN/+Inf), got {got}"
                );
                continue;
            }
            let expected = f64_sqrt_softplus_ref(f64::from(x));
            assert!(
                got.is_finite() && got > 0.0,
                "sqrt_softplus({x}) must stay finite and strictly positive, got {got}"
            );
            let rel_err = (f64::from(got) - expected).abs() / expected;
            let tol = if (-30.0..=30.0).contains(&x) { 1e-6 } else { 3e-6 };
            assert!(
                rel_err < tol,
                "sqrt_softplus({x}) rel_err={rel_err:.3e} >= {tol:.1e} (got={got}, ref={expected})"
            );
        }
    }

    #[test]
    fn test_moe_gate_384_6_negative_logit_weight() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // Specialized 384-expert top-6 path: negative-logit expert (x=-20.0) winning via
        // positive bias must retain its exact non-zero normalized router weight.
        let n384 = 384usize;
        let topk = 6usize;
        let mut l384 = vec![-50.0f32; n384];
        let mut b384 = vec![0.0f32; n384];
        l384[0] = -20.0;
        b384[0] = 10.0;
        for e in 1..topk {
            l384[e] = -18.0;
            b384[e] = 9.0;
        }
        let d_l384 = DeviceBuf::from_slice(&l384, &stream).expect("l384");
        let d_b384 = DeviceBuf::from_slice(&b384, &stream).expect("b384");
        let mut d_w384 = DeviceBuf::<f32>::alloc(topk).expect("w384");
        let mut d_i384 = DeviceBuf::<i32>::alloc(topk).expect("i384");
        check_cuda(
            // SAFETY: all device buffers are owned by this test and live past stream sync.
            unsafe {
                ffi::ds_moe_gate_topk(
                    d_l384.as_ptr(),
                    d_b384.as_ptr(),
                    d_w384.as_mut_ptr(),
                    d_i384.as_mut_ptr(),
                    1,
                    d32(n384),
                    d32(topk),
                    1.0,
                    stream.raw(),
                )
            },
            "moe_gate_topk_384_6_neg",
        )
        .expect("moe_gate_topk 384x6 launch");
        let mut got_w384 = vec![0.0f32; topk];
        let mut got_i384 = vec![0i32; topk];
        d_w384.copy_to_host(&mut got_w384, &stream).expect("d2h w384");
        d_i384.copy_to_host(&mut got_i384, &stream).expect("d2h i384");
        stream.sync().expect("sync 384x6");

        let r0 = f64_sqrt_softplus_ref(-20.0);
        let r1 = f64_sqrt_softplus_ref(-18.0);
        let exp_w0 = r0 / 5.0_f64.mul_add(r1, r0);
        assert_eq!(got_i384[0], 0, "expert 0 (x=-20, bias=+10) must rank first");
        assert!(got_w384[0] > 0.0, "expert 0 weight must not flush to zero");
        let rel0 = (f64::from(got_w384[0]) - exp_w0).abs() / exp_w0;
        assert!(
            rel0 < 1e-5,
            "384x6 normalized weight at x=-20 drifted: got={}, ref={exp_w0}, rel_err={rel0:.3e}",
            got_w384[0]
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests multi-block (V=129280) and single-block (V=1024) top-p tail and sub-bin-255 boundary exactness together"
    )]
    fn test_sample_top_p_tail_and_subbin255_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. Multi-block fast path (vocab = 129,280 >= 4096):
        //    row 0: high top_p=0.9995 with 100,000 tail tokens at d=16.5 (coarse bin 175,
        //           mass ~0.678% > 0.05%) verified against row 2 (top_p=1.0)
        //    row 1: top_p=0.78 hitting sub-bin 255 of coarse bin bstar=10 (d_hi = 11*24/255):
        //           tok 1 at d_hi - 1e-4 (inside sub-bin 255), tok 2 at d_hi + 1.8e-4 (inside
        //           coarse bin 11 and inside the old HIST_BINS-1 overshoot window -> must have 0 hits!)
        //    row 2: top_p=1.0 reference on the same row-0 logits
        let vocab = 129_280usize;
        let tail_cnt = 100_000usize;
        let d_hi: f32 = 11.0 * (24.0 / 255.0);
        let d1: f32 = d_hi - 1e-4;
        let d2: f32 = d_hi + 1.8e-4;

        let mut h_logits = vec![-100.0f32; 3 * vocab];
        h_logits[0] = 0.0;
        h_logits[1..=tail_cnt].fill(-16.5);
        h_logits[vocab] = 0.0;
        h_logits[vocab + 1] = -d1;
        h_logits[vocab + 2] = -d2;
        h_logits[2 * vocab] = 0.0;
        h_logits[2 * vocab + 1..=2 * vocab + tail_cnt].fill(-16.5);

        let d_logits = DeviceBuf::from_slice(&h_logits, &stream).expect("logits");
        let mut d_temps = UvaPinnedBuf::<f32>::alloc(3).expect("temps");
        let mut d_top_ps = UvaPinnedBuf::<f32>::alloc(3).expect("top_ps");
        let mut d_u = UvaPinnedBuf::<f32>::alloc(3).expect("rng_u");
        let mut d_out = UvaPinnedBuf::<u32>::alloc(3).expect("out");
        d_temps.as_mut_slice().copy_from_slice(&[1.0, 1.0, 1.0]);
        d_top_ps.as_mut_slice().copy_from_slice(&[0.9995, 0.78, 1.0]);

        let n_draws = 2048usize;
        let mut r0_tail = 0usize;
        let mut r2_tail = 0usize;
        let mut r1_c0 = 0usize;
        let mut r1_c1 = 0usize;

        for step in 0..n_draws {
            let u = (sh(step) + 0.5) / sh(n_draws);
            d_u.as_mut_slice().copy_from_slice(&[u, u, u]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: all buffers live until stream sync below.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        d_logits.as_ptr(),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_u.as_ptr(),
                        d_out.as_mut_ptr(),
                        3,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "sample_top_p_m4_mb",
            )
            .expect("multi-block sample launch");
            stream.sync().expect("sync mb sample");
            let got = d_out.as_slice();

            let t0 = z32(got[0]);
            assert!(t0 <= tail_cnt, "row 0 sampled outside support [0..={tail_cnt}]: {t0}");
            if t0 > 0 {
                r0_tail += 1;
            }
            let t2 = z32(got[2]);
            assert!(t2 <= tail_cnt, "row 2 sampled outside support [0..={tail_cnt}]: {t2}");
            if t2 > 0 {
                r2_tail += 1;
            }
            match got[1] {
                0 => r1_c0 += 1,
                1 => r1_c1 += 1,
                other => panic!(
                    "row 1 sub-bin 255 overshot into coarse bin bstar+1 (sampled token {other}, expected only {{0, 1}})"
                ),
            }
        }

        let exp_tail_mass = f64_of(tail_cnt) * (-16.5f64).exp();
        let exp_tail_p = exp_tail_mass / (1.0 + exp_tail_mass);
        let emp_r0_tail = f64_of(r0_tail) / f64_of(n_draws);
        assert!(
            r0_tail > 0 && (emp_r0_tail - exp_tail_p).abs() < 0.003,
            "row 0 top_p=0.9995 tail freq {emp_r0_tail:.5} (hits={r0_tail}) deviated from expected {exp_tail_p:.5}"
        );
        assert_eq!(
            r0_tail, r2_tail,
            "row 0 (top_p=0.9995 with full tail needed) and row 2 (top_p=1.0) must match stratified tail draws"
        );
        let exp_p0 = 1.0 / (1.0 + (-f64::from(d1)).exp());
        let emp_p0 = f64_of(r1_c0) / f64_of(n_draws);
        assert!(
            (emp_p0 - exp_p0).abs() < 0.01,
            "row 1 sub-bin 255 empirical p(0)={emp_p0:.4} (c0={r1_c0}, c1={r1_c1}) deviated from {exp_p0:.4}"
        );

        // 2. Single-block fallback (vocab = 1024 < 4096): verify identical sub-bin 255 exactness.
        let small_v = 1024usize;
        let mut h_small = vec![-100.0f32; small_v];
        h_small[0] = 0.0;
        h_small[1] = -d1;
        h_small[2] = -d2;
        let d_small = DeviceBuf::from_slice(&h_small, &stream).expect("small_logits");
        let mut d_st = UvaPinnedBuf::<f32>::alloc(1).expect("st");
        let mut d_sp = UvaPinnedBuf::<f32>::alloc(1).expect("sp");
        let mut d_su = UvaPinnedBuf::<f32>::alloc(1).expect("su");
        let mut d_so = UvaPinnedBuf::<u32>::alloc(1).expect("so");
        d_st.as_mut_slice()[0] = 1.0;
        d_sp.as_mut_slice()[0] = 0.78;

        let small_draws = 512usize;
        let mut s_c0 = 0usize;
        for step in 0..small_draws {
            d_su.as_mut_slice()[0] = (sh(step) + 0.5) / sh(small_draws);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: all buffers live until stream sync below.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        d_small.as_ptr(),
                        d_st.as_ptr(),
                        d_sp.as_ptr(),
                        d_su.as_ptr(),
                        d_so.as_mut_ptr(),
                        1,
                        d32(small_v),
                        stream.raw(),
                    )
                },
                "sample_top_p_m4_small",
            )
            .expect("small sample launch");
            stream.sync().expect("sync small sample");
            match d_so.as_slice()[0] {
                0 => s_c0 += 1,
                1 => {}
                other => panic!(
                    "single-block fallback sub-bin 255 overshot into bin bstar+1: got {other}"
                ),
            }
        }
        let emp_sp0 = f64_of(s_c0) / f64_of(small_draws);
        assert!(
            (emp_sp0 - exp_p0).abs() < 0.015,
            "single-block sub-bin 255 empirical p(0)={emp_sp0:.4} deviated from {exp_p0:.4}"
        );
    }

    fn assert_p2p_gather_and_sharded_markov_preconditions() {
        const P2P_SLOT_U32_MAX: i32 = 42 * 1024 * 1024 / 4;

        // SAFETY: device 0 is valid (`dev_count >= 4`).
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let st = CudaStream::new().expect("precond stream");
        let mut logits_buf = DeviceBuf::<f32>::alloc(64).expect("alloc logits_buf");
        let mut full_logits_buf = DeviceBuf::<f32>::alloc(256).expect("alloc full_logits_buf");
        let mut tok_buf = DeviceBuf::<u32>::alloc(16).expect("alloc tok_buf");
        let markov_buf = DeviceBuf::<u16>::alloc(256).expect("alloc markov_buf");

        // SAFETY: `+1` stays inside `logits_buf` (64 f32) and produces a 4-byte-aligned (non-16B) pointer.
        let misalign_in = unsafe { logits_buf.as_ptr().add(1) };
        // SAFETY: `+1` stays inside `full_logits_buf` (256 f32) and produces a 4-byte-aligned (non-16B) pointer.
        let misalign_out = unsafe { full_logits_buf.as_mut_ptr().add(1) };
        // SAFETY: `+4` stays inside `full_logits_buf` (256 f32), 16B-aligned, overlapping `[full_logits_buf..+64]`.
        let overlap_out = unsafe { full_logits_buf.as_mut_ptr().add(4) };

        // Gather range, slot-capacity, alignment, null, and rank-0 byte-overlap guards.
        for &(in_ptr, out_ptr, m, lv, label) in &[
            (logits_buf.as_ptr(), full_logits_buf.as_mut_ptr(), 0i32, 16i32, "m=0"),
            (logits_buf.as_ptr(), full_logits_buf.as_mut_ptr(), 1, 6, "local_vocab % 4 != 0"),
            (
                logits_buf.as_ptr(),
                full_logits_buf.as_mut_ptr(),
                1,
                P2P_SLOT_U32_MAX + 4,
                "local_vocab * 4 > P2P_SLOT_BYTES",
            ),
            (logits_buf.as_ptr(), std::ptr::null_mut(), 1, 16, "rank 0 null out"),
            (logits_buf.as_ptr(), logits_buf.as_mut_ptr(), 1, 16, "rank 0 exact alias"),
            (full_logits_buf.as_ptr(), overlap_out, 1, 16, "rank 0 partial overlap"),
            (misalign_in, full_logits_buf.as_mut_ptr(), 1, 16, "misaligned local_logits"),
            (logits_buf.as_ptr(), misalign_out, 1, 16, "misaligned full_logits_out"),
        ] {
            // SAFETY: invalid arguments return `cudaErrorInvalidValue` before launching any kernel.
            let rc = unsafe {
                ffi::ds_p2p_gather_logits_rank0_mode_f32(0, in_ptr, out_ptr, m, lv, 0, st.raw())
            };
            assert_ne!(rc, 0, "gather {label} must fail");
        }

        // Broadcast range, slot-capacity, and null guards.
        for &(ptr, n, label) in &[
            (tok_buf.as_mut_ptr(), 0i32, "n=0"),
            (tok_buf.as_mut_ptr(), P2P_SLOT_U32_MAX + 1, "n > P2P_SLOT_BYTES / 4"),
            (std::ptr::null_mut(), 4, "null buf"),
        ] {
            // SAFETY: invalid arguments return `cudaErrorInvalidValue` before launching any kernel.
            let rc = unsafe { ffi::ds_p2p_broadcast_u32_from_rank0(0, ptr, n, st.raw()) };
            assert_ne!(rc, 0, "broadcast {label} must fail");
        }

        // Sharded Markov add + sample-save-meta range guards.
        // SAFETY: `nb=17` exceeds max batch (16) and returns `cudaErrorInvalidValue`.
        let rc_markov_nb = unsafe {
            ffi::ds_dspark_markov_add_local_f32(
                logits_buf.as_mut_ptr(),
                markov_buf.as_ptr(),
                markov_buf.as_ptr(),
                tok_buf.as_ptr(),
                17,
                16,
                64,
                256,
                st.raw(),
            )
        };
        assert_ne!(rc_markov_nb, 0, "markov_add_local nb=17 must fail");
        for &(prev_ptr, nb, vocab, meta_base, label) in &[
            (std::ptr::null(), 17i32, 4096i32, -1i32, "nb=17"),
            (std::ptr::null(), 4, 4096, 2, "0 <= save_meta_base < nb overlap"),
            (std::ptr::null(), 1, 4096, 128, "save_meta_base + nb > MB_MAX_ROWS"),
            (std::ptr::null(), 1, 16, 6, "vocab < 4096 with save_meta_base >= 0"),
            (tok_buf.as_ptr(), 1, 16, -1, "vocab < 4096 with non-null prev_toks"),
        ] {
            // SAFETY: invalid arguments return `cudaErrorInvalidValue` before launching any kernel.
            let rc = unsafe {
                ffi::ds_sample_top_p_save_meta_f32(
                    logits_buf.as_ptr(),
                    prev_ptr,
                    logits_buf.as_ptr(),
                    logits_buf.as_ptr(),
                    logits_buf.as_ptr(),
                    tok_buf.as_mut_ptr(),
                    nb,
                    vocab,
                    meta_base,
                    st.raw(),
                )
            };
            assert_ne!(rc, 0, "sample_top_p_save_meta {label} must fail");
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeps 4-GPU setup, CPU oracle, bit-exactness verification across all gather modes, and synced graph benchmarking together per m"
    )]
    fn run_p2p_4gpu_gather_logits_case(m: usize) {
        const LOCAL_VOCAB: usize = 32_320;
        const FULL_VOCAB: usize = LOCAL_VOCAB * 4;
        const FOLLOWER_SENTINEL: f32 = -77_777.25;

        let local_elems = m * LOCAL_VOCAB;
        let full_elems = m * FULL_VOCAB;
        let mut streams = Vec::with_capacity(4);
        let mut d_local = Vec::with_capacity(4);
        let mut d_full_ag = Vec::with_capacity(4);
        let mut d_full_onebar = Vec::with_capacity(4);
        let mut d_full_stagger = Vec::with_capacity(4);
        let mut expected_full = vec![0.0f32; full_elems];

        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let st = CudaStream::new().expect("stream");
            let mut h_local = vec![0.0f32; local_elems];
            for row in 0..m {
                for col in 0..LOCAL_VOCAB {
                    let seed = (rank * 31 + row * 17 + col * 13) % 1021;
                    let val = (sh(seed) - 510.0) * 0.03125 + sh(rank + 1) * 0.25 - sh(row) * 0.125;
                    h_local[row * LOCAL_VOCAB + col] = val;
                    expected_full[row * FULL_VOCAB + rank * LOCAL_VOCAB + col] = val;
                }
            }
            let h_sentinel = vec![FOLLOWER_SENTINEL; full_elems];
            d_local.push(DeviceBuf::from_slice(&h_local, &st).expect("alloc local"));
            d_full_ag.push(DeviceBuf::from_slice(&h_sentinel, &st).expect("alloc full_ag"));
            d_full_onebar.push(DeviceBuf::from_slice(&h_sentinel, &st).expect("alloc full_onebar"));
            d_full_stagger.push(DeviceBuf::from_slice(&h_sentinel, &st).expect("alloc full_stagger"));
            st.sync().expect("init sync");
            streams.push(st);
        }

        // Capture 4-GPU CUDA Graphs for allgather, gather_rank0(STAGGER=false), and gather_rank0(STAGGER=true).
        let mut g_ag = Vec::with_capacity(4);
        let mut g_onebar = Vec::with_capacity(4);
        let mut g_stagger = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            g_ag.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: all 4 ranks hold `[m, LOCAL_VOCAB]` in `d_local` and `[m, FULL_VOCAB]` in `d_full_ag`.
                        unsafe {
                            ffi::ds_p2p_allgather_logits_f32(
                                d32(rank),
                                d_local[rank].as_ptr(),
                                d_full_ag[rank].as_mut_ptr(),
                                d32(m),
                                d32(LOCAL_VOCAB),
                                st.raw(),
                            )
                        },
                        "g_allgather_logits",
                    )
                })
                .expect("capture allgather graph"),
            );
            g_onebar.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: 1-barrier gather into Rank 0's `d_full_onebar` (`stagger_mode = 0`).
                        unsafe {
                            ffi::ds_p2p_gather_logits_rank0_mode_f32(
                                d32(rank),
                                d_local[rank].as_ptr(),
                                d_full_onebar[rank].as_mut_ptr(),
                                d32(m),
                                d32(LOCAL_VOCAB),
                                0,
                                st.raw(),
                            )
                        },
                        "g_gather_onebar",
                    )
                })
                .expect("capture gather 1-barrier graph"),
            );
            g_stagger.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: staggered pipelined gather into Rank 0's `d_full_stagger` (`stagger_mode = 1`).
                        unsafe {
                            ffi::ds_p2p_gather_logits_rank0_mode_f32(
                                d32(rank),
                                d_local[rank].as_ptr(),
                                d_full_stagger[rank].as_mut_ptr(),
                                d32(m),
                                d32(LOCAL_VOCAB),
                                1,
                                st.raw(),
                            )
                        },
                        "g_gather_stagger",
                    )
                })
                .expect("capture gather stagger graph"),
            );
        }

        // Time 120 back-to-back 4-GPU CUDA-Graph replays (20 warmup + 100 timed) for each variant!
        let allgather_us = time_4gpu_graphs(&g_ag, &streams, 20, 100);
        let onebar_us = time_4gpu_graphs(&g_onebar, &streams, 20, 100);
        let stagger_us = time_4gpu_graphs(&g_stagger, &streams, 20, 100);

        // Verify 100% bit-exactness on Rank 0 against CPU oracle AND allgather reference.
        // SAFETY: device 0 is valid (`dev_count >= 4`).
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let mut got_ag = vec![0.0f32; full_elems];
        let mut got_onebar = vec![0.0f32; full_elems];
        let mut got_stagger = vec![0.0f32; full_elems];
        d_full_ag[0]
            .copy_to_host(&mut got_ag, &streams[0])
            .expect("d2h ag");
        d_full_onebar[0]
            .copy_to_host(&mut got_onebar, &streams[0])
            .expect("d2h onebar");
        d_full_stagger[0]
            .copy_to_host(&mut got_stagger, &streams[0])
            .expect("d2h stagger");
        streams[0].sync().expect("sync rank 0");

        let exp_bits: Vec<u32> = expected_full.iter().copied().map(f32::to_bits).collect();
        let ag_bits: Vec<u32> = got_ag.iter().copied().map(f32::to_bits).collect();
        let onebar_bits: Vec<u32> = got_onebar.iter().copied().map(f32::to_bits).collect();
        let stagger_bits: Vec<u32> = got_stagger.iter().copied().map(f32::to_bits).collect();
        assert_eq!(ag_bits, exp_bits, "allgather_logits_f32 mismatch vs oracle at m={m}");
        assert_eq!(onebar_bits, exp_bits, "gather_logits_rank0(STAGGER=false) mismatch at m={m}");
        assert_eq!(stagger_bits, exp_bits, "gather_logits_rank0(STAGGER=true) mismatch at m={m}");

        // Verify follower ranks' output buffers were NEVER written by gather_logits_rank0!
        for rank in 1..4usize {
            // SAFETY: `rank` is in `1..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let mut f_onebar = vec![0.0f32; full_elems];
            let mut f_stagger = vec![0.0f32; full_elems];
            d_full_onebar[rank]
                .copy_to_host(&mut f_onebar, &streams[rank])
                .expect("d2h follower onebar");
            d_full_stagger[rank]
                .copy_to_host(&mut f_stagger, &streams[rank])
                .expect("d2h follower stagger");
            streams[rank].sync().expect("sync follower");
            assert!(
                f_onebar.iter().all(|v| v.to_bits() == FOLLOWER_SENTINEL.to_bits()),
                "gather_logits_rank0(STAGGER=false) unexpectedly wrote follower rank={rank} full_logits_out at m={m}"
            );
            assert!(
                f_stagger.iter().all(|v| v.to_bits() == FOLLOWER_SENTINEL.to_bits()),
                "gather_logits_rank0(STAGGER=true) unexpectedly wrote follower rank={rank} full_logits_out at m={m}"
            );
        }

        // Also verify default auto dispatcher (`ds_p2p_gather_logits_rank0_f32`) bit-exactness.
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let h_zero = vec![0.0f32; full_elems];
        let mut d_auto_r0 = DeviceBuf::from_slice(&h_zero, &streams[0]).expect("alloc auto r0");
        streams[0].sync().expect("sync auto init");
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let out_ptr = if rank == 0 {
                d_auto_r0.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            check_cuda(
                // SAFETY: rank 0 writes `d_auto_r0`; followers pass null (never dereferenced).
                unsafe {
                    ffi::ds_p2p_gather_logits_rank0_f32(
                        d32(rank),
                        d_local[rank].as_ptr(),
                        out_ptr,
                        d32(m),
                        d32(LOCAL_VOCAB),
                        streams[rank].raw(),
                    )
                },
                "gather_auto",
            )
            .expect("gather auto launch");
        }
        sync_all_ranks(&streams);
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let mut got_auto = vec![0.0f32; full_elems];
        d_auto_r0
            .copy_to_host(&mut got_auto, &streams[0])
            .expect("d2h auto");
        streams[0].sync().expect("sync auto");
        let auto_bits: Vec<u32> = got_auto.iter().copied().map(f32::to_bits).collect();
        assert_eq!(auto_bits, exp_bits, "gather_logits_rank0(auto) mismatch at m={m}");

        let per_rank_kib = f64_of(local_elems * std::mem::size_of::<f32>()) / 1024.0;
        eprintln!(
            "P2P_LOGITS 4-GPU m={m:2} ({per_rank_kib:6.1} KiB/rank): allgather={allgather_us:6.2}us | gather_1bar={onebar_us:6.2}us ({:+.2}us) | gather_stag={stagger_us:6.2}us ({:+.2}us)",
            onebar_us - allgather_us,
            stagger_us - allgather_us,
        );
    }

    #[test]
    fn test_p2p_4gpu_gather_logits_rank0_and_broadcast_exact_and_bench() {
        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            return;
        }
        let _restore = RestoreDev0;
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init");

        assert_p2p_gather_and_sharded_markov_preconditions();

        for &m in &[1usize, 5, 6, 8, 16] {
            run_p2p_4gpu_gather_logits_case(m);
        }

        // Verify + benchmark ds_p2p_broadcast_u32_from_rank0 at n = 1, 8, 16, 64.
        for &n in &[1usize, 8, 16, 64] {
            let expected: Vec<u32> = (0..n)
                .map(|i| u32::try_from(1_000 + i * 7_919).expect("u32"))
                .collect();
            let mut streams = Vec::with_capacity(4);
            let mut d_bufs = Vec::with_capacity(4);
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                let st = CudaStream::new().expect("bcast stream");
                let init = if rank == 0 {
                    expected.clone()
                } else {
                    vec![0xDEAD_BEEFu32; n]
                };
                d_bufs.push(DeviceBuf::from_slice(&init, &st).expect("alloc bcast buf"));
                st.sync().expect("sync bcast init");
                streams.push(st);
            }
            let mut graphs = Vec::with_capacity(4);
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                graphs.push(
                    CudaGraphExec::capture(&streams[rank], |st| {
                        check_cuda(
                            // SAFETY: `d_bufs[rank]` holds `n` u32 elements live on `st`.
                            unsafe {
                                ffi::ds_p2p_broadcast_u32_from_rank0(
                                    d32(rank),
                                    d_bufs[rank].as_mut_ptr(),
                                    d32(n),
                                    st.raw(),
                                )
                            },
                            "g_bcast_u32",
                        )
                    })
                    .expect("capture bcast graph"),
                );
            }
            let bcast_us = time_4gpu_graphs(&graphs, &streams, 20, 100);
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                let mut got = vec![0u32; n];
                d_bufs[rank]
                    .copy_to_host(&mut got, &streams[rank])
                    .expect("d2h bcast");
                streams[rank].sync().expect("sync bcast check");
                assert_eq!(
                    got, expected,
                    "ds_p2p_broadcast_u32_from_rank0 mismatch at n={n} rank={rank}"
                );
            }
            eprintln!("P2P_BCAST_U32 4-GPU n={n:2}: {bcast_us:5.2}us/call");
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs end-to-end 4-GPU bit-exact comparison of unsharded vs sharded T>0 Markov draft + rejection sampling + CUDA-Graph timing"
    )]
    fn run_p2p_4gpu_sharded_markov_case(
        label: &str,
        nb: usize,
        ks: usize,
        temps_in: &[f32],
        top_ps_in: &[f32],
        h_m_embed: &[u16],
        h_m_head_full: &[u16],
    ) {
        const LOCAL_VOCAB: usize = 32_320;
        const FULL_VOCAB: usize = LOCAL_VOCAB * 4;
        const MARKOV_RANK: usize = 256;

        let head_rows = nb * ks;
        let stride = ks + 1;

        let mut streams = Vec::with_capacity(4);
        let mut d_m_embed = Vec::with_capacity(4);
        let mut d_m_head_full = Vec::with_capacity(4);
        let mut d_m_head_shard = Vec::with_capacity(4);
        let mut d_local_ref = Vec::with_capacity(4);
        let mut d_local_new = Vec::with_capacity(4);
        let mut d_full_ref = Vec::with_capacity(4);
        let mut d_full_new = Vec::with_capacity(4);
        let mut d_out_ids_ref = Vec::with_capacity(4);
        let mut d_out_ids_new = Vec::with_capacity(4);
        let mut d_temps = Vec::with_capacity(4);
        let mut d_top_ps = Vec::with_capacity(4);
        let mut d_rng_u = Vec::with_capacity(4);

        let first_toks: Vec<u32> = (0..nb)
            .map(|s| u32::try_from((s * 17_389 + 42) % FULL_VOCAB).expect("first tok"))
            .collect();
        let rng_vals: Vec<f32> = (0..head_rows)
            .map(|i| (sh((i * 37 + 11) % 997) + 0.5) / 997.0)
            .collect();

        // Build realistic peaked + noisy sharded base logits (distinct hot tokens across all 4 rank shards!).
        let mut h_local_init: Vec<Vec<f32>> = vec![vec![0.0f32; head_rows * LOCAL_VOCAB]; 4];
        for step_j in 0..ks {
            for s in 0..nb {
                let row = step_j * nb + s;
                for (rank, rank_logits) in h_local_init.iter_mut().enumerate() {
                    let slice = &mut rank_logits[row * LOCAL_VOCAB..(row + 1) * LOCAL_VOCAB];
                    for (col, slot) in slice.iter_mut().enumerate() {
                        let g_v = rank * LOCAL_VOCAB + col;
                        let base = ((sh((g_v * 13 + row * 7 + 5) % 251) - 125.0) * 0.01) - 6.0;
                        *slot = base;
                    }
                    // Inject 4 peaked candidates per shard so top-p & categorical draw span all 4 ranks.
                    for c in 0..4usize {
                        let col = (step_j * 4_099 + s * 1_031 + rank * 509 + c * 73) % LOCAL_VOCAB;
                        slice[col] = 2.5 - sh(c) * 0.45 + sh((rank + step_j + s) % 4) * 0.18;
                    }
                }
            }
        }

        for (rank, rank_init) in h_local_init.iter().enumerate() {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let st = CudaStream::new().expect("markov stream");
            let shard_off = rank * LOCAL_VOCAB * MARKOV_RANK;
            let shard_len = LOCAL_VOCAB * MARKOV_RANK;
            d_m_embed.push(DeviceBuf::from_slice(h_m_embed, &st).expect("alloc m_embed"));
            d_m_head_full.push(DeviceBuf::from_slice(h_m_head_full, &st).expect("alloc m_head_full"));
            d_m_head_shard.push(
                DeviceBuf::from_slice(&h_m_head_full[shard_off..shard_off + shard_len], &st)
                    .expect("alloc m_head_shard"),
            );
            d_local_ref.push(DeviceBuf::from_slice(rank_init, &st).expect("local_ref"));
            d_local_new.push(DeviceBuf::from_slice(rank_init, &st).expect("local_new"));
            d_full_ref.push(DeviceBuf::<f32>::alloc(head_rows * FULL_VOCAB).expect("full_ref"));
            d_full_new.push(DeviceBuf::<f32>::alloc(head_rows * FULL_VOCAB).expect("full_new"));

            let mut out_ref = UvaPinnedBuf::<u32>::alloc((ks + 1) * nb).expect("out_ref");
            let mut out_new = UvaPinnedBuf::<u32>::alloc((ks + 1) * nb).expect("out_new");
            out_ref.as_mut_slice()[..nb].copy_from_slice(&first_toks);
            out_new.as_mut_slice()[..nb].copy_from_slice(&first_toks);
            d_out_ids_ref.push(out_ref);
            d_out_ids_new.push(out_new);

            let mut temp_buf = UvaPinnedBuf::<f32>::alloc(nb).expect("temps");
            let mut top_p_buf = UvaPinnedBuf::<f32>::alloc(nb).expect("top_ps");
            let mut rng_buf = UvaPinnedBuf::<f32>::alloc(head_rows).expect("rng_u");
            temp_buf.as_mut_slice().copy_from_slice(&temps_in[..nb]);
            top_p_buf.as_mut_slice().copy_from_slice(&top_ps_in[..nb]);
            rng_buf.as_mut_slice().copy_from_slice(&rng_vals);
            d_temps.push(temp_buf);
            d_top_ps.push(top_p_buf);
            d_rng_u.push(rng_buf);

            st.sync().expect("sync init");
            streams.push(st);
        }

        // Prepare Rank-0 target logits & reject sampling buffers to verify saved DsDistMeta bit-exactness!
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let target_rows = nb * stride;
        let mut h_target = vec![-6.0f32; target_rows * FULL_VOCAB];
        for s in 0..nb {
            for k in 0..stride {
                let t_row = s * stride + k;
                let dst = &mut h_target[t_row * FULL_VOCAB..(t_row + 1) * FULL_VOCAB];
                for rank in 0..4usize {
                    for c in 0..4usize {
                        let col = (k.min(ks - 1) * 4_099 + s * 1_031 + rank * 509 + c * 73) % LOCAL_VOCAB;
                        dst[rank * LOCAL_VOCAB + col] =
                            2.4 - sh(c) * 0.42 + sh((rank + k + s + 1) % 4) * 0.16;
                    }
                }
            }
        }
        let d_target = DeviceBuf::from_slice(&h_target, &streams[0]).expect("alloc target");
        let mut d_draft_batch_ref =
            DeviceBuf::<f32>::alloc(head_rows * FULL_VOCAB).expect("draft_batch_ref");
        let mut d_draft_batch_new =
            DeviceBuf::<f32>::alloc(head_rows * FULL_VOCAB).expect("draft_batch_new");
        let mut d_batch_ids = UvaPinnedBuf::<u32>::alloc(head_rows).expect("batch_ids");
        let mut d_rej_params = UvaPinnedBuf::<f32>::alloc(nb * 8).expect("rej_params");
        for s in 0..nb {
            let p = &mut d_rej_params.as_mut_slice()[s * 8..(s + 1) * 8];
            p[0] = temps_in[s];
            p[1] = top_ps_in[s];
            for (k, slot) in p[2..7].iter_mut().enumerate() {
                *slot = (sh((s * 19 + k * 29 + 3) % 101) + 0.5) / 101.0;
            }
            p[7] = (sh((s * 41 + 7) % 103) + 0.5) / 103.0;
        }
        let mut d_rej_toks_ref = UvaPinnedBuf::<u32>::alloc(nb * 6).expect("rej_toks_ref");
        let mut d_rej_cnt_ref = UvaPinnedBuf::<u32>::alloc(nb).expect("rej_cnt_ref");
        let mut d_rej_toks_new = UvaPinnedBuf::<u32>::alloc(nb * 6).expect("rej_toks_new");
        let mut d_rej_cnt_new = UvaPinnedBuf::<u32>::alloc(nb).expect("rej_cnt_new");
        streams[0].sync().expect("sync target init");
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // 1. Run OLD unsharded reference: launch P2P allgather across ALL 4 ranks BEFORE any
        //    lazy `cudaMalloc` inside `ds_dspark_markov_add_sample_*` (which syncs the device!).
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            check_cuda(
                // SAFETY: all 4 ranks gather `[head_rows, LOCAL_VOCAB]` into `d_full_ref`.
                unsafe {
                    ffi::ds_p2p_allgather_logits_f32(
                        d32(rank),
                        d_local_ref[rank].as_ptr(),
                        d_full_ref[rank].as_mut_ptr(),
                        d32(head_rows),
                        d32(LOCAL_VOCAB),
                        streams[rank].raw(),
                    )
                },
                "ref_allgather",
            )
            .expect("ref allgather");
        }
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            let st = streams[rank].raw();
            for step_j in 0..ks {
                // SAFETY: `step_j < ks` stays within `d_full_ref`, `d_out_ids_ref`, `d_rng_u`.
                let logits_step = unsafe { d_full_ref[rank].as_mut_ptr().add(step_j * nb * FULL_VOCAB) };
                // SAFETY: `step_j * nb < (ks + 1) * nb`.
                let prev_toks = unsafe { d_out_ids_ref[rank].as_ptr().add(step_j * nb) };
                // SAFETY: `(step_j + 1) * nb < (ks + 1) * nb`.
                let out_toks = unsafe { d_out_ids_ref[rank].as_mut_ptr().add((step_j + 1) * nb) };
                // SAFETY: `step_j * nb < head_rows`.
                let rng_ptr = unsafe { d_rng_u[rank].as_ptr().add(step_j * nb) };
                if nb == 1 {
                    check_cuda(
                        // SAFETY: single-stream unsharded Markov add + top-p sample + save_meta.
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                logits_step,
                                d_m_embed[rank].as_ptr(),
                                d_m_head_full[rank].as_ptr(),
                                prev_toks,
                                d_temps[rank].as_ptr(),
                                d_top_ps[rank].as_ptr(),
                                rng_ptr,
                                out_toks,
                                d32(FULL_VOCAB),
                                d32(MARKOV_RANK),
                                d32(6 + step_j),
                                st,
                            )
                        },
                        "ref_markov_b1",
                    )
                    .expect("ref markov b1");
                } else {
                    check_cuda(
                        // SAFETY: batched unsharded Markov add + top-p sample + save_meta.
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_batch_save_meta_f32(
                                logits_step,
                                d_m_embed[rank].as_ptr(),
                                d_m_head_full[rank].as_ptr(),
                                prev_toks,
                                d_temps[rank].as_ptr(),
                                d_top_ps[rank].as_ptr(),
                                rng_ptr,
                                out_toks,
                                d32(nb),
                                d32(FULL_VOCAB),
                                d32(MARKOV_RANK),
                                d32(96 + step_j * nb),
                                st,
                            )
                        },
                        "ref_markov_batch",
                    )
                    .expect("ref markov batch");
                }
            }
        }
        sync_all_ranks(&streams);

        // Run Rank-0 downstream rejection sampling reusing reference ws->meta!
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        if nb == 1 {
            // SAFETY: `d_out_ids_ref[0]` has `ks + 1 = 6` elements.
            let draft_ids_ptr = unsafe { d_out_ids_ref[0].as_ptr().add(1) };
            check_cuda(
                // SAFETY: reuses `ws->meta[6..11]` written by `ref_markov_b1`.
                unsafe {
                    ffi::ds_dspark_reject_sample_b6_reuse_f32(
                        d_target.as_ptr(),
                        d_full_ref[0].as_ptr(),
                        draft_ids_ptr,
                        d_rej_params.as_ptr(),
                        d_rej_toks_ref.as_mut_ptr(),
                        d_rej_cnt_ref.as_mut_ptr(),
                        d32(FULL_VOCAB),
                        streams[0].raw(),
                    )
                },
                "ref_reject_b6",
            )
            .expect("ref reject b6");
        } else {
            let out_slice = d_out_ids_ref[0].as_slice();
            for s in 0..nb {
                for j in 0..ks {
                    d_batch_ids.as_mut_slice()[s * ks + j] = out_slice[(j + 1) * nb + s];
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let row_bytes = FULL_VOCAB * std::mem::size_of::<f32>();
            for step_j in 0..ks {
                for s in 0..nb {
                    // SAFETY: within `d_full_ref[0]`.
                    let src = unsafe { d_full_ref[0].as_ptr().add((step_j * nb + s) * FULL_VOCAB) };
                    // SAFETY: within `d_draft_batch_ref`.
                    let dst = unsafe { d_draft_batch_ref.as_mut_ptr().add((s * ks + step_j) * FULL_VOCAB) };
                    check_cuda(
                        // SAFETY: disjoint device buffers on `streams[0]`.
                        unsafe { ffi::ds_cuda_memcpy_d2d(dst.cast(), src.cast(), row_bytes, streams[0].raw()) },
                        "ref_transpose_d2d",
                    )
                    .expect("ref transpose d2d");
                }
            }
            check_cuda(
                // SAFETY: transposes `ws->meta[96..96+nb*ks]` -> `[64..64+nb*ks]`.
                unsafe { ffi::ds_dspark_stash_draft_meta_transpose(64, 96, d32(nb), d32(ks), streams[0].raw()) },
                "ref_stash_meta_transpose",
            )
            .expect("ref stash meta");
            check_cuda(
                // SAFETY: reuses `ws->meta[64..64+nb*ks]` for batched rejection sampling.
                unsafe {
                    ffi::ds_dspark_reject_sample_batch_reuse_f32(
                        d_target.as_ptr(),
                        d_draft_batch_ref.as_ptr(),
                        d_batch_ids.as_ptr(),
                        d_rej_params.as_ptr(),
                        d_rej_toks_ref.as_mut_ptr(),
                        d_rej_cnt_ref.as_mut_ptr(),
                        d32(nb),
                        d32(ks),
                        64,
                        d32(FULL_VOCAB),
                        streams[0].raw(),
                    )
                },
                "ref_reject_batch",
            )
            .expect("ref reject batch");
        }
        streams[0].sync().expect("sync ref reject");

        let mut h_full_ref = vec![0.0f32; head_rows * FULL_VOCAB];
        d_full_ref[0]
            .copy_to_host(&mut h_full_ref, &streams[0])
            .expect("d2h full_ref");
        streams[0].sync().expect("sync d2h ref");
        let ref_out_ids: Vec<u32> = d_out_ids_ref[0].as_slice().to_vec();
        let ref_rej_cnt: Vec<u32> = d_rej_cnt_ref.as_slice().to_vec();
        let ref_rej_toks: Vec<u32> = d_rej_toks_ref.as_slice().to_vec();

        // 2. Run NEW sharded pipeline (`step_j` outer loop keeps every 4-GPU P2P collective submitted
        //    across all 4 ranks before Rank 0's sampler or next collective!).
        for step_j in 0..ks {
            let save_meta_base = if nb == 1 { 6 + step_j } else { 96 + step_j * nb };
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                let st = streams[rank].raw();
                // SAFETY: `step_j * nb < head_rows`.
                let local_step = unsafe { d_local_new[rank].as_mut_ptr().add(step_j * nb * LOCAL_VOCAB) };
                // SAFETY: `step_j * nb < head_rows`.
                let full_step = unsafe { d_full_new[rank].as_mut_ptr().add(step_j * nb * FULL_VOCAB) };
                // SAFETY: `step_j * nb < (ks + 1) * nb`.
                let prev_toks = unsafe { d_out_ids_new[rank].as_ptr().add(step_j * nb) };
                check_cuda(
                    // SAFETY: sharded Markov bigram add over `[nb, LOCAL_VOCAB]` using this rank's 16.5 MB shard.
                    unsafe {
                        ffi::ds_dspark_markov_add_local_f32(
                            local_step,
                            d_m_embed[rank].as_ptr(),
                            d_m_head_shard[rank].as_ptr(),
                            prev_toks,
                            d32(nb),
                            d32(LOCAL_VOCAB),
                            d32(FULL_VOCAB),
                            d32(MARKOV_RANK),
                            st,
                        )
                    },
                    "new_markov_add_local",
                )
                .expect("new markov add local");
                check_cuda(
                    // SAFETY: gathers `[nb, LOCAL_VOCAB]` into Rank 0's `full_step`.
                    unsafe {
                        ffi::ds_p2p_gather_logits_rank0_f32(
                            d32(rank),
                            local_step,
                            full_step,
                            d32(nb),
                            d32(LOCAL_VOCAB),
                            st,
                        )
                    },
                    "new_gather_rank0",
                )
                .expect("new gather rank0");
            }
            // SAFETY: device 0 is valid.
            check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
            // SAFETY: `step_j * nb < head_rows`.
            let full_step_r0 = unsafe { d_full_new[0].as_ptr().add(step_j * nb * FULL_VOCAB) };
            // SAFETY: `step_j * nb < (ks + 1) * nb`.
            let prev_toks_r0 = unsafe { d_out_ids_new[0].as_ptr().add(step_j * nb) };
            // SAFETY: `(step_j + 1) * nb < (ks + 1) * nb`.
            let out_toks_r0 = unsafe { d_out_ids_new[0].as_mut_ptr().add((step_j + 1) * nb) };
            // SAFETY: `step_j * nb < head_rows`.
            let rng_ptr_r0 = unsafe { d_rng_u[0].as_ptr().add(step_j * nb) };
            check_cuda(
                // SAFETY: Rank 0 samples `nb` tokens from `full_step_r0` and saves exact `DsDistMeta`.
                unsafe {
                    ffi::ds_sample_top_p_save_meta_f32(
                        full_step_r0,
                        prev_toks_r0,
                        d_temps[0].as_ptr(),
                        d_top_ps[0].as_ptr(),
                        rng_ptr_r0,
                        out_toks_r0,
                        d32(nb),
                        d32(FULL_VOCAB),
                        d32(save_meta_base),
                        streams[0].raw(),
                    )
                },
                "new_sample_save_meta",
            )
            .expect("new sample save meta");
            if step_j + 1 < ks {
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                        .expect("set_device");
                    // SAFETY: `(step_j + 1) * nb < (ks + 1) * nb`.
                    let out_toks = unsafe { d_out_ids_new[rank].as_mut_ptr().add((step_j + 1) * nb) };
                    check_cuda(
                        // SAFETY: broadcasts `nb` sampled token IDs from Rank 0 to peers for `step_j + 1`.
                        unsafe {
                            ffi::ds_p2p_broadcast_u32_from_rank0(
                                d32(rank),
                                out_toks,
                                d32(nb),
                                streams[rank].raw(),
                            )
                        },
                        "new_bcast_toks",
                    )
                    .expect("new bcast toks");
                }
            }
        }
        sync_all_ranks(&streams);

        // Run Rank-0 downstream rejection sampling reusing NEW sharded ws->meta!
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        if nb == 1 {
            // SAFETY: `d_out_ids_new[0]` has `ks + 1 = 6` elements.
            let draft_ids_ptr = unsafe { d_out_ids_new[0].as_ptr().add(1) };
            check_cuda(
                // SAFETY: reuses `ws->meta[6..11]` written by `ds_sample_top_p_save_meta_f32`.
                unsafe {
                    ffi::ds_dspark_reject_sample_b6_reuse_f32(
                        d_target.as_ptr(),
                        d_full_new[0].as_ptr(),
                        draft_ids_ptr,
                        d_rej_params.as_ptr(),
                        d_rej_toks_new.as_mut_ptr(),
                        d_rej_cnt_new.as_mut_ptr(),
                        d32(FULL_VOCAB),
                        streams[0].raw(),
                    )
                },
                "new_reject_b6",
            )
            .expect("new reject b6");
        } else {
            let out_slice = d_out_ids_new[0].as_slice();
            for s in 0..nb {
                for j in 0..ks {
                    d_batch_ids.as_mut_slice()[s * ks + j] = out_slice[(j + 1) * nb + s];
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let row_bytes = FULL_VOCAB * std::mem::size_of::<f32>();
            for step_j in 0..ks {
                for s in 0..nb {
                    // SAFETY: within `d_full_new[0]`.
                    let src = unsafe { d_full_new[0].as_ptr().add((step_j * nb + s) * FULL_VOCAB) };
                    // SAFETY: within `d_draft_batch_new`.
                    let dst = unsafe { d_draft_batch_new.as_mut_ptr().add((s * ks + step_j) * FULL_VOCAB) };
                    check_cuda(
                        // SAFETY: disjoint device buffers on `streams[0]`.
                        unsafe { ffi::ds_cuda_memcpy_d2d(dst.cast(), src.cast(), row_bytes, streams[0].raw()) },
                        "new_transpose_d2d",
                    )
                    .expect("new transpose d2d");
                }
            }
            check_cuda(
                // SAFETY: transposes `ws->meta[96..96+nb*ks]` -> `[64..64+nb*ks]`.
                unsafe { ffi::ds_dspark_stash_draft_meta_transpose(64, 96, d32(nb), d32(ks), streams[0].raw()) },
                "new_stash_meta_transpose",
            )
            .expect("new stash meta");
            check_cuda(
                // SAFETY: reuses `ws->meta[64..64+nb*ks]` for batched rejection sampling.
                unsafe {
                    ffi::ds_dspark_reject_sample_batch_reuse_f32(
                        d_target.as_ptr(),
                        d_draft_batch_new.as_ptr(),
                        d_batch_ids.as_ptr(),
                        d_rej_params.as_ptr(),
                        d_rej_toks_new.as_mut_ptr(),
                        d_rej_cnt_new.as_mut_ptr(),
                        d32(nb),
                        d32(ks),
                        64,
                        d32(FULL_VOCAB),
                        streams[0].raw(),
                    )
                },
                "new_reject_batch",
            )
            .expect("new reject batch");
        }
        streams[0].sync().expect("sync new reject");

        let mut h_full_new = vec![0.0f32; head_rows * FULL_VOCAB];
        d_full_new[0]
            .copy_to_host(&mut h_full_new, &streams[0])
            .expect("d2h full_new");
        streams[0].sync().expect("sync d2h new");

        // Assert 100% BIT-EXACT logits, sampled token IDs, and downstream rejection sampling!
        let ref_bits: Vec<u32> = h_full_ref.iter().copied().map(f32::to_bits).collect();
        let new_bits: Vec<u32> = h_full_new.iter().copied().map(f32::to_bits).collect();
        assert_eq!(
            new_bits, ref_bits,
            "sharded Markov draft_logits bit mismatch vs unsharded reference ({label})"
        );
        assert_eq!(
            d_out_ids_new[0].as_slice(),
            ref_out_ids.as_slice(),
            "sharded Markov sampled d_out_ids mismatch vs unsharded reference ({label})"
        );
        assert_eq!(
            d_rej_cnt_new.as_slice(),
            ref_rej_cnt.as_slice(),
            "downstream rejection count mismatch ({label})"
        );
        for (s, &cnt_u32) in ref_rej_cnt.iter().enumerate() {
            let cnt = z32(cnt_u32);
            assert_eq!(
                &d_rej_toks_new.as_slice()[s * 6..s * 6 + cnt],
                &ref_rej_toks[s * 6..s * 6 + cnt],
                "downstream rejection emitted tokens mismatch stream={s} ({label})"
            );
        }

        // 3. Benchmark OLD unsharded vs NEW sharded (1-barrier, staggered, and auto) via 4-GPU CUDA Graphs!
        let mut g_old = Vec::with_capacity(4);

        let capture_sharded = |stagger_mode: i32,
                               streams: &[CudaStream],
                               d_local_buf: &[DeviceBuf<f32>],
                               d_full_buf: &[DeviceBuf<f32>],
                               d_out_buf: &[UvaPinnedBuf<u32>]|
         -> Vec<CudaGraphExec> {
            let mut graphs = Vec::with_capacity(4);
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                    .expect("set_device");
                graphs.push(
                    CudaGraphExec::capture(&streams[rank], |st| {
                        for step_j in 0..ks {
                            // SAFETY: within `d_local_buf[rank]`.
                            let local_step = unsafe {
                                d_local_buf[rank].as_ptr().cast_mut().add(step_j * nb * LOCAL_VOCAB)
                            };
                            // SAFETY: within `d_full_buf[rank]`.
                            let full_step = unsafe {
                                d_full_buf[rank].as_ptr().cast_mut().add(step_j * nb * FULL_VOCAB)
                            };
                            // SAFETY: within `d_out_buf[rank]`.
                            let prev_toks = unsafe { d_out_buf[rank].as_ptr().add(step_j * nb) };
                            // SAFETY: within `d_out_buf[rank]`.
                            let out_toks =
                                unsafe { d_out_buf[rank].as_ptr().cast_mut().add((step_j + 1) * nb) };
                            // SAFETY: within `d_rng_u[rank]`.
                            let rng_ptr = unsafe { d_rng_u[rank].as_ptr().add(step_j * nb) };
                            let save_meta_base = if nb == 1 { 6 + step_j } else { 96 + step_j * nb };
                            check_cuda(
                                // SAFETY: sharded local Markov add inside CUDA graph.
                                unsafe {
                                    ffi::ds_dspark_markov_add_local_f32(
                                        local_step,
                                        d_m_embed[rank].as_ptr(),
                                        d_m_head_shard[rank].as_ptr(),
                                        prev_toks,
                                        d32(nb),
                                        d32(LOCAL_VOCAB),
                                        d32(FULL_VOCAB),
                                        d32(MARKOV_RANK),
                                        st.raw(),
                                    )
                                },
                                "g_new_markov_local",
                            )?;
                            check_cuda(
                                // SAFETY: rank-0 gather inside CUDA graph.
                                unsafe {
                                    ffi::ds_p2p_gather_logits_rank0_mode_f32(
                                        d32(rank),
                                        local_step,
                                        full_step,
                                        d32(nb),
                                        d32(LOCAL_VOCAB),
                                        stagger_mode,
                                        st.raw(),
                                    )
                                },
                                "g_new_gather",
                            )?;
                            if rank == 0 {
                                check_cuda(
                                    // SAFETY: rank-0 sample + save_meta inside CUDA graph.
                                    unsafe {
                                        ffi::ds_sample_top_p_save_meta_f32(
                                            full_step,
                                            prev_toks,
                                            d_temps[0].as_ptr(),
                                            d_top_ps[0].as_ptr(),
                                            rng_ptr,
                                            out_toks,
                                            d32(nb),
                                            d32(FULL_VOCAB),
                                            d32(save_meta_base),
                                            st.raw(),
                                        )
                                    },
                                    "g_new_sample",
                                )?;
                            }
                            if step_j + 1 < ks {
                                check_cuda(
                                    // SAFETY: broadcast sampled token IDs from Rank 0 inside CUDA graph.
                                    unsafe {
                                        ffi::ds_p2p_broadcast_u32_from_rank0(
                                            d32(rank),
                                            out_toks,
                                            d32(nb),
                                            st.raw(),
                                        )
                                    },
                                    "g_new_bcast",
                                )?;
                            }
                        }
                        Ok(())
                    })
                    .expect("capture sharded markov graph"),
                );
            }
            graphs
        };

        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_device")
                .expect("set_device");
            g_old.push(
                CudaGraphExec::capture(&streams[rank], |st| {
                    check_cuda(
                        // SAFETY: old unsharded allgather inside CUDA graph.
                        unsafe {
                            ffi::ds_p2p_allgather_logits_f32(
                                d32(rank),
                                d_local_ref[rank].as_ptr(),
                                d_full_ref[rank].as_ptr().cast_mut(),
                                d32(head_rows),
                                d32(LOCAL_VOCAB),
                                st.raw(),
                            )
                        },
                        "g_old_allgather",
                    )?;
                    for step_j in 0..ks {
                        // SAFETY: within `d_full_ref[rank]`.
                        let logits_step = unsafe {
                            d_full_ref[rank].as_ptr().cast_mut().add(step_j * nb * FULL_VOCAB)
                        };
                        // SAFETY: within `d_out_ids_ref[rank]`.
                        let prev_toks = unsafe { d_out_ids_ref[rank].as_ptr().add(step_j * nb) };
                        // SAFETY: within `d_out_ids_ref[rank]`.
                        let out_toks =
                            unsafe { d_out_ids_ref[rank].as_ptr().cast_mut().add((step_j + 1) * nb) };
                        // SAFETY: within `d_rng_u[rank]`.
                        let rng_ptr = unsafe { d_rng_u[rank].as_ptr().add(step_j * nb) };
                        if nb == 1 {
                            check_cuda(
                                // SAFETY: old unsharded single-stream Markov add + sample inside CUDA graph.
                                unsafe {
                                    ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                        logits_step,
                                        d_m_embed[rank].as_ptr(),
                                        d_m_head_full[rank].as_ptr(),
                                        prev_toks,
                                        d_temps[rank].as_ptr(),
                                        d_top_ps[rank].as_ptr(),
                                        rng_ptr,
                                        out_toks,
                                        d32(FULL_VOCAB),
                                        d32(MARKOV_RANK),
                                        d32(6 + step_j),
                                        st.raw(),
                                    )
                                },
                                "g_old_markov_b1",
                            )?;
                        } else {
                            check_cuda(
                                // SAFETY: old unsharded batched Markov add + sample inside CUDA graph.
                                unsafe {
                                    ffi::ds_dspark_markov_add_sample_batch_save_meta_f32(
                                        logits_step,
                                        d_m_embed[rank].as_ptr(),
                                        d_m_head_full[rank].as_ptr(),
                                        prev_toks,
                                        d_temps[rank].as_ptr(),
                                        d_top_ps[rank].as_ptr(),
                                        rng_ptr,
                                        out_toks,
                                        d32(nb),
                                        d32(FULL_VOCAB),
                                        d32(MARKOV_RANK),
                                        d32(96 + step_j * nb),
                                        st.raw(),
                                    )
                                },
                                "g_old_markov_batch",
                            )?;
                        }
                    }
                    Ok(())
                })
                .expect("capture old markov graph"),
            );
        }

        let g_new_onebar = capture_sharded(0, &streams, &d_local_new, &d_full_new, &d_out_ids_new);
        let g_new_stagger = capture_sharded(1, &streams, &d_local_new, &d_full_new, &d_out_ids_new);
        let g_new_auto = capture_sharded(-1, &streams, &d_local_new, &d_full_new, &d_out_ids_new);

        let old_us = time_4gpu_graphs(&g_old, &streams, 10, 50);
        let onebar_us = time_4gpu_graphs(&g_new_onebar, &streams, 10, 50);
        let stagger_us = time_4gpu_graphs(&g_new_stagger, &streams, 10, 50);
        let auto_us = time_4gpu_graphs(&g_new_auto, &streams, 10, 50);
        eprintln!(
            "DSPARK_PROB_DRAFT 4-GPU {label} (nb={nb} ks={ks}): old_unsharded={old_us:6.2}us | new_1bar={onebar_us:6.2}us ({:+.2}us) | new_stag={stagger_us:6.2}us ({:+.2}us) | new_auto={auto_us:6.2}us ({:+.2}us)",
            onebar_us - old_us,
            stagger_us - old_us,
            auto_us - old_us,
        );
    }

    fn assert_sample_top_p_save_meta_invalid_prev_tok(full_vocab: usize) {
        const MIXED_NB: usize = 4;

        // SAFETY: device 0 is valid (`dev_count >= 4`).
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let st0 = CudaStream::new().expect("invalid prev stream");
        let h_logits_valid = vec![1.0f32; MIXED_NB * full_vocab];
        let d_logits_valid = DeviceBuf::from_slice(&h_logits_valid, &st0).expect("logits_valid");
        let mut d_prev_inv = UvaPinnedBuf::<u32>::alloc(MIXED_NB).expect("prev_inv");
        let mut d_temp = UvaPinnedBuf::<f32>::alloc(MIXED_NB).expect("temp");
        let mut d_top_p = UvaPinnedBuf::<f32>::alloc(MIXED_NB).expect("top_p");
        let mut d_rng_u = UvaPinnedBuf::<f32>::alloc(MIXED_NB).expect("rng_u");
        let mut d_out_id = UvaPinnedBuf::<u32>::alloc(MIXED_NB).expect("out_id");

        // 1. nb=1 invalid prev_tok -> must emit DS_INVALID_TOKEN_ID (`u32::MAX`).
        d_prev_inv.as_mut_slice()[0] = u32::MAX;
        d_temp.as_mut_slice()[0] = 1.0;
        d_top_p.as_mut_slice()[0] = 1.0;
        d_rng_u.as_mut_slice()[0] = 0.5;
        d_out_id.as_mut_slice()[0] = 0;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            // SAFETY: all buffers live on `st0` until sync below.
            unsafe {
                ffi::ds_sample_top_p_save_meta_f32(
                    d_logits_valid.as_ptr(),
                    d_prev_inv.as_ptr(),
                    d_temp.as_ptr(),
                    d_top_p.as_ptr(),
                    d_rng_u.as_ptr(),
                    d_out_id.as_mut_ptr(),
                    1,
                    d32(full_vocab),
                    6,
                    st0.raw(),
                )
            },
            "sample_invalid_prev_tok_b1",
        )
        .expect("sample invalid prev_tok b1");
        st0.sync().expect("sync invalid prev_tok b1");
        assert_eq!(
            d_out_id.as_slice()[0],
            u32::MAX,
            "nb=1 invalid prev_tok >= vocab must propagate DS_INVALID_TOKEN_ID"
        );

        // 2. nb=4 mixed valid/invalid prev_toks (`[10, MAX, 20, MAX]`): valid streams sample valid tokens,
        //    invalid streams independently propagate DS_INVALID_TOKEN_ID without corrupting neighbors.
        d_prev_inv.as_mut_slice().copy_from_slice(&[10, u32::MAX, 20, u32::MAX]);
        d_temp.as_mut_slice().copy_from_slice(&[1.0, 1.0, 0.8, 0.8]);
        d_top_p.as_mut_slice().copy_from_slice(&[1.0, 0.9, 0.9, 1.0]);
        d_rng_u.as_mut_slice().copy_from_slice(&[0.25, 0.5, 0.75, 0.5]);
        d_out_id.as_mut_slice().fill(0x1234_5678);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            // SAFETY: all buffers live on `st0` until sync below; `save_meta_base=96 >= nb=4`.
            unsafe {
                ffi::ds_sample_top_p_save_meta_f32(
                    d_logits_valid.as_ptr(),
                    d_prev_inv.as_ptr(),
                    d_temp.as_ptr(),
                    d_top_p.as_ptr(),
                    d_rng_u.as_ptr(),
                    d_out_id.as_mut_ptr(),
                    d32(MIXED_NB),
                    d32(full_vocab),
                    96,
                    st0.raw(),
                )
            },
            "sample_mixed_prev_tok_b4",
        )
        .expect("sample mixed prev_tok b4");
        st0.sync().expect("sync mixed prev_tok b4");
        let got = d_out_id.as_slice();
        assert!(
            z32(got[0]) < full_vocab && z32(got[2]) < full_vocab,
            "nb=4 valid streams must emit in-range tokens (got {got:?})"
        );
        assert_eq!(
            got[1],
            u32::MAX,
            "nb=4 stream 1 invalid prev_tok must emit DS_INVALID_TOKEN_ID"
        );
        assert_eq!(
            got[3],
            u32::MAX,
            "nb=4 stream 3 invalid prev_tok must emit DS_INVALID_TOKEN_ID"
        );
    }

    #[test]
    fn test_p2p_4gpu_sharded_markov_prob_draft_exact_and_bench() {
        const FULL_VOCAB: usize = 129_280;
        const MARKOV_RANK: usize = 256;

        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            return;
        }
        let _restore = RestoreDev0;
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init");

        // Build deterministic BF16 Markov tables once on host (~0.04 scale keeps 60 graph replays finite).
        let h_m_embed: Vec<u16> = (0..FULL_VOCAB * MARKOV_RANK)
            .map(|i| {
                let v = (sh((i * 7 + 3) % 41) - 20.0) * 0.0025;
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let h_m_head_full: Vec<u16> = (0..FULL_VOCAB * MARKOV_RANK)
            .map(|i| {
                let v = (sh((i * 11 + 5) % 43) - 21.0) * 0.0025;
                bf16::from_f32(v).to_bits()
            })
            .collect();

        // 1. nb=1, ks=5 production default (T=1.0, top_p=1.0) and tight nucleus (T=0.75, top_p=0.90).
        run_p2p_4gpu_sharded_markov_case(
            "b1_t1_p1",
            1,
            5,
            &[1.0],
            &[1.0],
            &h_m_embed,
            &h_m_head_full,
        );
        run_p2p_4gpu_sharded_markov_case(
            "b1_t075_p090",
            1,
            5,
            &[0.75],
            &[0.90],
            &h_m_embed,
            &h_m_head_full,
        );

        // 2. nb=6, ks=5 (production max_draft_streams=6 chunk, 30 <= 32 meta slots).
        run_p2p_4gpu_sharded_markov_case(
            "b6_ks5_mixed",
            6,
            5,
            &[1.0, 0.8, 0.6, 0.0, 1.2, 0.9],
            &[1.0, 0.92, 0.85, 1.0, 0.95, 1.0],
            &h_m_embed,
            &h_m_head_full,
        );

        // 3. nb=8, ks=4 (exact MB_MAX_ROWS=128 boundary: 96 + 8*4 = 128).
        run_p2p_4gpu_sharded_markov_case(
            "b8_ks4_mixed",
            8,
            4,
            &[1.0, 0.8, 0.6, 0.0, 1.2, 0.9, 0.7, 1.0],
            &[1.0, 0.92, 0.85, 1.0, 0.95, 1.0, 0.88, 0.98],
            &h_m_embed,
            &h_m_head_full,
        );

        // 4. Invalid `prev_tok` propagation check on Rank 0 (`0xFFFF_FFFF` must yield `0xFFFF_FFFF`).
        assert_sample_top_p_save_meta_invalid_prev_tok(FULL_VOCAB);
    }

    const TP4_MOE_HIDDEN: usize = 5_120;
    const TP4_MOE_INTER_FULL: usize = 2_304;
    const TP4_MOE_INTER_LOCAL: usize = 576;
    const TP4_MOE_EXPERTS: usize = 384;
    const TP4_MOE_TOPK: usize = 6;
    const TP4_MOE_SWIGLU_LIMIT: f32 = 7.0;

    #[derive(Clone, Copy)]
    struct MoeTestSlotLayout {
        w1_off: usize,
        w1_bytes: usize,
        w1_sc_off: usize,
        w1_sc_bytes: usize,
        w2_off: usize,
        w2_bytes: usize,
        w2_sc_off: usize,
        w2_sc_bytes: usize,
        w3_off: usize,
        w3_bytes: usize,
        w3_sc_off: usize,
        w3_sc_bytes: usize,
        stride: usize,
    }

    impl MoeTestSlotLayout {
        const fn for_inter(inter: usize) -> Self {
            let w1_bytes = inter * (TP4_MOE_HIDDEN / 2);
            let w1_sc_bytes = inter * (TP4_MOE_HIDDEN / 32);
            let w2_bytes = TP4_MOE_HIDDEN * (inter / 2);
            let w2_sc_bytes = TP4_MOE_HIDDEN * (inter / 32);
            let w3_bytes = w1_bytes;
            let w3_sc_bytes = w1_sc_bytes;
            let w1_off = 0;
            let w1_sc_off = w1_off + w1_bytes;
            let w2_off = w1_sc_off + w1_sc_bytes;
            let w2_sc_off = w2_off + w2_bytes;
            let w3_off = w2_sc_off + w2_sc_bytes;
            let w3_sc_off = w3_off + w3_bytes;
            let stride = w3_sc_off + w3_sc_bytes;
            Self {
                w1_off,
                w1_bytes,
                w1_sc_off,
                w1_sc_bytes,
                w2_off,
                w2_bytes,
                w2_sc_off,
                w2_sc_bytes,
                w3_off,
                w3_bytes,
                w3_sc_off,
                w3_sc_bytes,
                stride,
            }
        }
    }

    /// Synthesize one non-trivial full MXFP4 expert with amplified scales on the `k=512..575`
    /// tail of every rank's 576-wide shard so any tail truncation or 2-byte `k_blocks=18`
    /// alignment bug produces a large parity error.
    fn fill_synthetic_full_expert(uid: usize, dst: &mut [u8]) {
        const LUT: [u8; 16] = [
            0x12, 0x39, 0xA5, 0x4E, 0xD2, 0x6B, 0x97, 0xF3, 0x2C, 0x51, 0xB4, 0x7A, 0xE1, 0x36,
            0x8D, 0x49,
        ];
        let full = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_FULL);
        assert_eq!(dst.len(), full.stride);

        let w1_row = TP4_MOE_HIDDEN / 2;
        let s1_row = TP4_MOE_HIDDEN / 32;
        let w2_row = TP4_MOE_INTER_FULL / 2;
        let s2_row = TP4_MOE_INTER_FULL / 32;

        // w1 & w3 weights [2304, 2560] and scales [2304, 160]
        {
            let w1 = &mut dst[full.w1_off..full.w1_off + full.w1_bytes];
            for r in 0..TP4_MOE_INTER_FULL {
                let row_sl = &mut w1[r * w1_row..(r + 1) * w1_row];
                let base = uid * 7 + r * 3;
                for (c, b) in row_sl.iter_mut().enumerate() {
                    *b = LUT[(base + c) & 15];
                }
            }
        }
        {
            let s1 = &mut dst[full.w1_sc_off..full.w1_sc_off + full.w1_sc_bytes];
            for r in 0..TP4_MOE_INTER_FULL {
                let is_tail = (r % TP4_MOE_INTER_LOCAL) >= 512;
                let row_sl = &mut s1[r * s1_row..(r + 1) * s1_row];
                for (c, b) in row_sl.iter_mut().enumerate() {
                    let v = 119usize + ((uid + r + c) % 5) + usize::from(is_tail);
                    *b = u8::try_from(v).expect("scale u8");
                }
            }
        }
        {
            let w3 = &mut dst[full.w3_off..full.w3_off + full.w3_bytes];
            for r in 0..TP4_MOE_INTER_FULL {
                let row_sl = &mut w3[r * w1_row..(r + 1) * w1_row];
                let base = uid * 11 + r * 5 + 3;
                for (c, b) in row_sl.iter_mut().enumerate() {
                    *b = LUT[(base + c) & 15];
                }
            }
        }
        {
            let s3 = &mut dst[full.w3_sc_off..full.w3_sc_off + full.w3_sc_bytes];
            for r in 0..TP4_MOE_INTER_FULL {
                let is_tail = (r % TP4_MOE_INTER_LOCAL) >= 512;
                let row_sl = &mut s3[r * s1_row..(r + 1) * s1_row];
                for (c, b) in row_sl.iter_mut().enumerate() {
                    let v = 119usize + ((uid * 3 + r + c) % 5) + usize::from(is_tail);
                    *b = u8::try_from(v).expect("scale u8");
                }
            }
        }
        // w2 weights [5120, 1152] and scales [5120, 72]
        {
            let w2 = &mut dst[full.w2_off..full.w2_off + full.w2_bytes];
            for r in 0..TP4_MOE_HIDDEN {
                let row_sl = &mut w2[r * w2_row..(r + 1) * w2_row];
                let base = uid * 13 + r * 7 + 1;
                for (c, b) in row_sl.iter_mut().enumerate() {
                    *b = LUT[(base + c) & 15];
                }
            }
        }
        {
            let s2 = &mut dst[full.w2_sc_off..full.w2_sc_off + full.w2_sc_bytes];
            for r in 0..TP4_MOE_HIDDEN {
                let row_sl = &mut s2[r * s2_row..(r + 1) * s2_row];
                for (c, b) in row_sl.iter_mut().enumerate() {
                    // `c` is in 0..72; local block `c % 18` in 16..18 is the k=512..575 half-tile tail!
                    let is_tail = (c % 18) >= 16;
                    let v = 119usize + ((uid * 5 + r + c * 3) % 5) + if is_tail { 2 } else { 0 };
                    *b = u8::try_from(v).expect("scale u8");
                }
            }
        }
    }

    fn shard_full_expert(full_slot: &[u8], rank: usize, dst_shard: &mut [u8]) {
        let full = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_FULL);
        let shl = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_LOCAL);
        assert_eq!(full_slot.len(), full.stride);
        assert_eq!(dst_shard.len(), shl.stride);

        // Row shards for w1, s1, w3, s3
        let w1_src = &full_slot[full.w1_off..full.w1_off + full.w1_bytes];
        let s1_src = &full_slot[full.w1_sc_off..full.w1_sc_off + full.w1_sc_bytes];
        let w3_src = &full_slot[full.w3_off..full.w3_off + full.w3_bytes];
        let s3_src = &full_slot[full.w3_sc_off..full.w3_sc_off + full.w3_sc_bytes];
        let w1_off = rank * shl.w1_bytes;
        let s1_off = rank * shl.w1_sc_bytes;
        dst_shard[shl.w1_off..shl.w1_off + shl.w1_bytes]
            .copy_from_slice(&w1_src[w1_off..w1_off + shl.w1_bytes]);
        dst_shard[shl.w1_sc_off..shl.w1_sc_off + shl.w1_sc_bytes]
            .copy_from_slice(&s1_src[s1_off..s1_off + shl.w1_sc_bytes]);
        dst_shard[shl.w3_off..shl.w3_off + shl.w3_bytes]
            .copy_from_slice(&w3_src[w1_off..w1_off + shl.w3_bytes]);
        dst_shard[shl.w3_sc_off..shl.w3_sc_off + shl.w3_sc_bytes]
            .copy_from_slice(&s3_src[s1_off..s1_off + shl.w3_sc_bytes]);

        // Column shards for w2 and s2
        let w2_src = &full_slot[full.w2_off..full.w2_off + full.w2_bytes];
        let s2_src = &full_slot[full.w2_sc_off..full.w2_sc_off + full.w2_sc_bytes];
        let dst_weight2 = &mut dst_shard[shl.w2_off..shl.w2_off + shl.w2_bytes];
        for r in 0..TP4_MOE_HIDDEN {
            dst_weight2[r * 288..(r + 1) * 288]
                .copy_from_slice(&w2_src[r * 1152 + rank * 288..r * 1152 + (rank + 1) * 288]);
        }
        let dst_scale2 = &mut dst_shard[shl.w2_sc_off..shl.w2_sc_off + shl.w2_sc_bytes];
        for r in 0..TP4_MOE_HIDDEN {
            dst_scale2[r * 18..(r + 1) * 18]
                .copy_from_slice(&s2_src[r * 72 + rank * 18..r * 72 + (rank + 1) * 18]);
        }
    }

    fn build_expert_ptrs_from_slab(
        slab_base: *const u8,
        layout: MoeTestSlotLayout,
        n_unique_slots: usize,
        ep_rank_filter: Option<usize>,
    ) -> Vec<ffi::DsMxfp4ExpertPtrs> {
        let mut ptrs = Vec::with_capacity(TP4_MOE_EXPERTS);
        for e in 0..TP4_MOE_EXPERTS {
            let slot_opt = match ep_rank_filter {
                Some(rank) => {
                    if e % 4 == rank {
                        Some((e / 4) % n_unique_slots)
                    } else {
                        None
                    }
                }
                None => Some(e % n_unique_slots),
            };
            if let Some(slot_idx) = slot_opt {
                // SAFETY: `slot_idx < n_unique_slots` stays strictly within the allocated slab.
                let bp = unsafe { slab_base.add(slot_idx * layout.stride) };
                ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    // SAFETY: offset is within one `layout.stride` expert slot.
                    w1: unsafe { bp.add(layout.w1_off) },
                    // SAFETY: offset is within one `layout.stride` expert slot.
                    w1_scale: unsafe { bp.add(layout.w1_sc_off) },
                    // SAFETY: offset is within one `layout.stride` expert slot.
                    w2: unsafe { bp.add(layout.w2_off) },
                    // SAFETY: offset is within one `layout.stride` expert slot.
                    w2_scale: unsafe { bp.add(layout.w2_sc_off) },
                    // SAFETY: offset is within one `layout.stride` expert slot.
                    w3: unsafe { bp.add(layout.w3_off) },
                    // SAFETY: offset is within one `layout.stride` expert slot.
                    w3_scale: unsafe { bp.add(layout.w3_sc_off) },
                    is_hbm: 1,
                });
            } else {
                ptrs.push(ffi::DsMxfp4ExpertPtrs {
                    w1: std::ptr::null(),
                    w1_scale: std::ptr::null(),
                    w2: std::ptr::null(),
                    w2_scale: std::ptr::null(),
                    w3: std::ptr::null(),
                    w3_scale: std::ptr::null(),
                    is_hbm: 0,
                });
            }
        }
        ptrs
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RouteSkew {
        Balanced,
        Skewed,
    }

    fn make_routes(m: usize, skew: RouteSkew) -> (Vec<i32>, Vec<f32>) {
        let skewed = skew == RouteSkew::Skewed;
        let mut indices = Vec::with_capacity(m * TP4_MOE_TOPK);
        let mut weights = Vec::with_capacity(m * TP4_MOE_TOPK);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (u64::try_from(m).expect("m u64") * 0xBF58_476D);
        for tok in 0..m {
            let mut chosen = [0usize; TP4_MOE_TOPK];
            for sk in 0..TP4_MOE_TOPK {
                let mut cand = if skewed {
                    // Realistic C=1/low-batch straggler skew: rank 0 receives ~35-50% more unique
                    // routed experts (matching observed +34% verify / +53% MTP EP=4 straggler tax).
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let raw = usize::try_from(rng % 384).expect("mod 384");
                    if sk < 2 || (sk == 2 && tok % 2 == 0) {
                        raw & !3usize // force rank 0 (`e % 4 == 0`)
                    } else {
                        raw
                    }
                } else {
                    // Evenly balanced across ranks 0..4 with distinct experts per token.
                    let rank_target = (tok * TP4_MOE_TOPK + sk) % 4;
                    let group_base = ((tok * 11 + sk * 17 + 5) % 96) * 4;
                    group_base + rank_target
                };
                while chosen[..sk].contains(&cand) {
                    cand = (cand + 4) % TP4_MOE_EXPERTS;
                }
                chosen[sk] = cand;
            }
            let mut w_sum = 0.0f32;
            let mut raw_w = [0.0f32; TP4_MOE_TOPK];
            for (sk, slot) in raw_w.iter_mut().enumerate() {
                let w = 0.4 + 0.15 * sh((tok + sk * 3) % 7);
                *slot = w;
                w_sum += w;
            }
            for (&exp_id, &rw) in chosen.iter().zip(raw_w.iter()) {
                indices.push(d32(exp_id));
                weights.push(rw * (2.5 / w_sum));
            }
        }
        (indices, weights)
    }

    fn err_metrics_f32(a: &[f32], b: &[f32]) -> (f64, f64) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f64;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite(), "non-finite value detected: {x} vs {y}");
            let xd = f64::from(x);
            let yd = f64::from(y);
            let d = (xd - yd).abs();
            if d > max_abs {
                max_abs = d;
            }
            diff_sq += d * d;
            ref_sq += yd * yd;
        }
        let rel_l2 = if ref_sq > 0.0 {
            (diff_sq / ref_sq).sqrt()
        } else {
            diff_sq.sqrt()
        };
        (max_abs, rel_l2)
    }

    fn err_metrics_bf16(a: &[u16], b: &[u16]) -> (f64, f64) {
        let fa: Vec<f32> = a.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let fb: Vec<f32> = b.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        err_metrics_f32(&fa, &fb)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies TP=1 oracle, EP=4, and TP=4 sharded MoE decode & prefill parity across all batch sizes on 4 GPUs"
    )]
    #[expect(
        clippy::similar_names,
        reason = "parallel EP=4 (`ep`) and TP=4 (`tp`) device/host buffer arrays are intentionally named symmetrically for parity comparison"
    )]
    fn run_tp4_sharded_moe_parity(streams: &[CudaStream]) {
        const N_UNIQUE: usize = 32;
        const MAX_M_DEC: usize = 45;
        const MAX_M_PRE: usize = 512;

        let full_layout = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_FULL);
        let shard_layout = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_LOCAL);

        // Synthesize 32 unique full experts on host (~601 MB) and shard across 4 ranks (~150 MB/rank).
        let mut h_full_slab = vec![0u8; N_UNIQUE * full_layout.stride];
        for uid in 0..N_UNIQUE {
            let off = uid * full_layout.stride;
            fill_synthetic_full_expert(uid, &mut h_full_slab[off..off + full_layout.stride]);
        }

        // Upload TP=1 full oracle slab on GPU 0.
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
        let d_oracle_slab = DeviceBuf::from_slice(&h_full_slab, &streams[0]).expect("oracle slab");
        let h_oracle_ptrs = build_expert_ptrs_from_slab(d_oracle_slab.as_ptr(), full_layout, N_UNIQUE, None);
        let d_oracle_ptrs = DeviceBuf::from_slice(&h_oracle_ptrs, &streams[0]).expect("oracle ptrs");
        let d_oracle_mask = DeviceBuf::from_slice(&[u64::MAX; 6], &streams[0]).expect("oracle mask");

        // Upload EP=4 (`8` unique full experts/GPU = 150 MB/GPU) and TP=4 Sharded (`32` unique shards/GPU = 150 MB/GPU).
        let mut d_ep_slabs = Vec::with_capacity(4);
        let mut d_ep_ptrs = Vec::with_capacity(4);
        let mut d_tp_slabs = Vec::with_capacity(4);
        let mut d_tp_ptrs = Vec::with_capacity(4);
        let mut d_tp_masks = Vec::with_capacity(4);

        let mut h_ep_rank = vec![0u8; (N_UNIQUE / 4) * full_layout.stride];
        let mut h_tp_rank = vec![0u8; N_UNIQUE * shard_layout.stride];
        for (rank, st) in streams.iter().enumerate() {
            for k in 0..(N_UNIQUE / 4) {
                let uid = k * 4 + rank;
                let src = &h_full_slab[uid * full_layout.stride..(uid + 1) * full_layout.stride];
                h_ep_rank[k * full_layout.stride..(k + 1) * full_layout.stride].copy_from_slice(src);
            }
            for uid in 0..N_UNIQUE {
                let src = &h_full_slab[uid * full_layout.stride..(uid + 1) * full_layout.stride];
                let dst = &mut h_tp_rank[uid * shard_layout.stride..(uid + 1) * shard_layout.stride];
                shard_full_expert(src, rank, dst);
            }
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            let ep_slab = DeviceBuf::from_slice(&h_ep_rank, st).expect("ep slab");
            let ep_ptrs = build_expert_ptrs_from_slab(ep_slab.as_ptr(), full_layout, N_UNIQUE / 4, Some(rank));
            d_ep_ptrs.push(DeviceBuf::from_slice(&ep_ptrs, st).expect("ep ptrs"));
            d_ep_slabs.push(ep_slab);

            let tp_slab = DeviceBuf::from_slice(&h_tp_rank, st).expect("tp slab");
            let tp_ptrs = build_expert_ptrs_from_slab(tp_slab.as_ptr(), shard_layout, N_UNIQUE, None);
            d_tp_ptrs.push(DeviceBuf::from_slice(&tp_ptrs, st).expect("tp ptrs"));
            d_tp_slabs.push(tp_slab);
            d_tp_masks.push(DeviceBuf::from_slice(&[u64::MAX; 6], st).expect("tp mask"));
            // Sync before next iteration mutates `h_ep_rank`/`h_tp_rank` or drops `ep_ptrs`/`tp_ptrs`.
            st.sync().expect("sync parity slab upload");
        }
        sync_all_ranks(streams);
        drop(h_full_slab);
        drop(h_ep_rank);
        drop(h_tp_rank);

        // Allocate decode scratch across all 4 GPUs.
        let mut d_a_bf16 = Vec::with_capacity(4);
        let mut d_shared = Vec::with_capacity(4);
        let mut d_indices = Vec::with_capacity(4);
        let mut d_weights = Vec::with_capacity(4);
        let mut d_act_full = Vec::with_capacity(4);
        let mut d_act_sh = Vec::with_capacity(4);
        let mut d_sub_f32 = Vec::with_capacity(4);
        let mut d_part_ep = Vec::with_capacity(4);
        let mut d_part_tp = Vec::with_capacity(4);
        let mut d_out_ep_f32 = Vec::with_capacity(4);
        let mut d_out_tp_f32 = Vec::with_capacity(4);
        let mut d_out_ep_bf16 = Vec::with_capacity(4);
        let mut d_out_tp_bf16 = Vec::with_capacity(4);
        let mut d_group_ws = Vec::with_capacity(4);
        let mut d_hc_in = Vec::with_capacity(4);
        let mut d_post_mix = Vec::with_capacity(4);
        let mut d_comb_mix = Vec::with_capacity(4);
        let mut d_pre_mix = Vec::with_capacity(4);
        let mut d_norm_w = Vec::with_capacity(4);
        let mut d_hc_out_ep = Vec::with_capacity(4);
        let mut d_hc_out_tp = Vec::with_capacity(4);
        let mut d_norm_out_ep = Vec::with_capacity(4);
        let mut d_norm_out_tp = Vec::with_capacity(4);

        let h_a_dec: Vec<u16> = (0..MAX_M_DEC * TP4_MOE_HIDDEN)
            .map(|i| bf16::from_f32((sh((i * 13 + 7) % 37) - 18.0) * 0.045).to_bits())
            .collect();
        let h_hc_in: Vec<u16> = (0..MAX_M_DEC * 4 * TP4_MOE_HIDDEN)
            .map(|i| bf16::from_f32((sh((i * 5 + 3) % 29) - 14.0) * 0.03).to_bits())
            .collect();
        let h_post_mix: Vec<f32> = (0..MAX_M_DEC * 4)
            .map(|i| 0.25 + 0.05 * sh(i % 4))
            .collect();
        let h_comb_mix: Vec<f32> = (0..MAX_M_DEC * 16)
            .map(|i| if (i % 16) % 5 == 0 { 0.85 } else { 0.05 })
            .collect();
        let h_pre_mix: Vec<f32> = (0..MAX_M_DEC * 4)
            .map(|i| 0.30 + 0.05 * sh(i % 4))
            .collect();
        let h_norm_w: Vec<u16> = (0..TP4_MOE_HIDDEN)
            .map(|i| bf16::from_f32(0.8 + 0.02 * sh(i % 20)).to_bits())
            .collect();

        for (rank, st) in streams.iter().enumerate() {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            let h_sh: Vec<u16> = (0..MAX_M_DEC * TP4_MOE_HIDDEN)
                .map(|i| {
                    let v = (sh((i * 7 + rank * 3) % 31) - 15.0) * 0.015;
                    bf16::from_f32(v).to_bits()
                })
                .collect();
            d_a_bf16.push(DeviceBuf::from_slice(&h_a_dec, st).expect("a_bf16"));
            d_shared.push(DeviceBuf::from_slice(&h_sh, st).expect("shared"));
            // Sync before `h_sh` is dropped at the end of this loop iteration.
            st.sync().expect("sync shared upload");
            d_indices.push(DeviceBuf::<i32>::alloc(MAX_M_DEC * TP4_MOE_TOPK).expect("idx"));
            d_weights.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_TOPK).expect("wts"));
            d_act_full.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_INTER_FULL).expect("act_f"));
            d_act_sh.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_INTER_LOCAL).expect("act_s"));
            d_sub_f32.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("sub_f32"));
            d_part_ep.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_HIDDEN).expect("part_ep"));
            d_part_tp.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_HIDDEN).expect("part_tp"));
            d_out_ep_f32.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("out_ep_f32"));
            d_out_tp_f32.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("out_tp_f32"));
            d_out_ep_bf16.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("out_ep_bf16"));
            d_out_tp_bf16.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("out_tp_bf16"));
            d_group_ws.push(DeviceBuf::<i32>::alloc(8_192).expect("group_ws"));
            d_hc_in.push(DeviceBuf::from_slice(&h_hc_in, st).expect("hc_in"));
            d_post_mix.push(DeviceBuf::from_slice(&h_post_mix, st).expect("post_mix"));
            d_comb_mix.push(DeviceBuf::from_slice(&h_comb_mix, st).expect("comb_mix"));
            d_pre_mix.push(DeviceBuf::from_slice(&h_pre_mix, st).expect("pre_mix"));
            d_norm_w.push(DeviceBuf::from_slice(&h_norm_w, st).expect("norm_w"));
            d_hc_out_ep.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * 4 * TP4_MOE_HIDDEN).expect("hc_ep"));
            d_hc_out_tp.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * 4 * TP4_MOE_HIDDEN).expect("hc_tp"));
            d_norm_out_ep.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("norm_ep"));
            d_norm_out_tp.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("norm_tp"));
        }
        // Extra oracle output buffer on GPU 0
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
        let mut d_oracle_f32 = DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("oracle_f32");
        let mut d_oracle_part =
            DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_HIDDEN).expect("oracle_part");

        // Validate that `all_slots == 0` rejects null `moe_indices`.
        // SAFETY: intentionally passing null `moe_indices` with `all_slots=0` to check validation.
        let bad_rc = unsafe {
            ffi::ds_p2p_allreduce_f32_moe_partials(
                0,
                d_part_tp[0].as_ptr(),
                std::ptr::null(),
                d_out_tp_f32[0].as_mut_ptr(),
                1,
                d32(TP4_MOE_HIDDEN),
                d32(TP4_MOE_TOPK),
                0,
                streams[0].raw(),
            )
        };
        assert_ne!(bad_rc, 0, "all_slots=0 with null moe_indices must return error");
        sync_all_ranks(streams);

        // 1. DECODE NUMERICAL PARITY (`m = 1, 5, 6, 12, 16, 32, 45`)
        for &m in &[1usize, 5, 6, 12, 16, 32, 45] {
            let (h_idx, h_wts) = make_routes(m, RouteSkew::Skewed);
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                check_cuda(
                    // SAFETY: copies `m * topk` prefix into live device buffer; synced before `h_idx` drops.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            d_indices[rank].as_mut_ptr().cast(),
                            h_idx.as_ptr().cast(),
                            h_idx.len() * std::mem::size_of::<i32>(),
                            streams[rank].raw(),
                        )
                    },
                    "h2d_idx",
                )
                .expect("h2d idx");
                check_cuda(
                    // SAFETY: copies `m * topk` prefix into live device buffer; synced before `h_wts` drops.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            d_weights[rank].as_mut_ptr().cast(),
                            h_wts.as_ptr().cast(),
                            h_wts.len() * std::mem::size_of::<f32>(),
                            streams[rank].raw(),
                        )
                    },
                    "h2d_wts",
                )
                .expect("h2d wts");
            }
            sync_all_ranks(streams);

            // TP=1 Full Oracle (`384 x 2304`, GPU 0)
            // SAFETY: device 0 is valid.
            check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
            d_oracle_f32.zero_async(&streams[0]).expect("zero oracle");
            check_cuda(
                // SAFETY: all oracle buffers live on GPU 0 through sync.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        d_a_bf16[0].as_ptr(),
                        d_oracle_ptrs.as_ptr(),
                        d_indices[0].as_ptr(),
                        d_weights[0].as_ptr(),
                        d_act_full[0].as_mut_ptr(),
                        d_oracle_f32.as_mut_ptr(),
                        d_oracle_part.as_mut_ptr(),
                        d_group_ws[0].as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(TP4_MOE_TOPK),
                        d32(TP4_MOE_EXPERTS),
                        d32(TP4_MOE_HIDDEN),
                        d32(TP4_MOE_INTER_FULL),
                        TP4_MOE_SWIGLU_LIMIT,
                        streams[0].raw(),
                    )
                },
                "oracle_decode",
            )
            .expect("oracle decode");
            let mut h_oracle = vec![0.0f32; m * TP4_MOE_HIDDEN];
            d_oracle_f32
                .copy_prefix_to_host(&mut h_oracle, &streams[0])
                .expect("d2h oracle");

            if m <= 32 {
                // EP=4 (`96 x 2304`/GPU, direct partials + all_slots=0)
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                    check_cuda(
                        // SAFETY: EP=4 decode direct-partials launch on rank `rank`.
                        unsafe {
                            ffi::ds_moe_grouped_mxfp4_forward(
                                d_a_bf16[rank].as_ptr(),
                                d_ep_ptrs[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_weights[rank].as_ptr(),
                                d_act_full[rank].as_mut_ptr(),
                                std::ptr::null_mut(),
                                d_part_ep[rank].as_mut_ptr(),
                                d_group_ws[rank].as_mut_ptr(),
                                std::ptr::null_mut(),
                                d32(m),
                                d32(TP4_MOE_TOPK),
                                d32(TP4_MOE_EXPERTS),
                                d32(TP4_MOE_HIDDEN),
                                d32(TP4_MOE_INTER_FULL),
                                TP4_MOE_SWIGLU_LIMIT,
                                streams[rank].raw(),
                            )
                        },
                        "ep4_decode",
                    )
                    .expect("ep4 decode");
                    check_cuda(
                        // SAFETY: EP=4 F32 partials allreduce with `all_slots=0`.
                        unsafe {
                            ffi::ds_p2p_allreduce_f32_moe_partials(
                                d32(rank),
                                d_part_ep[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_out_ep_f32[rank].as_mut_ptr(),
                                d32(m),
                                d32(TP4_MOE_HIDDEN),
                                d32(TP4_MOE_TOPK),
                                0,
                                streams[rank].raw(),
                            )
                        },
                        "ep4_ar_f32",
                    )
                    .expect("ep4 ar f32");
                    check_cuda(
                        // SAFETY: EP=4 BF16 partials allreduce with `all_slots=0`.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16_moe_partials(
                                d32(rank),
                                d_shared[rank].as_ptr(),
                                d_part_ep[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_out_ep_bf16[rank].as_mut_ptr(),
                                d32(m),
                                d32(TP4_MOE_HIDDEN),
                                d32(TP4_MOE_TOPK),
                                0,
                                streams[rank].raw(),
                            )
                        },
                        "ep4_ar_bf16",
                    )
                    .expect("ep4 ar bf16");
                    check_cuda(
                        // SAFETY: EP=4 fused BF16-HC-RMSNorm allreduce with `all_slots=0`.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                                d32(rank),
                                d_shared[rank].as_ptr(),
                                d_part_ep[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_hc_in[rank].as_ptr(),
                                d_post_mix[rank].as_ptr(),
                                d_comb_mix[rank].as_ptr(),
                                d_hc_out_ep[rank].as_mut_ptr(),
                                d_pre_mix[rank].as_ptr(),
                                d_norm_w[rank].as_ptr(),
                                d_norm_out_ep[rank].as_mut_ptr(),
                                d32(m),
                                d32(TP4_MOE_TOPK),
                                0,
                                0,
                                1e-6,
                                streams[rank].raw(),
                            )
                        },
                        "ep4_ar_hc",
                    )
                    .expect("ep4 ar hc");
                }
                sync_all_ranks(streams);

                // TP=4 Sharded MoE (`384 x 576`/GPU, direct partials + all_slots=1 + null `moe_indices`!)
                let mut h_tp_f32_first = vec![0.0f32; m * TP4_MOE_HIDDEN];
                let mut h_tp_norm_first = vec![0u16; m * TP4_MOE_HIDDEN];
                for rep in 0..2usize {
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        check_cuda(
                            // SAFETY: TP=4 sharded decode direct-partials launch (`inter_dim=576`).
                            unsafe {
                                ffi::ds_moe_grouped_mxfp4_forward(
                                    d_a_bf16[rank].as_ptr(),
                                    d_tp_ptrs[rank].as_ptr(),
                                    d_indices[rank].as_ptr(),
                                    d_weights[rank].as_ptr(),
                                    d_act_sh[rank].as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    d_part_tp[rank].as_mut_ptr(),
                                    d_group_ws[rank].as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    d32(m),
                                    d32(TP4_MOE_TOPK),
                                    d32(TP4_MOE_EXPERTS),
                                    d32(TP4_MOE_HIDDEN),
                                    d32(TP4_MOE_INTER_LOCAL),
                                    TP4_MOE_SWIGLU_LIMIT,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_decode",
                        )
                        .expect("tp4 decode");
                        check_cuda(
                            // SAFETY: TP=4 F32 partials allreduce with `all_slots=1` and null `moe_indices`.
                            unsafe {
                                ffi::ds_p2p_allreduce_f32_moe_partials(
                                    d32(rank),
                                    d_part_tp[rank].as_ptr(),
                                    std::ptr::null(),
                                    d_out_tp_f32[rank].as_mut_ptr(),
                                    d32(m),
                                    d32(TP4_MOE_HIDDEN),
                                    d32(TP4_MOE_TOPK),
                                    1,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_ar_f32",
                        )
                        .expect("tp4 ar f32");
                        check_cuda(
                            // SAFETY: TP=4 BF16 partials allreduce with `all_slots=1` and null `moe_indices`.
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16_moe_partials(
                                    d32(rank),
                                    d_shared[rank].as_ptr(),
                                    d_part_tp[rank].as_ptr(),
                                    std::ptr::null(),
                                    d_out_tp_bf16[rank].as_mut_ptr(),
                                    d32(m),
                                    d32(TP4_MOE_HIDDEN),
                                    d32(TP4_MOE_TOPK),
                                    1,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_ar_bf16",
                        )
                        .expect("tp4 ar bf16");
                        check_cuda(
                            // SAFETY: TP=4 fused BF16-HC-RMSNorm allreduce with `all_slots=1` and null `moe_indices`.
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                                    d32(rank),
                                    d_shared[rank].as_ptr(),
                                    d_part_tp[rank].as_ptr(),
                                    std::ptr::null(),
                                    d_hc_in[rank].as_ptr(),
                                    d_post_mix[rank].as_ptr(),
                                    d_comb_mix[rank].as_ptr(),
                                    d_hc_out_tp[rank].as_mut_ptr(),
                                    d_pre_mix[rank].as_ptr(),
                                    d_norm_w[rank].as_ptr(),
                                    d_norm_out_tp[rank].as_mut_ptr(),
                                    d32(m),
                                    d32(TP4_MOE_TOPK),
                                    1,
                                    0,
                                    1e-6,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_ar_hc",
                        )
                        .expect("tp4 ar hc");
                    }
                    sync_all_ranks(streams);

                    // Verify cross-rank bit-exactness across all 4 GPUs!
                    let mut r0_f32 = vec![0.0f32; m * TP4_MOE_HIDDEN];
                    let mut r0_norm = vec![0u16; m * TP4_MOE_HIDDEN];
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        let mut rf = vec![0.0f32; m * TP4_MOE_HIDDEN];
                        let mut rn = vec![0u16; m * TP4_MOE_HIDDEN];
                        d_out_tp_f32[rank].copy_prefix_to_host(&mut rf, &streams[rank]).expect("d2h rf");
                        d_norm_out_tp[rank].copy_prefix_to_host(&mut rn, &streams[rank]).expect("d2h rn");
                        if rank == 0 {
                            r0_f32 = rf;
                            r0_norm = rn;
                        } else {
                            let b0: Vec<u32> = r0_f32.iter().map(|v| v.to_bits()).collect();
                            let br: Vec<u32> = rf.iter().map(|v| v.to_bits()).collect();
                            assert_eq!(br, b0, "TP=4 F32 partials mismatch rank {rank} vs rank 0 (m={m})");
                            assert_eq!(rn, r0_norm, "TP=4 HC-norm mismatch rank {rank} vs rank 0 (m={m})");
                        }
                    }
                    if rep == 0 {
                        h_tp_f32_first = r0_f32;
                        h_tp_norm_first = r0_norm;
                    } else {
                        let b0: Vec<u32> = h_tp_f32_first.iter().map(|v| v.to_bits()).collect();
                        let b1: Vec<u32> = r0_f32.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(b1, b0, "TP=4 F32 non-deterministic across runs (m={m})");
                        assert_eq!(r0_norm, h_tp_norm_first, "TP=4 HC-norm non-deterministic across runs (m={m})");
                    }
                }

                // Compare EP=4 & TP=4 against TP=1 Oracle!
                // SAFETY: device 0 is valid.
                check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
                let mut h_ep_f32 = vec![0.0f32; m * TP4_MOE_HIDDEN];
                let mut h_ep_bf16 = vec![0u16; m * TP4_MOE_HIDDEN];
                let mut h_tp_bf16 = vec![0u16; m * TP4_MOE_HIDDEN];
                let mut h_ep_norm = vec![0u16; m * TP4_MOE_HIDDEN];
                let mut h_ep_hc = vec![0u16; m * 4 * TP4_MOE_HIDDEN];
                let mut h_tp_hc = vec![0u16; m * 4 * TP4_MOE_HIDDEN];
                d_out_ep_f32[0].copy_prefix_to_host(&mut h_ep_f32, &streams[0]).expect("d2h ep_f32");
                d_out_ep_bf16[0].copy_prefix_to_host(&mut h_ep_bf16, &streams[0]).expect("d2h ep_bf16");
                d_out_tp_bf16[0].copy_prefix_to_host(&mut h_tp_bf16, &streams[0]).expect("d2h tp_bf16");
                d_norm_out_ep[0].copy_prefix_to_host(&mut h_ep_norm, &streams[0]).expect("d2h ep_norm");
                d_hc_out_ep[0].copy_prefix_to_host(&mut h_ep_hc, &streams[0]).expect("d2h ep_hc");
                d_hc_out_tp[0].copy_prefix_to_host(&mut h_tp_hc, &streams[0]).expect("d2h tp_hc");

                let (ep_max, ep_rel) = err_metrics_f32(&h_ep_f32, &h_oracle);
                let (tp_max, tp_rel) = err_metrics_f32(&h_tp_f32_first, &h_oracle);
                let (bf16_max, bf16_rel) = err_metrics_bf16(&h_tp_bf16, &h_ep_bf16);
                let (hc_max, hc_rel) = err_metrics_bf16(&h_tp_hc, &h_ep_hc);
                let (norm_max, norm_rel) = err_metrics_bf16(&h_tp_norm_first, &h_ep_norm);
                eprintln!(
                    "TP4_MOE_DECODE_PARITY m={m:2}: EP4_f32(max={ep_max:.3e} rel={ep_rel:.3e}) | TP4_f32(max={tp_max:.3e} rel={tp_rel:.3e}) | BF16(max={bf16_max:.3e} rel={bf16_rel:.3e}) | HC(max={hc_max:.3e} rel={hc_rel:.3e}) | NORM(max={norm_max:.3e} rel={norm_rel:.3e})"
                );
                assert!(ep_rel < 1e-4, "EP=4 decode rel_l2 too high at m={m}: {ep_rel}");
                assert!(tp_rel < 5e-4, "TP=4 sharded decode rel_l2 too high at m={m}: {tp_rel}");
                assert!(bf16_rel < 1e-2, "TP=4 sharded BF16 partials rel_l2 too high at m={m}: {bf16_rel}");
                assert!(hc_rel < 1e-2, "TP=4 sharded HC rel_l2 too high at m={m}: {hc_rel}");
                assert!(norm_rel < 1e-2, "TP=4 sharded HC-norm rel_l2 too high at m={m}: {norm_rel}");
            } else {
                // `m = 45` (`33..64` small-chunk `bf_stream` path with atomic accumulation + `ds_p2p_allreduce_f32`).
                // Also compute an exact `bf_stream` FP32 oracle by splitting `45 = 32 + 13` on GPU 0
                // (since `m = 45, inter = 2304` uses `async_tc` with a BF16 `w13_buf` intermediate, ~0.85% BF16 noise).
                let mut h_bf_oracle = vec![0.0f32; m * TP4_MOE_HIDDEN];
                // SAFETY: device 0 is valid.
                check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
                for &(row_off, chunk_m) in &[(0usize, 32usize), (32usize, m - 32)] {
                    d_oracle_f32.zero_async(&streams[0]).expect("zero bf chunk");
                    // SAFETY: pointer offsets stay inside `[0..m)` rows of live GPU-0 buffers.
                    let a_ptr = unsafe { d_a_bf16[0].as_ptr().add(row_off * TP4_MOE_HIDDEN) };
                    // SAFETY: pointer offsets stay inside `[0..m*topk)` of live GPU-0 buffers.
                    let idx_ptr = unsafe { d_indices[0].as_ptr().add(row_off * TP4_MOE_TOPK) };
                    // SAFETY: pointer offsets stay inside `[0..m*topk)` of live GPU-0 buffers.
                    let wts_ptr = unsafe { d_weights[0].as_ptr().add(row_off * TP4_MOE_TOPK) };
                    check_cuda(
                        // SAFETY: chunked `bf_stream` (`chunk_m <= 32`) oracle on GPU 0.
                        unsafe {
                            ffi::ds_moe_grouped_mxfp4_forward(
                                a_ptr,
                                d_oracle_ptrs.as_ptr(),
                                idx_ptr,
                                wts_ptr,
                                d_act_full[0].as_mut_ptr(),
                                d_oracle_f32.as_mut_ptr(),
                                d_oracle_part.as_mut_ptr(),
                                d_group_ws[0].as_mut_ptr(),
                                std::ptr::null_mut(),
                                d32(chunk_m),
                                d32(TP4_MOE_TOPK),
                                d32(TP4_MOE_EXPERTS),
                                d32(TP4_MOE_HIDDEN),
                                d32(TP4_MOE_INTER_FULL),
                                TP4_MOE_SWIGLU_LIMIT,
                                streams[0].raw(),
                            )
                        },
                        "oracle_bf_chunk",
                    )
                    .expect("oracle bf chunk");
                    d_oracle_f32
                        .copy_prefix_to_host(
                            &mut h_bf_oracle[row_off * TP4_MOE_HIDDEN..(row_off + chunk_m) * TP4_MOE_HIDDEN],
                            &streams[0],
                        )
                        .expect("d2h bf chunk");
                }
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                    check_cuda(
                        // SAFETY: `m = 45` TP=4 sharded small-chunk `bf_stream` forward.
                        unsafe {
                            ffi::ds_moe_grouped_mxfp4_forward(
                                d_a_bf16[rank].as_ptr(),
                                d_tp_ptrs[rank].as_ptr(),
                                d_indices[rank].as_ptr(),
                                d_weights[rank].as_ptr(),
                                d_act_sh[rank].as_mut_ptr(),
                                d_sub_f32[rank].as_mut_ptr(),
                                d_part_tp[rank].as_mut_ptr(),
                                d_group_ws[rank].as_mut_ptr(),
                                std::ptr::null_mut(),
                                d32(m),
                                d32(TP4_MOE_TOPK),
                                d32(TP4_MOE_EXPERTS),
                                d32(TP4_MOE_HIDDEN),
                                d32(TP4_MOE_INTER_LOCAL),
                                TP4_MOE_SWIGLU_LIMIT,
                                streams[rank].raw(),
                            )
                        },
                        "tp4_decode_m45",
                    )
                    .expect("tp4 decode m45");
                    check_cuda(
                        // SAFETY: P2P FP32 allreduce of `m * hidden` local partial sums.
                        unsafe {
                            ffi::ds_p2p_allreduce_f32(
                                d32(rank),
                                d_sub_f32[rank].as_ptr(),
                                d_out_tp_f32[rank].as_mut_ptr(),
                                d32(m * TP4_MOE_HIDDEN),
                                streams[rank].raw(),
                            )
                        },
                        "tp4_ar_m45",
                    )
                    .expect("tp4 ar m45");
                }
                sync_all_ranks(streams);
                // SAFETY: device 0 is valid.
                check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
                let mut h_tp45 = vec![0.0f32; m * TP4_MOE_HIDDEN];
                d_out_tp_f32[0].copy_prefix_to_host(&mut h_tp45, &streams[0]).expect("d2h tp45");
                let (bf_max, bf_rel) = err_metrics_f32(&h_tp45, &h_bf_oracle);
                let (tc_max, tc_rel) = err_metrics_f32(&h_tp45, &h_oracle);
                let mut worst_rows = Vec::new();
                for row in 0..m {
                    let sl_a = &h_tp45[row * TP4_MOE_HIDDEN..(row + 1) * TP4_MOE_HIDDEN];
                    let sl_b = &h_bf_oracle[row * TP4_MOE_HIDDEN..(row + 1) * TP4_MOE_HIDDEN];
                    let (rmax, rrel) = err_metrics_f32(sl_a, sl_b);
                    if rrel > 1e-4 {
                        worst_rows.push((row, rmax, rrel));
                    }
                }
                // Also run TP=4 chunked `32 + 13` so each expert has the EXACT same `m_cnt` as `h_bf_oracle`.
                let mut h_tp45_chunked = vec![0.0f32; m * TP4_MOE_HIDDEN];
                for &(row_off, chunk_m) in &[(0usize, 32usize), (32usize, m - 32)] {
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        // SAFETY: pointer offsets stay inside `[0..m)` rows of live GPU buffers.
                        let a_ptr = unsafe { d_a_bf16[rank].as_ptr().add(row_off * TP4_MOE_HIDDEN) };
                        // SAFETY: pointer offsets stay inside `[0..m*topk)` of live GPU buffers.
                        let idx_ptr = unsafe { d_indices[rank].as_ptr().add(row_off * TP4_MOE_TOPK) };
                        // SAFETY: pointer offsets stay inside `[0..m*topk)` of live GPU buffers.
                        let wts_ptr = unsafe { d_weights[rank].as_ptr().add(row_off * TP4_MOE_TOPK) };
                        check_cuda(
                            // SAFETY: chunked TP=4 `bf_stream` forward matching `h_bf_oracle` chunking.
                            unsafe {
                                ffi::ds_moe_grouped_mxfp4_forward(
                                    a_ptr,
                                    d_tp_ptrs[rank].as_ptr(),
                                    idx_ptr,
                                    wts_ptr,
                                    d_act_sh[rank].as_mut_ptr(),
                                    d_sub_f32[rank].as_mut_ptr(),
                                    d_part_tp[rank].as_mut_ptr(),
                                    d_group_ws[rank].as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    d32(chunk_m),
                                    d32(TP4_MOE_TOPK),
                                    d32(TP4_MOE_EXPERTS),
                                    d32(TP4_MOE_HIDDEN),
                                    d32(TP4_MOE_INTER_LOCAL),
                                    TP4_MOE_SWIGLU_LIMIT,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_decode_chunk",
                        )
                        .expect("tp4 decode chunk");
                        check_cuda(
                            // SAFETY: P2P FP32 allreduce of `chunk_m * hidden` local partial sums.
                            unsafe {
                                ffi::ds_p2p_allreduce_f32(
                                    d32(rank),
                                    d_sub_f32[rank].as_ptr(),
                                    d_out_tp_f32[rank].as_mut_ptr(),
                                    d32(chunk_m * TP4_MOE_HIDDEN),
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_ar_chunk",
                        )
                        .expect("tp4 ar chunk");
                    }
                    sync_all_ranks(streams);
                    // SAFETY: device 0 is valid.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
                    d_out_tp_f32[0]
                        .copy_prefix_to_host(
                            &mut h_tp45_chunked
                                [row_off * TP4_MOE_HIDDEN..(row_off + chunk_m) * TP4_MOE_HIDDEN],
                            &streams[0],
                        )
                        .expect("d2h tp45 chunk");
                }
                let (chk_max, chk_rel) = err_metrics_f32(&h_tp45_chunked, &h_bf_oracle);
                let (self_max, self_rel) = err_metrics_f32(&h_tp45, &h_tp45_chunked);
                eprintln!(
                    "TP4_MOE_DECODE_PARITY m={m:2}: tp45_vs_bf_oracle(max={bf_max:.3e} rel={bf_rel:.3e}, bad_rows={}/{m}, sample={:?}) | tp_chk_vs_bf_oracle(max={chk_max:.3e} rel={chk_rel:.3e}) | tp45_vs_tp_chk(max={self_max:.3e} rel={self_rel:.3e}) | vs_async_tc(max={tc_max:.3e} rel={tc_rel:.3e})",
                    worst_rows.len(),
                    &worst_rows[..worst_rows.len().min(5)]
                );
                assert!(chk_rel < 1e-4, "TP=4 chunked m=45 vs bf_stream oracle rel_l2 too high: {chk_rel}");
                assert!(bf_rel < 1e-2, "TP=4 small-chunk m=45 vs bf_stream oracle rel_l2 too high: {bf_rel}");
                assert!(tc_rel < 2e-2, "TP=4 small-chunk m=45 vs async_tc rel_l2 too high: {tc_rel}");
            }
        }

        // 2. PREFILL NUMERICAL PARITY (`m = 64, 512`)
        let h_a_pre: Vec<u16> = (0..MAX_M_PRE * TP4_MOE_HIDDEN)
            .map(|i| bf16::from_f32((sh((i * 17 + 11) % 41) - 20.0) * 0.04).to_bits())
            .collect();
        let mut d_pre_a = Vec::with_capacity(4);
        let mut d_pre_af16 = Vec::with_capacity(4);
        let mut d_pre_act = Vec::with_capacity(4);
        let mut d_pre_sub = Vec::with_capacity(4);
        let mut d_pre_out = Vec::with_capacity(4);
        let mut d_pre_gws = Vec::with_capacity(4);
        let mut d_pre_idx = Vec::with_capacity(4);
        let mut d_pre_wts = Vec::with_capacity(4);
        let mut d_pre_cold = Vec::with_capacity(4);
        for (rank, st) in streams.iter().enumerate() {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            d_pre_a.push(DeviceBuf::from_slice(&h_a_pre, st).expect("pre_a"));
            d_pre_af16.push(DeviceBuf::<u16>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("pre_af16"));
            d_pre_act.push(DeviceBuf::<u16>::alloc(MAX_M_PRE * TP4_MOE_TOPK * TP4_MOE_INTER_FULL).expect("pre_act"));
            d_pre_sub.push(DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("pre_sub"));
            d_pre_out.push(DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("pre_out"));
            d_pre_gws.push(DeviceBuf::<i32>::alloc(65_536).expect("pre_gws"));
            d_pre_idx.push(DeviceBuf::<i32>::alloc(MAX_M_PRE * TP4_MOE_TOPK).expect("pre_idx"));
            d_pre_wts.push(DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_TOPK).expect("pre_wts"));
            d_pre_cold.push(UvaPinnedBuf::<i32>::alloc(1 + 3 * TP4_MOE_EXPERTS).expect("pre_cold"));
        }
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
        let mut d_pre_oracle = DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("pre_oracle");
        sync_all_ranks(streams);

        for &m in &[64usize, 512] {
            let (h_idx, h_wts) = make_routes(m, RouteSkew::Skewed);
            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                check_cuda(
                    // SAFETY: copies `m * topk` routes into live device buffer; synced before `h_idx` drops.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            d_pre_idx[rank].as_mut_ptr().cast(),
                            h_idx.as_ptr().cast(),
                            h_idx.len() * std::mem::size_of::<i32>(),
                            streams[rank].raw(),
                        )
                    },
                    "pre_h2d_idx",
                )
                .expect("pre h2d idx");
                check_cuda(
                    // SAFETY: copies `m * topk` weights into live device buffer; synced before `h_wts` drops.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            d_pre_wts[rank].as_mut_ptr().cast(),
                            h_wts.as_ptr().cast(),
                            h_wts.len() * std::mem::size_of::<f32>(),
                            streams[rank].raw(),
                        )
                    },
                    "pre_h2d_wts",
                )
                .expect("pre h2d wts");
            }
            sync_all_ranks(streams);

            // TP=1 Full Prefill Oracle (`384 x 2304`, GPU 0)
            // SAFETY: device 0 is valid.
            check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
            check_cuda(
                // SAFETY: all oracle prefill buffers live on GPU 0 through sync.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                        d_pre_a[0].as_ptr(),
                        d_oracle_ptrs.as_ptr(),
                        d_oracle_mask.as_ptr(),
                        d_pre_idx[0].as_ptr(),
                        d_pre_wts[0].as_ptr(),
                        d_pre_af16[0].as_mut_ptr(),
                        d_pre_act[0].as_mut_ptr(),
                        d_pre_oracle.as_mut_ptr(),
                        std::ptr::null_mut(),
                        0,
                        d_pre_gws[0].as_mut_ptr(),
                        d_pre_cold[0].as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        1,
                        d32(m),
                        d32(TP4_MOE_TOPK),
                        d32(TP4_MOE_EXPERTS),
                        d32(TP4_MOE_HIDDEN),
                        d32(TP4_MOE_INTER_FULL),
                        TP4_MOE_SWIGLU_LIMIT,
                        streams[0].raw(),
                    )
                },
                "oracle_prefill",
            )
            .expect("oracle prefill");
            let mut h_pre_oracle = vec![0.0f32; m * TP4_MOE_HIDDEN];
            d_pre_oracle
                .copy_prefix_to_host(&mut h_pre_oracle, &streams[0])
                .expect("d2h pre oracle");

            // Test BOTH `ds_moe_prefill_mxfp4_prepare_and_hbm` (path 0) and `ds_moe_prefill_mxfp4_forward` (path 1)
            for (path_idx, path_name) in ["prepare_and_hbm", "forward"].iter().enumerate() {
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                    if path_idx == 0 {
                        check_cuda(
                            // SAFETY: TP=4 sharded prefill `prepare_and_hbm` (`inter_dim=576`).
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                                    d_pre_a[rank].as_ptr(),
                                    d_tp_ptrs[rank].as_ptr(),
                                    d_tp_masks[rank].as_ptr(),
                                    d_pre_idx[rank].as_ptr(),
                                    d_pre_wts[rank].as_ptr(),
                                    d_pre_af16[rank].as_mut_ptr(),
                                    d_pre_act[rank].as_mut_ptr(),
                                    d_pre_sub[rank].as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    0,
                                    d_pre_gws[rank].as_mut_ptr(),
                                    d_pre_cold[rank].as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    1,
                                    d32(m),
                                    d32(TP4_MOE_TOPK),
                                    d32(TP4_MOE_EXPERTS),
                                    d32(TP4_MOE_HIDDEN),
                                    d32(TP4_MOE_INTER_LOCAL),
                                    TP4_MOE_SWIGLU_LIMIT,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_prefill_hbm",
                        )
                        .expect("tp4 prefill hbm");
                    } else {
                        check_cuda(
                            // SAFETY: TP=4 sharded prefill `forward` (`inter_dim=576`).
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_forward(
                                    d_pre_a[rank].as_ptr(),
                                    d_tp_ptrs[rank].as_ptr(),
                                    d_tp_masks[rank].as_ptr(),
                                    d_pre_idx[rank].as_ptr(),
                                    d_pre_wts[rank].as_ptr(),
                                    d_pre_af16[rank].as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    d_pre_act[rank].as_mut_ptr(),
                                    d_pre_sub[rank].as_mut_ptr(),
                                    d_pre_gws[rank].as_mut_ptr(),
                                    d32(m),
                                    d32(TP4_MOE_TOPK),
                                    d32(TP4_MOE_EXPERTS),
                                    d32(TP4_MOE_HIDDEN),
                                    d32(TP4_MOE_INTER_LOCAL),
                                    TP4_MOE_SWIGLU_LIMIT,
                                    streams[rank].raw(),
                                )
                            },
                            "tp4_prefill_fwd",
                        )
                        .expect("tp4 prefill fwd");
                    }
                    check_cuda(
                        // SAFETY: P2P FP32 allreduce of `[m, 5120]` local partial sums.
                        unsafe {
                            ffi::ds_p2p_allreduce_f32(
                                d32(rank),
                                d_pre_sub[rank].as_ptr(),
                                d_pre_out[rank].as_mut_ptr(),
                                d32(m * TP4_MOE_HIDDEN),
                                streams[rank].raw(),
                            )
                        },
                        "tp4_prefill_ar",
                    )
                    .expect("tp4 prefill ar");
                }
                sync_all_ranks(streams);

                let mut r0 = vec![0.0f32; m * TP4_MOE_HIDDEN];
                for rank in 0..4usize {
                    // SAFETY: `rank` is in `0..4`.
                    check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                    let mut rr = vec![0.0f32; m * TP4_MOE_HIDDEN];
                    d_pre_out[rank].copy_prefix_to_host(&mut rr, &streams[rank]).expect("d2h pre_out");
                    if rank == 0 {
                        r0 = rr;
                    } else {
                        let b0: Vec<u32> = r0.iter().map(|v| v.to_bits()).collect();
                        let br: Vec<u32> = rr.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(br, b0, "TP=4 prefill {path_name} rank {rank} vs rank 0 mismatch (m={m})");
                    }
                }
                let (pre_max, pre_rel) = err_metrics_f32(&r0, &h_pre_oracle);
                eprintln!(
                    "TP4_MOE_PREFILL_PARITY m={m:3} ({path_name}): max_abs={pre_max:.3e} rel_l2={pre_rel:.3e}"
                );
                assert!(
                    pre_rel < 5e-4,
                    "TP=4 sharded prefill {path_name} rel_l2 too high at m={m}: {pre_rel}"
                );
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "benchmarks EP=4 (balanced & skewed) vs TP=4 sharded MoE across decode and prefill shapes inside 4-GPU CUDA Graphs"
    )]
    #[expect(
        clippy::similar_names,
        reason = "parallel EP=4 balanced/skewed and TP=4 timing/buffer bindings are intentionally named symmetrically"
    )]
    fn run_tp4_sharded_moe_bench(streams: &[CudaStream]) {
        // 128 distinct slots => 601.6 MB/GPU for BOTH EP=4 (32 full slots/GPU) and TP=4 (128 shard slots/GPU),
        // >4.7x larger than 128 MB L2 so both modes stream realistically from GDDR7 while keeping peak VRAM ~1.0 GiB/GPU!
        const N_SLOTS_EP: usize = 32;
        const N_SLOTS_TP: usize = 128;
        const MAX_M_DEC: usize = 32;
        const MAX_M_PRE: usize = 4_096;

        let full_layout = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_FULL);
        let shard_layout = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_LOCAL);

        let mut one_full = vec![0u8; full_layout.stride];
        fill_synthetic_full_expert(0, &mut one_full);
        let mut one_shard = vec![0u8; shard_layout.stride];
        shard_full_expert(&one_full, 0, &mut one_shard);

        // Allocate shared decode & prefill scratch across GPUs 0..3 (~340 MB/GPU).
        let mut d_a_bf16 = Vec::with_capacity(4);
        let mut d_shared = Vec::with_capacity(4);
        let mut d_idx = Vec::with_capacity(4);
        let mut d_wts = Vec::with_capacity(4);
        let mut d_act_dec = Vec::with_capacity(4);
        let mut d_part = Vec::with_capacity(4);
        let mut d_gws_dec = Vec::with_capacity(4);
        let mut d_hc_in = Vec::with_capacity(4);
        let mut d_post_mix = Vec::with_capacity(4);
        let mut d_comb_mix = Vec::with_capacity(4);
        let mut d_pre_mix = Vec::with_capacity(4);
        let mut d_norm_w = Vec::with_capacity(4);
        let mut d_hc_out = Vec::with_capacity(4);
        let mut d_norm_out = Vec::with_capacity(4);

        let mut d_pre_a = Vec::with_capacity(4);
        let mut d_pre_af16 = Vec::with_capacity(4);
        let mut d_pre_act = Vec::with_capacity(4);
        let mut d_pre_sub = Vec::with_capacity(4);
        let mut d_pre_out = Vec::with_capacity(4);
        let mut d_pre_gws = Vec::with_capacity(4);
        let mut d_pre_idx = Vec::with_capacity(4);
        let mut d_pre_wts = Vec::with_capacity(4);
        let mut d_pre_cold = Vec::with_capacity(4);
        let mut d_hbm_mask = Vec::with_capacity(4);

        for (rank, st) in streams.iter().enumerate() {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            let mut a_b = DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("b_a");
            a_b.zero_async(st).expect("z");
            let mut sh_b = DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("b_sh");
            sh_b.zero_async(st).expect("z");
            let mut hc_b = DeviceBuf::<u16>::alloc(MAX_M_DEC * 4 * TP4_MOE_HIDDEN).expect("b_hc");
            hc_b.zero_async(st).expect("z");
            let mut pm_b = DeviceBuf::<f32>::alloc(MAX_M_DEC * 4).expect("b_pm");
            pm_b.zero_async(st).expect("z");
            let mut cm_b = DeviceBuf::<f32>::alloc(MAX_M_DEC * 16).expect("b_cm");
            cm_b.zero_async(st).expect("z");
            let mut pr_b = DeviceBuf::<f32>::alloc(MAX_M_DEC * 4).expect("b_pr");
            pr_b.zero_async(st).expect("z");
            let mut nw_b = DeviceBuf::<u16>::alloc(TP4_MOE_HIDDEN).expect("b_nw");
            nw_b.zero_async(st).expect("z");
            d_a_bf16.push(a_b);
            d_shared.push(sh_b);
            d_idx.push(DeviceBuf::<i32>::alloc(MAX_M_DEC * TP4_MOE_TOPK).expect("b_idx"));
            d_wts.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_TOPK).expect("b_wts"));
            d_act_dec.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_INTER_FULL).expect("b_act"));
            d_part.push(DeviceBuf::<f32>::alloc(MAX_M_DEC * TP4_MOE_TOPK * TP4_MOE_HIDDEN).expect("b_part"));
            d_gws_dec.push(DeviceBuf::<i32>::alloc(8_192).expect("b_gws"));
            d_hc_in.push(hc_b);
            d_post_mix.push(pm_b);
            d_comb_mix.push(cm_b);
            d_pre_mix.push(pr_b);
            d_norm_w.push(nw_b);
            d_hc_out.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * 4 * TP4_MOE_HIDDEN).expect("b_hco"));
            d_norm_out.push(DeviceBuf::<u16>::alloc(MAX_M_DEC * TP4_MOE_HIDDEN).expect("b_no"));

            let mut pa = DeviceBuf::<u16>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("bp_a");
            pa.zero_async(st).expect("z");
            d_pre_a.push(pa);
            d_pre_af16.push(DeviceBuf::<u16>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("bp_af16"));
            d_pre_act.push(DeviceBuf::<u16>::alloc(MAX_M_PRE * TP4_MOE_TOPK * TP4_MOE_INTER_FULL).expect("bp_act"));
            d_pre_sub.push(DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("bp_sub"));
            d_pre_out.push(DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_HIDDEN).expect("bp_out"));
            d_pre_gws.push(DeviceBuf::<i32>::alloc(65_536).expect("bp_gws"));
            d_pre_idx.push(DeviceBuf::<i32>::alloc(MAX_M_PRE * TP4_MOE_TOPK).expect("bp_idx"));
            d_pre_wts.push(DeviceBuf::<f32>::alloc(MAX_M_PRE * TP4_MOE_TOPK).expect("bp_wts"));
            d_pre_cold.push(UvaPinnedBuf::<i32>::alloc(1 + 3 * TP4_MOE_EXPERTS).expect("bp_cold"));
            d_hbm_mask.push(DeviceBuf::from_slice(&[u64::MAX; 6], st).expect("bp_mask"));
        }
        sync_all_ranks(streams);

        let dec_ms = [1usize, 5, 6, 12, 16, 32];
        let pre_ms = [512usize, 4_096];

        // Measure one mode at a time so weight slab VRAM never doubles (~602 MB/GPU peak slab).
        let mut ep_bal_dec = vec![(0.0f64, 0.0f64); dec_ms.len()];
        let mut ep_skw_dec = vec![(0.0f64, 0.0f64); dec_ms.len()];
        let mut tp_bal_dec = vec![(0.0f64, 0.0f64); dec_ms.len()];
        let mut tp_skw_dec = vec![(0.0f64, 0.0f64); dec_ms.len()];
        let mut ep_bal_pre = vec![(0.0f64, 0.0f64); pre_ms.len()];
        let mut ep_skw_pre = vec![(0.0f64, 0.0f64); pre_ms.len()];
        let mut tp_bal_pre = vec![(0.0f64, 0.0f64); pre_ms.len()];
        let mut tp_skw_pre = vec![(0.0f64, 0.0f64); pre_ms.len()];

        for mode in 0..2usize {
            let is_tp = mode == 1;
            let inter = if is_tp { TP4_MOE_INTER_LOCAL } else { TP4_MOE_INTER_FULL };
            let all_slots = i32::from(is_tp);
            let layout = MoeTestSlotLayout::for_inter(inter);
            let n_slots = if is_tp { N_SLOTS_TP } else { N_SLOTS_EP };
            let proto = if is_tp { &one_shard } else { &one_full };

            let mut d_slabs = Vec::with_capacity(4);
            let mut d_ptrs = Vec::with_capacity(4);
            for (rank, st) in streams.iter().enumerate() {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                let mut slab = DeviceBuf::<u8>::alloc(n_slots * layout.stride).expect("bench slab");
                for s in 0..n_slots {
                    // SAFETY: `s * layout.stride + layout.stride <= slab.len()`.
                    let dst = unsafe { slab.as_mut_ptr().add(s * layout.stride) };
                    check_cuda(
                        // SAFETY: copies one expert slot into disjoint slab slice; synced below.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                dst.cast(),
                                proto.as_ptr().cast(),
                                layout.stride,
                                st.raw(),
                            )
                        },
                        "bench_slab_h2d",
                    )
                    .expect("bench slab h2d");
                }
                let ptrs = build_expert_ptrs_from_slab(
                    slab.as_ptr(),
                    layout,
                    n_slots,
                    if is_tp { None } else { Some(rank) },
                );
                d_ptrs.push(DeviceBuf::from_slice(&ptrs, st).expect("bench ptrs"));
                d_slabs.push(slab);
                // Sync before `ptrs` drops at the end of this loop iteration.
                st.sync().expect("sync bench slab upload");
            }
            sync_all_ranks(streams);

            for &skew in &[RouteSkew::Balanced, RouteSkew::Skewed] {
                let skewed = skew == RouteSkew::Skewed;
                // Decode benchmark
                for (mi, &m) in dec_ms.iter().enumerate() {
                    let (h_idx, h_wts) = make_routes(m, skew);
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        check_cuda(
                            // SAFETY: copies `m * topk` routes into live device buffer; synced before `h_idx` drops.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    d_idx[rank].as_mut_ptr().cast(),
                                    h_idx.as_ptr().cast(),
                                    h_idx.len() * std::mem::size_of::<i32>(),
                                    streams[rank].raw(),
                                )
                            },
                            "b_idx",
                        )
                        .expect("b idx");
                        check_cuda(
                            // SAFETY: copies `m * topk` weights into live device buffer; synced before `h_wts` drops.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    d_wts[rank].as_mut_ptr().cast(),
                                    h_wts.as_ptr().cast(),
                                    h_wts.len() * std::mem::size_of::<f32>(),
                                    streams[rank].raw(),
                                )
                            },
                            "b_wts",
                        )
                        .expect("b wts");
                    }
                    sync_all_ranks(streams);

                    let mut g_moe = Vec::with_capacity(4);
                    let mut g_full = Vec::with_capacity(4);
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        g_moe.push(
                            CudaGraphExec::capture(&streams[rank], |st| {
                                check_cuda(
                                    // SAFETY: benchmark MoE GEMM inside CUDA graph.
                                    unsafe {
                                        ffi::ds_moe_grouped_mxfp4_forward(
                                            d_a_bf16[rank].as_ptr(),
                                            d_ptrs[rank].as_ptr(),
                                            d_idx[rank].as_ptr(),
                                            d_wts[rank].as_ptr(),
                                            d_act_dec[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            d_part[rank].as_ptr().cast_mut(),
                                            d_gws_dec[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            d32(m),
                                            d32(TP4_MOE_TOPK),
                                            d32(TP4_MOE_EXPERTS),
                                            d32(TP4_MOE_HIDDEN),
                                            d32(inter),
                                            TP4_MOE_SWIGLU_LIMIT,
                                            st.raw(),
                                        )
                                    },
                                    "g_moe",
                                )
                            })
                            .expect("capture g_moe"),
                        );
                        g_full.push(
                            CudaGraphExec::capture(&streams[rank], |st| {
                                check_cuda(
                                    // SAFETY: benchmark MoE GEMM inside CUDA graph.
                                    unsafe {
                                        ffi::ds_moe_grouped_mxfp4_forward(
                                            d_a_bf16[rank].as_ptr(),
                                            d_ptrs[rank].as_ptr(),
                                            d_idx[rank].as_ptr(),
                                            d_wts[rank].as_ptr(),
                                            d_act_dec[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            d_part[rank].as_ptr().cast_mut(),
                                            d_gws_dec[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            d32(m),
                                            d32(TP4_MOE_TOPK),
                                            d32(TP4_MOE_EXPERTS),
                                            d32(TP4_MOE_HIDDEN),
                                            d32(inter),
                                            TP4_MOE_SWIGLU_LIMIT,
                                            st.raw(),
                                        )
                                    },
                                    "g_full_moe",
                                )?;
                                check_cuda(
                                    // SAFETY: benchmark fused P2P AllReduce + HC + RMSNorm inside CUDA graph.
                                    unsafe {
                                        ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                                            d32(rank),
                                            d_shared[rank].as_ptr(),
                                            d_part[rank].as_ptr(),
                                            if is_tp { std::ptr::null() } else { d_idx[rank].as_ptr() },
                                            d_hc_in[rank].as_ptr(),
                                            d_post_mix[rank].as_ptr(),
                                            d_comb_mix[rank].as_ptr(),
                                            d_hc_out[rank].as_ptr().cast_mut(),
                                            d_pre_mix[rank].as_ptr(),
                                            d_norm_w[rank].as_ptr(),
                                            d_norm_out[rank].as_ptr().cast_mut(),
                                            d32(m),
                                            d32(TP4_MOE_TOPK),
                                            all_slots,
                                            0,
                                            1e-6,
                                            st.raw(),
                                        )
                                    },
                                    "g_full_ar",
                                )
                            })
                            .expect("capture g_full"),
                        );
                    }
                    let moe_us = time_4gpu_graphs(&g_moe, streams, 10, 60);
                    let full_us = time_4gpu_graphs(&g_full, streams, 10, 60);
                    if is_tp {
                        if skewed {
                            tp_skw_dec[mi] = (moe_us, full_us);
                        } else {
                            tp_bal_dec[mi] = (moe_us, full_us);
                        }
                    } else if skewed {
                        ep_skw_dec[mi] = (moe_us, full_us);
                    } else {
                        ep_bal_dec[mi] = (moe_us, full_us);
                    }
                }

                // Prefill benchmark
                for (mi, &m) in pre_ms.iter().enumerate() {
                    let (h_idx, h_wts) = make_routes(m, skew);
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        check_cuda(
                            // SAFETY: copies `m * topk` routes into live device buffer; synced before `h_idx` drops.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    d_pre_idx[rank].as_mut_ptr().cast(),
                                    h_idx.as_ptr().cast(),
                                    h_idx.len() * std::mem::size_of::<i32>(),
                                    streams[rank].raw(),
                                )
                            },
                            "bp_idx",
                        )
                        .expect("bp idx");
                        check_cuda(
                            // SAFETY: copies `m * topk` weights into live device buffer; synced before `h_wts` drops.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    d_pre_wts[rank].as_mut_ptr().cast(),
                                    h_wts.as_ptr().cast(),
                                    h_wts.len() * std::mem::size_of::<f32>(),
                                    streams[rank].raw(),
                                )
                            },
                            "bp_wts",
                        )
                        .expect("bp wts");
                    }
                    sync_all_ranks(streams);

                    let mut g_pmoe = Vec::with_capacity(4);
                    let mut g_pfull = Vec::with_capacity(4);
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        g_pmoe.push(
                            CudaGraphExec::capture(&streams[rank], |st| {
                                check_cuda(
                                    // SAFETY: benchmark prefill MoE inside CUDA graph.
                                    unsafe {
                                        ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                                            d_pre_a[rank].as_ptr(),
                                            d_ptrs[rank].as_ptr(),
                                            d_hbm_mask[rank].as_ptr(),
                                            d_pre_idx[rank].as_ptr(),
                                            d_pre_wts[rank].as_ptr(),
                                            d_pre_af16[rank].as_ptr().cast_mut(),
                                            d_pre_act[rank].as_ptr().cast_mut(),
                                            d_pre_sub[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            0,
                                            d_pre_gws[rank].as_ptr().cast_mut(),
                                            d_pre_cold[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            std::ptr::null_mut(),
                                            1,
                                            d32(m),
                                            d32(TP4_MOE_TOPK),
                                            d32(TP4_MOE_EXPERTS),
                                            d32(TP4_MOE_HIDDEN),
                                            d32(inter),
                                            TP4_MOE_SWIGLU_LIMIT,
                                            st.raw(),
                                        )
                                    },
                                    "g_pmoe",
                                )
                            })
                            .expect("capture g_pmoe"),
                        );
                        g_pfull.push(
                            CudaGraphExec::capture(&streams[rank], |st| {
                                check_cuda(
                                    // SAFETY: benchmark prefill MoE inside CUDA graph.
                                    unsafe {
                                        ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                                            d_pre_a[rank].as_ptr(),
                                            d_ptrs[rank].as_ptr(),
                                            d_hbm_mask[rank].as_ptr(),
                                            d_pre_idx[rank].as_ptr(),
                                            d_pre_wts[rank].as_ptr(),
                                            d_pre_af16[rank].as_ptr().cast_mut(),
                                            d_pre_act[rank].as_ptr().cast_mut(),
                                            d_pre_sub[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            0,
                                            d_pre_gws[rank].as_ptr().cast_mut(),
                                            d_pre_cold[rank].as_ptr().cast_mut(),
                                            std::ptr::null_mut(),
                                            std::ptr::null_mut(),
                                            1,
                                            d32(m),
                                            d32(TP4_MOE_TOPK),
                                            d32(TP4_MOE_EXPERTS),
                                            d32(TP4_MOE_HIDDEN),
                                            d32(inter),
                                            TP4_MOE_SWIGLU_LIMIT,
                                            st.raw(),
                                        )
                                    },
                                    "g_pfull_moe",
                                )?;
                                check_cuda(
                                    // SAFETY: benchmark prefill FP32-via-BF16 P2P AllReduce inside CUDA graph.
                                    unsafe {
                                        ffi::ds_p2p_allreduce_f32_via_bf16(
                                            d32(rank),
                                            d_pre_sub[rank].as_ptr(),
                                            d_pre_out[rank].as_ptr().cast_mut(),
                                            d32(m * TP4_MOE_HIDDEN),
                                            st.raw(),
                                        )
                                    },
                                    "g_pfull_ar",
                                )
                            })
                            .expect("capture g_pfull"),
                        );
                    }
                    let pmoe_us = time_4gpu_graphs(&g_pmoe, streams, 5, 25);
                    let pfull_us = time_4gpu_graphs(&g_pfull, streams, 5, 25);
                    if is_tp {
                        if skewed {
                            tp_skw_pre[mi] = (pmoe_us, pfull_us);
                        } else {
                            tp_bal_pre[mi] = (pmoe_us, pfull_us);
                        }
                    } else if skewed {
                        ep_skw_pre[mi] = (pmoe_us, pfull_us);
                    } else {
                        ep_bal_pre[mi] = (pmoe_us, pfull_us);
                    }
                }
            }
            sync_all_ranks(streams);
            drop(d_ptrs);
            drop(d_slabs);
        }

        for (mi, &m) in dec_ms.iter().enumerate() {
            let (eb_m, eb_f) = ep_bal_dec[mi];
            let (es_m, es_f) = ep_skw_dec[mi];
            let (tb_m, tb_f) = tp_bal_dec[mi];
            let (ts_m, ts_f) = tp_skw_dec[mi];
            eprintln!(
                "TP4_MOE_BENCH DECODE m={m:2}: SKEWED MoE [EP4={es_m:6.1}us TP4={ts_m:6.1}us ({:+.1}%)] MoE+AR [EP4={es_f:6.1}us TP4={ts_f:6.1}us ({:+.1}%)] | BALANCED MoE [EP4={eb_m:6.1}us TP4={tb_m:6.1}us ({:+.1}%)] MoE+AR [EP4={eb_f:6.1}us TP4={tb_f:6.1}us ({:+.1}%)]",
                (ts_m - es_m) / es_m * 100.0,
                (ts_f - es_f) / es_f * 100.0,
                (tb_m - eb_m) / eb_m * 100.0,
                (tb_f - eb_f) / eb_f * 100.0,
            );
        }
        for (mi, &m) in pre_ms.iter().enumerate() {
            let (eb_m, eb_f) = ep_bal_pre[mi];
            let (es_m, es_f) = ep_skw_pre[mi];
            let (tb_m, tb_f) = tp_bal_pre[mi];
            let (ts_m, ts_f) = tp_skw_pre[mi];
            eprintln!(
                "TP4_MOE_BENCH PREFILL m={m:4}: SKEWED MoE [EP4={es_m:7.1}us TP4={ts_m:7.1}us ({:+.1}%)] MoE+AR [EP4={es_f:7.1}us TP4={ts_f:7.1}us ({:+.1}%)] | BALANCED MoE [EP4={eb_m:7.1}us TP4={tb_m:7.1}us ({:+.1}%)] MoE+AR [EP4={eb_f:7.1}us TP4={tb_f:7.1}us ({:+.1}%)]",
                (ts_m - es_m) / es_m * 100.0,
                (ts_f - es_f) / es_f * 100.0,
                (tb_m - eb_m) / eb_m * 100.0,
                (tb_f - eb_f) / eb_f * 100.0,
            );
        }
    }

    #[test]
    fn test_tp4_sharded_moe_parity_and_bench() {
        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            return;
        }
        let _restore = RestoreDev0;
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init");

        let mut streams = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            streams.push(CudaStream::new().expect("create stream"));
        }

        run_tp4_sharded_moe_parity(&streams);
        run_tp4_sharded_moe_bench(&streams);
    }

    const ENGRAM_TEST_DIM: usize = 5_120;
    const ENGRAM_TEST_HC: usize = 4;
    const ENGRAM_TEST_BLOCKS: usize = ENGRAM_TEST_HC + 1;
    const ENGRAM_TEST_N_FULL: usize = ENGRAM_TEST_BLOCKS * ENGRAM_TEST_DIM; // 25_600
    const ENGRAM_TEST_DIM_LOCAL: usize = ENGRAM_TEST_DIM / 4; // 1_280
    const ENGRAM_TEST_N_SHARD: usize = ENGRAM_TEST_BLOCKS * ENGRAM_TEST_DIM_LOCAL; // 6_400
    const ENGRAM_TEST_K: usize = 6_144;
    const ENGRAM_TEST_DEAD_ID: u32 = 129_264;
    const ENGRAM_TEST_EPS: f32 = 1e-6;

    fn shard_engram_wkv_test_rank(w_full: &[u8], s_full: &[u8], rank: usize) -> (Vec<u8>, Vec<u8>) {
        let s_dim = ENGRAM_TEST_DIM / 32;
        let s_dim_local = ENGRAM_TEST_DIM_LOCAL / 32;
        let s_cols = ENGRAM_TEST_K / 32;
        let mut w_sh = Vec::with_capacity(ENGRAM_TEST_N_SHARD * ENGRAM_TEST_K);
        let mut s_sh = Vec::with_capacity(ENGRAM_TEST_BLOCKS * s_dim_local * s_cols);
        for blk in 0..ENGRAM_TEST_BLOCKS {
            let w_off = (blk * ENGRAM_TEST_DIM + rank * ENGRAM_TEST_DIM_LOCAL) * ENGRAM_TEST_K;
            w_sh.extend_from_slice(&w_full[w_off..w_off + ENGRAM_TEST_DIM_LOCAL * ENGRAM_TEST_K]);
            let s_off = (blk * s_dim + rank * s_dim_local) * s_cols;
            s_sh.extend_from_slice(&s_full[s_off..s_off + s_dim_local * s_cols]);
        }
        (w_sh, s_sh)
    }

    fn bf16_ulp_diff(a: u16, b: u16) -> u16 {
        if a == b {
            return 0;
        }
        let to_ord = |u: u16| -> i32 {
            if (u & 0x8000) != 0 {
                -i32::from(u & 0x7FFF)
            } else {
                i32::from(u)
            }
        };
        let d = (to_ord(a) - to_ord(b)).unsigned_abs();
        u16::try_from(d.min(u32::from(u16::MAX))).expect("clamped u16")
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates invalid-arg rejection, numerical parity across all decode/prefill shapes + dead/null masks, and 4-GPU CUDA Graph latency of TP=4 sharded vs replicated engram.wkv"
    )]
    #[expect(
        clippy::similar_names,
        reason = "paired replicated vs sharded FP8 weight, scale, swizzled scale, and timing bindings are symmetrically named"
    )]
    #[test]
    fn test_tp4_sharded_engram_wkv_parity_and_bench() {
        const MAX_M: usize = 2_048;
        struct BadEngramArgs {
            rank: i32,
            x: *mut u16,
            kv: *const u16,
            q: *const u16,
            k: *const u16,
            n_tokens: i32,
            dim: i32,
            hc: i32,
        }

        let _guard = P2P_4GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut dev_count = 0i32;
        check_cuda(
            // SAFETY: out-pointer is a stack local.
            unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) },
            "get_device_count",
        )
        .expect("cudaGetDeviceCount");
        if dev_count < 4 {
            return;
        }
        let _restore = RestoreDev0;
        let dev_ids = [0i32, 1, 2, 3];
        check_cuda(
            // SAFETY: `dev_ids` is a valid 4-element slice.
            unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), 4) },
            "ds_p2p_init",
        )
        .expect("ds_p2p_init");

        let mut streams = Vec::with_capacity(4);
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            // SAFETY: initializes per-device cuBLASLt handle for rank `rank`.
            check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init").expect("cublaslt_init");
            streams.push(CudaStream::new().expect("create stream"));
        }

        // Deterministic synthetic FP8 E4M3 weights (`[25600, 6144]`), UE8M0 scales (`[800, 192]`),
        // and BF16 inputs keeping magnitudes in realistic O(0.1..1.0) range (safe for 100 graph replays).
        // FP8 E4M3FN byte table covering small signed finite values in [-1.5, +1.5].
        let fp8_vals: [u8; 16] = [
            0x28, 0x30, 0x34, 0x38, 0x3C, 0x2C, 0x24, 0x00,
            0xA8, 0xB0, 0xB4, 0xB8, 0xBC, 0xAC, 0xA4, 0x20,
        ];
        let mut h_w_full = vec![0u8; ENGRAM_TEST_N_FULL * ENGRAM_TEST_K];
        for (i, b) in h_w_full.iter_mut().enumerate() {
            *b = fp8_vals[(i * 13 + (i >> 7) * 5 + 3) & 15];
        }
        // UE8M0 scales in [117..120] => 2^-10..2^-7 (~0.001..0.008) so K/V outputs stay O(0.05..0.5).
        let s_cols = ENGRAM_TEST_K / 32;
        let s_rows_full = ENGRAM_TEST_N_FULL / 32;
        let mut h_s_full = vec![0u8; s_rows_full * s_cols];
        for (i, b) in h_s_full.iter_mut().enumerate() {
            *b = u8::try_from(117 + ((i * 7 + 1) & 3)).expect("scale byte");
        }
        let h_q_w: Vec<u16> = (0..ENGRAM_TEST_HC * ENGRAM_TEST_DIM)
            .map(|i| bf16::from_f32(0.75 + (sh((i * 11 + 3) % 19) - 9.0) * 0.04).to_bits())
            .collect();
        let h_k_w: Vec<u16> = (0..ENGRAM_TEST_HC * ENGRAM_TEST_DIM)
            .map(|i| bf16::from_f32(0.80 + (sh((i * 17 + 5) % 23) - 11.0) * 0.03).to_bits())
            .collect();
        let h_emb: Vec<u16> = (0..MAX_M * ENGRAM_TEST_K)
            .map(|i| bf16::from_f32((sh((i * 29 + 7) % 37) - 18.0) * 0.03).to_bits())
            .collect();
        let h_x_init: Vec<u16> = (0..MAX_M * ENGRAM_TEST_HC * ENGRAM_TEST_DIM)
            .map(|i| bf16::from_f32((sh((i * 19 + 13) % 31) - 15.0) * 0.05).to_bits())
            .collect();

        // Upload per-rank sharded weights + inputs + replicated weights (for benchmark comparison).
        let mut d_w_sh = Vec::with_capacity(4);
        let mut d_s_sh = Vec::with_capacity(4);
        let mut d_sw_sh = Vec::with_capacity(4);
        let mut d_w_rep = Vec::with_capacity(4);
        let mut d_s_rep = Vec::with_capacity(4);
        let mut d_sw_rep = Vec::with_capacity(4);
        let mut d_q_w = Vec::with_capacity(4);
        let mut d_k_w = Vec::with_capacity(4);
        let mut d_emb = Vec::with_capacity(4);
        let mut d_kv_sh = Vec::with_capacity(4);
        let mut d_kv_rep = Vec::with_capacity(4);
        let mut d_x = Vec::with_capacity(4);
        let mut d_tids = Vec::with_capacity(4);

        // SAFETY: pure size queries for valid model shapes.
        let sw_sh_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(ENGRAM_TEST_N_SHARD), d32(ENGRAM_TEST_K)) };
        // SAFETY: pure size queries for valid model shapes.
        let sw_rep_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(ENGRAM_TEST_N_FULL), d32(ENGRAM_TEST_K)) };

        for (rank, st) in streams.iter().enumerate() {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            let (w_sh, s_sh) = shard_engram_wkv_test_rank(&h_w_full, &h_s_full, rank);
            let w_sh_d = DeviceBuf::from_slice(&w_sh, st).expect("w_sh");
            let s_sh_d = DeviceBuf::from_slice(&s_sh, st).expect("s_sh");
            let mut sw_sh_d = DeviceBuf::<u8>::alloc(sw_sh_bytes).expect("sw_sh");
            check_cuda(
                // SAFETY: `s_sh_d` and `sw_sh_d` are live on `rank` for `(6400, 6144)`.
                unsafe {
                    ffi::ds_swizzle_fp8_blk32_scales(
                        s_sh_d.as_ptr(),
                        sw_sh_d.as_mut_ptr(),
                        d32(ENGRAM_TEST_N_SHARD),
                        d32(ENGRAM_TEST_K),
                        st.raw(),
                    )
                },
                "swizzle_sh",
            )
            .expect("swizzle sh");

            let w_rep_d = DeviceBuf::from_slice(&h_w_full, st).expect("w_rep");
            let s_rep_d = DeviceBuf::from_slice(&h_s_full, st).expect("s_rep");
            let mut sw_rep_d = DeviceBuf::<u8>::alloc(sw_rep_bytes).expect("sw_rep");
            check_cuda(
                // SAFETY: `s_rep_d` and `sw_rep_d` are live on `rank` for `(25600, 6144)`.
                unsafe {
                    ffi::ds_swizzle_fp8_blk32_scales(
                        s_rep_d.as_ptr(),
                        sw_rep_d.as_mut_ptr(),
                        d32(ENGRAM_TEST_N_FULL),
                        d32(ENGRAM_TEST_K),
                        st.raw(),
                    )
                },
                "swizzle_rep",
            )
            .expect("swizzle rep");

            d_w_sh.push(w_sh_d);
            d_s_sh.push(s_sh_d);
            d_sw_sh.push(sw_sh_d);
            d_w_rep.push(w_rep_d);
            d_s_rep.push(s_rep_d);
            d_sw_rep.push(sw_rep_d);
            d_q_w.push(DeviceBuf::from_slice(&h_q_w, st).expect("q_w"));
            d_k_w.push(DeviceBuf::from_slice(&h_k_w, st).expect("k_w"));
            d_emb.push(DeviceBuf::from_slice(&h_emb, st).expect("emb"));
            d_kv_sh.push(DeviceBuf::<u16>::alloc(MAX_M * ENGRAM_TEST_N_SHARD).expect("kv_sh"));
            d_kv_rep.push(DeviceBuf::<u16>::alloc(MAX_M * ENGRAM_TEST_N_FULL).expect("kv_rep"));
            d_x.push(DeviceBuf::from_slice(&h_x_init, st).expect("x_hc"));
            d_tids.push(DeviceBuf::<u32>::alloc(MAX_M).expect("tids"));
            // Sync before temporary `w_sh`/`s_sh` pageable buffers drop on this iteration.
            st.sync().expect("sync rank upload");
        }
        sync_all_ranks(&streams);

        // 1. Invalid-argument rejection checks on rank 0
        // SAFETY: device 0 is valid.
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
        let st0 = streams[0].raw();
        let x0_ptr = d_x[0].as_mut_ptr();
        // SAFETY: +1 stays within `d_x[0]` (`len >= 2048 * 4 * 5120`).
        let x0_misaligned = unsafe { x0_ptr.add(1) };
        let bad_cases = [
            // n_tokens <= 0
            BadEngramArgs { rank: 0, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 0, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            BadEngramArgs { rank: 0, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: -1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            // rank out of range
            BadEngramArgs { rank: -1, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            BadEngramArgs { rank: 4, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            // bad dim / hc_mult
            BadEngramArgs { rank: 0, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: 4_096, hc: d32(ENGRAM_TEST_HC) },
            BadEngramArgs { rank: 0, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: 2 },
            // null required pointers
            BadEngramArgs { rank: 0, x: std::ptr::null_mut(), kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            BadEngramArgs { rank: 0, x: x0_ptr, kv: std::ptr::null(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            BadEngramArgs { rank: 0, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: std::ptr::null(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            BadEngramArgs { rank: 0, x: x0_ptr, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: std::ptr::null(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
            // misaligned pointer (non-16B aligned)
            BadEngramArgs { rank: 0, x: x0_misaligned, kv: d_kv_sh[0].as_ptr(), q: d_q_w[0].as_ptr(), k: d_k_w[0].as_ptr(), n_tokens: 1, dim: d32(ENGRAM_TEST_DIM), hc: d32(ENGRAM_TEST_HC) },
        ];
        for (idx, c) in bad_cases.iter().enumerate() {
            // SAFETY: negative validation call expected to return `cudaErrorInvalidValue` before any launch.
            let rc = unsafe {
                ffi::ds_p2p_engram_gate_sharded_bf16(
                    c.rank,
                    c.x,
                    c.kv,
                    c.q,
                    c.k,
                    std::ptr::null(),
                    ENGRAM_TEST_DEAD_ID,
                    c.n_tokens,
                    c.dim,
                    c.hc,
                    ENGRAM_TEST_EPS,
                    st0,
                )
            };
            assert_ne!(rc, 0, "invalid-arg case {idx} unexpectedly succeeded");
        }

        // 2. End-to-end numerical parity across `m = 1, 6, 16, 32, 512, 2048`
        //    covering: (a) mixed alive + dead_token_id mask, (b) token_ids == nullptr,
        //    and (c) all-dead batch (`m = 6`), testing BOTH sync_mode=0 and sync_mode=1!
        let mut d_x_ref = DeviceBuf::<u16>::alloc(MAX_M * ENGRAM_TEST_HC * ENGRAM_TEST_DIM).expect("x_ref");
        for &m in &[1usize, 6, 16, 32, 512, 2_048] {
            let x_elems = m * ENGRAM_TEST_HC * ENGRAM_TEST_DIM;
            let mask_modes: &[(&str, Option<Vec<u32>>)] = if m == 6 {
                &[
                    ("masked", Some((0..m).map(|t| if t % 3 == 1 { ENGRAM_TEST_DEAD_ID } else { u32::try_from(t + 100).expect("tok") }).collect())),
                    ("null_tids", None),
                    ("all_dead", Some(vec![ENGRAM_TEST_DEAD_ID; m])),
                ]
            } else {
                &[
                    ("masked", Some((0..m).map(|t| if (m == 1 && t == 0) || (m > 1 && t % 5 == 2) { ENGRAM_TEST_DEAD_ID } else { u32::try_from(t + 100).expect("tok") }).collect())),
                    ("null_tids", None),
                ]
            };

            for (mask_name, tids_opt) in mask_modes {
                if let Some(ref tids) = *tids_opt {
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        check_cuda(
                            // SAFETY: copies `m` u32s into `d_tids[rank]`; synced before drop.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    d_tids[rank].as_mut_ptr().cast(),
                                    tids.as_ptr().cast(),
                                    tids.len() * std::mem::size_of::<u32>(),
                                    streams[rank].raw(),
                                )
                            },
                            "h2d_tids",
                        )
                        .expect("h2d tids");
                    }
                    sync_all_ranks(&streams);
                }

                // Reference on GPU 0: Replicated `[25600, 6144]` wkv GEMM + `ds_engram_gate_masked_bf16`.
                // SAFETY: device 0 is valid.
                check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_dev0").expect("set dev0");
                check_cuda(
                    // SAFETY: copies `x_elems` u16s into `d_x_ref`; synced before host read.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            d_x_ref.as_mut_ptr().cast(),
                            h_x_init.as_ptr().cast(),
                            x_elems * std::mem::size_of::<u16>(),
                            streams[0].raw(),
                        )
                    },
                    "h2d_x_ref",
                )
                .expect("h2d x_ref");
                let ref_wkv_rc = if m == 1 {
                    // SAFETY: replicated `m == 1` wkv GEMV on GPU 0.
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            d_emb[0].as_ptr(),
                            d_w_rep[0].as_ptr(),
                            d_s_rep[0].as_ptr(),
                            d_kv_rep[0].as_mut_ptr(),
                            d32(m),
                            d32(ENGRAM_TEST_N_FULL),
                            d32(ENGRAM_TEST_K),
                            streams[0].raw(),
                        )
                    }
                } else {
                    // SAFETY: replicated `m >= 2` wkv MXFP8 GEMM on GPU 0.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            d_emb[0].as_ptr(),
                            d_w_rep[0].as_ptr(),
                            d_sw_rep[0].as_ptr(),
                            d_kv_rep[0].as_mut_ptr(),
                            d32(m),
                            d32(ENGRAM_TEST_N_FULL),
                            d32(ENGRAM_TEST_K),
                            streams[0].raw(),
                        )
                    }
                };
                check_cuda(ref_wkv_rc, "ref_engram_wkv").expect("ref engram wkv");
                let ref_tids_ptr = if tids_opt.is_some() {
                    d_tids[0].as_ptr()
                } else {
                    std::ptr::null()
                };
                check_cuda(
                    // SAFETY: replicated Engram gate on GPU 0.
                    unsafe {
                        ffi::ds_engram_gate_masked_bf16(
                            d_x_ref.as_mut_ptr(),
                            d_kv_rep[0].as_ptr(),
                            d_q_w[0].as_ptr(),
                            d_k_w[0].as_ptr(),
                            ref_tids_ptr,
                            ENGRAM_TEST_DEAD_ID,
                            d32(m),
                            d32(ENGRAM_TEST_DIM),
                            d32(ENGRAM_TEST_HC),
                            ENGRAM_TEST_EPS,
                            streams[0].raw(),
                        )
                    },
                    "ref_engram_gate",
                )
                .expect("ref engram gate");
                let mut h_ref = vec![0u16; x_elems];
                d_x_ref.copy_prefix_to_host(&mut h_ref, &streams[0]).expect("d2h ref");

                for &(sync_mode, mode_label) in &[(-1i32, "auto"), (0i32, "1bar"), (1i32, "sync_steps")] {
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        check_cuda(
                            // SAFETY: resets `d_x[rank]` to initial `h_x_init`; synced before drop.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    d_x[rank].as_mut_ptr().cast(),
                                    h_x_init.as_ptr().cast(),
                                    x_elems * std::mem::size_of::<u16>(),
                                    streams[rank].raw(),
                                )
                            },
                            "h2d_x",
                        )
                        .expect("h2d x");
                        let sh_wkv_rc = if m == 1 {
                            // SAFETY: sharded `[6400, 6144]` `m == 1` wkv GEMV on rank `rank`.
                            unsafe {
                                ffi::ds_fp8_block32_gemm_bf16(
                                    d_emb[rank].as_ptr(),
                                    d_w_sh[rank].as_ptr(),
                                    d_s_sh[rank].as_ptr(),
                                    d_kv_sh[rank].as_mut_ptr(),
                                    d32(m),
                                    d32(ENGRAM_TEST_N_SHARD),
                                    d32(ENGRAM_TEST_K),
                                    streams[rank].raw(),
                                )
                            }
                        } else {
                            // SAFETY: sharded `[6400, 6144]` `m >= 2` wkv MXFP8 GEMM on rank `rank`.
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    d_emb[rank].as_ptr(),
                                    d_w_sh[rank].as_ptr(),
                                    d_sw_sh[rank].as_ptr(),
                                    d_kv_sh[rank].as_mut_ptr(),
                                    d32(m),
                                    d32(ENGRAM_TEST_N_SHARD),
                                    d32(ENGRAM_TEST_K),
                                    streams[rank].raw(),
                                )
                            }
                        };
                        check_cuda(sh_wkv_rc, "sh_engram_wkv").expect("sh engram wkv");
                        let tids_ptr = if tids_opt.is_some() {
                            d_tids[rank].as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        let sh_gate_rc = if sync_mode < 0 {
                            // SAFETY: TP=4 sharded P2P Engram gate (auto mode) on rank `rank`.
                            unsafe {
                                ffi::ds_p2p_engram_gate_sharded_bf16(
                                    d32(rank),
                                    d_x[rank].as_mut_ptr(),
                                    d_kv_sh[rank].as_ptr(),
                                    d_q_w[rank].as_ptr(),
                                    d_k_w[rank].as_ptr(),
                                    tids_ptr,
                                    ENGRAM_TEST_DEAD_ID,
                                    d32(m),
                                    d32(ENGRAM_TEST_DIM),
                                    d32(ENGRAM_TEST_HC),
                                    ENGRAM_TEST_EPS,
                                    streams[rank].raw(),
                                )
                            }
                        } else {
                            // SAFETY: TP=4 sharded P2P Engram gate (explicit sync mode) on rank `rank`.
                            unsafe {
                                ffi::ds_p2p_engram_gate_sharded_mode_bf16(
                                    d32(rank),
                                    d_x[rank].as_mut_ptr(),
                                    d_kv_sh[rank].as_ptr(),
                                    d_q_w[rank].as_ptr(),
                                    d_k_w[rank].as_ptr(),
                                    tids_ptr,
                                    ENGRAM_TEST_DEAD_ID,
                                    d32(m),
                                    d32(ENGRAM_TEST_DIM),
                                    d32(ENGRAM_TEST_HC),
                                    ENGRAM_TEST_EPS,
                                    sync_mode,
                                    streams[rank].raw(),
                                )
                            }
                        };
                        check_cuda(sh_gate_rc, "sh_engram_gate").expect("sh engram gate");
                    }
                    sync_all_ranks(&streams);

                    let mut r0 = vec![0u16; x_elems];
                    for rank in 0..4usize {
                        // SAFETY: `rank` is in `0..4`.
                        check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                        let mut rr = vec![0u16; x_elems];
                        d_x[rank].copy_prefix_to_host(&mut rr, &streams[rank]).expect("d2h x");
                        if rank == 0 {
                            r0 = rr;
                        } else {
                            assert_eq!(
                                rr, r0,
                                "TP=4 sharded Engram rank {rank} != rank 0 (m={m}, mask={mask_name}, mode={mode_label})"
                            );
                        }
                    }

                    // Verify 0 NaNs/Infs, bit-exact untouched dead tokens, and tight BF16 parity vs replicated ref.
                    let mut max_abs = 0.0f32;
                    let mut max_ulp = 0u16;
                    let mut non_finite = 0usize;
                    let mut dead_mismatches = 0usize;
                    for tok in 0..m {
                        let is_dead = tids_opt
                            .as_ref()
                            .is_some_and(|tv| tv[tok] == ENGRAM_TEST_DEAD_ID);
                        let row_base = tok * ENGRAM_TEST_HC * ENGRAM_TEST_DIM;
                        for off in 0..ENGRAM_TEST_HC * ENGRAM_TEST_DIM {
                            let idx = row_base + off;
                            let got_bits = r0[idx];
                            let ref_bits = h_ref[idx];
                            let got_f = bf16::from_bits(got_bits).to_f32();
                            if !got_f.is_finite() {
                                non_finite += 1;
                            }
                            if is_dead && got_bits != h_x_init[idx] {
                                dead_mismatches += 1;
                            }
                            let diff = (got_f - bf16::from_bits(ref_bits).to_f32()).abs();
                            if diff > max_abs {
                                max_abs = diff;
                            }
                            let ulp = bf16_ulp_diff(got_bits, ref_bits);
                            if ulp > max_ulp {
                                max_ulp = ulp;
                            }
                        }
                    }
                    assert_eq!(
                        non_finite, 0,
                        "non-finite outputs detected (m={m}, mask={mask_name}, mode={mode_label})"
                    );
                    assert_eq!(
                        dead_mismatches, 0,
                        "dead-masked tokens were modified (m={m}, mask={mask_name}, mode={mode_label})"
                    );
                    eprintln!(
                        "TP4_ENGRAM_PARITY m={m:4} mask={mask_name:9} mode={mode_label:10}: max_abs={max_abs:.3e} max_bf16_ulp={max_ulp} ranks_bit_exact=true"
                    );
                    assert!(
                        max_ulp <= 2 && max_abs <= 2e-2,
                        "TP=4 sharded Engram parity exceeded tolerance (m={m}, mask={mask_name}, mode={mode_label}): max_abs={max_abs}, max_ulp={max_ulp}"
                    );
                }
            }
        }
        drop(d_x_ref);

        // 3. 4-GPU CUDA Graph End-to-End Microbenchmark (`wkv GEMM + gate`) at m = 1, 6, 16, 32, 64, 512, 2048
        //    comparing Replicated [25600, 6144] vs Sharded [6400, 6144] (1-barrier vs sync-steps)!
        let all_alive_tids = vec![100u32; MAX_M];
        for rank in 0..4usize {
            // SAFETY: `rank` is in `0..4`.
            check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
            check_cuda(
                // SAFETY: uploads `all_alive_tids` into `d_tids[rank]`; synced below.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        d_tids[rank].as_mut_ptr().cast(),
                        all_alive_tids.as_ptr().cast(),
                        all_alive_tids.len() * std::mem::size_of::<u32>(),
                        streams[rank].raw(),
                    )
                },
                "bench_tids",
            )
            .expect("bench tids");
        }
        sync_all_ranks(&streams);

        for &m in &[1usize, 6, 8, 12, 16, 32, 64, 512, 2_048] {
            let (warmup, iters) = if m <= 64 { (20usize, 100usize) } else { (10usize, 40usize) };
            let mut g_rep_e2e = Vec::with_capacity(4);
            let mut g_sh_1bar_e2e = Vec::with_capacity(4);
            let mut g_sh_sync_e2e = Vec::with_capacity(4);
            let mut g_sh_1bar_gate = Vec::with_capacity(4);
            let mut g_sh_sync_gate = Vec::with_capacity(4);

            for rank in 0..4usize {
                // SAFETY: `rank` is in `0..4`.
                check_cuda(unsafe { ffi::ds_cuda_set_device(d32(rank)) }, "set_dev").expect("set dev");
                // Reset `d_x[rank]` so values stay small across benchmark shapes.
                check_cuda(
                    // SAFETY: resets `d_x[rank]` for clean finite magnitudes.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            d_x[rank].as_mut_ptr().cast(),
                            h_x_init.as_ptr().cast(),
                            m * ENGRAM_TEST_HC * ENGRAM_TEST_DIM * std::mem::size_of::<u16>(),
                            streams[rank].raw(),
                        )
                    },
                    "bench_reset_x",
                )
                .expect("bench reset x");
                streams[rank].sync().expect("sync reset");

                // Replicated end-to-end (wkv GEMM + gate)
                g_rep_e2e.push(
                    CudaGraphExec::capture(&streams[rank], |st| {
                        let wkv_rc = if m == 1 {
                            // SAFETY: benchmark replicated `m == 1` wkv GEMV inside CUDA graph.
                            unsafe {
                                ffi::ds_fp8_block32_gemm_bf16(
                                    d_emb[rank].as_ptr(),
                                    d_w_rep[rank].as_ptr(),
                                    d_s_rep[rank].as_ptr(),
                                    d_kv_rep[rank].as_ptr().cast_mut(),
                                    d32(m),
                                    d32(ENGRAM_TEST_N_FULL),
                                    d32(ENGRAM_TEST_K),
                                    st.raw(),
                                )
                            }
                        } else {
                            // SAFETY: benchmark replicated `m >= 2` wkv MXFP8 GEMM inside CUDA graph.
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    d_emb[rank].as_ptr(),
                                    d_w_rep[rank].as_ptr(),
                                    d_sw_rep[rank].as_ptr(),
                                    d_kv_rep[rank].as_ptr().cast_mut(),
                                    d32(m),
                                    d32(ENGRAM_TEST_N_FULL),
                                    d32(ENGRAM_TEST_K),
                                    st.raw(),
                                )
                            }
                        };
                        check_cuda(wkv_rc, "bench_rep_wkv")?;
                        check_cuda(
                            // SAFETY: benchmark replicated Engram gate inside CUDA graph.
                            unsafe {
                                ffi::ds_engram_gate_masked_bf16(
                                    d_x[rank].as_ptr().cast_mut(),
                                    d_kv_rep[rank].as_ptr(),
                                    d_q_w[rank].as_ptr(),
                                    d_k_w[rank].as_ptr(),
                                    d_tids[rank].as_ptr(),
                                    ENGRAM_TEST_DEAD_ID,
                                    d32(m),
                                    d32(ENGRAM_TEST_DIM),
                                    d32(ENGRAM_TEST_HC),
                                    ENGRAM_TEST_EPS,
                                    st.raw(),
                                )
                            },
                            "bench_rep_gate",
                        )
                    })
                    .expect("capture rep"),
                );

                // Sharded 1-barrier & sync-steps (both e2e and gate-only)
                for (sync_mode, out_e2e, out_gate) in [
                    (0i32, &mut g_sh_1bar_e2e, &mut g_sh_1bar_gate),
                    (1i32, &mut g_sh_sync_e2e, &mut g_sh_sync_gate),
                ] {
                    out_e2e.push(
                        CudaGraphExec::capture(&streams[rank], |st| {
                            let wkv_rc = if m == 1 {
                                // SAFETY: benchmark sharded `m == 1` wkv GEMV inside CUDA graph.
                                unsafe {
                                    ffi::ds_fp8_block32_gemm_bf16(
                                        d_emb[rank].as_ptr(),
                                        d_w_sh[rank].as_ptr(),
                                        d_s_sh[rank].as_ptr(),
                                        d_kv_sh[rank].as_ptr().cast_mut(),
                                        d32(m),
                                        d32(ENGRAM_TEST_N_SHARD),
                                        d32(ENGRAM_TEST_K),
                                        st.raw(),
                                    )
                                }
                            } else {
                                // SAFETY: benchmark sharded `m >= 2` wkv MXFP8 GEMM inside CUDA graph.
                                unsafe {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                        d_emb[rank].as_ptr(),
                                        d_w_sh[rank].as_ptr(),
                                        d_sw_sh[rank].as_ptr(),
                                        d_kv_sh[rank].as_ptr().cast_mut(),
                                        d32(m),
                                        d32(ENGRAM_TEST_N_SHARD),
                                        d32(ENGRAM_TEST_K),
                                        st.raw(),
                                    )
                                }
                            };
                            check_cuda(wkv_rc, "bench_sh_wkv")?;
                            check_cuda(
                                // SAFETY: benchmark sharded P2P Engram gate inside CUDA graph.
                                unsafe {
                                    ffi::ds_p2p_engram_gate_sharded_mode_bf16(
                                        d32(rank),
                                        d_x[rank].as_ptr().cast_mut(),
                                        d_kv_sh[rank].as_ptr(),
                                        d_q_w[rank].as_ptr(),
                                        d_k_w[rank].as_ptr(),
                                        d_tids[rank].as_ptr(),
                                        ENGRAM_TEST_DEAD_ID,
                                        d32(m),
                                        d32(ENGRAM_TEST_DIM),
                                        d32(ENGRAM_TEST_HC),
                                        ENGRAM_TEST_EPS,
                                        sync_mode,
                                        st.raw(),
                                    )
                                },
                                "bench_sh_gate",
                            )
                        })
                        .expect("capture sh e2e"),
                    );
                    out_gate.push(
                        CudaGraphExec::capture(&streams[rank], |st| {
                            check_cuda(
                                // SAFETY: benchmark gate-only sharded P2P Engram gate inside CUDA graph.
                                unsafe {
                                    ffi::ds_p2p_engram_gate_sharded_mode_bf16(
                                        d32(rank),
                                        d_x[rank].as_ptr().cast_mut(),
                                        d_kv_sh[rank].as_ptr(),
                                        d_q_w[rank].as_ptr(),
                                        d_k_w[rank].as_ptr(),
                                        d_tids[rank].as_ptr(),
                                        ENGRAM_TEST_DEAD_ID,
                                        d32(m),
                                        d32(ENGRAM_TEST_DIM),
                                        d32(ENGRAM_TEST_HC),
                                        ENGRAM_TEST_EPS,
                                        sync_mode,
                                        st.raw(),
                                    )
                                },
                                "bench_sh_gate_only",
                            )
                        })
                        .expect("capture sh gate"),
                    );
                }
            }

            let rep_us = time_4gpu_graphs(&g_rep_e2e, &streams, warmup, iters);
            let sh_1bar_us = time_4gpu_graphs(&g_sh_1bar_e2e, &streams, warmup, iters);
            let sh_sync_us = time_4gpu_graphs(&g_sh_sync_e2e, &streams, warmup, iters);
            let g_1bar_us = time_4gpu_graphs(&g_sh_1bar_gate, &streams, warmup, iters);
            let g_sync_us = time_4gpu_graphs(&g_sh_sync_gate, &streams, warmup, iters);
            let best_us = sh_1bar_us.min(sh_sync_us);
            let best_mode = if sh_1bar_us <= sh_sync_us { "1bar" } else { "sync_steps" };
            let delta_2l = 2.0 * (best_us - rep_us);
            eprintln!(
                "TP4_ENGRAM_BENCH m={m:4} ({:5.1} KiB/rk): REP={rep_us:7.1}us | SH_1BAR={sh_1bar_us:7.1}us (gate={g_1bar_us:6.1}us) | SH_SYNC={sh_sync_us:7.1}us (gate={g_sync_us:6.1}us) | BEST={best_mode:10} delta_1L={:+7.1}us delta_2L={:+7.1}us ({:.2}x)",
                f64_of(m * 2_608) / 1024.0,
                best_us - rep_us,
                delta_2l,
                rep_us / best_us,
            );
        }
    }

    /// Premise test for moving the image encoder to its own stream (`vision/encode-async`): one host
    /// thread, a decode-shaped captured graph on stream A (40 x [`RMSNorm` 8x5120, BF16 product 8x384x5120,
    /// BF16 product 8x512x5120], High priority like the engine's step stream), and the encoder's attention
    /// kernel queued back to back on stream B with no host sync. Four arms in one run: B = the current
    /// kernel and B = the scalar kernel it replaced (`_ref`), each at lowest and at equal priority.
    /// Prints `VIS_CONT` lines: A's pass rate alone and while B runs, B's stretch, the host cost of
    /// queueing a whole encode's worth of launches behind a busy stream, and of one event poll.
    /// Asserts only that A keeps completing passes while B is busy.
    #[test]
    fn kopt_vis_stream_contention() {
        fn env_usize(name: &str, default: usize) -> usize {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
        }
        fn median(v: &[f64]) -> f64 {
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            s[s.len() / 2]
        }
        fn minimum(v: &[f64]) -> f64 {
            v.iter().copied().fold(f64::INFINITY, f64::min)
        }
        fn maximum(v: &[f64]) -> f64 {
            v.iter().copied().fold(0.0, f64::max)
        }
        let dev = Gb300Device::init().expect("init device");
        let n = env_usize("KOPT_VIS_N", 8649);
        // Back-to-back attention calls per arm: enough for a few hundred ms of stream B either way.
        let calls_ref = env_usize("KOPT_VIS_CALLS", 8);
        let calls_new = env_usize("KOPT_VIS_CALLS_NEW", 200);
        let reps = env_usize("KOPT_REPS", 5);
        let a_layers = env_usize("KOPT_A_LAYERS", 40);
        let heads = 16usize;
        let hd = 64usize;
        let a_rows = 8usize;
        let d = 5120usize;
        let n_gate = 384usize;
        let n_proj = 512usize;

        let stream_a = dev.create_stream_with_priority(StreamPriority::High).expect("stream a");
        let stream_b_low = dev.create_stream_with_priority(StreamPriority::Normal).expect("stream b low");
        let stream_b_same = dev.create_stream_with_priority(StreamPriority::High).expect("stream b same");

        let mk = |len: usize, salt: usize| -> Vec<u16> {
            (0..len)
                .map(|i| {
                    let h = (i.wrapping_mul(2_654_435_761).wrapping_add(salt.wrapping_mul(40_503))) >> 7;
                    bf16::from_f32((sh(h % 201) - 100.0) * 0.01).to_bits()
                })
                .collect()
        };
        // Stream B: the attention kernel's four planes, as in `vis_sdpa_kernel_timing`.
        let len_b = heads * n * hd;
        let q_dev = DeviceBuf::from_slice(&mk(len_b, 1), &stream_a).unwrap();
        let k_dev = DeviceBuf::from_slice(&mk(len_b, 2), &stream_a).unwrap();
        let v_dev = DeviceBuf::from_slice(&mk(len_b, 3), &stream_a).unwrap();
        let mut o_dev = DeviceBuf::<u16>::alloc(len_b).unwrap();
        // A small buffer for the "rest of the encoder" launches queued behind the attention kernel.
        let mut small_x = DeviceBuf::from_slice(&mk(64 * 1024, 9), &stream_a).unwrap();
        let small_b = DeviceBuf::from_slice(&mk(1024, 10), &stream_a).unwrap();
        // Stream A: decode-shaped rows and weights.
        let x_dev = DeviceBuf::from_slice(&mk(a_rows * d, 4), &stream_a).unwrap();
        let wn_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(1.0).to_bits(); d], &stream_a).unwrap();
        let mut y_dev = DeviceBuf::<u16>::alloc(a_rows * d).unwrap();
        let wg_dev = DeviceBuf::from_slice(&mk(n_gate * d, 5), &stream_a).unwrap();
        let wp_dev = DeviceBuf::from_slice(&mk(n_proj * d, 6), &stream_a).unwrap();
        let mut og_dev = DeviceBuf::<f32>::alloc(a_rows * n_gate).unwrap();
        let mut op_dev = DeviceBuf::<f32>::alloc(a_rows * n_proj).unwrap();
        stream_a.sync().unwrap();

        let y_ptr = y_dev.as_mut_ptr();
        let og_ptr = og_dev.as_mut_ptr();
        let op_ptr = op_dev.as_mut_ptr();
        let a_layer = |s: &CudaStream| -> Result<()> {
            // SAFETY: every pointer is a live device buffer of this test body sized for the shape given,
            // and all launches ride `s`, which is synced before the buffers drop.
            unsafe {
                check_cuda(
                    ffi::ds_rmsnorm_bf16(x_dev.as_ptr(), wn_dev.as_ptr(), y_ptr, d32(a_rows), d32(d), 1e-6, s.raw()),
                    "a rmsnorm",
                )?;
                check_cuda(
                    ffi::ds_cublaslt_bf16_gemm_f32(y_ptr, wg_dev.as_ptr(), og_ptr, d32(a_rows), d32(n_gate), d32(d), s.raw()),
                    "a gemm gate",
                )?;
                check_cuda(
                    ffi::ds_cublaslt_bf16_gemm_f32(y_ptr, wp_dev.as_ptr(), op_ptr, d32(a_rows), d32(n_proj), d32(d), s.raw()),
                    "a gemm proj",
                )
            }
        };
        // First call of a product shape may time candidates and sync: do it before anything is measured.
        a_layer(&stream_a).unwrap();
        stream_a.sync().unwrap();
        let graph_a = CudaGraphExec::capture(&stream_a, |s| {
            for _ in 0..a_layers {
                a_layer(s)?;
            }
            Ok(())
        })
        .expect("capture a");
        let a_pass = || {
            graph_a.launch(&stream_a).unwrap();
            stream_a.sync().unwrap();
        };
        let o_ptr = o_dev.as_mut_ptr();
        let sdpa_kernel = |s: &CudaStream, reference: bool| {
            // SAFETY: the four planes hold `heads * n * 64` BF16 values each and outlive the sync
            // that ends every arm below.
            let rc = unsafe {
                if reference {
                    ffi::ds_vision_sdpa_bidirectional_bf16_ref(
                        q_dev.as_ptr(),
                        k_dev.as_ptr(),
                        v_dev.as_ptr(),
                        o_ptr,
                        d32(n),
                        d32(heads),
                        0.125,
                        s.raw(),
                    )
                } else {
                    ffi::ds_vision_sdpa_bidirectional_bf16(
                        q_dev.as_ptr(),
                        k_dev.as_ptr(),
                        v_dev.as_ptr(),
                        o_ptr,
                        d32(n),
                        d32(heads),
                        0.125,
                        s.raw(),
                    )
                }
            };
            check_cuda(rc, "vision sdpa").unwrap();
        };
        let sdpa = |s: &CudaStream| sdpa_kernel(s, false);
        let sx_ptr = small_x.as_mut_ptr();
        let small = |s: &CudaStream| {
            check_cuda(
                // SAFETY: `small_x` holds 64 x 1024 BF16 values and `small_b` 1024, both live to the end.
                unsafe { ffi::ds_vision_add_bias_bf16(sx_ptr, small_b.as_ptr(), 64, 1024, s.raw()) },
                "small launch",
            )
            .unwrap();
        };
        // Warm everything once.
        for _ in 0..8 {
            a_pass();
        }
        for sb in [&stream_b_low, &stream_b_same] {
            sdpa_kernel(sb, false);
            sdpa_kernel(sb, true);
            small(sb);
            sb.sync().unwrap();
        }
        // (name, stream B, old reference kernel?, back-to-back calls)
        let arms: [(&str, &CudaStream, bool, usize); 4] = [
            ("B_new_kernel_lowest_priority", &stream_b_low, false, calls_new),
            ("B_new_kernel_same_priority", &stream_b_same, false, calls_new),
            ("B_ref_kernel_lowest_priority", &stream_b_low, true, calls_ref),
            ("B_ref_kernel_same_priority", &stream_b_same, true, calls_ref),
        ];
        let ev = CudaEvent::new().expect("event");

        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let mut a_solo_ms: Vec<f64> = Vec::new();
        let mut a_solo_max: Vec<f64> = Vec::new();
        let mut b_solo: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut b_cont: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut a_cont_ms: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut a_cont_max: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut a_cont_passes: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut enq_ms: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut a_cont_mean_rate: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut a_cont_slow: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut a_cont_slow_ms: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..reps {
            // A alone.
            let mut per: Vec<f64> = Vec::new();
            for _ in 0..50 {
                let t = std::time::Instant::now();
                a_pass();
                per.push(ms(t));
            }
            a_solo_ms.push(median(&per));
            a_solo_max.push(maximum(&per));
            for (pi, &(_, sb, reference, calls)) in arms.iter().enumerate() {
                // B alone: queue, record, wait on the event.
                let t = std::time::Instant::now();
                for _ in 0..calls {
                    sdpa_kernel(sb, reference);
                }
                ev.record(sb).unwrap();
                ev.sync().unwrap();
                b_solo[pi].push(ms(t));
                // Contended: queue B with no sync, then run A passes until B's event fires.
                let t = std::time::Instant::now();
                for _ in 0..calls {
                    sdpa_kernel(sb, reference);
                }
                ev.record(sb).unwrap();
                enq_ms[pi].push(ms(t));
                let mut per: Vec<f64> = Vec::new();
                while !ev.is_complete().unwrap() {
                    let tp = std::time::Instant::now();
                    a_pass();
                    per.push(ms(tp));
                }
                b_cont[pi].push(ms(t));
                assert!(!per.is_empty(), "stream A completed no pass while stream B was busy");
                a_cont_passes[pi].push(f64_of(per.len()));
                a_cont_mean_rate[pi].push(f64_of(per.len()) * 1e3 / per.iter().sum::<f64>());
                a_cont_slow[pi].push(f64_of(per.iter().filter(|&&p| p > 5.0).count()));
                a_cont_slow_ms[pi].push(per.iter().filter(|&&p| p > 5.0).sum::<f64>());
                a_cont_ms[pi].push(median(&per));
                a_cont_max[pi].push(maximum(&per));
                sb.sync().unwrap();
            }
        }
        let a_solo = median(&a_solo_ms);
        println!(
            "VIS_CONT A_alone n_rows={a_rows} layers={a_layers} pass_ms median={a_solo:.3} min={:.3} worst_pass_ms={:.3} passes_per_s={:.1} reps={reps}",
            minimum(&a_solo_ms),
            maximum(&a_solo_max),
            1e3 / a_solo
        );
        for (pi, &(name, _, _, calls)) in arms.iter().enumerate() {
            let bs = median(&b_solo[pi]);
            let bc = median(&b_cont[pi]);
            let ac = median(&a_cont_ms[pi]);
            println!(
                "VIS_CONT {name} n={n} calls={calls}: B_ms_per_call_alone={:.3} B_alone_ms median={bs:.1} min={:.1} | B_contended_ms median={bc:.1} min={:.1} stretch={:.2}x | A_contended pass_ms median={ac:.3} min={:.3} worst_pass_ms={:.3} passes_per_s={:.1} share_of_alone={:.3} passes_during_B median={:.0} | A_mean_passes_per_s median={:.1} min={:.1} mean_share_of_alone={:.3} | passes_over_5ms median={:.0} their_total_ms median={:.1} | enqueue_B_host_ms median={:.3} max={:.3}",
                bs / f64_of(calls),
                minimum(&b_solo[pi]),
                minimum(&b_cont[pi]),
                bc / bs,
                minimum(&a_cont_ms[pi]),
                maximum(&a_cont_max[pi]),
                1e3 / ac,
                a_solo / ac,
                median(&a_cont_passes[pi]),
                median(&a_cont_mean_rate[pi]),
                minimum(&a_cont_mean_rate[pi]),
                median(&a_cont_mean_rate[pi]) * a_solo / 1e3,
                median(&a_cont_slow[pi]),
                median(&a_cont_slow_ms[pi]),
                median(&enq_ms[pi]),
                maximum(&enq_ms[pi]),
            );
        }

        // Host cost of queueing one whole encode's worth of launches (32 layers x [1 attention + 12 small])
        // behind a stream that is already busy, with no sync, and of polling its event meanwhile.
        for (pi, sb) in [&stream_b_low, &stream_b_same].into_iter().enumerate() {
            let layers = env_usize("KOPT_ENQ_LAYERS", 32);
            let t = std::time::Instant::now();
            let mut worst = 0.0f64;
            for _ in 0..layers {
                for _ in 0..12 {
                    let tl = std::time::Instant::now();
                    small(sb);
                    worst = worst.max(ms(tl));
                }
                let tl = std::time::Instant::now();
                sdpa(sb);
                worst = worst.max(ms(tl));
            }
            ev.record(sb).unwrap();
            let enq = ms(t);
            let tq = std::time::Instant::now();
            let mut polls = 0usize;
            for _ in 0..1000 {
                let _ = ev.is_complete().unwrap();
                polls += 1;
            }
            let poll_us = ms(tq) * 1e3 / f64_of(polls);
            let mut per: Vec<f64> = Vec::new();
            while !ev.is_complete().unwrap() {
                let tp = std::time::Instant::now();
                a_pass();
                per.push(ms(tp));
            }
            let total = ms(t);
            sb.sync().unwrap();
            println!(
                "VIS_CONT full_encode_queue prio={} layers={layers} launches={}: enqueue_host_ms={enq:.3} worst_single_launch_ms={worst:.3} event_poll_us={poll_us:.2} drain_ms={total:.1} A_passes_meanwhile={} A_pass_ms median={:.3} worst={:.3} A_mean_passes_per_s={:.1} mean_share_of_alone={:.3} passes_over_5ms={} their_total_ms={:.1}",
                if pi == 0 { "lowest" } else { "same" },
                layers * 13,
                per.len(),
                median(&per),
                maximum(&per),
                f64_of(per.len()) * 1e3 / per.iter().sum::<f64>(),
                f64_of(per.len()) * a_solo / per.iter().sum::<f64>(),
                per.iter().filter(|&&p| p > 5.0).count(),
                per.iter().filter(|&&p| p > 5.0).sum::<f64>(),
            );
        }
        stream_a.sync().unwrap();
        drop(graph_a);
    }

    /// One card's slice of the routed prefill `MoE` stage at production shapes, all experts in HBM.
    struct KoptPrefillMoe {
        slab: DeviceBuf<u8>,
        ptrs: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
        mask: DeviceBuf<u64>,
        a: DeviceBuf<u16>,
        a_ws: DeviceBuf<u16>,
        act_ws: DeviceBuf<u16>,
        seed: DeviceBuf<f32>,
        sub: DeviceBuf<f32>,
        part: DeviceBuf<f32>,
        group_ws: DeviceBuf<i32>,
        idx: DeviceBuf<i32>,
        wts: DeviceBuf<f32>,
        cold: UvaPinnedBuf<i32>,
    }

    const KOPT_PART_MIN: usize = 64 << 20;

    /// Bytes the engine passes for the ordered W2 rows: what the dead `h_hc` slab has left behind the
    /// activations, for a whole chunk (slab sized for 8,192 tokens) or for one micro-batch half of `m` tokens.
    fn kopt_part_bytes(m: usize, half: bool) -> usize {
        let slab_m = if half { m } else { 8_192 };
        slab_m * TP4_MOE_HIDDEN * 6 - (m * TP4_MOE_TOPK * (TP4_MOE_INTER_LOCAL + 18)).next_multiple_of(256)
    }

    fn kopt_rng(st: &mut u64) -> u64 {
        *st ^= *st << 13;
        *st ^= *st >> 7;
        *st ^= *st << 17;
        *st
    }

    impl KoptPrefillMoe {
        /// `n_slots` distinct random experts back all 384 table entries.
        fn new(m: usize, n_slots: usize, stream: &CudaStream) -> Self {
            let l = MoeTestSlotLayout::for_inter(TP4_MOE_INTER_LOCAL);
            let mut st = 0x1234_5678_9ABC_DEF1u64;
            let mut host = vec![0u8; n_slots * l.stride];
            for c in host.chunks_exact_mut(8) {
                c.copy_from_slice(&kopt_rng(&mut st).to_le_bytes());
            }
            for s in host.chunks_exact_mut(l.stride) {
                for (off, len) in [
                    (l.w1_sc_off, l.w1_sc_bytes),
                    (l.w2_sc_off, l.w2_sc_bytes),
                    (l.w3_sc_off, l.w3_sc_bytes),
                ] {
                    for b in &mut s[off..off + len] {
                        *b = 118 + (*b % 6);
                    }
                }
            }
            let slab = DeviceBuf::from_slice(&host, stream).unwrap();
            let ptrs: Vec<_> = (0..TP4_MOE_EXPERTS)
                .map(|e| {
                    let at = |off: usize| slab.as_ptr().wrapping_add((e % n_slots) * l.stride + off);
                    ffi::DsMxfp4ExpertPtrs {
                        w1: at(l.w1_off),
                        w1_scale: at(l.w1_sc_off),
                        w2: at(l.w2_off),
                        w2_scale: at(l.w2_sc_off),
                        w3: at(l.w3_off),
                        w3_scale: at(l.w3_sc_off),
                        is_hbm: 1,
                    }
                })
                .collect();
            let unit = |r: u64| f32::from(u16::try_from(r >> 48).unwrap()) / 32768.0 - 1.0;
            let a: Vec<u16> = (0..m * TP4_MOE_HIDDEN)
                .map(|_| bf16::from_f32(unit(kopt_rng(&mut st))).to_bits())
                .collect();
            let seed: Vec<f32> = (0..m * TP4_MOE_HIDDEN).map(|_| unit(kopt_rng(&mut st)) * 0.3).collect();
            let me = Self {
                ptrs: DeviceBuf::from_slice(&ptrs, stream).unwrap(),
                mask: DeviceBuf::from_slice(&[u64::MAX; 6], stream).unwrap(),
                a: DeviceBuf::from_slice(&a, stream).unwrap(),
                a_ws: DeviceBuf::alloc(m * TP4_MOE_HIDDEN).unwrap(),
                act_ws: DeviceBuf::alloc(m * TP4_MOE_TOPK * 304).unwrap(),
                seed: DeviceBuf::from_slice(&seed, stream).unwrap(),
                sub: DeviceBuf::alloc(m * TP4_MOE_HIDDEN).unwrap(),
                part: DeviceBuf::alloc(kopt_part_bytes(m, false).max(KOPT_PART_MIN) / 4).unwrap(),
                group_ws: DeviceBuf::alloc(65_536).unwrap(),
                idx: DeviceBuf::alloc(m * TP4_MOE_TOPK).unwrap(),
                wts: DeviceBuf::alloc(m * TP4_MOE_TOPK).unwrap(),
                cold: UvaPinnedBuf::alloc(1 + 3 * TP4_MOE_EXPERTS).unwrap(),
                slab,
            };
            stream.sync().unwrap();
            assert!(!me.slab.as_ptr().is_null());
            me
        }

        fn set_routes(&mut self, idx: &[i32], wts: &[f32], stream: &CudaStream) {
            // SAFETY: both copies stay inside live buffers of at least these lengths; synced below.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.idx.as_mut_ptr().cast(),
                        idx.as_ptr().cast(),
                        std::mem::size_of_val(idx),
                        stream.raw(),
                    ) | ffi::ds_cuda_memcpy_h2d(
                        self.wts.as_mut_ptr().cast(),
                        wts.as_ptr().cast(),
                        std::mem::size_of_val(wts),
                        stream.raw(),
                    )
                },
                "kopt routes",
            )
            .unwrap();
            stream.sync().unwrap();
        }

        fn reseed(&mut self, m: usize, stream: &CudaStream) {
            // SAFETY: both buffers hold at least `m * hidden` f32.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        self.sub.as_mut_ptr().cast(),
                        self.seed.as_ptr().cast(),
                        m * TP4_MOE_HIDDEN * 4,
                        stream.raw(),
                    )
                },
                "kopt reseed",
            )
            .unwrap();
        }

        /// The whole stage as the engine calls it (quantise, group routes, W13, W2).
        /// `part_bytes == 0` selects the atomic path.
        fn stage(&mut self, m: usize, topk: usize, zero: bool, part_bytes: usize, stream: &CudaStream) {
            assert!(part_bytes <= self.part.len() * 4);
            // SAFETY: every buffer is live and sized for `m` tokens; all work is queued on `stream`.
            check_cuda(
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                        self.a.as_ptr(),
                        self.ptrs.as_ptr(),
                        self.mask.as_ptr(),
                        self.idx.as_ptr(),
                        self.wts.as_ptr(),
                        self.a_ws.as_mut_ptr(),
                        self.act_ws.as_mut_ptr(),
                        self.sub.as_mut_ptr(),
                        if part_bytes == 0 { std::ptr::null_mut() } else { self.part.as_mut_ptr() },
                        part_bytes,
                        self.group_ws.as_mut_ptr(),
                        self.cold.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        i32::from(zero),
                        d32(m),
                        d32(topk),
                        d32(TP4_MOE_EXPERTS),
                        d32(TP4_MOE_HIDDEN),
                        d32(TP4_MOE_INTER_LOCAL),
                        TP4_MOE_SWIGLU_LIMIT,
                        stream.raw(),
                    )
                },
                "kopt stage",
            )
            .unwrap();
        }
    }

    /// Hash of the exact bits, eight threads.
    fn kopt_hash(v: &[f32]) -> u64 {
        let parts: Vec<u64> = std::thread::scope(|s| {
            let hs: Vec<_> = v
                .chunks(v.len().div_ceil(8))
                .map(|c| {
                    s.spawn(move || {
                        c.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, x| {
                            (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23)
                        })
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        parts.iter().fold(7u64, |h, p| (h ^ p).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31))
    }

    /// Is the routed prefill `MoE` stage repeatable? Same inputs, `KOPT_N` runs, distinct output hashes.
    /// `topk=1` is the control. The reference is the fixed-order sum `seed + slot0 + .. + slot5`, where each
    /// slot term comes from a run of the atomic path with the other five slots masked out.
    #[test]
    fn kopt_prefill_moe_repeat() {
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let runs = vis_env_list("KOPT_N", "200")[0];
        for m in vis_env_list("KOPT_M", "64,512,2048,8192") {
            let m = usize::try_from(m).unwrap();
            let n = m * TP4_MOE_HIDDEN;
            let mut t = KoptPrefillMoe::new(m, 32, &stream);
            let (idx, wts) = make_routes(m, RouteSkew::Skewed);
            let mut out = vec![0.0f32; n];

            let mut reference = vec![0.0f32; n];
            t.seed.copy_prefix_to_host(&mut reference, &stream).unwrap();
            for sk in 0..TP4_MOE_TOPK {
                let only: Vec<i32> =
                    idx.iter().enumerate().map(|(i, &e)| if i % TP4_MOE_TOPK == sk { e } else { -1 }).collect();
                t.set_routes(&only, &wts, &stream);
                t.stage(m, TP4_MOE_TOPK, true, 0, &stream);
                t.sub.copy_prefix_to_host(&mut out, &stream).unwrap();
                for (r, o) in reference.iter_mut().zip(&out) {
                    *r += *o;
                }
            }

            let (full, half) = (kopt_part_bytes(m, false), kopt_part_bytes(m, true));
            for (topk, arm, part) in [
                (1usize, "atomic", 0usize),
                (TP4_MOE_TOPK, "atomic", 0),
                (TP4_MOE_TOPK, "ordered", full),
                (TP4_MOE_TOPK, "ordered-half", half),
            ] {
                if topk == 1 {
                    let i1: Vec<i32> = idx.iter().step_by(TP4_MOE_TOPK).copied().collect();
                    let w1: Vec<f32> = wts.iter().step_by(TP4_MOE_TOPK).copied().collect();
                    t.set_routes(&i1, &w1, &stream);
                } else {
                    t.set_routes(&idx, &wts, &stream);
                }
                let mut first = vec![0.0f32; n];
                let mut seen = std::collections::HashSet::new();
                let (mut max_d, mut max_changed) = (0.0f32, 0usize);
                for run in 0..runs {
                    t.reseed(m, &stream);
                    t.stage(m, topk, false, part, &stream);
                    t.sub.copy_prefix_to_host(&mut out, &stream).unwrap();
                    if run == 0 {
                        first.copy_from_slice(&out);
                    }
                    if seen.insert(kopt_hash(&out)) && run > 0 {
                        let mut changed = 0usize;
                        for (x, y) in out.iter().zip(&first) {
                            changed += usize::from(x.to_bits() != y.to_bits());
                            max_d = max_d.max((x - y).abs());
                        }
                        max_changed = max_changed.max(changed);
                    }
                }
                let vs_ref = if topk == 1 {
                    "n/a".to_owned()
                } else {
                    let bad = first.iter().zip(&reference).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    format!("{bad}/{n}")
                };
                let mx = first.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                println!(
                    "KOPT_REPEAT m={m} topk={topk} arm={arm} runs={runs} distinct={} max_abs_diff={max_d:.3e} max_changed={max_changed}/{n} differs_from_fixed_order={vs_ref} max_abs_value={mx:.3e}",
                    seen.len()
                );
                if part > 0 {
                    assert_eq!(seen.len(), 1, "ordered path must repeat");
                    assert_eq!(vs_ref, format!("0/{n}"), "ordered path must equal the fixed-order sum");
                }
            }
        }
    }

    /// A token's row must not depend on what shares its chunk: `KOPT_LEN` tokens alone, then the same tokens
    /// at offsets 0 and `m - len` of an `m`-token chunk filled with other tokens.
    #[test]
    fn kopt_prefill_moe_composition() {
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        for (len, m) in [(58usize, 118usize), (60, 118), (64, 2048), (700, 5000)] {
            let mut t = KoptPrefillMoe::new(m, 32, &stream);
            let (idx, wts) = make_routes(m, RouteSkew::Skewed);
            let h = TP4_MOE_HIDDEN;
            let mut a = vec![0u16; m * h];
            let mut seed = vec![0.0f32; m * h];
            t.a.copy_prefix_to_host(&mut a, &stream).unwrap();
            t.seed.copy_prefix_to_host(&mut seed, &stream).unwrap();
            let part = kopt_part_bytes(m, false);
            let run = |t: &mut KoptPrefillMoe, lo: usize, n: usize, part: usize| {
                t.set_routes(&idx[lo * 6..(lo + n) * 6], &wts[lo * 6..(lo + n) * 6], &stream);
                t.a = DeviceBuf::from_slice(&a[lo * h..(lo + n) * h], &stream).unwrap();
                t.seed = DeviceBuf::from_slice(&seed[lo * h..(lo + n) * h], &stream).unwrap();
                t.reseed(n, &stream);
                t.stage(n, 6, false, part, &stream);
                let mut out = vec![0.0f32; n * h];
                t.sub.copy_prefix_to_host(&mut out, &stream).unwrap();
                out
            };
            let bad = |x: &[f32], y: &[f32]| x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            for (arm, part) in [("atomic", 0), ("ordered", part)] {
                let whole = run(&mut t, 0, m, part);
                let head = run(&mut t, 0, len, part);
                let tail = run(&mut t, m - len, len, part);
                let (b0, b1) = (bad(&head, &whole[..len * h]), bad(&tail, &whole[(m - len) * h..]));
                println!("KOPT_COMPOSE len={len} m={m} arm={arm} differ_at_start={b0}/{} differ_at_end={b1}", len * h);
                assert!(part == 0 || (b0, b1) == (0, 0));
            }
        }
    }

    /// Cold experts (only the single-card and EP placements have them): HBM tiles first, then one cold tile
    /// range, both ordered. Repeatable, and equal to `(seed + HBM slots in order) + cold slots in order`.
    #[test]
    fn kopt_prefill_moe_cold_repeat() {
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let m = 512usize;
        let n = m * TP4_MOE_HIDDEN;
        let mut t = KoptPrefillMoe::new(m, 32, &stream);
        let (idx, wts) = make_routes(m, RouteSkew::Skewed);
        let is_cold = |e: i32| e % 5 == 0;
        let mut out = vec![0.0f32; n];
        let mut reference = vec![0.0f32; n];
        t.seed.copy_prefix_to_host(&mut reference, &stream).unwrap();
        for cold in [false, true] {
            for sk in 0..TP4_MOE_TOPK {
                let only: Vec<i32> = idx
                    .iter()
                    .enumerate()
                    .map(|(i, &e)| if i % TP4_MOE_TOPK == sk && is_cold(e) == cold { e } else { -1 })
                    .collect();
                t.set_routes(&only, &wts, &stream);
                t.stage(m, TP4_MOE_TOPK, true, 0, &stream);
                t.sub.copy_prefix_to_host(&mut out, &stream).unwrap();
                for (r, o) in reference.iter_mut().zip(&out) {
                    *r += *o;
                }
            }
        }
        t.set_routes(&idx, &wts, &stream);
        let mut mask = [0u64; 6];
        for e in (0..384usize).filter(|&e| !is_cold(d32(e))) {
            mask[e / 64] |= 1 << (e % 64);
        }
        t.mask = DeviceBuf::from_slice(&mask, &stream).unwrap();
        let part = 16usize << 20;
        let mut seen = std::collections::HashSet::new();
        for _ in 0..50 {
            t.reseed(m, &stream);
            t.stage(m, TP4_MOE_TOPK, false, part, &stream);
            stream.sync().unwrap();
            let meta = t.cold.as_slice();
            let n_cold = usize::try_from(meta[0]).unwrap();
            assert!(n_cold > 0);
            let (lo, hi) = (meta[1 + 384], meta[1 + 2 * 384 + n_cold - 1]);
            // SAFETY: same live buffers as the HBM stage, same stream.
            check_cuda(
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range(
                        t.a_ws.as_ptr(),
                        t.ptrs.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        t.wts.as_ptr(),
                        t.act_ws.as_mut_ptr(),
                        t.sub.as_mut_ptr(),
                        t.part.as_mut_ptr(),
                        part,
                        t.group_ws.as_ptr(),
                        lo,
                        hi,
                        d32(m),
                        d32(TP4_MOE_TOPK),
                        d32(TP4_MOE_HIDDEN),
                        d32(TP4_MOE_INTER_LOCAL),
                        TP4_MOE_SWIGLU_LIMIT,
                        stream.raw(),
                    )
                },
                "kopt cold",
            )
            .unwrap();
            t.sub.copy_prefix_to_host(&mut out, &stream).unwrap();
            seen.insert(kopt_hash(&out));
        }
        let bad = out.iter().zip(&reference).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        println!("KOPT_COLD m={m} runs=50 distinct={} differs_from_reference={bad}/{n}", seen.len());
        assert_eq!((seen.len(), bad), (1, 0));
    }

    /// Time of the whole stage, one card's slice: atomic (0) against the ordered path at several budgets.
    /// `KOPT_ARMS` holds MiB for the ordered rows; -1 / -2 = what the engine passes (whole chunk / half).
    #[test]
    fn kopt_prefill_moe_timing() {
        let dev = Gb300Device::init().expect("init device");
        let stream = dev.create_stream().expect("stream");
        let arms = vis_env_list("KOPT_ARMS", "0,-1,-2");
        let rounds = vis_env_list("KOPT_ROUNDS", "7")[0];
        for m in vis_env_list("KOPT_M", "64,512,1024,2048,8192") {
            let m = usize::try_from(m).unwrap();
            let mut t = KoptPrefillMoe::new(m, 128, &stream);
            let (idx, wts) = make_routes(m, RouteSkew::Skewed);
            t.set_routes(&idx, &wts, &stream);
            t.reseed(m, &stream);
            let calls = (16_384 / m).clamp(4, 32);
            let graphs: Vec<CudaGraphExec> = arms
                .iter()
                .map(|&a| {
                    let part = match a {
                        -1 => kopt_part_bytes(m, false),
                        -2 => kopt_part_bytes(m, true),
                        mib => usize::try_from(mib).unwrap() << 20,
                    };
                    t.stage(m, TP4_MOE_TOPK, false, part, &stream);
                    stream.sync().unwrap();
                    CudaGraphExec::capture(&stream, |st| {
                        for _ in 0..calls {
                            t.stage(m, TP4_MOE_TOPK, false, part, st);
                        }
                        Ok(())
                    })
                    .unwrap()
                })
                .collect();
            for g in &graphs {
                g.launch(&stream).unwrap();
            }
            stream.sync().unwrap();
            let mut us = vec![[Vec::new(), Vec::new()]; arms.len()];
            for _ in 0..rounds {
                for half in 0..2 {
                    for (slot, g) in us.iter_mut().zip(&graphs) {
                        let t0 = std::time::Instant::now();
                        g.launch(&stream).unwrap();
                        stream.sync().unwrap();
                        slot[half].push(t0.elapsed().as_secs_f64() * 1e6 / f64::from(u32::try_from(calls).unwrap()));
                    }
                }
            }
            let med = |v: &[f64]| {
                let mut v = v.to_vec();
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let base = med(&us[0].concat());
            for (slot, &arm) in us.iter().zip(&arms) {
                let all = slot.concat();
                let min = all.iter().copied().fold(f64::MAX, f64::min);
                println!(
                    "KOPT_TIME m={m} arm={arm} us_per_call median={:.1} min={min:.1} a_vs_a={:.1} vs_first={:+.1}%",
                    med(&all),
                    (med(&slot[0]) - med(&slot[1])).abs(),
                    (med(&all) / base - 1.0) * 100.0
                );
            }
        }
    }
}
