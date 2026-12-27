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
        /// Zeroes `fill_elems` bytes at the start of each of `n_rows` rows spaced `stride_elems` bytes apart.
        pub fn ds_zero_u8_strided(
            ptr: *mut u8,
            stride_elems: usize,
            fill_elems: usize,
            n_rows: i32,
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
        /// Closes an active capture on `stream` and destroys the captured graph without instantiating it.
        pub fn ds_cuda_graph_abort_capture(stream: DsStream) -> i32;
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
        /// Official native FP4 KV writer: norms + `RoPE`s `index_k` to `MXFP4` (`E2M1` + block-32 `UE8M0`)
        /// and `RoPE`s `comp_latent` to `NVFP4` (`E2M1` + block-16 `E4M3FN`).
        pub fn ds_indexer_append_k_and_rope_latent_fp4(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_fp4: *mut u8,
            index_k_sf: *mut u8,
            compress_kv_fp4: *mut u8,
            compress_kv_sf: *mut u8,
            n_tokens: i32,
            max_comp_len: i32,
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
        /// Native `SM120` `mxf4` Tensor Core two-level indexer with explicit strides (`index_k` in `MXFP4` + on-the-fly `MXFP4` query quant).
        pub fn ds_indexer_score_topk_candidates_ring_strided_mxfp4(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_fp4: *const u8,
            index_k_sf: *const u8,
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
        /// Native `SM120` `mxf4` Tensor Core two-level indexer for contiguous (unstrided) scratch.
        pub fn ds_indexer_score_topk_candidates_ring_mxfp4(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_fp4: *const u8,
            index_k_sf: *const u8,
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
        /// Dual-source MLA attention with `BF16` window KV + `NVFP4` (`E2M1` + block-16 `E4M3FN`) compressed KV and `BF16` output.
        pub fn ds_sparse_mla_attn_rope_dual_nvfp4_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_fp4_base: *const u8,
            comp_kv_sf_base: *const u8,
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
        /// Dual-source MLA attention with `BF16` window KV + `NVFP4` (`E2M1` + block-16 `E4M3FN`) compressed KV and grouped `MXFP8` output.
        pub fn ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_fp4_base: *const u8,
            comp_kv_sf_base: *const u8,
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
        /// Deterministic SM120 small-N BF16→FP32 GEMM (`M <= 32, N <= 512, K >= 256, K % 8 == 0`), avoiding `cutlass_80_wmma` and `splitKreduce` fallbacks.
        pub fn ds_bf16_small_n_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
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
        /// into `ws->meta[save_meta_base..+nb]` (`save_meta_base` in `[nb, 192 - nb]`; `vocab >= 4096`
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
        /// `ViT`: bidirectionion online-softmax self-attention over `[H, N, 64]` BF16 tiles.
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
        /// Queries `cudaFuncGetAttributes` on the SM120 Tensor Core bidirectional `ViT` SDPA kernel, returning its per-thread local spill bytes and register count.
        pub fn ds_vision_sdpa_tc_local_bytes(
            out_local_bytes: *mut usize,
            out_num_regs: *mut i32,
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
    /// Records every launch `record` queued on `stream` and returns the replayable exec.
    ///
    /// Capture is cleanly aborted even when `record` returns an error or unwinds from a panic, so
    /// the stream is never left in capture mode and no graph executable is leaked.
    ///
    /// # Errors
    ///
    /// Fails with the error of `record` itself, or with the CUDA capture error when the graph
    /// could not be begun or ended.
    pub fn capture<F>(stream: &CudaStream, record: F) -> Result<Self>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        struct CaptureGuard<'a> {
            stream: &'a CudaStream,
            armed: bool,
        }
        impl Drop for CaptureGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    // SAFETY: `self.stream` is borrowed live and still in capture mode because the
                    // guard is armed only after `ds_cuda_graph_begin_capture` succeeds and disarmed
                    // before `ds_cuda_graph_end_capture` runs.
                    let _ = unsafe { ffi::ds_cuda_graph_abort_capture(self.stream.raw()) };
                }
            }
        }

        check_cuda(
            // SAFETY: the stream handle is live for the borrow's lifetime and read-only here.
            unsafe { ffi::ds_cuda_graph_begin_capture(stream.raw()) },
            "cudaStreamBeginCapture",
        )?;
        let mut guard = CaptureGuard {
            stream,
            armed: true,
        };
        let res = record(stream);
        if let Err(err) = res {
            drop(guard);
            return Err(err);
        }
        guard.armed = false;
        let mut raw: ffi::DsGraphExec = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes, and capture is still active on
        // `stream` because `guard` was just disarmed after `record` succeeded.
        let end_code = unsafe { ffi::ds_cuda_graph_end_capture(stream.raw(), &raw mut raw) };
        if let Err(err) = check_cuda(end_code, "cudaStreamEndCapture") {
            if !raw.is_null() {
                // SAFETY: `raw` was populated by `ds_cuda_graph_end_capture` and is not handed out,
                // so destroying it here releases the handle without leaking it.
                let _ = unsafe { ffi::ds_cuda_graph_destroy(raw) };
            }
            return Err(err);
        }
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
        // Verify range guards (`n_tokens == 0`, `n_tokens == 65`, `out_extra == 4`) with valid
        // non-null device pointers so range checks are tested independently of null checks.
        // SAFETY: device 0 is valid (`dev_count >= 4`).
        check_cuda(unsafe { ffi::ds_cuda_set_device(0) }, "set_device_0").expect("set_device 0");
        let mut act_buf = DeviceBuf::<u16>::alloc(16).expect("alloc act_buf");
        let mix_buf = DeviceBuf::<f32>::alloc(16).expect("alloc mix_buf");
        let idx_buf = DeviceBuf::<i32>::alloc(16).expect("alloc idx_buf");
        for &(n_tokens, out_extra, label) in &[
            (0i32, 0i32, "n_tokens=0"),
            (65i32, 0i32, "n_tokens=65"),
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

        // Backbone shapes (`topk=6`): One-Shot (b=1), Two-Shot flat (b=5,6), Two-Shot SMEM (b=2,12,32,48,64).
        for &b in &[1usize, 2usize, 5usize, 6usize, 12usize, 32usize, 48usize, 64usize] {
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
            (std::ptr::null(), 1, 4096, 192, "save_meta_base + nb > MB_MAX_ROWS"),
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

    const IDX_MIX_HEADS: usize = 32;
    const IDX_MIX_DIM: usize = 128;
    const IDX_MIX_SLOTS: usize = 4;
    const IDX_MIX_MAX_COMP: usize = 4_096;
    const IDX_MIX_WINDOW: usize = 16;
    const IDX_MIX_RING: usize = 32;
    const IDX_MIX_TOPK: usize = 32;
    const IDX_MIX_RATIO: usize = 2;
    const IDX_MIX_CAND_BLK: usize = 8;
    const IDX_MIX_CAND_TOPK: usize = 64;
    const IDX_MIX_MAX_CAND_BLKS: usize = IDX_MIX_MAX_COMP / IDX_MIX_CAND_BLK;

    fn idx_mix_score_to_key(val: f32) -> u32 {
        if val.is_nan() {
            return 0;
        }
        let mut bits = val.to_bits();
        if bits == 0x8000_0000 {
            bits = 0;
        }
        if (bits & 0x8000_0000) == 0 {
            bits ^ 0x8000_0000
        } else {
            !bits
        }
    }

    fn idx_mix_key_bf16(slot: usize, key_pos: usize, dim: usize) -> u16 {
        let mix = (slot.wrapping_mul(1_319)
            ^ key_pos.wrapping_mul(2_654_435_761)
            ^ dim.wrapping_mul(40_503))
            % 17;
        let base = (sh(mix) - 8.0) * 0.25;
        let bump = if dim < 4 {
            let bucket = (key_pos * (17 + dim * 11 + slot * 7) + slot * 53 + dim * 29) % 32;
            sh(bucket) * 0.25
        } else {
            0.0
        };
        bf16::from_f32(base + bump).to_bits()
    }

    fn idx_mix_query_bf16(seed: usize, tok: usize, head: usize, dim: usize) -> u16 {
        let mix = (seed.wrapping_mul(997)
            ^ tok.wrapping_mul(313)
            ^ head.wrapping_mul(131)
            ^ dim.wrapping_mul(37))
            % 7;
        bf16::from_f32((sh(mix) - 3.0) * 0.5).to_bits()
    }

    fn idx_mix_weight_f32(seed: usize, tok: usize, head: usize) -> f32 {
        sh(1 + ((seed * 19 + tok * 7 + head * 5) % 4))
    }

    fn idx_mix_comp_len(pos: i32) -> usize {
        if pos < 0 {
            0
        } else {
            ((uz(pos) + 1) / IDX_MIX_RATIO).min(IDX_MIX_MAX_COMP)
        }
    }

    fn idx_mix_cpu_scores(
        tok_queries: &[u16],
        tok_weights: &[f32],
        k_cache: &[u16],
        slot: usize,
        clen: usize,
    ) -> Vec<f32> {
        let mut query_f32 = [0.0f32; IDX_MIX_HEADS * IDX_MIX_DIM];
        for (dst, &bits) in query_f32.iter_mut().zip(tok_queries) {
            *dst = bf16::from_bits(bits).to_f32();
        }
        let scale = 1.0f32 / 64.0f32;
        let slot_base = slot * IDX_MIX_MAX_COMP * IDX_MIX_DIM;
        let mut scores = vec![0.0f32; clen];
        for (key_idx, out_score) in scores.iter_mut().enumerate() {
            let k_base = slot_base + key_idx * IDX_MIX_DIM;
            let mut key_f32 = [0.0f32; IDX_MIX_DIM];
            for (dst, &bits) in key_f32
                .iter_mut()
                .zip(&k_cache[k_base..k_base + IDX_MIX_DIM])
            {
                *dst = bf16::from_bits(bits).to_f32();
            }
            let mut total = 0.0f32;
            for (q_head_row, &head_weight) in
                query_f32
                    .as_chunks::<IDX_MIX_DIM>()
                    .0
                    .iter()
                    .zip(tok_weights)
            {
                let mut dot = 0.0f32;
                for (&query_val, &key_val) in q_head_row.iter().zip(&key_f32) {
                    dot += query_val * key_val;
                }
                if dot > 0.0 {
                    total += dot * (head_weight * scale);
                }
            }
            *out_score = total;
        }
        scores
    }

    fn idx_mix_cpu_select_cands(scores: &[f32]) -> Vec<i32> {
        let clen = scores.len();
        let num_blocks = clen.div_ceil(IDX_MIX_CAND_BLK).min(IDX_MIX_MAX_CAND_BLKS);
        let last_blk = (clen - 1) / IDX_MIX_CAND_BLK;
        let mut pairs: Vec<(u32, usize)> = (0..num_blocks)
            .map(|blk| {
                let blk_score = if blk == last_blk {
                    f32::INFINITY
                } else {
                    let start = blk * IDX_MIX_CAND_BLK;
                    let end = (start + IDX_MIX_CAND_BLK).min(clen);
                    scores[start..end]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max)
                };
                (idx_mix_score_to_key(blk_score), blk)
            })
            .collect();
        pairs.sort_by(|lhs, rhs| rhs.0.cmp(&lhs.0).then_with(|| lhs.1.cmp(&rhs.1)));
        let mut selected: Vec<i32> = pairs[..IDX_MIX_CAND_TOPK]
            .iter()
            .map(|&(_, blk)| d32(blk))
            .collect();
        selected.sort_unstable();
        selected
    }

    fn idx_mix_cpu_topk_row(
        pos: i32,
        scores: &[f32],
        cand_blocks: Option<&[i32]>,
    ) -> Vec<i32> {
        let clen = scores.len();
        let mut row = vec![-1i32; IDX_MIX_WINDOW + IDX_MIX_TOPK];
        for (win_idx, cell) in row.iter_mut().take(IDX_MIX_WINDOW).enumerate() {
            let win_i32 = d32(win_idx);
            if win_i32 <= pos {
                *cell = (pos - win_i32) % d32(IDX_MIX_RING);
            }
        }
        if clen <= IDX_MIX_TOPK {
            for (comp_idx, cell) in row[IDX_MIX_WINDOW..IDX_MIX_WINDOW + clen]
                .iter_mut()
                .enumerate()
            {
                *cell = d32(IDX_MIX_RING + comp_idx);
            }
            return row;
        }
        let mut ranked: Vec<(u32, usize, usize)> = match cand_blocks {
            Some(cands) if clen > IDX_MIX_CAND_TOPK * IDX_MIX_CAND_BLK => {
                let mut entries = Vec::with_capacity(IDX_MIX_CAND_TOPK * IDX_MIX_CAND_BLK);
                for (blk_ord, &blk) in cands.iter().enumerate() {
                    for sub in 0..IDX_MIX_CAND_BLK {
                        let scan_idx = blk_ord * IDX_MIX_CAND_BLK + sub;
                        let (score, orig_t) = if blk >= 0 {
                            let cand_t = uz(blk) * IDX_MIX_CAND_BLK + sub;
                            if cand_t < clen {
                                (scores[cand_t], cand_t)
                            } else {
                                (f32::NEG_INFINITY, clen)
                            }
                        } else {
                            (f32::NEG_INFINITY, clen)
                        };
                        entries.push((idx_mix_score_to_key(score), scan_idx, orig_t));
                    }
                }
                entries
            }
            _ => (0..clen)
                .map(|orig_t| (idx_mix_score_to_key(scores[orig_t]), orig_t, orig_t))
                .collect(),
        };
        ranked.sort_by(|lhs, rhs| rhs.0.cmp(&lhs.0).then_with(|| lhs.1.cmp(&rhs.1)));
        let mut chosen: Vec<i32> = ranked[..IDX_MIX_TOPK]
            .iter()
            .map(|&(_, _, orig_t)| {
                if orig_t < clen {
                    d32(IDX_MIX_RING + orig_t)
                } else {
                    i32::MAX
                }
            })
            .collect();
        chosen.sort_unstable();
        for (slot_idx, val) in chosen.into_iter().enumerate() {
            row[IDX_MIX_WINDOW + slot_idx] = if val == i32::MAX { -1 } else { val };
        }
        row
    }

    fn idx_mix_build_batch_cases() -> Vec<(&'static str, Vec<(i32, i32)>)> {
        vec![
            ("n1_single", vec![(0, 8_000)]),
            ("n2_two_singletons", vec![(0, 2_048), (1, 8_000)]),
            (
                "n6_two_groups_plus_singleton",
                vec![(0, 2_048), (0, 2_050), (0, 2_052), (1, 8_000), (1, 8_002), (2, 600)],
            ),
            (
                "n12_nb2_dspark5_verify",
                vec![
                    (0, 2_048), (0, 2_050), (0, 2_052), (0, 2_054), (0, 2_056), (0, 2_058),
                    (1, 8_000), (1, 8_002), (1, 8_004), (1, 8_006), (1, 8_008), (1, 8_010),
                ],
            ),
            (
                "n16_full_tile_groups_singleton_inactive",
                vec![
                    (0, 8_000), (0, 8_002), (0, 8_004), (0, 8_006), (0, 8_008), (0, 8_010),
                    (1, 2_048), (1, 2_050), (1, 2_052), (1, 2_054), (1, 2_056),
                    (2, 600), (2, 602),
                    (3, 3_500),
                    (0, 40), (3, 10),
                ],
            ),
            (
                "n18_three_seqs_two_qtiles",
                vec![
                    (0, 8_000), (0, 8_002), (0, 8_004), (0, 8_006), (0, 8_008), (0, 8_010),
                    (1, 2_048), (1, 2_050), (1, 2_052), (1, 2_054), (1, 2_056), (1, 2_058),
                    (2, 600), (2, 602), (2, 604), (2, 606), (2, 608), (2, 610),
                ],
            ),
            (
                "n30_interleaved_mixed_lengths",
                vec![
                    // CTA 0 (16 tokens): interleaved 3 groups + 1 singleton + 1 inactive
                    (0, 8_000), (1, 2_048), (0, 8_002), (2, 600),
                    (1, 2_050), (3, 7_000), (0, 8_004), (2, 602),
                    (1, 2_052), (0, 8_006), (1, 2_054), (2, 604),
                    (0, 40), (1, 2_056), (0, 8_008), (1, 2_058),
                    // CTA 1 (14 tokens): interleaved incl. slot 0 with mixed lengths 8010 & 2049
                    (3, 7_002), (3, 7_004), (2, 606), (0, 8_010),
                    (3, 7_006), (1, 2_060), (3, 7_008), (2, 608),
                    (3, 7_010), (1, 2_062), (3, 7_012), (2, 20),
                    (0, 2_049), (2, 610),
                ],
            ),
        ]
    }

    struct IdxMixGpuCtx<'a> {
        stream: &'a CudaStream,
        dev_k_cache: &'a DeviceBuf<u16>,
        host_k_cache: &'a [u16],
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs cand_mode 0, 1, and 2 (full-stride and compact-stride) in lockstep against exact CPU references"
    )]
    fn verify_indexer_mixed_case(ctx: &IdxMixGpuCtx<'_>, label: &str, pairs: &[(i32, i32)]) {
        let n_tokens = pairs.len();
        let host_slots: Vec<i32> = pairs.iter().map(|&(slot, _)| slot).collect();
        let host_pos: Vec<i32> = pairs.iter().map(|&(_, pos)| pos).collect();

        let make_qw = |seed: usize| -> (Vec<u16>, Vec<f32>) {
            let mut query_arr = vec![0u16; n_tokens * IDX_MIX_HEADS * IDX_MIX_DIM];
            let mut weight_arr = vec![0.0f32; n_tokens * IDX_MIX_HEADS];
            for tok in 0..n_tokens {
                for head in 0..IDX_MIX_HEADS {
                    weight_arr[tok * IDX_MIX_HEADS + head] = idx_mix_weight_f32(seed, tok, head);
                    let row_base = (tok * IDX_MIX_HEADS + head) * IDX_MIX_DIM;
                    for dim in 0..IDX_MIX_DIM {
                        query_arr[row_base + dim] = idx_mix_query_bf16(seed, tok, head, dim);
                    }
                }
            }
            (query_arr, weight_arr)
        };

        let (src_queries, src_weights) = make_qw(1);
        let (cons_queries, cons_weights) = make_qw(2);

        let dev_src_queries = DeviceBuf::from_slice(&src_queries, ctx.stream).expect("upload src_q");
        let dev_src_weights = DeviceBuf::from_slice(&src_weights, ctx.stream).expect("upload src_w");
        let dev_cons_queries =
            DeviceBuf::from_slice(&cons_queries, ctx.stream).expect("upload cons_q");
        let dev_cons_weights =
            DeviceBuf::from_slice(&cons_weights, ctx.stream).expect("upload cons_w");
        let dev_pos = DeviceBuf::from_slice(&host_pos, ctx.stream).expect("upload pos");
        let dev_slots = DeviceBuf::from_slice(&host_slots, ctx.stream).expect("upload slots");

        let nan_scores_full = vec![f32::NAN; n_tokens * IDX_MIX_MAX_COMP];
        let mut dev_scores_full =
            DeviceBuf::from_slice(&nan_scores_full, ctx.stream).expect("alloc scores_full");
        let compact_stride = IDX_MIX_CAND_TOPK * IDX_MIX_CAND_BLK;
        let nan_scores_compact = vec![f32::NAN; n_tokens * compact_stride];
        let mut dev_scores_compact =
            DeviceBuf::from_slice(&nan_scores_compact, ctx.stream).expect("alloc scores_compact");
        let mut dev_blk_scores =
            DeviceBuf::<f32>::alloc(n_tokens * IDX_MIX_MAX_CAND_BLKS).expect("alloc blk_scores");
        let mut dev_cand_blocks =
            DeviceBuf::<i32>::alloc(n_tokens * IDX_MIX_CAND_TOPK).expect("alloc cand_blocks");
        let mut dev_topk =
            DeviceBuf::<i32>::alloc(n_tokens * (IDX_MIX_WINDOW + IDX_MIX_TOPK)).expect("alloc topk");

        // Precompute exact CPU FP32 scores for Layer 20 (modes 0 & 1) and Layer 24 (mode 2).
        let mut expected_src_scores: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
        let mut expected_cons_scores: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
        let mut expected_cands: Vec<Option<Vec<i32>>> = Vec::with_capacity(n_tokens);
        for tok in 0..n_tokens {
            let clen = idx_mix_comp_len(host_pos[tok]);
            let query_range =
                tok * IDX_MIX_HEADS * IDX_MIX_DIM..(tok + 1) * IDX_MIX_HEADS * IDX_MIX_DIM;
            let weight_range = tok * IDX_MIX_HEADS..(tok + 1) * IDX_MIX_HEADS;
            let src_sc = idx_mix_cpu_scores(
                &src_queries[query_range.clone()],
                &src_weights[weight_range.clone()],
                ctx.host_k_cache,
                uz(host_slots[tok]),
                clen,
            );
            let cons_sc = idx_mix_cpu_scores(
                &cons_queries[query_range],
                &cons_weights[weight_range],
                ctx.host_k_cache,
                uz(host_slots[tok]),
                clen,
            );
            let cands = if clen > compact_stride {
                Some(idx_mix_cpu_select_cands(&src_sc))
            } else {
                None
            };
            expected_src_scores.push(src_sc);
            expected_cons_scores.push(cons_sc);
            expected_cands.push(cands);
        }

        let row_elems = IDX_MIX_WINDOW + IDX_MIX_TOPK;

        // 1. cand_mode == 0 (full-context scoring + topk)
        dev_scores_full
            .copy_from_host(&nan_scores_full, ctx.stream)
            .expect("poison scores mode 0");
        check_cuda(
            // SAFETY: all device buffers are live for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                    dev_src_queries.as_ptr(),
                    dev_src_weights.as_ptr(),
                    ctx.dev_k_cache.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_full.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_COMP),
                    0,
                    0,
                    0,
                    0,
                    0,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mode0",
        )
        .expect("launch cand_mode=0");

        let mut got_scores = vec![0.0f32; n_tokens * IDX_MIX_MAX_COMP];
        let mut got_topk = vec![0i32; n_tokens * row_elems];
        dev_scores_full
            .copy_to_host(&mut got_scores, ctx.stream)
            .expect("d2h scores mode 0");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h topk mode 0");

        for tok in 0..n_tokens {
            let clen = expected_src_scores[tok].len();
            if clen > IDX_MIX_TOPK {
                let row = &got_scores[tok * IDX_MIX_MAX_COMP..tok * IDX_MIX_MAX_COMP + clen];
                for (key_idx, (&got_v, &exp_v)) in
                    row.iter().zip(&expected_src_scores[tok]).enumerate()
                {
                    assert_eq!(
                        got_v.to_bits(),
                        exp_v.to_bits(),
                        "{label} mode=0 tok={tok} key={key_idx} score mismatch: got={got_v} exp={exp_v}"
                    );
                }
            }
            let exp_topk = idx_mix_cpu_topk_row(host_pos[tok], &expected_src_scores[tok], None);
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mode=0 tok={tok} topk mismatch"
            );
        }

        // 2. cand_mode == 1 (Layer 20 full-context scoring + candidate block selection + topk)
        dev_scores_full
            .copy_from_host(&nan_scores_full, ctx.stream)
            .expect("poison scores mode 1");
        check_cuda(
            // SAFETY: all device buffers are live for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                    dev_src_queries.as_ptr(),
                    dev_src_weights.as_ptr(),
                    ctx.dev_k_cache.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_full.as_mut_ptr(),
                    dev_blk_scores.as_mut_ptr(),
                    dev_cand_blocks.as_mut_ptr(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_CAND_TOPK),
                    d32(IDX_MIX_CAND_BLK),
                    1,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mode1",
        )
        .expect("launch cand_mode=1");

        let mut got_cands = vec![0i32; n_tokens * IDX_MIX_CAND_TOPK];
        dev_scores_full
            .copy_to_host(&mut got_scores, ctx.stream)
            .expect("d2h scores mode 1");
        dev_cand_blocks
            .copy_to_host(&mut got_cands, ctx.stream)
            .expect("d2h cand_blocks mode 1");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h topk mode 1");

        for tok in 0..n_tokens {
            let clen = expected_src_scores[tok].len();
            if clen > IDX_MIX_TOPK {
                let row = &got_scores[tok * IDX_MIX_MAX_COMP..tok * IDX_MIX_MAX_COMP + clen];
                for (key_idx, (&got_v, &exp_v)) in
                    row.iter().zip(&expected_src_scores[tok]).enumerate()
                {
                    assert_eq!(
                        got_v.to_bits(),
                        exp_v.to_bits(),
                        "{label} mode=1 tok={tok} key={key_idx} score mismatch: got={got_v} exp={exp_v}"
                    );
                }
            }
            if let Some(ref exp_cands) = expected_cands[tok] {
                assert_eq!(
                    &got_cands[tok * IDX_MIX_CAND_TOPK..(tok + 1) * IDX_MIX_CAND_TOPK],
                    exp_cands.as_slice(),
                    "{label} mode=1 tok={tok} cand_blocks mismatch"
                );
            }
            let exp_topk = idx_mix_cpu_topk_row(host_pos[tok], &expected_src_scores[tok], None);
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mode=1 tok={tok} topk mismatch"
            );
        }

        // 3a. cand_mode == 2 with FULL score_stride == max_comp_len (DIRECT_KEY_SCORES=true for B>=2)
        dev_scores_full
            .copy_from_host(&nan_scores_full, ctx.stream)
            .expect("poison scores mode 2 full");
        check_cuda(
            // SAFETY: all device buffers are live for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                    dev_cons_queries.as_ptr(),
                    dev_cons_weights.as_ptr(),
                    ctx.dev_k_cache.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_full.as_mut_ptr(),
                    dev_blk_scores.as_mut_ptr(),
                    dev_cand_blocks.as_mut_ptr(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_CAND_TOPK),
                    d32(IDX_MIX_CAND_BLK),
                    2,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mode2_full",
        )
        .expect("launch cand_mode=2 full stride");

        dev_scores_full
            .copy_to_host(&mut got_scores, ctx.stream)
            .expect("d2h scores mode 2 full");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h topk mode 2 full");

        for tok in 0..n_tokens {
            let clen = expected_cons_scores[tok].len();
            let exp_topk = idx_mix_cpu_topk_row(
                host_pos[tok],
                &expected_cons_scores[tok],
                expected_cands[tok].as_deref(),
            );
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mode=2 (full stride) tok={tok} topk mismatch"
            );
            if clen > IDX_MIX_TOPK && n_tokens >= 2 {
                let row = &got_scores[tok * IDX_MIX_MAX_COMP..(tok + 1) * IDX_MIX_MAX_COMP];
                if let Some(ref cands) = expected_cands[tok] {
                    for &blk in cands {
                        for sub in 0..IDX_MIX_CAND_BLK {
                            let orig_t = uz(blk) * IDX_MIX_CAND_BLK + sub;
                            if orig_t < clen {
                                assert_eq!(
                                    row[orig_t].to_bits(),
                                    expected_cons_scores[tok][orig_t].to_bits(),
                                    "{label} mode=2 (full stride) tok={tok} cand orig_t={orig_t} score mismatch"
                                );
                            }
                        }
                    }
                } else {
                    for (key_idx, (&got_v, &exp_v)) in
                        row[..clen].iter().zip(&expected_cons_scores[tok]).enumerate()
                    {
                        assert_eq!(
                            got_v.to_bits(),
                            exp_v.to_bits(),
                            "{label} mode=2 (full stride) tok={tok} key={key_idx} score mismatch"
                        );
                    }
                }
            }
        }

        // 3b. cand_mode == 2 with COMPACT score_stride == cand_topk_blocks * 8 < max_comp_len
        //     (exercises DIRECT_KEY_SCORES=false + FULL_SCORE_STRIDE=false compacted path)
        dev_scores_compact
            .copy_from_host(&nan_scores_compact, ctx.stream)
            .expect("poison scores mode 2 compact");
        check_cuda(
            // SAFETY: all device buffers are live for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                    dev_cons_queries.as_ptr(),
                    dev_cons_weights.as_ptr(),
                    ctx.dev_k_cache.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_compact.as_mut_ptr(),
                    dev_blk_scores.as_mut_ptr(),
                    dev_cand_blocks.as_mut_ptr(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(compact_stride),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_CAND_TOPK),
                    d32(IDX_MIX_CAND_BLK),
                    2,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mode2_compact",
        )
        .expect("launch cand_mode=2 compact stride");

        let mut got_compact = vec![0.0f32; n_tokens * compact_stride];
        dev_scores_compact
            .copy_to_host(&mut got_compact, ctx.stream)
            .expect("d2h scores mode 2 compact");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h topk mode 2 compact");

        for tok in 0..n_tokens {
            let clen = expected_cons_scores[tok].len();
            let exp_topk = idx_mix_cpu_topk_row(
                host_pos[tok],
                &expected_cons_scores[tok],
                expected_cands[tok].as_deref(),
            );
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mode=2 (compact stride) tok={tok} topk mismatch"
            );
            if clen > IDX_MIX_TOPK {
                let row = &got_compact[tok * compact_stride..(tok + 1) * compact_stride];
                if let Some(ref cands) = expected_cands[tok] {
                    for (blk_ord, &blk) in cands.iter().enumerate() {
                        for sub in 0..IDX_MIX_CAND_BLK {
                            let comp_idx = blk_ord * IDX_MIX_CAND_BLK + sub;
                            let orig_t = uz(blk) * IDX_MIX_CAND_BLK + sub;
                            let exp_v = if orig_t < clen {
                                expected_cons_scores[tok][orig_t]
                            } else {
                                f32::NEG_INFINITY
                            };
                            assert_eq!(
                                row[comp_idx].to_bits(),
                                exp_v.to_bits(),
                                "{label} mode=2 (compact stride) tok={tok} comp_idx={comp_idx} score mismatch"
                            );
                        }
                    }
                } else {
                    for (key_idx, (&got_v, &exp_v)) in
                        row[..clen].iter().zip(&expected_cons_scores[tok]).enumerate()
                    {
                        assert_eq!(
                            got_v.to_bits(),
                            exp_v.to_bits(),
                            "{label} mode=2 (compact stride) tok={tok} key={key_idx} score mismatch"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_indexer_qtiled_mixed_slots_parity() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        let total_k_elems = IDX_MIX_SLOTS * IDX_MIX_MAX_COMP * IDX_MIX_DIM;
        let mut host_k_cache = vec![0u16; total_k_elems];
        for slot in 0..IDX_MIX_SLOTS {
            for key_pos in 0..IDX_MIX_MAX_COMP {
                let base = (slot * IDX_MIX_MAX_COMP + key_pos) * IDX_MIX_DIM;
                for dim in 0..IDX_MIX_DIM {
                    host_k_cache[base + dim] = idx_mix_key_bf16(slot, key_pos, dim);
                }
            }
        }
        let dev_k_cache =
            DeviceBuf::from_slice(&host_k_cache, &stream).expect("upload index_k_cache");
        stream.sync().expect("sync k_cache upload");

        let ctx = IdxMixGpuCtx {
            stream: &stream,
            dev_k_cache: &dev_k_cache,
            host_k_cache: &host_k_cache,
        };
        for (label, pairs) in idx_mix_build_batch_cases() {
            verify_indexer_mixed_case(&ctx, label, &pairs);
        }
    }

    const VIS_SDPA_HD: usize = 64;

    #[derive(Clone, Copy, Debug)]
    enum VisionInputRegime {
        Standard,
        PeakyOutliers,
    }

    struct VisionSdpaRef<'a> {
        queries: &'a [u16],
        keys: &'a [u16],
        values: &'a [u16],
        seq_len: usize,
        scale: f32,
    }

    fn vis_rng_u32(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(*state >> 32).expect("shifted high 32 bits fit u32")
    }

    fn vis_rng_gauss(state: &mut u64) -> f32 {
        let inv = 1.0f32 / 16_777_216.0f32;
        let mut sum = 0.0f32;
        for _ in 0..4 {
            sum += u32_sh(vis_rng_u32(state) >> 8) * inv;
        }
        (sum - 2.0) * 1.732_050_8
    }

    fn build_vision_sdpa_qkv(
        seq_len: usize,
        n_heads: usize,
        regime: VisionInputRegime,
        seed: u64,
    ) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let total = n_heads * seq_len * VIS_SDPA_HD;
        let mut query_buf = vec![0u16; total];
        let mut key_buf = vec![0u16; total];
        let mut val_buf = vec![0u16; total];
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;

        for head in 0..n_heads {
            let head_base = head * seq_len * VIS_SDPA_HD;
            let peak_keys = [
                (head * 13) % seq_len,
                (head * 7 + seq_len / 2) % seq_len,
                seq_len - 1,
            ];

            for tok in 0..seq_len {
                let row_base = head_base + tok * VIS_SDPA_HD;
                let is_peak_key = peak_keys.contains(&tok);
                for dim in 0..VIS_SDPA_HD {
                    let sign_alt = if (dim & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let (query_elem, key_elem, value_elem) = match regime {
                        VisionInputRegime::Standard => (
                            vis_rng_gauss(&mut rng) * 0.85,
                            vis_rng_gauss(&mut rng) * 0.85,
                            vis_rng_gauss(&mut rng) * 0.75,
                        ),
                        VisionInputRegime::PeakyOutliers => {
                            let mut query_acc = vis_rng_gauss(&mut rng) * 0.9;
                            let mut key_acc = vis_rng_gauss(&mut rng) * 0.9;
                            let mut val_acc = vis_rng_gauss(&mut rng) * 0.65;
                            if is_peak_key {
                                key_acc += sign_alt * 3.5;
                                val_acc *= 1.5;
                            }
                            if tok % 5 == 0 {
                                // Razor-sharp positive outlier attention row
                                query_acc += sign_alt * 3.0;
                            } else if tok % 5 == 2 {
                                // Deeply negative score regime testing online max stability
                                query_acc -= sign_alt * 2.5;
                                key_acc -= 1.2;
                            }
                            (query_acc, key_acc, val_acc)
                        }
                    };
                    query_buf[row_base + dim] = bf16::from_f32(query_elem).to_bits();
                    key_buf[row_base + dim] = bf16::from_f32(key_elem).to_bits();
                    val_buf[row_base + dim] = bf16::from_f32(value_elem).to_bits();
                }
            }
        }
        (query_buf, key_buf, val_buf)
    }

    fn vision_sdpa_cpu_ref_row(
        sdpa_ref: &VisionSdpaRef<'_>,
        head: usize,
        q_row: usize,
    ) -> [f32; VIS_SDPA_HD] {
        let head_base = head * sdpa_ref.seq_len * VIS_SDPA_HD;
        let query_off = head_base + q_row * VIS_SDPA_HD;
        let mut query_f32 = [0.0f32; VIS_SDPA_HD];
        for (dst, &bits) in query_f32
            .iter_mut()
            .zip(&sdpa_ref.queries[query_off..query_off + VIS_SDPA_HD])
        {
            *dst = bf16::from_bits(bits).to_f32();
        }
        let mut scores = vec![0.0f32; sdpa_ref.seq_len];
        let mut max_score = f32::NEG_INFINITY;
        for (key_idx, score_slot) in scores.iter_mut().enumerate() {
            let key_off = head_base + key_idx * VIS_SDPA_HD;
            let mut dot = 0.0f32;
            for (&query_val, &key_bits) in query_f32
                .iter()
                .zip(&sdpa_ref.keys[key_off..key_off + VIS_SDPA_HD])
            {
                dot += query_val * bf16::from_bits(key_bits).to_f32();
            }
            let scaled = dot * sdpa_ref.scale;
            *score_slot = scaled;
            if scaled > max_score {
                max_score = scaled;
            }
        }
        let mut denom = 0.0f64;
        let mut acc = [0.0f64; VIS_SDPA_HD];
        for (key_idx, &scaled) in scores.iter().enumerate() {
            let weight = f64::from((scaled - max_score).exp());
            denom += weight;
            let val_off = head_base + key_idx * VIS_SDPA_HD;
            for (dst, &val_bits) in acc
                .iter_mut()
                .zip(&sdpa_ref.values[val_off..val_off + VIS_SDPA_HD])
            {
                *dst += weight * f64::from(bf16::from_bits(val_bits).to_f32());
            }
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let mut result = [0.0f32; VIS_SDPA_HD];
        for (dst, &sum_val) in result.iter_mut().zip(&acc) {
            *dst = nar32(sum_val * inv_denom);
        }
        result
    }

    fn verify_vision_sdpa_case(
        stream: &CudaStream,
        seq_len: usize,
        n_heads: usize,
        regime: VisionInputRegime,
        rows_to_check: &[usize],
        seed: u64,
    ) {
        let scale = 0.125f32; // 1 / sqrt(64)
        let (host_queries, host_keys, host_values) =
            build_vision_sdpa_qkv(seq_len, n_heads, regime, seed);
        let dev_queries = DeviceBuf::from_slice(&host_queries, stream).expect("upload vision Q");
        let dev_keys = DeviceBuf::from_slice(&host_keys, stream).expect("upload vision K");
        let dev_values = DeviceBuf::from_slice(&host_values, stream).expect("upload vision V");
        let mut dev_out =
            DeviceBuf::<u16>::alloc(seq_len * n_heads * VIS_SDPA_HD).expect("alloc vision Out");

        check_cuda(
            // SAFETY: all buffers match `[n_heads, seq_len, 64]` / `[seq_len, n_heads * 64]` and stay live until D2H sync.
            unsafe {
                ffi::ds_vision_sdpa_bidirectional_bf16(
                    dev_queries.as_ptr(),
                    dev_keys.as_ptr(),
                    dev_values.as_ptr(),
                    dev_out.as_mut_ptr(),
                    d32(seq_len),
                    d32(n_heads),
                    scale,
                    stream.raw(),
                )
            },
            "ds_vision_sdpa_bidirectional_bf16",
        )
        .expect("launch vision TC SDPA");

        let mut host_out = vec![0u16; seq_len * n_heads * VIS_SDPA_HD];
        dev_out
            .copy_to_host(&mut host_out, stream)
            .expect("d2h vision SDPA output");

        // Verify 0 NaN / Inf across the entire output tensor.
        let mut non_finite = 0usize;
        for &bits in &host_out {
            if !bf16::from_bits(bits).to_f32().is_finite() {
                non_finite += 1;
            }
        }
        assert_eq!(
            non_finite, 0,
            "vision SDPA produced {non_finite} non-finite values (N={seq_len}, H={n_heads}, regime={regime:?})"
        );

        let sdpa_ref = VisionSdpaRef {
            queries: &host_queries,
            keys: &host_keys,
            values: &host_values,
            seq_len,
            scale,
        };
        let mut min_row_cos = f64::INFINITY;
        let mut max_abs_err = 0.0f32;
        for &q_row in rows_to_check {
            for head in 0..n_heads {
                let ref_row = vision_sdpa_cpu_ref_row(&sdpa_ref, head, q_row);
                let out_base = q_row * n_heads * VIS_SDPA_HD + head * VIS_SDPA_HD;
                let mut dot_prod = 0.0f64;
                let mut got_sq_norm = 0.0f64;
                let mut ref_sq_norm = 0.0f64;
                for (dim, &exp_v) in ref_row.iter().enumerate() {
                    let got_v = bf16::from_bits(host_out[out_base + dim]).to_f32();
                    let err = (got_v - exp_v).abs();
                    if err > max_abs_err {
                        max_abs_err = err;
                    }
                    let got_f64 = f64::from(got_v);
                    let ref_f64 = f64::from(exp_v);
                    dot_prod += got_f64 * ref_f64;
                    got_sq_norm += got_f64 * got_f64;
                    ref_sq_norm += ref_f64 * ref_f64;
                }
                let cos = if got_sq_norm > 0.0 && ref_sq_norm > 0.0 {
                    dot_prod / (got_sq_norm.sqrt() * ref_sq_norm.sqrt())
                } else {
                    1.0
                };
                if cos < min_row_cos {
                    min_row_cos = cos;
                }
            }
        }
        assert!(
            min_row_cos >= 0.999,
            "vision SDPA cosine similarity too low (N={seq_len}, H={n_heads}, regime={regime:?}): min_row_cos={min_row_cos:.6}, max_abs_err={max_abs_err:.5}"
        );
        assert!(
            max_abs_err <= 0.05,
            "vision SDPA max_abs_err exceeded tolerance (N={seq_len}, H={n_heads}, regime={regime:?}): max_abs_err={max_abs_err:.5}, min_row_cos={min_row_cos:.6}"
        );
    }

    #[test]
    fn test_vision_sdpa_tc_parity_and_zero_spills() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // 1. Assert ZERO register spills (`localSizeBytes == 0`) via `cudaFuncGetAttributes`.
        let mut local_bytes = usize::MAX;
        let mut num_regs = 0i32;
        check_cuda(
            // SAFETY: both out-pointers are stack locals written by `cudaFuncGetAttributes`.
            unsafe { ffi::ds_vision_sdpa_tc_local_bytes(&raw mut local_bytes, &raw mut num_regs) },
            "ds_vision_sdpa_tc_local_bytes",
        )
        .expect("query vision SDPA TC kernel attributes");
        assert_eq!(
            local_bytes, 0,
            "vision_sdpa_bidirectional_tc_bf16_kernel must have ZERO register spills (got local_bytes={local_bytes}, num_regs={num_regs})"
        );
        assert!(
            num_regs > 0 && num_regs <= 128,
            "vision_sdpa_bidirectional_tc_bf16_kernel num_regs={num_regs} must fit 128-reg launch bound"
        );

        // 2. Full-matrix parity across every tile boundary N in Standard and PeakyOutliers regimes.
        let full_shapes: &[(usize, usize)] = &[
            (1, 4),
            (7, 4),
            (15, 4),
            (16, 4),
            (17, 4),
            (31, 4),
            (32, 4),
            (33, 4),
            (63, 4),
            (64, 4),
            (65, 16),
            (127, 4),
            (513, 2),
            (896, 2),
            (1_024, 2),
        ];
        for (case_idx, &(seq_len, n_heads)) in full_shapes.iter().enumerate() {
            let all_rows: Vec<usize> = (0..seq_len).collect();
            let base_seed = u64::try_from(case_idx + 1).expect("case index fits u64") * 1_009;
            verify_vision_sdpa_case(
                &stream,
                seq_len,
                n_heads,
                VisionInputRegime::Standard,
                &all_rows,
                base_seed,
            );
            verify_vision_sdpa_case(
                &stream,
                seq_len,
                n_heads,
                VisionInputRegime::PeakyOutliers,
                &all_rows,
                base_seed + 17,
            );
        }

        // 3. Full ViT resolution N = 9216, H = 16 smoke + targeted row parity spot-check.
        let spot_rows = [0usize, 1, 15, 16, 63, 64, 895, 4_095, 9_215];
        verify_vision_sdpa_case(
            &stream,
            9_216,
            16,
            VisionInputRegime::Standard,
            &spot_rows,
            92_161,
        );
        verify_vision_sdpa_case(
            &stream,
            9_216,
            16,
            VisionInputRegime::PeakyOutliers,
            &spot_rows,
            92_162,
        );
    }

    // =========================================================================
    // Phase 2: Official Native FP4 KV Cache (NVFP4 compress_kv + MXFP4 index_k/q)
    // =========================================================================

    const REF_FP4_E2M1_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn ref_fp4_e2m1_nibble(val: f32) -> u8 {
        let neg = val.is_sign_negative();
        let mag = val.abs().min(6.0);
        let code: u8 = if mag <= 0.25 {
            0
        } else if mag < 0.75 {
            1
        } else if mag <= 1.25 {
            2
        } else if mag < 1.75 {
            3
        } else if mag <= 2.5 {
            4
        } else if mag < 3.5 {
            5
        } else if mag <= 5.0 {
            6
        } else {
            7
        };
        if neg { code | 8 } else { code }
    }

    fn ref_fp4_pack_pair(even_v: f32, odd_v: f32) -> u8 {
        let lo = ref_fp4_e2m1_nibble(even_v);
        let hi = ref_fp4_e2m1_nibble(odd_v);
        lo | (hi << 4)
    }

    fn ref_fp4_unpack_pair(byte: u8) -> (f32, f32) {
        (
            REF_FP4_E2M1_LUT[usize::from(byte & 0x0F)],
            REF_FP4_E2M1_LUT[usize::from((byte >> 4) & 0x0F)],
        )
    }

    fn ref_fp8_e4m3fn_decode(byte: u8) -> f32 {
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (byte >> 3) & 0x0F;
        let mant = byte & 0x07;
        if exp == 15 && mant == 7 {
            return f32::NAN;
        }
        let mag = if exp == 0 {
            f32::from(mant) * (1.0f32 / 512.0f32)
        } else {
            (1.0f32 + f32::from(mant) * 0.125f32) * 2.0f32.powi(i32::from(exp) - 7)
        };
        sign * mag
    }

    fn ref_f32_to_fp8_e4m3fn_pos(raw: f32) -> (u8, f32) {
        let clamped = raw.clamp(0.0, 448.0);
        let mut best_code = 0u8;
        let mut best_val = 0.0f32;
        let mut best_err = f32::INFINITY;
        for code in 0u8..=0x7Eu8 {
            let cand = ref_fp8_e4m3fn_decode(code);
            let err = (clamped - cand).abs();
            let ord = err.total_cmp(&best_err);
            if ord.is_lt() || (ord.is_eq() && (code & 1) == 0) {
                best_err = err;
                best_code = code;
                best_val = cand;
            }
        }
        (best_code, best_val)
    }

    fn ref_ue8m0_to_f32(byte: u8) -> f32 {
        if byte == 0xFF {
            0.0
        } else if byte == 0 {
            f32::from_bits(1u32 << 23) * 0.5
        } else {
            f32::from_bits(u32::from(byte) << 23)
        }
    }

    fn ref_fast_round_scale_ue8m0(amax: f32) -> (u8, f32) {
        let floor_val = 6.0f64 * 2.0f64.powi(-126);
        let clamped = f64::from(amax).max(floor_val);
        let exp_u = (clamped / 6.0f64).log2().ceil();
        let ue8m0_i = if exp_u.is_finite() {
            let target = (exp_u + 127.0f64).clamp(1.0f64, 253.0f64);
            (1u8..=253u8).find(|&b| f64::from(b) >= target).unwrap_or(253u8)
        } else {
            253u8
        };
        let inv_s = f32::from_bits((254u32 - u32::from(ue8m0_i)) << 23);
        (ue8m0_i, inv_s)
    }

    /// Official `kernel.py:165-166` block-32 MXFP4 (`E2M1` + `UE8M0`) quantizer over BF16 row.
    fn ref_quant_mxfp4_bf16_row(row_bf16: &[u16]) -> (Vec<u8>, Vec<u8>) {
        let (blocks, rem) = row_bf16.as_chunks::<32>();
        assert!(rem.is_empty(), "MXFP4 row length must be a multiple of 32");
        let mut fp4 = Vec::with_capacity(row_bf16.len() / 2);
        let mut scales = Vec::with_capacity(blocks.len());
        for blk in blocks {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for (dst, &bits) in vals.iter_mut().zip(blk) {
                let v = bf16::from_bits(bits).to_f32();
                *dst = v;
                amax = amax.max(v.abs());
            }
            let (ue8m0, inv_s) = ref_fast_round_scale_ue8m0(amax);
            scales.push(ue8m0);
            for &[x0, x1] in vals.as_chunks::<2>().0 {
                fp4.push(ref_fp4_pack_pair(
                    (x0 * inv_s).clamp(-6.0, 6.0),
                    (x1 * inv_s).clamp(-6.0, 6.0),
                ));
            }
        }
        (fp4, scales)
    }

    /// Official `kernel.py:162-163` block-16 NVFP4 (`E2M1` + `E4M3FN`) quantizer over BF16 row.
    fn ref_quant_nvfp4_bf16_row(row_bf16: &[u16]) -> (Vec<u8>, Vec<u8>) {
        let (blocks, rem) = row_bf16.as_chunks::<16>();
        assert!(rem.is_empty(), "NVFP4 row length must be a multiple of 16");
        let mut fp4 = Vec::with_capacity(row_bf16.len() / 2);
        let mut scales = Vec::with_capacity(blocks.len());
        let floor_val = 6.0f32 * (1.0f32 / 512.0f32);
        for blk in blocks {
            let mut vals = [0.0f32; 16];
            let mut amax = 0.0f32;
            for (dst, &bits) in vals.iter_mut().zip(blk) {
                let v = bf16::from_bits(bits).to_f32();
                *dst = v;
                amax = amax.max(v.abs());
            }
            let raw_s = (amax.max(floor_val) / 6.0f32).min(448.0f32);
            let (sf_bits, s_actual) = ref_f32_to_fp8_e4m3fn_pos(raw_s);
            scales.push(sf_bits);
            for &[x0, x1] in vals.as_chunks::<2>().0 {
                fp4.push(ref_fp4_pack_pair(
                    (x0 / s_actual).clamp(-6.0, 6.0),
                    (x1 / s_actual).clamp(-6.0, 6.0),
                ));
            }
        }
        (fp4, scales)
    }

    fn ref_dequant_mxfp4_row(fp4: &[u8], scales: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(fp4.len() * 2);
        for (blk_bytes, &sf_b) in fp4.as_chunks::<16>().0.iter().zip(scales) {
            let s = ref_ue8m0_to_f32(sf_b);
            for &packed in blk_bytes {
                let (v0, v1) = ref_fp4_unpack_pair(packed);
                out.push(v0 * s);
                out.push(v1 * s);
            }
        }
        out
    }

    fn ref_dequant_nvfp4_row_bf16(fp4: &[u8], scales: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(fp4.len() * 2);
        for (blk_bytes, &sf_b) in fp4.as_chunks::<8>().0.iter().zip(scales) {
            let s = ref_fp8_e4m3fn_decode(sf_b);
            for &packed in blk_bytes {
                let (v0, v1) = ref_fp4_unpack_pair(packed);
                out.push(bf16::from_f32(v0 * s).to_f32());
                out.push(bf16::from_f32(v1 * s).to_f32());
            }
        }
        out
    }

    fn ref_mla_swizzle_sf_idx(row: usize, col_blk: usize, padded_cols: usize) -> usize {
        let rb = row >> 7;
        let r_in = row & 127;
        let cb = col_blk >> 2;
        let c_in = col_blk & 3;
        let r32 = r_in & 31;
        let r4 = r_in >> 5;
        let tile_idx = rb * (padded_cols >> 2) + cb;
        tile_idx * 512 + r32 * 16 + r4 * 4 + c_in
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests ds_zero_u8_strided and bit-exact official kernel.py parity for MXFP4 index_k and NVFP4 compress_kv across all edge regimes"
    )]
    fn test_kv_fp4_quant_matches_official_kernel_py() {
        const HEAD_DIM: usize = 512;
        const IDX_DIM: usize = 128;
        const ROPE_DIM: usize = 64;
        const MAX_BATCH: usize = 3;
        const MAX_COMP_LEN: usize = 8;
        const MAX_POS: usize = 64;
        const EPS: f32 = 1e-6;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // 1. Verify `ds_zero_u8_strided` on both aligned and unaligned/odd strides & fill lengths.
        for &(n_rows, stride, fill, offset) in &[
            (4usize, 256usize, 128usize, 0usize),
            (5usize, 37usize, 29usize, 3usize),
            (3usize, 19usize, 7usize, 1usize),
            (2usize, 8192usize, 5003usize, 5usize),
        ] {
            let total = offset + n_rows * stride + 16;
            let host_init = vec![0xA5u8; total];
            let mut dev_buf = DeviceBuf::from_slice(&host_init, &stream).expect("upload zero_u8");
            // SAFETY: `offset <= total` stays inside the live allocation of `dev_buf`.
            let row_base_ptr = unsafe { dev_buf.as_mut_ptr().add(offset) };
            check_cuda(
                // SAFETY: `offset + n_rows * stride <= total` so every written byte stays inside `dev_buf`.
                unsafe {
                    ffi::ds_zero_u8_strided(
                        row_base_ptr,
                        stride,
                        fill,
                        d32(n_rows),
                        stream.raw(),
                    )
                },
                "ds_zero_u8_strided",
            )
            .expect("launch ds_zero_u8_strided");
            let mut got = vec![0u8; total];
            dev_buf.copy_to_host(&mut got, &stream).expect("d2h zero_u8");
            for (idx, &val) in got.iter().enumerate() {
                let expected = if idx >= offset && idx < offset + n_rows * stride {
                    let in_row = (idx - offset) % stride;
                    if in_row < fill { 0u8 } else { 0xA5u8 }
                } else {
                    0xA5u8
                };
                assert_eq!(
                    val, expected,
                    "ds_zero_u8_strided mismatch at idx={idx} (n_rows={n_rows}, stride={stride}, fill={fill}, off={offset})"
                );
            }
        }

        // 2. Verify `ds_indexer_append_k_and_rope_latent_fp4` bit-exact against official `kernel.py`
        //    for both `compress_ratio == 1` and `compress_ratio == 2`, across normal Gaussian,
        //    outliers (>100), all-zero blocks, subnormal (<2^-9) blocks, negatives, skipped odd/even
        //    positions, and out-of-bounds `comp_slot >= max_comp_len`.

        let cos_sin = precompute_yarn_cos_sin(ROPE_DIM, MAX_POS, 0, 10_000.0, 1.0, 32.0, 1.0);
        let dev_cos_sin = DeviceBuf::from_slice(&cos_sin, &stream).expect("upload cos_sin");

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let idx_norm_w: Vec<u16> = (0..IDX_DIM)
            .map(|i| bf16::from_f32(0.75 + 0.5 * sh(i % 7) / 6.0).to_bits())
            .collect();
        let dev_norm_w = DeviceBuf::from_slice(&idx_norm_w, &stream).expect("upload idx_norm_w");

        for &compress_ratio in &[1usize, 2usize] {
            // 7 diverse tokens covering every regime + skipped + OOB
            let pos_ids: Vec<i32> = if compress_ratio == 2 {
                vec![1, 3, 5, 7, 9, 4, 17] // tok 5 (pos=4) skipped; tok 6 (comp_slot=8>=8) OOB
            } else {
                vec![0, 1, 2, 3, 4, 5, 8] // tok 6 (comp_slot=8>=8) OOB
            };
            let seq_slots: Vec<i32> = vec![0, 1, 2, 0, 1, 2, 0];
            let n_tokens = pos_ids.len();

            let mut idx_k_raw = vec![0.0f32; n_tokens * IDX_DIM];
            let mut comp_latent = vec![0u16; n_tokens * HEAD_DIM];

            for tok in 0..n_tokens {
                let k_off = tok * IDX_DIM;
                let c_off = tok * HEAD_DIM;
                for dim in 0..IDX_DIM {
                    let val = match tok {
                        0 => vis_rng_gauss(&mut rng) * 1.5, // normal Gaussian
                        1 => {
                            // Large outliers (>100) mixed with regular values
                            if dim % 19 == 0 {
                                185.0 * if (dim & 1) == 0 { 1.0 } else { -1.0 }
                            } else {
                                vis_rng_gauss(&mut rng) * 3.0
                            }
                        }
                        2 => 0.0, // all-zero -> floor scale ue8m0 == 1
                        3 => {
                            // Tiny subnormal-scale values (< 2^-9)
                            vis_rng_gauss(&mut rng) * 1e-4
                        }
                        4 => {
                            // Negative values + mixed zero block (blk 1 zero, blk 2 huge neg)
                            if (32..64).contains(&dim) {
                                0.0
                            } else if (64..96).contains(&dim) {
                                -12.0 - sh(dim - 64) * 3.5
                            } else {
                                -vis_rng_gauss(&mut rng).abs() * 2.25
                            }
                        }
                        _ => vis_rng_gauss(&mut rng) * 2.0,
                    };
                    idx_k_raw[k_off + dim] = val;
                }
                for dim in 0..HEAD_DIM {
                    let val = match tok {
                        0 => vis_rng_gauss(&mut rng) * 1.75,
                        1 => {
                            if dim % 23 == 0 {
                                240.0 * if (dim & 1) == 0 { 1.0 } else { -1.0 }
                            } else {
                                vis_rng_gauss(&mut rng) * 4.5
                            }
                        }
                        2 => 0.0, // all-zero -> NVFP4 floor sf == 0x01 (2^-9)
                        3 => {
                            // Tiny values well below NVFP4 floor 6 * 2^-9 = 0.01171875
                            vis_rng_gauss(&mut rng) * 5e-4
                        }
                        4 => {
                            // Mixed blocks: zero block, exact E2M1 boundary values, negative outliers
                            let blk = dim / 16;
                            if blk == 1 {
                                0.0
                            } else if blk == 2 {
                                let pts = [
                                    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.25, 0.75,
                                    1.25, 1.75, 2.5, 3.5, 5.0, 6.0,
                                ];
                                pts[dim % 16]
                            } else if blk == 3 {
                                -128.0 - sh(dim % 16) * 5.0
                            } else {
                                -vis_rng_gauss(&mut rng).abs() * 3.0
                            }
                        }
                        _ => vis_rng_gauss(&mut rng) * 1.25,
                    };
                    comp_latent[c_off + dim] = bf16::from_f32(val).to_bits();
                }
            }

            let dev_k_raw = DeviceBuf::from_slice(&idx_k_raw, &stream).expect("upload idx_k_raw");
            let dev_comp_lat =
                DeviceBuf::from_slice(&comp_latent, &stream).expect("upload comp_latent");
            let dev_pos = DeviceBuf::from_slice(&pos_ids, &stream).expect("upload pos_ids");
            let dev_slots = DeviceBuf::from_slice(&seq_slots, &stream).expect("upload seq_slots");

            // Reference BF16 writer produces the exact post-RMSNorm/post-RoPE BF16 latents.
            let bf16_sentinel = 0x5A5Au16;
            let idx_init = vec![bf16_sentinel; MAX_BATCH * MAX_COMP_LEN * IDX_DIM];
            let comp_init = vec![bf16_sentinel; MAX_BATCH * MAX_COMP_LEN * HEAD_DIM];
            let mut dev_idx_bf16 =
                DeviceBuf::from_slice(&idx_init, &stream).expect("alloc idx_bf16");
            let mut dev_comp_bf16 =
                DeviceBuf::from_slice(&comp_init, &stream).expect("alloc comp_bf16");
            check_cuda(
                // SAFETY: all buffers match `n_tokens`, `MAX_BATCH`, `MAX_COMP_LEN` shapes.
                unsafe {
                    ffi::ds_indexer_append_k_and_rope_latent_bf16(
                        dev_k_raw.as_ptr(),
                        dev_norm_w.as_ptr(),
                        dev_comp_lat.as_ptr(),
                        dev_cos_sin.as_ptr(),
                        dev_pos.as_ptr(),
                        dev_slots.as_ptr(),
                        dev_idx_bf16.as_mut_ptr(),
                        dev_comp_bf16.as_mut_ptr(),
                        d32(MAX_COMP_LEN),
                        d32(n_tokens),
                        d32(compress_ratio),
                        d32(HEAD_DIM),
                        d32(IDX_DIM),
                        d32(ROPE_DIM),
                        EPS,
                        stream.raw(),
                    )
                },
                "ds_indexer_append_k_and_rope_latent_bf16",
            )
            .expect("launch bf16 writer");

            // FP4 writer initialized with sentinel `0xA5` so untouched slots are proven unmodified.
            let fp4_sentinel = 0xA5u8;
            let mut dev_idx_fp4 = DeviceBuf::from_slice(
                &[fp4_sentinel; MAX_BATCH * MAX_COMP_LEN * (IDX_DIM / 2)],
                &stream,
            )
            .expect("alloc idx_fp4");
            let mut dev_idx_sf = DeviceBuf::from_slice(
                &[fp4_sentinel; MAX_BATCH * MAX_COMP_LEN * (IDX_DIM / 32)],
                &stream,
            )
            .expect("alloc idx_sf");
            let mut dev_comp_fp4 = DeviceBuf::from_slice(
                &[fp4_sentinel; MAX_BATCH * MAX_COMP_LEN * (HEAD_DIM / 2)],
                &stream,
            )
            .expect("alloc comp_fp4");
            let mut dev_comp_sf = DeviceBuf::from_slice(
                &[fp4_sentinel; MAX_BATCH * MAX_COMP_LEN * (HEAD_DIM / 16)],
                &stream,
            )
            .expect("alloc comp_sf");

            check_cuda(
                // SAFETY: all buffers match `n_tokens`, `MAX_BATCH`, `MAX_COMP_LEN` shapes.
                unsafe {
                    ffi::ds_indexer_append_k_and_rope_latent_fp4(
                        dev_k_raw.as_ptr(),
                        dev_norm_w.as_ptr(),
                        dev_comp_lat.as_ptr(),
                        dev_cos_sin.as_ptr(),
                        dev_pos.as_ptr(),
                        dev_slots.as_ptr(),
                        dev_idx_fp4.as_mut_ptr(),
                        dev_idx_sf.as_mut_ptr(),
                        dev_comp_fp4.as_mut_ptr(),
                        dev_comp_sf.as_mut_ptr(),
                        d32(n_tokens),
                        d32(MAX_COMP_LEN),
                        d32(compress_ratio),
                        d32(HEAD_DIM),
                        d32(IDX_DIM),
                        d32(ROPE_DIM),
                        EPS,
                        stream.raw(),
                    )
                },
                "ds_indexer_append_k_and_rope_latent_fp4",
            )
            .expect("launch fp4 writer");

            let mut host_idx_bf16 = vec![0u16; MAX_BATCH * MAX_COMP_LEN * IDX_DIM];
            let mut host_comp_bf16 = vec![0u16; MAX_BATCH * MAX_COMP_LEN * HEAD_DIM];
            let mut host_idx_fp4 = vec![0u8; MAX_BATCH * MAX_COMP_LEN * (IDX_DIM / 2)];
            let mut host_idx_sf = vec![0u8; MAX_BATCH * MAX_COMP_LEN * (IDX_DIM / 32)];
            let mut host_comp_fp4 = vec![0u8; MAX_BATCH * MAX_COMP_LEN * (HEAD_DIM / 2)];
            let mut host_comp_sf = vec![0u8; MAX_BATCH * MAX_COMP_LEN * (HEAD_DIM / 16)];

            dev_idx_bf16.copy_to_host(&mut host_idx_bf16, &stream).expect("d2h idx_bf16");
            dev_comp_bf16.copy_to_host(&mut host_comp_bf16, &stream).expect("d2h comp_bf16");
            dev_idx_fp4.copy_to_host(&mut host_idx_fp4, &stream).expect("d2h idx_fp4");
            dev_idx_sf.copy_to_host(&mut host_idx_sf, &stream).expect("d2h idx_sf");
            dev_comp_fp4.copy_to_host(&mut host_comp_fp4, &stream).expect("d2h comp_fp4");
            dev_comp_sf.copy_to_host(&mut host_comp_sf, &stream).expect("d2h comp_sf");

            let mut written_slots = [false; MAX_BATCH * MAX_COMP_LEN];
            for tok in 0..n_tokens {
                let pos = pos_ids[tok];
                if pos < 0 || !(uz(pos) + 1).is_multiple_of(compress_ratio) {
                    continue;
                }
                let comp_slot = uz(pos) / compress_ratio;
                if comp_slot >= MAX_COMP_LEN {
                    continue;
                }
                let flat_slot = uz(seq_slots[tok]) * MAX_COMP_LEN + comp_slot;
                written_slots[flat_slot] = true;

                // Bit-exact check on index_k (MXFP4 block-32 UE8M0)
                let idx_bf_slice = &host_idx_bf16[flat_slot * IDX_DIM..(flat_slot + 1) * IDX_DIM];
                let (exp_idx_fp4, exp_idx_sf) = ref_quant_mxfp4_bf16_row(idx_bf_slice);
                let got_idx_fp4 =
                    &host_idx_fp4[flat_slot * (IDX_DIM / 2)..(flat_slot + 1) * (IDX_DIM / 2)];
                let got_idx_sf =
                    &host_idx_sf[flat_slot * (IDX_DIM / 32)..(flat_slot + 1) * (IDX_DIM / 32)];
                assert_eq!(
                    got_idx_sf,
                    exp_idx_sf.as_slice(),
                    "ratio={compress_ratio} tok={tok} index_k_sf mismatch"
                );
                assert_eq!(
                    got_idx_fp4,
                    exp_idx_fp4.as_slice(),
                    "ratio={compress_ratio} tok={tok} index_k_fp4 mismatch"
                );

                // Bit-exact check on compress_kv (NVFP4 block-16 FP8 E4M3FN)
                let comp_bf_slice =
                    &host_comp_bf16[flat_slot * HEAD_DIM..(flat_slot + 1) * HEAD_DIM];
                let (exp_comp_fp4, exp_comp_sf) = ref_quant_nvfp4_bf16_row(comp_bf_slice);
                let got_comp_fp4 =
                    &host_comp_fp4[flat_slot * (HEAD_DIM / 2)..(flat_slot + 1) * (HEAD_DIM / 2)];
                let got_comp_sf =
                    &host_comp_sf[flat_slot * (HEAD_DIM / 16)..(flat_slot + 1) * (HEAD_DIM / 16)];
                assert_eq!(
                    got_comp_sf,
                    exp_comp_sf.as_slice(),
                    "ratio={compress_ratio} tok={tok} compress_kv_sf mismatch"
                );
                assert_eq!(
                    got_comp_fp4,
                    exp_comp_fp4.as_slice(),
                    "ratio={compress_ratio} tok={tok} compress_kv_fp4 mismatch"
                );

                // Extra floor-scale invariant checks on all-zero (tok=2) and tiny (tok=3) inputs
                if tok == 2 {
                    assert!(
                        got_idx_sf.iter().all(|&b| b == 1),
                        "all-zero index_k must hit MXFP4 floor ue8m0 == 1"
                    );
                    assert!(
                        got_comp_sf.iter().all(|&b| b == 1),
                        "all-zero compress_kv must hit NVFP4 floor E4M3FN 0x01 (2^-9)"
                    );
                }
                if tok == 3 {
                    assert!(
                        got_comp_sf.iter().all(|&b| b == 1),
                        "sub-floor (<2^-9) compress_kv must clamp to NVFP4 floor 0x01"
                    );
                }
            }

            // Verify every skipped / unwritten slot stayed at the sentinel value.
            for (flat_slot, &was_written) in written_slots.iter().enumerate() {
                if !was_written {
                    assert!(
                        host_idx_fp4[flat_slot * (IDX_DIM / 2)..(flat_slot + 1) * (IDX_DIM / 2)]
                            .iter()
                            .all(|&b| b == fp4_sentinel),
                        "ratio={compress_ratio} unwritten slot {flat_slot} index_k_fp4 modified"
                    );
                    assert!(
                        host_idx_sf[flat_slot * (IDX_DIM / 32)..(flat_slot + 1) * (IDX_DIM / 32)]
                            .iter()
                            .all(|&b| b == fp4_sentinel),
                        "ratio={compress_ratio} unwritten slot {flat_slot} index_k_sf modified"
                    );
                    assert!(
                        host_comp_fp4[flat_slot * (HEAD_DIM / 2)..(flat_slot + 1) * (HEAD_DIM / 2)]
                            .iter()
                            .all(|&b| b == fp4_sentinel),
                        "ratio={compress_ratio} unwritten slot {flat_slot} compress_kv_fp4 modified"
                    );
                    assert!(
                        host_comp_sf[flat_slot * (HEAD_DIM / 16)..(flat_slot + 1) * (HEAD_DIM / 16)]
                            .iter()
                            .all(|&b| b == fp4_sentinel),
                        "ratio={compress_ratio} unwritten slot {flat_slot} compress_kv_sf modified"
                    );
                }
            }
        }
    }

    struct IdxMxfp4GpuCtx<'a> {
        stream: &'a CudaStream,
        dev_k_fp4: &'a DeviceBuf<u8>,
        dev_k_sf: &'a DeviceBuf<u8>,
        host_k_deq: &'a [f32],
    }

    fn idx_mxfp4_cpu_scores(
        tok_queries_bf16: &[u16],
        tok_weights: &[f32],
        host_k_deq: &[f32],
        slot: usize,
        clen: usize,
    ) -> Vec<f32> {
        // Quantize Q on-the-fly with exact official MXFP4 block-32 UE8M0, then dequantize to FP32.
        let mut q_deq = vec![0.0f32; IDX_MIX_HEADS * IDX_MIX_DIM];
        for head in 0..IDX_MIX_HEADS {
            let base = head * IDX_MIX_DIM;
            let (q_fp4, q_sf) =
                ref_quant_mxfp4_bf16_row(&tok_queries_bf16[base..base + IDX_MIX_DIM]);
            let deq = ref_dequant_mxfp4_row(&q_fp4, &q_sf);
            q_deq[base..base + IDX_MIX_DIM].copy_from_slice(&deq);
        }
        let scale = 1.0f32 / 64.0f32;
        let slot_base = slot * IDX_MIX_MAX_COMP * IDX_MIX_DIM;
        let mut scores = vec![0.0f32; clen];
        for (key_idx, out_score) in scores.iter_mut().enumerate() {
            let k_base = slot_base + key_idx * IDX_MIX_DIM;
            let k_row = &host_k_deq[k_base..k_base + IDX_MIX_DIM];
            let mut total = 0.0f32;
            for (q_head_row, &head_weight) in
                q_deq.as_chunks::<IDX_MIX_DIM>().0.iter().zip(tok_weights)
            {
                let mut dot = 0.0f32;
                for (&qv, &kv) in q_head_row.iter().zip(k_row) {
                    dot += qv * kv;
                }
                if dot > 0.0 {
                    total += dot * (head_weight * scale);
                }
            }
            *out_score = total;
        }
        scores
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exercises cand_mode 0, 1, 2 (full + compact stride) and ring wrapper for native SM120 mxf4 indexer"
    )]
    fn verify_indexer_mxfp4_case(ctx: &IdxMxfp4GpuCtx<'_>, label: &str, pairs: &[(i32, i32)]) {
        let n_tokens = pairs.len();
        let host_slots: Vec<i32> = pairs.iter().map(|&(slot, _)| slot).collect();
        let host_pos: Vec<i32> = pairs.iter().map(|&(_, pos)| pos).collect();

        let make_qw = |seed: usize| -> (Vec<u16>, Vec<f32>) {
            let mut query_arr = vec![0u16; n_tokens * IDX_MIX_HEADS * IDX_MIX_DIM];
            let mut weight_arr = vec![0.0f32; n_tokens * IDX_MIX_HEADS];
            // Distinct scale factors per 32-dim block verify {0,0} and {2,0} byte_id mapping.
            let blk_scales = [0.25f32, 2.0f32, 8.0f32, 0.5f32];
            for tok in 0..n_tokens {
                for head in 0..IDX_MIX_HEADS {
                    weight_arr[tok * IDX_MIX_HEADS + head] = idx_mix_weight_f32(seed, tok, head);
                    let row_base = (tok * IDX_MIX_HEADS + head) * IDX_MIX_DIM;
                    for dim in 0..IDX_MIX_DIM {
                        let base_v =
                            bf16::from_bits(idx_mix_query_bf16(seed, tok, head, dim)).to_f32();
                        let scaled_v = base_v * blk_scales[dim / 32];
                        query_arr[row_base + dim] = bf16::from_f32(scaled_v).to_bits();
                    }
                }
            }
            (query_arr, weight_arr)
        };

        let (src_queries, src_weights) = make_qw(11);
        let (cons_queries, cons_weights) = make_qw(23);

        let dev_src_q = DeviceBuf::from_slice(&src_queries, ctx.stream).expect("upload src_q");
        let dev_src_w = DeviceBuf::from_slice(&src_weights, ctx.stream).expect("upload src_w");
        let dev_cons_q = DeviceBuf::from_slice(&cons_queries, ctx.stream).expect("upload cons_q");
        let dev_cons_w = DeviceBuf::from_slice(&cons_weights, ctx.stream).expect("upload cons_w");
        let dev_pos = DeviceBuf::from_slice(&host_pos, ctx.stream).expect("upload pos");
        let dev_slots = DeviceBuf::from_slice(&host_slots, ctx.stream).expect("upload slots");

        let nan_scores_full = vec![f32::NAN; n_tokens * IDX_MIX_MAX_COMP];
        let mut dev_scores_full =
            DeviceBuf::from_slice(&nan_scores_full, ctx.stream).expect("alloc scores_full");
        let compact_stride = IDX_MIX_CAND_TOPK * IDX_MIX_CAND_BLK;
        let nan_scores_compact = vec![f32::NAN; n_tokens * compact_stride];
        let mut dev_scores_compact =
            DeviceBuf::from_slice(&nan_scores_compact, ctx.stream).expect("alloc scores_compact");
        let mut dev_blk_scores =
            DeviceBuf::<f32>::alloc(n_tokens * IDX_MIX_MAX_CAND_BLKS).expect("alloc blk_scores");
        let mut dev_cand_blocks =
            DeviceBuf::<i32>::alloc(n_tokens * IDX_MIX_CAND_TOPK).expect("alloc cand_blocks");
        let mut dev_topk =
            DeviceBuf::<i32>::alloc(n_tokens * (IDX_MIX_WINDOW + IDX_MIX_TOPK)).expect("alloc topk");

        let mut expected_src_scores: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
        let mut expected_cons_scores: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
        let mut expected_cands: Vec<Option<Vec<i32>>> = Vec::with_capacity(n_tokens);
        for tok in 0..n_tokens {
            let clen = idx_mix_comp_len(host_pos[tok]);
            let q_range =
                tok * IDX_MIX_HEADS * IDX_MIX_DIM..(tok + 1) * IDX_MIX_HEADS * IDX_MIX_DIM;
            let w_range = tok * IDX_MIX_HEADS..(tok + 1) * IDX_MIX_HEADS;
            let src_sc = idx_mxfp4_cpu_scores(
                &src_queries[q_range.clone()],
                &src_weights[w_range.clone()],
                ctx.host_k_deq,
                uz(host_slots[tok]),
                clen,
            );
            let cons_sc = idx_mxfp4_cpu_scores(
                &cons_queries[q_range],
                &cons_weights[w_range],
                ctx.host_k_deq,
                uz(host_slots[tok]),
                clen,
            );
            let cands = if clen > compact_stride {
                Some(idx_mix_cpu_select_cands(&src_sc))
            } else {
                None
            };
            expected_src_scores.push(src_sc);
            expected_cons_scores.push(cons_sc);
            expected_cands.push(cands);
        }

        let row_elems = IDX_MIX_WINDOW + IDX_MIX_TOPK;
        let mut got_scores = vec![0.0f32; n_tokens * IDX_MIX_MAX_COMP];
        let mut got_topk = vec![0i32; n_tokens * row_elems];
        let mut got_cands = vec![0i32; n_tokens * IDX_MIX_CAND_TOPK];

        // 1. cand_mode == 0 via unstrided wrapper `ds_indexer_score_topk_candidates_ring_mxfp4`
        dev_scores_full
            .copy_from_host(&nan_scores_full, ctx.stream)
            .expect("poison mxfp4 mode 0");
        check_cuda(
            // SAFETY: all device buffers are sized for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                    dev_src_q.as_ptr(),
                    dev_src_w.as_ptr(),
                    ctx.dev_k_fp4.as_ptr(),
                    ctx.dev_k_sf.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_full.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    0,
                    0,
                    0,
                    0,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mxfp4_mode0",
        )
        .expect("launch mxfp4 cand_mode=0");

        dev_scores_full
            .copy_to_host(&mut got_scores, ctx.stream)
            .expect("d2h mxfp4 scores mode 0");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h mxfp4 topk mode 0");

        let mut max_abs_err = 0.0f32;
        for tok in 0..n_tokens {
            let clen = expected_src_scores[tok].len();
            if clen > IDX_MIX_TOPK {
                let row = &got_scores[tok * IDX_MIX_MAX_COMP..tok * IDX_MIX_MAX_COMP + clen];
                for (key_idx, (&got_v, &exp_v)) in
                    row.iter().zip(&expected_src_scores[tok]).enumerate()
                {
                    let err = (got_v - exp_v).abs();
                    max_abs_err = max_abs_err.max(err);
                    assert!(
                        err < 1e-3,
                        "{label} mxfp4 mode=0 tok={tok} key={key_idx} err={err:.6} (got={got_v}, exp={exp_v})"
                    );
                }
            }
            let exp_topk = idx_mix_cpu_topk_row(host_pos[tok], &expected_src_scores[tok], None);
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mxfp4 mode=0 tok={tok} topk mismatch"
            );
        }

        // 2. cand_mode == 1 (Layer 20 full scan + candidate block selection)
        dev_scores_full
            .copy_from_host(&nan_scores_full, ctx.stream)
            .expect("poison mxfp4 mode 1");
        check_cuda(
            // SAFETY: all device buffers are sized for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_mxfp4(
                    dev_src_q.as_ptr(),
                    dev_src_w.as_ptr(),
                    ctx.dev_k_fp4.as_ptr(),
                    ctx.dev_k_sf.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_full.as_mut_ptr(),
                    dev_blk_scores.as_mut_ptr(),
                    dev_cand_blocks.as_mut_ptr(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_CAND_TOPK),
                    d32(IDX_MIX_CAND_BLK),
                    1,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mxfp4_mode1",
        )
        .expect("launch mxfp4 cand_mode=1");

        dev_cand_blocks
            .copy_to_host(&mut got_cands, ctx.stream)
            .expect("d2h mxfp4 cand_blocks mode 1");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h mxfp4 topk mode 1");

        for tok in 0..n_tokens {
            if let Some(ref exp_cands) = expected_cands[tok] {
                assert_eq!(
                    &got_cands[tok * IDX_MIX_CAND_TOPK..(tok + 1) * IDX_MIX_CAND_TOPK],
                    exp_cands.as_slice(),
                    "{label} mxfp4 mode=1 tok={tok} cand_blocks mismatch"
                );
            }
            let exp_topk = idx_mix_cpu_topk_row(host_pos[tok], &expected_src_scores[tok], None);
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mxfp4 mode=1 tok={tok} topk mismatch"
            );
        }

        // 3a. cand_mode == 2 with FULL score_stride == max_comp_len
        dev_scores_full
            .copy_from_host(&nan_scores_full, ctx.stream)
            .expect("poison mxfp4 mode 2 full");
        check_cuda(
            // SAFETY: all device buffers are sized for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_mxfp4(
                    dev_cons_q.as_ptr(),
                    dev_cons_w.as_ptr(),
                    ctx.dev_k_fp4.as_ptr(),
                    ctx.dev_k_sf.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_full.as_mut_ptr(),
                    dev_blk_scores.as_mut_ptr(),
                    dev_cand_blocks.as_mut_ptr(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_COMP),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_CAND_TOPK),
                    d32(IDX_MIX_CAND_BLK),
                    2,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mxfp4_mode2_full",
        )
        .expect("launch mxfp4 cand_mode=2 full");

        dev_scores_full
            .copy_to_host(&mut got_scores, ctx.stream)
            .expect("d2h mxfp4 scores mode 2 full");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h mxfp4 topk mode 2 full");

        for tok in 0..n_tokens {
            let clen = expected_cons_scores[tok].len();
            let exp_topk = idx_mix_cpu_topk_row(
                host_pos[tok],
                &expected_cons_scores[tok],
                expected_cands[tok].as_deref(),
            );
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mxfp4 mode=2 (full stride) tok={tok} topk mismatch"
            );
            if clen > IDX_MIX_TOPK && n_tokens >= 2 {
                let row = &got_scores[tok * IDX_MIX_MAX_COMP..(tok + 1) * IDX_MIX_MAX_COMP];
                if let Some(ref cands) = expected_cands[tok] {
                    for &blk in cands {
                        for sub in 0..IDX_MIX_CAND_BLK {
                            let orig_t = uz(blk) * IDX_MIX_CAND_BLK + sub;
                            if orig_t < clen {
                                let err = (row[orig_t] - expected_cons_scores[tok][orig_t]).abs();
                                assert!(
                                    err < 1e-3,
                                    "{label} mxfp4 mode=2 full tok={tok} orig_t={orig_t} err={err:.6}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3b. cand_mode == 2 with COMPACT score_stride == cand_topk_blocks * 8
        dev_scores_compact
            .copy_from_host(&nan_scores_compact, ctx.stream)
            .expect("poison mxfp4 mode 2 compact");
        check_cuda(
            // SAFETY: all device buffers are sized for `n_tokens` and synced via D2H below.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_mxfp4(
                    dev_cons_q.as_ptr(),
                    dev_cons_w.as_ptr(),
                    ctx.dev_k_fp4.as_ptr(),
                    ctx.dev_k_sf.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_scores_compact.as_mut_ptr(),
                    dev_blk_scores.as_mut_ptr(),
                    dev_cand_blocks.as_mut_ptr(),
                    dev_topk.as_mut_ptr(),
                    d32(n_tokens),
                    d32(IDX_MIX_WINDOW),
                    d32(IDX_MIX_RING),
                    d32(IDX_MIX_TOPK),
                    d32(IDX_MIX_RATIO),
                    d32(IDX_MIX_MAX_COMP),
                    d32(compact_stride),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_MAX_CAND_BLKS),
                    d32(IDX_MIX_CAND_TOPK),
                    d32(IDX_MIX_CAND_BLK),
                    2,
                    d32(IDX_MIX_HEADS),
                    d32(IDX_MIX_DIM),
                    ctx.stream.raw(),
                )
            },
            "indexer_mxfp4_mode2_compact",
        )
        .expect("launch mxfp4 cand_mode=2 compact");

        let mut got_compact = vec![0.0f32; n_tokens * compact_stride];
        dev_scores_compact
            .copy_to_host(&mut got_compact, ctx.stream)
            .expect("d2h mxfp4 scores mode 2 compact");
        dev_topk
            .copy_to_host(&mut got_topk, ctx.stream)
            .expect("d2h mxfp4 topk mode 2 compact");

        for tok in 0..n_tokens {
            let clen = expected_cons_scores[tok].len();
            let exp_topk = idx_mix_cpu_topk_row(
                host_pos[tok],
                &expected_cons_scores[tok],
                expected_cands[tok].as_deref(),
            );
            assert_eq!(
                &got_topk[tok * row_elems..(tok + 1) * row_elems],
                exp_topk.as_slice(),
                "{label} mxfp4 mode=2 (compact stride) tok={tok} topk mismatch"
            );
            if clen > IDX_MIX_TOPK {
                let row = &got_compact[tok * compact_stride..(tok + 1) * compact_stride];
                if let Some(ref cands) = expected_cands[tok] {
                    for (blk_ord, &blk) in cands.iter().enumerate() {
                        for sub in 0..IDX_MIX_CAND_BLK {
                            let comp_idx = blk_ord * IDX_MIX_CAND_BLK + sub;
                            let orig_t = uz(blk) * IDX_MIX_CAND_BLK + sub;
                            if orig_t < clen {
                                let err = (row[comp_idx] - expected_cons_scores[tok][orig_t]).abs();
                                assert!(
                                    err < 1e-3,
                                    "{label} mxfp4 mode=2 compact tok={tok} comp_idx={comp_idx} err={err:.6}"
                                );
                            } else {
                                assert_eq!(
                                    row[comp_idx].to_bits(),
                                    f32::NEG_INFINITY.to_bits(),
                                    "{label} mxfp4 mode=2 compact tok={tok} comp_idx={comp_idx} must be -inf"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(
            max_abs_err < 1e-3,
            "{label} mxfp4 max_abs_err={max_abs_err:.6} exceeded 1e-3"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "runs targeted MMA lane/byte_id scale probes plus full mixed-slot B=1..30 cand_mode 0/1/2 parity"
    )]
    fn test_indexer_mxfp4_parity_and_mixed_slots() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // 1. Targeted SM120 `mxf4` MMA lane / nibble / `{0,0}` & `{2,0}` scale-byte verification:
        //    For each K-block (0..4) and distinct head quadrant (0, 7, 8, 15, 16, 23, 24, 31) and
        //    each key column (0..8), set a single isolated (head, key, block, dim_in_blk) with
        //    distinct powers-of-two UE8M0 scales and assert bit-exact score parity!
        {
            const PROBE_COMP: usize = 64;
            const PROBE_TOPK: usize = 16;
            let mut probe_k_fp4 = vec![0u8; PROBE_COMP * (IDX_MIX_DIM / 2)];
            let mut probe_k_sf = vec![127u8; PROBE_COMP * (IDX_MIX_DIM / 32)];
            // Give each key k in 0..8 distinct scale bytes across all 4 blocks:
            // blk 0: 2^-2 (125), blk 1: 2^+1 (128), blk 2: 2^+3 (130), blk 3: 2^-1 (126),
            // and unique FP4 nibbles at dim_in_blk = k*4 + blk!
            for key_idx in 0..PROBE_COMP {
                let sf_base = key_idx * 4;
                let k_mod = u8::try_from(key_idx & 7).expect("key_idx & 7 fits u8");
                probe_k_sf[sf_base] = 125u8 + (k_mod & 1);
                probe_k_sf[sf_base + 1] = 128u8 + ((k_mod >> 1) & 1);
                probe_k_sf[sf_base + 2] = 130u8 + ((k_mod >> 2) & 1);
                probe_k_sf[sf_base + 3] = 126u8 + (k_mod & 3);
                for blk in 0..4usize {
                    let dim_in_blk = ((key_idx * 3 + blk * 5) % 32) & !1;
                    let byte_idx = key_idx * 64 + blk * 16 + (dim_in_blk / 2);
                    // Low nibble = 1.5 (code 3), high nibble = 2.0 (code 4)
                    probe_k_fp4[byte_idx] = 0x43u8;
                }
            }
            let dev_pk_fp4 = DeviceBuf::from_slice(&probe_k_fp4, &stream).expect("upload pk_fp4");
            let dev_pk_sf = DeviceBuf::from_slice(&probe_k_sf, &stream).expect("upload pk_sf");

            let probe_heads = [0usize, 7, 8, 15, 16, 23, 24, 31];
            let mut probe_q = vec![0u16; IDX_MIX_HEADS * IDX_MIX_DIM];
            let mut probe_w = vec![0.0f32; IDX_MIX_HEADS];
            for (ord, &head) in probe_heads.iter().enumerate() {
                probe_w[head] = sh(ord + 1) * 0.5;
                let row_base = head * IDX_MIX_DIM;
                for blk in 0..4usize {
                    let blk_scale = 2.0f32.powi(d32(blk) - 1); // 0.5, 1.0, 2.0, 4.0
                    for d_in in 0..32usize {
                        let v = if (d_in & 1) == 0 { 1.0f32 } else { 3.0f32 } * blk_scale;
                        probe_q[row_base + blk * 32 + d_in] = bf16::from_f32(v).to_bits();
                    }
                }
            }
            let dev_probe_q = DeviceBuf::from_slice(&probe_q, &stream).expect("upload probe_q");
            let dev_probe_w = DeviceBuf::from_slice(&probe_w, &stream).expect("upload probe_w");
            let dev_ppos = DeviceBuf::from_slice(&[d32(PROBE_COMP - 1)], &stream).expect("ppos");
            let dev_pslot = DeviceBuf::from_slice(&[0i32], &stream).expect("pslot");
            let mut dev_psc = DeviceBuf::<f32>::alloc(PROBE_COMP).expect("psc");
            let mut dev_ptopk = DeviceBuf::<i32>::alloc(16 + PROBE_TOPK).expect("ptopk");

            check_cuda(
                // SAFETY: all probe device buffers match `n_tokens=1, PROBE_COMP=64`.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                        dev_probe_q.as_ptr(),
                        dev_probe_w.as_ptr(),
                        dev_pk_fp4.as_ptr(),
                        dev_pk_sf.as_ptr(),
                        dev_ppos.as_ptr(),
                        dev_pslot.as_ptr(),
                        dev_psc.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        dev_ptopk.as_mut_ptr(),
                        1,
                        16,
                        16,
                        d32(PROBE_TOPK),
                        1,
                        d32(PROBE_COMP),
                        0,
                        0,
                        0,
                        0,
                        d32(IDX_MIX_HEADS),
                        d32(IDX_MIX_DIM),
                        stream.raw(),
                    )
                },
                "mxfp4_lane_probe",
            )
            .expect("launch mxfp4 lane probe");

            let mut got_psc = vec![0.0f32; PROBE_COMP];
            dev_psc.copy_to_host(&mut got_psc, &stream).expect("d2h psc");

            let mut probe_k_deq = vec![0.0f32; PROBE_COMP * IDX_MIX_DIM];
            for key_idx in 0..PROBE_COMP {
                let deq = ref_dequant_mxfp4_row(
                    &probe_k_fp4[key_idx * 64..(key_idx + 1) * 64],
                    &probe_k_sf[key_idx * 4..(key_idx + 1) * 4],
                );
                probe_k_deq[key_idx * IDX_MIX_DIM..(key_idx + 1) * IDX_MIX_DIM]
                    .copy_from_slice(&deq);
            }
            // Compute exact CPU reference for probe
            let scale = 1.0f32 / 64.0f32;
            for (key_idx, &got_v) in got_psc.iter().enumerate() {
                let k_row = &probe_k_deq[key_idx * IDX_MIX_DIM..(key_idx + 1) * IDX_MIX_DIM];
                let mut exp_v = 0.0f32;
                for head in 0..IDX_MIX_HEADS {
                    if probe_w[head] == 0.0 {
                        continue;
                    }
                    let (q_fp4, q_sf) = ref_quant_mxfp4_bf16_row(
                        &probe_q[head * IDX_MIX_DIM..(head + 1) * IDX_MIX_DIM],
                    );
                    let q_deq = ref_dequant_mxfp4_row(&q_fp4, &q_sf);
                    let dot: f32 = q_deq.iter().zip(k_row).map(|(&a, &b)| a * b).sum();
                    if dot > 0.0 {
                        exp_v += dot * (probe_w[head] * scale);
                    }
                }
                assert!(
                    (got_v - exp_v).abs() < 1e-5,
                    "mxfp4 MMA lane/scale probe failed at key={key_idx}: got={got_v}, exp={exp_v}"
                );
            }
        }

        // 2. Full mixed-slot multi-CTA sweep across B in {1, 2, 6, 12, 16, 18, 30} and cand_mode in {0, 1, 2}.
        let total_keys = IDX_MIX_SLOTS * IDX_MIX_MAX_COMP;
        let mut host_k_fp4 = vec![0u8; total_keys * (IDX_MIX_DIM / 2)];
        let mut host_k_sf = vec![0u8; total_keys * (IDX_MIX_DIM / 32)];
        let mut host_k_deq = vec![0.0f32; total_keys * IDX_MIX_DIM];
        let k_blk_scales = [1.0f32, 0.5f32, 4.0f32, 0.25f32];
        let mut tmp_bf16 = [0u16; IDX_MIX_DIM];

        for slot in 0..IDX_MIX_SLOTS {
            for key_pos in 0..IDX_MIX_MAX_COMP {
                let flat_k = slot * IDX_MIX_MAX_COMP + key_pos;
                for (dim, dst) in tmp_bf16.iter_mut().enumerate() {
                    let v = bf16::from_bits(idx_mix_key_bf16(slot, key_pos, dim)).to_f32()
                        * k_blk_scales[dim / 32];
                    *dst = bf16::from_f32(v).to_bits();
                }
                let (fp4, sf) = ref_quant_mxfp4_bf16_row(&tmp_bf16);
                let deq = ref_dequant_mxfp4_row(&fp4, &sf);
                host_k_fp4[flat_k * 64..(flat_k + 1) * 64].copy_from_slice(&fp4);
                host_k_sf[flat_k * 4..(flat_k + 1) * 4].copy_from_slice(&sf);
                host_k_deq[flat_k * IDX_MIX_DIM..(flat_k + 1) * IDX_MIX_DIM].copy_from_slice(&deq);
            }
        }

        let dev_k_fp4 = DeviceBuf::from_slice(&host_k_fp4, &stream).expect("upload index_k_fp4");
        let dev_k_sf = DeviceBuf::from_slice(&host_k_sf, &stream).expect("upload index_k_sf");
        stream.sync().expect("sync mxfp4 k_cache upload");

        let ctx = IdxMxfp4GpuCtx {
            stream: &stream,
            dev_k_fp4: &dev_k_fp4,
            dev_k_sf: &dev_k_sf,
            host_k_deq: &host_k_deq,
        };
        for (label, pairs) in idx_mix_build_batch_cases() {
            verify_indexer_mxfp4_case(&ctx, label, &pairs);
        }
    }

    struct MlaDualNvfp4Ref<'a> {
        q_bf16: &'a [u16],
        win_kv_bf16: &'a [u16],
        comp_kv_deq: &'a [f32],
        seq_slots: &'a [i32],
        attn_sink: &'a [f32],
        topk_idxs: &'a [i32],
        cos_sin: &'a [f32],
        pos_ids: &'a [i32],
        n_heads: usize,
        window_size: usize,
        max_comp_len: usize,
        topk: usize,
        softmax_scale: f32,
    }

    fn mla_dual_nvfp4_cpu_ref_row(
        r: &MlaDualNvfp4Ref<'_>,
        tok: usize,
        head: usize,
    ) -> [f32; 512] {
        const HEAD_DIM: usize = 512;
        const ROPE_DIM: usize = 64;
        const ROPE_START: usize = HEAD_DIM - ROPE_DIM;

        let pos = uz(r.pos_ids[tok]);
        let cs = &r.cos_sin[pos * ROPE_DIM..(pos + 1) * ROPE_DIM];
        let q_base = (tok * r.n_heads + head) * HEAD_DIM;
        let mut q_rot = [0.0f32; HEAD_DIM];
        for (dim, dst) in q_rot.iter_mut().enumerate() {
            *dst = bf16::from_bits(r.q_bf16[q_base + dim]).to_f32();
        }
        for pair in 0..(ROPE_DIM / 2) {
            let i0 = ROPE_START + pair * 2;
            let x0 = q_rot[i0];
            let x1 = q_rot[i0 + 1];
            let c = cs[pair * 2];
            let s = cs[pair * 2 + 1];
            q_rot[i0] = bf16::from_f32(x0 * c - x1 * s).to_f32();
            q_rot[i0 + 1] = bf16::from_f32(x0 * s + x1 * c).to_f32();
        }

        let seq_slot = uz(r.seq_slots[tok]);
        let win_seq = seq_slot * r.window_size * HEAD_DIM;
        let comp_seq = seq_slot * r.max_comp_len * HEAD_DIM;
        let idxs = &r.topk_idxs[tok * r.topk..(tok + 1) * r.topk];

        let mut scores = vec![f32::NEG_INFINITY; r.topk];
        let mut max_s = f32::NEG_INFINITY;
        for (slot_i, &kv_i) in idxs.iter().enumerate() {
            if kv_i < 0 {
                continue;
            }
            let kv_u = uz(kv_i);
            let mut dot = 0.0f64;
            if kv_u < r.window_size {
                let row_off = win_seq + kv_u * HEAD_DIM;
                for (&qv, &kb) in q_rot.iter().zip(&r.win_kv_bf16[row_off..row_off + HEAD_DIM]) {
                    dot += f64::from(qv) * f64::from(bf16::from_bits(kb).to_f32());
                }
            } else {
                let row_off = comp_seq + (kv_u - r.window_size) * HEAD_DIM;
                for (&qv, &kv) in q_rot.iter().zip(&r.comp_kv_deq[row_off..row_off + HEAD_DIM]) {
                    dot += f64::from(qv) * f64::from(kv);
                }
            }
            let sc = nar32(dot) * r.softmax_scale;
            scores[slot_i] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }

        let mut acc = [0.0f64; HEAD_DIM];
        let mut sum_exp = 0.0f64;
        if max_s.is_finite() {
            for (slot_i, &kv_i) in idxs.iter().enumerate() {
                if kv_i < 0 {
                    continue;
                }
                let p_f32 = (scores[slot_i] - max_s).exp();
                sum_exp += f64::from(p_f32);
                // Official kernel.py:310-389 & SM120 TC FlashMLA cast P to BF16 before P @ V.
                let p_bf16 = f64::from(bf16::from_f32(p_f32).to_f32());
                let kv_u = uz(kv_i);
                if kv_u < r.window_size {
                    let row_off = win_seq + kv_u * HEAD_DIM;
                    for (dst, &kb) in acc
                        .iter_mut()
                        .zip(&r.win_kv_bf16[row_off..row_off + HEAD_DIM])
                    {
                        *dst += p_bf16 * f64::from(bf16::from_bits(kb).to_f32());
                    }
                } else {
                    let row_off = comp_seq + (kv_u - r.window_size) * HEAD_DIM;
                    for (dst, &kv) in acc
                        .iter_mut()
                        .zip(&r.comp_kv_deq[row_off..row_off + HEAD_DIM])
                    {
                        *dst += p_bf16 * f64::from(kv);
                    }
                }
            }
        }
        let denom = sum_exp + f64::from((r.attn_sink[head] - max_s).exp());
        let inv_denom = if sum_exp > 0.0 && denom > 0.0 {
            1.0 / denom
        } else {
            0.0
        };
        let mut out = [0.0f32; HEAD_DIM];
        for (dst, &v) in out.iter_mut().zip(&acc) {
            *dst = nar32(v * inv_denom);
        }
        // Inverse RoPE on output dims 448..511
        for pair in 0..(ROPE_DIM / 2) {
            let i0 = ROPE_START + pair * 2;
            let x0 = out[i0];
            let x1 = out[i0 + 1];
            let c = cs[pair * 2];
            let s = cs[pair * 2 + 1];
            out[i0] = x0 * c + x1 * s;
            out[i0 + 1] = -x0 * s + x1 * c;
        }
        out
    }

    fn verify_mla_row_metrics(got: &[f32], exp: &[f32]) -> (f64, f32) {
        let mut dot = 0.0f64;
        let mut g_sq = 0.0f64;
        let mut e_sq = 0.0f64;
        let mut max_err = 0.0f32;
        for (&gv, &ev) in got.iter().zip(exp) {
            let err = (gv - ev).abs();
            if err > max_err {
                max_err = err;
            }
            let gf = f64::from(gv);
            let ef = f64::from(ev);
            dot += gf * ef;
            g_sq += gf * gf;
            e_sq += ef * ef;
        }
        let cos = if g_sq > 0.0 && e_sq > 0.0 {
            dot / (g_sq.sqrt() * e_sq.sqrt())
        } else {
            1.0
        };
        (cos, max_err)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies both BF16 and grouped MXFP8 dual-KV NVFP4 MLA kernels across splitkv, splitkv_64h, fused WG=1/2, and warp_split/1warp paths"
    )]
    fn verify_mla_dual_nvfp4_case(
        stream: &CudaStream,
        m: usize,
        n_heads: usize,
        topk: usize,
        seed: u64,
    ) {
        const HEAD_DIM: usize = 512;
        const ROPE_DIM: usize = 64;
        const MAX_BATCH: usize = 3;
        const WINDOW_SIZE: usize = 32;
        const MAX_COMP_LEN: usize = 128;
        const MAX_POS: usize = 128;

        let o_groups = n_heads / 8;
        let softmax_scale = 1.0f32 / sh(HEAD_DIM).sqrt();
        let mut rng = seed ^ 0xA5A5_5A5A_1357_9BDF;

        let cos_sin = precompute_yarn_cos_sin(ROPE_DIM, MAX_POS, 0, 10_000.0, 1.0, 32.0, 1.0);
        let q_bf16: Vec<u16> = (0..m * n_heads * HEAD_DIM)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.45).to_bits())
            .collect();
        let win_kv_bf16: Vec<u16> = (0..MAX_BATCH * WINDOW_SIZE * HEAD_DIM)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.40).to_bits())
            .collect();

        // Build NVFP4 compressed KV with varied per-block magnitudes (normal, outliers, zeros).
        let total_comp_rows = MAX_BATCH * MAX_COMP_LEN;
        let mut comp_fp4 = vec![0u8; total_comp_rows * (HEAD_DIM / 2)];
        let mut comp_sf = vec![0u8; total_comp_rows * (HEAD_DIM / 16)];
        let mut comp_deq = vec![0.0f32; total_comp_rows * HEAD_DIM];
        let mut comp_deq_bf16 = vec![0u16; total_comp_rows * HEAD_DIM];
        let mut tmp_row = [0u16; HEAD_DIM];
        for row in 0..total_comp_rows {
            for (dim, dst) in tmp_row.iter_mut().enumerate() {
                let blk_gain = match (row + dim / 16) % 5 {
                    0 => 0.25f32,
                    1 => 0.75f32,
                    2 => 1.50f32,
                    3 => 0.0f32,
                    _ => 0.40f32,
                };
                *dst = bf16::from_f32(vis_rng_gauss(&mut rng) * blk_gain).to_bits();
            }
            let (fp4, sf) = ref_quant_nvfp4_bf16_row(&tmp_row);
            let deq = ref_dequant_nvfp4_row_bf16(&fp4, &sf);
            comp_fp4[row * 256..(row + 1) * 256].copy_from_slice(&fp4);
            comp_sf[row * 32..(row + 1) * 32].copy_from_slice(&sf);
            comp_deq[row * HEAD_DIM..(row + 1) * HEAD_DIM].copy_from_slice(&deq);
            for (dst, &v) in comp_deq_bf16[row * HEAD_DIM..(row + 1) * HEAD_DIM]
                .iter_mut()
                .zip(&deq)
            {
                *dst = bf16::from_f32(v).to_bits();
            }
        }

        let attn_sink: Vec<f32> = (0..n_heads)
            .map(|h| -1.5 + 0.1 * sh(h % 11))
            .collect();
        let seq_slots: Vec<i32> = (0..m).map(|t| d32(t % MAX_BATCH)).collect();
        let pos_ids: Vec<i32> = (0..m).map(|t| d32((t * 3 + 5) % MAX_POS)).collect();

        // Construct topk_idxs exercising window-only, mixed window+NVFP4, NVFP4-only, and -1 masked tiles!
        let mut topk_idxs = vec![-1i32; m * topk];
        for tok in 0..m {
            let row = &mut topk_idxs[tok * topk..(tok + 1) * topk];
            for (k_i, slot) in row.iter_mut().enumerate() {
                if topk <= 16 {
                    // Mixed short window + compressed NVFP4 + masked entries
                    *slot = if k_i == 15 {
                        -1
                    } else if k_i < 6 {
                        d32((tok + k_i) % WINDOW_SIZE)
                    } else {
                        d32(WINDOW_SIZE + ((tok * 5 + k_i) % MAX_COMP_LEN))
                    };
                } else {
                    let tile = k_i / 16;
                    let sub = k_i % 16;
                    *slot = match tile {
                        // Tile 0: window-only (+ 2 masked slots)
                        0 => {
                            if sub >= 14 {
                                -1
                            } else {
                                d32((tok + sub) % WINDOW_SIZE)
                            }
                        }
                        // Tile 1: mixed window + NVFP4 compressed (+ masked slot)
                        1 => {
                            if sub == 15 {
                                -1
                            } else if (sub & 1) == 0 {
                                d32((tok + sub) % WINDOW_SIZE)
                            } else {
                                d32(WINDOW_SIZE + ((tok * 7 + sub) % MAX_COMP_LEN))
                            }
                        }
                        // Tile 2: compressed NVFP4-only
                        2 => d32(WINDOW_SIZE + ((tok * 11 + sub + 16) % MAX_COMP_LEN)),
                        // Tile 3+: mixed NVFP4 + window + trailing masks
                        _ => {
                            if sub == 13 || sub == 14 {
                                -1
                            } else if sub % 3 == 0 {
                                d32((tok + sub * 2) % WINDOW_SIZE)
                            } else {
                                d32(WINDOW_SIZE + ((tok * 13 + tile * 16 + sub) % MAX_COMP_LEN))
                            }
                        }
                    };
                }
            }
        }

        let dev_q = DeviceBuf::from_slice(&q_bf16, stream).expect("upload mla q");
        let dev_win = DeviceBuf::from_slice(&win_kv_bf16, stream).expect("upload win_kv");
        let dev_comp_fp4 = DeviceBuf::from_slice(&comp_fp4, stream).expect("upload comp_fp4");
        let dev_comp_sf = DeviceBuf::from_slice(&comp_sf, stream).expect("upload comp_sf");
        let dev_comp_deq_bf16 =
            DeviceBuf::from_slice(&comp_deq_bf16, stream).expect("upload comp_deq_bf16");
        let dev_slots = DeviceBuf::from_slice(&seq_slots, stream).expect("upload mla slots");
        let dev_sink = DeviceBuf::from_slice(&attn_sink, stream).expect("upload mla sink");
        let dev_topk = DeviceBuf::from_slice(&topk_idxs, stream).expect("upload mla topk");
        let dev_cs = DeviceBuf::from_slice(&cos_sin, stream).expect("upload mla cs");
        let dev_pos = DeviceBuf::from_slice(&pos_ids, stream).expect("upload mla pos");
        let mut dev_o_bf16 = DeviceBuf::<u16>::alloc(m * n_heads * HEAD_DIM).expect("alloc o_bf16");
        let mut dev_ref_o_bf16 =
            DeviceBuf::<u16>::alloc(m * n_heads * HEAD_DIM).expect("alloc ref o_bf16");

        // 1. Run `ds_sparse_mla_attn_rope_dual_nvfp4_bf16`
        check_cuda(
            // SAFETY: all device buffers match `[m, n_heads, 512]` and NVFP4 KV shapes.
            unsafe {
                ffi::ds_sparse_mla_attn_rope_dual_nvfp4_bf16(
                    dev_q.as_ptr(),
                    dev_win.as_ptr(),
                    dev_comp_fp4.as_ptr(),
                    dev_comp_sf.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_sink.as_ptr(),
                    dev_topk.as_ptr(),
                    dev_cs.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_o_bf16.as_mut_ptr(),
                    d32(m),
                    d32(n_heads),
                    d32(HEAD_DIM),
                    d32(ROPE_DIM),
                    d32(WINDOW_SIZE),
                    d32(MAX_COMP_LEN),
                    d32(topk),
                    softmax_scale,
                    stream.raw(),
                )
            },
            "ds_sparse_mla_attn_rope_dual_nvfp4_bf16",
        )
        .expect("launch dual_nvfp4_bf16");

        let mut host_o_bf16 = vec![0u16; m * n_heads * HEAD_DIM];
        dev_o_bf16
            .copy_to_host(&mut host_o_bf16, stream)
            .expect("d2h o_bf16");

        // 1b. Run existing BF16 dual-KV kernel with exact NVFP4-dequantized BF16 `comp_kv`
        // to prove bit-exact SMEM unpack equivalence on GPU!
        check_cuda(
            // SAFETY: all device buffers match `[m, n_heads, 512]` and BF16 dual-KV shapes.
            unsafe {
                ffi::ds_sparse_mla_attn_rope_dual_bf16(
                    dev_q.as_ptr(),
                    dev_win.as_ptr(),
                    dev_comp_deq_bf16.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_sink.as_ptr(),
                    dev_topk.as_ptr(),
                    dev_cs.as_ptr(),
                    dev_pos.as_ptr(),
                    dev_ref_o_bf16.as_mut_ptr(),
                    d32(m),
                    d32(n_heads),
                    d32(HEAD_DIM),
                    d32(ROPE_DIM),
                    d32(WINDOW_SIZE),
                    d32(MAX_COMP_LEN),
                    d32(topk),
                    softmax_scale,
                    stream.raw(),
                )
            },
            "ds_sparse_mla_attn_rope_dual_bf16_ref",
        )
        .expect("launch dual_bf16_ref");
        let mut host_ref_o_bf16 = vec![0u16; m * n_heads * HEAD_DIM];
        dev_ref_o_bf16
            .copy_to_host(&mut host_ref_o_bf16, stream)
            .expect("d2h ref_o_bf16");

        // 2. Run `ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8` and read back grouped MXFP8 output
        let heads_per_g = n_heads / o_groups;
        let group_in_dim = heads_per_g * HEAD_DIM;
        let k_blks = group_in_dim / 32;
        let pad_k = k_blks.div_ceil(4) * 4;
        let pad_m = m.div_ceil(128) * 128;
        let group_fp8_bytes = m * group_in_dim;
        let group_scale_bytes = pad_m * pad_k;
        let total_fp8_bytes = o_groups * group_fp8_bytes;
        let total_sf_bytes = o_groups * group_scale_bytes;

        let mut fp8_ptr = std::ptr::null_mut();
        let mut sf_ptr = std::ptr::null_mut();
        // SAFETY: out pointers are stack locals; initializes cuBLASLt persistent act_fp8/act_sf buffers.
        unsafe { ds_cublaslt_get_main_act_ptrs(&raw mut fp8_ptr, &raw mut sf_ptr) };
        check_cuda(
            // SAFETY: `total_fp8_bytes <= 256 MiB` persistent `act_fp8` buffer.
            unsafe { ffi::ds_cuda_memset_async(fp8_ptr.cast(), 0, total_fp8_bytes, stream.raw()) },
            "zero_mla_fp8",
        )
        .expect("zero mla fp8");
        check_cuda(
            // SAFETY: `total_sf_bytes <= 16 MiB` persistent `act_sf` buffer.
            unsafe { ffi::ds_cuda_memset_async(sf_ptr.cast(), 0, total_sf_bytes, stream.raw()) },
            "zero_mla_sf",
        )
        .expect("zero mla sf");

        check_cuda(
            // SAFETY: all device buffers match `[m, n_heads, 512]` and NVFP4 KV shapes.
            unsafe {
                ffi::ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8(
                    dev_q.as_ptr(),
                    dev_win.as_ptr(),
                    dev_comp_fp4.as_ptr(),
                    dev_comp_sf.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_sink.as_ptr(),
                    dev_topk.as_ptr(),
                    dev_cs.as_ptr(),
                    dev_pos.as_ptr(),
                    d32(m),
                    d32(n_heads),
                    d32(HEAD_DIM),
                    d32(ROPE_DIM),
                    d32(o_groups),
                    d32(WINDOW_SIZE),
                    d32(MAX_COMP_LEN),
                    d32(topk),
                    softmax_scale,
                    stream.raw(),
                )
            },
            "ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8",
        )
        .expect("launch dual_nvfp4_mxfp8");

        let mut host_fp8 = vec![0u8; total_fp8_bytes];
        let mut host_sf = vec![0u8; total_sf_bytes];
        check_cuda(
            // SAFETY: `host_fp8` and `fp8_ptr` are valid for `total_fp8_bytes`.
            unsafe {
                ffi::ds_cuda_memcpy_d2h(
                    host_fp8.as_mut_ptr().cast(),
                    fp8_ptr.cast(),
                    total_fp8_bytes,
                    stream.raw(),
                )
            },
            "d2h_mla_fp8",
        )
        .expect("d2h mla fp8");
        check_cuda(
            // SAFETY: `host_sf` and `sf_ptr` are valid for `total_sf_bytes`.
            unsafe {
                ffi::ds_cuda_memcpy_d2h(
                    host_sf.as_mut_ptr().cast(),
                    sf_ptr.cast(),
                    total_sf_bytes,
                    stream.raw(),
                )
            },
            "d2h_mla_sf",
        )
        .expect("d2h mla sf");

        // 2b. Run existing BF16 dual-KV MXFP8 kernel with dequantized NVFP4 BF16 `comp_kv`
        // to prove bit-exact GPU MXFP8 output + scale equivalence!
        check_cuda(
            // SAFETY: `total_fp8_bytes <= 256 MiB` persistent `act_fp8` buffer.
            unsafe { ffi::ds_cuda_memset_async(fp8_ptr.cast(), 0, total_fp8_bytes, stream.raw()) },
            "zero_mla_ref_fp8",
        )
        .expect("zero mla ref fp8");
        check_cuda(
            // SAFETY: `total_sf_bytes <= 16 MiB` persistent `act_sf` buffer.
            unsafe { ffi::ds_cuda_memset_async(sf_ptr.cast(), 0, total_sf_bytes, stream.raw()) },
            "zero_mla_ref_sf",
        )
        .expect("zero mla ref sf");
        check_cuda(
            // SAFETY: all device buffers match `[m, n_heads, 512]` and BF16 dual-KV shapes.
            unsafe {
                ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                    dev_q.as_ptr(),
                    dev_win.as_ptr(),
                    dev_comp_deq_bf16.as_ptr(),
                    dev_slots.as_ptr(),
                    dev_sink.as_ptr(),
                    dev_topk.as_ptr(),
                    dev_cs.as_ptr(),
                    dev_pos.as_ptr(),
                    d32(m),
                    d32(n_heads),
                    d32(HEAD_DIM),
                    d32(ROPE_DIM),
                    d32(o_groups),
                    d32(WINDOW_SIZE),
                    d32(MAX_COMP_LEN),
                    d32(topk),
                    softmax_scale,
                    stream.raw(),
                )
            },
            "ds_sparse_mla_attn_rope_dual_mxfp8_ref",
        )
        .expect("launch dual_mxfp8_ref");
        let mut host_ref_fp8 = vec![0u8; total_fp8_bytes];
        let mut host_ref_sf = vec![0u8; total_sf_bytes];
        check_cuda(
            // SAFETY: `host_ref_fp8` and `fp8_ptr` are valid for `total_fp8_bytes`.
            unsafe {
                ffi::ds_cuda_memcpy_d2h(
                    host_ref_fp8.as_mut_ptr().cast(),
                    fp8_ptr.cast(),
                    total_fp8_bytes,
                    stream.raw(),
                )
            },
            "d2h_mla_ref_fp8",
        )
        .expect("d2h mla ref fp8");
        check_cuda(
            // SAFETY: `host_ref_sf` and `sf_ptr` are valid for `total_sf_bytes`.
            unsafe {
                ffi::ds_cuda_memcpy_d2h(
                    host_ref_sf.as_mut_ptr().cast(),
                    sf_ptr.cast(),
                    total_sf_bytes,
                    stream.raw(),
                )
            },
            "d2h_mla_ref_sf",
        )
        .expect("d2h mla ref sf");
        stream.sync().expect("sync mla dual nvfp4");

        // Bit-exact GPU-to-GPU equivalence against BF16 dual-KV kernels fed dequantized NVFP4!
        assert_eq!(
            host_o_bf16, host_ref_o_bf16,
            "dual_nvfp4_bf16 diverged from dual_bf16(dequant_nvfp4) (m={m}, H={n_heads}, topk={topk})"
        );
        assert_eq!(
            host_fp8, host_ref_fp8,
            "dual_nvfp4_mxfp8 fp8 payload diverged from dual_mxfp8(dequant_nvfp4) (m={m}, H={n_heads}, topk={topk})"
        );
        assert_eq!(
            host_sf, host_ref_sf,
            "dual_nvfp4_mxfp8 sf payload diverged from dual_mxfp8(dequant_nvfp4) (m={m}, H={n_heads}, topk={topk})"
        );

        let mla_ref = MlaDualNvfp4Ref {
            q_bf16: &q_bf16,
            win_kv_bf16: &win_kv_bf16,
            comp_kv_deq: &comp_deq,
            seq_slots: &seq_slots,
            attn_sink: &attn_sink,
            topk_idxs: &topk_idxs,
            cos_sin: &cos_sin,
            pos_ids: &pos_ids,
            n_heads,
            window_size: WINDOW_SIZE,
            max_comp_len: MAX_COMP_LEN,
            topk,
            softmax_scale,
        };

        // Check representative tokens (all tokens when m <= 16, strided + boundaries for m=32, 64)
        let toks_to_check: Vec<usize> = if m <= 16 {
            (0..m).collect()
        } else {
            vec![0, 1, 5, 15, 16, m / 2, m - 2, m - 1]
        };

        let mut min_cos_bf16 = f64::INFINITY;
        let mut max_err_bf16 = 0.0f32;
        let mut min_cos_fp8_vs_fp32 = f64::INFINITY;
        let mut max_err_fp8_vs_fp32 = 0.0f32;
        let mut min_cos_fp8_vs_mxfp8 = f64::INFINITY;
        let mut max_err_fp8_vs_mxfp8 = 0.0f32;

        for &tok in &toks_to_check {
            for head in 0..n_heads {
                let ref_row = mla_dual_nvfp4_cpu_ref_row(&mla_ref, tok, head);

                // BF16 output check
                let bf_off = (tok * n_heads + head) * HEAD_DIM;
                let mut got_bf_row = [0.0f32; HEAD_DIM];
                for (dst, &bits) in got_bf_row
                    .iter_mut()
                    .zip(&host_o_bf16[bf_off..bf_off + HEAD_DIM])
                {
                    let v = bf16::from_bits(bits).to_f32();
                    assert!(
                        v.is_finite(),
                        "dual_nvfp4_bf16 non-finite (m={m}, H={n_heads}, topk={topk}, tok={tok}, h={head})"
                    );
                    *dst = v;
                }
                let (cos_b, err_b) = verify_mla_row_metrics(&got_bf_row, &ref_row);
                min_cos_bf16 = min_cos_bf16.min(cos_b);
                max_err_bf16 = max_err_bf16.max(err_b);

                // Grouped MXFP8 output check (dequantized back to FP32)
                let grp = head / heads_per_g;
                let h_in_g = head % heads_per_g;
                let mut got_fp8_row = [0.0f32; HEAD_DIM];
                for (dim, dst) in got_fp8_row.iter_mut().enumerate() {
                    let col = h_in_g * HEAD_DIM + dim;
                    let fp8_b = host_fp8[grp * group_fp8_bytes + tok * group_in_dim + col];
                    let sf_idx = ref_mla_swizzle_sf_idx(tok, col / 32, pad_k);
                    let sf_b = host_sf[grp * group_scale_bytes + sf_idx];
                    let v = ref_fp8_e4m3fn_decode(fp8_b) * ref_ue8m0_to_f32(sf_b);
                    assert!(
                        v.is_finite(),
                        "dual_nvfp4_mxfp8 non-finite (m={m}, H={n_heads}, topk={topk}, tok={tok}, h={head})"
                    );
                    *dst = v;
                }
                let (cos_f32, err_f32) = verify_mla_row_metrics(&got_fp8_row, &ref_row);
                min_cos_fp8_vs_fp32 = min_cos_fp8_vs_fp32.min(cos_f32);
                max_err_fp8_vs_fp32 = max_err_fp8_vs_fp32.max(err_f32);

                // Also compare against MXFP8-quantized CPU FP32 reference.
                let mut ref_mxfp8_row = [0.0f32; HEAD_DIM];
                for (blk_idx, blk_vals) in ref_row.as_chunks::<32>().0.iter().enumerate() {
                    let amax = blk_vals
                        .iter()
                        .copied()
                        .map(f32::abs)
                        .fold(0.0f32, f32::max)
                        .max(1e-4f32);
                    let scaled = amax * (1.0f32 / 448.0f32);
                    let bits = scaled.to_bits();
                    let raw_exponent =
                        i32::try_from((bits >> 23) & 0xFF).expect("8-bit exp fits i32");
                    let unbiased_exp = raw_exponent - 127 + i32::from((bits & 0x7F_FFFF) != 0);
                    let ue8m0 = u8::try_from((unbiased_exp + 127).clamp(1, 254))
                        .expect("clamped ue8m0 fits u8");
                    let inv_s = f32::from_bits((254u32 - u32::from(ue8m0)) << 23);
                    let s_f32 = ref_ue8m0_to_f32(ue8m0);
                    for (j, &v) in blk_vals.iter().enumerate() {
                        let q_in = (v * inv_s).clamp(-448.0, 448.0);
                        let (mag_code, _) = ref_f32_to_fp8_e4m3fn_pos(q_in.abs());
                        let fp8_code = if q_in.is_sign_negative() {
                            mag_code | 0x80
                        } else {
                            mag_code
                        };
                        ref_mxfp8_row[blk_idx * 32 + j] = ref_fp8_e4m3fn_decode(fp8_code) * s_f32;
                    }
                }
                let (cos_mxfp8, err_mxfp8) = verify_mla_row_metrics(&got_fp8_row, &ref_mxfp8_row);
                min_cos_fp8_vs_mxfp8 = min_cos_fp8_vs_mxfp8.min(cos_mxfp8);
                max_err_fp8_vs_mxfp8 = max_err_fp8_vs_mxfp8.max(err_mxfp8);
            }
        }

        assert!(
            min_cos_bf16 >= 0.9999,
            "dual_nvfp4_bf16 cosine too low (m={m}, H={n_heads}, topk={topk}): min_cos={min_cos_bf16:.6}, max_err={max_err_bf16:.5}"
        );
        assert!(
            max_err_bf16 <= 2e-2,
            "dual_nvfp4_bf16 max_abs_err too high (m={m}, H={n_heads}, topk={topk}): max_err={max_err_bf16:.5}, min_cos={min_cos_bf16:.6}"
        );
        // `host_fp8`/`host_sf` are already verified BIT-EXACT against `dual_mxfp8(dequant_nvfp4)` above.
        // Against unquantized CPU FP32 ref, 3-mantissa-bit FP8 E4M3FN quantization noise (up to 6.25%
        // = 0.5 ULP, e.g. 0.03125 on |v| ~ 0.5 from blk_gain=1.5) bounds `cos >= 0.999` and
        // `max_err <= 4e-2`; against MXFP8-quantized CPU FP64 ref, occasional 1-ULP midpoint flips
        // bound `cos >= 0.9995` and `max_err <= 6.5e-2`.
        assert!(
            min_cos_fp8_vs_fp32 >= 0.999,
            "dual_nvfp4_mxfp8 vs CPU FP32 cosine too low (m={m}, H={n_heads}, topk={topk}): min_cos={min_cos_fp8_vs_fp32:.6}, max_err={max_err_fp8_vs_fp32:.5}"
        );
        assert!(
            max_err_fp8_vs_fp32 <= 4e-2,
            "dual_nvfp4_mxfp8 vs CPU FP32 max_abs_err too high (m={m}, H={n_heads}, topk={topk}): max_err={max_err_fp8_vs_fp32:.5}, min_cos={min_cos_fp8_vs_fp32:.6}"
        );
        assert!(
            min_cos_fp8_vs_mxfp8 >= 0.9995,
            "dual_nvfp4_mxfp8 vs CPU MXFP8 cosine too low (m={m}, H={n_heads}, topk={topk}): min_cos={min_cos_fp8_vs_mxfp8:.6}, max_err={max_err_fp8_vs_mxfp8:.5}"
        );
        assert!(
            max_err_fp8_vs_mxfp8 <= 6.5e-2,
            "dual_nvfp4_mxfp8 vs CPU MXFP8 max_abs_err too high (m={m}, H={n_heads}, topk={topk}): max_err={max_err_fp8_vs_mxfp8:.5}, min_cos={min_cos_fp8_vs_mxfp8:.6}"
        );
    }

    #[test]
    fn test_mla_dual_nvfp4_parity_and_mixed_window() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // Cover every active SM120 dispatch path:
        // - topk=128, m=1,6, H=64 -> splitkv_64h_stage1 (mxfp8) + splitkv_stage1 (bf16)
        // - topk=64, m=1,6,16, H=16,64 -> splitkv_stage1
        // - topk=64,80,640,1024, m=32, H=16 -> SplitKV sp=3..4 (W3-7 TP=4 production path!)
        // - topk=64, m=32, H=64 -> fused WG=1
        // - topk=64, m=64, H=64 -> fused WG=2
        // - topk=64,128, m=128, H=64 -> fused WG=4 (64-head shared-KV NVFP4)
        // - topk=16, m=1,16, H=16 -> warp_split & 1warp fallback kernels
        let cases: &[(usize, usize, usize)] = &[
            (1, 16, 64),
            (1, 64, 128),
            (6, 16, 64),
            (6, 64, 128),
            (16, 16, 64),
            (16, 64, 64),
            (32, 16, 64),
            (32, 16, 80),
            (32, 16, 640),
            (32, 16, 1024),
            (32, 64, 64),
            (64, 16, 64),
            (64, 64, 64),
            (128, 64, 64),
            (128, 64, 128),
            (1, 16, 16),
            (16, 16, 16),
        ];
        for (idx, &(m, n_heads, topk)) in cases.iter().enumerate() {
            let seed = u64::try_from(idx + 1).expect("case index fits u64") * 7_919;
            verify_mla_dual_nvfp4_case(&stream, m, n_heads, topk, seed);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper takes all explicit HC mixes inputs and hyper-parameters"
    )]
    fn hc_mixes_cpu_ref_tok(
        x_hc_tok: &[u16],
        hc_fn: &[f32],
        hc_scale: &[f32; 3],
        hc_base: &[f32; 24],
        hc_dim: usize,
        sinkhorn_iters: usize,
        norm_eps: f64,
        hc_eps: f64,
    ) -> ([f32; 4], [f32; 4], [f32; 16]) {
        let mut sq = 0.0f64;
        for &bits in &x_hc_tok[..hc_dim] {
            let v = f64::from(bf16::from_bits(bits).to_f32());
            sq += v * v;
        }
        let hc_dim_f64 = f64::from(u32::try_from(hc_dim).expect("hc_dim fits u32"));
        let rsqrt_val = 1.0f64 / (sq / hc_dim_f64 + norm_eps).sqrt();

        let mut mixes = [0.0f64; 24];
        for (row, dst) in mixes.iter_mut().enumerate() {
            let fn_row = &hc_fn[row * hc_dim..(row + 1) * hc_dim];
            let mut acc = 0.0f64;
            for (&xb, &w) in x_hc_tok[..hc_dim].iter().zip(fn_row.iter()) {
                acc += f64::from(bf16::from_bits(xb).to_f32()) * f64::from(w);
            }
            *dst = acc;
        }

        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "FP64 reference result explicitly rounded to f32 for comparison against GPU f32 output"
        )]
        let f64_to_f32 = |v: f64| -> f32 { v as f32 };

        let mut out_pre = [0.0f32; 4];
        for (i, dst) in out_pre.iter_mut().enumerate() {
            let p = mixes[i] * rsqrt_val * f64::from(hc_scale[0]) + f64::from(hc_base[i]);
            let val = 1.0f64 / (1.0f64 + (-p).exp()) + hc_eps;
            *dst = f64_to_f32(val);
        }
        let mut out_post = [0.0f32; 4];
        for (i, dst) in out_post.iter_mut().enumerate() {
            let q = mixes[4 + i] * rsqrt_val * f64::from(hc_scale[1]) + f64::from(hc_base[4 + i]);
            let val = 2.0f64 / (1.0f64 + (-q).exp());
            *dst = f64_to_f32(val);
        }

        let mut comb = [0.0f64; 16];
        for i in 0..16 {
            comb[i] =
                mixes[8 + i] * rsqrt_val * f64::from(hc_scale[2]) + f64::from(hc_base[8 + i]);
        }
        for r in 0..4 {
            let row = &mut comb[r * 4..(r + 1) * 4];
            let rmax = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut rsum = 0.0f64;
            for v in row.iter_mut() {
                *v = (*v - rmax).exp();
                rsum += *v;
            }
            for v in row.iter_mut() {
                *v = *v / rsum + hc_eps;
            }
        }
        for c in 0..4 {
            let csum = comb[c] + comb[4 + c] + comb[8 + c] + comb[12 + c];
            let inv = 1.0f64 / (csum + hc_eps);
            for r in 0..4 {
                comb[r * 4 + c] *= inv;
            }
        }
        for _ in 1..sinkhorn_iters {
            for r in 0..4 {
                let row = &mut comb[r * 4..(r + 1) * 4];
                let rsum: f64 = row.iter().sum();
                let inv = 1.0f64 / (rsum + hc_eps);
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
            for c in 0..4 {
                let csum = comb[c] + comb[4 + c] + comb[8 + c] + comb[12 + c];
                let inv = 1.0f64 / (csum + hc_eps);
                for r in 0..4 {
                    comb[r * 4 + c] *= inv;
                }
            }
        }
        let mut out_comb = [0.0f32; 16];
        for (dst, &v) in out_comb.iter_mut().zip(comb.iter()) {
            *dst = f64_to_f32(v);
        }
        (out_pre, out_post, out_comb)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU exact-parity test for SM120 TC HC mixes and decode fused HC megakernel across all M regimes"
    )]
    #[test]
    fn test_hc_mixes_sm120_and_megakernel_parity() {
        const DIM: usize = 5120;
        const HC_MULT: usize = 4;
        const HC_DIM: usize = DIM * HC_MULT;
        const SINKHORN_ITERS: usize = 20;
        const NORM_EPS: f32 = 1e-6;
        const HC_EPS: f32 = 1e-4;
        const MAX_M: usize = 4096;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // Deterministic full-23-bit-mantissa FP32 hc_fn (exercises all 3 Ozaki BF16 terms!)
        let mut hc_fn = vec![0.0f32; 24 * HC_DIM];
        let mut st = 0x517C_C1B7_2722_0A95u64;
        for slot in &mut hc_fn {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let frac = f32::from(u16::try_from((st >> 48) & 0xFFFF).expect("16b")) * (1.0 / 65536.0)
                - 0.5;
            let fine = f32::from(u16::try_from((st >> 32) & 0xFFFF).expect("16b"))
                * (1.0 / 65536.0)
                * 1e-3;
            *slot = f32::midpoint(frac * 0.08, fine);
        }
        let hc_scale = [0.17f32, 0.23f32, 0.31f32];
        let mut hc_base = [0.0f32; 24];
        for (i, slot) in hc_base.iter_mut().enumerate() {
            *slot = (sh(i) - 12.0) * 0.05;
        }

        let mut x_hc = vec![0u16; MAX_M * HC_DIM];
        for (tok, row) in x_hc.as_chunks_mut::<HC_DIM>().0.iter_mut().enumerate() {
            let mut s = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(
                u64::try_from(tok).expect("tok fits u64").wrapping_mul(0xBF58_476D_1CE4_E5B9),
            );
            for slot in row.iter_mut() {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = f32::from(u16::try_from((s >> 48) & 0xFFFF).expect("16b")) * (1.0 / 65536.0)
                    - 0.5;
                *slot = bf16::from_f32(u * 2.5).to_bits();
            }
        }

        let d_x = DeviceBuf::from_slice(&x_hc, &stream).expect("upload x_hc");
        let d_fn = DeviceBuf::from_slice(&hc_fn, &stream).expect("upload hc_fn");
        let d_scale = DeviceBuf::from_slice(&hc_scale, &stream).expect("upload hc_scale");
        let d_base = DeviceBuf::from_slice(&hc_base, &stream).expect("upload hc_base");
        let mut d_pre = DeviceBuf::<f32>::alloc(MAX_M * 4).expect("alloc d_pre");
        let mut d_post = DeviceBuf::<f32>::alloc(MAX_M * 4).expect("alloc d_post");
        let mut d_comb = DeviceBuf::<f32>::alloc(MAX_M * 16).expect("alloc d_comb");

        // 1. Test ds_hc_mixes_sinkhorn_bf16 across fallback (<17), M_TILE=64 (17..127), and M_TILE=128 (>=128)
        let prefill_ms: &[usize] = &[1, 16, 17, 32, 64, 65, 127, 128, 129, 255, 512, 4096];
        for &m in prefill_ms {
            let m_i32 = i32::try_from(m).expect("m fits i32");
            check_cuda(
                // SAFETY: all device buffers have capacity >= MAX_M >= m for DIM=5120, HC_MULT=4.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        d_x.as_ptr(),
                        d_fn.as_ptr(),
                        d_scale.as_ptr(),
                        d_base.as_ptr(),
                        d_pre.as_mut_ptr(),
                        d_post.as_mut_ptr(),
                        d_comb.as_mut_ptr(),
                        m_i32,
                        i32::try_from(DIM).expect("dim fits i32"),
                        i32::try_from(HC_MULT).expect("hc_mult fits i32"),
                        i32::try_from(SINKHORN_ITERS).expect("iters fits i32"),
                        NORM_EPS,
                        HC_EPS,
                        stream.raw(),
                    )
                },
                "ds_hc_mixes_sinkhorn_bf16",
            )
            .expect("launch ds_hc_mixes_sinkhorn_bf16");
            stream.sync().expect("sync ds_hc_mixes_sinkhorn_bf16");

            let mut h_pre = vec![0.0f32; m * 4];
            let mut h_post = vec![0.0f32; m * 4];
            let mut h_comb = vec![0.0f32; m * 16];
            d_pre.copy_prefix_to_host(&mut h_pre, &stream).expect("copy pre");
            d_post.copy_prefix_to_host(&mut h_post, &stream).expect("copy post");
            d_comb.copy_prefix_to_host(&mut h_comb, &stream).expect("copy comb");
            stream.sync().expect("sync copies");

            let check_toks: Vec<usize> = if m <= 32 {
                (0..m).collect()
            } else {
                vec![0, 1, 15, 16, 31, 32, 63, 64, m / 2, m - 2, m - 1]
                    .into_iter()
                    .filter(|&t| t < m)
                    .collect()
            };
            let mut max_err = 0.0f32;
            for tok in check_toks {
                let (r_pre, r_post, r_comb) = hc_mixes_cpu_ref_tok(
                    &x_hc[tok * HC_DIM..(tok + 1) * HC_DIM],
                    &hc_fn,
                    &hc_scale,
                    &hc_base,
                    HC_DIM,
                    SINKHORN_ITERS,
                    f64::from(NORM_EPS),
                    f64::from(HC_EPS),
                );
                for i in 0..4 {
                    max_err = max_err.max((h_pre[tok * 4 + i] - r_pre[i]).abs());
                    max_err = max_err.max((h_post[tok * 4 + i] - r_post[i]).abs());
                }
                for i in 0..16 {
                    max_err = max_err.max((h_comb[tok * 16 + i] - r_comb[i]).abs());
                }
            }
            assert!(
                max_err < 1e-4,
                "ds_hc_mixes_sinkhorn_bf16 max_err={max_err:.3e} >= 1e-4 for m={m}"
            );
        }

        // 2. Test ds_hc_mixes_sinkhorn_fused_bf16 (MEGA_HC_SPLITS=7, warp-shuffle Sinkhorn, hoisted _32)
        for &m in &[1usize, 5, 6, 8, 9, 16, 24, 32] {
            let m_i32 = i32::try_from(m).expect("m fits i32");
            check_cuda(
                // SAFETY: all device buffers have capacity >= 32 >= m for HC_DIM=20480.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        d_x.as_ptr(),
                        d_fn.as_ptr(),
                        d_scale.as_ptr(),
                        d_base.as_ptr(),
                        d_pre.as_mut_ptr(),
                        d_post.as_mut_ptr(),
                        d_comb.as_mut_ptr(),
                        0,
                        m_i32,
                        NORM_EPS,
                        HC_EPS,
                        stream.raw(),
                    )
                },
                "ds_hc_mixes_sinkhorn_fused_bf16",
            )
            .expect("launch ds_hc_mixes_sinkhorn_fused_bf16");
            stream.sync().expect("sync ds_hc_mixes_sinkhorn_fused_bf16");

            let mut h_pre = vec![0.0f32; m * 4];
            let mut h_post = vec![0.0f32; m * 4];
            let mut h_comb = vec![0.0f32; m * 16];
            d_pre.copy_prefix_to_host(&mut h_pre, &stream).expect("copy pre");
            d_post.copy_prefix_to_host(&mut h_post, &stream).expect("copy post");
            d_comb.copy_prefix_to_host(&mut h_comb, &stream).expect("copy comb");
            stream.sync().expect("sync copies");

            let mut max_err = 0.0f32;
            for tok in 0..m {
                let (r_pre, r_post, r_comb) = hc_mixes_cpu_ref_tok(
                    &x_hc[tok * HC_DIM..(tok + 1) * HC_DIM],
                    &hc_fn,
                    &hc_scale,
                    &hc_base,
                    HC_DIM,
                    SINKHORN_ITERS,
                    f64::from(NORM_EPS),
                    f64::from(HC_EPS),
                );
                for i in 0..4 {
                    max_err = max_err.max((h_pre[tok * 4 + i] - r_pre[i]).abs());
                    max_err = max_err.max((h_post[tok * 4 + i] - r_post[i]).abs());
                }
                for i in 0..16 {
                    max_err = max_err.max((h_comb[tok * 16 + i] - r_comb[i]).abs());
                }
            }
            assert!(
                max_err < 1e-4,
                "ds_hc_mixes_sinkhorn_fused_bf16 max_err={max_err:.3e} >= 1e-4 for m={m}"
            );
        }
    }

    fn queue_zero_u16(buf: &mut DeviceBuf<u16>, stream: &CudaStream) -> Result<()> {
        let len = buf.len();
        check_cuda(
            // SAFETY: `buf` holds `len` BF16 elements (a multiple of 8) live for `stream`.
            unsafe { ffi::ds_zero_u16_strided(buf.as_mut_ptr(), len, len, 1, stream.raw()) },
            "ds_zero_u16_strided",
        )
    }

    fn trigger_injected_capture_panic() -> ! {
        panic!("injected capture panic");
    }

    fn assert_recapture_and_zero<const N: usize>(
        buf: &mut DeviceBuf<u16>,
        stream: &CudaStream,
    ) {
        let graph = CudaGraphExec::capture(stream, |st| queue_zero_u16(buf, st))
            .expect("subsequent capture after abort must succeed");
        graph
            .launch(stream)
            .expect("launch graph captured after abort");
        let mut host = [0u16; N];
        buf.copy_to_host(&mut host, stream)
            .expect("read back after recovery launch");
        assert_eq!(
            host, [0u16; N],
            "graph captured after abort must zero device buffer on launch"
        );
    }

    #[test]
    fn test_cuda_graph_capture_error_and_panic_recovery() {
        const LEN: usize = 64;
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // (a) Returning `Err` from `capture` after queuing a kernel must abort capture cleanly
        // without executing the kernel and allow a subsequent capture + launch on the same stream.
        let init_a = [0x1234u16; LEN];
        let mut buf = DeviceBuf::from_slice(&init_a, &stream).expect("upload init_a");
        stream.sync().expect("sync init_a");

        let err_res = CudaGraphExec::capture(&stream, |st| {
            queue_zero_u16(&mut buf, st)?;
            bail!("injected capture error");
        });
        assert!(
            err_res.is_err(),
            "capture must propagate Err returned by record()"
        );

        let mut host = [0u16; LEN];
        buf.copy_to_host(&mut host, &stream)
            .expect("stream must exit capture mode cleanly after Err");
        assert_eq!(
            host, init_a,
            "aborted capture after Err must not execute the queued kernel"
        );
        assert_recapture_and_zero::<LEN>(&mut buf, &stream);

        // (b) Panicking inside `capture` after queuing a kernel must unwind through `CaptureGuard`
        // so `stream` exits capture mode and supports a subsequent capture + launch.
        let init_b = [0x5678u16; LEN];
        buf.copy_from_host(&init_b, &stream).expect("upload init_b");
        stream.sync().expect("sync init_b");

        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            CudaGraphExec::capture(&stream, |st| {
                queue_zero_u16(&mut buf, st)?;
                trigger_injected_capture_panic()
            })
        }));
        assert!(
            panic_res.is_err(),
            "catch_unwind must observe the panic injected inside record()"
        );

        buf.copy_to_host(&mut host, &stream)
            .expect("stream must exit capture mode cleanly after panic unwind");
        assert_eq!(
            host, init_b,
            "aborted capture after panic must not execute the queued kernel"
        );
        assert_recapture_and_zero::<LEN>(&mut buf, &stream);

        // (c) A capture-invalidating CUDA call (`stream.sync()`) inside `capture` must return
        // `Err` and drain any sticky `cudaErrorStreamCaptureInvalidated` so an immediate normal
        // kernel launch + `stream.sync()` succeeds.
        let init_c = [0x9abcu16; LEN];
        buf.copy_from_host(&init_c, &stream).expect("upload init_c");
        stream.sync().expect("sync init_c");

        let inv_res = CudaGraphExec::capture(&stream, |st| {
            queue_zero_u16(&mut buf, st)?;
            st.sync()
        });
        assert!(
            inv_res.is_err(),
            "capture must return Err when record() invalidates stream capture via stream.sync()"
        );

        queue_zero_u16(&mut buf, &stream)
            .expect("normal kernel launch after invalidated capture must not see sticky error");
        stream
            .sync()
            .expect("stream.sync() after invalidated capture must succeed");
        buf.copy_to_host(&mut host, &stream)
            .expect("read back after invalidated-capture recovery launch");
        assert_eq!(
            host, [0u16; LEN],
            "normal kernel launch after invalidated capture must zero device buffer"
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies all 4 SM120 small-N BF16->F32 variants plus cuBLASLt dispatch across M=1..40 with exact CPU FP64 parity and bitwise determinism"
    )]
    #[test]
    fn test_wave2_bf16_small_n_gemm_f32_and_cublaslt_parity() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        let mut rng: u64 = 0x5741_5645_3203_0001;
        // (n, k, ms_to_test, test_direct_small_n)
        let shapes: &[(usize, usize, &[usize], bool)] = &[
            // 64t variant (K < 1024): e.g. wk / small-K projections
            (128, 512, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 24, 32], true),
            // 640t_5120 variant (K == 5120, N * ceil(M/8) <= 256): weights_proj
            (32, 5120, &[1, 5, 6, 7, 8, 9, 16, 24, 32], true),
            // 320t_5120 variant (K == 5120, N * ceil(M/8) > 256): comp_wkv / wgate
            (512, 5120, &[1, 6, 8, 9, 16, 24, 32], true),
            // 256t variant (K >= 1024, K != 5120)
            (64, 1024, &[1, 6, 8, 13, 32], true),
            // cuBLASLt TC fallback paths (M > 32 or N > 512)
            (128, 512, &[40], false),
            (640, 5120, &[6, 24], false),
        ];

        for &(n, k, ms, test_direct) in shapes {
            let max_m = ms.iter().copied().max().expect("ms non-empty");
            let scale = 1.0f32 / sh(k).sqrt();
            let a_bf16: Vec<u16> = (0..max_m * k)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.7).to_bits())
                .collect();
            let b_bf16: Vec<u16> = (0..n * k)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * scale).to_bits())
                .collect();

            let d_a = DeviceBuf::from_slice(&a_bf16, &stream).expect("upload a_bf16");
            let d_b = DeviceBuf::from_slice(&b_bf16, &stream).expect("upload b_bf16");
            let mut d_c1 = DeviceBuf::<f32>::alloc(max_m * n).expect("alloc c1");
            let mut d_c2 = DeviceBuf::<f32>::alloc(max_m * n).expect("alloc c2");

            // Precompute exact CPU FP64 reference over [max_m, n] from BF16 values.
            let mut ref_c = vec![0.0f32; max_m * n];
            for row in 0..max_m {
                let a_row = &a_bf16[row * k..(row + 1) * k];
                for col in 0..n {
                    let b_row = &b_bf16[col * k..(col + 1) * k];
                    let mut acc = 0.0f64;
                    for (&ab, &bb) in a_row.iter().zip(b_row.iter()) {
                        acc += f64::from(bf16::from_bits(ab).to_f32())
                            * f64::from(bf16::from_bits(bb).to_f32());
                    }
                    ref_c[row * n + col] = nar32(acc);
                }
            }

            for &m in ms {
                let elems = m * n;
                let mut h_c1 = vec![0.0f32; elems];
                let mut h_c2 = vec![0.0f32; elems];

                // 1. Direct small-N kernel check (all 4 variants)
                if test_direct {
                    check_cuda(
                        // SAFETY: `d_a`, `d_b`, `d_c1` are 256B-aligned device buffers covering `[m,k]`, `[n,k]`, `[m,n]`.
                        unsafe {
                            ffi::ds_bf16_small_n_gemm_f32(
                                d_a.as_ptr(),
                                d_b.as_ptr(),
                                d_c1.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                stream.raw(),
                            )
                        },
                        "ds_bf16_small_n_gemm_f32_1",
                    )
                    .expect("launch small_n_gemm #1");
                    check_cuda(
                        // SAFETY: `d_a`, `d_b`, `d_c2` are 256B-aligned device buffers covering `[m,k]`, `[n,k]`, `[m,n]`.
                        unsafe {
                            ffi::ds_bf16_small_n_gemm_f32(
                                d_a.as_ptr(),
                                d_b.as_ptr(),
                                d_c2.as_mut_ptr(),
                                d32(m),
                                d32(n),
                                d32(k),
                                stream.raw(),
                            )
                        },
                        "ds_bf16_small_n_gemm_f32_2",
                    )
                    .expect("launch small_n_gemm #2");
                    d_c1.copy_prefix_to_host(&mut h_c1, &stream).expect("d2h c1");
                    d_c2.copy_prefix_to_host(&mut h_c2, &stream).expect("d2h c2");
                    stream.sync().expect("sync small_n");

                    let mut max_err = 0.0f32;
                    for i in 0..elems {
                        assert_eq!(
                            h_c1[i].to_bits(),
                            h_c2[i].to_bits(),
                            "small_n_gemm non-deterministic at (m={m},n={n},k={k}) idx={i}"
                        );
                        max_err = max_err.max((h_c1[i] - ref_c[i]).abs());
                    }
                    assert!(
                        max_err < 2e-3,
                        "small_n_gemm max_err={max_err:.3e} >= 2e-3 for (m={m},n={n},k={k})"
                    );
                }

                // 2. Full `ds_cublaslt_bf16_gemm_f32` dispatch (routes to small-N or non-INPLACE cuBLASLt TC)
                check_cuda(
                    // SAFETY: `d_a`, `d_b`, `d_c1` cover `[m,k]`, `[n,k]`, `[m,n]` on `stream`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            d_a.as_ptr(),
                            d_b.as_ptr(),
                            d_c1.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            stream.raw(),
                        )
                    },
                    "ds_cublaslt_bf16_gemm_f32_1",
                )
                .expect("launch cublaslt_bf16_gemm_f32 #1");
                check_cuda(
                    // SAFETY: `d_a`, `d_b`, `d_c2` cover `[m,k]`, `[n,k]`, `[m,n]` on `stream`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            d_a.as_ptr(),
                            d_b.as_ptr(),
                            d_c2.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            stream.raw(),
                        )
                    },
                    "ds_cublaslt_bf16_gemm_f32_2",
                )
                .expect("launch cublaslt_bf16_gemm_f32 #2");
                d_c1.copy_prefix_to_host(&mut h_c1, &stream).expect("d2h lt c1");
                d_c2.copy_prefix_to_host(&mut h_c2, &stream).expect("d2h lt c2");
                stream.sync().expect("sync cublaslt_bf16_gemm_f32");

                let mut max_err = 0.0f32;
                for i in 0..elems {
                    assert_eq!(
                        h_c1[i].to_bits(),
                        h_c2[i].to_bits(),
                        "cublaslt_bf16_gemm_f32 non-deterministic at (m={m},n={n},k={k}) idx={i}"
                    );
                    max_err = max_err.max((h_c1[i] - ref_c[i]).abs());
                }
                assert!(
                    max_err < 2e-3,
                    "cublaslt_bf16_gemm_f32 max_err={max_err:.3e} >= 2e-3 for (m={m},n={n},k={k})"
                );
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies SM120 BF16 TC ffn_router_tc_megakernel<1/2> logits, top-6, weights, used_mask, uva_miss, group_ws >16 split, and CUDA-Graph replay"
    )]
    #[test]
    fn test_wave2_ffn_router_tc_megakernel_parity() {
        const MAX_M: usize = 32;
        const K: usize = 5120;
        const N_EXPERTS: usize = 384;
        const TOPK: usize = 6;
        const GROUP_WS_STRIDE: usize = 384;
        const MAX_TOKS_PER_GROUP: usize = 16;
        const GROUP_WS_LEN: usize = 1 + 2 * GROUP_WS_STRIDE + GROUP_WS_STRIDE * MAX_TOKS_PER_GROUP;
        const ROUTE_SCALE: f32 = 2.5;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        let mut rng: u64 = 0x5741_5645_3207_0002;
        let inv_sqrt_k = 1.0f32 / sh(K).sqrt();
        let h_norm_bf16: Vec<u16> = (0..MAX_M * K)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.6).to_bits())
            .collect();
        let gate_w_bf16: Vec<u16> = (0..N_EXPERTS * K)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * inv_sqrt_k).to_bits())
            .collect();

        // Give experts 10 (HBM), 25 (UVA), and 77 (HBM) strong distinct biases so all 32 tokens
        // select them and trigger the `cnt > 16` 2-group split for both HBM and UVA paths;
        // spread remaining biases well apart to avoid boundary sensitivity to 1e-4 FP32 rounding.
        let mut gate_bias = vec![0.0f32; N_EXPERTS];
        for (e, dst) in gate_bias.iter_mut().enumerate() {
            *dst = match e {
                10 => 6.0,
                25 => 5.5,
                77 => 5.0,
                _ => -0.5 + 0.002 * sh(e) + 0.3 * vis_rng_gauss(&mut rng),
            };
        }

        // Build expert descriptor table: experts 380..384 unloaded (w1 == null),
        // experts {25, 42, 99, 150, 211, 300} in UVA (is_hbm = 0), rest in HBM (is_hbm = 1).
        let dummy_plane = DeviceBuf::<u8>::alloc(64).expect("alloc dummy expert plane");
        let uva_set: [usize; 6] = [25, 42, 99, 150, 211, 300];
        let mut experts_host = Vec::with_capacity(N_EXPERTS);
        let mut hbm_mask_host = [0u64; 6];
        for e in 0..N_EXPERTS {
            let loaded = e < 380;
            let is_uva = uva_set.contains(&e);
            let is_hbm = i32::from(loaded && !is_uva);
            if is_hbm != 0 {
                hbm_mask_host[e / 64] |= 1u64 << (e % 64);
            }
            experts_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: if loaded { dummy_plane.as_ptr() } else { std::ptr::null() },
                w1_scale: dummy_plane.as_ptr(),
                w2: dummy_plane.as_ptr(),
                w2_scale: dummy_plane.as_ptr(),
                w3: dummy_plane.as_ptr(),
                w3_scale: dummy_plane.as_ptr(),
                is_hbm,
            });
        }

        let d_h = DeviceBuf::from_slice(&h_norm_bf16, &stream).expect("upload h_norm");
        let d_w = DeviceBuf::from_slice(&gate_w_bf16, &stream).expect("upload gate_w");
        let d_b = DeviceBuf::from_slice(&gate_bias, &stream).expect("upload gate_bias");
        let d_experts = DeviceBuf::from_slice(&experts_host, &stream).expect("upload experts");
        let d_hbm_mask = DeviceBuf::from_slice(&hbm_mask_host, &stream).expect("upload hbm_mask");
        let mut d_uva_miss = DeviceBuf::<i32>::alloc(8).expect("alloc uva_miss");
        let mut d_used_mask = DeviceBuf::<u64>::alloc(6).expect("alloc used_mask");
        let mut d_logits = DeviceBuf::<f32>::alloc(MAX_M * N_EXPERTS).expect("alloc logits");
        let mut d_weights = DeviceBuf::<f32>::alloc(MAX_M * TOPK).expect("alloc weights");
        let mut d_indices = DeviceBuf::<i32>::alloc(MAX_M * TOPK).expect("alloc indices");
        let mut d_group_ws = DeviceBuf::<i32>::alloc(GROUP_WS_LEN).expect("alloc group_ws");

        // Exact CPU FP64 logits reference for all 32 tokens x 384 experts.
        let mut ref_logits = vec![0.0f32; MAX_M * N_EXPERTS];
        for tok in 0..MAX_M {
            let h_row = &h_norm_bf16[tok * K..(tok + 1) * K];
            for e in 0..N_EXPERTS {
                let w_row = &gate_w_bf16[e * K..(e + 1) * K];
                let mut acc = 0.0f64;
                for (&hb, &wb) in h_row.iter().zip(w_row.iter()) {
                    acc += f64::from(bf16::from_bits(hb).to_f32())
                        * f64::from(bf16::from_bits(wb).to_f32());
                }
                ref_logits[tok * N_EXPERTS + e] = nar32(acc);
            }
        }

        let check_router_outputs = |m: usize,
                                    got_logits: &[f32],
                                    got_idx: &[i32],
                                    got_w: &[f32],
                                    got_used: &[u64; 6],
                                    got_uva: &[i32; 8],
                                    got_gws: &[i32]| {
            let mut max_logit_err = 0.0f32;
            for tok in 0..m {
                for e in 0..N_EXPERTS {
                    let g = got_logits[tok * N_EXPERTS + e];
                    let r = ref_logits[tok * N_EXPERTS + e];
                    assert!(g.is_finite(), "router logit non-finite at m={m} tok={tok} e={e}");
                    max_logit_err = max_logit_err.max((g - r).abs());
                }
            }
            assert!(
                max_logit_err < 2e-3,
                "ffn_router_tc_megakernel max_logit_err={max_logit_err:.3e} >= 2e-3 for m={m}"
            );

            // Compute exact top-6 from the GPU's own logits (verifies epilogue bit-exactness
            // independent of sub-1e-3 MMA rounding) AND verify top-6 vs CPU reference when well-separated.
            let mut exp_used = [0u64; 6];
            let mut exp_pairs: Vec<(usize, usize, usize)> = Vec::new(); // (expert, tok, slot)
            for tok in 0..m {
                let mut scored: Vec<(f32, f32, usize)> = (0..N_EXPERTS)
                    .map(|e| {
                        let lg = got_logits[tok * N_EXPERTS + e];
                        let sc = if lg > 20.0 {
                            lg.sqrt()
                        } else if lg <= -210.0 {
                            0.0
                        } else {
                            lg.exp().ln_1p().sqrt()
                        };
                        (sc + gate_bias[e], sc, e)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                let sum_w: f32 = scored.iter().take(TOPK).map(|x| x.1).sum();
                let inv = ROUTE_SCALE / (sum_w + 1e-20f32);
                for (slot, &(_, sc, e)) in scored.iter().take(TOPK).enumerate() {
                    let g_e = got_idx[tok * TOPK + slot];
                    let g_w = got_w[tok * TOPK + slot];
                    assert_eq!(
                        g_e,
                        d32(e),
                        "router top-6 expert mismatch m={m} tok={tok} slot={slot}"
                    );
                    assert!(
                        (g_w - sc * inv).abs() < 1e-5,
                        "router weight mismatch m={m} tok={tok} slot={slot}: got={g_w} exp={}",
                        sc * inv
                    );
                    exp_used[e / 64] |= 1u64 << (e % 64);
                    if !experts_host[e].w1.is_null() {
                        exp_pairs.push((e, tok, slot));
                    }
                }
            }
            assert_eq!(
                got_used, &exp_used,
                "used_mask_out mismatch for m={m}"
            );

            // Verify group_ws bijection, group size <= 16, >16 split, and unloaded exclusion.
            let num_u = uz(got_gws[0]);
            let u_exp = &got_gws[1..=GROUP_WS_STRIDE];
            let u_cnt = &got_gws[(1 + GROUP_WS_STRIDE)..=(2 * GROUP_WS_STRIDE)];
            let u_pairs = &got_gws[1 + 2 * GROUP_WS_STRIDE..];

            let mut got_pairs: Vec<(usize, usize, usize)> = Vec::new();
            let mut per_expert_groups = [0usize; N_EXPERTS];
            for g in 0..num_u {
                let e = uz(u_exp[g]);
                let cnt = uz(u_cnt[g]);
                assert!(e < N_EXPERTS, "group_ws expert out of range: e={e}");
                assert!(
                    !experts_host[e].w1.is_null(),
                    "group_ws included unloaded expert e={e}"
                );
                assert!(
                    (1..=MAX_TOKS_PER_GROUP).contains(&cnt),
                    "group_ws cnt={cnt} out of [1, {MAX_TOKS_PER_GROUP}] for m={m} g={g}"
                );
                per_expert_groups[e] += 1;
                for p in 0..cnt {
                    let packed = uz(u_pairs[g * MAX_TOKS_PER_GROUP + p]);
                    let tok = packed >> 8;
                    let slot = packed & 0xFF;
                    got_pairs.push((e, tok, slot));
                }
            }
            exp_pairs.sort_unstable();
            got_pairs.sort_unstable();
            assert_eq!(
                got_pairs, exp_pairs,
                "group_ws (expert, tok, slot) bijection failed for m={m}"
            );
            if m > MAX_TOKS_PER_GROUP {
                assert_eq!(
                    per_expert_groups[10], 2,
                    "hot HBM expert 10 must split into 2 groups at m={m}"
                );
                assert_eq!(
                    per_expert_groups[25], 2,
                    "hot UVA expert 25 must split into 2 groups at m={m}"
                );
            }

            // Verify uva_miss_out entries are valid, deduplicated (at m>=8) UVA experts (or -1).
            let mut saw_hot_uva25 = false;
            let mut seen_uva: Vec<usize> = Vec::new();
            for &u in got_uva {
                if u >= 0 {
                    let ue = uz(u);
                    assert!(
                        uva_set.contains(&ue),
                        "uva_miss_out listed non-UVA expert {ue} at m={m}"
                    );
                    if m >= 8 {
                        assert!(
                            !seen_uva.contains(&ue),
                            "uva_miss_out emitted duplicate UVA expert {ue} at m={m}: {got_uva:?}"
                        );
                        seen_uva.push(ue);
                    }
                    if ue == 25 {
                        saw_hot_uva25 = true;
                    }
                }
            }
            assert!(
                saw_hot_uva25,
                "uva_miss_out must contain hot UVA expert 25 at m={m}"
            );
        };

        let cases: &[usize] = &[1, 5, 6, 7, 8, 15, 16, 17, 24, 31, 32];
        for (ci, &m) in cases.iter().enumerate() {
            let mask_ptr = if (ci & 1) == 0 {
                d_hbm_mask.as_ptr()
            } else {
                std::ptr::null()
            };
            check_cuda(
                // SAFETY: all device buffers are 256B-aligned and sized for `MAX_M >= m`.
                unsafe {
                    ffi::ds_ffn_router_hc_megakernel(
                        d_h.as_ptr(),
                        d_w.as_ptr(),
                        d_b.as_ptr(),
                        d_experts.as_ptr(),
                        mask_ptr,
                        d_uva_miss.as_mut_ptr(),
                        d_used_mask.as_mut_ptr(),
                        d_logits.as_mut_ptr(),
                        d_weights.as_mut_ptr(),
                        d_indices.as_mut_ptr(),
                        d_group_ws.as_mut_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        d32(ci % 4),
                        d32(m),
                        ROUTE_SCALE,
                        1e-6,
                        1e-6,
                        stream.raw(),
                    )
                },
                "ffn_router_tc_megakernel",
            )
            .expect("launch ffn_router_tc_megakernel");

            let mut got_logits = vec![0.0f32; m * N_EXPERTS];
            let mut got_idx = vec![0i32; m * TOPK];
            let mut got_w = vec![0.0f32; m * TOPK];
            let mut got_used = [0u64; 6];
            let mut got_uva = [0i32; 8];
            let mut got_gws = vec![0i32; GROUP_WS_LEN];
            d_logits.copy_prefix_to_host(&mut got_logits, &stream).expect("d2h logits");
            d_indices.copy_prefix_to_host(&mut got_idx, &stream).expect("d2h idx");
            d_weights.copy_prefix_to_host(&mut got_w, &stream).expect("d2h weights");
            d_used_mask.copy_to_host(&mut got_used, &stream).expect("d2h used_mask");
            d_uva_miss.copy_to_host(&mut got_uva, &stream).expect("d2h uva_miss");
            d_group_ws.copy_to_host(&mut got_gws, &stream).expect("d2h gws");
            stream.sync().expect("sync router");

            check_router_outputs(m, &got_logits, &got_idx, &got_w, &got_used, &got_uva, &got_gws);

            // Capture & replay CUDA Graph 3x across all dispatch tiers:
            //   m=6  -> direct-store `ffn_router_hc_megakernel<6>` (sync->gate_done)
            //   m=16 -> `ffn_router_tc_gemm_kernel<1>` + `moe_gate_topk_group_1024_kernel` (sync->tile_done)
            //   m=24, 32 -> `ffn_router_tc_gemm_kernel<2>` + `moe_gate_topk_group_1024_kernel`
            // Also verify null `uva_miss_out`/`used_mask_out` (W3-5 TP=4 production path!) and
            // mixed-m `layer_id=0` sync reset safety.
            if m == 6 || m == 16 || m == 24 || m == 32 {
                let graph = CudaGraphExec::capture(&stream, |st| {
                    check_cuda(
                        // SAFETY: persistent device buffers live across graph capture + replays.
                        unsafe {
                            ffi::ds_ffn_router_hc_megakernel(
                                d_h.as_ptr(),
                                d_w.as_ptr(),
                                d_b.as_ptr(),
                                d_experts.as_ptr(),
                                d_hbm_mask.as_ptr(),
                                d_uva_miss.as_mut_ptr(),
                                d_used_mask.as_mut_ptr(),
                                d_logits.as_mut_ptr(),
                                d_weights.as_mut_ptr(),
                                d_indices.as_mut_ptr(),
                                d_group_ws.as_mut_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                0,
                                d32(m),
                                ROUTE_SCALE,
                                1e-6,
                                1e-6,
                                st.raw(),
                            )
                        },
                        "ffn_router_tc_graph",
                    )
                })
                .expect("capture ffn_router_tc_megakernel graph");

                for rep in 0..3usize {
                    graph.launch(&stream).expect("replay ffn_router_tc graph");
                    let mut replay_logits = vec![0.0f32; m * N_EXPERTS];
                    let mut replay_idx = vec![0i32; m * TOPK];
                    let mut replay_w = vec![0.0f32; m * TOPK];
                    let mut replay_used = [0u64; 6];
                    let mut replay_uva = [0i32; 8];
                    let mut replay_gws = vec![0i32; GROUP_WS_LEN];
                    d_logits.copy_prefix_to_host(&mut replay_logits, &stream).expect("d2h replay logits");
                    d_indices.copy_prefix_to_host(&mut replay_idx, &stream).expect("d2h replay idx");
                    d_weights.copy_prefix_to_host(&mut replay_w, &stream).expect("d2h replay w");
                    d_used_mask.copy_to_host(&mut replay_used, &stream).expect("d2h replay used");
                    d_uva_miss.copy_to_host(&mut replay_uva, &stream).expect("d2h replay uva");
                    d_group_ws.copy_to_host(&mut replay_gws, &stream).expect("d2h replay gws");
                    stream.sync().expect("sync router replay");
                    for i in 0..replay_logits.len() {
                        assert_eq!(
                            replay_logits[i].to_bits(),
                            got_logits[i].to_bits(),
                            "router TC graph replay {rep} logits diverged at m={m} i={i}"
                        );
                    }
                    assert_eq!(
                        replay_idx, got_idx,
                        "router TC graph replay {rep} indices diverged at m={m}"
                    );
                    for i in 0..replay_w.len() {
                        assert_eq!(
                            replay_w[i].to_bits(),
                            got_w[i].to_bits(),
                            "router TC graph replay {rep} weights diverged at m={m} i={i}"
                        );
                    }
                    check_router_outputs(
                        m,
                        &replay_logits,
                        &replay_idx,
                        &replay_w,
                        &replay_used,
                        &replay_uva,
                        &replay_gws,
                    );
                }

                // Verify null `uva_miss_out` + null `used_mask_out` (W3-5 TP=4 production path!)
                check_cuda(
                    // SAFETY: null `uva_miss_out` / `used_mask_out` are explicitly guarded by the kernel.
                    unsafe {
                        ffi::ds_ffn_router_hc_megakernel(
                            d_h.as_ptr(),
                            d_w.as_ptr(),
                            d_b.as_ptr(),
                            d_experts.as_ptr(),
                            d_hbm_mask.as_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            d_logits.as_mut_ptr(),
                            d_weights.as_mut_ptr(),
                            d_indices.as_mut_ptr(),
                            d_group_ws.as_mut_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            0,
                            d32(m),
                            ROUTE_SCALE,
                            1e-6,
                            1e-6,
                            stream.raw(),
                        )
                    },
                    "ffn_router_tc_null_meta",
                )
                .expect("launch ffn_router_tc_megakernel with null meta outs");
                let mut null_idx = vec![0i32; m * TOPK];
                d_indices.copy_prefix_to_host(&mut null_idx, &stream).expect("d2h null_meta idx");
                stream.sync().expect("sync null_meta");
                assert_eq!(null_idx, got_idx, "null-meta router indices diverged at m={m}");
            }
        }
        // Final mixed-m transition back to m=6 on layer_id=0 to prove DsRouterHcSync clean reset.
        check_cuda(
            // SAFETY: valid device buffers covering m=6 on layer_id=0.
            unsafe {
                ffi::ds_ffn_router_hc_megakernel(
                    d_h.as_ptr(),
                    d_w.as_ptr(),
                    d_b.as_ptr(),
                    d_experts.as_ptr(),
                    d_hbm_mask.as_ptr(),
                    d_uva_miss.as_mut_ptr(),
                    d_used_mask.as_mut_ptr(),
                    d_logits.as_mut_ptr(),
                    d_weights.as_mut_ptr(),
                    d_indices.as_mut_ptr(),
                    d_group_ws.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    6,
                    ROUTE_SCALE,
                    1e-6,
                    1e-6,
                    stream.raw(),
                )
            },
            "ffn_router_mixed_m6_tail",
        )
        .expect("mixed-m tail launch");
        let mut tail_logits = vec![0.0f32; 6 * N_EXPERTS];
        let mut tail_idx = vec![0i32; 6 * TOPK];
        let mut tail_w = vec![0.0f32; 6 * TOPK];
        let mut tail_used = [0u64; 6];
        let mut tail_uva = [0i32; 8];
        let mut tail_gws = vec![0i32; GROUP_WS_LEN];
        d_logits.copy_prefix_to_host(&mut tail_logits, &stream).expect("d2h tail logits");
        d_indices.copy_prefix_to_host(&mut tail_idx, &stream).expect("d2h tail idx");
        d_weights.copy_prefix_to_host(&mut tail_w, &stream).expect("d2h tail w");
        d_used_mask.copy_to_host(&mut tail_used, &stream).expect("d2h tail used");
        d_uva_miss.copy_to_host(&mut tail_uva, &stream).expect("d2h tail uva");
        d_group_ws.copy_to_host(&mut tail_gws, &stream).expect("d2h tail gws");
        stream.sync().expect("sync mixed-m tail");
        check_router_outputs(6, &tail_logits, &tail_idx, &tail_w, &tail_used, &tail_uva, &tail_gws);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 2 split Radix-12 (>32768 + mixed <=32768 + ties + CUDA-Graph self-clean), fused Radix-12 cand_mode=1, and Q_TILE=20 KEY_TILE=64 prefill scorer"
    )]
    #[test]
    fn test_wave2_indexer_split_radix12_qt20_and_cand_select_parity() {
        const HEADS: usize = 32;
        const DIM: usize = 128;
        const WINDOW: usize = 16;
        const RING: usize = 16;
        const RATIO: usize = 1;
        const LARGE_COMP: usize = 40_960; // > IDX_SPLIT_MIN_CLEN (32768)
        const LARGE_TOPK: usize = 2048;
        const CAND_BLK_SIZE: usize = 8;
        const CAND_MAX_BLKS: usize = LARGE_COMP / CAND_BLK_SIZE; // 5120
        const CAND_TOPK_BLKS: usize = 1024;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // Helper implementing GPU-identical ordered IEEE-754 float key (DESC) + tie-break orig_t (ASC).
        let score_to_key = |v: f32| -> u32 {
            let bits = v.to_bits();
            let is_nan = (bits & 0x7FFF_FFFFu32) > 0x7F80_0000u32;
            let b = if is_nan { 0xFF80_0000u32 } else { bits };
            let mask = if (b & 0x8000_0000u32) != 0 {
                0xFFFF_FFFFu32
            } else {
                0x8000_0000u32
            };
            b ^ mask
        };
        let cpu_topk_from_scores = |scores: &[f32], pos: i32, topk: usize| -> Vec<i32> {
            let clen = scores.len();
            let mut row = vec![-1i32; WINDOW + topk];
            let p_u = uz(pos.max(0));
            for (w, dst) in row.iter_mut().enumerate().take(WINDOW) {
                if pos >= 0 && w <= p_u {
                    *dst = d32((p_u - w) % RING);
                }
            }
            if clen <= topk {
                for t in 0..clen {
                    row[WINDOW + t] = d32(RING + t);
                }
            } else {
                let mut pairs: Vec<(u32, usize)> = scores
                    .iter()
                    .enumerate()
                    .map(|(t, &s)| (score_to_key(s), t))
                    .collect();
                pairs.select_nth_unstable_by(topk - 1, |a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                let mut picked: Vec<usize> = pairs[..topk].iter().map(|p| p.1).collect();
                picked.sort_unstable();
                for (i, t) in picked.into_iter().enumerate() {
                    row[WINDOW + i] = d32(RING + t);
                }
            }
            row
        };

        // --- Part 1: Multi-CTA Split Radix-12 (`max_comp_len = 40960 > 32768`, `n_tokens = 6`)
        // including mixed >32768 / <=32768 / exact 32769 boundary / all-equal ties / <=topk,
        // repeated 3x + CUDA-Graph capture + 2 replays + fused Radix-12 cand_mode=1! ---
        {
            const N_TOKS: usize = 6;
            let mut rng: u64 = 0x5741_5645_3202_0001;
            let mut k_fp4 = vec![0u8; LARGE_COMP * (DIM / 2)];
            let mut k_sf = vec![127u8; LARGE_COMP * (DIM / 32)];
            for t in 0..LARGE_COMP {
                // Fast deterministic varied FP4 nibbles & UE8M0 scales across 40,960 keys.
                let mut s = (u64::try_from(t).expect("t fits u64").wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0x1234_5678_9ABC_DEF0;
                for b in 0..(DIM / 2) {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    k_fp4[t * 64 + b] = u8::try_from((s >> 56) & 0xFF).expect("byte fits u8");
                }
                for blk in 0..4usize {
                    k_sf[t * 4 + blk] = 125u8 + u8::try_from((t + blk) & 3).expect("mod 4 fits u8");
                }
            }
            let mut q_bf16 = vec![0u16; N_TOKS * HEADS * DIM];
            let mut w_f32 = vec![0.0f32; N_TOKS * HEADS];
            for tok in 0..N_TOKS {
                if tok == 3 {
                    // All-zero query -> all scores identically 0.0 -> stresses tie-break ascending order!
                    continue;
                }
                for h in 0..HEADS {
                    w_f32[tok * HEADS + h] = 0.25 + 0.1 * vis_rng_gauss(&mut rng);
                    for d in 0..DIM {
                        q_bf16[(tok * HEADS + h) * DIM + d] =
                            bf16::from_f32(vis_rng_gauss(&mut rng) * 0.8).to_bits();
                    }
                }
            }
            // Mixed lengths inside one split batch:
            // tok 0: 40960 (>32768 split), tok 1: 35001 (>32768 split), tok 2: 10001 (<=32768 single-CTA!),
            // tok 3: 40960 (all-0 ties split), tok 4: 513 (<=2048 trivial), tok 5: 32769 (exact boundary!)
            let pos_host: [i32; N_TOKS] = [40_959, 35_000, 10_000, 40_959, 512, 32_768];
            let slots_host = [0i32; N_TOKS];

            let d_k_fp4 = DeviceBuf::from_slice(&k_fp4, &stream).expect("upload large k_fp4");
            let d_k_sf = DeviceBuf::from_slice(&k_sf, &stream).expect("upload large k_sf");
            let d_q = DeviceBuf::from_slice(&q_bf16, &stream).expect("upload large q");
            let d_w = DeviceBuf::from_slice(&w_f32, &stream).expect("upload large w");
            let d_pos = DeviceBuf::from_slice(&pos_host, &stream).expect("upload large pos");
            let d_slots = DeviceBuf::from_slice(&slots_host, &stream).expect("upload large slots");
            let mut d_scores =
                DeviceBuf::<f32>::alloc(N_TOKS * LARGE_COMP).expect("alloc large scores");
            let mut d_blk_scores =
                DeviceBuf::<f32>::alloc(N_TOKS * CAND_MAX_BLKS).expect("alloc blk_scores");
            let mut d_cand_blks =
                DeviceBuf::<i32>::alloc(N_TOKS * CAND_TOPK_BLKS).expect("alloc cand_blks");
            let row_stride = WINDOW + LARGE_TOPK;
            let mut d_topk =
                DeviceBuf::<i32>::alloc(N_TOKS * row_stride).expect("alloc large topk");

            // 1a. cand_mode = 0: run 3x back-to-back eager + verify against exact CPU Top-K on GPU scores.
            let mut baseline_topk = vec![0i32; N_TOKS * row_stride];
            let mut got_scores = vec![0.0f32; N_TOKS * LARGE_COMP];
            for run in 0..3usize {
                check_cuda(
                    // SAFETY: all device buffers sized for `N_TOKS=6, LARGE_COMP=40960`.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                            d_q.as_ptr(),
                            d_w.as_ptr(),
                            d_k_fp4.as_ptr(),
                            d_k_sf.as_ptr(),
                            d_pos.as_ptr(),
                            d_slots.as_ptr(),
                            d_scores.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            d_topk.as_mut_ptr(),
                            d32(N_TOKS),
                            d32(WINDOW),
                            d32(RING),
                            d32(LARGE_TOPK),
                            d32(RATIO),
                            d32(LARGE_COMP),
                            0,
                            0,
                            0,
                            0,
                            d32(HEADS),
                            d32(DIM),
                            stream.raw(),
                        )
                    },
                    "indexer_split_radix12_mode0",
                )
                .expect("launch split radix12 mode 0");
                let mut cur_topk = vec![0i32; N_TOKS * row_stride];
                d_topk.copy_to_host(&mut cur_topk, &stream).expect("d2h split topk");
                if run == 0 {
                    d_scores.copy_to_host(&mut got_scores, &stream).expect("d2h split scores");
                    stream.sync().expect("sync split mode 0 run 0");
                    baseline_topk.copy_from_slice(&cur_topk);
                    for tok in 0..N_TOKS {
                        let clen = uz(pos_host[tok]) + 1;
                        let exp = cpu_topk_from_scores(
                            &got_scores[tok * LARGE_COMP..tok * LARGE_COMP + clen],
                            pos_host[tok],
                            LARGE_TOPK,
                        );
                        assert_eq!(
                            &cur_topk[tok * row_stride..(tok + 1) * row_stride],
                            exp.as_slice(),
                            "split Radix-12 mode=0 topk mismatch at tok={tok} clen={clen}"
                        );
                    }
                } else {
                    stream.sync().expect("sync split mode 0 repeat");
                    assert_eq!(
                        cur_topk, baseline_topk,
                        "split Radix-12 mode=0 run {run} diverged (stale workspace state!)"
                    );
                }
            }

            // 1b. CUDA-Graph capture + 2 replays of split Radix-12 (verifies self-cleaning inside graph!)
            let graph = CudaGraphExec::capture(&stream, |st| {
                check_cuda(
                    // SAFETY: device buffers remain live for graph capture and replay.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                            d_q.as_ptr(),
                            d_w.as_ptr(),
                            d_k_fp4.as_ptr(),
                            d_k_sf.as_ptr(),
                            d_pos.as_ptr(),
                            d_slots.as_ptr(),
                            d_scores.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            d_topk.as_mut_ptr(),
                            d32(N_TOKS),
                            d32(WINDOW),
                            d32(RING),
                            d32(LARGE_TOPK),
                            d32(RATIO),
                            d32(LARGE_COMP),
                            0,
                            0,
                            0,
                            0,
                            d32(HEADS),
                            d32(DIM),
                            st.raw(),
                        )
                    },
                    "indexer_split_radix12_graph",
                )
            })
            .expect("capture split radix12 graph");
            for rep in 0..2usize {
                graph.launch(&stream).expect("replay split radix12 graph");
                let mut rep_topk = vec![0i32; N_TOKS * row_stride];
                d_topk.copy_to_host(&mut rep_topk, &stream).expect("d2h split graph topk");
                stream.sync().expect("sync split graph replay");
                assert_eq!(
                    rep_topk, baseline_topk,
                    "split Radix-12 CUDA-Graph replay {rep} diverged from eager baseline"
                );
            }

            // 1c. Fused Radix-12 candidate block selection (`cand_mode = 1`, split >32768 + mixed <=32768)
            check_cuda(
                // SAFETY: all device buffers sized for `N_TOKS=6, LARGE_COMP=40960, CAND_MAX_BLKS=5120`.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                        d_q.as_ptr(),
                        d_w.as_ptr(),
                        d_k_fp4.as_ptr(),
                        d_k_sf.as_ptr(),
                        d_pos.as_ptr(),
                        d_slots.as_ptr(),
                        d_scores.as_mut_ptr(),
                        d_blk_scores.as_mut_ptr(),
                        d_cand_blks.as_mut_ptr(),
                        d_topk.as_mut_ptr(),
                        d32(N_TOKS),
                        d32(WINDOW),
                        d32(RING),
                        d32(LARGE_TOPK),
                        d32(RATIO),
                        d32(LARGE_COMP),
                        d32(CAND_MAX_BLKS),
                        d32(CAND_TOPK_BLKS),
                        d32(CAND_BLK_SIZE),
                        1,
                        d32(HEADS),
                        d32(DIM),
                        stream.raw(),
                    )
                },
                "indexer_cand_mode1_split",
            )
            .expect("launch cand_mode=1 split");
            let mut got_cands = vec![0i32; N_TOKS * CAND_TOPK_BLKS];
            d_cand_blks.copy_to_host(&mut got_cands, &stream).expect("d2h cand_blks");
            stream.sync().expect("sync cand_mode=1 split");

            for tok in 0..N_TOKS {
                let clen = uz(pos_host[tok]) + 1;
                let num_blks = clen.div_ceil(CAND_BLK_SIZE);
                if num_blks <= CAND_TOPK_BLKS {
                    continue;
                }
                let sc_row = &got_scores[tok * LARGE_COMP..tok * LARGE_COMP + clen];
                let last_blk = (clen - 1) / CAND_BLK_SIZE;
                let mut blk_pairs: Vec<(u32, usize)> = (0..num_blks)
                    .map(|b| {
                        let bmax = if b == last_blk {
                            f32::INFINITY
                        } else {
                            let start = b * CAND_BLK_SIZE;
                            let end = (start + CAND_BLK_SIZE).min(clen);
                            sc_row[start..end]
                                .iter()
                                .copied()
                                .fold(f32::NEG_INFINITY, f32::max)
                        };
                        (score_to_key(bmax), b)
                    })
                    .collect();
                blk_pairs.select_nth_unstable_by(CAND_TOPK_BLKS - 1, |a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                let mut exp_blks: Vec<i32> = blk_pairs[..CAND_TOPK_BLKS]
                    .iter()
                    .map(|p| d32(p.1))
                    .collect();
                exp_blks.sort_unstable();
                assert_eq!(
                    &got_cands[tok * CAND_TOPK_BLKS..(tok + 1) * CAND_TOPK_BLKS],
                    exp_blks.as_slice(),
                    "split fused Radix-12 cand_mode=1 block selection mismatch at tok={tok}"
                );
            }
        }

        // --- Part 2: Prefill `Q_TILE = 20, KEY_TILE = 64` 4-stage `cp.async` scorer (`n_tokens = 80`) ---
        {
            const N_PREFILL: usize = 80; // 4 tiles of Q_TILE=20!
            const COMP_LEN: usize = 320; // 5 tiles of KEY_TILE=64!
            const PRE_TOPK: usize = 64;
            let mut rng: u64 = 0x5741_5645_3202_0020;

            let mut k_fp4 = vec![0u8; COMP_LEN * (DIM / 2)];
            let mut k_sf = vec![127u8; COMP_LEN * (DIM / 32)];
            let mut k_deq = vec![0.0f32; COMP_LEN * DIM];
            let mut tmp_bf16 = [0u16; DIM];
            for t in 0..COMP_LEN {
                for dst in &mut tmp_bf16 {
                    *dst = bf16::from_f32(vis_rng_gauss(&mut rng) * 0.9).to_bits();
                }
                let (fp4, sf) = ref_quant_mxfp4_bf16_row(&tmp_bf16);
                let deq = ref_dequant_mxfp4_row(&fp4, &sf);
                k_fp4[t * 64..(t + 1) * 64].copy_from_slice(&fp4);
                k_sf[t * 4..(t + 1) * 4].copy_from_slice(&sf);
                k_deq[t * DIM..(t + 1) * DIM].copy_from_slice(&deq);
            }
            let q_bf16: Vec<u16> = (0..N_PREFILL * HEADS * DIM)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.7).to_bits())
                .collect();
            let w_f32: Vec<f32> = (0..N_PREFILL * HEADS)
                .map(|_| 0.2 + 0.15 * vis_rng_gauss(&mut rng))
                .collect();
            let pos_host: Vec<i32> = (0..N_PREFILL)
                .map(|tok| d32((COMP_LEN - N_PREFILL) + tok))
                .collect();
            let slots_host = vec![0i32; N_PREFILL];

            let d_k_fp4 = DeviceBuf::from_slice(&k_fp4, &stream).expect("upload qt20 k_fp4");
            let d_k_sf = DeviceBuf::from_slice(&k_sf, &stream).expect("upload qt20 k_sf");
            let d_q = DeviceBuf::from_slice(&q_bf16, &stream).expect("upload qt20 q");
            let d_w = DeviceBuf::from_slice(&w_f32, &stream).expect("upload qt20 w");
            let d_pos = DeviceBuf::from_slice(&pos_host, &stream).expect("upload qt20 pos");
            let d_slots = DeviceBuf::from_slice(&slots_host, &stream).expect("upload qt20 slots");
            let mut d_scores =
                DeviceBuf::<f32>::alloc(N_PREFILL * COMP_LEN).expect("alloc qt20 scores");
            let row_stride = WINDOW + PRE_TOPK;
            let mut d_topk =
                DeviceBuf::<i32>::alloc(N_PREFILL * row_stride).expect("alloc qt20 topk");

            check_cuda(
                // SAFETY: all device buffers sized for `N_PREFILL=80, COMP_LEN=320`.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                        d_q.as_ptr(),
                        d_w.as_ptr(),
                        d_k_fp4.as_ptr(),
                        d_k_sf.as_ptr(),
                        d_pos.as_ptr(),
                        d_slots.as_ptr(),
                        d_scores.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        d_topk.as_mut_ptr(),
                        d32(N_PREFILL),
                        d32(WINDOW),
                        d32(RING),
                        d32(PRE_TOPK),
                        d32(RATIO),
                        d32(COMP_LEN),
                        0,
                        0,
                        0,
                        0,
                        d32(HEADS),
                        d32(DIM),
                        stream.raw(),
                    )
                },
                "indexer_qt20_kt64",
            )
            .expect("launch qt20 kt64 scorer");

            let mut got_scores = vec![0.0f32; N_PREFILL * COMP_LEN];
            let mut got_topk = vec![0i32; N_PREFILL * row_stride];
            d_scores.copy_to_host(&mut got_scores, &stream).expect("d2h qt20 scores");
            d_topk.copy_to_host(&mut got_topk, &stream).expect("d2h qt20 topk");
            stream.sync().expect("sync qt20");

            let scale = 1.0f32 / 64.0f32;
            let mut max_err = 0.0f32;
            // Verify representative tokens spanning all 4 Q_TILE=20 tiles (incl. tile edges)
            for &tok in &[0usize, 1, 19, 20, 39, 40, 59, 60, 78, 79] {
                let clen = uz(pos_host[tok]) + 1;
                let mut q_deq_heads = vec![0.0f32; HEADS * DIM];
                for h in 0..HEADS {
                    let off = (tok * HEADS + h) * DIM;
                    let (q_fp4, q_sf) = ref_quant_mxfp4_bf16_row(&q_bf16[off..off + DIM]);
                    let q_deq = ref_dequant_mxfp4_row(&q_fp4, &q_sf);
                    q_deq_heads[h * DIM..(h + 1) * DIM].copy_from_slice(&q_deq);
                }
                let mut ref_scores = vec![0.0f32; clen];
                for (t, dst) in ref_scores.iter_mut().enumerate() {
                    let k_row = &k_deq[t * DIM..(t + 1) * DIM];
                    let mut sum = 0.0f32;
                    for h in 0..HEADS {
                        let q_row = &q_deq_heads[h * DIM..(h + 1) * DIM];
                        let dot: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum();
                        if dot > 0.0 {
                            sum += dot * (w_f32[tok * HEADS + h] * scale);
                        }
                    }
                    *dst = sum;
                    max_err = max_err.max((got_scores[tok * COMP_LEN + t] - sum).abs());
                }
                let exp_topk = cpu_topk_from_scores(&ref_scores, pos_host[tok], PRE_TOPK);
                assert_eq!(
                    &got_topk[tok * row_stride..(tok + 1) * row_stride],
                    exp_topk.as_slice(),
                    "Q_TILE=20 KEY_TILE=64 topk mismatch at tok={tok}"
                );
            }
            assert!(
                max_err < 1e-4,
                "Q_TILE=20 KEY_TILE=64 max score err={max_err:.3e} >= 1e-4"
            );
        }
    }

    #[test]
    fn test_wave2_mla_hmul2_and_splitkv_merge_unrolled_parity() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // Cover every splitkv_merge unroll & remainder path (`sp = 3, 5, 6, 7, 8, 9, 10, 11, 20`)
        // plus NVFP4 HMUL2 unpack and `cvt.rn.satfinite.e4m3x2.f32` BF16/MXFP8 bit-exact parity.
        let cases: &[(usize, usize, usize)] = &[
            (1, 16, 48),   // sp=3  (rem=3)
            (1, 16, 80),   // sp=5  (4+1, rem=1)
            (1, 16, 96),   // sp=6  (B=6 fast path)
            (1, 16, 112),  // sp=7  (B=5 fast path)
            (1, 16, 144),  // sp=9  (8+1, rem=1)
            (1, 16, 160),  // sp=10 (8+2, rem=2)
            (1, 16, 176),  // sp=11 (8+3, rem=3)
            (6, 16, 640),  // sp=20 (TP=4 production B=6, 5x4 unroll)
            (6, 64, 640),  // sp=20 (64-head shared-KV B=6)
            (16, 16, 80),  // sp=5  (4+1, rem=1 at B=16)
            (16, 16, 640), // sp=8  (2x4 at B=16)
        ];
        for (idx, &(m, n_heads, topk)) in cases.iter().enumerate() {
            let seed = u64::try_from(idx + 101).expect("case index fits u64") * 10_007;
            verify_mla_dual_nvfp4_case(&stream, m, n_heads, topk, seed);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 3 native SM120 hybrid FP16 TC + BW MoE decode (W3-2d) across inter_dim=576/2304, m=2..32, DIRECT_PARTIALS/atomic, CUDA Graph replay, and bad-dim rejection"
    )]
    #[test]
    fn test_wave3_moe_decode_sm120_parity() {
        const HIDDEN: usize = 5120;
        const TOPK: usize = 6;
        const N_EXPERTS: usize = 16;
        const MAX_M: usize = 32;
        const SWIGLU_LIMIT: f32 = 7.0;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        let mut rng: u64 = 0x5741_5645_3302_0001;
        let a_bf16: Vec<u16> = (0..MAX_M * HIDDEN)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.35).to_bits())
            .collect();
        let d_a = DeviceBuf::from_slice(&a_bf16, &stream).expect("upload a_bf16");

        // Skewed routing so experts 0,1 hit count=16 (TC path at m>=8), experts 2..5 hit count=3..8,
        // and experts 6..15 hit count=1..2 (BW path) in the SAME single-launch wave!
        let mut moe_indices = vec![0i32; MAX_M * TOPK];
        let mut moe_weights = vec![0.0f32; MAX_M * TOPK];
        for tok in 0..MAX_M {
            let picks: [usize; TOPK] = [
                0,
                1,
                2 + (tok % 4),
                6 + (tok % 5),
                11 + (tok % 3),
                14 + (tok % 2),
            ];
            let mut sum = 0.0f32;
            let mut raw = [0.0f32; TOPK];
            for (sk, dst) in raw.iter_mut().enumerate() {
                *dst = 0.3 + 0.1 * sh(sk) + 0.02 * sh(tok % 7);
                sum += *dst;
            }
            for sk in 0..TOPK {
                moe_indices[tok * TOPK + sk] = d32(picks[sk]);
                moe_weights[tok * TOPK + sk] = raw[sk] / sum;
            }
        }
        let d_idx = DeviceBuf::from_slice(&moe_indices, &stream).expect("upload moe_indices");
        let d_wts = DeviceBuf::from_slice(&moe_weights, &stream).expect("upload moe_weights");
        let mut d_gws = DeviceBuf::<i32>::alloc(8192).expect("alloc group_ws");
        let mut d_sub_f32 = DeviceBuf::<f32>::alloc(MAX_M * HIDDEN).expect("alloc sub_out_f32");
        let mut d_partials =
            DeviceBuf::<f32>::alloc(MAX_M * TOPK * HIDDEN).expect("alloc moe_w2_partial_f32");
        let mut d_dst_add = DeviceBuf::<u16>::alloc(MAX_M * HIDDEN).expect("alloc dst_add_bf16");

        let clamped_swiglu_cpu = |g: f32, u: f32| -> f32 {
            let gc = g.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
            let uc = u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
            let sig = 1.0f32 / (1.0f32 + (-gc).exp());
            (gc * sig) * uc
        };

        for &inter_dim in &[576usize, 2304usize] {
            let w13_bytes = inter_dim * (HIDDEN / 2);
            let s13_bytes = inter_dim * (HIDDEN / 32);
            let w2_bytes = HIDDEN * (inter_dim / 2);
            let s2_bytes = HIDDEN * (inter_dim / 32);
            let mut d_act = DeviceBuf::<u16>::alloc(MAX_M * TOPK * inter_dim).expect("alloc act");

            let mut w1_bufs = Vec::with_capacity(N_EXPERTS);
            let mut s1_bufs = Vec::with_capacity(N_EXPERTS);
            let mut w3_bufs = Vec::with_capacity(N_EXPERTS);
            let mut s3_bufs = Vec::with_capacity(N_EXPERTS);
            let mut w2_bufs = Vec::with_capacity(N_EXPERTS);
            let mut s2_bufs = Vec::with_capacity(N_EXPERTS);
            let mut w1_deq = Vec::with_capacity(N_EXPERTS);
            let mut w3_deq = Vec::with_capacity(N_EXPERTS);
            let mut w2_deq = Vec::with_capacity(N_EXPERTS);
            let mut ptrs_host = Vec::with_capacity(N_EXPERTS);

            let inv_k = 1.0f32 / sh(HIDDEN).sqrt();
            let inv_inter = 1.0f32 / sh(inter_dim).sqrt();
            let mut row_tmp = vec![0u16; HIDDEN];
            for e in 0..N_EXPERTS {
                let mut w1_fp4 = Vec::with_capacity(w13_bytes);
                let mut w1_scales = Vec::with_capacity(s13_bytes);
                let mut w1_vals = Vec::with_capacity(inter_dim * HIDDEN);
                let mut w3_fp4 = Vec::with_capacity(w13_bytes);
                let mut w3_scales = Vec::with_capacity(s13_bytes);
                let mut w3_vals = Vec::with_capacity(inter_dim * HIDDEN);
                for _ in 0..inter_dim {
                    for slot in &mut row_tmp {
                        *slot = bf16::from_f32(vis_rng_gauss(&mut rng) * inv_k).to_bits();
                    }
                    let (fp4, sf) = ref_quant_mxfp4_bf16_row(&row_tmp);
                    w1_vals.extend_from_slice(&ref_dequant_mxfp4_row(&fp4, &sf));
                    w1_fp4.extend_from_slice(&fp4);
                    w1_scales.extend_from_slice(&sf);

                    for slot in &mut row_tmp {
                        *slot = bf16::from_f32(vis_rng_gauss(&mut rng) * inv_k).to_bits();
                    }
                    let (fp4, sf) = ref_quant_mxfp4_bf16_row(&row_tmp);
                    w3_vals.extend_from_slice(&ref_dequant_mxfp4_row(&fp4, &sf));
                    w3_fp4.extend_from_slice(&fp4);
                    w3_scales.extend_from_slice(&sf);
                }

                let mut w2_fp4 = Vec::with_capacity(w2_bytes);
                let mut w2_scales = Vec::with_capacity(s2_bytes);
                let mut w2_vals = Vec::with_capacity(HIDDEN * inter_dim);
                let mut w2_row_tmp = vec![0u16; inter_dim];
                for _ in 0..HIDDEN {
                    for slot in &mut w2_row_tmp {
                        *slot = bf16::from_f32(vis_rng_gauss(&mut rng) * inv_inter).to_bits();
                    }
                    let (fp4, sf) = ref_quant_mxfp4_bf16_row(&w2_row_tmp);
                    w2_vals.extend_from_slice(&ref_dequant_mxfp4_row(&fp4, &sf));
                    w2_fp4.extend_from_slice(&fp4);
                    w2_scales.extend_from_slice(&sf);
                }

                let buf_w1 = DeviceBuf::from_slice(&w1_fp4, &stream).expect("w1");
                let buf_scale1 = DeviceBuf::from_slice(&w1_scales, &stream).expect("s1");
                let buf_w3 = DeviceBuf::from_slice(&w3_fp4, &stream).expect("w3");
                let buf_scale3 = DeviceBuf::from_slice(&w3_scales, &stream).expect("s3");
                let buf_w2 = DeviceBuf::from_slice(&w2_fp4, &stream).expect("w2");
                let buf_scale2 = DeviceBuf::from_slice(&w2_scales, &stream).expect("s2");
                ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                    w1: buf_w1.as_ptr(),
                    w1_scale: buf_scale1.as_ptr(),
                    w2: buf_w2.as_ptr(),
                    w2_scale: buf_scale2.as_ptr(),
                    w3: buf_w3.as_ptr(),
                    w3_scale: buf_scale3.as_ptr(),
                    is_hbm: i32::from(e % 5 != 4),
                });
                w1_bufs.push(buf_w1);
                s1_bufs.push(buf_scale1);
                w3_bufs.push(buf_w3);
                s3_bufs.push(buf_scale3);
                w2_bufs.push(buf_w2);
                s2_bufs.push(buf_scale2);
                w1_deq.push(w1_vals);
                w3_deq.push(w3_vals);
                w2_deq.push(w2_vals);
                stream.sync().expect("sync expert upload");
            }
            let d_experts = DeviceBuf::from_slice(&ptrs_host, &stream).expect("upload experts");

            // Verify non-32-aligned dim rejection returns non-zero CUDA error cleanly.
            // SAFETY: testing explicit host validation guard; kernel is not launched.
            let bad_rc = unsafe {
                ffi::ds_moe_grouped_mxfp4_forward(
                    d_a.as_ptr(),
                    d_experts.as_ptr(),
                    d_idx.as_ptr(),
                    d_wts.as_ptr(),
                    d_act.as_mut_ptr(),
                    std::ptr::null_mut(),
                    d_partials.as_mut_ptr(),
                    d_gws.as_mut_ptr(),
                    std::ptr::null_mut(),
                    16,
                    d32(TOPK),
                    d32(N_EXPERTS),
                    d32(HIDDEN),
                    570,
                    SWIGLU_LIMIT,
                    stream.raw(),
                )
            };
            assert_ne!(bad_rc, 0, "non-32-aligned inter_dim=570 must be rejected");

            // Exact CPU FP64 reference per (tok, slot) partial for selected verification rows.
            let cpu_slot_out = |tok: usize, sk: usize| -> Vec<f32> {
                let e = uz(moe_indices[tok * TOPK + sk]);
                let rw = moe_weights[tok * TOPK + sk];
                let a_row = &a_bf16[tok * HIDDEN..(tok + 1) * HIDDEN];
                let mut act = vec![0.0f32; inter_dim];
                for j in 0..inter_dim {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    let w1_r = &w1_deq[e][j * HIDDEN..(j + 1) * HIDDEN];
                    let w3_r = &w3_deq[e][j * HIDDEN..(j + 1) * HIDDEN];
                    for ((&ab, &w1v), &w3v) in a_row.iter().zip(w1_r).zip(w3_r) {
                        let af = f64::from(bf16::from_bits(ab).to_f32());
                        g += af * f64::from(w1v);
                        u += af * f64::from(w3v);
                    }
                    act[j] = clamped_swiglu_cpu(nar32(g), nar32(u)) * rw;
                }
                let mut out = vec![0.0f32; HIDDEN];
                for (o, dst) in out.iter_mut().enumerate() {
                    let w2_r = &w2_deq[e][o * inter_dim..(o + 1) * inter_dim];
                    let mut acc = 0.0f64;
                    for (&av, &wv) in act.iter().zip(w2_r) {
                        acc += f64::from(av) * f64::from(wv);
                    }
                    *dst = nar32(acc);
                }
                out
            };

            let ms_to_test: &[usize] = if inter_dim == 576 {
                &[2, 6, 8, 16, 24, 32]
            } else {
                &[6, 16, 32]
            };
            for &m in ms_to_test {
                // (a) DIRECT_PARTIALS path (deterministic zero-atomic production TP=4 path!)
                check_cuda(
                    // SAFETY: all device buffers are sized for MAX_M >= m, HIDDEN=5120, inter_dim.
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            d_a.as_ptr(),
                            d_experts.as_ptr(),
                            d_idx.as_ptr(),
                            d_wts.as_ptr(),
                            d_act.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d_partials.as_mut_ptr(),
                            d_gws.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d32(m),
                            d32(TOPK),
                            d32(N_EXPERTS),
                            d32(HIDDEN),
                            d32(inter_dim),
                            SWIGLU_LIMIT,
                            stream.raw(),
                        )
                    },
                    "moe_decode_direct_partials",
                )
                .expect("launch moe_decode direct_partials");

                let mut got_p = vec![0.0f32; m * TOPK * HIDDEN];
                d_partials.copy_prefix_to_host(&mut got_p, &stream).expect("d2h partials");
                stream.sync().expect("sync direct_partials");

                // Check first and last token across all 6 slots (covers both TC count>=3 & BW count<=2!)
                for &tok in &[0usize, m - 1] {
                    for sk in 0..TOPK {
                        let exp = cpu_slot_out(tok, sk);
                        let got = &got_p[(tok * TOPK + sk) * HIDDEN..(tok * TOPK + sk + 1) * HIDDEN];
                        let (cos, max_abs) = verify_mla_row_metrics(got, &exp);
                        assert!(
                            cos > 0.9999 && max_abs < 2e-3,
                            "W3 MoE direct_partials mismatch inter={inter_dim} m={m} tok={tok} sk={sk}: cos={cos:.6} max_abs={max_abs:.3e}"
                        );
                    }
                }

                // (b) Atomic sub_out_f32 + dst_add_bf16 path (verifies sum of all 6 slots matches!)
                d_dst_add.zero_async(&stream).expect("zero dst_add");
                check_cuda(
                    // SAFETY: all device buffers sized for MAX_M >= m.
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            d_a.as_ptr(),
                            d_experts.as_ptr(),
                            d_idx.as_ptr(),
                            d_wts.as_ptr(),
                            d_act.as_mut_ptr(),
                            d_sub_f32.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d_gws.as_mut_ptr(),
                            d_dst_add.as_mut_ptr(),
                            d32(m),
                            d32(TOPK),
                            d32(N_EXPERTS),
                            d32(HIDDEN),
                            d32(inter_dim),
                            SWIGLU_LIMIT,
                            stream.raw(),
                        )
                    },
                    "moe_decode_atomic_path",
                )
                .expect("launch moe_decode atomic");
                let mut got_sub = vec![0.0f32; m * HIDDEN];
                d_sub_f32.copy_prefix_to_host(&mut got_sub, &stream).expect("d2h sub_f32");
                stream.sync().expect("sync atomic");
                for &tok in &[0usize, m - 1] {
                    let mut sum_p = vec![0.0f32; HIDDEN];
                    for sk in 0..TOPK {
                        let p_row = &got_p[(tok * TOPK + sk) * HIDDEN..(tok * TOPK + sk + 1) * HIDDEN];
                        for (dst, &v) in sum_p.iter_mut().zip(p_row) {
                            *dst += v;
                        }
                    }
                    let got_row = &got_sub[tok * HIDDEN..(tok + 1) * HIDDEN];
                    let (cos, max_abs) = verify_mla_row_metrics(got_row, &sum_p);
                    assert!(
                        cos > 0.999_99 && max_abs < 1e-3,
                        "W3 MoE atomic vs direct sum mismatch inter={inter_dim} m={m} tok={tok}: cos={cos:.6} max_abs={max_abs:.3e}"
                    );
                }

                // (c) Bitwise determinism across 3x CUDA-Graph replays (m=6 bf_stream, m=16/32 sm120_decode)
                if m == 6 || m == 16 || m == 32 {
                    let graph = CudaGraphExec::capture(&stream, |st| {
                        check_cuda(
                            // SAFETY: persistent device buffers live across graph capture + replays.
                            unsafe {
                                ffi::ds_moe_grouped_mxfp4_forward(
                                    d_a.as_ptr(),
                                    d_experts.as_ptr(),
                                    d_idx.as_ptr(),
                                    d_wts.as_ptr(),
                                    d_act.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    d_partials.as_mut_ptr(),
                                    d_gws.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    d32(m),
                                    d32(TOPK),
                                    d32(N_EXPERTS),
                                    d32(HIDDEN),
                                    d32(inter_dim),
                                    SWIGLU_LIMIT,
                                    st.raw(),
                                )
                            },
                            "moe_decode_graph",
                        )
                    })
                    .expect("capture moe_decode graph");
                    for rep in 0..3usize {
                        graph.launch(&stream).expect("replay moe_decode graph");
                        let mut rep_p = vec![0.0f32; m * TOPK * HIDDEN];
                        d_partials.copy_prefix_to_host(&mut rep_p, &stream).expect("d2h rep_p");
                        stream.sync().expect("sync moe graph replay");
                        for i in 0..rep_p.len() {
                            assert_eq!(
                                rep_p[i].to_bits(),
                                got_p[i].to_bits(),
                                "W3 MoE graph replay {rep} diverged at inter={inter_dim} m={m} i={i}"
                            );
                        }
                    }
                }
            }
            stream.sync().expect("sync before dropping expert bufs");
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 3 zero-SplitK / deterministic K_SPLIT=4 SM120 MXFP8 decode GEMMs (W3-3) across all 7 hot TP=4 shapes, m=2..32, main/aux/grouped paths, and 3x CUDA Graph replays"
    )]
    #[test]
    fn test_wave3_fp8_decode_sm120_parity() {
        const MAX_M: usize = 32;
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // All 6 hot single-GEMM TP=4 production shapes (N, K, use_aux) covering K_SPLIT=1 & K_SPLIT=4.
        let shapes: &[(usize, usize, bool)] = &[
            (1792, 5120, false), // wqa + wkv (K_SPLIT=4)
            (8192, 1280, false), // wqb (K_SPLIT=1)
            (5120, 2048, false), // wo_b (K_SPLIT=1)
            (1152, 5120, true),  // shared w13 on aux stream (K_SPLIT=4)
            (5120, 576, true),   // shared w2 on aux stream (K_SPLIT=1, small K!)
            (4096, 1280, false), // idx wq (K_SPLIT=1)
        ];
        let fp8_lut: [u8; 16] = [
            0x28, 0x30, 0x34, 0x38, 0x3C, 0x2C, 0x24, 0x40,
            0xA8, 0xB0, 0xB4, 0xB8, 0xBC, 0xAC, 0xA4, 0x20,
        ];
        let mut rng: u64 = 0x5741_5645_3303_0001;

        for &(n, k, use_aux) in shapes {
            let a_bf16: Vec<u16> = (0..MAX_M * k)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.4).to_bits())
                .collect();
            let mut b_fp8 = vec![0u8; n * k];
            for (i, dst) in b_fp8.iter_mut().enumerate() {
                *dst = fp8_lut[(i * 13 + (i >> 6) * 5 + 7) & 15];
            }
            let s_cols = k / 32;
            let s_rows = n / 32;
            let mut b_sf = vec![0u8; s_rows * s_cols];
            for (i, dst) in b_sf.iter_mut().enumerate() {
                *dst = u8::try_from(118 + ((i * 7 + 3) & 3)).expect("ue8m0 scale");
            }

            let d_a = DeviceBuf::from_slice(&a_bf16, &stream).expect("upload a");
            let d_b = DeviceBuf::from_slice(&b_fp8, &stream).expect("upload b_fp8");
            let d_raw_scales = DeviceBuf::from_slice(&b_sf, &stream).expect("upload b_sf");
            // SAFETY: pure size query for valid shape `(n, k)`.
            let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n), d32(k)) };
            let mut d_swizzled = DeviceBuf::<u8>::alloc(sw_bytes).expect("alloc b_sw");
            check_cuda(
                // SAFETY: `d_raw_scales` and `d_swizzled` are live device buffers for `(n, k)`.
                unsafe {
                    ffi::ds_swizzle_fp8_blk32_scales(
                        d_raw_scales.as_ptr(),
                        d_swizzled.as_mut_ptr(),
                        d32(n),
                        d32(k),
                        stream.raw(),
                    )
                },
                "swizzle_fp8",
            )
            .expect("swizzle b scales");
            let mut d_c = DeviceBuf::<u16>::alloc(MAX_M * n).expect("alloc c");

            // Exact CPU FP64 dequantized B reference for representative columns (edges + strided).
            let check_cols: Vec<usize> = (0..n).step_by((n / 32).max(1)).chain([n - 1]).collect();
            let mut ref_c = vec![0.0f32; MAX_M * check_cols.len()];
            for (ci, &col) in check_cols.iter().enumerate() {
                let s_row = col / 32;
                let mut b_deq = vec![0.0f32; k];
                for blk in 0..s_cols {
                    let sc = ref_ue8m0_to_f32(b_sf[s_row * s_cols + blk]);
                    for j in 0..32 {
                        b_deq[blk * 32 + j] = ref_fp8_e4m3fn_decode(b_fp8[col * k + blk * 32 + j]) * sc;
                    }
                }
                for row in 0..MAX_M {
                    let a_row = &a_bf16[row * k..(row + 1) * k];
                    let mut acc = 0.0f64;
                    for (&ab, &bv) in a_row.iter().zip(&b_deq) {
                        acc += f64::from(bf16::from_bits(ab).to_f32()) * f64::from(bv);
                    }
                    ref_c[row * check_cols.len() + ci] = nar32(acc);
                }
            }

            let launch_one = |m: usize, st: &CudaStream, c_ptr: *mut u16| -> Result<()> {
                let rc = if use_aux {
                    // SAFETY: all device buffers sized for `MAX_M >= m, n, k`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            d_a.as_ptr(),
                            d_b.as_ptr(),
                            d_swizzled.as_ptr(),
                            c_ptr,
                            d32(m),
                            d32(n),
                            d32(k),
                            st.raw(),
                        )
                    }
                } else {
                    // SAFETY: all device buffers sized for `MAX_M >= m, n, k`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            d_a.as_ptr(),
                            d_b.as_ptr(),
                            d_swizzled.as_ptr(),
                            c_ptr,
                            d32(m),
                            d32(n),
                            d32(k),
                            st.raw(),
                        )
                    }
                };
                check_cuda(rc, "mxfp8_decode_gemm")
            };

            for &m in &[2usize, 6, 8, 16, 17, 24, 32] {
                launch_one(m, &stream, d_c.as_mut_ptr()).expect("launch fp8 decode gemm");
                let mut got_bf16 = vec![0u16; m * n];
                d_c.copy_prefix_to_host(&mut got_bf16, &stream).expect("d2h c");
                stream.sync().expect("sync fp8 decode");

                let mut got_sub = Vec::with_capacity(m * check_cols.len());
                let mut exp_sub = Vec::with_capacity(m * check_cols.len());
                for row in 0..m {
                    for (ci, &col) in check_cols.iter().enumerate() {
                        got_sub.push(bf16::from_bits(got_bf16[row * n + col]).to_f32());
                        exp_sub.push(ref_c[row * check_cols.len() + ci]);
                    }
                }
                let (cos, max_abs) = verify_mla_row_metrics(&got_sub, &exp_sub);
                assert!(
                    cos > 0.995 && max_abs < 5e-2,
                    "W3 FP8 decode GEMM parity failed (n={n},k={k},aux={use_aux},m={m}): cos={cos:.6} max_abs={max_abs:.3e}"
                );

                // Bitwise determinism across 3x CUDA-Graph replays for M_TILES=1 (6,16) & M_TILES=2 (32).
                if m == 6 || m == 16 || m == 32 {
                    let graph = CudaGraphExec::capture(&stream, |st| launch_one(m, st, d_c.as_mut_ptr()))
                        .expect("capture fp8 decode graph");
                    for rep in 0..3usize {
                        graph.launch(&stream).expect("replay fp8 decode graph");
                        let mut rep_bf16 = vec![0u16; m * n];
                        d_c.copy_prefix_to_host(&mut rep_bf16, &stream).expect("d2h rep_c");
                        stream.sync().expect("sync fp8 graph replay");
                        assert_eq!(
                            rep_bf16, got_bf16,
                            "W3 FP8 decode GEMM graph replay {rep} diverged at (n={n},k={k},m={m})"
                        );
                    }
                }
            }
        }

        // Grouped wo_a TP=4 production shape: o_groups=2, o_lora_rank=1024, group_in_dim=4096
        {
            const O_GROUPS: usize = 2;
            const LORA: usize = 1024;
            const G_IN: usize = 4096;
            let o_bf16: Vec<u16> = (0..MAX_M * O_GROUPS * G_IN)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.35).to_bits())
                .collect();
            let mut w_fp8 = vec![0u8; O_GROUPS * LORA * G_IN];
            for (i, dst) in w_fp8.iter_mut().enumerate() {
                *dst = fp8_lut[(i * 11 + (i >> 5) * 3 + 1) & 15];
            }
            let s_cols = G_IN / 32;
            let s_rows = LORA / 32;
            let mut w_sf = vec![0u8; O_GROUPS * s_rows * s_cols];
            for (i, dst) in w_sf.iter_mut().enumerate() {
                *dst = u8::try_from(118 + ((i * 5 + 1) & 3)).expect("wo_a scale");
            }
            // SAFETY: pure size query for one group `(LORA, G_IN)`.
            let grp_sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(LORA), d32(G_IN)) };
            let d_o = DeviceBuf::from_slice(&o_bf16, &stream).expect("upload o");
            let d_w = DeviceBuf::from_slice(&w_fp8, &stream).expect("upload wo_a");
            let d_raw_sf = DeviceBuf::from_slice(&w_sf, &stream).expect("upload wo_a_sf");
            let mut d_sw_sf = DeviceBuf::<u8>::alloc(O_GROUPS * grp_sw_bytes).expect("alloc wo_a_sw");
            for g in 0..O_GROUPS {
                // SAFETY: `g * s_rows * s_cols` lies inside `d_raw_sf`.
                let src_p = unsafe { d_raw_sf.as_ptr().add(g * s_rows * s_cols) };
                // SAFETY: `g * grp_sw_bytes` lies inside `d_sw_sf`.
                let dst_p = unsafe { d_sw_sf.as_mut_ptr().add(g * grp_sw_bytes) };
                check_cuda(
                    // SAFETY: each group slice is in bounds of `d_raw_sf` and `d_sw_sf`.
                    unsafe {
                        ffi::ds_swizzle_fp8_blk32_scales(
                            src_p,
                            dst_p,
                            d32(LORA),
                            d32(G_IN),
                            stream.raw(),
                        )
                    },
                    "swizzle_wo_a",
                )
                .expect("swizzle wo_a");
            }
            let mut d_out = DeviceBuf::<u16>::alloc(MAX_M * O_GROUPS * LORA).expect("alloc wo_a out");

            for &m in &[2usize, 6, 16, 17, 32] {
                check_cuda(
                    // SAFETY: device buffers sized for `MAX_M >= m, O_GROUPS=2, LORA=1024, G_IN=4096`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                            d_o.as_ptr(),
                            d_w.as_ptr(),
                            d_sw_sf.as_ptr(),
                            d_out.as_mut_ptr(),
                            d32(m),
                            d32(O_GROUPS),
                            d32(LORA),
                            d32(G_IN),
                            stream.raw(),
                        )
                    },
                    "grouped_wo_a_mxfp8",
                )
                .expect("launch grouped_wo_a");
                let mut got = vec![0u16; m * O_GROUPS * LORA];
                d_out.copy_prefix_to_host(&mut got, &stream).expect("d2h wo_a out");
                stream.sync().expect("sync wo_a");

                // Verify CPU FP64 parity on first/last tokens across both groups & strided cols.
                let mut got_v = Vec::new();
                let mut exp_v = Vec::new();
                for &tok in &[0usize, m - 1] {
                    for g in 0..O_GROUPS {
                        let a_row = &o_bf16[(tok * O_GROUPS + g) * G_IN..(tok * O_GROUPS + g + 1) * G_IN];
                        for col in (0..LORA).step_by(64).chain([LORA - 1]) {
                            let sr = col / 32;
                            let mut acc = 0.0f64;
                            for blk in 0..s_cols {
                                let sc = ref_ue8m0_to_f32(w_sf[(g * s_rows + sr) * s_cols + blk]);
                                for j in 0..32 {
                                    let bv = ref_fp8_e4m3fn_decode(
                                        w_fp8[(g * LORA + col) * G_IN + blk * 32 + j],
                                    ) * sc;
                                    acc += f64::from(bf16::from_bits(a_row[blk * 32 + j]).to_f32())
                                        * f64::from(bv);
                                }
                            }
                            got_v.push(
                                bf16::from_bits(got[tok * (O_GROUPS * LORA) + g * LORA + col])
                                    .to_f32(),
                            );
                            exp_v.push(nar32(acc));
                        }
                    }
                }
                let (cos, max_abs) = verify_mla_row_metrics(&got_v, &exp_v);
                assert!(
                    cos > 0.995 && max_abs < 5e-2,
                    "W3 grouped wo_a parity failed m={m}: cos={cos:.6} max_abs={max_abs:.3e}"
                );

                if m == 6 || m == 32 {
                    let graph = CudaGraphExec::capture(&stream, |st| {
                        check_cuda(
                            // SAFETY: persistent device buffers live across capture + replays.
                            unsafe {
                                ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                                    d_o.as_ptr(),
                                    d_w.as_ptr(),
                                    d_sw_sf.as_ptr(),
                                    d_out.as_mut_ptr(),
                                    d32(m),
                                    d32(O_GROUPS),
                                    d32(LORA),
                                    d32(G_IN),
                                    st.raw(),
                                )
                            },
                            "grouped_wo_a_graph",
                        )
                    })
                    .expect("capture grouped_wo_a graph");
                    for rep in 0..3usize {
                        graph.launch(&stream).expect("replay grouped_wo_a graph");
                        let mut rep_out = vec![0u16; m * O_GROUPS * LORA];
                        d_out.copy_prefix_to_host(&mut rep_out, &stream).expect("d2h rep wo_a");
                        stream.sync().expect("sync grouped_wo_a replay");
                        assert_eq!(
                            rep_out, got,
                            "W3 grouped wo_a graph replay {rep} diverged at m={m}"
                        );
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 3 Ozaki BF16 TC hc_mixes_32 (CUDA Graph + mixed-m sync), rope_bf16_tok_r64 exact parity, and W3-7 MLA m=32 H=16 SplitKV CUDA-Graph determinism"
    )]
    #[test]
    fn test_wave3_hc_ozaki_tc_and_rope_r64_parity() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // 1. Ozaki 3-term BF16 TC `hc_mixes_sinkhorn_fused_32_tc_kernel`: 3x CUDA-Graph replay +
        //    mixed-m (6 -> 16 -> 32 -> 6) sharing layer_id=0 to verify `DsRouterHcSync` reset.
        {
            const HC_DIM: usize = 5120 * 4;
            const MAX_M: usize = 32;
            let mut st = 0x5741_5645_3301_0001u64;
            let mut next_f = |scale: f32| -> f32 {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (f32::from(u16::try_from((st >> 48) & 0xFFFF).expect("16b")) * (1.0 / 65536.0) - 0.5)
                    * scale
            };
            let hc_fn: Vec<f32> = (0..24 * HC_DIM).map(|_| next_f(0.08) + next_f(1e-3)).collect();
            let x_hc: Vec<u16> = (0..MAX_M * HC_DIM)
                .map(|_| bf16::from_f32(next_f(2.5)).to_bits())
                .collect();
            let hc_scale = [0.17f32, 0.23f32, 0.31f32];
            let hc_base: [f32; 24] = std::array::from_fn(|i| (sh(i) - 12.0) * 0.05);

            let d_x = DeviceBuf::from_slice(&x_hc, &stream).expect("upload x_hc");
            let d_fn = DeviceBuf::from_slice(&hc_fn, &stream).expect("upload hc_fn");
            let d_scale = DeviceBuf::from_slice(&hc_scale, &stream).expect("upload hc_scale");
            let d_base = DeviceBuf::from_slice(&hc_base, &stream).expect("upload hc_base");
            let mut d_pre = DeviceBuf::<f32>::alloc(MAX_M * 4).expect("alloc pre");
            let mut d_post = DeviceBuf::<f32>::alloc(MAX_M * 4).expect("alloc post");
            let mut d_comb = DeviceBuf::<f32>::alloc(MAX_M * 16).expect("alloc comb");

            for &m in &[6usize, 9, 16, 24, 32, 6] {
                let run_hc = |s: &CudaStream,
                              pre_p: *mut f32,
                              post_p: *mut f32,
                              comb_p: *mut f32|
                 -> Result<()> {
                    check_cuda(
                        // SAFETY: persistent device buffers cover `MAX_M >= m, HC_DIM=20480`.
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                d_x.as_ptr(),
                                d_fn.as_ptr(),
                                d_scale.as_ptr(),
                                d_base.as_ptr(),
                                pre_p,
                                post_p,
                                comb_p,
                                0,
                                d32(m),
                                1e-6,
                                1e-4,
                                s.raw(),
                            )
                        },
                        "hc_mixes_fused_w3",
                    )
                };
                run_hc(&stream, d_pre.as_mut_ptr(), d_post.as_mut_ptr(), d_comb.as_mut_ptr())
                    .expect("launch hc_mixes_fused");
                let mut h_pre = vec![0.0f32; m * 4];
                let mut h_post = vec![0.0f32; m * 4];
                let mut h_comb = vec![0.0f32; m * 16];
                d_pre.copy_prefix_to_host(&mut h_pre, &stream).expect("d2h pre");
                d_post.copy_prefix_to_host(&mut h_post, &stream).expect("d2h post");
                d_comb.copy_prefix_to_host(&mut h_comb, &stream).expect("d2h comb");
                stream.sync().expect("sync hc");

                let mut max_err = 0.0f32;
                for tok in 0..m {
                    let (rp, rpo, rc) = hc_mixes_cpu_ref_tok(
                        &x_hc[tok * HC_DIM..(tok + 1) * HC_DIM],
                        &hc_fn,
                        &hc_scale,
                        &hc_base,
                        HC_DIM,
                        20,
                        1e-6,
                        1e-4,
                    );
                    for i in 0..4 {
                        max_err = max_err.max((h_pre[tok * 4 + i] - rp[i]).abs());
                        max_err = max_err.max((h_post[tok * 4 + i] - rpo[i]).abs());
                    }
                    for i in 0..16 {
                        max_err = max_err.max((h_comb[tok * 16 + i] - rc[i]).abs());
                    }
                }
                assert!(
                    max_err < 1e-4,
                    "W3 Ozaki TC hc_mixes max_err={max_err:.3e} >= 1e-4 at m={m}"
                );

                if m == 16 || m == 32 {
                    let graph = CudaGraphExec::capture(&stream, |s| {
                        run_hc(s, d_pre.as_mut_ptr(), d_post.as_mut_ptr(), d_comb.as_mut_ptr())
                    })
                    .expect("capture hc_mixes graph");
                    for rep in 0..3usize {
                        graph.launch(&stream).expect("replay hc_mixes graph");
                        let mut r_pre = vec![0.0f32; m * 4];
                        let mut r_post = vec![0.0f32; m * 4];
                        let mut r_comb = vec![0.0f32; m * 16];
                        d_pre.copy_prefix_to_host(&mut r_pre, &stream).expect("d2h r_pre");
                        d_post.copy_prefix_to_host(&mut r_post, &stream).expect("d2h r_post");
                        d_comb.copy_prefix_to_host(&mut r_comb, &stream).expect("d2h r_comb");
                        stream.sync().expect("sync hc replay");
                        for i in 0..r_pre.len() {
                            assert_eq!(r_pre[i].to_bits(), h_pre[i].to_bits(), "hc pre replay {rep} m={m}");
                            assert_eq!(r_post[i].to_bits(), h_post[i].to_bits(), "hc post replay {rep} m={m}");
                        }
                        for i in 0..r_comb.len() {
                            assert_eq!(r_comb[i].to_bits(), h_comb[i].to_bits(), "hc comb replay {rep} m={m}");
                        }
                    }
                }
            }
        }

        // 2. `rope_bf16_tok_r64_kernel` exact parity across n_tokens=1,6,16,30,32, n_heads=1,7,16,64,
        //    inverse=0 & 1, verifying non-RoPE prefix [0..448) stays bit-exact untouched.
        {
            const HEAD_DIM: usize = 512;
            const ROPE_DIM: usize = 64;
            const MAX_POS: usize = 64;
            let mut rng: u64 = 0x5741_5645_3301_0064;
            let mut cos_sin = vec![0.0f32; MAX_POS * ROPE_DIM];
            for pos in 0..MAX_POS {
                for j in 0..(ROPE_DIM / 2) {
                    let freq = 10_000.0f64.powf(-f64::from(d32(2 * j)) / f64::from(d32(ROPE_DIM)));
                    let ang = f64::from(d32(pos)) * freq;
                    cos_sin[pos * ROPE_DIM + 2 * j] = nar32(ang.cos());
                    cos_sin[pos * ROPE_DIM + 2 * j + 1] = nar32(ang.sin());
                }
            }
            let d_cs = DeviceBuf::from_slice(&cos_sin, &stream).expect("upload cos_sin");
            let cases: &[(usize, usize)] = &[(1, 1), (1, 16), (6, 7), (6, 16), (16, 64), (30, 16), (32, 16)];
            for &(n_toks, n_heads) in cases {
                let x_orig: Vec<u16> = (0..n_toks * n_heads * HEAD_DIM)
                    .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 1.5).to_bits())
                    .collect();
                let pos_host: Vec<i32> = (0..n_toks).map(|t| d32((t * 7 + 3) % MAX_POS)).collect();
                let d_pos = DeviceBuf::from_slice(&pos_host, &stream).expect("upload pos");
                for &inv in &[0i32, 1i32] {
                    let mut d_x = DeviceBuf::from_slice(&x_orig, &stream).expect("upload x");
                    check_cuda(
                        // SAFETY: `d_x`, `d_cs`, `d_pos` cover `[n_toks, n_heads, 512]` and `pos < MAX_POS`.
                        unsafe {
                            ffi::ds_rope_bf16(
                                d_x.as_mut_ptr(),
                                d_cs.as_ptr(),
                                d_pos.as_ptr(),
                                d32(n_toks),
                                d32(n_heads),
                                d32(HEAD_DIM),
                                d32(ROPE_DIM),
                                inv,
                                stream.raw(),
                            )
                        },
                        "rope_bf16_r64",
                    )
                    .expect("launch ds_rope_bf16");
                    let mut got = vec![0u16; x_orig.len()];
                    d_x.copy_to_host(&mut got, &stream).expect("d2h rope");
                    stream.sync().expect("sync rope");

                    let rope_off = HEAD_DIM - ROPE_DIM;
                    for (t, &pos_v) in pos_host.iter().enumerate() {
                        let p = uz(pos_v);
                        for h in 0..n_heads {
                            let base = (t * n_heads + h) * HEAD_DIM;
                            assert_eq!(
                                &got[base..base + rope_off],
                                &x_orig[base..base + rope_off],
                                "RoPE corrupted non-RoPE prefix at n_toks={n_toks} n_heads={n_heads} inv={inv}"
                            );
                            for j in 0..(ROPE_DIM / 2) {
                                let x0 = bf16::from_bits(x_orig[base + rope_off + 2 * j]).to_f32();
                                let x1 = bf16::from_bits(x_orig[base + rope_off + 2 * j + 1]).to_f32();
                                let c = cos_sin[p * ROPE_DIM + 2 * j];
                                let s = if inv != 0 {
                                    -cos_sin[p * ROPE_DIM + 2 * j + 1]
                                } else {
                                    cos_sin[p * ROPE_DIM + 2 * j + 1]
                                };
                                let e0 = bf16::from_f32(x0 * c - x1 * s).to_bits();
                                let e1 = bf16::from_f32(x0 * s + x1 * c).to_bits();
                                assert!(
                                    bf16_ulp_diff(got[base + rope_off + 2 * j], e0) <= 1
                                        && bf16_ulp_diff(got[base + rope_off + 2 * j + 1], e1) <= 1,
                                    "RoPE mismatch n_toks={n_toks} n_heads={n_heads} inv={inv} t={t} h={h} j={j}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn wave4_router_score(logit: f32) -> f32 {
        if logit > 20.0 {
            logit.sqrt()
        } else if logit <= -210.0 {
            0.0
        } else {
            logit.exp().ln_1p().sqrt()
        }
    }

    fn wave4_quant_mxfp8_deq_row(row_bf16: &[u16], fp8_pos_lut: &[f32; 127]) -> Vec<f32> {
        let (blocks, rem) = row_bf16.as_chunks::<32>();
        assert!(rem.is_empty(), "MXFP8 row length must be a multiple of 32");
        let mut out = Vec::with_capacity(row_bf16.len());
        for blk in blocks {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for (dst, &bits) in vals.iter_mut().zip(blk.iter()) {
                let val = bf16::from_bits(bits).to_f32();
                *dst = val;
                amax = amax.max(val.abs());
            }
            let scaled = amax.max(1e-4f32) * (1.0f32 / 448.0f32);
            let bits = scaled.to_bits();
            let raw_exp = i32::try_from((bits >> 23) & 0xFF).expect("8-bit exp fits i32");
            let unbiased = raw_exp - 127 + i32::from((bits & 0x7F_FFFF) != 0);
            let ue8m0 =
                u8::try_from((unbiased + 127).clamp(1, 254)).expect("clamped ue8m0 fits u8");
            let inv_s = f32::from_bits((254u32 - u32::from(ue8m0)) << 23);
            let scale_f32 = ref_ue8m0_to_f32(ue8m0);
            for &val in &vals {
                let q_in = (val * inv_s).clamp(-448.0, 448.0);
                let abs_q = q_in.abs();
                let hi = fp8_pos_lut.partition_point(|&cand| cand < abs_q);
                let code = if hi == 0 {
                    0
                } else if hi >= fp8_pos_lut.len() {
                    fp8_pos_lut.len() - 1
                } else {
                    let lo = hi - 1;
                    let d_lo = abs_q - fp8_pos_lut[lo];
                    let d_hi = fp8_pos_lut[hi] - abs_q;
                    match d_lo.total_cmp(&d_hi) {
                        std::cmp::Ordering::Less => lo,
                        std::cmp::Ordering::Greater => hi,
                        std::cmp::Ordering::Equal => {
                            if (lo & 1) == 0 {
                                lo
                            } else {
                                hi
                            }
                        }
                    }
                };
                let mag = fp8_pos_lut[code];
                let signed = if q_in.is_sign_negative() { -mag } else { mag };
                out.push(signed * scale_f32);
            }
        }
        out
    }

    fn wave4_verify_group_ws(
        got_gws: &[i32],
        exp_pairs: &mut [(usize, usize, usize)],
        experts_host: &[ffi::DsMxfp4ExpertPtrs],
        m: usize,
        topk: usize,
        max_groups: usize,
        label: &str,
    ) -> Vec<usize> {
        const GROUP_WS_STRIDE: usize = 384;
        const MAX_TOKS_PER_GROUP: usize = 16;

        let n_experts = experts_host.len();
        let num_u = uz(got_gws[0]);
        assert!(
            num_u <= max_groups,
            "{label}: num_u={num_u} exceeded max_groups={max_groups} at m={m}"
        );
        let u_exp = &got_gws[1..=GROUP_WS_STRIDE];
        let u_cnt = &got_gws[(1 + GROUP_WS_STRIDE)..=(2 * GROUP_WS_STRIDE)];
        let u_pairs = &got_gws[1 + 2 * GROUP_WS_STRIDE..];

        let mut got_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(exp_pairs.len());
        let mut per_expert_groups = vec![0usize; n_experts];
        for grp in 0..num_u {
            let exp_idx = uz(u_exp[grp]);
            let cnt = uz(u_cnt[grp]);
            assert!(
                exp_idx < n_experts,
                "{label}: group_ws expert out of range exp_idx={exp_idx} at m={m} grp={grp}"
            );
            assert!(
                !experts_host[exp_idx].w1.is_null(),
                "{label}: group_ws included unloaded expert exp_idx={exp_idx} at m={m}"
            );
            assert!(
                (1..=MAX_TOKS_PER_GROUP).contains(&cnt),
                "{label}: group_ws cnt={cnt} out of [1, {MAX_TOKS_PER_GROUP}] at m={m} grp={grp}"
            );
            per_expert_groups[exp_idx] += 1;
            let mut prev_tok: Option<usize> = None;
            for pos in 0..cnt {
                let packed = uz(u_pairs[grp * MAX_TOKS_PER_GROUP + pos]);
                let tok_idx = packed >> 8;
                let slot = packed & 0xFF;
                assert!(
                    tok_idx < m && slot < topk,
                    "{label}: group_ws pair out of bounds tok={tok_idx} slot={slot} at m={m} grp={grp}"
                );
                if let Some(prev) = prev_tok {
                    assert!(
                        tok_idx > prev,
                        "{label}: group_ws token order not strictly ascending at m={m} grp={grp} pos={pos}: prev={prev} cur={tok_idx}"
                    );
                }
                prev_tok = Some(tok_idx);
                got_pairs.push((exp_idx, tok_idx, slot));
            }
        }
        exp_pairs.sort_unstable();
        got_pairs.sort_unstable();
        assert_eq!(
            got_pairs.as_slice(),
            exp_pairs,
            "{label}: group_ws (expert, tok, slot) bijection failed at m={m}"
        );
        per_expert_groups
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 4 B=33..64 HC Sinkhorn (m_blocks=2, tile_done[1], odd/even two-tok splits + 3x graph), FFN router megakernel (4-part split, 64-bit s_mask, 384 groups, warp-per-group u_pairs + 2x graph), and DSpark 128x3 router megakernel"
    )]
    #[test]
    fn test_wave4_megakernel_b48_b64_parity() {
        const DIM: usize = 5120;
        const HC_DIM: usize = DIM * 4;
        const MAX_M: usize = 64;
        const N_EXPERTS: usize = 384;
        const TOPK: usize = 6;
        const DSPARK_EXPERTS: usize = 128;
        const DSPARK_TOPK: usize = 3;
        const DSPARK_MAX_GROUPS: usize = 192;
        const GROUP_WS_STRIDE: usize = 384;
        const MAX_TOKS_PER_GROUP: usize = 16;
        const GROUP_WS_LEN: usize = 1 + 2 * GROUP_WS_STRIDE + GROUP_WS_STRIDE * MAX_TOKS_PER_GROUP;
        const ROUTE_SCALE: f32 = 2.5;
        const NORM_EPS: f32 = 1e-6;
        const HC_EPS: f32 = 1e-4;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // 1. `ds_hc_mixes_sinkhorn_fused_bf16` at m = 33, 40, 48, 49, 64 (m_blocks == 2,
        //    tile_done[1], run_two_tok_sinkhorn_20_splits odd/even counts) + 3x graph replay.
        let mut st = 0x5741_5645_3401_0001u64;
        let mut next_hc_f = |scale: f32| -> f32 {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (f32::from(u16::try_from((st >> 48) & 0xFFFF).expect("16b")) * (1.0 / 65536.0) - 0.5)
                * scale
        };
        let hc_fn: Vec<f32> = (0..24 * HC_DIM)
            .map(|_| next_hc_f(0.08) + next_hc_f(1e-3))
            .collect();
        let x_hc: Vec<u16> = (0..MAX_M * HC_DIM)
            .map(|_| bf16::from_f32(next_hc_f(2.5)).to_bits())
            .collect();
        let hc_scale = [0.17f32, 0.23f32, 0.31f32];
        let hc_base: [f32; 24] = std::array::from_fn(|idx| (sh(idx) - 12.0) * 0.05);

        let ref_hc: Vec<([f32; 4], [f32; 4], [f32; 16])> = (0..MAX_M)
            .map(|tok| {
                hc_mixes_cpu_ref_tok(
                    &x_hc[tok * HC_DIM..(tok + 1) * HC_DIM],
                    &hc_fn,
                    &hc_scale,
                    &hc_base,
                    HC_DIM,
                    20,
                    f64::from(NORM_EPS),
                    f64::from(HC_EPS),
                )
            })
            .collect();

        let d_x = DeviceBuf::from_slice(&x_hc, &stream).expect("upload x_hc");
        let d_fn = DeviceBuf::from_slice(&hc_fn, &stream).expect("upload hc_fn");
        let d_scale = DeviceBuf::from_slice(&hc_scale, &stream).expect("upload hc_scale");
        let d_base = DeviceBuf::from_slice(&hc_base, &stream).expect("upload hc_base");
        let mut d_pre = DeviceBuf::<f32>::alloc(MAX_M * 4).expect("alloc d_pre");
        let mut d_post = DeviceBuf::<f32>::alloc(MAX_M * 4).expect("alloc d_post");
        let mut d_comb = DeviceBuf::<f32>::alloc(MAX_M * 16).expect("alloc d_comb");

        for &m in &[33usize, 40, 48, 49, 64] {
            let launch_hc = |s_cur: &CudaStream,
                             pre_p: *mut f32,
                             post_p: *mut f32,
                             comb_p: *mut f32|
             -> Result<()> {
                check_cuda(
                    // SAFETY: persistent device buffers cover `MAX_M = 64 >= m` for `HC_DIM = 20480`.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            d_x.as_ptr(),
                            d_fn.as_ptr(),
                            d_scale.as_ptr(),
                            d_base.as_ptr(),
                            pre_p,
                            post_p,
                            comb_p,
                            0,
                            d32(m),
                            NORM_EPS,
                            HC_EPS,
                            s_cur.raw(),
                        )
                    },
                    "w4_hc_mixes_fused",
                )
            };
            launch_hc(
                &stream,
                d_pre.as_mut_ptr(),
                d_post.as_mut_ptr(),
                d_comb.as_mut_ptr(),
            )
            .expect("launch w4 hc_mixes_fused");

            let mut h_pre = vec![0.0f32; m * 4];
            let mut h_post = vec![0.0f32; m * 4];
            let mut h_comb = vec![0.0f32; m * 16];
            d_pre.copy_prefix_to_host(&mut h_pre, &stream).expect("d2h pre");
            d_post.copy_prefix_to_host(&mut h_post, &stream).expect("d2h post");
            d_comb.copy_prefix_to_host(&mut h_comb, &stream).expect("d2h comb");
            stream.sync().expect("sync w4 hc");

            let mut max_err = 0.0f32;
            for (tok, &(ref_pre, ref_post, ref_comb)) in ref_hc.iter().enumerate().take(m) {
                for slot in 0..4 {
                    let pre_v = h_pre[tok * 4 + slot];
                    let post_v = h_post[tok * 4 + slot];
                    assert!(
                        pre_v.is_finite() && post_v.is_finite(),
                        "W4 hc_mixes non-finite pre/post at m={m} tok={tok} slot={slot}"
                    );
                    max_err = max_err.max((pre_v - ref_pre[slot]).abs());
                    max_err = max_err.max((post_v - ref_post[slot]).abs());
                }
                for slot in 0..16 {
                    let comb_v = h_comb[tok * 16 + slot];
                    assert!(
                        comb_v.is_finite(),
                        "W4 hc_mixes non-finite comb at m={m} tok={tok} slot={slot}"
                    );
                    max_err = max_err.max((comb_v - ref_comb[slot]).abs());
                }
            }
            assert!(
                max_err < 1e-4,
                "W4 hc_mixes_sinkhorn_fused_bf16 max_err={max_err:.3e} >= 1e-4 at m={m}"
            );

            if m == 48 || m == 64 {
                let graph = CudaGraphExec::capture(&stream, |s_cur| {
                    launch_hc(
                        s_cur,
                        d_pre.as_mut_ptr(),
                        d_post.as_mut_ptr(),
                        d_comb.as_mut_ptr(),
                    )
                })
                .expect("capture w4 hc graph");
                for rep in 0..3usize {
                    graph.launch(&stream).expect("replay w4 hc graph");
                    let mut rep_pre = vec![0.0f32; m * 4];
                    let mut rep_post = vec![0.0f32; m * 4];
                    let mut rep_comb = vec![0.0f32; m * 16];
                    d_pre.copy_prefix_to_host(&mut rep_pre, &stream).expect("d2h rep_pre");
                    d_post.copy_prefix_to_host(&mut rep_post, &stream).expect("d2h rep_post");
                    d_comb.copy_prefix_to_host(&mut rep_comb, &stream).expect("d2h rep_comb");
                    stream.sync().expect("sync w4 hc replay");
                    for idx in 0..rep_pre.len() {
                        assert_eq!(
                            rep_pre[idx].to_bits(),
                            h_pre[idx].to_bits(),
                            "W4 hc pre graph replay {rep} diverged at m={m} idx={idx}"
                        );
                        assert_eq!(
                            rep_post[idx].to_bits(),
                            h_post[idx].to_bits(),
                            "W4 hc post graph replay {rep} diverged at m={m} idx={idx}"
                        );
                    }
                    for idx in 0..rep_comb.len() {
                        assert_eq!(
                            rep_comb[idx].to_bits(),
                            h_comb[idx].to_bits(),
                            "W4 hc comb graph replay {rep} diverged at m={m} idx={idx}"
                        );
                    }
                }
            }
        }

        // 2. `ds_ffn_router_hc_megakernel` at m = 48, 53, 64 (4-part split, 64-bit s_mask bits
        //    32..63, MEGA_MAX_GROUPS = 384, coalesced warp-per-group u_pairs, 2x graph replay).
        let mut rng: u64 = 0x5741_5645_3401_0002;
        let inv_sqrt_k = 1.0f32 / sh(DIM).sqrt();
        let h_norm_bf16: Vec<u16> = (0..MAX_M * DIM)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.6).to_bits())
            .collect();
        let gate_w_bf16: Vec<u16> = (0..N_EXPERTS * DIM)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * inv_sqrt_k).to_bits())
            .collect();
        let mut gate_bias = vec![0.0f32; N_EXPERTS];
        for (exp_idx, dst) in gate_bias.iter_mut().enumerate() {
            *dst = match exp_idx {
                10 => 6.0,
                25 => 5.5,
                77 => 5.0,
                _ => -0.5 + 0.002 * sh(exp_idx) + 0.3 * vis_rng_gauss(&mut rng),
            };
        }

        let dummy_plane = DeviceBuf::<u8>::alloc(64).expect("alloc dummy expert plane");
        let uva_set: [usize; 6] = [25, 42, 99, 150, 211, 300];
        let mut experts_host = Vec::with_capacity(N_EXPERTS);
        let mut hbm_mask_host = [0u64; 6];
        for exp_idx in 0..N_EXPERTS {
            let loaded = exp_idx < 380;
            let is_uva = uva_set.contains(&exp_idx);
            let is_hbm = i32::from(loaded && !is_uva);
            if is_hbm != 0 {
                hbm_mask_host[exp_idx / 64] |= 1u64 << (exp_idx % 64);
            }
            experts_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: if loaded {
                    dummy_plane.as_ptr()
                } else {
                    std::ptr::null()
                },
                w1_scale: dummy_plane.as_ptr(),
                w2: dummy_plane.as_ptr(),
                w2_scale: dummy_plane.as_ptr(),
                w3: dummy_plane.as_ptr(),
                w3_scale: dummy_plane.as_ptr(),
                is_hbm,
            });
        }

        let d_h = DeviceBuf::from_slice(&h_norm_bf16, &stream).expect("upload h_norm");
        let d_w = DeviceBuf::from_slice(&gate_w_bf16, &stream).expect("upload gate_w");
        let d_b = DeviceBuf::from_slice(&gate_bias, &stream).expect("upload gate_bias");
        let d_experts = DeviceBuf::from_slice(&experts_host, &stream).expect("upload experts");
        let d_hbm_mask = DeviceBuf::from_slice(&hbm_mask_host, &stream).expect("upload hbm_mask");
        let mut d_uva_miss = DeviceBuf::<i32>::alloc(8).expect("alloc uva_miss");
        let mut d_used_mask = DeviceBuf::<u64>::alloc(6).expect("alloc used_mask");
        let mut d_logits = DeviceBuf::<f32>::alloc(MAX_M * N_EXPERTS).expect("alloc logits");
        let mut d_weights = DeviceBuf::<f32>::alloc(MAX_M * TOPK).expect("alloc weights");
        let mut d_indices = DeviceBuf::<i32>::alloc(MAX_M * TOPK).expect("alloc indices");
        let mut d_group_ws = DeviceBuf::<i32>::alloc(GROUP_WS_LEN).expect("alloc group_ws");

        let mut ref_logits = vec![0.0f32; MAX_M * N_EXPERTS];
        for tok in 0..MAX_M {
            let h_row = &h_norm_bf16[tok * DIM..(tok + 1) * DIM];
            for exp_idx in 0..N_EXPERTS {
                let w_row = &gate_w_bf16[exp_idx * DIM..(exp_idx + 1) * DIM];
                let mut acc = 0.0f64;
                for (&hb, &wb) in h_row.iter().zip(w_row.iter()) {
                    acc += f64::from(bf16::from_bits(hb).to_f32())
                        * f64::from(bf16::from_bits(wb).to_f32());
                }
                ref_logits[tok * N_EXPERTS + exp_idx] = nar32(acc);
            }
        }

        let check_ffn_router = |m: usize,
                                got_logits: &[f32],
                                got_idx: &[i32],
                                got_w: &[f32],
                                got_used: &[u64; 6],
                                got_uva: &[i32; 8],
                                got_gws: &[i32]| {
            let mut max_logit_err = 0.0f32;
            for tok in 0..m {
                for exp_idx in 0..N_EXPERTS {
                    let got_l = got_logits[tok * N_EXPERTS + exp_idx];
                    let ref_l = ref_logits[tok * N_EXPERTS + exp_idx];
                    assert!(
                        got_l.is_finite(),
                        "W4 ffn_router logit non-finite at m={m} tok={tok} exp_idx={exp_idx}"
                    );
                    max_logit_err = max_logit_err.max((got_l - ref_l).abs());
                }
            }
            assert!(
                max_logit_err < 2e-3,
                "W4 ffn_router max_logit_err={max_logit_err:.3e} >= 2e-3 at m={m}"
            );

            let mut exp_used = [0u64; 6];
            let mut exp_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(m * TOPK);
            for tok in 0..m {
                let mut scored: Vec<(f32, f32, usize)> = (0..N_EXPERTS)
                    .map(|exp_idx| {
                        let sc = wave4_router_score(got_logits[tok * N_EXPERTS + exp_idx]);
                        (sc + gate_bias[exp_idx], sc, exp_idx)
                    })
                    .collect();
                scored.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0).then_with(|| lhs.2.cmp(&rhs.2)));
                let sum_w: f32 = scored.iter().take(TOPK).map(|item| item.1).sum();
                let inv = ROUTE_SCALE / (sum_w + 1e-20f32);
                for (slot, &(_, sc, exp_idx)) in scored.iter().take(TOPK).enumerate() {
                    let g_exp = got_idx[tok * TOPK + slot];
                    let g_wt = got_w[tok * TOPK + slot];
                    assert_eq!(
                        g_exp,
                        d32(exp_idx),
                        "W4 ffn_router top-6 expert mismatch at m={m} tok={tok} slot={slot}"
                    );
                    assert!(
                        (g_wt - sc * inv).abs() < 1e-5,
                        "W4 ffn_router weight mismatch at m={m} tok={tok} slot={slot}: got={g_wt} exp={}",
                        sc * inv
                    );
                    exp_used[exp_idx / 64] |= 1u64 << (exp_idx % 64);
                    if !experts_host[exp_idx].w1.is_null() {
                        exp_pairs.push((exp_idx, tok, slot));
                    }
                }
                // Cross-check CPU FP64 top-6 selection whenever margin to 7th place is well-separated.
                let mut ref_scored: Vec<(f32, usize)> = (0..N_EXPERTS)
                    .map(|exp_idx| {
                        let sc = wave4_router_score(ref_logits[tok * N_EXPERTS + exp_idx]);
                        (sc + gate_bias[exp_idx], exp_idx)
                    })
                    .collect();
                ref_scored
                    .sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0).then_with(|| lhs.1.cmp(&rhs.1)));
                if ref_scored[TOPK - 1].0 - ref_scored[TOPK].0 > 2e-2 {
                    let mut ref_top: Vec<i32> =
                        ref_scored.iter().take(TOPK).map(|x| d32(x.1)).collect();
                    let mut got_top: Vec<i32> =
                        got_idx[tok * TOPK..(tok + 1) * TOPK].to_vec();
                    ref_top.sort_unstable();
                    got_top.sort_unstable();
                    assert_eq!(
                        got_top, ref_top,
                        "W4 ffn_router CPU FP64 top-6 set mismatch at m={m} tok={tok}"
                    );
                }
            }
            assert_eq!(
                got_used, &exp_used,
                "W4 ffn_router used_mask_out mismatch at m={m}"
            );

            let per_exp_groups = wave4_verify_group_ws(
                got_gws,
                &mut exp_pairs,
                &experts_host,
                m,
                TOPK,
                GROUP_WS_STRIDE,
                "W4 ffn_router",
            );
            let exp_parts = m.div_ceil(MAX_TOKS_PER_GROUP);
            assert_eq!(
                per_exp_groups[10], exp_parts,
                "W4 hot HBM expert 10 must split into {exp_parts} parts at m={m}"
            );
            assert_eq!(
                per_exp_groups[25], exp_parts,
                "W4 hot UVA expert 25 must split into {exp_parts} parts at m={m}"
            );
            assert_eq!(
                per_exp_groups[77], exp_parts,
                "W4 hot HBM expert 77 must split into {exp_parts} parts at m={m}"
            );

            let mut saw_hot_uva25 = false;
            let mut seen_uva: Vec<usize> = Vec::new();
            for &uva_e in got_uva {
                if uva_e >= 0 {
                    let ue = uz(uva_e);
                    assert!(
                        uva_set.contains(&ue),
                        "W4 ffn_router uva_miss_out listed non-UVA expert {ue} at m={m}"
                    );
                    assert!(
                        !seen_uva.contains(&ue),
                        "W4 ffn_router duplicate UVA miss {ue} at m={m}: {got_uva:?}"
                    );
                    seen_uva.push(ue);
                    if ue == 25 {
                        saw_hot_uva25 = true;
                    }
                }
            }
            assert!(
                saw_hot_uva25,
                "W4 ffn_router uva_miss_out must contain hot UVA expert 25 at m={m}"
            );
        };

        for (case_idx, &m) in [48usize, 53, 64].iter().enumerate() {
            let mask_ptr = if (case_idx & 1) == 0 {
                d_hbm_mask.as_ptr()
            } else {
                std::ptr::null()
            };
            check_cuda(
                // SAFETY: all device buffers are 256B-aligned and sized for `MAX_M = 64 >= m`.
                unsafe {
                    ffi::ds_ffn_router_hc_megakernel(
                        d_h.as_ptr(),
                        d_w.as_ptr(),
                        d_b.as_ptr(),
                        d_experts.as_ptr(),
                        mask_ptr,
                        d_uva_miss.as_mut_ptr(),
                        d_used_mask.as_mut_ptr(),
                        d_logits.as_mut_ptr(),
                        d_weights.as_mut_ptr(),
                        d_indices.as_mut_ptr(),
                        d_group_ws.as_mut_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0,
                        d32(m),
                        ROUTE_SCALE,
                        NORM_EPS,
                        HC_EPS,
                        stream.raw(),
                    )
                },
                "w4_ffn_router_tc",
            )
            .expect("launch w4 ffn_router_tc");

            let mut got_logits = vec![0.0f32; m * N_EXPERTS];
            let mut got_idx = vec![0i32; m * TOPK];
            let mut got_w = vec![0.0f32; m * TOPK];
            let mut got_used = [0u64; 6];
            let mut got_uva = [0i32; 8];
            let mut got_gws = vec![0i32; GROUP_WS_LEN];
            d_logits
                .copy_prefix_to_host(&mut got_logits, &stream)
                .expect("d2h ffn logits");
            d_indices
                .copy_prefix_to_host(&mut got_idx, &stream)
                .expect("d2h ffn idx");
            d_weights
                .copy_prefix_to_host(&mut got_w, &stream)
                .expect("d2h ffn weights");
            d_used_mask
                .copy_to_host(&mut got_used, &stream)
                .expect("d2h ffn used");
            d_uva_miss
                .copy_to_host(&mut got_uva, &stream)
                .expect("d2h ffn uva");
            d_group_ws
                .copy_to_host(&mut got_gws, &stream)
                .expect("d2h ffn gws");
            stream.sync().expect("sync w4 ffn_router");

            check_ffn_router(
                m,
                &got_logits,
                &got_idx,
                &got_w,
                &got_used,
                &got_uva,
                &got_gws,
            );

            if m == 48 || m == 64 {
                let graph = CudaGraphExec::capture(&stream, |s_cur| {
                    check_cuda(
                        // SAFETY: persistent device buffers live across capture and replays.
                        unsafe {
                            ffi::ds_ffn_router_hc_megakernel(
                                d_h.as_ptr(),
                                d_w.as_ptr(),
                                d_b.as_ptr(),
                                d_experts.as_ptr(),
                                mask_ptr,
                                d_uva_miss.as_mut_ptr(),
                                d_used_mask.as_mut_ptr(),
                                d_logits.as_mut_ptr(),
                                d_weights.as_mut_ptr(),
                                d_indices.as_mut_ptr(),
                                d_group_ws.as_mut_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                0,
                                d32(m),
                                ROUTE_SCALE,
                                NORM_EPS,
                                HC_EPS,
                                s_cur.raw(),
                            )
                        },
                        "w4_ffn_router_graph",
                    )
                })
                .expect("capture w4 ffn_router graph");

                for rep in 0..2usize {
                    graph.launch(&stream).expect("replay w4 ffn_router graph");
                    let mut replay_logits = vec![0.0f32; m * N_EXPERTS];
                    let mut replay_idx = vec![0i32; m * TOPK];
                    let mut replay_w = vec![0.0f32; m * TOPK];
                    let mut replay_used = [0u64; 6];
                    let mut replay_uva = [0i32; 8];
                    let mut replay_gws = vec![0i32; GROUP_WS_LEN];
                    d_logits
                        .copy_prefix_to_host(&mut replay_logits, &stream)
                        .expect("d2h replay ffn logits");
                    d_indices
                        .copy_prefix_to_host(&mut replay_idx, &stream)
                        .expect("d2h replay ffn idx");
                    d_weights
                        .copy_prefix_to_host(&mut replay_w, &stream)
                        .expect("d2h replay ffn w");
                    d_used_mask
                        .copy_to_host(&mut replay_used, &stream)
                        .expect("d2h replay ffn used");
                    d_uva_miss
                        .copy_to_host(&mut replay_uva, &stream)
                        .expect("d2h replay ffn uva");
                    d_group_ws
                        .copy_to_host(&mut replay_gws, &stream)
                        .expect("d2h replay ffn gws");
                    stream.sync().expect("sync w4 ffn replay");

                    for idx in 0..replay_logits.len() {
                        assert_eq!(
                            replay_logits[idx].to_bits(),
                            got_logits[idx].to_bits(),
                            "W4 ffn_router graph replay {rep} logits diverged at m={m} idx={idx}"
                        );
                    }
                    assert_eq!(
                        replay_idx, got_idx,
                        "W4 ffn_router graph replay {rep} indices diverged at m={m}"
                    );
                    for idx in 0..replay_w.len() {
                        assert_eq!(
                            replay_w[idx].to_bits(),
                            got_w[idx].to_bits(),
                            "W4 ffn_router graph replay {rep} weights diverged at m={m} idx={idx}"
                        );
                    }
                    assert_eq!(
                        replay_used, got_used,
                        "W4 ffn_router graph replay {rep} used_mask diverged at m={m}"
                    );
                    assert_eq!(
                        replay_gws[0], got_gws[0],
                        "W4 ffn_router graph replay {rep} group_ws num_u diverged at m={m}"
                    );
                    check_ffn_router(
                        m,
                        &replay_logits,
                        &replay_idx,
                        &replay_w,
                        &replay_used,
                        &replay_uva,
                        &replay_gws,
                    );
                }
            }
        }

        // Also verify fused router + HC (`h_b_hc != null` -> `ffn_router_hc_megakernel_32`) at m = 64.
        check_cuda(
            // SAFETY: all device buffers cover `MAX_M = 64`, `DIM = 5120`, `HC_DIM = 20480`.
            unsafe {
                ffi::ds_ffn_router_hc_megakernel(
                    d_h.as_ptr(),
                    d_w.as_ptr(),
                    d_b.as_ptr(),
                    d_experts.as_ptr(),
                    d_hbm_mask.as_ptr(),
                    d_uva_miss.as_mut_ptr(),
                    d_used_mask.as_mut_ptr(),
                    d_logits.as_mut_ptr(),
                    d_weights.as_mut_ptr(),
                    d_indices.as_mut_ptr(),
                    d_group_ws.as_mut_ptr(),
                    d_x.as_ptr(),
                    d_fn.as_ptr(),
                    d_scale.as_ptr(),
                    d_base.as_ptr(),
                    d_pre.as_mut_ptr(),
                    d_post.as_mut_ptr(),
                    d_comb.as_mut_ptr(),
                    1,
                    d32(MAX_M),
                    ROUTE_SCALE,
                    NORM_EPS,
                    HC_EPS,
                    stream.raw(),
                )
            },
            "w4_ffn_router_hc_fused_64",
        )
        .expect("launch w4 ffn_router_hc fused m=64");
        let mut f64_logits = vec![0.0f32; MAX_M * N_EXPERTS];
        let mut f64_idx = vec![0i32; MAX_M * TOPK];
        let mut f64_w = vec![0.0f32; MAX_M * TOPK];
        let mut f64_used = [0u64; 6];
        let mut f64_uva = [0i32; 8];
        let mut f64_gws = vec![0i32; GROUP_WS_LEN];
        let mut f64_pre = vec![0.0f32; MAX_M * 4];
        let mut f64_post = vec![0.0f32; MAX_M * 4];
        let mut f64_comb = vec![0.0f32; MAX_M * 16];
        d_logits.copy_to_host(&mut f64_logits, &stream).expect("d2h f64 logits");
        d_indices.copy_to_host(&mut f64_idx, &stream).expect("d2h f64 idx");
        d_weights.copy_to_host(&mut f64_w, &stream).expect("d2h f64 w");
        d_used_mask.copy_to_host(&mut f64_used, &stream).expect("d2h f64 used");
        d_uva_miss.copy_to_host(&mut f64_uva, &stream).expect("d2h f64 uva");
        d_group_ws.copy_to_host(&mut f64_gws, &stream).expect("d2h f64 gws");
        d_pre.copy_to_host(&mut f64_pre, &stream).expect("d2h f64 pre");
        d_post.copy_to_host(&mut f64_post, &stream).expect("d2h f64 post");
        d_comb.copy_to_host(&mut f64_comb, &stream).expect("d2h f64 comb");
        stream.sync().expect("sync w4 fused 64");
        check_ffn_router(
            MAX_M,
            &f64_logits,
            &f64_idx,
            &f64_w,
            &f64_used,
            &f64_uva,
            &f64_gws,
        );
        let mut fused_hc_err = 0.0f32;
        for (tok, &(ref_pre, ref_post, ref_comb)) in ref_hc.iter().enumerate() {
            for slot in 0..4 {
                fused_hc_err = fused_hc_err.max((f64_pre[tok * 4 + slot] - ref_pre[slot]).abs());
                fused_hc_err = fused_hc_err.max((f64_post[tok * 4 + slot] - ref_post[slot]).abs());
            }
            for slot in 0..16 {
                fused_hc_err =
                    fused_hc_err.max((f64_comb[tok * 16 + slot] - ref_comb[slot]).abs());
            }
        }
        assert!(
            fused_hc_err < 1e-4,
            "W4 fused ffn_router_hc_megakernel_32 HC max_err={fused_hc_err:.3e} >= 1e-4 at m=64"
        );

        // 3. `ds_dspark_router_megakernel` at m = 40, 48, 64 (128 experts, topk = 3,
        //    DSPARK_MAX_GROUPS = 192, including forced 4-part splitting at m = 64).
        let dspark_w_bf16: Vec<u16> = (0..DSPARK_EXPERTS * DIM)
            .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * inv_sqrt_k).to_bits())
            .collect();
        let mut dspark_bias = vec![0.0f32; DSPARK_EXPERTS];
        for (exp_idx, dst) in dspark_bias.iter_mut().enumerate() {
            *dst = match exp_idx {
                5 => 6.0,
                17 => 5.5,
                _ => -0.5 + 0.004 * sh(exp_idx) + 0.3 * vis_rng_gauss(&mut rng),
            };
        }
        let dspark_uva_set: [usize; 4] = [17, 41, 88, 113];
        let mut dspark_experts_host = Vec::with_capacity(DSPARK_EXPERTS);
        for exp_idx in 0..DSPARK_EXPERTS {
            let loaded = exp_idx < 126;
            let is_uva = dspark_uva_set.contains(&exp_idx);
            dspark_experts_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: if loaded {
                    dummy_plane.as_ptr()
                } else {
                    std::ptr::null()
                },
                w1_scale: dummy_plane.as_ptr(),
                w2: dummy_plane.as_ptr(),
                w2_scale: dummy_plane.as_ptr(),
                w3: dummy_plane.as_ptr(),
                w3_scale: dummy_plane.as_ptr(),
                is_hbm: i32::from(loaded && !is_uva),
            });
        }
        let mut ref_dspark_logits = vec![0.0f32; MAX_M * DSPARK_EXPERTS];
        for tok in 0..MAX_M {
            let h_row = &h_norm_bf16[tok * DIM..(tok + 1) * DIM];
            for exp_idx in 0..DSPARK_EXPERTS {
                let w_row = &dspark_w_bf16[exp_idx * DIM..(exp_idx + 1) * DIM];
                let mut acc = 0.0f64;
                for (&hb, &wb) in h_row.iter().zip(w_row.iter()) {
                    acc += f64::from(bf16::from_bits(hb).to_f32())
                        * f64::from(bf16::from_bits(wb).to_f32());
                }
                ref_dspark_logits[tok * DSPARK_EXPERTS + exp_idx] = nar32(acc);
            }
        }

        let d_dspark_w = DeviceBuf::from_slice(&dspark_w_bf16, &stream).expect("upload dspark_w");
        let d_dspark_bias =
            DeviceBuf::from_slice(&dspark_bias, &stream).expect("upload dspark_bias");
        let d_dspark_experts =
            DeviceBuf::from_slice(&dspark_experts_host, &stream).expect("upload dspark_experts");
        let mut d_dspark_logits =
            DeviceBuf::<f32>::alloc(MAX_M * DSPARK_EXPERTS).expect("alloc dspark_logits");
        let mut d_dspark_weights =
            DeviceBuf::<f32>::alloc(MAX_M * DSPARK_TOPK).expect("alloc dspark_weights");
        let mut d_dspark_indices =
            DeviceBuf::<i32>::alloc(MAX_M * DSPARK_TOPK).expect("alloc dspark_indices");

        for &m in &[40usize, 48, 64] {
            check_cuda(
                // SAFETY: all device buffers sized for `MAX_M = 64 >= m`, `DSPARK_EXPERTS = 128`, `DIM = 5120`.
                unsafe {
                    ffi::ds_dspark_router_megakernel(
                        d_h.as_ptr(),
                        d_dspark_w.as_ptr(),
                        d_dspark_bias.as_ptr(),
                        d_dspark_experts.as_ptr(),
                        d_dspark_logits.as_mut_ptr(),
                        d_dspark_weights.as_mut_ptr(),
                        d_dspark_indices.as_mut_ptr(),
                        d_group_ws.as_mut_ptr(),
                        0,
                        d32(m),
                        ROUTE_SCALE,
                        stream.raw(),
                    )
                },
                "w4_dspark_router",
            )
            .expect("launch w4 dspark_router");

            let mut got_dspark_logits = vec![0.0f32; m * DSPARK_EXPERTS];
            let mut got_dspark_idx = vec![0i32; m * DSPARK_TOPK];
            let mut got_dspark_wts = vec![0.0f32; m * DSPARK_TOPK];
            let mut got_dspark_gws = vec![0i32; GROUP_WS_LEN];
            d_dspark_logits
                .copy_prefix_to_host(&mut got_dspark_logits, &stream)
                .expect("d2h dspark logits");
            d_dspark_indices
                .copy_prefix_to_host(&mut got_dspark_idx, &stream)
                .expect("d2h dspark idx");
            d_dspark_weights
                .copy_prefix_to_host(&mut got_dspark_wts, &stream)
                .expect("d2h dspark wts");
            d_group_ws
                .copy_to_host(&mut got_dspark_gws, &stream)
                .expect("d2h dspark gws");
            stream.sync().expect("sync w4 dspark_router");

            let mut max_err = 0.0f32;
            let mut exp_pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(m * DSPARK_TOPK);
            for tok in 0..m {
                for exp_idx in 0..DSPARK_EXPERTS {
                    let logit_v = got_dspark_logits[tok * DSPARK_EXPERTS + exp_idx];
                    let ref_logit_v = ref_dspark_logits[tok * DSPARK_EXPERTS + exp_idx];
                    assert!(
                        logit_v.is_finite(),
                        "W4 dspark_router logit non-finite at m={m} tok={tok} exp_idx={exp_idx}"
                    );
                    max_err = max_err.max((logit_v - ref_logit_v).abs());
                }
                let mut scored: Vec<(f32, f32, usize)> = (0..DSPARK_EXPERTS)
                    .map(|exp_idx| {
                        let sc =
                            wave4_router_score(got_dspark_logits[tok * DSPARK_EXPERTS + exp_idx]);
                        (sc + dspark_bias[exp_idx], sc, exp_idx)
                    })
                    .collect();
                scored.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0).then_with(|| lhs.2.cmp(&rhs.2)));
                let sum_w: f32 = scored.iter().take(DSPARK_TOPK).map(|item| item.1).sum();
                let inv = ROUTE_SCALE / (sum_w + 1e-20f32);
                for (slot, &(_, sc, exp_idx)) in scored.iter().take(DSPARK_TOPK).enumerate() {
                    assert_eq!(
                        got_dspark_idx[tok * DSPARK_TOPK + slot],
                        d32(exp_idx),
                        "W4 dspark_router top-3 index mismatch at m={m} tok={tok} slot={slot}"
                    );
                    assert!(
                        (got_dspark_wts[tok * DSPARK_TOPK + slot] - sc * inv).abs() < 1e-5,
                        "W4 dspark_router weight mismatch at m={m} tok={tok} slot={slot}"
                    );
                    if !dspark_experts_host[exp_idx].w1.is_null() {
                        exp_pairs.push((exp_idx, tok, slot));
                    }
                }
            }
            assert!(
                max_err < 2e-3,
                "W4 dspark_router max_logit_err={max_err:.3e} >= 2e-3 at m={m}"
            );

            let per_exp = wave4_verify_group_ws(
                &got_dspark_gws,
                &mut exp_pairs,
                &dspark_experts_host,
                m,
                DSPARK_TOPK,
                DSPARK_MAX_GROUPS,
                "W4 dspark_router",
            );
            let exp_parts = m.div_ceil(MAX_TOKS_PER_GROUP);
            assert_eq!(
                per_exp[5], exp_parts,
                "W4 dspark hot HBM expert 5 must split into {exp_parts} parts at m={m}"
            );
            assert_eq!(
                per_exp[17], exp_parts,
                "W4 dspark hot UVA expert 17 must split into {exp_parts} parts at m={m}"
            );

            if m == 64 {
                let graph = CudaGraphExec::capture(&stream, |s_cur| {
                    check_cuda(
                        // SAFETY: persistent device buffers live across capture and replays.
                        unsafe {
                            ffi::ds_dspark_router_megakernel(
                                d_h.as_ptr(),
                                d_dspark_w.as_ptr(),
                                d_dspark_bias.as_ptr(),
                                d_dspark_experts.as_ptr(),
                                d_dspark_logits.as_mut_ptr(),
                                d_dspark_weights.as_mut_ptr(),
                                d_dspark_indices.as_mut_ptr(),
                                d_group_ws.as_mut_ptr(),
                                0,
                                d32(m),
                                ROUTE_SCALE,
                                s_cur.raw(),
                            )
                        },
                        "w4_dspark_router_graph",
                    )
                })
                .expect("capture w4 dspark_router graph");
                for rep in 0..2usize {
                    graph.launch(&stream).expect("replay w4 dspark_router graph");
                    let mut replay_dspark_logits = vec![0.0f32; m * DSPARK_EXPERTS];
                    let mut replay_dspark_idx = vec![0i32; m * DSPARK_TOPK];
                    let mut replay_dspark_wts = vec![0.0f32; m * DSPARK_TOPK];
                    let mut replay_dspark_gws = vec![0i32; GROUP_WS_LEN];
                    d_dspark_logits
                        .copy_prefix_to_host(&mut replay_dspark_logits, &stream)
                        .expect("d2h replay dspark logits");
                    d_dspark_indices
                        .copy_prefix_to_host(&mut replay_dspark_idx, &stream)
                        .expect("d2h replay dspark idx");
                    d_dspark_weights
                        .copy_prefix_to_host(&mut replay_dspark_wts, &stream)
                        .expect("d2h replay dspark wts");
                    d_group_ws
                        .copy_to_host(&mut replay_dspark_gws, &stream)
                        .expect("d2h replay dspark gws");
                    stream.sync().expect("sync w4 dspark replay");
                    for idx in 0..replay_dspark_logits.len() {
                        assert_eq!(
                            replay_dspark_logits[idx].to_bits(),
                            got_dspark_logits[idx].to_bits(),
                            "W4 dspark_router graph replay {rep} logits diverged at idx={idx}"
                        );
                    }
                    assert_eq!(
                        replay_dspark_idx, got_dspark_idx,
                        "W4 dspark_router graph replay {rep} indices diverged"
                    );
                    for idx in 0..replay_dspark_wts.len() {
                        assert_eq!(
                            replay_dspark_wts[idx].to_bits(),
                            got_dspark_wts[idx].to_bits(),
                            "W4 dspark_router graph replay {rep} weights diverged at idx={idx}"
                        );
                    }
                    assert_eq!(
                        replay_dspark_gws[0], got_dspark_gws[0],
                        "W4 dspark_router graph replay {rep} num_u diverged"
                    );
                    let mut replay_exp = exp_pairs.clone();
                    let replay_per_exp = wave4_verify_group_ws(
                        &replay_dspark_gws,
                        &mut replay_exp,
                        &dspark_experts_host,
                        m,
                        DSPARK_TOPK,
                        DSPARK_MAX_GROUPS,
                        "W4 dspark_router replay",
                    );
                    assert_eq!(
                        replay_per_exp[5], exp_parts,
                        "W4 dspark replay {rep} hot HBM expert 5 split count mismatch"
                    );
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 4 SM120 MXFP8 decode GEMM M_TILES=3,4 (m=33..64, K_SPLIT=1,4) across all 6 hot TP=4 main/aux shapes and grouped wo_a with CPU FP64 parity and 3x CUDA-Graph replays"
    )]
    #[test]
    fn test_wave4_fp8_decode_sm120_b48_b64_parity() {
        const MAX_M: usize = 64;
        const MS_TO_TEST: &[usize] = &[33, 40, 48, 49, 60, 64];

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        let fp8_pos_lut: [f32; 127] = std::array::from_fn(|code| {
            ref_fp8_e4m3fn_decode(u8::try_from(code).expect("code in 0..127"))
        });
        let fp8_lut: [u8; 16] = [
            0x28, 0x30, 0x34, 0x38, 0x3C, 0x2C, 0x24, 0x40,
            0xA8, 0xB0, 0xB4, 0xB8, 0xBC, 0xAC, 0xA4, 0x20,
        ];
        let shapes: &[(usize, usize, bool)] = &[
            (1792, 5120, false), // wqa + wkv (K_SPLIT=4)
            (8192, 1280, false), // wqb (K_SPLIT=1)
            (5120, 2048, false), // wo_b (K_SPLIT=1)
            (1152, 5120, true),  // shared w13 aux (K_SPLIT=4)
            (5120, 576, true),   // shared w2 aux (K_SPLIT=1, has_half=true)
            (4096, 1280, false), // idx wq (K_SPLIT=1)
        ];
        let mut rng: u64 = 0x5741_5645_3402_0001;

        for &(n_dim, k_dim, use_aux) in shapes {
            let a_bf16: Vec<u16> = (0..MAX_M * k_dim)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.4).to_bits())
                .collect();
            let a_mxfp8_deq: Vec<Vec<f32>> = (0..MAX_M)
                .map(|row| {
                    wave4_quant_mxfp8_deq_row(&a_bf16[row * k_dim..(row + 1) * k_dim], &fp8_pos_lut)
                })
                .collect();
            let mut b_fp8 = vec![0u8; n_dim * k_dim];
            for (idx, dst) in b_fp8.iter_mut().enumerate() {
                *dst = fp8_lut[(idx * 13 + (idx >> 6) * 5 + 7) & 15];
            }
            let s_cols = k_dim / 32;
            let s_rows = n_dim / 32;
            let mut b_sf = vec![0u8; s_rows * s_cols];
            for (idx, dst) in b_sf.iter_mut().enumerate() {
                *dst = u8::try_from(118 + ((idx * 7 + 3) & 3)).expect("ue8m0 scale");
            }

            let d_a = DeviceBuf::from_slice(&a_bf16, &stream).expect("upload a");
            let d_b = DeviceBuf::from_slice(&b_fp8, &stream).expect("upload b_fp8");
            let d_raw_scales = DeviceBuf::from_slice(&b_sf, &stream).expect("upload b_sf");
            // SAFETY: pure size query for valid shape `(n_dim, k_dim)`.
            let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_dim), d32(k_dim)) };
            let mut d_swizzled = DeviceBuf::<u8>::alloc(sw_bytes).expect("alloc b_sw");
            check_cuda(
                // SAFETY: `d_raw_scales` and `d_swizzled` are live device buffers for `(n_dim, k_dim)`.
                unsafe {
                    ffi::ds_swizzle_fp8_blk32_scales(
                        d_raw_scales.as_ptr(),
                        d_swizzled.as_mut_ptr(),
                        d32(n_dim),
                        d32(k_dim),
                        stream.raw(),
                    )
                },
                "w4_swizzle_fp8",
            )
            .expect("swizzle b scales");
            let mut d_c = DeviceBuf::<u16>::alloc(MAX_M * n_dim).expect("alloc c");

            let check_cols: Vec<usize> = (0..n_dim)
                .step_by((n_dim / 32).max(1))
                .chain([n_dim - 1])
                .collect();
            let mut ref_c_bf16 = vec![0.0f32; MAX_M * check_cols.len()];
            let mut ref_c_mxfp8 = vec![0.0f32; MAX_M * check_cols.len()];
            for (col_i, &col) in check_cols.iter().enumerate() {
                let s_row = col / 32;
                let mut b_deq = vec![0.0f32; k_dim];
                for blk in 0..s_cols {
                    let scale = ref_ue8m0_to_f32(b_sf[s_row * s_cols + blk]);
                    for lane in 0..32 {
                        b_deq[blk * 32 + lane] =
                            ref_fp8_e4m3fn_decode(b_fp8[col * k_dim + blk * 32 + lane]) * scale;
                    }
                }
                for row in 0..MAX_M {
                    let a_row = &a_bf16[row * k_dim..(row + 1) * k_dim];
                    let mut acc_bf16 = 0.0f64;
                    let mut acc_mxfp8 = 0.0f64;
                    for ((&ab, &aq), &bv) in a_row
                        .iter()
                        .zip(&a_mxfp8_deq[row])
                        .zip(&b_deq)
                    {
                        let bv_f64 = f64::from(bv);
                        acc_bf16 += f64::from(bf16::from_bits(ab).to_f32()) * bv_f64;
                        acc_mxfp8 += f64::from(aq) * bv_f64;
                    }
                    ref_c_bf16[row * check_cols.len() + col_i] = nar32(acc_bf16);
                    ref_c_mxfp8[row * check_cols.len() + col_i] = nar32(acc_mxfp8);
                }
            }

            let launch_one = |m: usize, s_cur: &CudaStream, c_ptr: *mut u16| -> Result<()> {
                let rc = if use_aux {
                    // SAFETY: all device buffers sized for `MAX_M >= m, n_dim, k_dim`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            d_a.as_ptr(),
                            d_b.as_ptr(),
                            d_swizzled.as_ptr(),
                            c_ptr,
                            d32(m),
                            d32(n_dim),
                            d32(k_dim),
                            s_cur.raw(),
                        )
                    }
                } else {
                    // SAFETY: all device buffers sized for `MAX_M >= m, n_dim, k_dim`.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            d_a.as_ptr(),
                            d_b.as_ptr(),
                            d_swizzled.as_ptr(),
                            c_ptr,
                            d32(m),
                            d32(n_dim),
                            d32(k_dim),
                            s_cur.raw(),
                        )
                    }
                };
                check_cuda(rc, "w4_mxfp8_decode_gemm")
            };

            for &m in MS_TO_TEST {
                launch_one(m, &stream, d_c.as_mut_ptr()).expect("launch w4 fp8 decode gemm");
                let mut got_bf16 = vec![0u16; m * n_dim];
                d_c.copy_prefix_to_host(&mut got_bf16, &stream).expect("d2h c");
                stream.sync().expect("sync w4 fp8 decode");

                let mut got_sub = Vec::with_capacity(m * check_cols.len());
                let mut exp_bf16 = Vec::with_capacity(m * check_cols.len());
                let mut exp_mxfp8 = Vec::with_capacity(m * check_cols.len());
                for row in 0..m {
                    for (col_i, &col) in check_cols.iter().enumerate() {
                        let val = bf16::from_bits(got_bf16[row * n_dim + col]).to_f32();
                        assert!(
                            val.is_finite(),
                            "W4 FP8 decode GEMM non-finite (n={n_dim},k={k_dim},aux={use_aux},m={m}) row={row} col={col}"
                        );
                        got_sub.push(val);
                        exp_bf16.push(ref_c_bf16[row * check_cols.len() + col_i]);
                        exp_mxfp8.push(ref_c_mxfp8[row * check_cols.len() + col_i]);
                    }
                }
                let (cos_bf16, max_abs_bf16) = verify_mla_row_metrics(&got_sub, &exp_bf16);
                assert!(
                    cos_bf16 > 0.995 && max_abs_bf16 < 5e-2,
                    "W4 FP8 decode GEMM vs BF16 ref failed (n={n_dim},k={k_dim},aux={use_aux},m={m}): cos={cos_bf16:.6} max_abs={max_abs_bf16:.3e}"
                );
                let (cos_mx, max_abs_mx) = verify_mla_row_metrics(&got_sub, &exp_mxfp8);
                assert!(
                    cos_mx > 0.9999 && max_abs_mx < 2e-2,
                    "W4 FP8 decode GEMM vs MXFP8-quant ref failed (n={n_dim},k={k_dim},aux={use_aux},m={m}): cos={cos_mx:.6} max_abs={max_abs_mx:.3e}"
                );

                if m == 48 || m == 64 {
                    let graph = CudaGraphExec::capture(&stream, |s_cur| {
                        launch_one(m, s_cur, d_c.as_mut_ptr())
                    })
                    .expect("capture w4 fp8 decode graph");
                    for rep in 0..3usize {
                        graph.launch(&stream).expect("replay w4 fp8 decode graph");
                        let mut rep_bf16 = vec![0u16; m * n_dim];
                        d_c.copy_prefix_to_host(&mut rep_bf16, &stream)
                            .expect("d2h rep_c");
                        stream.sync().expect("sync w4 fp8 graph replay");
                        assert_eq!(
                            rep_bf16, got_bf16,
                            "W4 FP8 decode GEMM graph replay {rep} diverged at (n={n_dim},k={k_dim},aux={use_aux},m={m})"
                        );
                    }
                }
            }
        }

        // Grouped wo_a TP=4 production shape (`o_groups = 2, o_lora_rank = 1024, group_in_dim = 4096`,
        // `K_SPLIT = 4, batch_count = 2`) across m = 33..64 + 3x CUDA-Graph replay at m = 48, 64.
        {
            const O_GROUPS: usize = 2;
            const LORA: usize = 1024;
            const G_IN: usize = 4096;
            let o_bf16: Vec<u16> = (0..MAX_M * O_GROUPS * G_IN)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.35).to_bits())
                .collect();
            let mut w_fp8 = vec![0u8; O_GROUPS * LORA * G_IN];
            for (idx, dst) in w_fp8.iter_mut().enumerate() {
                *dst = fp8_lut[(idx * 11 + (idx >> 5) * 3 + 1) & 15];
            }
            let s_cols = G_IN / 32;
            let s_rows = LORA / 32;
            let mut w_sf = vec![0u8; O_GROUPS * s_rows * s_cols];
            for (idx, dst) in w_sf.iter_mut().enumerate() {
                *dst = u8::try_from(118 + ((idx * 5 + 1) & 3)).expect("wo_a scale");
            }
            // SAFETY: pure size query for one group `(LORA, G_IN)`.
            let grp_sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(LORA), d32(G_IN)) };
            let d_o = DeviceBuf::from_slice(&o_bf16, &stream).expect("upload o");
            let d_w = DeviceBuf::from_slice(&w_fp8, &stream).expect("upload wo_a");
            let d_raw_sf = DeviceBuf::from_slice(&w_sf, &stream).expect("upload wo_a_sf");
            let mut d_sw_sf =
                DeviceBuf::<u8>::alloc(O_GROUPS * grp_sw_bytes).expect("alloc wo_a_sw");
            for grp in 0..O_GROUPS {
                // SAFETY: `grp * s_rows * s_cols` lies inside `d_raw_sf`.
                let src_p = unsafe { d_raw_sf.as_ptr().add(grp * s_rows * s_cols) };
                // SAFETY: `grp * grp_sw_bytes` lies inside `d_sw_sf`.
                let dst_p = unsafe { d_sw_sf.as_mut_ptr().add(grp * grp_sw_bytes) };
                check_cuda(
                    // SAFETY: each group slice is in bounds of `d_raw_sf` and `d_sw_sf`.
                    unsafe {
                        ffi::ds_swizzle_fp8_blk32_scales(
                            src_p,
                            dst_p,
                            d32(LORA),
                            d32(G_IN),
                            stream.raw(),
                        )
                    },
                    "w4_swizzle_wo_a",
                )
                .expect("swizzle w4 wo_a");
            }
            let mut d_out =
                DeviceBuf::<u16>::alloc(MAX_M * O_GROUPS * LORA).expect("alloc wo_a out");

            for &m in MS_TO_TEST {
                check_cuda(
                    // SAFETY: device buffers sized for `MAX_M = 64 >= m, O_GROUPS=2, LORA=1024, G_IN=4096`.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                            d_o.as_ptr(),
                            d_w.as_ptr(),
                            d_sw_sf.as_ptr(),
                            d_out.as_mut_ptr(),
                            d32(m),
                            d32(O_GROUPS),
                            d32(LORA),
                            d32(G_IN),
                            stream.raw(),
                        )
                    },
                    "w4_grouped_wo_a_mxfp8",
                )
                .expect("launch w4 grouped_wo_a");
                let mut got = vec![0u16; m * O_GROUPS * LORA];
                d_out
                    .copy_prefix_to_host(&mut got, &stream)
                    .expect("d2h w4 wo_a out");
                stream.sync().expect("sync w4 wo_a");

                let check_rows: Vec<usize> = [0usize, 15, 16, 31, 32, 47, 48, m - 1]
                    .into_iter()
                    .filter(|&row| row < m)
                    .collect();
                let mut got_v = Vec::new();
                let mut exp_bf16_v = Vec::new();
                let mut exp_mx_v = Vec::new();
                for &tok in &check_rows {
                    for grp in 0..O_GROUPS {
                        let a_row =
                            &o_bf16[(tok * O_GROUPS + grp) * G_IN..(tok * O_GROUPS + grp + 1) * G_IN];
                        let a_deq = wave4_quant_mxfp8_deq_row(a_row, &fp8_pos_lut);
                        for col in (0..LORA).step_by(64).chain([LORA - 1]) {
                            let sr = col / 32;
                            let mut acc_bf16 = 0.0f64;
                            let mut acc_mx = 0.0f64;
                            for blk in 0..s_cols {
                                let sc =
                                    ref_ue8m0_to_f32(w_sf[(grp * s_rows + sr) * s_cols + blk]);
                                for lane in 0..32 {
                                    let bv = f64::from(
                                        ref_fp8_e4m3fn_decode(
                                            w_fp8[(grp * LORA + col) * G_IN + blk * 32 + lane],
                                        ) * sc,
                                    );
                                    acc_bf16 +=
                                        f64::from(bf16::from_bits(a_row[blk * 32 + lane]).to_f32())
                                            * bv;
                                    acc_mx += f64::from(a_deq[blk * 32 + lane]) * bv;
                                }
                            }
                            got_v.push(
                                bf16::from_bits(got[tok * (O_GROUPS * LORA) + grp * LORA + col])
                                    .to_f32(),
                            );
                            exp_bf16_v.push(nar32(acc_bf16));
                            exp_mx_v.push(nar32(acc_mx));
                        }
                    }
                }
                let (cos_bf16, max_abs_bf16) = verify_mla_row_metrics(&got_v, &exp_bf16_v);
                assert!(
                    cos_bf16 > 0.995 && max_abs_bf16 < 5e-2,
                    "W4 grouped wo_a vs BF16 ref failed m={m}: cos={cos_bf16:.6} max_abs={max_abs_bf16:.3e}"
                );
                let (cos_mx, max_abs_mx) = verify_mla_row_metrics(&got_v, &exp_mx_v);
                assert!(
                    cos_mx > 0.9999 && max_abs_mx < 2e-2,
                    "W4 grouped wo_a vs MXFP8-quant ref failed m={m}: cos={cos_mx:.6} max_abs={max_abs_mx:.3e}"
                );

                if m == 48 || m == 64 {
                    let graph = CudaGraphExec::capture(&stream, |s_cur| {
                        check_cuda(
                            // SAFETY: persistent device buffers live across capture and replays.
                            unsafe {
                                ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                                    d_o.as_ptr(),
                                    d_w.as_ptr(),
                                    d_sw_sf.as_ptr(),
                                    d_out.as_mut_ptr(),
                                    d32(m),
                                    d32(O_GROUPS),
                                    d32(LORA),
                                    d32(G_IN),
                                    s_cur.raw(),
                                )
                            },
                            "w4_grouped_wo_a_graph",
                        )
                    })
                    .expect("capture w4 grouped_wo_a graph");
                    for rep in 0..3usize {
                        graph.launch(&stream).expect("replay w4 grouped_wo_a graph");
                        let mut rep_out = vec![0u16; m * O_GROUPS * LORA];
                        d_out
                            .copy_prefix_to_host(&mut rep_out, &stream)
                            .expect("d2h rep wo_a");
                        stream.sync().expect("sync w4 grouped_wo_a replay");
                        assert_eq!(
                            rep_out, got,
                            "W4 grouped wo_a graph replay {rep} diverged at m={m}"
                        );
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Wave 4 MLA SplitKV (m=33,48,64 dual NVFP4 topk=640 + window-only comp_kv=null topk=128 causal_window bypass) and MoE m=48,64 n_loaded_experts=384 multi-wave persistent g_idx loop on direct_partials & sub_out_f32 + 2x graph replays"
    )]
    #[test]
    fn test_wave4_mla_splitkv_and_moe_b48_b64_parity() {
        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        // 1a. Dual window + compressed NVFP4 MLA (`topk = 640`, `n_heads = 16`, `head_dim = 512`,
        //     `rope_dim = 64`) at `m = 33, 48, 64` (SplitKV sp = 4 via `MLA_MAX_TOTAL_SPLITS = 256`).
        for (idx, &m) in [33usize, 48, 64].iter().enumerate() {
            let seed = 40_001u64 + u64::try_from(idx).expect("idx fits u64") * 997;
            verify_mla_dual_nvfp4_case(&stream, m, 16, 640, seed);
        }

        // 1b. Window-only MLA (`comp_kv_base = null`, `topk = 128`) at `m = 33, 48, 64`, `n_heads = 16`:
        //     verifies `sparse_mla_tc_causal_window_kernel` bypass at `m = 64, n_heads = 16` routes
        //     cleanly into Tensor Core SplitKV (`sp = 4`) and matches exact CPU FP64 oracle + 2x graph!
        {
            const N_HEADS: usize = 16;
            const HEAD_DIM: usize = 512;
            const ROPE_DIM: usize = 64;
            const WINDOW_SIZE: usize = 128;
            const TOPK_WIN: usize = 128;
            const MAX_BATCH: usize = 4;
            const MAX_POS: usize = 128;
            const MAX_M: usize = 64;

            let softmax_scale = 1.0f32 / sh(HEAD_DIM).sqrt();
            let mut rng: u64 = 0x5741_5645_3403_0010;
            let cos_sin = precompute_yarn_cos_sin(ROPE_DIM, MAX_POS, 0, 10_000.0, 1.0, 32.0, 1.0);
            let q_bf16: Vec<u16> = (0..MAX_M * N_HEADS * HEAD_DIM)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.45).to_bits())
                .collect();
            let win_kv_bf16: Vec<u16> = (0..MAX_BATCH * WINDOW_SIZE * HEAD_DIM)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.40).to_bits())
                .collect();
            let attn_sink: Vec<f32> = (0..N_HEADS).map(|h| -1.4 + 0.1 * sh(h)).collect();
            let seq_slots: Vec<i32> = (0..MAX_M).map(|tok| d32(tok % MAX_BATCH)).collect();
            let pos_ids: Vec<i32> = (0..MAX_M).map(|tok| d32((tok * 5 + 3) % MAX_POS)).collect();

            // Window-only topk_idxs (every valid entry < WINDOW_SIZE, plus causal -1 masked slots).
            let mut topk_idxs = vec![-1i32; MAX_M * TOPK_WIN];
            for tok in 0..MAX_M {
                let valid_len = if tok < 16 { 12 + tok * 5 } else { TOPK_WIN - (tok % 7) };
                for slot in 0..valid_len.min(TOPK_WIN) {
                    topk_idxs[tok * TOPK_WIN + slot] = d32((tok * 3 + slot) % WINDOW_SIZE);
                }
            }

            let d_q = DeviceBuf::from_slice(&q_bf16, &stream).expect("upload win q");
            let d_win = DeviceBuf::from_slice(&win_kv_bf16, &stream).expect("upload win_kv");
            let d_slots = DeviceBuf::from_slice(&seq_slots, &stream).expect("upload win slots");
            let d_sink = DeviceBuf::from_slice(&attn_sink, &stream).expect("upload win sink");
            let d_topk = DeviceBuf::from_slice(&topk_idxs, &stream).expect("upload win topk");
            let d_cs = DeviceBuf::from_slice(&cos_sin, &stream).expect("upload win cs");
            let d_pos = DeviceBuf::from_slice(&pos_ids, &stream).expect("upload win pos");
            let mut d_o_bf16 =
                DeviceBuf::<u16>::alloc(MAX_M * N_HEADS * HEAD_DIM).expect("alloc win o_bf16");
            let mut d_o_nvfp4 =
                DeviceBuf::<u16>::alloc(MAX_M * N_HEADS * HEAD_DIM).expect("alloc win o_nvfp4");

            for &m in &[33usize, 48, 64] {
                check_cuda(
                    // SAFETY: all device buffers sized for `MAX_M = 64 >= m`, `comp_kv_base = null`.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_bf16(
                            d_q.as_ptr(),
                            d_win.as_ptr(),
                            std::ptr::null(),
                            d_slots.as_ptr(),
                            d_sink.as_ptr(),
                            d_topk.as_ptr(),
                            d_cs.as_ptr(),
                            d_pos.as_ptr(),
                            d_o_bf16.as_mut_ptr(),
                            d32(m),
                            d32(N_HEADS),
                            d32(HEAD_DIM),
                            d32(ROPE_DIM),
                            d32(WINDOW_SIZE),
                            0,
                            d32(TOPK_WIN),
                            softmax_scale,
                            stream.raw(),
                        )
                    },
                    "w4_mla_win_dual_bf16",
                )
                .expect("launch w4 mla window-only dual_bf16");

                check_cuda(
                    // SAFETY: null `comp_kv_fp4_base` cleanly delegates to window-only SplitKV BF16.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_nvfp4_bf16(
                            d_q.as_ptr(),
                            d_win.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            d_slots.as_ptr(),
                            d_sink.as_ptr(),
                            d_topk.as_ptr(),
                            d_cs.as_ptr(),
                            d_pos.as_ptr(),
                            d_o_nvfp4.as_mut_ptr(),
                            d32(m),
                            d32(N_HEADS),
                            d32(HEAD_DIM),
                            d32(ROPE_DIM),
                            d32(WINDOW_SIZE),
                            0,
                            d32(TOPK_WIN),
                            softmax_scale,
                            stream.raw(),
                        )
                    },
                    "w4_mla_win_dual_nvfp4_bf16",
                )
                .expect("launch w4 mla window-only dual_nvfp4_bf16");

                let elems = m * N_HEADS * HEAD_DIM;
                let mut got_bf16 = vec![0u16; elems];
                let mut got_nvfp4 = vec![0u16; elems];
                d_o_bf16
                    .copy_prefix_to_host(&mut got_bf16, &stream)
                    .expect("d2h win bf16");
                d_o_nvfp4
                    .copy_prefix_to_host(&mut got_nvfp4, &stream)
                    .expect("d2h win nvfp4");
                stream.sync().expect("sync w4 mla window-only");

                assert_eq!(
                    got_nvfp4, got_bf16,
                    "W4 window-only dual_nvfp4_bf16(null) diverged from dual_bf16(null) at m={m}"
                );

                let mla_ref = MlaDualNvfp4Ref {
                    q_bf16: &q_bf16[..elems],
                    win_kv_bf16: &win_kv_bf16,
                    comp_kv_deq: &[],
                    seq_slots: &seq_slots[..m],
                    attn_sink: &attn_sink,
                    topk_idxs: &topk_idxs[..m * TOPK_WIN],
                    cos_sin: &cos_sin,
                    pos_ids: &pos_ids[..m],
                    n_heads: N_HEADS,
                    window_size: WINDOW_SIZE,
                    max_comp_len: 0,
                    topk: TOPK_WIN,
                    softmax_scale,
                };
                let mut min_cos = f64::INFINITY;
                let mut max_err = 0.0f32;
                for &tok in &[0usize, 1, 15, 16, 31, 32, m - 2, m - 1] {
                    for head in 0..N_HEADS {
                        let ref_row = mla_dual_nvfp4_cpu_ref_row(&mla_ref, tok, head);
                        let off = (tok * N_HEADS + head) * HEAD_DIM;
                        let mut got_row = [0.0f32; HEAD_DIM];
                        for (dst, &bits) in got_row.iter_mut().zip(&got_bf16[off..off + HEAD_DIM]) {
                            let val = bf16::from_bits(bits).to_f32();
                            assert!(
                                val.is_finite(),
                                "W4 window-only MLA non-finite at m={m} tok={tok} head={head}"
                            );
                            *dst = val;
                        }
                        let (cos, err) = verify_mla_row_metrics(&got_row, &ref_row);
                        min_cos = min_cos.min(cos);
                        max_err = max_err.max(err);
                    }
                }
                assert!(
                    min_cos >= 0.9999 && max_err <= 2e-2,
                    "W4 window-only MLA parity failed at m={m}: min_cos={min_cos:.6} max_err={max_err:.3e}"
                );

                if m == 64 {
                    let graph = CudaGraphExec::capture(&stream, |s_cur| {
                        check_cuda(
                            // SAFETY: persistent device buffers live across capture and replays.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_dual_bf16(
                                    d_q.as_ptr(),
                                    d_win.as_ptr(),
                                    std::ptr::null(),
                                    d_slots.as_ptr(),
                                    d_sink.as_ptr(),
                                    d_topk.as_ptr(),
                                    d_cs.as_ptr(),
                                    d_pos.as_ptr(),
                                    d_o_bf16.as_mut_ptr(),
                                    d32(m),
                                    d32(N_HEADS),
                                    d32(HEAD_DIM),
                                    d32(ROPE_DIM),
                                    d32(WINDOW_SIZE),
                                    0,
                                    d32(TOPK_WIN),
                                    softmax_scale,
                                    s_cur.raw(),
                                )
                            },
                            "w4_mla_win_graph",
                        )
                    })
                    .expect("capture w4 mla window-only graph");
                    for rep in 0..2usize {
                        graph.launch(&stream).expect("replay w4 mla window-only graph");
                        let mut rep_o = vec![0u16; elems];
                        d_o_bf16
                            .copy_prefix_to_host(&mut rep_o, &stream)
                            .expect("d2h rep win o");
                        stream.sync().expect("sync w4 mla win replay");
                        assert_eq!(
                            rep_o, got_bf16,
                            "W4 window-only MLA graph replay {rep} diverged at m=64"
                        );
                    }
                }
            }
        }

        // 2. `ds_moe_grouped_mxfp4_forward` at `m = 48, 64`, `topk = 6`, `inter_dim = 576`,
        //    `hidden_dim = 5120`, `n_loaded_experts = 384`, forcing `num_u > 128` so BOTH
        //    `g1` (`min(max_groups, 128)`) and `g2_p` (`min(max_groups, 96)`) execute multiple
        //    persistent `g_idx` loop iterations on BOTH `direct_partials` and `sub_out_f32 != null`.
        {
            const HIDDEN: usize = 5120;
            const INTER_DIM: usize = 576;
            const TOPK: usize = 6;
            const N_LOADED_EXPERTS: usize = 384;
            const N_POOL: usize = 16;
            const MAX_M: usize = 64;
            const SWIGLU_LIMIT: f32 = 7.0;
            const GROUP_WS_LEN: usize = 1 + 2 * 384 + 384 * 16;

            let mut rng: u64 = 0x5741_5645_3403_0020;
            let a_bf16: Vec<u16> = (0..MAX_M * HIDDEN)
                .map(|_| bf16::from_f32(vis_rng_gauss(&mut rng) * 0.35).to_bits())
                .collect();
            let d_a = DeviceBuf::from_slice(&a_bf16, &stream).expect("upload moe a_bf16");

            // Routing produces 6 distinct experts per token in 0..384:
            //   sk=0,1: hot experts 0,1 (count=16 per part -> 3/4 groups -> TC path)
            //   sk=2:   medium experts 2..11 (count=4..7 -> TC path)
            //   sk=3..5: unique experts 12+tok, 80+tok, 150+tok (count=1 -> BW path)
            // Total num_u = 160 (>128) at m=48 and 210 (>192) at m=64!
            let mut moe_indices = vec![0i32; MAX_M * TOPK];
            let mut moe_weights = vec![0.0f32; MAX_M * TOPK];
            for tok in 0..MAX_M {
                let picks: [usize; TOPK] = [0, 1, 2 + (tok % 10), 12 + tok, 80 + tok, 150 + tok];
                let mut raw = [0.0f32; TOPK];
                let mut sum = 0.0f32;
                for (sk, dst) in raw.iter_mut().enumerate() {
                    *dst = 0.3 + 0.1 * sh(sk) + 0.02 * sh(tok % 7);
                    sum += *dst;
                }
                for sk in 0..TOPK {
                    moe_indices[tok * TOPK + sk] = d32(picks[sk]);
                    moe_weights[tok * TOPK + sk] = raw[sk] / sum;
                }
            }
            let d_idx = DeviceBuf::from_slice(&moe_indices, &stream).expect("upload moe_idx");
            let d_wts = DeviceBuf::from_slice(&moe_weights, &stream).expect("upload moe_wts");
            let mut d_gws = DeviceBuf::<i32>::alloc(GROUP_WS_LEN).expect("alloc moe group_ws");
            let mut d_act =
                DeviceBuf::<u16>::alloc(MAX_M * TOPK * INTER_DIM).expect("alloc moe act");
            let mut d_sub_f32 =
                DeviceBuf::<f32>::alloc(MAX_M * HIDDEN).expect("alloc moe sub_out_f32");
            let mut d_partials =
                DeviceBuf::<f32>::alloc(MAX_M * TOPK * HIDDEN).expect("alloc moe partials");
            let mut d_dst_add =
                DeviceBuf::<u16>::alloc(MAX_M * HIDDEN).expect("alloc moe dst_add_bf16");

            let w13_bytes = INTER_DIM * (HIDDEN / 2);
            let s13_bytes = INTER_DIM * (HIDDEN / 32);
            let w2_bytes = HIDDEN * (INTER_DIM / 2);
            let s2_bytes = HIDDEN * (INTER_DIM / 32);
            let inv_k = 1.0f32 / sh(HIDDEN).sqrt();
            let inv_inter = 1.0f32 / sh(INTER_DIM).sqrt();

            let mut w1_bufs = Vec::with_capacity(N_POOL);
            let mut s1_bufs = Vec::with_capacity(N_POOL);
            let mut w3_bufs = Vec::with_capacity(N_POOL);
            let mut s3_bufs = Vec::with_capacity(N_POOL);
            let mut w2_bufs = Vec::with_capacity(N_POOL);
            let mut s2_bufs = Vec::with_capacity(N_POOL);
            let mut w1_deq = Vec::with_capacity(N_POOL);
            let mut w3_deq = Vec::with_capacity(N_POOL);
            let mut w2_deq = Vec::with_capacity(N_POOL);
            let mut row_tmp = vec![0u16; HIDDEN];
            let mut w2_row_tmp = vec![0u16; INTER_DIM];

            for _ in 0..N_POOL {
                let mut w1_fp4 = Vec::with_capacity(w13_bytes);
                let mut w1_scales = Vec::with_capacity(s13_bytes);
                let mut w1_vals = Vec::with_capacity(INTER_DIM * HIDDEN);
                let mut w3_fp4 = Vec::with_capacity(w13_bytes);
                let mut w3_scales = Vec::with_capacity(s13_bytes);
                let mut w3_vals = Vec::with_capacity(INTER_DIM * HIDDEN);
                for _ in 0..INTER_DIM {
                    for slot in &mut row_tmp {
                        *slot = bf16::from_f32(vis_rng_gauss(&mut rng) * inv_k).to_bits();
                    }
                    let (fp4, sf) = ref_quant_mxfp4_bf16_row(&row_tmp);
                    w1_vals.extend_from_slice(&ref_dequant_mxfp4_row(&fp4, &sf));
                    w1_fp4.extend_from_slice(&fp4);
                    w1_scales.extend_from_slice(&sf);

                    for slot in &mut row_tmp {
                        *slot = bf16::from_f32(vis_rng_gauss(&mut rng) * inv_k).to_bits();
                    }
                    let (fp4, sf) = ref_quant_mxfp4_bf16_row(&row_tmp);
                    w3_vals.extend_from_slice(&ref_dequant_mxfp4_row(&fp4, &sf));
                    w3_fp4.extend_from_slice(&fp4);
                    w3_scales.extend_from_slice(&sf);
                }
                let mut w2_fp4 = Vec::with_capacity(w2_bytes);
                let mut w2_scales = Vec::with_capacity(s2_bytes);
                let mut w2_vals = Vec::with_capacity(HIDDEN * INTER_DIM);
                for _ in 0..HIDDEN {
                    for slot in &mut w2_row_tmp {
                        *slot = bf16::from_f32(vis_rng_gauss(&mut rng) * inv_inter).to_bits();
                    }
                    let (fp4, sf) = ref_quant_mxfp4_bf16_row(&w2_row_tmp);
                    w2_vals.extend_from_slice(&ref_dequant_mxfp4_row(&fp4, &sf));
                    w2_fp4.extend_from_slice(&fp4);
                    w2_scales.extend_from_slice(&sf);
                }
                w1_bufs.push(DeviceBuf::from_slice(&w1_fp4, &stream).expect("upload pool w1"));
                s1_bufs.push(DeviceBuf::from_slice(&w1_scales, &stream).expect("upload pool s1"));
                w3_bufs.push(DeviceBuf::from_slice(&w3_fp4, &stream).expect("upload pool w3"));
                s3_bufs.push(DeviceBuf::from_slice(&w3_scales, &stream).expect("upload pool s3"));
                w2_bufs.push(DeviceBuf::from_slice(&w2_fp4, &stream).expect("upload pool w2"));
                s2_bufs.push(DeviceBuf::from_slice(&w2_scales, &stream).expect("upload pool s2"));
                w1_deq.push(w1_vals);
                w3_deq.push(w3_vals);
                w2_deq.push(w2_vals);
                stream.sync().expect("sync pool expert upload");
            }

            let ptrs_host: Vec<ffi::DsMxfp4ExpertPtrs> = (0..N_LOADED_EXPERTS)
                .map(|exp_idx| {
                    let pool_i = exp_idx % N_POOL;
                    ffi::DsMxfp4ExpertPtrs {
                        w1: w1_bufs[pool_i].as_ptr(),
                        w1_scale: s1_bufs[pool_i].as_ptr(),
                        w2: w2_bufs[pool_i].as_ptr(),
                        w2_scale: s2_bufs[pool_i].as_ptr(),
                        w3: w3_bufs[pool_i].as_ptr(),
                        w3_scale: s3_bufs[pool_i].as_ptr(),
                        is_hbm: i32::from(exp_idx % 5 != 4),
                    }
                })
                .collect();
            let d_experts = DeviceBuf::from_slice(&ptrs_host, &stream).expect("upload 384 experts");

            let clamped_swiglu_cpu = |gate_v: f32, up_v: f32| -> f32 {
                let gc = gate_v.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
                let uc = up_v.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
                let sig = 1.0f32 / (1.0f32 + (-gc).exp());
                (gc * sig) * uc
            };
            let cpu_slot_out = |tok: usize, sk: usize| -> Vec<f32> {
                let pool_i = uz(moe_indices[tok * TOPK + sk]) % N_POOL;
                let rw = moe_weights[tok * TOPK + sk];
                let a_row = &a_bf16[tok * HIDDEN..(tok + 1) * HIDDEN];
                let mut act = vec![0.0f32; INTER_DIM];
                for inter_i in 0..INTER_DIM {
                    let mut gate_acc = 0.0f64;
                    let mut up_acc = 0.0f64;
                    let w1_r = &w1_deq[pool_i][inter_i * HIDDEN..(inter_i + 1) * HIDDEN];
                    let w3_r = &w3_deq[pool_i][inter_i * HIDDEN..(inter_i + 1) * HIDDEN];
                    for ((&ab, &w1v), &w3v) in a_row.iter().zip(w1_r).zip(w3_r) {
                        let af = f64::from(bf16::from_bits(ab).to_f32());
                        gate_acc += af * f64::from(w1v);
                        up_acc += af * f64::from(w3v);
                    }
                    act[inter_i] = clamped_swiglu_cpu(nar32(gate_acc), nar32(up_acc)) * rw;
                }
                let mut out = vec![0.0f32; HIDDEN];
                for (out_i, dst) in out.iter_mut().enumerate() {
                    let w2_r = &w2_deq[pool_i][out_i * INTER_DIM..(out_i + 1) * INTER_DIM];
                    let mut acc = 0.0f64;
                    for (&av, &wv) in act.iter().zip(w2_r) {
                        acc += f64::from(av) * f64::from(wv);
                    }
                    *dst = nar32(acc);
                }
                out
            };

            for &m in &[48usize, 64] {
                // (a) `direct_partials` path (`sub_out_f32 = null`, `dst_add_bf16 = null`)
                check_cuda(
                    // SAFETY: all device buffers sized for `MAX_M = 64 >= m`, `N_LOADED_EXPERTS = 384`.
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            d_a.as_ptr(),
                            d_experts.as_ptr(),
                            d_idx.as_ptr(),
                            d_wts.as_ptr(),
                            d_act.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d_partials.as_mut_ptr(),
                            d_gws.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d32(m),
                            d32(TOPK),
                            d32(N_LOADED_EXPERTS),
                            d32(HIDDEN),
                            d32(INTER_DIM),
                            SWIGLU_LIMIT,
                            stream.raw(),
                        )
                    },
                    "w4_moe_direct_partials",
                )
                .expect("launch w4 moe direct_partials");

                let mut gws_head = [0i32; 1];
                d_gws
                    .copy_prefix_to_host(&mut gws_head, &stream)
                    .expect("d2h num_u");
                let mut got_p = vec![0.0f32; m * TOPK * HIDDEN];
                d_partials
                    .copy_prefix_to_host(&mut got_p, &stream)
                    .expect("d2h moe partials");
                stream.sync().expect("sync w4 moe direct_partials");

                let num_u = uz(gws_head[0]);
                let expected_num_u = 2 * m.div_ceil(16) + 10 + 3 * m;
                assert_eq!(
                    num_u, expected_num_u,
                    "W4 MoE num_u mismatch at m={m}: got={num_u} exp={expected_num_u}"
                );
                assert!(
                    num_u > 128,
                    "W4 MoE must force num_u > 128 so both g1 (128) and g2_p (96) run persistent waves (got {num_u} at m={m})"
                );

                let check_toks = [0usize, 15, 31, 32, m - 1];
                for &tok in &check_toks {
                    for sk in 0..TOPK {
                        let exp = cpu_slot_out(tok, sk);
                        let got = &got_p[(tok * TOPK + sk) * HIDDEN..(tok * TOPK + sk + 1) * HIDDEN];
                        let (cos, max_abs) = verify_mla_row_metrics(got, &exp);
                        assert!(
                            cos > 0.9999 && max_abs < 2e-3,
                            "W4 MoE direct_partials mismatch m={m} tok={tok} sk={sk}: cos={cos:.6} max_abs={max_abs:.3e}"
                        );
                    }
                }

                // (b) `sub_out_f32 != null` + `dst_add_bf16 != null` atomic path
                d_dst_add.zero_async(&stream).expect("zero moe dst_add");
                check_cuda(
                    // SAFETY: all device buffers sized for `MAX_M = 64 >= m`, `N_LOADED_EXPERTS = 384`.
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            d_a.as_ptr(),
                            d_experts.as_ptr(),
                            d_idx.as_ptr(),
                            d_wts.as_ptr(),
                            d_act.as_mut_ptr(),
                            d_sub_f32.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d_gws.as_mut_ptr(),
                            d_dst_add.as_mut_ptr(),
                            d32(m),
                            d32(TOPK),
                            d32(N_LOADED_EXPERTS),
                            d32(HIDDEN),
                            d32(INTER_DIM),
                            SWIGLU_LIMIT,
                            stream.raw(),
                        )
                    },
                    "w4_moe_atomic_sub_out",
                )
                .expect("launch w4 moe atomic");

                let mut got_sub = vec![0.0f32; m * HIDDEN];
                let mut got_dst = vec![0u16; m * HIDDEN];
                d_sub_f32
                    .copy_prefix_to_host(&mut got_sub, &stream)
                    .expect("d2h moe sub_out");
                d_dst_add
                    .copy_prefix_to_host(&mut got_dst, &stream)
                    .expect("d2h moe dst_add");
                stream.sync().expect("sync w4 moe atomic");

                for &tok in &check_toks {
                    let mut sum_p = vec![0.0f32; HIDDEN];
                    for sk in 0..TOPK {
                        let p_row =
                            &got_p[(tok * TOPK + sk) * HIDDEN..(tok * TOPK + sk + 1) * HIDDEN];
                        for (dst, &val) in sum_p.iter_mut().zip(p_row) {
                            *dst += val;
                        }
                    }
                    let sub_row = &got_sub[tok * HIDDEN..(tok + 1) * HIDDEN];
                    let (cos_sub, max_abs_sub) = verify_mla_row_metrics(sub_row, &sum_p);
                    assert!(
                        cos_sub > 0.999_99 && max_abs_sub < 1e-3,
                        "W4 MoE sub_out_f32 vs direct sum mismatch m={m} tok={tok}: cos={cos_sub:.6} max_abs={max_abs_sub:.3e}"
                    );
                    let dst_f32: Vec<f32> = got_dst[tok * HIDDEN..(tok + 1) * HIDDEN]
                        .iter()
                        .map(|&bits| bf16::from_bits(bits).to_f32())
                        .collect();
                    let (cos_dst, max_abs_dst) = verify_mla_row_metrics(&dst_f32, sub_row);
                    assert!(
                        cos_dst > 0.9999 && max_abs_dst < 2e-2,
                        "W4 MoE dst_add_bf16 vs sub_out_f32 mismatch m={m} tok={tok}: cos={cos_dst:.6} max_abs={max_abs_dst:.3e}"
                    );
                }

                // (c) 2x CUDA-Graph replay bit-exactness on `direct_partials` path
                let graph = CudaGraphExec::capture(&stream, |s_cur| {
                    check_cuda(
                        // SAFETY: persistent device buffers live across capture and replays.
                        unsafe {
                            ffi::ds_moe_grouped_mxfp4_forward(
                                d_a.as_ptr(),
                                d_experts.as_ptr(),
                                d_idx.as_ptr(),
                                d_wts.as_ptr(),
                                d_act.as_mut_ptr(),
                                std::ptr::null_mut(),
                                d_partials.as_mut_ptr(),
                                d_gws.as_mut_ptr(),
                                std::ptr::null_mut(),
                                d32(m),
                                d32(TOPK),
                                d32(N_LOADED_EXPERTS),
                                d32(HIDDEN),
                                d32(INTER_DIM),
                                SWIGLU_LIMIT,
                                s_cur.raw(),
                            )
                        },
                        "w4_moe_graph",
                    )
                })
                .expect("capture w4 moe graph");

                for rep in 0..2usize {
                    graph.launch(&stream).expect("replay w4 moe graph");
                    let mut rep_p = vec![0.0f32; m * TOPK * HIDDEN];
                    d_partials
                        .copy_prefix_to_host(&mut rep_p, &stream)
                        .expect("d2h rep moe partials");
                    stream.sync().expect("sync w4 moe graph replay");
                    for idx in 0..rep_p.len() {
                        assert_eq!(
                            rep_p[idx].to_bits(),
                            got_p[idx].to_bits(),
                            "W4 MoE graph replay {rep} diverged at m={m} idx={idx}"
                        );
                    }
                }
            }
            stream.sync().expect("sync before dropping w4 moe bufs");
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Phase 2 MB_MAX_ROWS=192 staged save_meta->transpose->batch_reuse pipeline across B=48/64 at T=1.0/p=1.0 & T=0.6/p=0.95 vs standalone k_f32, overlapping k_reuse k=3,4 at base=6, and negative bounds guards"
    )]
    #[test]
    fn test_wave4_mb192_reject_sample_b48_b64_t10_p10_parity() {
        // VOCAB = 4096 triggers the multi-block MB_MAX_ROWS=192 path (`vocab >= 4096`) while
        // keeping `chunk = ceil(4096 / tail_blks) <= MB_THREADS (256)` for nb=16 (tail_blks=16),
        // nb=8 (tail_blks=23), and standalone k_f32 (tail_blks=188), guaranteeing 100% bit-exact
        // ascending-index CDF order on every stream.
        const VOCAB: usize = 4096;

        let dev = Gb300Device::init().expect("init CUDA device");
        let stream = dev.create_stream().expect("create stream");

        let mut rng: u64 = 0x5741_5645_3404_0001;
        let next_u = |state: &mut u64| -> f32 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            u64_sh(z >> 40) / u32_sh(1u32 << 24)
        };

        let make_peaked_row = |state: &mut u64, shift: usize, drift: f32| -> Vec<f32> {
            let mut row: Vec<f32> = (0..VOCAB)
                .map(|_| -4.0 + 0.8 * vis_rng_gauss(state))
                .collect();
            for peak in 0..16usize {
                let tok = (shift * 37 + peak * 193) % VOCAB;
                row[tok] = 4.5 - 0.25 * sh(peak) + drift * vis_rng_gauss(state);
            }
            row
        };

        // 1. Full Phase 2 MB_MAX_ROWS = 192 batched pipeline:
        //    `ds_sample_top_p_save_meta_f32` (save_meta_base = 128 + step_j * nb)
        //    -> `ds_dspark_stash_draft_meta_transpose(64, 128, nb, ks)`
        //    -> `ds_dspark_reject_sample_batch_reuse_f32(..., draft_meta_base = 64)`
        //    verified bit-exact per stream against standalone `ds_dspark_reject_sample_k_f32`.
        let batch_cases: &[(usize, usize, f32, f32)] = &[
            (16, 2, 1.0, 1.0),   // total_rows = 48
            (16, 2, 0.6, 0.95),  // total_rows = 48
            (16, 3, 1.0, 1.0),   // total_rows = 64
            (16, 3, 0.6, 0.95),  // total_rows = 64
            (8, 5, 1.0, 1.0),    // total_rows = 48
        ];

        for (case_idx, &(nb, ks, temp, top_p)) in batch_cases.iter().enumerate() {
            let stride = ks + 1;
            let mut draft_stream_h = vec![0.0f32; nb * ks * VOCAB];
            let mut draft_step_h = vec![0.0f32; ks * nb * VOCAB];
            let mut target_stream_h = vec![0.0f32; nb * stride * VOCAB];

            for stream_i in 0..nb {
                for step_j in 0..ks {
                    let base_row = make_peaked_row(&mut rng, case_idx * 17 + stream_i * 5 + step_j, 0.2);
                    draft_stream_h[(stream_i * ks + step_j) * VOCAB..(stream_i * ks + step_j + 1) * VOCAB]
                        .copy_from_slice(&base_row);
                    draft_step_h[(step_j * nb + stream_i) * VOCAB..(step_j * nb + stream_i + 1) * VOCAB]
                        .copy_from_slice(&base_row);

                    // Mix near-identical target rows (accept drafts) and perturbed rows (trigger residual resampling).
                    let perturb_scale = if (stream_i + step_j) % 3 == 0 { 0.15 } else { 1.4 };
                    let t_dst = &mut target_stream_h
                        [(stream_i * stride + step_j) * VOCAB..(stream_i * stride + step_j + 1) * VOCAB];
                    for (dst, &bv) in t_dst.iter_mut().zip(&base_row) {
                        *dst = bv + perturb_scale * vis_rng_gauss(&mut rng);
                    }
                }
                let bonus_row = make_peaked_row(&mut rng, case_idx * 23 + stream_i * 7 + 11, 0.4);
                target_stream_h
                    [(stream_i * stride + ks) * VOCAB..(stream_i * stride + ks + 1) * VOCAB]
                    .copy_from_slice(&bonus_row);
            }

            let temps_h = vec![temp; nb];
            let top_ps_h = vec![top_p; nb];
            let draft_rng_h: Vec<f32> = (0..ks * nb).map(|_| next_u(&mut rng)).collect();
            let mut params_h = vec![0.0f32; nb * 8];
            for stream_i in 0..nb {
                params_h[stream_i * 8] = temp;
                params_h[stream_i * 8 + 1] = top_p;
                for slot in 0..5 {
                    params_h[stream_i * 8 + 2 + slot] = next_u(&mut rng);
                }
                params_h[stream_i * 8 + 7] = next_u(&mut rng);
            }

            let d_draft_step =
                DeviceBuf::from_slice(&draft_step_h, &stream).expect("upload draft_step");
            let d_draft_stream =
                DeviceBuf::from_slice(&draft_stream_h, &stream).expect("upload draft_stream");
            let d_target_stream =
                DeviceBuf::from_slice(&target_stream_h, &stream).expect("upload target_stream");
            let d_temps = DeviceBuf::from_slice(&temps_h, &stream).expect("upload temps");
            let d_top_ps = DeviceBuf::from_slice(&top_ps_h, &stream).expect("upload top_ps");
            let d_draft_rng =
                DeviceBuf::from_slice(&draft_rng_h, &stream).expect("upload draft_rng");
            let d_params = DeviceBuf::from_slice(&params_h, &stream).expect("upload params");
            let mut d_draft_ids_step =
                DeviceBuf::<u32>::alloc(ks * nb).expect("alloc draft_ids_step");
            let mut d_batch_toks = DeviceBuf::<u32>::alloc(nb * 6).expect("alloc batch out_tokens");
            let mut d_batch_cnt = DeviceBuf::<u32>::alloc(nb).expect("alloc batch out_count");

            for step_j in 0..ks {
                // SAFETY: `step_j * nb * VOCAB` lies within `d_draft_step`.
                let logits_p = unsafe { d_draft_step.as_ptr().add(step_j * nb * VOCAB) };
                // SAFETY: `step_j * nb` lies within `d_draft_rng`.
                let rng_p = unsafe { d_draft_rng.as_ptr().add(step_j * nb) };
                // SAFETY: `step_j * nb` lies within `d_draft_ids_step`.
                let out_p = unsafe { d_draft_ids_step.as_mut_ptr().add(step_j * nb) };
                check_cuda(
                    // SAFETY: all device buffers sized for `nb, VOCAB=4096`; `128 + step_j * nb <= 192 - nb`.
                    unsafe {
                        ffi::ds_sample_top_p_save_meta_f32(
                            logits_p,
                            std::ptr::null(),
                            d_temps.as_ptr(),
                            d_top_ps.as_ptr(),
                            rng_p,
                            out_p,
                            d32(nb),
                            d32(VOCAB),
                            d32(128 + step_j * nb),
                            stream.raw(),
                        )
                    },
                    "w4_save_meta_stage128",
                )
                .expect("launch w4 save_meta at 128+");
            }

            let mut draft_ids_step_h = vec![0u32; ks * nb];
            d_draft_ids_step
                .copy_to_host(&mut draft_ids_step_h, &stream)
                .expect("d2h draft_ids_step");
            stream.sync().expect("sync w4 draft staging");

            let mut draft_ids_stream_h = vec![0u32; nb * ks];
            for stream_i in 0..nb {
                for step_j in 0..ks {
                    let tok_id = draft_ids_step_h[step_j * nb + stream_i];
                    assert!(
                        z32(tok_id) < VOCAB,
                        "W4 sampled draft token out of range: tok={tok_id} (nb={nb} ks={ks})"
                    );
                    draft_ids_stream_h[stream_i * ks + step_j] = tok_id;
                }
            }
            let d_draft_ids_stream = DeviceBuf::from_slice(&draft_ids_stream_h, &stream)
                .expect("upload draft_ids_stream");

            check_cuda(
                // SAFETY: transposes `ws->meta[128..128+nb*ks]` -> `[64..64+nb*ks]` within `MB_MAX_ROWS=192`.
                unsafe {
                    ffi::ds_dspark_stash_draft_meta_transpose(
                        64,
                        128,
                        d32(nb),
                        d32(ks),
                        stream.raw(),
                    )
                },
                "w4_stash_meta_transpose",
            )
            .expect("launch w4 transpose 128->64");

            check_cuda(
                // SAFETY: all device buffers sized for `nb, ks, VOCAB=4096`; reuses `ws->meta[64..+nb*ks]`.
                unsafe {
                    ffi::ds_dspark_reject_sample_batch_reuse_f32(
                        d_target_stream.as_ptr(),
                        d_draft_stream.as_ptr(),
                        d_draft_ids_stream.as_ptr(),
                        d_params.as_ptr(),
                        d_batch_toks.as_mut_ptr(),
                        d_batch_cnt.as_mut_ptr(),
                        d32(nb),
                        d32(ks),
                        64,
                        d32(VOCAB),
                        stream.raw(),
                    )
                },
                "w4_reject_batch_reuse",
            )
            .expect("launch w4 reject_batch_reuse");

            let mut got_batch_toks = vec![0u32; nb * 6];
            let mut got_batch_cnt = vec![0u32; nb];
            d_batch_toks
                .copy_to_host(&mut got_batch_toks, &stream)
                .expect("d2h batch toks");
            d_batch_cnt
                .copy_to_host(&mut got_batch_cnt, &stream)
                .expect("d2h batch cnt");
            stream.sync().expect("sync w4 batch_reuse");

            // Capture + 2x CUDA Graph replay on the peak `total_rows = 64` T=1.0/p=1.0 case.
            if nb == 16 && ks == 3 && (temp - 1.0).abs() < 1e-6 && (top_p - 1.0).abs() < 1e-6 {
                let graph = CudaGraphExec::capture(&stream, |s_cur| {
                    for step_j in 0..ks {
                        // SAFETY: `step_j * nb * VOCAB` lies within `d_draft_step`.
                        let logits_p = unsafe { d_draft_step.as_ptr().add(step_j * nb * VOCAB) };
                        // SAFETY: `step_j * nb` lies within `d_draft_rng`.
                        let rng_p = unsafe { d_draft_rng.as_ptr().add(step_j * nb) };
                        // SAFETY: `step_j * nb` lies within `d_draft_ids_step`.
                        let out_p = unsafe { d_draft_ids_step.as_mut_ptr().add(step_j * nb) };
                        check_cuda(
                            // SAFETY: persistent device buffers live across graph capture and replays.
                            unsafe {
                                ffi::ds_sample_top_p_save_meta_f32(
                                    logits_p,
                                    std::ptr::null(),
                                    d_temps.as_ptr(),
                                    d_top_ps.as_ptr(),
                                    rng_p,
                                    out_p,
                                    d32(nb),
                                    d32(VOCAB),
                                    d32(128 + step_j * nb),
                                    s_cur.raw(),
                                )
                            },
                            "w4_mb192_graph_save",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: transposes `128..176` -> `64..112` inside graph.
                        unsafe {
                            ffi::ds_dspark_stash_draft_meta_transpose(
                                64,
                                128,
                                d32(nb),
                                d32(ks),
                                s_cur.raw(),
                            )
                        },
                        "w4_mb192_graph_transpose",
                    )?;
                    check_cuda(
                        // SAFETY: persistent device buffers live across graph capture and replays.
                        unsafe {
                            ffi::ds_dspark_reject_sample_batch_reuse_f32(
                                d_target_stream.as_ptr(),
                                d_draft_stream.as_ptr(),
                                d_draft_ids_stream.as_ptr(),
                                d_params.as_ptr(),
                                d_batch_toks.as_mut_ptr(),
                                d_batch_cnt.as_mut_ptr(),
                                d32(nb),
                                d32(ks),
                                64,
                                d32(VOCAB),
                                s_cur.raw(),
                            )
                        },
                        "w4_mb192_graph_reject",
                    )
                })
                .expect("capture w4 mb192 pipeline graph");

                for rep in 0..2usize {
                    graph.launch(&stream).expect("replay w4 mb192 graph");
                    let mut rep_toks = vec![0u32; nb * 6];
                    let mut rep_cnt = vec![0u32; nb];
                    d_batch_toks
                        .copy_to_host(&mut rep_toks, &stream)
                        .expect("d2h rep mb192 toks");
                    d_batch_cnt
                        .copy_to_host(&mut rep_cnt, &stream)
                        .expect("d2h rep mb192 cnt");
                    stream.sync().expect("sync w4 mb192 graph replay");
                    assert_eq!(
                        rep_cnt, got_batch_cnt,
                        "W4 mb192 graph replay {rep} out_count diverged"
                    );
                    for stream_i in 0..nb {
                        let cnt = z32(rep_cnt[stream_i]);
                        assert_eq!(
                            &rep_toks[stream_i * 6..stream_i * 6 + cnt],
                            &got_batch_toks[stream_i * 6..stream_i * 6 + cnt],
                            "W4 mb192 graph replay {rep} out_tokens diverged on stream {stream_i}"
                        );
                    }
                }
            }

            // Standalone non-reuse reference `ds_dspark_reject_sample_k_f32` on EVERY stream.
            let mut d_ref_toks = DeviceBuf::<u32>::alloc(6).expect("alloc ref_toks");
            let mut d_ref_cnt = DeviceBuf::<u32>::alloc(1).expect("alloc ref_cnt");
            for stream_i in 0..nb {
                // SAFETY: `stream_i * stride * VOCAB` lies inside `d_target_stream`.
                let t_ptr = unsafe { d_target_stream.as_ptr().add(stream_i * stride * VOCAB) };
                // SAFETY: `stream_i * ks * VOCAB` lies inside `d_draft_stream`.
                let d_ptr = unsafe { d_draft_stream.as_ptr().add(stream_i * ks * VOCAB) };
                // SAFETY: `stream_i * ks` lies inside `d_draft_ids_stream`.
                let id_ptr = unsafe { d_draft_ids_stream.as_ptr().add(stream_i * ks) };
                // SAFETY: `stream_i * 8` lies inside `d_params`.
                let p_ptr = unsafe { d_params.as_ptr().add(stream_i * 8) };
                check_cuda(
                    // SAFETY: all per-stream slices are in bounds for `ks, VOCAB=4096`.
                    unsafe {
                        ffi::ds_dspark_reject_sample_k_f32(
                            t_ptr,
                            d_ptr,
                            id_ptr,
                            p_ptr,
                            d_ref_toks.as_mut_ptr(),
                            d_ref_cnt.as_mut_ptr(),
                            d32(ks),
                            d32(VOCAB),
                            stream.raw(),
                        )
                    },
                    "w4_ref_reject_k",
                )
                .expect("launch standalone ref ds_dspark_reject_sample_k_f32");

                let mut ref_toks_h = [0u32; 6];
                let mut ref_cnt_h = [0u32; 1];
                d_ref_toks
                    .copy_to_host(&mut ref_toks_h, &stream)
                    .expect("d2h ref_toks");
                d_ref_cnt
                    .copy_to_host(&mut ref_cnt_h, &stream)
                    .expect("d2h ref_cnt");
                stream.sync().expect("sync standalone ref");

                let exp_cnt = z32(ref_cnt_h[0]);
                assert!(
                    (1..=stride).contains(&exp_cnt),
                    "W4 standalone ref count out of range: {exp_cnt} (nb={nb} ks={ks})"
                );
                assert_eq!(
                    got_batch_cnt[stream_i], ref_cnt_h[0],
                    "W4 batch_reuse out_count mismatch vs k_f32 (nb={nb} ks={ks} T={temp} p={top_p} stream={stream_i})"
                );
                assert_eq!(
                    &got_batch_toks[stream_i * 6..stream_i * 6 + exp_cnt],
                    &ref_toks_h[..exp_cnt],
                    "W4 batch_reuse out_tokens mismatch vs k_f32 (nb={nb} ks={ks} T={temp} p={top_p} stream={stream_i})"
                );
            }
        }

        // 2. Overlapping register-buffered copy in `ds_dspark_reject_sample_k_reuse_f32`:
        //    `k_drafts = 3` (copies 6..9 -> 4..7, overlaps slot 6) and
        //    `k_drafts = 4` (copies 6..10 -> 5..9, overlaps slots 6, 7, 8).
        for &(k_drafts, temp, top_p) in &[
            (3usize, 1.0f32, 1.0f32),
            (3, 0.6, 0.95),
            (4, 1.0, 1.0),
            (4, 0.6, 0.95),
        ] {
            let stride = k_drafts + 1;
            let mut draft_h = vec![0.0f32; k_drafts * VOCAB];
            let mut target_h = vec![0.0f32; stride * VOCAB];
            for step_j in 0..k_drafts {
                let row = make_peaked_row(&mut rng, 300 + k_drafts * 13 + step_j, 0.25);
                draft_h[step_j * VOCAB..(step_j + 1) * VOCAB].copy_from_slice(&row);
                let perturb = if step_j + 1 == k_drafts { 1.3 } else { 0.1 };
                for (dst, &bv) in target_h[step_j * VOCAB..(step_j + 1) * VOCAB]
                    .iter_mut()
                    .zip(&row)
                {
                    *dst = bv + perturb * vis_rng_gauss(&mut rng);
                }
            }
            let bonus = make_peaked_row(&mut rng, 400 + k_drafts * 19, 0.35);
            target_h[k_drafts * VOCAB..(k_drafts + 1) * VOCAB].copy_from_slice(&bonus);

            let params_h: [f32; 8] = [
                temp,
                top_p,
                next_u(&mut rng),
                next_u(&mut rng),
                next_u(&mut rng),
                next_u(&mut rng),
                next_u(&mut rng),
                next_u(&mut rng),
            ];
            let rng_h: Vec<f32> = (0..k_drafts).map(|_| next_u(&mut rng)).collect();

            let d_draft = DeviceBuf::from_slice(&draft_h, &stream).expect("upload k_reuse draft");
            let d_target =
                DeviceBuf::from_slice(&target_h, &stream).expect("upload k_reuse target");
            let d_temp = DeviceBuf::from_slice(&[temp], &stream).expect("upload temp");
            let d_top_p = DeviceBuf::from_slice(&[top_p], &stream).expect("upload top_p");
            let d_rng = DeviceBuf::from_slice(&rng_h, &stream).expect("upload rng");
            let d_params = DeviceBuf::from_slice(&params_h, &stream).expect("upload params");
            let mut d_ids = DeviceBuf::<u32>::alloc(k_drafts).expect("alloc k_reuse ids");
            let mut d_reuse_toks = DeviceBuf::<u32>::alloc(6).expect("alloc reuse toks");
            let mut d_reuse_cnt = DeviceBuf::<u32>::alloc(1).expect("alloc reuse cnt");
            let mut d_ref_toks = DeviceBuf::<u32>::alloc(6).expect("alloc ref toks");
            let mut d_ref_cnt = DeviceBuf::<u32>::alloc(1).expect("alloc ref cnt");

            for step_j in 0..k_drafts {
                // SAFETY: `step_j * VOCAB` lies inside `d_draft`.
                let logits_p = unsafe { d_draft.as_ptr().add(step_j * VOCAB) };
                // SAFETY: `step_j` lies inside `d_rng`.
                let rng_p = unsafe { d_rng.as_ptr().add(step_j) };
                // SAFETY: `step_j` lies inside `d_ids`.
                let out_p = unsafe { d_ids.as_mut_ptr().add(step_j) };
                check_cuda(
                    // SAFETY: saves draft `DsDistMeta` into `ws->meta[6 + step_j]`.
                    unsafe {
                        ffi::ds_sample_top_p_save_meta_f32(
                            logits_p,
                            std::ptr::null(),
                            d_temp.as_ptr(),
                            d_top_p.as_ptr(),
                            rng_p,
                            out_p,
                            1,
                            d32(VOCAB),
                            d32(6 + step_j),
                            stream.raw(),
                        )
                    },
                    "w4_k_reuse_save_meta",
                )
                .expect("save meta for overlapping k_reuse");
            }

            check_cuda(
                // SAFETY: `draft_meta_base = 6 >= k_drafts + 1` exercises overlapping register-buffered copy.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_reuse_f32(
                        d_target.as_ptr(),
                        d_draft.as_ptr(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_reuse_toks.as_mut_ptr(),
                        d_reuse_cnt.as_mut_ptr(),
                        d32(k_drafts),
                        6,
                        d32(VOCAB),
                        stream.raw(),
                    )
                },
                "w4_k_reuse_overlap",
            )
            .expect("launch overlapping k_reuse");

            check_cuda(
                // SAFETY: standalone non-reuse reference on identical inputs.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_f32(
                        d_target.as_ptr(),
                        d_draft.as_ptr(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_ref_toks.as_mut_ptr(),
                        d_ref_cnt.as_mut_ptr(),
                        d32(k_drafts),
                        d32(VOCAB),
                        stream.raw(),
                    )
                },
                "w4_k_reuse_ref",
            )
            .expect("launch k_reuse standalone ref");

            let mut reuse_toks_h = [0u32; 6];
            let mut reuse_cnt_h = [0u32; 1];
            let mut ref_toks_h = [0u32; 6];
            let mut ref_cnt_h = [0u32; 1];
            d_reuse_toks
                .copy_to_host(&mut reuse_toks_h, &stream)
                .expect("d2h reuse toks");
            d_reuse_cnt
                .copy_to_host(&mut reuse_cnt_h, &stream)
                .expect("d2h reuse cnt");
            d_ref_toks
                .copy_to_host(&mut ref_toks_h, &stream)
                .expect("d2h ref toks");
            d_ref_cnt
                .copy_to_host(&mut ref_cnt_h, &stream)
                .expect("d2h ref cnt");
            stream.sync().expect("sync overlapping k_reuse");

            let cnt = z32(ref_cnt_h[0]);
            assert_eq!(
                reuse_cnt_h[0], ref_cnt_h[0],
                "W4 overlapping k_reuse count mismatch at k={k_drafts} T={temp} p={top_p}"
            );
            assert_eq!(
                &reuse_toks_h[..cnt],
                &ref_toks_h[..cnt],
                "W4 overlapping k_reuse tokens mismatch at k={k_drafts} T={temp} p={top_p}"
            );
        }

        // 3. Negative guard rejections (must fail cleanly on host without launching kernels).
        let d_guard_logits = DeviceBuf::<f32>::alloc(16).expect("alloc guard logits");
        let d_guard_ids = DeviceBuf::<u32>::alloc(16).expect("alloc guard ids");
        let mut d_guard_out = DeviceBuf::<u32>::alloc(16).expect("alloc guard out");

        for &k_bad in &[3i32, 4i32] {
            // SAFETY: testing explicit host guard `draft_meta_base == k_drafts < k_drafts + 1`.
            let rc_overlap = unsafe {
                ffi::ds_dspark_reject_sample_k_reuse_f32(
                    d_guard_logits.as_ptr(),
                    d_guard_logits.as_ptr(),
                    d_guard_ids.as_ptr(),
                    d_guard_logits.as_ptr(),
                    d_guard_out.as_mut_ptr(),
                    d_guard_out.as_mut_ptr(),
                    k_bad,
                    k_bad,
                    d32(VOCAB),
                    stream.raw(),
                )
            };
            assert_ne!(
                rc_overlap, 0,
                "k_reuse must reject draft_meta_base == k_drafts ({k_bad})"
            );

            // SAFETY: testing explicit host guard `draft_meta_base > MB_MAX_ROWS - k_drafts`.
            let rc_oob = unsafe {
                ffi::ds_dspark_reject_sample_k_reuse_f32(
                    d_guard_logits.as_ptr(),
                    d_guard_logits.as_ptr(),
                    d_guard_ids.as_ptr(),
                    d_guard_logits.as_ptr(),
                    d_guard_out.as_mut_ptr(),
                    d_guard_out.as_mut_ptr(),
                    k_bad,
                    193 - k_bad,
                    d32(VOCAB),
                    stream.raw(),
                )
            };
            assert_ne!(
                rc_oob, 0,
                "k_reuse must reject draft_meta_base + k_drafts > 192 (k={k_bad})"
            );
        }

        // SAFETY: testing explicit host guard `dst_base + count > 192` in transpose.
        let rc_tr_dst = unsafe {
            ffi::ds_dspark_stash_draft_meta_transpose(160, 128, 16, 3, stream.raw())
        };
        assert_ne!(
            rc_tr_dst, 0,
            "stash_draft_meta_transpose must reject dst_base + nb*ks > 192"
        );

        // SAFETY: testing explicit host guard `src_base + count > 192` in transpose.
        let rc_tr_src = unsafe {
            ffi::ds_dspark_stash_draft_meta_transpose(64, 160, 16, 3, stream.raw())
        };
        assert_ne!(
            rc_tr_src, 0,
            "stash_draft_meta_transpose must reject src_base + nb*ks > 192"
        );

        // SAFETY: testing explicit host guard `dst_base + count > 192` in stash_from.
        let rc_from_dst =
            unsafe { ffi::ds_dspark_stash_draft_meta_from(180, 64, 16, stream.raw()) };
        assert_ne!(
            rc_from_dst, 0,
            "stash_draft_meta_from must reject dst_base + count > 192"
        );

        // SAFETY: testing explicit host guard `draft_meta_base < total_rows` in batch_reuse.
        let rc_batch_lo = unsafe {
            ffi::ds_dspark_reject_sample_batch_reuse_f32(
                d_guard_logits.as_ptr(),
                d_guard_logits.as_ptr(),
                d_guard_ids.as_ptr(),
                d_guard_logits.as_ptr(),
                d_guard_out.as_mut_ptr(),
                d_guard_out.as_mut_ptr(),
                16,
                3,
                63,
                d32(VOCAB),
                stream.raw(),
            )
        };
        assert_ne!(
            rc_batch_lo, 0,
            "batch_reuse must reject draft_meta_base < total_rows (63 < 64)"
        );

        // SAFETY: testing explicit host guard `draft_meta_base + nb*k_drafts > 192` in batch_reuse.
        let rc_batch_hi = unsafe {
            ffi::ds_dspark_reject_sample_batch_reuse_f32(
                d_guard_logits.as_ptr(),
                d_guard_logits.as_ptr(),
                d_guard_ids.as_ptr(),
                d_guard_logits.as_ptr(),
                d_guard_out.as_mut_ptr(),
                d_guard_out.as_mut_ptr(),
                16,
                3,
                145,
                d32(VOCAB),
                stream.raw(),
            )
        };
        assert_ne!(
            rc_batch_hi, 0,
            "batch_reuse must reject draft_meta_base + nb*k_drafts > 192 (145 + 48 = 193)"
        );

        // SAFETY: testing explicit host guard `save_meta_base + nb > 192` in sample_top_p_save_meta.
        let rc_save_hi = unsafe {
            ffi::ds_sample_top_p_save_meta_f32(
                d_guard_logits.as_ptr(),
                std::ptr::null(),
                d_guard_logits.as_ptr(),
                d_guard_logits.as_ptr(),
                d_guard_logits.as_ptr(),
                d_guard_out.as_mut_ptr(),
                16,
                d32(VOCAB),
                177,
                stream.raw(),
            )
        };
        assert_ne!(
            rc_save_hi, 0,
            "sample_top_p_save_meta must reject save_meta_base + nb > 192 (177 + 16 = 193)"
        );

        stream
            .sync()
            .expect("stream must remain healthy after host guard rejections");
    }
}
