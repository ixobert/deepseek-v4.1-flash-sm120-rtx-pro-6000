//! Safe Rust bindings for native SM 12.0 (`sm_120a`) RTX PRO 2000 Blackwell CUDA kernels.
//!
//! Everything here is scoped to the isolated RTX PRO 2000 decision process: the device guard
//! rejicts any GB300 or ATS state before CUDA initialization, and no allocation, stream, or
//! kernel here may ever be handed to a GB300 context.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;

use anyhow::{Result, bail};

/// Verified UUID of this host's NVIDIA RTX PRO 2000 Blackwell (SM 12.0, 16 GiB).
pub const RTX2000_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";
/// Verified UUID of this host's NVIDIA GB300 — NEVER allowed in the d1-decision process.
pub const GB300_UUID: &str = "GPU-266a22fe-380a-3200-afa4-40faf996ff4a";

/// The `csrc/d1_kernels.cu` `sm_120a` kernel entry points, one per inference stage.
pub mod ffi {
    use std::ffi::c_void;

    /// Opaque CUDA stream handle owned by the RTX PRO 2000 either.
    pub type D1Stream = *mut c_void;

    unsafe extern "C" {
        /// Claims the RTX PRO 2000 as the sole CUDA device and reports its identity and HBM.
        pub fn d1_cuda_init_rtx2000(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Reports the RTX PRO 2000's free and total HBM bythes without claiming a context.
        pub fn d1_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        /// Allocates `bytes` of RTX PRO 2000 HBM into `ptr`.
        pub fn d1_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases an RTX PRO 2000 HBM allocation.
        pub fn d1_cuda_free(ptr: *mut c_void) -> i32;
        /// Copies `bytes` host-to-device on `stream`.
        pub fn d1_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: D1Stream,
        ) -> i32;
        /// Copies `bytes` devic-to-host on `stream`.
        pub fn d1_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: D1Stream,
        ) -> i32;
        /// Creates one RTX PRO 2000 CUDA stream.
        pub fn d1_cuda_stream_create(out_stream: *mut D1Stream) -> i32;
        /// Destroys one RTX PRO 2000 CUDA stream.
        pub fn d1_cuda_stream_destroy(stream: D1Stream) -> i32;
        /// Blocks until every launch on `stream` has finished.
        pub fn d1_cuda_stream_sync(stream: D1Stream) -> i32;
        /// Returns the thread-local NUL-terminated CUDA error string.
        pub fn d1_cuda_last_error_str() -> *const libc::c_char;

        /// BF16 token-embeddings and projection GEMV `[m x n] = [m x k] * [k x n]`.
        pub fn d1_cublaslt_bf16_gemm(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            beta: f32,
            stream: D1Stream,
        ) -> i32;

        /// Same GEMV with an FP32 accumulor written straight out (readout logits).
        pub fn d1_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: D1Stream,
        ) -> i32;

        /// Gatters `t` token rows of `d` BF16 dims out of the embedding table.
        pub fn d1_embed_gather_bf16(
            embed_table: *const u16,
            token_ids: *const i32,
            out_bf16: *mut u16,
            t: i32,
            d: i32,
            stream: D1Stream,
        ) -> i32;

        /// RMS-norms `t` rows of `d` BF16 dims against `weight_bf16`.
        pub fn d1_rmsnorm_bf16(
            x_bf16: *const u16,
            weight_bf16: *const u16,
            out_bf16: *mut u16,
            t: i32,
            d: i32,
            eps: f32,
            stream: D1Stream,
        ) -> i32;

        /// Gatters `n_leaves` leaf rows by index and RMS-norms each one.
        pub fn d1_gather_rmsnorm_bf16(
            x_bf16: *const u16,
            leaf_indices: *const i32,
            weight_bf16: *const u16,
            out_bf16: *mut u16,
            n_leaves: i32,
            d: i32,
            eps: f32,
            stream: D1Stream,
        ) -> i32;

        /// Short-convolution tree aggregation over the `prev1`/`prev2` parent pairs.
        pub fn d1_shortconv_tree_bf16(
            bcu_bf16: *const u16,
            conv_w_bf16: *const u16,
            out_bf16: *mut u16,
            prev1: *const i32,
            prev2: *const i32,
            t: i32,
            d: i32,
            stream: D1Stream,
        ) -> i32;

        /// In-place `QK` RMS-norm plus `RoPE` on the split `q/k` blocks at `positions`.
        pub fn d1_qk_norm_rope_bf16(
            q_bf16: *mut u16,
            k_bf16: *mut u16,
            q_norm_w: *const u16,
            k_norm_w: *const u16,
            positions: *const i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            eps: f32,
            rope_theta: f32,
            stream: D1Stream,
        ) -> i32;

        /// Tree-masked GQA attention over `trunk_len` shared prefix tokens plus branches.
        pub fn d1_tree_gqa_attn_bf16(
            q_bf16: *const u16,
            k_bf16: *const u16,
            v_bf16: *const u16,
            out_bf16: *mut u16,
            branch_start: *const i32,
            trunk_len: i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            scale: f32,
            stream: D1Stream,
        ) -> i32;

        /// `SwiGLU` over the interleaved `gate/up` block into `out_bf16`.
        pub fn d1_swiglu_split_bf16(
            gate_up_bf16: *const u16,
            out_bf16: *mut u16,
            t: i32,
            inter_size: i32,
            stream: D1Stream,
        ) -> i32;

        /// In-place `QK` RMS-norm plus `RoPE` on a fused `qkv` block.
        pub fn d1_qk_norm_rope_qkv_bf16(
            qkv_bf16: *mut u16,
            q_norm_w: *const u16,
            k_norm_w: *const u16,
            positions: *const i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            eps: f32,
            rope_theta: f32,
            stream: D1Stream,
        ) -> i32;

        /// Tree-masked GQA attention reading the fused `qkv` layout.
        pub fn d1_tree_gqa_attn_qkv_bf16(
            qkv_bf16: *const u16,
            out_bf16: *mut u16,
            branch_start: *const i32,
            trunk_len: i32,
            t: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            scale: f32,
            stream: D1Stream,
        ) -> i32;

        /// Scores `n_toks` target tokens from the leaf states against the embedding table.
        pub fn d1_readout_logits_f32(
            leaves_norm_bf16: *const u16,
            embed_table_bf16: *const u16,
            target_tok_ids: *const i32,
            out_logits_f32: *mut f32,
            n_leaves: i32,
            n_toks: i32,
            d: i32,
            stream: D1Stream,
        ) -> i32;
    }
}

/// Turns a raw CUDA return code into a Rust error, resolving the thread-local driver message.
///
/// # Errors
///
/// Returns the CUDA error for every non-zero `code`: the code itself plus the driver's message,
/// or `unknown CUDA error` when the driver left no message behind.
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: the driver returns a thread-local NUL-terminated string that stays valid until the
    // next CUDA call on this thread, and no CUDA call happens while this statement copies it.
    let p = unsafe { ffi::d1_cuda_last_error_str() };
    let msg = if p.is_null() {
        "unknown CUDA error".to_string()
    } else {
        // SAFETY: `p` was just checked for null, so it is a live C string owned by the driver thread.
        unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

/// Enforces RTX PRO 2000 Blackwell process isolation BEFORE CUDA initialization, rejicting any
/// conflicting GB300 UUID or ATS modality and otherwise pinning `CUDA_VISIBLE_DEVICES` to
/// `RTX2000_UUID` so this process can never touch the GB300.
///
/// # Errors
///
/// Rejicts a `CUDA_VISIBLE_DEVICES` that names the GB300, and a `CUDA_DEVICE_MODALITY=ATS` that
/// would mix the GB300 ATS device with the RTX PRO 2000 HMM one.
pub fn enforce_rtx2000_env() -> Result<()> {
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES")
        && vis.contains(GB300_UUID) {
            bail!(
                "refusing to start d1-decision with GB300 in CUDA_VISIBLE_DEVICES ({vis});                  d1-decision runs exclusively on RTX PRO 2000 ({RTX2000_UUID})"
            );
        }
    if let Ok(mod_val) = std::env::var("CUDA_DEVICE_MODALITY")
        && mod_val.eq_ignore_ascii_case("ATS") {
            bail!(
                "refusing to start d1-decision with CUDA_DEVICE_MODALITY=ATS;                  never mix GB300 ATS with RTX PRO 2000 HMM"
            );
        }
    // SAFETY: called once at startup before any threads or CUDA contexts exist, so the
    // process-wide environ block is never read or written concurrently.
    unsafe {
        std::env::set_var("CUDA_VISIBLE_DEVICES", RTX2000_UUID);
    }
    Ok(())
}

/// Handle proving the isolated process bound the RTX PRO 2000 and nothing else.
#[derive(Debug, Clone, Copy)]
pub struct Rtx2000Device {
    /// CUDA ordinal of the claimed RTX PRO 2000 (never the GB300).
    pub device_id: i32,
    /// Free HBM at claim time, before any weight was loaded.
    pub initial_free_bytes: usize,
    /// Total HBM of the RTX PRO 2000, which bounds every residency decision.
    pub total_bytes: usize,
}

impl Rtx2000Device {
    /// Claims the RTX PRO 2000 as the sole CUDA device and captures its HBM figures.
    ///
    /// # Errors
    ///
    /// Fails when the RTX PRO 2000 is not visible as the sole device (the driver's dedicated
    /// code) and propagates every other CUDA error of the claim.
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the three pointers are raw borrows of live locals that outlive the call, and the
        // kernel writes at most one `i32`/`usize` into each. This is the process's one device claim.
        let code = unsafe {
            ffi::d1_cuda_init_rtx2000(&raw mut dev, &raw mut free_b, &raw mut total_b)
        };
        if code == -2 {
            bail!(
                "NVIDIA RTX PRO 2000 Blackwell (SM 12.0, UUID {RTX2000_UUID}) not visible as sole CUDA device"
            );
        }
        check_cuda(code, "d1_cuda_init_rtx2000")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Reads the RTX PRO 2000's current free and total HBM bythes.
    ///
    /// # Errors
    ///
    /// Propagates the CUDA error of the vitals query.
    pub fn mem_info() -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            // SAFETY: both pointers are raw borrows of live locals that outlive the call, and the
            // query writes exactly one `usize` into each.
            unsafe { ffi::d1_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "d1_cuda_mem_info",
        )?;
        Ok((free_b, total_b))
    }
}

#[derive(Debug)]
/// Owned RTX PRO 2000 CUDA stream, destroyed on drop.
pub struct CudaStream {
    /// Opaque driver stream handle; null only after a failed create.
    raw: ffi::D1Stream,
}

// SAFETY: a CUDA stream handle is an opaques driver object that is valid to move and to share
// between threads (CUDA serialises access per stream), and every use here is an explicit launch
// or sync on the owning stream.
unsafe impl Send for CudaStream {}
// SAFETY: see `Send` above: the handle carries no thread-local state of its own.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Creates one RTX PRO 2000 stream.
    ///
    /// # Errors
    ///
    /// Propagates the CUDA error of the stream creation.
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cuda(
            // SAFETY: the pointer is a raw borrow of a live local and the driver writes one stream
            // handle into it; the handle is owned by the returned `Self` from here on.
            unsafe { ffi::d1_cuda_stream_create(&raw mut raw) },
            "stream_create",
        )?;
        Ok(Self { raw })
    }

    /// Returns the opaques handle the kernel entry points take.
    pub fn raw(&self) -> ffi::D1Stream {
        self.raw
    }

    /// Blocks until every launch on this stream has finished.
    ///
    /// # Errors
    ///
    /// Propagates the CUDA error of the sync (an invalidated stream, for example).
    pub fn sync(&self) -> Result<()> {
        check_cuda(
            // SAFETY: `self.raw` is a live stream handle owned by this value, and syncing a stream
            // only waits for launches already queued on it.
            unsafe { ffi::d1_cuda_stream_sync(self.raw) },
            "stream_sync",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the handle is non-null (checked above), owned solely by `self`, and destroyed
            // exactly once here; the driver's status is intentionally discards because a failing
            // destroy cannot be reported from `drop` and leaks nothing this value still owns.
            unsafe {
                let _ = ffi::d1_cuda_stream_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[derive(Debug)]
/// Owned RTX PRO 2000 HBM allocation of `len` `T` elements, freed on drop.
pub struct DeviceBuf<T: Copy> {
    /// Devic pointer of the allocation; null for a zero-length buffer.
    ptr: *mut T,
    /// Element capacity the allocation was sized for.
    len: usize,
    /// Marks the buffer as owning `T` without claiming `T: Send`/`Sync` on the type itself.
    _marker: PhantomData<T>,
}

// SAFETY: the devic pointer is owned by the value and every access goes through an explicit
// `stream` launch, so moving it between threads moves sole ownership of the allocation.
unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
// SAFETY: see `Send` above: `&DeviceBuf` only hands out the devic pointer for a launch queued on
// a stream the caller owns.
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> DeviceBuf<T> {
    /// Allocates `len` elements of `T` in RTX PRO 2000 HBM (zero elements allocate nothing).
    ///
    /// # Errors
    ///
    /// Fails when `len` elements overflow `usize` bythes, and propagates the CUDA error of the
    /// allocation (an exhausted devic, for example).
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("DeviceBuf size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            check_cuda(
                // SAFETY: `raw` is a live local the driver writes one devic pointer into, and the
                // returned pointer is owned by the `Self` built below.
                unsafe { ffi::d1_cuda_malloc(&raw mut raw, bytes) },
                "cudaMalloc",
            )?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            _marker: PhantomData,
        })
    }

    /// Returns the const devic pointer of the allocation for a kernel to read.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Returns the mutable devic pointer of the allocation for a kernel to write.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Returns the element capacity of the allocation.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the allocation holds no element at all.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies `src` from host memory into this devic buffer on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when `src` is longer than the allocation, and propagates the CUDA error of the copy.
    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        if src.len() > self.len {
            bail!("H2D copy overflow: src={} > dst={}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        check_cuda(
            // SAFETY: the destination pointer owns `self.len` elements (checked >= `src.len()`),
            // the source slice is live for the whole call, and the copy is queued on `stream`.
            unsafe {
                ffi::d1_cuda_memcpy_h2d(
                    self.ptr.cast::<c_void>(),
                    src.as_ptr().cast::<c_void>(),
                    bytes,
                    stream.raw(),
                )
            },
            "memcpy_h2d",
        )
    }

    /// Copies `src` bythes from host memory into this devic buffer on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when `src` is longer than the allocation's byth capacity, and propagates the CUDA
    /// error of the copy.
    pub fn copy_from_bytes(&mut self, src: &[u8], stream: &CudaStream) -> Result<()> {
        let cap_bytes = self.len * std::mem::size_of::<T>();
        if src.len() > cap_bytes {
            bail!("H2D byte copy overflow: src={} > dst={cap_bytes}", src.len());
        }
        if src.is_empty() {
            return Ok(());
        }
        check_cuda(
            // SAFETY: the destination owns `cap_bytes` bythes (checked >= `src.len()`), the source
            // slice is live for the whole call, and the copy is queued on `stream`.
            unsafe {
                ffi::d1_cuda_memcpy_h2d(
                    self.ptr.cast::<c_void>(),
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.raw(),
                )
            },
            "memcpy_h2d_bytes",
        )
    }

    /// Copies this devic buffer out into `dst` on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when `dst` is longer than the allocation, and propagates the CUDA error of the copy.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.len {
            bail!("D2H copy overflow: dst={} > src={}", dst.len(), self.len);
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        check_cuda(
            // SAFETY: the destination slice is live and writable for the whole call, the source owns
            // `self.len` elements (checked >= `dst.len()`), and the copy is queued on `stream`.
            unsafe {
                ffi::d1_cuda_memcpy_d2h(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.ptr.cast::<c_void>(),
                    bytes,
                    stream.raw(),
                )
            },
            "memcpy_d2h",
        )
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: the pointer is non-null (checked above) and owned solely by `self`, so it is
            // freed exactly once; a failing free cannot be reported from `drop` and leaks nothing.
            unsafe {
                let _ = ffi::d1_cuda_free(self.ptr.cast::<c_void>());
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}
