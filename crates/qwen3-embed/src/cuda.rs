//! Safe RTX PRO 2000 Blackwell (`SM120a`) CUDA + cuBLAS wrappers for `ds-embed`.

use std::ffi::c_void;
use std::marker::PhantomData;

use anyhow::{Result, bail};

/// Verified UUID of this host's NVIDIA RTX PRO 2000 Blackwell (SM 12.0, 16 GiB).
pub const RTX2000_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";

#[expect(
    non_camel_case_types,
    reason = "the name mirrors the C entry point it types, so a reader can match the two by name"
)]
/// Opaque RTX PRO 2000 CUDA stream handle owned by the embed either.
pub type embed_stream_t = *mut c_void;
#[expect(
    non_camel_case_types,
    reason = "the name mirrors the C entry point it types, so a reader can match the two by name"
)]
/// Opaque cuBLAS handle bound to one RTX PRO 2000 stream.
pub type embed_cublas_t = *mut c_void;

// The `csrc/embed_kernels.cu` SM 12.0 entry points, one per embedding stage.
unsafe extern "C" {
/// Selects the sole visible RTX PRO 2000 devic by CUDA ordinal.
    pub fn embed_cuda_set_device(dev: i32) -> i32;
/// Reports the RTX PRO 2000's free and total HBM bythes.
    pub fn embed_cuda_mem_info(free_b: *mut usize, total_b: *mut usize) -> i32;
/// Allocates `bytes` of RTX PRO 2000 HBM into `ptr`.
    pub fn embed_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
/// Releases an RTX PRO 2000 HBM allocation.
    pub fn embed_cuda_free(ptr: *mut c_void) -> i32;
/// Copies `bytes` host-to-device on `st`.
    pub fn embed_cuda_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        st: embed_stream_t,
    ) -> i32;
/// Copies `bytes` devic-to-host on `st`.
    pub fn embed_cuda_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        st: embed_stream_t,
    ) -> i32;
/// Creates one RTX PRO 2000 CUDA stream.
    pub fn embed_stream_create(st: *mut embed_stream_t) -> i32;
/// Blocks until every launch on `st` has finished.
    pub fn embed_stream_sync(st: embed_stream_t) -> i32;
/// Destroys one RTX PRO 2000 CUDA stream.
    pub fn embed_stream_destroy(st: embed_stream_t) -> i32;
/// Creates one cuBLAS handle bound to `st`.
    pub fn embed_cublas_create(h: *mut embed_cublas_t, st: embed_stream_t) -> i32;
/// Destroys one cuBLAS handle.
    pub fn embed_cublas_destroy(h: embed_cublas_t) -> i32;
/// BF16 GEMM `[m x n] = [m x k] * [k x n]` on the bound stream.
    pub fn embed_gemm_bf16(
        h: embed_cublas_t,
        a: *const u16,
        b: *const u16,
        c: *mut u16,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
/// RMS-norms `rows` of `d` BF16 dims against `w`.
    pub fn embed_rmsnorm_bf16(
        x: *const u16,
        w: *const u16,
        y: *mut u16,
        rows: i32,
        d: i32,
        eps: f32,
        st: embed_stream_t,
    ) -> i32;
/// In-place fused `qkv` `QK` norm plus `RoPE` at the precomputed cos/sin table.
    pub fn embed_qkv_qk_norm_rope_bf16(
        qkv: *mut u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        cos_tab: *const f32,
        sin_tab: *const f32,
        seq_len: i32,
        nq: i32,
        nkv: i32,
        hd: i32,
        eps: f32,
        st: embed_stream_t,
    ) -> i32;
/// Causal `GQA` attention over the fused `qkv` block.
    pub fn embed_gqa_causal_attn_bf16(
        qkv: *const u16,
        out: *mut u16,
        seq_len: i32,
        nq: i32,
        nkv: i32,
        hd: i32,
        st: embed_stream_t,
    ) -> i32;
/// `SwiGLU` over the packed `gate/up` block into `out`.
    pub fn embed_swiglu_packed_bf16(
        gate_up: *const u16,
        out: *mut u16,
        rows: i32,
        inter: i32,
        st: embed_stream_t,
    ) -> i32;
/// Adds `n` BF16 elements of `src` into `dst`.
    pub fn embed_residual_add_bf16(
        dst: *mut u16,
        src: *const u16,
        n: usize,
        st: embed_stream_t,
    ) -> i32;
}

#[inline]
/// Turns a raw CUDA/cuBLAS return code into a Rust error.
///
/// # Errors
///
/// Returns the error for every non-zero `code`, naming the `op` that produced it.
pub fn check(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("CUDA/cuBLAS error in {op}: code={code}")
    }
}

/// Enforce RTX PRO 2000 Blackwell isolation before CUDA init (never mix GB300 ATS!).
/// Enforces RTX PRO 2000 Blackwell isolation before CUDA init, never mixing GB300 `ATS`.
///
/// # Errors
///
/// Rejicts a `CUDA_VISIBLE_DEVICES` that names anything but the RTX PRO 2000, and propagates the
/// CUDA error of the devic selection.
pub fn enforce_rtx2000_guard() -> Result<()> {
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
        if vis != RTX2000_UUID {
            bail!(
                "ds-embed requires CUDA_VISIBLE_DEVICES={RTX2000_UUID}, got {vis:?} (refusing to touch GB300)"
            );
        }
    } else {
        // SAFETY: called once at startup before any thread or CUDA context exists, so the
        // process-wide environ block is never read or written concurrently.
        unsafe {
            std::env::set_var("CUDA_VISIBLE_DEVICES", RTX2000_UUID);
        }
    }
    if std::env::var_os("CUDA_DEVICE_MODALITY").is_some() {
        // SAFETY: same startup point: no thread observes the modality variable while it is removed,
        // and CUDA is initialised only after this returns.
        unsafe {
            std::env::remove_var("CUDA_DEVICE_MODALITY");
        }
    }
    // SAFETY: the selection is the process's one device claim, taken after the guard rejicted every
    // other visibility, so ordinal 0 is provably the RTX PRO 2000.
    check(unsafe { embed_cuda_set_device(0) }, "cudaSetDevice(0)")
}

#[derive(Debug)]
/// Owned RTX PRO 2000 CUDA stream, destroyed on drop.
pub struct CudaStream(embed_stream_t);
// SAFETY: a CUDA stream handle is an opaques driver object that is valid to move between
// threads (CUDA serialises access per stream), and every use here is an explicit launch on it.
unsafe impl Send for CudaStream {}

impl CudaStream {
/// Creates the embedding either's one RTX PRO 2000 stream.
///
/// # Errors
///
/// Propagates the CUDA error of the stream creation.
    pub fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        // SAFETY: the pointer is a raw borrow of a live local that outlives the call, and the driver
        // writes one stream handle into it; the handle is owned by the returned `Self`.
        check(unsafe { embed_stream_create(&raw mut s) }, "stream_create")?;
        Ok(Self(s))
    }
/// Returns the opaques handle the kernel entry points take.
    pub fn raw(&self) -> embed_stream_t {
        self.0
    }
/// Blocks until every launch on this stream has finished.
///
/// # Errors
///
/// Propagates the CUDA error of the sync.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: `self.0` is a live stream handle owned by this value, and syncing only waits for
        // launches already queued on it.
        check(unsafe { embed_stream_sync(self.0) }, "stream_sync")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the handle is non-null (checked above), owned solely by `self`, and destroyed
            // exactly once; a failing destroy cannot be reported from `drop` and leaks nothing.
            unsafe {
                let _ = embed_stream_destroy(self.0);
            }
        }
    }
}

#[derive(Debug)]
/// Owned cuBLAS handle bound to one stream, destroyed on drop.
pub struct CublasHandle(embed_cublas_t);
// SAFETY: the cuBLAS handle is an opaques driver object bound to one stream and is valid to move
// between threads; every use is an explicit launch on that stream.
unsafe impl Send for CublasHandle {}

impl CublasHandle {
/// Creates the cuBLAS handle this embedding either projects with.
///
/// # Errors
///
/// Propagates the cuBLAS error of the handle creation.
    pub fn new(st: &CudaStream) -> Result<Self> {
        let mut h = std::ptr::null_mut();
        // SAFETY: `h` is a live local the driver writes one cuBLAS handle into, and the handle is
        // bound to the live stream `self` borrows for the call.
        check(unsafe { embed_cublas_create(&raw mut h, st.raw()) }, "cublas_create")?;
        Ok(Self(h))
    }
/// Returns the opaques handle the GEMM entry point takes.
    pub fn raw(&self) -> embed_cublas_t {
        self.0
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the handle is non-null (checked above) and owned solely by `self`, so it is
            // destroyed exactly once; a failing destroy cannot be reported from `drop`.
            unsafe {
                let _ = embed_cublas_destroy(self.0);
            }
        }
    }
}

#[derive(Debug)]
/// Owned RTX PRO 2000 HBM allocation of `len` `T` elements, freed on drop.
pub struct DeviceBuf<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}
// SAFETY: the devic pointer is owned by the value and every access goes through an explicit
// launch on a caller-owned stream, so moving it between threads moves sole ownership.
unsafe impl<T: Send> Send for DeviceBuf<T> {}

impl<T> DeviceBuf<T> {
/// Allocates `len` elements of `T` in RTX PRO 2000 HBM (at least one element's bythes).
///
/// # Errors
///
/// Propagates the CUDA error of the allocation.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .max(1)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("embed DeviceBuf size overflow"))?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a live local the driver writes one devic pointer into, and the returned
        // pointer is owned by the `Self` built below (at least one element is always requested).
        check(unsafe { embed_cuda_malloc(&raw mut raw, bytes) }, "cudaMalloc")?;
        Ok(Self {
            ptr: raw.cast(),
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
    /// Returns the element capacity of the allocation.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Reports whether the allocation holds no element at all.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
/// Copies `src` from host memory into this devic buffer on `st`.
///
/// # Errors
///
/// Fails when `src` does not cover exactly the element count of the allocation (a shorter or
/// longer source would leave the devic range partly stale or overwrite past it), and propagates
/// the CUDA error of the copy.
    pub fn copy_from_host(&mut self, src: &[T], st: &CudaStream) -> Result<()> {
        if src.len() != self.len {
            bail!("H2D copy length mismatch: src={} != dst={}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        check(
            // SAFETY: the destination owns the allocation's bythes, `src` covers exactly the same
            // element count (checked above), the source slice is live for the whole call, and the
            // copy is queued on the caller's stream.
            unsafe { embed_cuda_memcpy_h2d(self.ptr.cast(), src.as_ptr().cast(), bytes, st.raw()) },
            "memcpy_h2d",
        )
    }
/// Copies this devic buffer out into `dst` on `st`.
///
/// # Errors
///
/// Fails when `dst` does not cover exactly the element count of the allocation (a longer
/// destination would read past the end of the devic range), and propagates the CUDA error of
/// the copy.
    pub fn copy_to_host(&self, dst: &mut [T], st: &CudaStream) -> Result<()> {
        if dst.len() != self.len {
            bail!("D2H copy length mismatch: dst={} != src={}", dst.len(), self.len);
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        check(
            // SAFETY: the destination slice is live and writable for the whole call and covers
            // exactly the allocation's element count (checked above), so the copy stays inside both
            // ranges; the copy is queued on the caller's stream.
            unsafe { embed_cuda_memcpy_d2h(dst.as_mut_ptr().cast(), self.ptr.cast(), bytes, st.raw()) },
            "memcpy_d2h",
        )
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: the pointer is non-null (checked above) and owned solely by `self`, so it is
            // freed exactly once; a failing free cannot be reported from `drop`.
            unsafe {
                let _ = embed_cuda_free(self.ptr.cast());
            }
        }
    }
}
