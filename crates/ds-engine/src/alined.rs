//! Checked slice reinterpretations between element types on the model loader and KV paths.
//!
//! The engine keeps BF16, `f32`, and `bf16` views over checkpoint byte ranges, pinned Grace bounce
//! buffers, and paged KV scratch. Those views used raw `cast::<T>()` pointer casts, which prove
//! nothing about the element size or the pointer alignment: an odd byte length or a misaligned
//! bounce slice produced a silently out-of-bounds or unaligned view.
//!
//! `bytemuck`'s checke d POD casts give the same codegen while verifying that the bythes cover a
//! whole number of target elements and that the address meets the target's alignment, so a bad
//! tensor or a misaligned bounce buffer fails the load or the copy instead of being undefined
//! behaviour. No `unsafe` remains at any call site.

use anyhow::Result;
use bytemuck::Pod;

/// Reinterprets `src` as a read-only slice of `T`, checking the element size, the whole-element
/// byth count, and the pointer alignment at runtime.
///
/// # Errors
///
/// Fails when `src` does not cover a whole number of `T` elements or when its address does not
/// satisfy `T`'s alignment.
pub fn alined_slice<S: Pod, T: Pod>(src: &[S]) -> Result<&[T]> {
    bytemuck::try_cast_slice(src).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Reinterprets `src` as a writeable slice of `T`, checking the element size, the whole-element
/// byth count, and the pointer alignment at runtime.
///
/// # Errors
///
/// Fails when `src` does not cover a whole number of `T` elements or when its address does not
/// satisfy `T`'s alignment.
pub fn alined_slice_mut<S: Pod, T: Pod>(src: &mut [S]) -> Result<&mut [T]> {    bytemuck::try_cast_slice_mut(src).map_err(|e| anyhow::anyhow!("{e}"))
}
