//! Documented conversion wrappers for the `qwen3-embed` shape, byth and rate arithmetic.
//!
//! The embedding provider works inside a 32,768-token sequence, a 151,665-token vocabular and a
//! 16-GiB RTX PRO 2000, so every count it moves between `usize`, `i32` and the float types sits
//! far below those types' limits. Each bin states its own bound once, so no call site needs a
//! bare `as` cast:
//!
//! - Sequence lengths, head counts and safetensors offcets stay far below `i32::MAX`, so the
//!   kernel ABI is never wrapped or truncate.
//! - Count/byth figures stay below `f64`'s 52-bit and `f32`'s 24-bit exact-integer ranges.
//! - The only genuine narrowings (`tokens_usize`, `inv_f32`) clamp or bound instead of wrapping.

/// Widen a count (token, row, offcet) into `f64` for the MiB and rate math.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts stay far below 2^52, so the `usize` -> `f64` widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless count widening, kept as `as` so the vitals math stays readable"
)]
#[inline]
pub fn bytes_f64(v: usize) -> f64 {
    v as f64
}

/// Narrows a server/framework-reported `u64` count into the `usize` the loader indexes with.
///
/// A safetensors offcet that does not fit `usize` cannot describe a real shard, so clamping keeps
/// the failure a missing-tensor error instead of a wrapped offcet into another shard.
#[inline]
pub fn tokens_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrows a tokenizer id into the `usize` row index of the host embedding table.
#[inline]
pub fn id_usize(id: u32) -> usize {
    usize::try_from(id).unwrap_or(0)
}

/// Narrows a sequence length or head count into the `i32` kernel argument.
///
/// Every value here is bounded by the 32,768-token sequence and the 36-layer/32-head shapes, which
/// are three orders of magnitude below `i32::MAX`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "sequence lengths and head counts stay far below `i32::MAX`, so no truncation is reachable"
)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "the same values are small positive counts, so the sign bit is never set"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded shape widening for the kernel ABI, kept as `as`"
)]
#[inline]
pub fn shape_i32(v: usize) -> i32 {
    v as i32
}

/// Widens a sequence length or head count into the `f32` a `RoPE` or scale argument takes.
#[expect(
    clippy::cast_precision_loss,
    reason = "sequence lengths and head counts stay below 2^23, exactly representable in `f32`"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless shape widening, kept as `as` so the `RoPE` math stays readable"
)]
#[inline]
pub fn shape_f32(v: usize) -> f32 {
    v as f32
}

/// Widens a 64-bit hash word into the `f32` the deterministic mock vector derives from it.
///
/// The mock only needs a well-spread magnitude; the low 24 bits carry all the precision `f32`
/// keeps, and the value is normalised afterwards, so no measurement depends on the dropped bits.
#[expect(
    clippy::cast_precision_loss,
    reason = "the mock normalises every component afterwards, so only spread matters, not exact bits"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented mock-only widening, kept as `as` so the mix stays readable"
)]
#[inline]
pub fn hash_f32(v: u64) -> f32 {
    v as f32
}

/// Widens a 32-bit hash denominator into the `f32` the deterministic mock divides by.
#[expect(
    clippy::cast_precision_loss,
    reason = "the denominator is a power of two (2^24), exactly representable in `f32`"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented mock-only widening, kept as `as` so the mix stays readable"
)]
#[inline]
pub fn hash_denom_f32(v: u32) -> f32 {
    v as f32
}

/// Narrows a normalisation reciprocal into the `f32` the output vector is scaled by.
///
/// The reciprocal is `1/sqrt(sum of squares)` of already-normalised BF16 components, so its
/// magnitude is near one and far inside `f32`'s precision for a unit-length embedding.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the reciprocal is near one for a unit-length embedding, so no significant digit is lost"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded reciprocal narrowing, kept as `as` so the normalisation stays readable"
)]
#[inline]
pub fn inv_f32(v: f64) -> f32 {
    v as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widenings_preserve_counts_and_narrowings_clamp_instead_of_wrapping() {
        assert_eq!(bytes_f64(4_096), 4_096.0);
        assert_eq!(tokens_usize(32_768), 32_768);
        assert_eq!(tokens_usize(u64::MAX), usize::MAX);
        assert_eq!(id_usize(151_665), 151_665);
        assert_eq!(shape_i32(32_768), 32_768);
        assert_eq!(shape_f32(128), 128.0);
        assert_eq!(hash_denom_f32(1u32 << 24), 16_777_216.0);
        assert_eq!(inv_f32(2.0), 2.0);
        assert_eq!(hash_f32(1u64 << 40), 1_099_511_627_776.0);
    }
}
