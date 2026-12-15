//! Documented conversion wrappers for the `d1-decision` token, tree and rate arithmetic.
//!
//! The decision provider works inside a 32,768-token native context and a 16-GiB RTX PRO 2000, so
//! every count it moves between `usize`, `i32` and `f64` sits many orders of magnitude below the
//! type's limit. Each bin here states its own bound once, so no call site needs a bare `as` cast:
//!
//! - Token ids and tree positions are bounded by the 32,768-token context, which fits `i32` and is
//!   non-negative, so neither the sign bit nor a truncation is reachable.
//! - Count/byte figures stay below `f64`'s 52-bit mantissa, so widening to `f64` is lossless.
//! - The one genuine narrowing (`dim_u8`) is a 26-entry alphabet offset and clamps instead.

/// Widen a count (tokens, options, levels, iterations) into `f64` for the rate and expected-value
/// math. Every such count is at most a few thousand, far below `f64`'s 52-bit mantissa.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts stay far below 2^52, so the `usize` -> `f64` widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless count widening, kept as `as` so the score math stays readable"
)]
#[inline]
pub fn count_f64(v: usize) -> f64 {
    v as f64
}

/// Widen a `u64` counter (server-reported token totals) into `f64` for latency/rate display.
#[expect(
    clippy::cast_precision_loss,
    reason = "server-reported token totals stay far below 2^52, so the widened rate is exact"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless counter widening kept as `as` so the bench math stays readable"
)]
#[inline]
pub fn wide_f64(v: u64) -> f64 {
    v as f64
}

/// Narrows a server-reported `u64` token count into the `usize` a prepared decision carries.
///
/// A decision cannot report more tokens than the 32,768-token context, so clamping at
/// `usize::MAX` keeps a corrupt count visible instead of wrapping it.
#[inline]
pub fn tokens_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrows a tokenizer id (non-negative by construction) into the `usize` readout index.
///
/// A negative id cannot come out of the tokenizer; clamping at 0 keeps a corrupt id from
/// indexing an unrelated readout group, and `Option`-less code keeps the hot path branch-free.
#[inline]
pub fn token_usize(id: i32) -> usize {
    usize::try_from(id).unwrap_or(0)
}

/// Widens a tokenizer id into the `i32` token stream the SM 12.0 kernels read.
///
/// The checkpoient's vocabular is far below `i32::MAX`, so the sign bit is never set.
#[expect(
    clippy::cast_possible_wrap,
    reason = "the d1-3B vocabular is far below `i32::MAX`, so no token id can set the sign bit"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded token-id widening kept as `as`"
)]
#[inline]
pub fn token_i32(id: u32) -> i32 {
    id as i32
}

/// Narrows a tree index or position (bounded by the 32,768-token context) into the `i32` the
/// `ShortConv`/attention metadata arrays hold.
#[expect(
    clippy::cast_possible_truncation,
    reason = "tree indices stay below the 32,768-token context, far inside `i32::MAX`"
)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "tree indices are non-negative and far below `i32::MAX`, so no wrap is reachable"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded tree-index narrowing kept as `as`"
)]
#[inline]
pub fn tree_i32(v: usize) -> i32 {
    v as i32
}

/// Narrows a letter offset (0..26) into the `u8` the option-code alphabet adds onto `b'A'`.
///
/// Option codes are at most 26 labels here; an oversized offset clamps at `u8::MAX` instead of
/// wrapping back into a valid-looking letter.
#[inline]
pub fn dim_u8(v: usize) -> u8 {
    u8::try_from(v).unwrap_or(u8::MAX)
}


/// Narrows a fixed architecture shape dim (q/kv heads, head dim, layer count) into the `i32`
/// kernel argument the SM 12.0 entry points take.
#[expect(
    clippy::cast_possible_truncation,
    reason = "fixed d1-3B shapes (32 q heads, 8 kv heads, 2048 hidden) stay far below `i32::MAX`"
)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "the same fixed dims are small positive values, so no wrap is reachable"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded shape widening for the kernel ABI, kept as `as`"
)]
#[inline]
pub fn shape_i32(v: usize) -> i32 {
    v as i32
}

/// Widen a `usize` byth count (the RTX PRO 2000's 16 GiB VRAM figures) into `f64` for GiB math.
#[expect(
    clippy::cast_precision_loss,
    reason = "RTX PRO 2000 VRAM figures stay far below 2^52 bythes, so the widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless byth widening, kept as `as` so the VRAM math stays readable"
)]
#[inline]
pub fn bytes_f64(v: usize) -> f64 {
    v as f64
}


/// Widens a fixed architecture shape dim into the `f32` scale argument the attention kernel takes.
///
/// The values here are head dims (64) and hidden sizes (2048), far inside `f32`'s exact-integer
/// range, so the injected scale is exactly the shape it names.
#[expect(
    clippy::cast_precision_loss,
    reason = "head dims and hidden sizes stay far inside `f32`'s exact-integer range"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless shape widening, kept as `as` so the attention scale stays readable"
)]
#[inline]
pub fn shape_f32(v: usize) -> f32 {
    v as f32
}

/// Widen a `usize` token/request count into the `u64` metrics counters.
#[expect(
    clippy::as_conversions,
    reason = "counts stay far below `u64::MAX`, so the documented widening is lossless"
)]
#[inline]
pub fn count_u64(v: usize) -> u64 {
    v as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widenings_preserve_small_counts_and_narrowings_clamp_instead_of_wrapping() {
        assert_eq!(count_f64(9), 9.0);
        assert_eq!(wide_f64(32_768), 32_768.0);
        assert_eq!(tokens_usize(4_096), 4_096);
        assert_eq!(tokens_usize(u64::MAX), usize::MAX);
        assert_eq!(token_usize(31), 31);
        assert_eq!(token_usize(-7), 0);
        assert_eq!(token_i32(32_000), 32_000);
        assert_eq!(tree_i32(32_767), 32_767);
        assert_eq!(dim_u8(25), 25);
        assert_eq!(dim_u8(300), u8::MAX);
    }
}
