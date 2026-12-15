//! Documented conversion wrappers for the measurement arithmetic in `ds-bench`.
//!
//! The harness widens token, byte, layer and iteration counts into `f64`/`f32` rates, moves
//! server-reported `u64` counts into the `usize` counters, and hands fixed model shapes to the
//! SM103 kernel ABI. Every wrappers here states its own bound once, so no call site needs a bare,
//! unexplained `as` cast and no measurement path silently wraps or truncates:
//!
//! - Token/byte/row counts on this host are bounded by the 1,048,576-token context, the 256,703
//!   MiB HBM and a 100x100 Game-of-Life grid, all far below `f64`'s 52-bit mantissa.
//! - Model and kernel shapes (M, N, K, heads, head dim, topk) are fixed by DeepSeek-V4.1 and far
//!   below `i32`'s positive range, so the `i32` kernel ABI is never wrapped.
//! - The only genuine narrowings (`tokens_usize`, `exit_u8`) clamp or substitute a truthful
//!   value instead of wrapping into an unrelated one.

/// Byth in one GiB, spelled the way the DGX Station GB300 vitals are reported.
pub(crate) const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Widen a token, iteration or row count into `f64` for the rate math.
///
/// Every such count stays below the 1,048,576-token context (or a 100x100 grid / 200 kernel
/// iterations), both exactly representable in `f64`'s 52-bit mantissa.
#[expect(
    clippy::cast_precision_loss,
    reason = "token/iteration/row counts stay far below 2^52, so the `usize` -> `f64` widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless count widening, kept as `as` so the rate math stays readable"
)]
#[inline]
pub(crate) fn count_f64(v: usize) -> f64 {
    v as f64
}

/// Widen a `usize` byth count (HBM free/used, kernel traffic) into `f64` for GiB and GB/s math.
///
/// The largest byth count here is the GB300's 256,703 MiB HBM, two orders of magnitude below
/// `f64`'s 52-bit mantissa.
#[expect(
    clippy::cast_precision_loss,
    reason = "HBM/kernel byth counts stay below 2^52, so the `usize` -> `f64` widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless byth widening, kept as `as` so the bandwidth math stays readable"
)]
#[inline]
pub(crate) fn bytes_f64(v: usize) -> f64 {
    v as f64
}

/// Widen a `u64` unix-second or token counter into `f64`.
///
/// Cycle stamps and token totals stay far below `f64`'s 52-bit mantissa, so whole seconds remain
/// exactly representable and no displayed elapse loses a second.
#[expect(
    clippy::cast_precision_loss,
    reason = "whole unix seconds and token totals stay far below 2^52"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless counter widening, kept as `as` so the elapse math stays readable"
)]
#[inline]
pub(crate) fn wide_f64(v: u64) -> f64 {
    v as f64
}

/// Widen a `usize` byte/token count into the `u64` reciept counters.
///
/// A reciept counter is `u64` so downstream JSON readers never see a platform-sized field, and
/// every count here is far below `u64::MAX` on this 64-bit target.
#[expect(
    clippy::as_conversions,
    reason = "byte/token counts are far below `u64::MAX`, so the documented widening is lossless"
)]
#[inline]
pub(crate) fn count_u64(v: usize) -> u64 {
    v as u64
}

/// Converts a non-negative GiB figure into the byth reciept counter.
///
/// The figure is a live HBM reading clamped at zero above, so the sign is never lost, and the
/// byth fraction a GiB reading carries is intentionally dropped by an integer counter.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a GiB reading carries a byth fraction that the integer byth counter intentionally drops"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "the figure is a live HBM reading clamped at zero, so it is never negative"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented non-negative GiB -> byth conversion kept as `as` so the vitals math stays readable"
)]
#[inline]
pub(crate) fn gib_u64(gib: f64) -> u64 {
    let clamped = if gib.is_finite() { gib.max(0.0) } else { 0.0 };
    clamped as u64
}

/// Narrows a server-reported `u64` token count into the `usize` CLIs counters.
///
/// A real request cannot report more tokens than any allocatable context, so clamping at
/// `usize::MAX` keeps the display truthful instead of wrapping.
#[inline]
pub(crate) fn tokens_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrows a fixed model/kernel shape dim into the `i32` kernel ABI.
///
/// DeepSeek-V4.1's widest shape (5120 hidden, 2304 intermediate, 32,768 vocabular) is three
/// orders of magnitude below `i32::MAX`, so neither the sign bit nor a truncation can be reached.
#[expect(
    clippy::cast_possible_truncation,
    reason = "fixed DeepSeek-V4.1 shapes stay far below `i32::MAX`, so no truncation is reachable"
)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "the same fixed shapes never set the sign bit, so no wrap is reachable"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded shape widening for the kernel ABI, kept as `as`"
)]
#[inline]
pub(crate) fn kernel_i32(v: usize) -> i32 {
    v as i32
}

/// Narrows a small token/position count into the `u32` token-id the probe streams.
#[expect(
    clippy::cast_possible_truncation,
    reason = "probe token ids are `100 + index * 37` for a handful of rows, far below `u32::MAX`"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded probe-token widening, kept as `as`"
)]
#[inline]
pub(crate) fn token_u32(v: usize) -> u32 {
    v as u32
}

/// Narrows a small position count into the `i32` position the probe streams.
#[expect(
    clippy::cast_possible_truncation,
    reason = "probe positions are `64 + index` for at most 16 rows, far below `i32::MAX`"
)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "probe positions are small positive values, so the sign bit is never set"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded probe-position narrowing, kept as `as`"
)]
#[inline]
pub(crate) fn position_i32(v: usize) -> i32 {
    v as i32
}

/// Widen a fixed kernel shape dim into the `f32` scale argument the Sparse MLA kernel takes.
///
/// Kernel scale shapes (head dim 512, hidden 5120) stay below `f32`'s 24-bit exact-integer
/// range, so the `f32` scale argument is exactly the injected dim.
#[expect(
    clippy::cast_precision_loss,
    reason = "the values here are head dims and hidden sizes at most 5120, well inside `f32`'s exact-integer range"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless scale widening, kept as `as` so the attention scale stays readable"
)]
#[inline]
pub(crate) fn kernel_f32(v: usize) -> f32 {
    v as f32
}

/// Narrows the process exit code into the `u8` the harness returns from `run_main`.
///
/// Only 0 (pass), 1 (fail) and 124 (timeout) are ever produced; a code that does not fit `u8`
/// becomes the generic failure 1 instead of wrapping into a successful status.
#[inline]
pub(crate) fn exit_u8(code: i32) -> u8 {
    u8::try_from(code).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widenings_preserve_measurement_counts_and_narrowing_clamps_instead_of_wrapping() {
        assert_eq!(count_f64(1_048_576), 1_048_576.0);
        assert_eq!(bytes_f64(256_703), 256_703.0);
        assert_eq!(wide_f64(1_700_000_000), 1_700_000_000.0);
        assert_eq!(count_u64(4_096), 4_096);
        assert_eq!(gib_u64(220.5), 220);
        assert_eq!(gib_u64(-3.0), 0);
        assert_eq!(gib_u64(f64::NAN), 0);
        assert_eq!(tokens_usize(4_096), 4_096);
        assert_eq!(tokens_usize(u64::MAX), usize::MAX);
        assert_eq!(kernel_i32(32_768), 32_768);
        assert_eq!(token_u32(7), 7);
        assert_eq!(position_i32(11), 11);
        assert_eq!(kernel_f32(512), 512.0);
        assert_eq!(exit_u8(0), 0);
        assert_eq!(exit_u8(124), 124);
        assert_eq!(exit_u8(i32::MAX), 1);
    }
}
