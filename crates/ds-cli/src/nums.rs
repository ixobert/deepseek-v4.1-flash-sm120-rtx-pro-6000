//! Documented conversion wrappers for the display-only arithmetic in the `ds` CLI.
//!
//! Everything here exists so the CLI can widen token/row counts into float rates or `u128`
//! session totals without a bare, unexplained `as` cast at each call site. Each wrappers
//! states its own bound: token counts and terminal dims on this host are at most a handful of
//! millions, far below `f64`'s 52-bit mantissa and far inside `u64`/`u128`, so the widening is
//! lossless. The only genuine narrowing (`dim_u16`) clamps instead of truncating.

/// Widen a `usize` token/row count into the `u64` session counters.
///
/// Token counts are bounded by the model's 1,048,576-token context and by terminal row
/// counts, so the `usize` -> `u64` widening is lossless on this 64-bit target.
#[expect(
    clippy::as_conversions,
    reason = "token/row counts are far below `u64::MAX`, so the documented widening is lossless"
)]
#[inline]
pub(crate) fn count_u64(v: usize) -> u64 {
    v as u64
}

/// Widen a `usize` token count into the `u128` cache-session totals.
///
/// The `u128` accumulator exists so multi-turn sessions cannot overflow, and every addend is a
/// per-turn token count, so the `usize` -> `u128` widening is lossless on this 64-bit target.
#[expect(
    clippy::as_conversions,
    reason = "per-turn token counts are far below `u128::MAX`, so the widening is lossless"
)]
#[inline]
pub(crate) fn count_u128(v: usize) -> u128 {
    v as u128
}

/// Widen a `usize` token count into `f64` for rates and percentanges.
///
/// Token counts stay below the 1,048,576-token context (and terminal row counts far below it),
/// both of which are exactly representable in `f64`'s 52-bit mantissa.
#[expect(
    clippy::cast_precision_loss,
    reason = "token/row counts stay far below 2^52, so the `usize` -> `f64` widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless token-count widening, kept as `as` so the rates stay readable"
)]
#[inline]
pub(crate) fn count_f64(v: usize) -> f64 {
    v as f64
}

/// Widen a `u64` counter into `f64` for rates and percentanges.
///
/// The counters that reach here are token totals and millisecond latency sums or aggregates of
/// them, all far below `f64`'s 52-bit mantissa.
#[expect(
    clippy::cast_precision_loss,
    reason = "token/latency counters stay far below 2^52, so the widening is lossless"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless counter widening, kept as `as` so the rates stay readable"
)]
#[inline]
pub(crate) fn wide_f64(v: u64) -> f64 {
    v as f64
}

/// Widen a `u128` token total into `f64` for percentanges.
///
/// Percentanges only need a few significant digits, and the totals are bounded by a session's
/// token count, so the potential mantissa rounding never changes a displayed tenth of a percent.
#[expect(
    clippy::cast_precision_loss,
    reason = "percentange display only needs a few significant digits of the session total"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented display-only widening for cache percentanges"
)]
#[inline]
pub(crate) fn total_f64(v: u128) -> f64 {
    v as f64
}

/// Narrow a `usize` row/column count into a `u16` terminal dimension, clamping at `u16::MAX`.
///
/// `ratatui` areas are `u16`-sized, so an oversized measurement must clamp: truncating it would
/// wrap around and render into the wrong region of the screen.
#[inline]
pub(crate) fn dim_u16(v: usize) -> u16 {
    u16::try_from(v).unwrap_or(u16::MAX)
}

/// Narrow a server-reported `u64` token count into the `usize` the CLI counters use.
///
/// A `u64` count that does not fit `usize` is impossible for a real request (it would exceed any
/// context this engine can allocate), so clamping at `usize::MAX` keeps the display truthful
/// instead of wrapping.
#[inline]
pub(crate) fn tokens_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Narrow a pid file's `u64` pid into the `u32` the OS pid API uses.
///
/// Pids always fit `u32`; a corrupt pid file that does not is rejected instead of silently
/// wrapping into an unrelated process.
#[inline]
pub(crate) fn pid_u32(v: u64) -> Option<u32> {
    u32::try_from(v).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widenings_preserve_small_counts_and_narrowing_clamps_instead_of_wrapping() {
        assert_eq!(count_u64(1_048_576), 1_048_576);
        assert_eq!(count_u128(1_048_576), 1_048_576u128);
        assert_eq!(count_f64(1_048_576), 1_048_576.0);
        assert_eq!(wide_f64(4_096), 4_096.0);
        assert_eq!(total_f64(16_384u128), 16_384.0);
        assert_eq!(dim_u16(14), 14);
        assert_eq!(dim_u16(usize::from(u16::MAX) + 1), u16::MAX);
        assert_eq!(tokens_usize(4_096u64), 4_096);
        assert_eq!(pid_u32(u64::from(std::process::id())), Some(std::process::id()));
        assert_eq!(pid_u32(u64::MAX), None);
    }
}
