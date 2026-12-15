//! Documented conversion wrappers for the `ds-engine` shape, byth, lateny and counter arithmetic.
//!
//! The engine moves counts between `usize`, the `i32` kernel ABI, `i16` dim tables and the float
//! rate types. Every one of those counts is bounded by this machine's fixed model and hardware:
//!
//! - Token counts and positions are bounded by the 1,048,576-token native context; packed batch
//!   rows by `max_num_seqs` (16 today) times that context.
//! - Model shapes (hidden 5120, intermediate 2304, 384 experts, 40 layers, 48 safetensors shards)
//!   and kernel latencies in microseconds are three or more orders below `i32::MAX`.
//! - HBM/Grace byth counts are bounded by the GB300's 256,703 MiB, far below `f64`'s 2^52.
//!
//! Each wrappers states its own bound once, so no call site needs a bare `as` cast. The narrowings
//! that could genuinely lose data (`total_u64`, `count_usize`, `dim_i16`, `dim_usize`, `token_u32`,
//! `unix_i64`, `signed_u64`, `byte_u8`, `wide_u32`) clamp instead of wrapping into an unrelated
//! value, so a corrupt counter shows up as a clamped reading rather than a plausible wrong one.

/// Widen a `u64` counter (unix seconds, token totals, nanosecunds) into `f64`.
#[expect(
    clippy::cast_precision_loss,
    reason = "nanosecund/token counters stay far below 2^52 in any cycle this engine can run"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless counter widening, kept as `as` so the stamp math stays readable"
)]
#[inline]
pub(crate) fn wide_f64(v: u64) -> f64 {
    v as f64
}

/// Narrows a `u32` block/page id into the `usize` a dense table indexes with.
#[inline]
pub(crate) fn id_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Narrows a `u128` running total into the `u64` reciept counter, clamping at `u64::MAX`.
///
/// A cycle's token/byth total cannot reach 2^64 within the 300-second cap, so the clamp only ever
/// fires on a corrupt accumulator — which stays visible instead of wrapping to a small number.
#[inline]
pub(crate) fn total_u64(v: u128) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Narrows a count into a `u32` token id, clamping at `u32::MAX`.
#[inline]
pub(crate) fn token_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Narrows a non-negative unix-second count into the `i64` a civil-date conversion takes.
#[inline]
pub(crate) fn unix_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

/// Narrows a signed date arighmetic result back into `u64`, clamping at zero.
#[inline]
pub(crate) fn signed_u64(v: i64) -> u64 {
    u64::try_from(v).unwrap_or(0)
}

/// Narrows a row, token or byth count into the `i32` kernel ABI, clamping at `i32::MAX`.
///
/// Every count that reaches a SM103 kernel parameter is bounded by `MAX_RUNNER_TOKENS` per step or
/// by the 1,048,576-token native context for positions and KV slot ids, both many orders below
/// `i32::MAX`, so the clamp only fires on a corrupt count instead of wrapping it negative.
#[inline]
pub(crate) fn count_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

/// Narrows a `i32` kernel index back into the `usize` a dense table indexes with, clamping at zero.
#[inline]
pub(crate) fn idx_usize(v: i32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Widen a `usize` count (rows, tokens, byths) into `f64`.
///
/// Counts stay below 2^52 by the same bounds `wide_f64` documents, so no mantissa is lost.
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "row/token/byth counts stay far below 2^52 in any cycle this engine can run"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless count widening, kept as `as` so the scaled math stays readable"
)]
pub(crate) fn size_f64(v: usize) -> f64 {
    v as f64
}


/// Turns a stored Grace-`UVa`/mmap address back into the read-only pointer of `T` it came from.
///
/// The Engram tables and the expert slabs keep their bases as `usize` so they can live in plain
/// host tables; this is the only lossless direction of that round trip.
#[expect(
    clippy::as_conversions,
    reason = "an address stored as `usize` converts back to the pointer it came from; no value is lost"
)]
#[inline]
pub(crate) fn addr_ptr<T>(addr: usize) -> *const T {
    addr as *const T
}

/// Writeable twin of [`addr_ptr`] for a staging slot the launcher writes.
#[expect(
    clippy::as_conversions,
    reason = "an address stored as `usize` converts back to the pointer it came from; no value is lost"
)]
#[inline]
pub(crate) fn addr_ptr_mut<T>(addr: usize) -> *mut T {
    addr as *mut T
}

/// Reports the address of a read-only pointer as the `usize` the host tables store.
#[expect(
    clippy::as_conversions,
    reason = "a live pointer is losslessly representable as an address on this 64-bit host"
)]
#[inline]
pub(crate) fn ptr_usize<T>(p: *const T) -> usize {
    p as usize
}

/// Writeable twin of [`ptr_usize`].
#[expect(
    clippy::as_conversions,
    reason = "a live pointer is losslessly representable as an address on this 64-bit host"
)]
#[inline]
pub(crate) fn ptr_usize_mut<T>(p: *mut T) -> usize {
    p as usize
}

/// Narrows a scaled `f64` counter (a histogram sum divided by its scale) back into `u64`.
///
/// A Prometheus sum can sit marginally outside the `u64` range on a rounding edge, so the
/// conversion clamps at both ends instead of wrapping into an unrelated reading.
#[expect(
    clippy::cast_precision_loss,
    reason = "the clamp above bounds `v` inside the `u64` range, so the narrowing cannot drop a set bit"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the clamp above bounds `v` inside the `u64` range before the narrowing"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "`v` is clamped to `0.0..` before the narrowing, so no sign is lost"
)]
#[expect(
    clippy::as_conversions,
    reason = "the clamp above bounds `v` inside the `u64` range before the narrowing"
)]
#[inline]
pub(crate) fn scaled_u64(v: f64) -> u64 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= u64::MAX as f64 {
        return u64::MAX;
    }
    v as u64
}


/// Narrows a row/token count into the `u64` Prometheus counter, clamping at `u64::MAX`.
///
/// Counters only ever grow by the tokens one cycle admits or emits, far below `u64::MAX`.
#[inline]
pub(crate) fn count_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}


/// Widen a `usize` row/token/texel count into the `f32` a `ViT` scale multiplies with.
///
/// Texel and token counts stay far below `f32`'s 2^23 exact-integer range on this machine.
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "texel/token counts stay below f32's 2^23 exact-integer range on this machine"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless count widening, kept as `as` so the scale math stays readable"
)]
pub(crate) fn size_f32(v: usize) -> f32 {
    v as f32
}


/// Narrows a `i16` dim table entry back into the `usize` a loop bound takes, clamping at zero.
#[inline]
pub(crate) fn dim_usize(v: i16) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Narrows a row or head dim into the `i16` dim table, clamping at `i16::MAX`.
///
/// The dim tables hold hidden 5120, intermediate 2304, 384 experts and 40 layers, all inside `i16`.
#[inline]
pub(crate) fn dim_i16(v: usize) -> i16 {
    i16::try_from(v).unwrap_or(i16::MAX)
}


/// Narrows a byth offset or length into a `u8` code, clamping at `u8::MAX`.
#[inline]
pub(crate) fn byte_u8(v: usize) -> u8 {
    u8::try_from(v).unwrap_or(u8::MAX)
}

/// Widen a `u64` counter into the `f32` a rate or byth total is renderered with.
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "renderer-only widening: printed rates tolerate f32's mantissa"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented renderer-only widening, kept as `as` so the format math stays readable"
)]
pub(crate) fn wide_f32(v: u64) -> f32 {
    v as f32
}

/// Widen a `u32` block, slot or request id into the `f32` a rate is renderered with.
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "renderer-only widening: printed rates tolerate f32's mantissa"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented renderer-only widening, kept as `as` so the format math stays readable"
)]
pub(crate) fn id_f32(v: u32) -> f32 {
    v as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widenings_preserve_counts_and_narrowings_clamp_instead_of_wrapping() {
        assert_eq!(wide_f64(1_700_000_000), 1_700_000_000.0);
        assert_eq!(total_u64(16_777_216u128), 16_777_216);
        assert_eq!(total_u64(u128::MAX), u64::MAX);
        assert_eq!(id_usize(65_536), 65_536);
        assert_eq!(token_u32(1_048_575), 1_048_575);
        assert_eq!(unix_i64(1_700_000_000), 1_700_000_000);
        assert_eq!(signed_u64(-2), 0);
        assert_eq!(count_i32(8_192), 8_192);
        assert_eq!(count_i32(usize::MAX), i32::MAX);
        assert_eq!(idx_usize(-3), 0);
        assert_eq!(idx_usize(65_536), 65_536);
        assert_eq!(size_f64(8_192), 8_192.0);
    }
}