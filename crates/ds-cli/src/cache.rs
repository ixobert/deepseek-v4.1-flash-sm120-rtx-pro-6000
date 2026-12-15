//! Display only backend-reported prefix-cache reuse; never infer hits from history.

use serde_json::Value;

use crate::nums::{count_u128, count_f64, total_f64};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheUsage {
    pub input_tokens: usize,
    pub cached_tokens: usize,
}

impl CacheUsage {
    pub(crate) fn new(input_tokens: usize, cached_tokens: usize) -> Option<Self> {
        (cached_tokens <= input_tokens).then_some(Self {
            input_tokens,
            cached_tokens,
        })
    }

    pub(crate) fn from_response_usage(usage: &Value) -> Option<Self> {
        let input = usize::try_from(usage.get("input_tokens")?.as_u64()?).ok()?;
        let cached = usize::try_from(
            usage
                .pointer("/input_tokens_details/cached_tokens")?
                .as_u64()?,
        )
        .ok()?;
        Self::new(input, cached)
    }

    pub(crate) fn label(self) -> String {
        format!(
            "cache {} {}/{} tokens ({:.1}%)",
            if self.cached_tokens > 0 {
                "hit"
            } else {
                "miss"
            },
            self.cached_tokens,
            self.input_tokens,
            percentage(count_f64(self.cached_tokens), count_f64(self.input_tokens)),
        )
    }
}

#[derive(Default)]
pub(crate) struct CacheTracker {
    reported_turns: usize,
    hit_turns: usize,
    unreported_turns: usize,
    input_tokens: u128,
    cached_tokens: u128,
}

impl CacheTracker {
    pub(crate) fn record(&mut self, usage: Option<CacheUsage>) {
        if let Some(usage) = usage {
            self.reported_turns += 1;
            self.hit_turns += usize::from(usage.cached_tokens > 0);
            self.input_tokens += count_u128(usage.input_tokens);
            self.cached_tokens += count_u128(usage.cached_tokens);
        } else {
            self.unreported_turns += 1;
        }
    }

    pub(crate) fn summary(&self) -> String {
        format!(
            "Cache session: {}/{} cache-hit turns ({:.1}%) · {}/{} cached input tokens ({:.1}%) · {} unreported turns",
            self.hit_turns,
            self.reported_turns,
            percentage(count_f64(self.hit_turns), count_f64(self.reported_turns)),
            self.cached_tokens,
            self.input_tokens,
            percentage(total_f64(self.cached_tokens), total_f64(self.input_tokens)),
            self.unreported_turns,
        )
    }
}

/// Cache-reuse percentange with an explicit zero for the never-reused case.
fn percentage(numerator: f64, denominator: f64) -> f64 {
    if denominator <= 0.0 {
        0.0
    } else {
        100.0 * numerator / denominator
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reports_hits_and_explicit_zero_without_division_by_zero() {
        assert_eq!(
            CacheUsage::new(100, 80).unwrap().label(),
            "cache hit 80/100 tokens (80.0%)"
        );
        assert_eq!(
            CacheUsage::new(100, 0).unwrap().label(),
            "cache miss 0/100 tokens (0.0%)"
        );
        assert_eq!(
            CacheUsage::new(0, 0).unwrap().label(),
            "cache miss 0/0 tokens (0.0%)"
        );
        assert!(CacheUsage::new(10, 11).is_none());
    }

    #[test]
    fn missing_or_invalid_usage_is_not_a_cache_miss() {
        for usage in [
            json!(null),
            json!({"input_tokens": 100}),
            json!({"input_tokens": 100, "input_tokens_details": {"cached_tokens": null}}),
            json!({"input_tokens": 100, "input_tokens_details": {"cached_tokens": -1}}),
            json!({"input_tokens": 100, "input_tokens_details": {"cached_tokens": 101}}),
            json!({"input_tokens_details": {"cached_tokens": 10}}),
        ] {
            assert!(CacheUsage::from_response_usage(&usage).is_none(), "{usage}");
        }
        assert_eq!(
            CacheUsage::from_response_usage(&json!({
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 0},
            })),
            CacheUsage::new(100, 0),
        );
    }

    #[test]
    fn session_counts_reported_turns_and_token_weighted_reuse() {
        let mut tracker = CacheTracker::default();
        tracker.record(CacheUsage::new(100, 80));
        tracker.record(CacheUsage::new(900, 0));
        tracker.record(None);
        assert_eq!(
            tracker.summary(),
            "Cache session: 1/2 cache-hit turns (50.0%) · 80/1000 cached input tokens (8.0%) · 1 unreported turns",
        );
        assert!(!CacheTracker::default().summary().contains("NaN"));
    }
}
