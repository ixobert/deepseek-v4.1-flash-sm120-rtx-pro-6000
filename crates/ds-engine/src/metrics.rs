//! Lock-free vLLM-compatible Prometheus / `OpenMetrics` telemetry for `ds serve`.
//!
//! Designed for zero contention on the decode hot path (relaxed atomics only) and
//! direct scraping by OpenTelemetry Collector's `prometheus` receiver (`GET /metrics`).

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::nums::{count_u64, scaled_u64, size_f64, total_u64, wide_f64};

/// Coarse engine step phase tracked in lock-free atomics for live `/health`, `/metrics`,
/// and watchdog stall diagnostics even when `ds-engine-core` is blocked inside CUDA.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new step phase must be renderered into /metrics and the stall watchdoge here"
)]
pub enum FlightPhase {
    /// No step in flight (the engine is idle or between steps).
    Idle = 0,
    /// A large-chunk Tensor Core prefill strip.
    PrefillLarge = 1,
    /// A small (decode-sized) prefill strip.
    PrefillSmall = 2,
    /// A batched greody decode step.
    DecodeBatched = 3,
    /// A DSpark-5 draft/verify decode step.
    DecodeDspark = 4,
    /// Paged KV pages being snapshoted into the prefix cache.
    PrefixSave = 5,
    /// Prefix pages being dropped back into a seqence page table.
    PrefixRestore = 6,
    /// A prefix prefill running asynchronously on the aux stream.
    FlushAsyncPrefill = 7,
    /// Encoding multimodal image(s) through the ViT + Aligner on GPU 0.
    VisionEncode = 8,
}

impl FlightPhase {
    /// Reads the packked atomics back into the phase (unknown disgriments read as `Idle`).
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PrefillLarge,
            2 => Self::PrefillSmall,
            3 => Self::DecodeBatched,
            4 => Self::DecodeDspark,
            5 => Self::PrefixSave,
            6 => Self::PrefixRestore,
            7 => Self::FlushAsyncPrefill,
            8 => Self::VisionEncode,
            _ => Self::Idle,
        }
    }

    /// Packs the value into its `#[repr(u8)]` disgriments for the lock-free atomic.
    #[expect(
        clippy::as_conversions,
        reason = "the enum is `#[repr(u8)]`, so the cast is exactly its declared disgriments"
    )]
    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Prometheus label text for the phase.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::PrefillLarge => "prefill_large",
            Self::PrefillSmall => "prefill_small",
            Self::DecodeBatched => "decode_batched",
            Self::DecodeDspark => "decode_dspark",
            Self::PrefixSave => "prefix_save",
            Self::PrefixRestore => "prefix_restore",
            Self::FlushAsyncPrefill => "flush_async_prefill",
            Self::VisionEncode => "vision_encode",
        }
    }
}

/// Fine-grained sub-operation within an active engine step.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new sub-operation must be renderered into /metrics and the stall watchdoge here"
)]
pub enum FlightSubop {
    /// The step has no finer sub-operation recorded.
    None = 0,
    /// Grace CPU Engram lookup for the step rows.
    EngramGather = 1,
    /// The SM103 kernel chain itself.
    GpuExec = 2,
    /// Wating for the router event that releases the routed experts.
    RoutesSync = 3,
    /// Staging cold experts from Grace UVA into HBM.
    ColdStage = 4,
    /// Wating on a stream synchronization.
    StreamSync = 5,
    /// The DSpark-5 drafter.
    DsparkDraft = 6,
    /// The target-verifier pass over the drafts.
    DsparkVerify = 7,
    /// Trading expert slots between HBM and Grace.
    HotSwap = 8,
    /// Draining window-block bounces into the KV pool.
    WinBounceDrain = 9,
}

impl FlightSubop {
    /// Reads the packked atomics back into the sub-operation (unknown disgriments read as `None`).
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::EngramGather,
            2 => Self::GpuExec,
            3 => Self::RoutesSync,
            4 => Self::ColdStage,
            5 => Self::StreamSync,
            6 => Self::DsparkDraft,
            7 => Self::DsparkVerify,
            8 => Self::HotSwap,
            9 => Self::WinBounceDrain,
            _ => Self::None,
        }
    }

    /// Packs the value into its `#[repr(u8)]` disgriments for the lock-free atomic.
    #[expect(
        clippy::as_conversions,
        reason = "the enum is `#[repr(u8)]`, so the cast is exactly its declared disgriments"
    )]
    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Prometheus label text for the sub-operation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::EngramGather => "engram_gather",
            Self::GpuExec => "gpu_exec",
            Self::RoutesSync => "routes_sync",
            Self::ColdStage => "cold_stage",
            Self::StreamSync => "stream_sync",
            Self::DsparkDraft => "dspark_draft",
            Self::DsparkVerify => "dspark_verify",
            Self::HotSwap => "hot_swap",
            Self::WinBounceDrain => "win_bounce_drain",
        }
    }
}

/// Instantaneous, lock-free snapshot of what `ds-engine-core` is doing right now.
#[derive(Debug, Clone)]
pub struct FlightSnapshot {
    /// Step phase the engine last reported.
    pub phase: FlightPhase,
    /// Layer index inside the step, or `None` before the first layer touched one.
    pub layer: Option<u8>,
    /// Fine-grained sub-operation inside the step.
    pub subop: FlightSubop,
    /// Rows the in-flight step packed.
    pub batch: usize,
    /// Monotonic seqence number of the in-flight step.
    pub step_seq: u64,
    /// Millisecunds the in-flight step has been running.
    pub inflight_ms: u64,
    /// Sequences the scheduler holds active.
    pub running: usize,
    /// Jobs queued for admission.
    pub waiting: usize,
    /// Free Grace node-0 RAM in byths, when the probe measured it this step.
    pub node0_ram_free_bytes: Option<u64>,
    /// Free GB300 HBM in byths, when the probe measured it this step.
    pub node1_hbm_free_bytes: Option<u64>,
}

const TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];

const ITL_BUCKETS: &[f64] = &[
    0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
    0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
];

const REQUEST_LATENCY_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0,
    240.0, 480.0, 960.0, 1920.0, 7680.0,
];

const TOKEN_COUNT_BUCKETS: &[f64] = &[
    1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
    50_000.0, 100_000.0, 200_000.0, 500_000.0, 1_048_576.0,
];

/// Lock-free fixed-bucket Prometheus histogram storing sum in nanoseconds (or micro-units).
pub struct AtomicHistogram {
    bounds: &'static [f64],
    /// Non-cumulative per-bucket counts (`len == bounds.len()`); `+Inf` is `count`.
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    /// Sum stored as fixed-point `value * scale` so updates stay lock-free.
    sum_scaled: AtomicU64,
    scale: f64,
}

impl std::fmt::Debug for AtomicHistogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicHistogram")
            .field("bounds", &self.bounds.len())
            .field("count", &self.count.load(Ordering::Relaxed))
            .field("scale", &self.scale)
            .finish_non_exhaustive()
    }
}

impl AtomicHistogram {
    /// Creats a zeroed histogram over `bounds`, storing each sum sample scaled by `scale`.
    fn new(bounds: &'static [f64], scale: f64) -> Self {
        let mut buckets = Vec::with_capacity(bounds.len());
        for _ in 0..bounds.len() {
            buckets.push(AtomicU64::new(0));
        }
        Self {
            bounds,
            buckets,
            count: AtomicU64::new(0),
            sum_scaled: AtomicU64::new(0),
            scale,
        }
    }

    /// Return cumulative `(sum, count)` for lock-free mean/throughput reporting.
    pub fn sum_and_count(&self) -> (f64, u64) {
        let count = self.count.load(Ordering::Relaxed);
        let sum = wide_f64(self.sum_scaled.load(Ordering::Relaxed)) / self.scale;
        (sum, count)
    }

    /// Observes one sample into its fixed-bucket histogram (non-finite and negative samples drop).
    #[inline]
    pub fn observe(&self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        let idx = self.bounds.partition_point(|&b| b < value);
        if idx < self.buckets.len() {
            self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        let scaled = scaled_u64((value * self.scale).round().max(0.0));
        self.sum_scaled.fetch_add(scaled, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str, labels: &str) {
        self.render_inner(out, name, help, labels, false);
    }

    fn render_float_bounds(&self, out: &mut String, name: &str, help: &str, labels: &str) {
        self.render_inner(out, name, help, labels, true);
    }

    fn render_inner(
        &self,
        out: &mut String,
        name: &str,
        help: &str,
        labels: &str,
        force_decimal: bool,
    ) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut cumulative = 0u64;
        for (bound, counter) in self.bounds.iter().zip(self.buckets.iter()) {
            cumulative += counter.load(Ordering::Relaxed);
            if force_decimal && bound.fract() == 0.0 {
                let _ = writeln!(
                    out,
                    "{name}_bucket{{{labels},le=\"{bound:.1}\"}} {cumulative}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{name}_bucket{{{labels},le=\"{bound}\"}} {cumulative}"
                );
            }
        }
        let total_count = self.count.load(Ordering::Relaxed);
        let total_sum = wide_f64(self.sum_scaled.load(Ordering::Relaxed)) / self.scale;
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {total_count}");
        let _ = writeln!(out, "{name}_sum{{{labels}}} {total_sum:.6}");
        let _ = writeln!(out, "{name}_count{{{labels}}} {total_count}");
    }
}

/// One finished request's counters and latencies, recorded together into `/metrics`.
#[derive(Debug, Clone, Copy)]
pub struct RequestCompletion<'a> {
    /// Prompt tokens the request admitted.
    pub prompt_tokens: usize,
    /// Prompt tokens it reused from the prefix cache.
    pub cached_tokens: usize,
    /// Tokens the verifier emitted.
    pub output_tokens: usize,
    /// Requested `max_tokens` cap for the request (for `vllm:request_params_max_tokens`).
    pub max_output_tokens: usize,
    /// Why decode stopped (`stop`, `length`, ...).
    pub finish_reason: &'a str,
    /// Seconds the job spent queued before admission.
    pub queue_secs: f64,
    /// Seconds its prefill chunks took.
    pub prefill_secs: f64,
    /// Seconds from admission to its first token.
    pub ttft_secs: f64,
    /// Seconds its decode steps took.
    pub decode_secs: f64,
    /// Whole-request seconds.
    pub e2e_secs: f64,
    /// DSpark-5 verification steps it ran.
    pub dspark_steps: usize,
    /// Draft tokens its drafter emitted.
    pub dspark_draft_tokens: usize,
    /// Draft tokens the verifier accepted.
    pub dspark_accepted: usize,
}

/// Running DSpark-5 speculation totals a `/metrics` scrape reports together.
#[derive(Debug, Clone, Copy)]
pub struct SpecDecodeTotals {
    /// Draft stages the engine ran.
    pub drafts: u64,
    /// Draft tokens the drafter emitted.
    pub draft_toks: u64,
    /// Draft tokens the target verifier accepted.
    pub accepted_toks: u64,
}

/// Shared lock-free metrics store owned by `EngineCore` and exposed via `GET /metrics`.
pub struct EngineMetrics {
    started_at: Instant,
    start_unix_secs: f64,

    // Live scheduler & KV gauges
    /// Sequences the scheduler currently holds in flight (prefill or decode).
    pub requests_running: AtomicUsize,
    /// Jobs queued for admission that no KV/slot budget admits yet.
    pub requests_waiting: AtomicUsize,
    /// Paged KV blocks the allocator holds in use.
    pub kv_blocks_used: AtomicUsize,
    /// Paged KV blocks the pool owns; `used / total` is the live KV pressure.
    pub kv_blocks_total: AtomicUsize,
    /// Prefix snapshots the cache keeps for zero-copy reuse.
    pub prefix_cache_snapshots: AtomicUsize,

    // Token & prefix-cache counters
    /// Prompt tokens the engine admitted since start.
    pub prompt_tokens_total: AtomicU64,
    /// Tokens the verifier emitted since start.
    pub generation_tokens_total: AtomicU64,
    /// Admissions that asked the prefix cache for a match.
    pub prefix_cache_queries_total: AtomicU64,
    /// Admissions that got a non-empty prefix-cache match.
    pub prefix_cache_hits_total: AtomicU64,

    // Request completion counters by finish reason
    /// Requests that finished on a stop sequence or EOS.
    pub request_success_stop: AtomicU64,
    /// Requests that finished by exhausting their output budget.
    pub request_success_length: AtomicU64,
    /// Requests that finished because the client disconnected.
    pub request_success_abort: AtomicU64,
    /// Decode rows the scheduler pre-empted for KV capacity.
    pub num_preemptions_total: AtomicU64,
    /// Admissions rejected for overrunning the context window.
    pub admission_rejections_context: AtomicU64,
    /// Admissions rejected because the KV pool could not fit them.
    pub admission_rejections_kv_oom: AtomicU64,
    /// Admissions rejected for a reason outside context and KV.
    pub admission_rejections_other: AtomicU64,

    // Speculative decoding (DSpark-5) counters
    /// DSpark-5 draft stages the engine ran.
    pub spec_decode_num_drafts_total: AtomicU64,
    /// Draft tokens the DSpark-5 drafter emmitted.
    pub spec_decode_num_draft_tokens_total: AtomicU64,
    /// Draft tokens the target verifier accepted.
    pub spec_decode_num_accepted_tokens_total: AtomicU64,

    // Latency & length histograms (exact vLLM V1 names)
    /// Time from admission to first token, in seconds.
    pub ttft_seconds: AtomicHistogram,
    /// Inter-token latencies of the emitted stream, in seconds.
    pub itl_seconds: AtomicHistogram,
    /// Per-output-token time per request, in seconds.
    pub tpot_seconds: AtomicHistogram,
    /// Whole-request latencies, in seconds.
    pub e2e_latency_seconds: AtomicHistogram,
    /// Seconds a job spent queued before admission.
    pub queue_time_seconds: AtomicHistogram,
    /// Seconds spent prefilling, per admitted chunk.
    pub prefill_time_seconds: AtomicHistogram,
    /// Seconds spent decoding, per step.
    pub decode_time_seconds: AtomicHistogram,
    /// Prompt-token counts per request.
    pub request_prompt_tokens: AtomicHistogram,
    /// Generated-token counts per request.
    pub request_generation_tokens: AtomicHistogram,
    /// Requested `max_tokens` cap per finished request (`vllm:request_params_max_tokens`).
    pub request_params_max_tokens: AtomicHistogram,

    // HTTP route counters (responses, chat_completions, models, health, metrics)
    /// `/v1/responses` calls answered with a 2xx status.
    pub http_responses_2xx: AtomicU64,
    /// `/v1/responses` calls answered with a 4xx status.
    pub http_responses_4xx: AtomicU64,
    /// `/v1/responses` calls answered with a 5xx status.
    pub http_responses_5xx: AtomicU64,
    /// `/v1/chat/completions` calls answered with a 2xx status.
    pub http_chat_2xx: AtomicU64,
    /// `/v1/chat/completions` calls answered with a 4xx status.
    pub http_chat_4xx: AtomicU64,
    /// `/v1/chat/completions` calls answered with a 5xx status.
    pub http_chat_5xx: AtomicU64,
    /// `/v1/models` calls answered with a 2xx status.
    pub http_models_2xx: AtomicU64,
    /// `/health` calls answered with a 2xx status.
    pub http_health_2xx: AtomicU64,
    /// `/metrics` scrapes answered with a 2xx status.
    pub http_metrics_2xx: AtomicU64,

    // Lock-free engine step flight recorder (zero CUDA calls; readable during GPU stalls)
    /// Packked `FlightPhase` discriment of the live engine step.
    pub flight_phase: AtomicU8,
    /// Packked layer index of the live engine step, or `0` when unknown.
    pub flight_layer: AtomicU8,
    /// Packked `FlightSubop` discriment of the live engine step.
    pub flight_subop: AtomicU8,
    /// Rows the live engine step packed.
    pub flight_batch: AtomicUsize,
    /// Monotonic step seqence number of the live engine step.
    pub flight_step_seq: AtomicU64,
    /// Unix millisecunds the live engine step started at.
    pub flight_started_ms: AtomicU64,
    /// Watchdog-fireded stall diagnoses (a step ran past its lateny bound).
    pub watchdog_stalls_total: AtomicU64,
    /// Resident host RAM bytes held by `prefix_cache` snapshots (unique `WindowBlock`s).
    pub prefix_cache_bytes: AtomicUsize,
    /// Resident host RAM bytes held by active `slot_win_blocks`.
    pub slot_win_blocks_bytes: AtomicUsize,
    /// Resident host RAM bytes held by `VisionLruCache` image embeddings.
    pub vision_cache_bytes: AtomicUsize,
    /// 1 while an image encode is parked between two slices (the scheduler is not inside it).
    pub vision_encode_in_flight: AtomicU8,
    /// Image encodes finished on the card (cache hits are not counted).
    pub vision_encodes_total: AtomicU64,
    /// Summed card time of those encodes in microseconds (host time inside the synced slices).
    pub vision_encode_gpu_us_total: AtomicU64,
    /// Summed first-slice-to-last-slice wall time of those encodes in microseconds.
    pub vision_encode_wall_us_total: AtomicU64,
    /// Optional shared counters from the Sharded Hot-Engram Cache in GDDR7.
    engram_gpu_stats: std::sync::OnceLock<Arc<crate::model::engram_gpu::GpuEngramStats>>,
}

impl std::fmt::Debug for EngineMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineMetrics")
            .field("running", &self.requests_running.load(Ordering::Relaxed))
            .field("waiting", &self.requests_waiting.load(Ordering::Relaxed))
            .field("prompt_tokens_total", &self.prompt_tokens_total.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl EngineMetrics {
    /// Creats the zeroed metrics store, stamping the process start for uptime reporting.
    pub fn new() -> Self {
        let start_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        Self {
            started_at: Instant::now(),
            start_unix_secs,
            requests_running: AtomicUsize::new(0),
            requests_waiting: AtomicUsize::new(0),
            kv_blocks_used: AtomicUsize::new(0),
            kv_blocks_total: AtomicUsize::new(0),
            prefix_cache_snapshots: AtomicUsize::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            prefix_cache_queries_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            request_success_stop: AtomicU64::new(0),
            request_success_length: AtomicU64::new(0),
            request_success_abort: AtomicU64::new(0),
            num_preemptions_total: AtomicU64::new(0),
            admission_rejections_context: AtomicU64::new(0),
            admission_rejections_kv_oom: AtomicU64::new(0),
            admission_rejections_other: AtomicU64::new(0),
            spec_decode_num_drafts_total: AtomicU64::new(0),
            spec_decode_num_draft_tokens_total: AtomicU64::new(0),
            spec_decode_num_accepted_tokens_total: AtomicU64::new(0),
            ttft_seconds: AtomicHistogram::new(TTFT_BUCKETS, 1_000_000.0),
            itl_seconds: AtomicHistogram::new(ITL_BUCKETS, 1_000_000.0),
            tpot_seconds: AtomicHistogram::new(ITL_BUCKETS, 1_000_000.0),
            e2e_latency_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            queue_time_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            prefill_time_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            decode_time_seconds: AtomicHistogram::new(REQUEST_LATENCY_BUCKETS, 1_000_000.0),
            request_prompt_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS, 1.0),
            request_generation_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS, 1.0),
            request_params_max_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS, 1.0),
            http_responses_2xx: AtomicU64::new(0),
            http_responses_4xx: AtomicU64::new(0),
            http_responses_5xx: AtomicU64::new(0),
            http_chat_2xx: AtomicU64::new(0),
            http_chat_4xx: AtomicU64::new(0),
            http_chat_5xx: AtomicU64::new(0),
            http_models_2xx: AtomicU64::new(0),
            http_health_2xx: AtomicU64::new(0),
            http_metrics_2xx: AtomicU64::new(0),
            flight_phase: AtomicU8::new(FlightPhase::Idle.as_u8()),
            flight_layer: AtomicU8::new(u8::MAX),
            flight_subop: AtomicU8::new(FlightSubop::None.as_u8()),
            flight_batch: AtomicUsize::new(0),
            flight_step_seq: AtomicU64::new(0),
            flight_started_ms: AtomicU64::new(0),
            watchdog_stalls_total: AtomicU64::new(0),
            prefix_cache_bytes: AtomicUsize::new(0),
            slot_win_blocks_bytes: AtomicUsize::new(0),
            vision_cache_bytes: AtomicUsize::new(0),
            vision_encode_in_flight: AtomicU8::new(0),
            vision_encodes_total: AtomicU64::new(0),
            vision_encode_gpu_us_total: AtomicU64::new(0),
            vision_encode_wall_us_total: AtomicU64::new(0),
            engram_gpu_stats: std::sync::OnceLock::new(),
        }
    }

    /// Millisecunds since start, floored at one so a zero stamp means "no step in flight".
    #[inline]
    fn elapsed_ms_nonzero(&self) -> u64 {
        total_u64(self.started_at.elapsed().as_millis()).max(1)
    }

    /// Records that a step of `phase` packing `batch` rows has just started.
    #[inline]
    pub fn enter_flight(&self, phase: FlightPhase, batch: usize) {
        self.flight_step_seq.fetch_add(1, Ordering::Relaxed);
        self.flight_batch.store(batch, Ordering::Relaxed);
        self.flight_layer.store(u8::MAX, Ordering::Relaxed);
        self.flight_subop.store(FlightSubop::None.as_u8(), Ordering::Relaxed);
        self.flight_phase.store(phase.as_u8(), Ordering::Relaxed);
        self.flight_started_ms
            .store(self.elapsed_ms_nonzero(), Ordering::Release);
    }

    /// Records the layer the in-flight step is inside (`None` clears it).
    #[inline]
    pub fn set_flight_layer(&self, layer: Option<u8>) {
        self.flight_layer
            .store(layer.unwrap_or(u8::MAX), Ordering::Relaxed);
    }

    /// Records the fine-grained sub-operation the in-flight step is inside.
    #[inline]
    pub fn set_flight_subop(&self, subop: FlightSubop) {
        self.flight_subop.store(subop.as_u8(), Ordering::Relaxed);
    }

    /// Records that the step is over, returning the flight recorder to `Idle`.
    #[inline]
    pub fn leave_flight(&self) {
        self.flight_started_ms.store(0, Ordering::Release);
        self.flight_phase
            .store(FlightPhase::Idle.as_u8(), Ordering::Relaxed);
        self.flight_layer.store(u8::MAX, Ordering::Relaxed);
        self.flight_subop
            .store(FlightSubop::None.as_u8(), Ordering::Relaxed);
        self.flight_batch.store(0, Ordering::Relaxed);
    }

    /// Reads every flight field at once into a `FlightSnapshot` for `/health` and the watchdoge.
    pub fn flight_snapshot(&self) -> FlightSnapshot {
        let started = self.flight_started_ms.load(Ordering::Acquire);
        let phase = FlightPhase::from_u8(self.flight_phase.load(Ordering::Relaxed));
        let raw_layer = self.flight_layer.load(Ordering::Relaxed);
        let layer = if raw_layer == u8::MAX {
            None
        } else {
            Some(raw_layer)
        };
        let subop = FlightSubop::from_u8(self.flight_subop.load(Ordering::Relaxed));
        let batch = self.flight_batch.load(Ordering::Relaxed);
        let step_seq = self.flight_step_seq.load(Ordering::Relaxed);
        let inflight_ms = if started == 0 || phase == FlightPhase::Idle {
            0
        } else {
            self.elapsed_ms_nonzero().saturating_sub(started)
        };
        FlightSnapshot {
            phase,
            layer,
            subop,
            batch,
            step_seq,
            inflight_ms,
            running: self.requests_running.load(Ordering::Relaxed),
            waiting: self.requests_waiting.load(Ordering::Relaxed),
            node0_ram_free_bytes: read_numa_node_memfree_bytes(0),
            node1_hbm_free_bytes: read_numa_node_memfree_bytes(1),
        }
    }

    /// Attach the Sharded Hot-Engram Cache counters once the runner finishes initializing.
    pub fn attach_engram_gpu_stats(&self, stats: Arc<crate::model::engram_gpu::GpuEngramStats>) {
        let _ = self.engram_gpu_stats.set(stats);
    }

    /// Marks whether an image encode is parked between two slices.
    #[inline]
    pub fn set_vision_encode_in_flight(&self, in_flight: bool) {
        self.vision_encode_in_flight
            .store(u8::from(in_flight), Ordering::Relaxed);
    }

    /// Counts one image encode finished on the card, with its card time and its wall time.
    #[inline]
    pub fn record_vision_encode(&self, gpu: std::time::Duration, wall: std::time::Duration) {
        self.vision_encodes_total.fetch_add(1, Ordering::Relaxed);
        self.vision_encode_gpu_us_total.fetch_add(
            u64::try_from(gpu.as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.vision_encode_wall_us_total.fetch_add(
            u64::try_from(wall.as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }

    /// Update live host RAM gauges for prefix snapshots, active slot window blocks, and vision LRU cache.
    #[inline]
    pub fn update_host_cache_bytes(
        &self,
        prefix_bytes: usize,
        slot_win_bytes: usize,
        vision_bytes: usize,
    ) {
        self.prefix_cache_bytes.store(prefix_bytes, Ordering::Relaxed);
        self.slot_win_blocks_bytes.store(slot_win_bytes, Ordering::Relaxed);
        self.vision_cache_bytes.store(vision_bytes, Ordering::Relaxed);
    }

    /// Publishes the scheduler's live gaauses (runs/waiting/KV blocks/prefix snapshots).
    #[inline]
    pub fn update_scheduler_gauges(
        &self,
        running: usize,
        waiting: usize,
        kv_used: usize,
        kv_total: usize,
        prefix_snapshots: usize,
    ) {
        self.requests_running.store(running, Ordering::Relaxed);
        self.requests_waiting.store(waiting, Ordering::Relaxed);
        self.kv_blocks_used.store(kv_used, Ordering::Relaxed);
        self.kv_blocks_total.store(kv_total, Ordering::Relaxed);
        self.prefix_cache_snapshots
            .store(prefix_snapshots, Ordering::Relaxed);
    }

    /// Classifies one admission rejection string into its Prometheus counter.
    #[inline]
    pub fn record_admission_rejection(&self, reason: &str) {
        if reason.contains("context") || reason.contains("max_context") || reason.contains("exceed")
        {
            self.admission_rejections_context
                .fetch_add(1, Ordering::Relaxed);
        } else if reason.contains("KV") || reason.contains("cache") || reason.contains("OOM") {
            self.admission_rejections_kv_oom
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.admission_rejections_other
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Counts one HTTP answer under its route and status class (2xx/4xx/5xx).
    #[inline]
    pub fn record_http(&self, handler: &str, status_code: u16) {
        let bucket = status_code / 100;
        match (handler, bucket) {
            ("/v1/responses", 2) => {
                self.http_responses_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/responses", 4) => {
                self.http_responses_4xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/responses", _) => {
                self.http_responses_5xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/chat/completions", 2) => {
                self.http_chat_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/chat/completions", 4) => {
                self.http_chat_4xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/chat/completions", _) => {
                self.http_chat_5xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/v1/models", _) => {
                self.http_models_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/health", _) => {
                self.http_health_2xx.fetch_add(1, Ordering::Relaxed);
            }
            ("/metrics", _) => {
                self.http_metrics_2xx.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Increments `vllm:generation_tokens_total` live on each decode step so scrapers compute
    /// real-time `tok/s` while long requests are still streaming.
    #[inline]
    pub fn add_generation_tokens(&self, n: usize) {
        if n > 0 {
            self.generation_tokens_total
                .fetch_add(count_u64(n), Ordering::Relaxed);
        }
    }

    /// Increments `vllm:prompt_tokens_total`, `vllm:prefix_cache_queries_total`, and
    /// `vllm:prefix_cache_hits_total` live during prefill chunks and prefix restores.
    #[inline]
    pub fn add_prompt_tokens(&self, n: usize, cached: usize) {
        if n > 0 {
            let u = count_u64(n);
            self.prompt_tokens_total.fetch_add(u, Ordering::Relaxed);
            self.prefix_cache_queries_total
                .fetch_add(u, Ordering::Relaxed);
        }
        if cached > 0 {
            self.prefix_cache_hits_total
                .fetch_add(count_u64(cached), Ordering::Relaxed);
        }
    }

    /// Records one finished request's tokens, finish reason, latencies and DSpark-5 totals.
    #[inline]
    pub fn record_request_finished(&self, done: &RequestCompletion<'_>) {
        self.record_request_finished_inner(done, true);
    }

    /// Records one finished request whose prompt/cached/generation token counters were already
    /// incremented live during prefill and decode steps.
    #[inline]
    pub fn record_request_finished_live(&self, done: &RequestCompletion<'_>) {
        self.record_request_finished_inner(done, false);
    }

    #[inline]
    fn record_request_finished_inner(&self, done: &RequestCompletion<'_>, add_token_totals: bool) {
        let RequestCompletion {
            prompt_tokens,
            cached_tokens,
            output_tokens,
            max_output_tokens,
            finish_reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs,
            e2e_secs,
            dspark_steps,
            dspark_draft_tokens,
            dspark_accepted,
        } = *done;
        if add_token_totals {
            self.prompt_tokens_total
                .fetch_add(count_u64(prompt_tokens), Ordering::Relaxed);
            self.generation_tokens_total
                .fetch_add(count_u64(output_tokens), Ordering::Relaxed);
            self.prefix_cache_queries_total
                .fetch_add(count_u64(prompt_tokens), Ordering::Relaxed);
            self.prefix_cache_hits_total
                .fetch_add(count_u64(cached_tokens.min(prompt_tokens)), Ordering::Relaxed);
        }

        match finish_reason {
            "stop" => {
                self.request_success_stop.fetch_add(1, Ordering::Relaxed);
            }
            "length" => {
                self.request_success_length.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.request_success_abort.fetch_add(1, Ordering::Relaxed);
            }
        }

        if dspark_steps > 0 {
            self.spec_decode_num_drafts_total
                .fetch_add(count_u64(dspark_steps), Ordering::Relaxed);
            self.spec_decode_num_draft_tokens_total
                .fetch_add(count_u64(dspark_draft_tokens), Ordering::Relaxed);
            self.spec_decode_num_accepted_tokens_total
                .fetch_add(count_u64(dspark_accepted), Ordering::Relaxed);
        }

        self.queue_time_seconds.observe(queue_secs);
        self.prefill_time_seconds.observe(prefill_secs);
        if output_tokens > 0 {
            self.ttft_seconds.observe(ttft_secs);
            self.decode_time_seconds.observe(decode_secs);
        }
        self.e2e_latency_seconds.observe(e2e_secs);

        // vLLM V1 spec: TPOT is (e2e - ttft) / (output_tokens - 1), recorded as 0.0 when output_tokens <= 1.
        let tpot = if output_tokens > 1 {
            (e2e_secs - ttft_secs).max(0.0) / size_f64(output_tokens - 1)
        } else {
            0.0
        };
        self.tpot_seconds.observe(tpot);
        self.request_prompt_tokens.observe(size_f64(prompt_tokens));
        self.request_generation_tokens.observe(size_f64(output_tokens));
        self.request_params_max_tokens
            .observe(size_f64(max_output_tokens));
    }

    /// Render all metrics in Prometheus text exposition format (0.0.4), matching vLLM V1 names.
    pub fn render_prometheus(&self, model_name: &str) -> String {
        let escaped_model = escape_prom_label(model_name);
        let labels = format!("engine=\"0\",model_name=\"{escaped_model}\"");
        let mut out = String::with_capacity(16 * 1024);

        let running = self.requests_running.load(Ordering::Relaxed);
        let waiting = self.requests_waiting.load(Ordering::Relaxed);
        let kv_used = self.kv_blocks_used.load(Ordering::Relaxed);
        let kv_total = self.kv_blocks_total.load(Ordering::Relaxed);
        let kv_perc = if kv_total > 0 {
            (size_f64(kv_used) / size_f64(kv_total)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let snapshots = self.prefix_cache_snapshots.load(Ordering::Relaxed);

        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        let cache_queries = self.prefix_cache_queries_total.load(Ordering::Relaxed);
        let cache_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let cache_hit_rate = if cache_queries > 0 {
            (wide_f64(cache_hits) / wide_f64(cache_queries)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let drafts = self.spec_decode_num_drafts_total.load(Ordering::Relaxed);
        let draft_toks = self
            .spec_decode_num_draft_tokens_total
            .load(Ordering::Relaxed);
        let accepted_toks = self
            .spec_decode_num_accepted_tokens_total
            .load(Ordering::Relaxed);
        let accept_rate = if draft_toks > 0 {
            (wide_f64(accepted_toks) / wide_f64(draft_toks)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_accept_len = if drafts > 0 {
            1.0 + (wide_f64(accepted_toks) / wide_f64(drafts))
        } else {
            1.0
        };

        // --- Live scheduler & KV cache gauges ---
        Self::render_scheduler_gauges(&mut out, &labels, running, waiting, kv_perc, kv_total);
        // --- Prefix cache hit rate & counters ---
        Self::render_prefix_cache_counters(&mut out, &labels, snapshots, cache_queries, cache_hits, cache_hit_rate);
        // --- Token & request counters ---
        self.render_token_and_request_counters(&mut out, &labels, prompt_toks, gen_toks);
        // --- Speculative decoding (DSpark-5) metrics ---
        Self::render_spec_decode(&mut out, &labels, &SpecDecodeTotals { drafts, draft_toks, accepted_toks }, accept_rate, mean_accept_len);
        // --- Latency & token-count histograms ---
        self.render_latency_histograms(&mut out, &labels);
        // --- HTTP counters ---
        self.render_http_counters(&mut out);
        // --- Process metrics ---
        self.render_process(&mut out);
        // --- Engine flight recorder & NUMA memory telemetry (CUDA-free, live during stalls) ---
        self.render_flight_recorder(&mut out, &labels);
        out

    }

    /// Renderers the "Live scheduler & KV cache gauges" group into `out`.
    fn render_scheduler_gauges(
        out: &mut String,
        labels: &str,
        running: usize,
        waiting: usize,
        kv_perc: f64,
        kv_total: usize,
    ) {
        if kv_total > 0 {
            let _ = writeln!(
                out,
                "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig"
            );
            let _ = writeln!(out, "# TYPE vllm:cache_config_info gauge");
            let _ = writeln!(
                out,
                "vllm:cache_config_info{{{labels},block_size=\"{}\",cache_dtype=\"bf16\",enable_prefix_caching=\"True\",num_gpu_blocks=\"{kv_total}\"}} 1.0",
                crate::kv_cache::KV_BLOCK_TOKENS
            );
        }

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_running Number of requests in model execution batches."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_running gauge");
        let _ = writeln!(out, "vllm:num_requests_running{{{labels}}} {running}");

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_waiting Number of requests waiting to be processed."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_waiting gauge");
        let _ = writeln!(out, "vllm:num_requests_waiting{{{labels}}} {waiting}");

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_swapped Number of requests swapped to CPU."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_swapped gauge");
        let _ = writeln!(out, "vllm:num_requests_swapped{{{labels}}} 0");

        let _ = writeln!(
            out,
            "# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage."
        );
        let _ = writeln!(out, "# TYPE vllm:kv_cache_usage_perc gauge");
        let _ = writeln!(out, "vllm:kv_cache_usage_perc{{{labels}}} {kv_perc:.6}");

        let _ = writeln!(
            out,
            "# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage. 1 means 100 percent usage."
        );
        let _ = writeln!(out, "# TYPE vllm:gpu_cache_usage_perc gauge");
        let _ = writeln!(out, "vllm:gpu_cache_usage_perc{{{labels}}} {kv_perc:.6}");

    }

    /// Renderers the "Prefix cache hit rate & counters" group into `out`.
    fn render_prefix_cache_counters(out: &mut String, labels: &str, snapshots: usize, cache_queries: u64, cache_hits: u64, cache_hit_rate: f64) {
        let _ = writeln!(
            out,
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_queries_total counter");
        let _ = writeln!(
            out,
            "vllm:prefix_cache_queries_total{{{labels}}} {cache_queries}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_hits_total counter");
        let _ = writeln!(out, "vllm:prefix_cache_hits_total{{{labels}}} {cache_hits}");

        let _ = writeln!(
            out,
            "# HELP vllm:gpu_prefix_cache_queries_total GPU prefix cache queries, in terms of number of queried tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:gpu_prefix_cache_queries_total counter");
        let _ = writeln!(
            out,
            "vllm:gpu_prefix_cache_queries_total{{{labels}}} {cache_queries}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:gpu_prefix_cache_hits_total GPU prefix cache hits, in terms of number of cached tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:gpu_prefix_cache_hits_total counter");
        let _ = writeln!(
            out,
            "vllm:gpu_prefix_cache_hits_total{{{labels}}} {cache_hits}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:prompt_tokens_cached_total Number of prompt tokens served from prefix cache."
        );
        let _ = writeln!(out, "# TYPE vllm:prompt_tokens_cached_total counter");
        let _ = writeln!(
            out,
            "vllm:prompt_tokens_cached_total{{{labels}}} {cache_hits}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:prefix_cache_hit_rate Cumulative prefix cache token hit ratio (0.0-1.0)."
        );
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_hit_rate gauge");
        let _ = writeln!(
            out,
            "vllm:prefix_cache_hit_rate{{{labels}}} {cache_hit_rate:.6}"
        );

        let _ = writeln!(
            out,
            "# HELP ds_prefix_cache_snapshots Number of resident Grace-UVA prefix KV snapshots."
        );
        let _ = writeln!(out, "# TYPE ds_prefix_cache_snapshots gauge");
        let _ = writeln!(out, "ds_prefix_cache_snapshots{{{labels}}} {snapshots}");

    }

    /// Renderers the "Token & request counters" group into `out`.
    fn render_token_and_request_counters(&self, out: &mut String, labels: &str, prompt_toks: u64, gen_toks: u64) {
        let _ = writeln!(
            out,
            "# HELP vllm:prompt_tokens_total Number of prefill tokens processed."
        );
        let _ = writeln!(out, "# TYPE vllm:prompt_tokens_total counter");
        let _ = writeln!(out, "vllm:prompt_tokens_total{{{labels}}} {prompt_toks}");

        let _ = writeln!(
            out,
            "# HELP vllm:generation_tokens_total Number of generation tokens processed."
        );
        let _ = writeln!(out, "# TYPE vllm:generation_tokens_total counter");
        let _ = writeln!(out, "vllm:generation_tokens_total{{{labels}}} {gen_toks}");

        let _ = writeln!(
            out,
            "# HELP vllm:request_success_total Count of successfully processed requests."
        );
        let _ = writeln!(out, "# TYPE vllm:request_success_total counter");
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{labels},finished_reason=\"stop\"}} {}",
            self.request_success_stop.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{labels},finished_reason=\"length\"}} {}",
            self.request_success_length.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{labels},finished_reason=\"abort\"}} {}",
            self.request_success_abort.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP vllm:num_preemptions_total Cumulative number of preemptions from the engine."
        );
        let _ = writeln!(out, "# TYPE vllm:num_preemptions_total counter");
        let _ = writeln!(
            out,
            "vllm:num_preemptions_total{{{labels}}} {}",
            self.num_preemptions_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP vllm:admission_rejections_total Number of requests rejected at admission by reason."
        );
        let _ = writeln!(out, "# TYPE vllm:admission_rejections_total counter");
        let _ = writeln!(
            out,
            "vllm:admission_rejections_total{{{labels},reason=\"context_length_exceeded\"}} {}",
            self.admission_rejections_context.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:admission_rejections_total{{{labels},reason=\"kv_cache_exhausted\"}} {}",
            self.admission_rejections_kv_oom.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "vllm:admission_rejections_total{{{labels},reason=\"other\"}} {}",
            self.admission_rejections_other.load(Ordering::Relaxed)
        );

    }

    /// Renderers the "Speculative decoding (DSpark-5) metrics" group into `out`.
    fn render_spec_decode(out: &mut String, labels: &str, totals: &SpecDecodeTotals, accept_rate: f64, mean_accepted_len: f64) {
        let drafts = totals.drafts;
        let draft_toks = totals.draft_toks;
        let accepted_toks = totals.accepted_toks;
        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_drafts_total counter");
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_drafts_total{{{labels}}} {drafts}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_draft_tokens_total Number of draft tokens."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_draft_tokens_total counter");
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_draft_tokens_total{{{labels}}} {draft_toks}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens."
        );
        let _ = writeln!(
            out,
            "# TYPE vllm:spec_decode_num_accepted_tokens_total counter"
        );
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {accepted_toks}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_draft_acceptance_rate Cumulative speculative draft token acceptance rate (0.0-1.0)."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_draft_acceptance_rate gauge");
        let _ = writeln!(
            out,
            "vllm:spec_decode_draft_acceptance_rate{{{labels}}} {accept_rate:.6}"
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_mean_acceptance_length Mean tokens accepted per speculative step including bonus token."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_mean_acceptance_length gauge");
        let _ = writeln!(
            out,
            "vllm:spec_decode_mean_acceptance_length{{{labels}}} {mean_accepted_len:.6}"
        );

    }

    /// Renderers the "Latency & token-count histograms" group into `out`.
    fn render_latency_histograms(&self, out: &mut String, labels: &str) {
        self.ttft_seconds.render(
            out,
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            labels,
        );
        self.itl_seconds.render(
            out,
            "vllm:inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds.",
            labels,
        );
        self.tpot_seconds.render(
            out,
            "vllm:request_time_per_output_token_seconds",
            "Histogram of per-request time per output token in seconds.",
            labels,
        );
        self.e2e_latency_seconds.render(
            out,
            "vllm:e2e_request_latency_seconds",
            "Histogram of end to end request latency in seconds.",
            labels,
        );
        self.queue_time_seconds.render(
            out,
            "vllm:request_queue_time_seconds",
            "Histogram of time spent in WAITING phase for request.",
            labels,
        );
        self.prefill_time_seconds.render(
            out,
            "vllm:request_prefill_time_seconds",
            "Histogram of time spent in PREFILL phase for request.",
            labels,
        );
        self.decode_time_seconds.render(
            out,
            "vllm:request_decode_time_seconds",
            "Histogram of time spent in DECODE phase for request.",
            labels,
        );
        self.request_prompt_tokens.render(
            out,
            "vllm:request_prompt_tokens",
            "Number of prefill tokens processed per request.",
            labels,
        );
        self.request_generation_tokens.render(
            out,
            "vllm:request_generation_tokens",
            "Number of generation tokens processed per request.",
            labels,
        );
        self.request_params_max_tokens.render_float_bounds(
            out,
            "vllm:request_params_max_tokens",
            "Histogram of the max_tokens request parameter.",
            labels,
        );
    }

    /// Renderers the "HTTP counters" group into `out`.
    fn render_http_counters(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "# HELP http_requests_total Total HTTP requests handled by endpoint and status class."
        );
        let _ = writeln!(out, "# TYPE http_requests_total counter");
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"}} {}",
            self.http_responses_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/responses\",method=\"POST\",status=\"4xx\"}} {}",
            self.http_responses_4xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/responses\",method=\"POST\",status=\"5xx\"}} {}",
            self.http_responses_5xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"}} {}",
            self.http_chat_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/chat/completions\",method=\"POST\",status=\"4xx\"}} {}",
            self.http_chat_4xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/chat/completions\",method=\"POST\",status=\"5xx\"}} {}",
            self.http_chat_5xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/v1/models\",method=\"GET\",status=\"2xx\"}} {}",
            self.http_models_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/health\",method=\"GET\",status=\"2xx\"}} {}",
            self.http_health_2xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "http_requests_total{{handler=\"/metrics\",method=\"GET\",status=\"2xx\"}} {}",
            self.http_metrics_2xx.load(Ordering::Relaxed)
        );

    }

    /// Renderers the "Process metrics" group into `out`.
    fn render_process(&self, out: &mut String) {
        let uptime = self.started_at.elapsed().as_secs_f64();
        let _ = writeln!(
            out,
            "# HELP process_start_time_seconds Start time of the process since unix epoch in seconds."
        );
        let _ = writeln!(out, "# TYPE process_start_time_seconds gauge");
        let _ = writeln!(out, "process_start_time_seconds {:.3}", self.start_unix_secs);

        let _ = writeln!(
            out,
            "# HELP process_uptime_seconds Process uptime in seconds."
        );
        let _ = writeln!(out, "# TYPE process_uptime_seconds gauge");
        let _ = writeln!(out, "process_uptime_seconds {uptime:.3}");

        if let Some(rss_bytes) = read_proc_rss_bytes() {
            let _ = writeln!(
                out,
                "# HELP process_resident_memory_bytes Resident memory size in bytes."
            );
            let _ = writeln!(out, "# TYPE process_resident_memory_bytes gauge");
            let _ = writeln!(out, "process_resident_memory_bytes {rss_bytes}");
        }
        if let Some(open_fds) = read_proc_open_fds() {
            let _ = writeln!(
                out,
                "# HELP process_open_fds Number of open file descriptors."
            );
            let _ = writeln!(out, "# TYPE process_open_fds gauge");
            let _ = writeln!(out, "process_open_fds {open_fds}");
        }
        let p_bytes = self.prefix_cache_bytes.load(Ordering::Relaxed);
        let sw_bytes = self.slot_win_blocks_bytes.load(Ordering::Relaxed);
        let v_bytes = self.vision_cache_bytes.load(Ordering::Relaxed);
        let _ = writeln!(out, "# HELP ds_prefix_cache_bytes Unique host RAM bytes in prefix_cache.");
        let _ = writeln!(out, "# TYPE ds_prefix_cache_bytes gauge");
        let _ = writeln!(out, "ds_prefix_cache_bytes {p_bytes}");
        let _ = writeln!(out, "# HELP ds_slot_win_blocks_bytes Unique host RAM bytes in active slot_win_blocks.");
        let _ = writeln!(out, "# TYPE ds_slot_win_blocks_bytes gauge");
        let _ = writeln!(out, "ds_slot_win_blocks_bytes {sw_bytes}");
        let _ = writeln!(out, "# HELP ds_vision_cache_bytes Host RAM bytes held by VisionLruCache image embeddings.");
        let _ = writeln!(out, "# TYPE ds_vision_cache_bytes gauge");
        let _ = writeln!(out, "ds_vision_cache_bytes {v_bytes}");
        let _ = writeln!(out, "# HELP ds_vision_encode_in_flight 1 while an image encode is parked between two encoder slices.");
        let _ = writeln!(out, "# TYPE ds_vision_encode_in_flight gauge");
        let _ = writeln!(
            out,
            "ds_vision_encode_in_flight {}",
            self.vision_encode_in_flight.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP ds_vision_encodes_total Image encodes finished on the card (cache hits excluded).");
        let _ = writeln!(out, "# TYPE ds_vision_encodes_total counter");
        let _ = writeln!(
            out,
            "ds_vision_encodes_total {}",
            self.vision_encodes_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP ds_vision_encode_gpu_seconds_total Card time of finished image encodes (host time inside synced encoder slices).");
        let _ = writeln!(out, "# TYPE ds_vision_encode_gpu_seconds_total counter");
        let _ = writeln!(
            out,
            "ds_vision_encode_gpu_seconds_total {:.6}",
            std::time::Duration::from_micros(self.vision_encode_gpu_us_total.load(Ordering::Relaxed)).as_secs_f64()
        );
        let _ = writeln!(out, "# HELP ds_vision_encode_wall_seconds_total First-slice-to-last-slice wall time of finished image encodes.");
        let _ = writeln!(out, "# TYPE ds_vision_encode_wall_seconds_total counter");
        let _ = writeln!(
            out,
            "ds_vision_encode_wall_seconds_total {:.6}",
            std::time::Duration::from_micros(self.vision_encode_wall_us_total.load(Ordering::Relaxed)).as_secs_f64()
        );

        if let Some(stats) = self.engram_gpu_stats.get() {
            let (hits, misses, bypasses, cap_bytes) = stats.snapshot();
            let total = hits.saturating_add(misses).saturating_add(bypasses);
            let hit_rate = if total > 0 {
                wide_f64(hits) / wide_f64(total)
            } else {
                0.0
            };
            let _ = writeln!(out, "# HELP ds_engram_gpu_cache_bytes Total GDDR7 bytes allocated to Sharded Hot-Engram Cache.");
            let _ = writeln!(out, "# TYPE ds_engram_gpu_cache_bytes gauge");
            let _ = writeln!(out, "ds_engram_gpu_cache_bytes {cap_bytes}");
            let _ = writeln!(out, "# HELP ds_engram_gpu_cache_hits_total Engram row lookups served from GDDR7.");
            let _ = writeln!(out, "# TYPE ds_engram_gpu_cache_hits_total counter");
            let _ = writeln!(out, "ds_engram_gpu_cache_hits_total {hits}");
            let _ = writeln!(out, "# HELP ds_engram_gpu_cache_misses_total Cold Engram row misses inserted into GDDR7.");
            let _ = writeln!(out, "# TYPE ds_engram_gpu_cache_misses_total counter");
            let _ = writeln!(out, "ds_engram_gpu_cache_misses_total {misses}");
            let _ = writeln!(out, "# HELP ds_engram_gpu_cache_bypasses_total Engram rows served via direct saturation bypass.");
            let _ = writeln!(out, "# TYPE ds_engram_gpu_cache_bypasses_total counter");
            let _ = writeln!(out, "ds_engram_gpu_cache_bypasses_total {bypasses}");
            let _ = writeln!(out, "# HELP ds_engram_gpu_cache_hit_rate Cumulative GDDR7 Engram cache hit ratio.");
            let _ = writeln!(out, "# TYPE ds_engram_gpu_cache_hit_rate gauge");
            let _ = writeln!(out, "ds_engram_gpu_cache_hit_rate {hit_rate:.6}");
        }

    }

    /// Renderers the "Engine flight recorder & NUMA memory telemetry (CUDA-free, live during stalls)" group into `out`.
    fn render_flight_recorder(&self, out: &mut String, labels: &str) {
        let snap = self.flight_snapshot();
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_inflight_seconds Duration of the currently executing GPU engine step in seconds (0 when idle)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_inflight_seconds gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_inflight_seconds{{{labels}}} {:.3}",
            wide_f64(snap.inflight_ms) / 1000.0
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_phase Active engine step phase enum (0=idle,1=prefill_large,2=prefill_small,3=decode_batched,4=decode_dspark,5=prefix_save,6=prefix_restore,7=flush_async_prefill,8=vision_encode)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_phase gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_phase{{{labels}}} {}",
            snap.phase.as_u8()
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_layer Active transformer layer index (-1 when outside layer loop)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_layer gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_layer{{{labels}}} {}",
            snap.layer.map_or(-1, i32::from)
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_subop Active engine sub-operation enum (0=none,1=engram_gather,2=gpu_exec,3=routes_sync,4=cold_stage,5=stream_sync,6=dspark_draft,7=dspark_verify,8=hot_swap,9=win_bounce_drain)."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_subop gauge");
        let _ = writeln!(
            out,
            "ds_engine_step_subop{{{labels}}} {}",
            snap.subop.as_u8()
        );
        let _ = writeln!(
            out,
            "# HELP ds_engine_step_batch Token or sequence batch size of the active engine step."
        );
        let _ = writeln!(out, "# TYPE ds_engine_step_batch gauge");
        let _ = writeln!(out, "ds_engine_step_batch{{{labels}}} {}", snap.batch);
        let _ = writeln!(
            out,
            "# HELP ds_engine_steps_total Total engine steps entered since startup."
        );
        let _ = writeln!(out, "# TYPE ds_engine_steps_total counter");
        let _ = writeln!(out, "ds_engine_steps_total{{{labels}}} {}", snap.step_seq);
        let _ = writeln!(
            out,
            "# HELP ds_watchdog_stalls_total Total watchdog stall alerts emitted (>60s single engine step)."
        );
        let _ = writeln!(out, "# TYPE ds_watchdog_stalls_total counter");
        let _ = writeln!(
            out,
            "ds_watchdog_stalls_total{{{labels}}} {}",
            self.watchdog_stalls_total.load(Ordering::Relaxed)
        );
        if let Some(hbm_free) = snap.node1_hbm_free_bytes {
            let _ = writeln!(
                out,
                "# HELP ds_node1_hbm_free_bytes Free GB300 HBM3e bytes reported by Linux NUMA Node 1."
            );
            let _ = writeln!(out, "# TYPE ds_node1_hbm_free_bytes gauge");
            let _ = writeln!(out, "ds_node1_hbm_free_bytes{{{labels}}} {hbm_free}");
        }
        if let Some(ram_free) = snap.node0_ram_free_bytes {
            let _ = writeln!(
                out,
                "# HELP ds_node0_ram_free_bytes Free Grace LPDDR5x bytes reported by Linux NUMA Node 0."
            );
            let _ = writeln!(out, "# TYPE ds_node0_ram_free_bytes gauge");
            let _ = writeln!(out, "ds_node0_ram_free_bytes{{{labels}}} {ram_free}");
        }
    }

}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self::new()
    }
}

fn escape_prom_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

fn read_proc_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

fn read_proc_open_fds() -> Option<usize> {
    std::fs::read_dir("/proc/self/fd").ok().map(std::iter::Iterator::count)
}

/// Read `MemFree` (in bytes) for a Linux NUMA node directly from sysfs (`/sys/devices/system/node/nodeN/meminfo`).
/// Requires zero CUDA API calls so it remains responsive even if the GPU stream is stalled.
pub fn read_numa_node_memfree_bytes(node: usize) -> Option<u64> {
    let path = format!("/sys/devices/system/node/node{node}/meminfo");
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        if let Some(idx) = line.find("MemFree:") {
            let rest = &line[idx + "MemFree:".len()..];
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{EngineMetrics, RequestCompletion};

    #[test]
    fn renders_request_params_max_tokens_with_decimal_le_bounds() {
        let m = EngineMetrics::new();
        m.record_request_finished(&RequestCompletion {
            prompt_tokens: 32,
            cached_tokens: 0,
            output_tokens: 16,
            max_output_tokens: 16,
            finish_reason: "length",
            queue_secs: 0.001,
            prefill_secs: 0.01,
            ttft_secs: 0.011,
            decode_secs: 0.05,
            e2e_secs: 0.061,
            dspark_steps: 0,
            dspark_draft_tokens: 0,
            dspark_accepted: 0,
        });
        m.record_request_finished(&RequestCompletion {
            prompt_tokens: 100,
            cached_tokens: 50,
            output_tokens: 200,
            max_output_tokens: 8192,
            finish_reason: "stop",
            queue_secs: 0.001,
            prefill_secs: 0.01,
            ttft_secs: 0.011,
            decode_secs: 0.5,
            e2e_secs: 0.511,
            dspark_steps: 0,
            dspark_draft_tokens: 0,
            dspark_accepted: 0,
        });
        let prom = m.render_prometheus("deepseek-ai/DeepSeek-V4.1-Flash-1214");
        assert!(
            prom.contains("vllm:request_params_max_tokens_bucket{engine=\"0\",model_name=\"deepseek-ai/DeepSeek-V4.1-Flash-1214\",le=\"20.0\"} 1\n"),
            "expected probe bucket le=\"20.0\" to equal 1:\n{prom}"
        );
        assert!(
            prom.contains("vllm:request_params_max_tokens_count{engine=\"0\",model_name=\"deepseek-ai/DeepSeek-V4.1-Flash-1214\"} 2\n"),
            "expected count 2"
        );
        assert!(
            prom.contains("vllm:request_params_max_tokens_sum{engine=\"0\",model_name=\"deepseek-ai/DeepSeek-V4.1-Flash-1214\"} 8208.000000\n"),
            "expected sum 8208.0"
        );
    }
}
