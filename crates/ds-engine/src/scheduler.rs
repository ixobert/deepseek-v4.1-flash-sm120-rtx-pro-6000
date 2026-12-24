//! Continuous-batching async inference scheduler with prefix-cached KV management
//! and arena-backed zero-churn decode steps.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engram::EngramHasher;
use ds_frontend::DeepSeekTokenizer;
use ds_weights::SafetensorsStore;
use tracing::{error, info};

/// Runtime-agnostic stats fanout built on `flume` (zero Tokio dependency).
#[derive(Clone, Default)]
struct StatsBus {
    subs: Arc<Mutex<Vec<flume::Sender<RequestStats>>>>,
}

impl StatsBus {
    fn subscribe(&self) -> flume::Receiver<RequestStats> {
        let (tx, rx) = flume::bounded(256);
        self.subs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(tx);
        rx
    }

    fn send(&self, stats: &RequestStats) {
        let mut subs = self.subs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        subs.retain(|tx| match tx.try_send(stats.clone()) {
            Ok(()) | Err(flume::TrySendError::Full(_)) => true,
            Err(flume::TrySendError::Disconnected(_)) => false,
        });
    }
}

use crate::kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
use crate::lane::{self, Lane, SeqPhase, seq_phase};
use crate::metrics::{EngineMetrics, RequestCompletion};
use crate::nums::{count_i32, idx_usize, size_f64, total_u64, wide_f64};
use crate::model::{
    DsparkBatchItem, GB300_ACTUAL_MAX_CONTEXT_TOKENS, Gb300ModelRunner, MAX_RUNNER_TOKENS,
    ReadoutBufferSource, ReadoutHiddenCapture, init_rng_state,
};

static NEXT_UNSEEDED_RNG: AtomicU64 = AtomicU64::new(0xD1B5_4A32_D192_ED03u64);

#[inline]
fn seed_sequence_rng(seed: Option<u64>) -> u64 {
    let mut fallback = if seed.is_none() {
        NEXT_UNSEEDED_RNG.fetch_add(0x9E37_79B9_7F4A_7C15, AtomicOrdering::Relaxed)
    } else {
        0
    };
    init_rng_state(seed, &mut fallback)
}

/// Which engine a handle serves, and therefore how much GPU the request path touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new engine mode must be wired into admission, KV and startup here, not wildcarded"
)]
pub enum EngineMode {
    /// Full 40-layer DeepSeek-V4.1-Flash-1017 on GB300 `HBM3e` + Grace C2C UVA.
    Gb300Full,
    /// Real Layer-0 DeepSeek-V4.1 SM103 GPU execution (<1.2 GiB HBM, safe alongside vllm-current).
    Gb300Probe,
    /// Deterministic coding-agent mock stream (zero GPU memory; tests Responses API + concurrency).
    Mock,
}

/// One admission request: already-tokenized prompt plus its sampling and tool settings.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// Caller-supplied id, echoed in stats so a client can correlate a stream with its reciept.
    pub request_id: String,
    /// Formatted prompt tokens, including the native `DeepSeek` chat/tool prefix.
    pub prompt_tokens: Vec<u32>,
    /// Output budget; shares the native context window with `prompt_tokens`.
    pub max_output_tokens: usize,
    /// Sampling temperature; `0.0` selects greody decode.
    pub temperature: f32,
    /// Nucleus cut for non-greody sampling.
    pub top_p: f32,
    /// Explicit RNG seed, or `None` to draw one from the process counter.
    pub seed: Option<u64>,
    /// Whether EOS is ignored so a scripted completion runs to its budget.
    pub ignore_eos: bool,
    /// Whether the prompt carries tool definitions (drives DSML tool-call parsing).
    pub has_tools: bool,
    /// Whether the caller expects `think` reasoning before the answer.
    pub thinking_enabled: bool,
    /// Pre-encoded images whose aligner spans are spliced into the prompt.
    pub images: Vec<ds_frontend::PreparedImage>,
    /// Optional JSON / JSON-Schema structured-output constraint (`response_format` / `text.format` / `guided_json`).
    pub structured_output: Option<ds_frontend::StructuredOutputSpec>,
}

/// Native checkpoint context window (`config.json` `max_position_embeddings`).
/// Reported for diagnostics only; the enforced bound is
/// `GB300_ACTUAL_MAX_CONTEXT_TOKENS`, which now equals it. The retired Stage 1 8K
/// admission bound no longer exists anywhere in this crate.
const NATIVE_CHECKPOINT_CONTEXT_TOKENS: usize = 1_048_576;

/// Returns the enforced per-request context bound (`prompt_tokens + max_output_tokens`)
/// for `mode`, or `None` for `EngineMode::Mock` which allocates no GPU KV buffers.
#[inline]
pub fn actual_max_context_tokens(mode: EngineMode) -> Option<usize> {
    match mode {
        EngineMode::Gb300Full | EngineMode::Gb300Probe => Some(GB300_ACTUAL_MAX_CONTEXT_TOKENS),
        EngineMode::Mock => None,
    }
}

/// Output budget a request can still decode inside its KV window after its prompt.
///
/// This is the *only* output-length limit the real engines impose: the native checkpoint
/// context (`1_048_576` tokens) shared between prompt and generation. There is no smaller
/// default cap, model output ceiling, or per-endpoint budget anywhere in the workspace —
/// an omitted `max_output_tokens` means "all remaining context". `Mock` allocates no KV
/// buffers and its scripted completion is already bounded by the script, so it reports
/// `usize::MAX` (bounded completion, unbounded budget).
#[inline]
pub fn available_output_tokens(mode: EngineMode, prompt_tokens: usize) -> usize {
    match actual_max_context_tokens(mode) {
        Some(max_ctx) => max_ctx.saturating_sub(prompt_tokens),
        None => usize::MAX,
    }
}

/// Overflow-safe admission check for `prompt_tokens + max_output_tokens` against the
/// GB300 real-engine context capacity (`1_048_576` tokens, full native checkpoint context).
/// Preserves `Mock` mode where no GPU KV buffers are allocated.
///
/// # Errors
///
/// Returns the admission message when the pair overflows `usize` or exceeds the real-engine
/// context bound; `Mock` mode always admits.
pub fn validate_admission_bounds(
    mode: EngineMode,
    prompt_tokens: usize,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    let Some(max_ctx) = actual_max_context_tokens(mode) else {
        return Ok(());
    };
    match prompt_tokens.checked_add(max_output_tokens) {
        None => Err(format!(
            "context length overflow: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) overflows usize; real-engine limit is {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(total) if total > max_ctx => Err(format!(
            "context length exceeded: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) = {total} exceeds real-engine limit of {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(_) => Ok(()),
    }
}

#[inline]
pub(crate) fn effective_cached_tokens(mode: EngineMode, matched_cached_tokens: usize) -> usize {
    match cached_token_reporting(mode) {
        CachedTokenReporting::Withold => 0,
        CachedTokenReporting::Report => matched_cached_tokens,
    }
}

/// Whether a cache hit that the allocator matched may be *reported* to the client.
///
/// This is an explicit policy, not an invariant. Two facts conflict today and the
/// code cannot decide them by itself:
///
/// - `Gb300Full` does not pass `kv_blocks` into `Gb300ModelRunner`, and the runner
///   starts each sequence at `pos = 0` / `prefill_idx = 0`, so prefill is recomputed
///   from the first token even when `match_prefix` matched blocks. Reporting the
///   matched count would then claim GPU prefix reuse that this path does not do.
/// - Measured against a live `Gb300Full` server (2026-11-29), an identical repeat of a
///   5,726-token prompt returned `cached_tokens = 5,725` with TTFT `5,844 ms -> 151 ms`
///   (`evals/cache_eval.py`, `exact_repeat_hit`), so *some* reuse demonstrably happens
///   in the served build. That eval is the gate that decides this: it fails
///   `exact_repeat_hit` if a hit is repported without a matching TTFT drop.
///
/// Until that contradiction is resolved, keep the conservative `Withold` for
/// `Gb300Full` (previous behavior unchanged) rather than inventing a policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new reporting policy must be decided here, not defaulted through a wildcard match"
)]
pub enum CachedTokenReporting {
    /// Report the matched cached token count in API `usage`.
    Report,
    /// Report zero; never claim GPU prefix reuse that the runner did not perform.
    Withold,
}

/// Answers whether `mode` may report matched prefix-cache tokens to the client.
#[inline]
pub fn cached_token_reporting(mode: EngineMode) -> CachedTokenReporting {
    match mode {
        EngineMode::Gb300Full => CachedTokenReporting::Withold,
        EngineMode::Gb300Probe | EngineMode::Mock => CachedTokenReporting::Report,
    }
}

/// One event of a request's stream: prompt stats, a token, completion, or an error.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new stream event must be rendered by the SSE layer here, not wildcarded"
)]
pub enum StreamEvent {
    /// Emitted before the first token when prompt cache hit stats are known early, so stop-sequence
    /// truncation still reports exact `prompt_tokens` and `cached_tokens` in API `usage`.
    PromptStats {
        /// Prompt tokens the request admitted.
        prompt_tokens: usize,
        /// Prompt tokens served from the prefix cache.
        cached_tokens: usize,
    },
    /// One generated token, optionally with the detokenized text already resolved.
    Token {
        /// Native `DeepSeek` token id.
        token_id: u32,
        /// Text the detokenizer produced, when the token completed a UTF-8 piece.
        text_override: Option<String>,
    },
    /// Terminal event carrying the request's final usage counters.
    Finished {
        /// Why decode stopped (`stop`, `length`, `canceled`, ...).
        finish_reason: &'static str,
        /// Prompt tokens the request admitted.
        prompt_tokens: usize,
        /// Prompt tokens served it a prefix cache.
        cached_tokens: usize,
        /// Tokens the verifier emitted.
        output_tokens: usize,
    },
    /// Terminal failure event; the scheduler drops the sequence after sending it.
    Error(String),
}

/// Per-request completion and DSpark-5 speculative decoding telemetry emitted by the engine.
#[derive(Debug, Clone)]
pub struct RequestStats {
    /// Caller-supplied id, so a client can correlate a stream with its reciept.
    pub request_id: String,
    /// Prompt tokens the request admitted.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// Tokens the verifier emitted.
    pub output_tokens: usize,
    /// Why decode stopped (`stop`, `length`, `canceled`, ...).
    pub finish_reason: &'static str,
    /// Wall-clock time from admission to the terminal event.
    pub elapsed_ms: f64,
    /// DSpark-5 verification steps the request ran.
    pub dspark_steps: usize,
    /// Draft tokens the verifier accepted across those steps.
    pub dspark_accepted: usize,
    /// Accepted tokens per verification step.
    pub avg_tok_per_step: f64,
    /// Microseconds spent drafting (summed over the request's steps).
    pub draft_ms: f64,
    /// Microseconds spent verifying drafts.
    pub verify_ms: f64,
    /// Microseconds spent in the seed/RNG path.
    pub seed_ms: f64,
}

/// Requested single-pass prefill readout (zero generated tokens).
#[derive(Debug, Clone)]
pub struct ReadoutSpec {
    /// Vocabulary token IDs whose final-position FP32 logits are extracted after prefill.
    pub token_ids: Vec<u32>,
    /// When `true`, also return the final-position pre-`lm_head` normalized hidden vector (`5,120` f32s).
    pub capture_hidden: bool,
}

/// Output of a zero-token prefill readout pass.
#[derive(Debug, Clone)]
pub struct ReadoutOutput {
    /// FP32 logits aligned 1:1 with [`ReadoutSpec::token_ids`].
    pub token_logits: Vec<f32>,
    /// Optional pre-`lm_head` normalized hidden state (`5,120` f32s) for HDM routing/data collection.
    pub hidden_state: Option<Vec<f32>>,
    /// Prompt tokens processed for this readout.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
}

struct PendingJob {
    req: GenerationRequest,
    image_keys: Vec<crate::vision::ImageSpanKey>,
    tx: flume::Sender<StreamEvent>,
    readout_spec: Option<ReadoutSpec>,
    readout_tx: Option<flume::Sender<std::result::Result<ReadoutOutput, String>>>,
    stop_token_ids: Vec<u32>,
    constraint: Option<crate::structured::StructuredConstraint>,
    queued_at: Instant,
}

impl PendingJob {
    fn is_cancelled(&self) -> bool {
        match self.readout_tx {
            Some(ref rtx) => rtx.is_disconnected(),
            None => self.tx.is_disconnected(),
        }
    }

    fn send_error(&self, msg: String) {
        if let Some(ref rtx) = self.readout_tx {
            let _ = rtx.send(Err(msg));
        } else {
            let _ = self.tx.send(StreamEvent::Error(msg));
        }
    }
}

struct ActiveSeq {
    req: GenerationRequest,
    image_keys: Vec<crate::vision::ImageSpanKey>,
    tx: flume::Sender<StreamEvent>,
    readout_spec: Option<ReadoutSpec>,
    readout_tx: Option<flume::Sender<std::result::Result<ReadoutOutput, String>>>,
    stop_token_ids: Vec<u32>,
    kv_blocks: Vec<usize>,
    reserved_decode_blocks: usize,
    cached_tokens: usize,
    seq_slot: usize,
    prefill_idx: usize,
    engram_hist: [i64; 3],
    pos: usize,
    generated: usize,
    last_token: u32,
    rng_state: u64,
    queued_at: Instant,
    started_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    prompt_stats_sent: bool,
    scripted_chunks: Option<VecDeque<String>>,
    encoded_images: Vec<crate::vision::EncodedImage>,
    images_encoded_done: bool,
    prefix_checked: bool,
    constraint: Option<crate::structured::StructuredConstraint>,
}

impl ActiveSeq {
    fn is_cancelled(&self) -> bool {
        match self.readout_tx {
            Some(ref rtx) => rtx.is_disconnected(),
            None => self.tx.is_disconnected(),
        }
    }

    fn send_error(&self, msg: String) {
        if let Some(ref rtx) = self.readout_tx {
            let _ = rtx.send(Err(msg));
        } else {
            let _ = self.tx.send(StreamEvent::Error(msg));
        }
    }
}

struct EngineCore {
    submit_tx: Option<flume::Sender<PendingJob>>,
    stats_tx: StatsBus,
    metrics: Arc<EngineMetrics>,
    structured_factory: Option<Arc<crate::structured::StructuredFactory>>,
    has_real_runner: bool,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        // Close the submission channel first so ds-engine-core exits its loop and drops
        // GPU/CUDA resources cleanly before process exit / libcudart atexit teardown.
        self.submit_tx.take();
        if let Some(handle) = self.join.take()
            && handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
    }
}

/// Clonable handle a server level holds to reach one running engine process.
#[derive(Clone)]
pub struct EngineHandle {
    core: Arc<EngineCore>,
    mode: EngineMode,
    /// Model id the engine reports on `/v1/models` (`current` and
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1017` both resolve to the loaded checkpoint).
    pub model_name: String,
    /// Concurrent sequences the engine admits before further requests queue.
    pub max_num_seqs: usize,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("model_name", &self.model_name)
            .field("max_num_seqs", &self.max_num_seqs)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl EngineHandle {
    /// Reports the immutable admission mode the handle was spawned with.
    #[inline]
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    /// Subscribes to per-request completion telemetry; the server level fans it out to
    /// `/metrics` and to any admin watcher.
    pub fn subscribe_stats(&self) -> flume::Receiver<RequestStats> {
        self.core.stats_tx.subscribe()
    }

    /// Hands the server level a shared handle to the process-wide engine metrics.
    pub fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.core.metrics)
    }

    /// Spawns a zero-GPU mock worker whose immutable admission mode is `admission_mode`.
    /// Intended strictly for CPU-only HTTP/admission tests in downstream crates.
    #[doc(hidden)]
    pub fn spawn_mock_for_admission_test(
        admission_mode: EngineMode,
        max_num_seqs: usize,
    ) -> Result<Self> {
        let mut handle = Self::spawn(EngineMode::Mock, &std::path::PathBuf::new(), max_num_seqs, None)?;
        handle.mode = admission_mode;
        Ok(handle)
    }
    /// Spawns the worker for `mode` over the model linked at `model_dir` and starts serving.
    ///
    /// # Errors
    ///
    /// Returns the model load, CUDA initialisation, or warmup error; the process must not serve
    /// after a failed spawn.
    pub fn spawn(
        mode: EngineMode,
        model_dir: &std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
    ) -> Result<Self> {
        Self::spawn_with_progress(mode, model_dir, max_num_seqs, tokenizer, |_| {})
    }

    /// Spawns the worker, reporting each load phase to `on_phase` so the CLI can stream progress.
    ///
    /// This owns the whole engine core: admission, prefill/decode interleaving, KV pooling and
    /// retirement are one scheduler state machine (`specs/SchedulerLane.tla`), and every stage
    /// shares the same `~20` borrowed residency structures. Splitting it would only trade one long
    /// body for a long parameter list, so the length is kept and reasoned about here.
    ///
    /// # Errors
    ///
    /// Returns the weight-load, CUDA-graph warmup, or worker-thread spawn error.
    ///
    /// # Panics
    ///
    /// Panics only on a `const` shape invariant violation (e.g. a batch bound wider than the SM103
    /// kernel ABI), which is a build-time contract rather than a runtame input.
    #[expect(
        clippy::too_many_lines,
        reason = "the engine core loop is one scheduler state machine driven by SchedulerLane.tla"
    )]
    pub fn spawn_with_progress<F: FnMut(&str)>(
        mode: EngineMode,
        model_dir: &std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
        mut on_phase: F,
    ) -> Result<Self> {
        let (submit_tx, submit_rx) = flume::unbounded::<PendingJob>();
        let stats_tx = StatsBus::default();
        let stats_tx_thread = stats_tx.clone();
        let metrics = Arc::new(EngineMetrics::new());
        let metrics_thread = Arc::clone(&metrics);
        let max_batch = max_num_seqs.max(1);
        // Decouple active concurrent KV slots (`max_batch`, e.g. 16) from DSpark verify scratch
        // token capacity (`runner_max_batch`, >= 32 for Gb300Full) so C=1..16 specialist mode keeps
        // full batched DSpark verification (up to 32 verify tokens/step) while only prefaulting
        // & admitting `max_batch` KV slots in GDDR7.
        let runner_max_batch = if matches!(mode, EngineMode::Gb300Full) {
            max_batch.max(32)
        } else {
            max_batch
        };
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            ensure!(
                runner_max_batch <= MAX_RUNNER_TOKENS,
                "real-engine max_num_seqs ({max_batch}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
            );
        }

        // Initialize GPU model synchronously before serving requests so startup errors fail fast.
        let mut runner = match mode {
            EngineMode::Gb300Full => {
                on_phase("Opening 48 safetensors shards (475 GiB zero-copy mmap)");
                let store = Arc::new(SafetensorsStore::open(
                    model_dir,
                    ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(8),
                )?);
                let engram_hasher = if let Some(ref tok) = tokenizer {
                    on_phase("Building Engram 99K hasher & pinning 5.72 GiB scales (io_uring)");
                    let mut h = EngramHasher::from_tokenizer(tok.inner())?;
                    h.init_backend_from_env(&store);
                    Some(Arc::new(h))
                } else {
                    None
                };
                let mut r = Gb300ModelRunner::load_full_with_engram(
                    &store,
                    engram_hasher.clone(),
                    runner_max_batch,
                    max_batch,
                    &mut on_phase,
                )?;
                on_phase("Warming SM103 B=1..16 real-KV + Engram CUDA Graphs");
                r.warmup_real_b1()?;
                // Re-issue WILLNEED prefetch on the 5.72 GiB Engram scales AFTER 40L weight loading
                // so they are not evicted from Linux page cache by the ~285 GiB weight stream (H2).
                if let Some(ref eh) = engram_hasher {
                    eh.prefetch_scales_willneed(&store);
                }
                Some(r)
            }
            EngineMode::Gb300Probe => {
                on_phase("Loading Layer-0 SM103 probe weights (<2 GiB HBM)");
                let store = SafetensorsStore::open(model_dir, 12)?;
                Some(Gb300ModelRunner::load_single_layer_probe(&store, max_batch)?)
            }
            EngineMode::Mock => {
                on_phase("Initializing mock streaming backend");
                None
            }
        };

        if let Some(ref mut r) = runner {
            r.set_metrics(Arc::clone(&metrics_thread));
        }

        // Background 5-second stall & low-HBM watchdog (zero CUDA calls; exits via Weak drop).
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            let weak_metrics = Arc::downgrade(&metrics);
            let _ = thread::Builder::new()
                .name("ds-watchdog".to_string())
                .spawn(move || {
                    let mut last_alert_seq = 0u64;
                    let mut low_hbm_warned = false;
                    while let Some(m) = weak_metrics.upgrade() {
                        let snap = m.flight_snapshot();
                        let hbm_mib = snap.node1_hbm_free_bytes.map(|b| wide_f64(b) / (1024.0 * 1024.0));
                        let ram_gib = snap.node0_ram_free_bytes.map(|b| wide_f64(b) / (1024.0 * 1024.0 * 1024.0));
                        if let Some(mib) = hbm_mib {
                            if mib < 128.0 && !low_hbm_warned {
                                low_hbm_warned = true;
                                tracing::warn!(
                                    node1_hbm_free_mib = format_args!("{mib:.1}"),
                                    running = snap.running,
                                    phase = snap.phase.as_str(),
                                    "Low GB300 HBM3e free memory detected (<128 MiB)"
                                );
                            } else if mib >= 256.0 {
                                low_hbm_warned = false;
                            }
                        }
                        if snap.inflight_ms > 60_000 && snap.step_seq != last_alert_seq {
                            last_alert_seq = snap.step_seq;
                            m.watchdog_stalls_total
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            tracing::error!(
                                phase = snap.phase.as_str(),
                                layer = ?snap.layer,
                                subop = snap.subop.as_str(),
                                batch = snap.batch,
                                step_seq = snap.step_seq,
                                inflight_ms = snap.inflight_ms,
                                running = snap.running,
                                waiting = snap.waiting,
                                node1_hbm_free_mib = ?hbm_mib,
                                node0_ram_free_gib = ?ram_gib,
                                "WATCHDOG: ds-engine-core step stalled >60s"
                            );
                            if let Ok(mut f) = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open("/tmp/ds-watchdog-stall.jsonl")
                            {
                                use std::io::Write as _;
                                let _ = writeln!(
                                    f,
                                    "{{\"phase\":\"{}\",\"layer\":{},\"subop\":\"{}\",\"batch\":{},\"step_seq\":{},\"inflight_ms\":{},\"running\":{},\"waiting\":{},\"node1_hbm_free_bytes\":{}}}",
                                    snap.phase.as_str(),
                                    snap.layer.map_or_else(|| "null".into(), |l| l.to_string()),
                                    snap.subop.as_str(),
                                    snap.batch,
                                    snap.step_seq,
                                    snap.inflight_ms,
                                    snap.running,
                                    snap.waiting,
                                    snap.node1_hbm_free_bytes.map_or_else(|| "null".into(), |b| b.to_string()),
                                );
                            }
                        }
                        drop(m);
                        thread::sleep(Duration::from_secs(5));
                    }
                });
        }

        let engram_hasher_for_thread = runner.as_ref().and_then(|r| r.engram_hasher.clone());
        let tok_for_thread = tokenizer.map(Arc::new);

        let has_real_runner = runner.is_some();
        let think_close_id = tok_for_thread
            .as_ref()
            .and_then(|t| t.encode("</think>").ok())
            .and_then(|ids| ids.last().copied());
        let structured_factory = match crate::structured::StructuredFactory::from_tokenizer_file(
            &model_dir.join("tokenizer.json"),
            think_close_id,
        ) {
            Ok(sf) => Some(Arc::new(sf)),
            Err(err) => {
                if has_real_runner {
                    tracing::warn!(
                        error = %err,
                        "failed to initialize llguidance StructuredFactory; structured_output requests will be rejected"
                    );
                }
                None
            }
        };
        let structured_factory_for_core = structured_factory.as_ref().map(Arc::clone);

        let join = thread::Builder::new()
            .name("ds-engine-core".to_string())
            .spawn(move || {
                if let Some(ref r) = runner {
                    metrics_thread.attach_engram_gpu_stats(Arc::clone(&r.engram_gpu_stats));
                }
                let min_1m_blocks = GB300_ACTUAL_MAX_CONTEXT_TOKENS / KV_BLOCK_TOKENS;
                let kv_blocks = runner.as_ref().map_or_else(
                    || max_batch.max(1) * min_1m_blocks,
                    |r| r.kv_vram_capacity_blocks.max(min_1m_blocks),
                );
                let mut kv = PagedKvAllocator::new(kv_blocks);
                let mut waiting: VecDeque<PendingJob> = VecDeque::new();
                let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
                let mut free_slots: BTreeSet<usize> = (0..max_batch).collect();
                let mut reserved_decode_blocks: usize = 0;
                let mut step_arena = BumpArena::new(4 * 1024 * 1024);
                let mut slot_dspark_synced = [false; MAX_RUNNER_TOKENS];
                // Consecutive plain decode steps taken by a slot while it is out of sync with the
                // draft model (a prefix restore that brought no draft-model state, followed by
                // fewer than a sliding window of freshly prefilled tokens). Every plain step also
                // writes the draft model's KV for its position (`overlap_dspark_seed` in
                // `model/layers.rs`), so after a full sliding window of them the draft window is
                // valid again and the slot may draft. Without this a slot that starts out of sync
                // never drafts, and keeps every stream batched with it from drafting too.
                let mut slot_plain_steps_unsynced = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_steps = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_drafts = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_accepted = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_us = [[0u64; 3]; MAX_RUNNER_TOKENS];
                let mut lane_state = lane::State::new();
                // Whether the last prefill-lane turn was an image-encoder slice: the next prefill
                // turn then goes to a request that needs no encoder, if one is prefilling.
                let mut last_prefill_turn_was_encode_slice = false;
                let mut cgroup_check_tick: u64 = 0;
                let dspark_batch_max_streams =
                    super::model::configured_dspark_batch_max_streams();
                let decode_active_cap: usize = std::env::var("DS_DECODE_ACTIVE_CAP")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut decode_rr_cursor: usize = 0;
                let pad_cid = engram_hasher_for_thread
                    .as_ref()
                    .map_or(2, |h| h.pad_compressed_id());

                info!(
                    ?mode,
                    max_batch,
                    runner_max_batch,
                    dspark_batch_max_streams,
                    decode_active_cap,
                    kv_blocks,
                    "ds-engine continuous-batching scheduler started"
                );

                loop {
                    if let Some(ref mut r) = runner {
                        // The request whose image is mid-encode was removed by the previous
                        // iteration (error arm, retire): checked here so the loop never goes idle
                        // with a parked encode.
                        drop_orphaned_vision_encode(r, &active);
                        // P0 OOM fix: guarantee every idle slot immediately drops orphaned 5 MiB WindowBlocks.
                        let reclaimed = r.clear_idle_slot_prefix_blocks(&free_slots);
                        cgroup_check_tick = cgroup_check_tick.wrapping_add(1);
                        if reclaimed || cgroup_check_tick == 1 || cgroup_check_tick.is_multiple_of(32) {
                            let p_bytes = r.prefix_cache_resident_bytes();
                            let sw_bytes = r.slot_win_blocks_resident_bytes();
                            let v_bytes = r.vision_cache_resident_bytes();
                            enforce_cgroup_memory_headroom(r, p_bytes, v_bytes);
                            metrics_thread.update_host_cache_bytes(
                                r.prefix_cache_resident_bytes(),
                                sw_bytes,
                                r.vision_cache_resident_bytes(),
                            );
                        }
                    }
                    let snaps = runner.as_ref().map_or(0, super::model::Gb300ModelRunner::prefix_cache_len);
                    let kv_cap_blocks = runner.as_ref().map_or(kv.num_blocks(), |r| {
                        r.kv_vram_capacity_blocks.min(kv.num_blocks()).max(1)
                    });
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv_cap_blocks,
                        snaps,
                    );
                    // Drain newly submitted requests without blocking if active work exists.
                    // When idle with deferred post-boot CUDA Graphs still queued, warm ONE graph
                    // per tick (immediately preempted if a request arrives in `submit_rx`!).
                    if active.is_empty() && waiting.is_empty() {
                        if let Ok(job) = submit_rx.try_recv() {
                            waiting.push_back(job);
                        } else if let Some(ref mut r) = runner {
                            if r.has_pending_idle_warmup() {
                                if let Err(e) = r.warmup_next_idle_task() {
                                    tracing::warn!(error = %e, "Post-boot idle warmup task failed");
                                }
                                continue;
                            }
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break,
                            }
                        } else {
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break, // channel closed -> clean shutdown
                            }
                        }
                    }
                    while let Ok(job) = submit_rx.try_recv() {
                        waiting.push_back(job);
                    }

                    // Drop disconnected queued requests even while active batch is full
                    prune_cancelled_waiting(&mut waiting);

                    // Admit waiting sequences up to max_batch with prefix-cache matching
                    // and pool-exhaustion safety (reject impossible requests, defer transient OOM).
                    let trace_admit_t0 = if crate::trace_dump::is_trace_active() && !waiting.is_empty() {
                        Some((Instant::now(), waiting.len()))
                    } else {
                        None
                    };
                    admit_waiting_sequences(
                        &mut waiting,
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        max_batch,
                        mode,
                        pad_cid,
                    );
                    if let Some((t0, prev_wait)) = trace_admit_t0 {
                        crate::trace_dump::record_engine_step(&crate::trace_dump::StepTraceEvent {
                            dur_us: total_u64(t0.elapsed().as_micros()),
                            kind: "admit",
                            active: active.len(),
                            waiting: waiting.len(),
                            decode_ready: 0,
                            prefill_ready: prev_wait,
                            batch: prev_wait.saturating_sub(waiting.len()),
                            pos_max: active.iter().map(|s| s.req.prompt_tokens.len()).max().unwrap_or(0),
                            prompt_tokens: active.last().map_or(0, |s| s.req.prompt_tokens.len()),
                            cached_tokens: 0,
                            temps: Vec::new(),
                            dspark_synced: 0,
                            dspark_emitted: 0,
                            dspark_accepted: 0,
                            dspark_skip_reason: None,
                            draft_us: 0,
                            verify_us: 0,
                            node1_hbm_free_mib: None,
                        });
                    }

                    // Cancel any active sequences whose client disconnected (covers both prefill and decode)
                    prune_cancelled_active(
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        Some(&metrics_thread),
                        &slot_dspark_steps,
                        &slot_dspark_drafts,
                        &slot_dspark_accepted,
                    );
                    if let Some(ref mut r) = runner {
                        r.clear_idle_slot_prefix_blocks(&free_slots);
                        // The client of the request whose image is mid-encode disconnected.
                        drop_orphaned_vision_encode(r, &active);
                    }

                    let snaps = runner.as_ref().map_or(0, super::model::Gb300ModelRunner::prefix_cache_len);
                    let kv_cap_blocks = runner.as_ref().map_or(kv.num_blocks(), |r| {
                        r.kv_vram_capacity_blocks.min(kv.num_blocks()).max(1)
                    });
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv_cap_blocks,
                        snaps,
                    );

                    if active.is_empty() {
                        continue;
                    }

                    // Full GB300 fast path: Grace-UVA prefix snapshot reuse + power-of-2 causal
                    // chunked prefill (<=16 tokens/step) + lossless greedy DSpark-5 speculative
                    // decode at B=1 + interleaved batched decode for continuous batching!
                    if mode == EngineMode::Gb300Full
                        && let Some(ref mut r) = runner {
                            // 1. Batch-restore newly admitted sequences (once per admission via `prefix_checked`):
                            //    H2D once per shared snapshot group, then local GDDR7 D2D broadcast to peers!
                            let new_idxs: Vec<usize> = active
                                .iter()
                                .enumerate()
                                .filter(|(_, s)| !s.prefix_checked && s.prefill_idx == 0 && s.pos == 0)
                                .map(|(i, _)| i)
                                .collect();
                            if !new_idxs.is_empty() {
                                for &i in &new_idxs {
                                    let seq = &mut active[i];
                                    seq.prefix_checked = true;
                                    slot_dspark_synced[seq.seq_slot] = false;
                                    slot_plain_steps_unsynced[seq.seq_slot] = 0;
                                    slot_dspark_steps[seq.seq_slot] = 0;
                                    slot_dspark_drafts[seq.seq_slot] = 0;
                                    slot_dspark_accepted[seq.seq_slot] = 0;
                                    slot_dspark_us[seq.seq_slot] = [0; 3];
                                }
                                let trace_pr_t0 = if crate::trace_dump::is_trace_active() {
                                    Some(Instant::now())
                                } else {
                                    None
                                };
                                let batch_reqs: Vec<(usize, &[u32], &[crate::vision::ImageSpanKey], usize)> =
                                    new_idxs
                                        .iter()
                                        .map(|&i| {
                                            (
                                                active[i].seq_slot,
                                                active[i].req.prompt_tokens.as_slice(),
                                                active[i].image_keys.as_slice(),
                                                0usize,
                                            )
                                        })
                                        .collect();
                                match r.restore_prefix_snapshots_batch(&batch_reqs) {
                                    Ok(restored_vec) => {
                                        for (&i, res_opt) in new_idxs.iter().zip(restored_vec) {
                                            if let Some((restored_len, hist, dspark_restored)) =
                                                res_opt
                                            {
                                                let seq = &mut active[i];
                                                seq.prefill_idx = restored_len;
                                                seq.pos = restored_len;
                                                seq.engram_hist = hist;
                                                seq.cached_tokens = restored_len;
                                                slot_dspark_synced[seq.seq_slot] = dspark_restored;
                                                metrics_thread
                                                    .add_prompt_tokens(restored_len, restored_len);
                                                if let Some(t0) = trace_pr_t0 {
                                                    crate::trace_dump::record_engine_step(&
                                                        crate::trace_dump::StepTraceEvent {
                                                            dur_us: total_u64(
                                                                t0.elapsed().as_micros(),
                                                            ),
                                                            kind: "prefix_restore",
                                                            active: 0,
                                                            waiting: 0,
                                                            decode_ready: 0,
                                                            prefill_ready: new_idxs.len(),
                                                            batch: restored_len,
                                                            pos_max: restored_len,
                                                            prompt_tokens: seq
                                                                .req
                                                                .prompt_tokens
                                                                .len(),
                                                            cached_tokens: restored_len,
                                                            temps: Vec::new(),
                                                            dspark_synced: usize::from(
                                                                dspark_restored,
                                                            ),
                                                            dspark_emitted: 0,
                                                            dspark_accepted: 0,
                                                            dspark_skip_reason: None,
                                                            draft_us: 0,
                                                            verify_us: 0,
                                                            node1_hbm_free_mib: None,
                                                        },
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        tracing::warn!(
                                            error = %err,
                                            n_slots = new_idxs.len(),
                                            "batch prefix snapshot restore failed; resetting touched slots for cold prefill"
                                        );
                                        for &i in &new_idxs {
                                            let sl = active[i].seq_slot;
                                            r.reset_slot_prefix_blocks(sl);
                                            slot_dspark_synced[sl] = false;
                                            active[i].prefill_idx = 0;
                                            active[i].pos = 0;
                                            active[i].engram_hist = [pad_cid; 3];
                                            active[i].cached_tokens = 0;
                                        }
                                    }
                                }
                            }

                            // One explicit lane transition (`crate::lane`) replaces the scattered
                            // `has_prefill` / `has_decode` / `prefill_turn` decision.
                            let has_prefill = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                    == SeqPhase::Prefilling
                            });
                            let has_decode = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Decoding
                            });
                            lane_state = lane::step(lane_state, lane::Event { has_prefill, has_decode });

                            if lane_state.chosen == Lane::Prefill {
                                let after_encode_slice =
                                    std::mem::take(&mut last_prefill_turn_was_encode_slice);
                                // Fast path: pack >= 2 concurrent short-suffix final prefills (1..=128 remaining
                                // tokens each -> zero 256-slot window_kv ring wraparound!) into ONE single batched
                                // 40-layer pass + batched LM head + batched DSpark KV seed!
                                let max_packed_toks = r.max_packed_suffix_prefill_tokens();
                                if max_packed_toks > 0 {
                                    let mut packed_idxs: Vec<usize> = Vec::new();
                                    let mut packed_toks = 0usize;
                                    for (i, s) in active.iter().enumerate() {
                                        let plen = s.req.prompt_tokens.len();
                                        if seq_phase(s.prefill_idx, plen) != SeqPhase::Prefilling {
                                            continue;
                                        }
                                        let rem = plen - s.prefill_idx;
                                        if rem == 0
                                            || rem > ds_config::ds41::SLIDING_WINDOW
                                            || !s.req.images.is_empty()
                                            || s.req.structured_output.is_some()
                                            || s.readout_spec
                                                .as_ref()
                                                .is_some_and(|rs| rs.capture_hidden)
                                        {
                                            continue;
                                        }
                                        let tgt = compute_shared_prefix_target(i, &active, &waiting);
                                        if tgt.is_some_and(|t| t.saturating_sub(s.prefill_idx) >= 64) {
                                            continue;
                                        }
                                        if packed_toks + rem > max_packed_toks {
                                            continue;
                                        }
                                        packed_idxs.push(i);
                                        packed_toks += rem;
                                    }
                                    if packed_idxs.len() >= 2 {
                                        r.set_batch_logit_masks(&[]);
                                        let items: Vec<crate::model::PackedPrefillItem<'_>> =
                                            packed_idxs
                                                .iter()
                                                .map(|&i| {
                                                    let s = &active[i];
                                                    crate::model::PackedPrefillItem {
                                                        seq_slot: count_i32(s.seq_slot),
                                                        start_pos: s.prefill_idx,
                                                        tokens: &s.req.prompt_tokens[s.prefill_idx..],
                                                        init_hist: s.engram_hist,
                                                        temperature: s.req.temperature,
                                                        top_p: s.req.top_p,
                                                        rng_state: s.rng_state,
                                                    }
                                                })
                                                .collect();
                                        match r.forward_real_prefill_packed_batch(&items) {
                                            Ok(batch_out) => {
                                                // Reverse order so `active.swap_remove(idx)` never invalidates earlier indices.
                                                for (row_i, (&idx, (pred_tok, new_hist, new_rng))) in
                                                    packed_idxs.iter().zip(batch_out).enumerate().rev()
                                                {
                                                    let slot_u = active[idx].seq_slot;
                                                    let plen = active[idx].req.prompt_tokens.len();
                                                    let rem = plen - active[idx].prefill_idx;
                                                    active[idx].prefill_idx = plen;
                                                    active[idx].pos = plen;
                                                    active[idx].engram_hist = new_hist;
                                                    active[idx].rng_state = new_rng;
                                                    metrics_thread.add_prompt_tokens(rem, 0);
                                                    slot_dspark_synced[slot_u] =
                                                        r.is_slot_mtp_synced_at(slot_u, plen);
                                                    if let Some(ref spec) = active[idx].readout_spec {
                                                        let readout_res = r
                                                            .extract_readout(
                                                                row_i,
                                                                ReadoutBufferSource::LargePrefill,
                                                                &spec.token_ids,
                                                                ReadoutHiddenCapture::Skip,
                                                            )
                                                            .map_err(|e| format!("{e:#}"));
                                                        retire_readout_seq(
                                                            &mut active,
                                                            idx,
                                                            readout_res,
                                                            &mut kv,
                                                            &mut free_slots,
                                                            &mut reserved_decode_blocks,
                                                            Some(&stats_tx_thread),
                                                            Some(&metrics_thread),
                                                            ReadoutCompletionPath::Live,
                                                        );
                                                    } else {
                                                        emit_gb300_tokens_and_retire(
                                                            &mut active,
                                                            idx,
                                                            &[pred_tok],
                                                            GrammarStop::Continue,
                                                            &mut kv,
                                                            &mut free_slots,
                                                            &mut reserved_decode_blocks,
                                                            &slot_dspark_steps,
                                                            &slot_dspark_drafts,
                                                            &slot_dspark_accepted,
                                                            &slot_dspark_us,
                                                            &stats_tx_thread,
                                                            &metrics_thread,
                                                        );
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                let _ = r.flush_async_prefill();
                                                let msg = format!("{e:#}");
                                                error!(error = %msg, "GPU packed suffix prefill failed");
                                                for seq in active.drain(..) {
                                                    record_aborted_seq(
                                                        &seq,
                                                        &slot_dspark_steps,
                                                        &slot_dspark_drafts,
                                                        &slot_dspark_accepted,
                                                        &metrics_thread,
                                                    );
                                                    kv.release_blocks(&seq.kv_blocks);
                                                    reserved_decode_blocks = reserved_decode_blocks
                                                        .saturating_sub(seq.reserved_decode_blocks);
                                                    free_slots.insert(seq.seq_slot);
                                                    seq.send_error(msg.clone());
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                }
                                // Prefer advancing a sequence already mid-prefill so shared prefix
                                // snapshots become available to waiting peers as quickly as possible
                                // (`pick_prefill_seq` adds the two rules for sliced image encodes).
                                let p_idx = pick_prefill_seq(
                                    &active,
                                    after_encode_slice,
                                    r.vision_encode_in_flight().map(|(key, _)| key),
                                );
                                let target = compute_shared_prefix_target(p_idx, &active, &waiting);
                                if needs_image_encode(&active[p_idx]) {
                                    // One encoder slice (whole `ViT` layers within
                                    // `vision_slice_budget()`, at least one) is a prefill-lane turn of
                                    // its own: `prefill_idx` does not move, the lane machine has
                                    // already handed the next turn to decode, and the turn ends
                                    // here. Images the cache has cost no turn.
                                    let min_pos = active[p_idx].prefill_idx;
                                    let seq = &mut active[p_idx];
                                    match r.encode_images_step(
                                        &seq.req.images,
                                        &seq.image_keys,
                                        min_pos,
                                        &mut seq.encoded_images,
                                    ) {
                                        Ok(step) => {
                                            if step.done {
                                                seq.images_encoded_done = true;
                                            }
                                            if let Some(slice) = step.slice {
                                                last_prefill_turn_was_encode_slice = true;
                                                if crate::trace_dump::is_trace_active() {
                                                    record_vision_trace(&active, waiting.len(), p_idx, &step, slice);
                                                }
                                                continue;
                                            }
                                        }
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            let seq = active.remove(p_idx);
                                            record_aborted_seq(
                                                &seq,
                                                &slot_dspark_steps,
                                                &slot_dspark_drafts,
                                                &slot_dspark_accepted,
                                                &metrics_thread,
                                            );
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.insert(seq.seq_slot);
                                            seq.send_error(msg);
                                            continue;
                                        }
                                    }
                                }
                                if active[p_idx].constraint.is_none()
                                    && let Some(ref spec) = active[p_idx].req.structured_output
                                {
                                    let compile_res = match structured_factory {
                                        Some(ref sf) => {
                                            let tmode = if active[p_idx].req.thinking_enabled {
                                                crate::structured::ThinkingMode::Enabled
                                            } else {
                                                crate::structured::ThinkingMode::Disabled
                                            };
                                            sf.build_constraint(spec, tmode)
                                        }
                                        None => Err(anyhow::anyhow!(
                                            "structured output constraint compiler is unavailable"
                                        )),
                                    };
                                    match compile_res {
                                        Ok(c) => active[p_idx].constraint = Some(c),
                                        Err(e) => {
                                            let msg =
                                                format!("structured output compile failed: {e:#}");
                                            let seq = active.remove(p_idx);
                                            record_aborted_seq(
                                                &seq,
                                                &slot_dspark_steps,
                                                &slot_dspark_drafts,
                                                &slot_dspark_accepted,
                                                &metrics_thread,
                                            );
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.insert(seq.seq_slot);
                                            seq.send_error(msg);
                                            continue;
                                        }
                                    }
                                }
                                let seq_plen = active[p_idx].req.prompt_tokens.len();
                                let cur = active[p_idx].prefill_idx;
                                let max_prefill_chunk = r.max_prefill_chunk();
                                let mut stop_at = target.unwrap_or(seq_plen);
                                // When using the small-chunk (k<=16) path, stop on 128-token
                                // boundaries so `capture_prefill_window_block` snapshots cleanly.
                                // Large-chunk prefill (k>=32) captures all crossed 128-token
                                // WindowBlocks internally from its 1024-slot per-layer ring.
                                if max_prefill_chunk <= 16 || stop_at.saturating_sub(cur) < 64 {
                                    let next_128 = ((cur / 128) + 1) * 128;
                                    if next_128 < seq_plen && next_128 < stop_at {
                                        stop_at = next_128;
                                    }
                                }
                                // Split a long prompt into turns (`DS_PREFILL_TURN_MAX_TOKENS`, off by default).
                                // The plan depends only on what is left of the prompt, never on what else is
                                // running: a split prompt and a whole one differ in the low bits, so a plan
                                // that followed the decode lane would make results depend on other traffic.
                                let turn_max = prefill_turn_max_tokens();
                                let k = choose_prefill_chunk_split(stop_at - cur, max_prefill_chunk, turn_max);
                                let is_final = cur + k >= seq_plen;
                                // Only compute & stage llguidance logit mask on the final prefill chunk (M4).
                                let prefill_mask: Option<Vec<u32>> = if is_final {
                                    active[p_idx]
                                        .constraint
                                        .as_mut()
                                        .and_then(|c| c.compute_mask().ok().flatten())
                                        .map(<[u32]>::to_vec)
                                } else {
                                    None
                                };
                                r.set_batch_logit_masks(&[prefill_mask.as_deref()]);
                                let seq = &active[p_idx];
                                let plen = seq_plen;
                                let next_tokens = if is_final {
                                    None
                                } else {
                                    let rem_after = stop_at.saturating_sub(cur + k);
                                    if rem_after >= 64 && max_prefill_chunk >= 64 {
                                        let next_k =
                                            choose_prefill_chunk_split(rem_after, max_prefill_chunk, turn_max);
                                        Some(&seq.req.prompt_tokens[cur + k..cur + k + next_k])
                                    } else {
                                        None
                                    }
                                };
                                let temp = if is_final { seq.req.temperature } else { 0.0 };
                                let top_p = if is_final { seq.req.top_p } else { 1.0 };
                                let slot = count_i32(seq.seq_slot);
                                let hist = seq.engram_hist;
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_cached = seq.cached_tokens;
                                let mut seq_rng = active[p_idx].rng_state;
                                let enc_imgs = if seq.encoded_images.is_empty() {
                                    None
                                } else {
                                    Some(seq.encoded_images.as_slice())
                                };
                                let readout_source = r.prefill_readout_source(cur, k, enc_imgs);
                                if is_final
                                    && let Some(ref spec) = seq.readout_spec
                                {
                                    let hidden_cap = if spec.capture_hidden {
                                        ReadoutHiddenCapture::Capture
                                    } else {
                                        ReadoutHiddenCapture::Skip
                                    };
                                    r.arm_readout_capture(hidden_cap);
                                }
                                let res = r.forward_real_prefill_chunk(
                                    slot,
                                    cur,
                                    &seq.req.prompt_tokens[cur..cur + k],
                                    next_tokens,
                                    hist,
                                    temp,
                                    top_p,
                                    is_final,
                                    plen,
                                    target,
                                    enc_imgs,
                                    &mut seq_rng,
                                );
                                active[p_idx].rng_state = seq_rng;
                                if let Some(t0) = trace_t0 {
                                    let prefill_cnt = active
                                        .iter()
                                        .filter(|s| {
                                            seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                                == SeqPhase::Prefilling
                                        })
                                        .count();
                                    let decode_cnt = active.len().saturating_sub(prefill_cnt);
                                    crate::trace_dump::record_engine_step(&
                                        crate::trace_dump::StepTraceEvent {
                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                            kind: if k > 16 { "prefill_large" } else { "prefill_small" },
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: decode_cnt,
                                            prefill_ready: prefill_cnt,
                                            batch: k,
                                            pos_max: cur + k,
                                            prompt_tokens: plen,
                                            cached_tokens: trace_cached,
                                            temps: vec![temp],
                                            dspark_synced: 0,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: None,
                                            draft_us: 0,
                                            verify_us: 0,
                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                        },
                                    );
                                }
                                match res {
                                    Ok((pred_tok_opt, new_hist)) => {
                                        let slot_u = active[p_idx].seq_slot;
                                        let new_pos = cur + k;
                                        active[p_idx].prefill_idx = new_pos;
                                        active[p_idx].pos = new_pos;
                                        active[p_idx].engram_hist = new_hist;
                                        metrics_thread.add_prompt_tokens(k, 0);
                                        if k <= 16 && new_pos.is_multiple_of(128) && new_pos < plen {
                                            let capture_mtp =
                                                r.is_slot_mtp_synced_at(slot_u, new_pos);
                                            let _ = r.capture_prefill_window_block(
                                                slot_u,
                                                new_pos,
                                                capture_mtp,
                                            );
                                        }
                                        if target == Some(new_pos) && new_pos >= 64 {
                                            let snap_len = new_pos;
                                            let save_mtp =
                                                r.is_slot_mtp_synced_at(slot_u, snap_len);
                                            // Avoid burning 48 ms D2H + 250 MiB host RAM saving a tiny <64-token
                                            // delta on top of an already-cached prefix snapshot; live concurrent peers
                                            // still get upgraded directly via GPU-local D2D below!
                                            let should_save_cpu = active[p_idx].cached_tokens == 0
                                                || snap_len.saturating_sub(active[p_idx].cached_tokens) >= 64;
                                            if should_save_cpu {
                                                // False only when the traced wait below failed: the save is then
                                                // skipped, exactly as its own failing flush would have skipped it.
                                                let mut flush_ok = true;
                                                let trace_ps_t0 = if crate::trace_dump::is_trace_active() {
                                                    // The save starts by waiting for the cards to finish the chunk that
                                                    // was launched without waiting. Record that wait as its own step:
                                                    // it is prompt computation, not saving. (The save's own flush is then
                                                    // a no-op; without a trace nothing changes.)
                                                    let t_flush = Instant::now();
                                                    if let Err(e) = r.flush_async_prefill() {
                                                        tracing::warn!(error = %e, "async prefill flush failed before a prefix save; save skipped");
                                                        flush_ok = false;
                                                    }
                                                    crate::trace_dump::record_engine_step(&
                                                        crate::trace_dump::StepTraceEvent {
                                                            dur_us: total_u64(t_flush.elapsed().as_micros()),
                                                            kind: "prefill_flush",
                                                            active: active.len(),
                                                            waiting: waiting.len(),
                                                            decode_ready: 0,
                                                            prefill_ready: 1,
                                                            batch: snap_len,
                                                            pos_max: snap_len,
                                                            prompt_tokens: plen,
                                                            cached_tokens: active[p_idx].cached_tokens,
                                                            temps: Vec::new(),
                                                            dspark_synced: usize::from(save_mtp),
                                                            dspark_emitted: 0,
                                                            dspark_accepted: 0,
                                                            dspark_skip_reason: None,
                                                            draft_us: 0,
                                                            verify_us: 0,
                                                            node1_hbm_free_mib: None,
                                                        },
                                                    );
                                                    Some(Instant::now())
                                                } else {
                                                    None
                                                };
                                                if flush_ok {
                                                    let _ = r.save_prefix_snapshot(
                                                        slot_u,
                                                        &active[p_idx].req.prompt_tokens[..snap_len],
                                                        &active[p_idx].image_keys,
                                                        new_hist,
                                                        save_mtp,
                                                    );
                                                }
                                                if let Some(t0) = trace_ps_t0 {
                                                    crate::trace_dump::record_engine_step(&
                                                        crate::trace_dump::StepTraceEvent {
                                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                                            kind: "prefix_save",
                                                            active: active.len(),
                                                            waiting: waiting.len(),
                                                            decode_ready: 0,
                                                            prefill_ready: 1,
                                                            batch: snap_len,
                                                            pos_max: snap_len,
                                                            prompt_tokens: plen,
                                                            cached_tokens: active[p_idx].cached_tokens,
                                                            temps: Vec::new(),
                                                            dspark_synced: usize::from(save_mtp),
                                                            dspark_emitted: 0,
                                                            dspark_accepted: 0,
                                                            dspark_skip_reason: None,
                                                            draft_us: 0,
                                                            verify_us: 0,
                                                            node1_hbm_free_mib: None,
                                                        },
                                                    );
                                                }
                                            }
                                            // Upgrade all eligible active peers directly from `slot_u` via GPU-local
                                            // GDDR7 D2D broadcast (~0.25 ms/slot vs ~55 ms/slot PCIe H2D)!
                                            let mut upgrade_idxs: Vec<usize> = Vec::new();
                                            for j in 0..active.len() {
                                                if j == p_idx {
                                                    continue;
                                                }
                                                let can_upgrade = active[j].prefill_idx < snap_len
                                                    && active[j].req.prompt_tokens.len() > snap_len
                                                    && crate::vision::multimodal_common_prefix_len(
                                                        &active[j].req.prompt_tokens,
                                                        &active[j].image_keys,
                                                        &active[p_idx].req.prompt_tokens,
                                                        &active[p_idx].image_keys,
                                                    ) >= snap_len;
                                                if can_upgrade {
                                                    upgrade_idxs.push(j);
                                                }
                                            }
                                            if !upgrade_idxs.is_empty() {
                                                let dst_slots: Vec<usize> = upgrade_idxs
                                                    .iter()
                                                    .map(|&j| active[j].seq_slot)
                                                    .collect();
                                                match r.clone_live_slot_prefix_d2d(
                                                    slot_u,
                                                    &dst_slots,
                                                    snap_len,
                                                    save_mtp,
                                                ) {
                                                    Ok(dspark_ok) => {
                                                        for j in upgrade_idxs {
                                                            let o_slot = active[j].seq_slot;
                                                            let prev_idx = active[j].prefill_idx;
                                                            let delta =
                                                                snap_len.saturating_sub(prev_idx);
                                                            active[j].prefill_idx = snap_len;
                                                            active[j].pos = snap_len;
                                                            active[j].engram_hist = new_hist;
                                                            active[j].cached_tokens = active[j]
                                                                .cached_tokens
                                                                .saturating_add(delta);
                                                            slot_dspark_synced[o_slot] = dspark_ok;
                                                            metrics_thread
                                                                .add_prompt_tokens(delta, delta);
                                                        }
                                                    }
                                                    Err(err) => {
                                                        tracing::warn!(
                                                            error = %err,
                                                            src_slot = slot_u,
                                                            n_dst = upgrade_idxs.len(),
                                                            snap_len,
                                                            "live-slot D2D prefix clone failed; resetting target slots for cold prefill"
                                                        );
                                                        for j in upgrade_idxs {
                                                            let o_slot = active[j].seq_slot;
                                                            r.reset_slot_prefix_blocks(o_slot);
                                                            slot_dspark_synced[o_slot] = false;
                                                            active[j].prefill_idx = 0;
                                                            active[j].pos = 0;
                                                            active[j].engram_hist = [pad_cid; 3];
                                                            active[j].cached_tokens = 0;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if is_final {
                                            // Release pooled pinned vision staging buffers immediately once prefill finishes (H3).
                                            active[p_idx].encoded_images.clear();
                                            slot_dspark_synced[slot_u] =
                                                r.is_slot_mtp_synced_at(slot_u, plen);
                                            if let Some(ref spec) = active[p_idx].readout_spec {
                                                let row_idx = match readout_source {
                                                    ReadoutBufferSource::LargePrefill => 0,
                                                    ReadoutBufferSource::SmallChunk => k - 1,
                                                };
                                                let hidden_cap = if spec.capture_hidden {
                                                    ReadoutHiddenCapture::Capture
                                                } else {
                                                    ReadoutHiddenCapture::Skip
                                                };
                                                let readout_res = r
                                                    .extract_readout(
                                                        row_idx,
                                                        readout_source,
                                                        &spec.token_ids,
                                                        hidden_cap,
                                                    )
                                                    .map_err(|e| format!("{e:#}"));
                                                retire_readout_seq(
                                                    &mut active,
                                                    p_idx,
                                                    readout_res,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    Some(&stats_tx_thread),
                                                    Some(&metrics_thread),
                                                    ReadoutCompletionPath::Live,
                                                );
                                            } else {
                                                let pred_tok = pred_tok_opt.expect(
                                                    "final prefill chunk must return predicted token",
                                                );
                                                let mut grammar_stop = GrammarStop::Continue;
                                                if let Some(ref mut c) = active[p_idx].constraint {
                                                    let _ = c.on_token(pred_tok);
                                                    if c.phase()
                                                        == crate::structured::ConstraintPhase::Done
                                                    {
                                                        grammar_stop = GrammarStop::Complete;
                                                    }
                                                }
                                                emit_gb300_tokens_and_retire(
                                                    &mut active,
                                                    p_idx,
                                                    &[pred_tok],
                                                    grammar_stop,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_drafts,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        r.clear_readout_capture();
                                        let _ = r.flush_async_prefill();
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU chunked prefill failed");
                                        for seq in active.drain(..) {
                                            record_aborted_seq(
                                                &seq,
                                                &slot_dspark_steps,
                                                &slot_dspark_drafts,
                                                &slot_dspark_accepted,
                                                &metrics_thread,
                                            );
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.insert(seq.seq_slot);
                                            seq.send_error(msg.clone());
                                        }
                                    }
                                }
                                continue;
                            }

                            if lane_state.chosen == Lane::Decode {
                                let mut decode_indices: Vec<usize> = active
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, s)| {
                                        seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                            == SeqPhase::Decoding
                                    })
                                    .map(|(i, _)| i)
                                    .collect();
                                let total_decode_ready = decode_indices.len();
                                if decode_active_cap > 0 && decode_indices.len() > decode_active_cap {
                                    let rot = decode_rr_cursor % decode_indices.len();
                                    decode_indices.rotate_left(rot);
                                    decode_indices.truncate(decode_active_cap);
                                    // Preserve strictly ascending order so `.rev()` retirement loops
                                    // calling `active.swap_remove(idx)` never invalidate earlier indices.
                                    decode_indices.sort_unstable();
                                    decode_rr_cursor = decode_rr_cursor.wrapping_add(1);
                                }

                                // Exact distribution-preserving DSpark-5 fast path for single decoding stream
                                // (greedy when temperature <= 1e-4; probabilistic drafting + exact rejection
                                // sampling when temperature > 1e-4 per J-M-Recipes Card BR4!).
                                // Lazily compile any structured-output constraint before checking DSpark eligibility.
                                let mut failed_constraint_seq: Option<(usize, String)> = None;
                                for &d_idx in &decode_indices {
                                    if active[d_idx].constraint.is_none()
                                        && let Some(ref spec) = active[d_idx].req.structured_output
                                    {
                                        let compile_res = match structured_factory {
                                            Some(ref sf) => {
                                                let tmode = if active[d_idx].req.thinking_enabled {
                                                    crate::structured::ThinkingMode::Enabled
                                                } else {
                                                    crate::structured::ThinkingMode::Disabled
                                                };
                                                sf.build_constraint(spec, tmode)
                                            }
                                            None => Err(anyhow::anyhow!(
                                                "structured output constraint compiler is unavailable"
                                            )),
                                        };
                                        match compile_res {
                                            Ok(c) => active[d_idx].constraint = Some(c),
                                            Err(e) => {
                                                failed_constraint_seq = Some((
                                                    d_idx,
                                                    format!("structured output compile failed: {e:#}"),
                                                ));
                                                break;
                                            }
                                        }
                                    }
                                }
                                if let Some((bad_idx, msg)) = failed_constraint_seq {
                                    let seq = active.remove(bad_idx);
                                    record_aborted_seq(
                                        &seq,
                                        &slot_dspark_steps,
                                        &slot_dspark_drafts,
                                        &slot_dspark_accepted,
                                        &metrics_thread,
                                    );
                                    kv.release_blocks(&seq.kv_blocks);
                                    reserved_decode_blocks = reserved_decode_blocks
                                        .saturating_sub(seq.reserved_decode_blocks);
                                    free_slots.insert(seq.seq_slot);
                                    seq.send_error(msg);
                                    continue;
                                }
                                let any_constrained = decode_indices
                                    .iter()
                                    .any(|&i| active[i].constraint.is_some());
                                if !any_constrained
                                    && decode_indices.len() == 1
                                    && r.has_dspark()
                                    && runner_max_batch >= 6
                                {
                                    let d_idx = decode_indices[0];
                                    let seq = &active[d_idx];
                                    let max_emit =
                                        seq.req.max_output_tokens.saturating_sub(seq.generated);
                                    if slot_dspark_synced[seq.seq_slot]
                                        && max_emit >= 2
                                        && seq.pos > 0
                                        && seq.pos + 6 < GB300_ACTUAL_MAX_CONTEXT_TOKENS
                                    {
                                        let slot_u = seq.seq_slot;
                                        let trace_t0 = if crate::trace_dump::is_trace_active() {
                                            Some(Instant::now())
                                        } else {
                                            None
                                        };
                                        let trace_pos = seq.pos;
                                        let trace_plen = seq.req.prompt_tokens.len();
                                        let trace_cached = seq.cached_tokens;
                                        let trace_temp = seq.req.temperature;
                                        let mut seq_rng = seq.rng_state;
                                        let res = r.forward_real_dspark_decode_b1(
                                            count_i32(slot_u),
                                            seq.pos,
                                            seq.last_token,
                                            seq.engram_hist,
                                            max_emit,
                                            seq.req.ignore_eos,
                                            seq.req.temperature,
                                            seq.req.top_p,
                                            &mut seq_rng,
                                        );
                                        active[d_idx].rng_state = seq_rng;
                                        match res {
                                            Ok((emitted, new_hist, n_acc, step_us)) => {
                                                if let Some(t0) = trace_t0 {
                                                    crate::trace_dump::record_engine_step(&
                                                        crate::trace_dump::StepTraceEvent {
                                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                                            kind: "decode_dspark_b1",
                                                            active: active.len(),
                                                            waiting: waiting.len(),
                                                            decode_ready: 1,
                                                            prefill_ready: active.len().saturating_sub(1),
                                                            batch: 1,
                                                            pos_max: trace_pos,
                                                            prompt_tokens: trace_plen,
                                                            cached_tokens: trace_cached,
                                                            temps: vec![trace_temp],
                                                            dspark_synced: 1,
                                                            dspark_emitted: emitted.len(),
                                                            dspark_accepted: n_acc,
                                                            dspark_skip_reason: None,
                                                            draft_us: step_us[0],
                                                            verify_us: step_us[1],
                                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                                        },
                                                    );
                                                }
                                                active[d_idx].pos += emitted.len();
                                                active[d_idx].engram_hist = new_hist;
                                                slot_dspark_steps[slot_u] += 1;
                                                slot_dspark_drafts[slot_u] += 5;
                                                slot_dspark_accepted[slot_u] += n_acc;
                                                slot_dspark_us[slot_u][0] += step_us[0];
                                                slot_dspark_us[slot_u][1] += step_us[1];
                                                slot_dspark_us[slot_u][2] += step_us[2];
                                                emit_gb300_tokens_and_retire(
                                                    &mut active,
                                                    d_idx,
                                                    &emitted,
                                                    GrammarStop::Continue,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_drafts,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                );
                                            }
                                            Err(e) => {
                                                let msg = format!("{e:#}");
                                                error!(error = %msg, "GPU DSpark-5 decode step failed");
                                                for seq in active.drain(..) {
                                                    record_aborted_seq(
                                                        &seq,
                                                        &slot_dspark_steps,
                                                        &slot_dspark_drafts,
                                                        &slot_dspark_accepted,
                                                        &metrics_thread,
                                                    );
                                                    kv.release_blocks(&seq.kv_blocks);
                                                    reserved_decode_blocks = reserved_decode_blocks
                                                        .saturating_sub(seq.reserved_decode_blocks);
                                                    free_slots.insert(seq.seq_slot);
                                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                }

                                // Batched multi-stream exact DSpark speculative decode across
                                // `B in 2..=16` (`total_toks <= 32` when `runner_max_batch >= 32`:
                                //  B=2..5 -> k=5, B=6 -> k=4, B=7..8 -> k=3, B=9..10 -> k=2,
                                //  B=11..16 -> k=1; falls back to `B in 2..=6` for `runner_max_batch < 32`).
                                let nb = decode_indices.len();
                                if !any_constrained
                                    && r.has_dspark()
                                    && nb <= dspark_batch_max_streams
                                    && let Some(k_drafts) =
                                        super::model::dspark_batch_k_drafts(nb, runner_max_batch)
                                {
                                    let all_eligible = decode_indices.iter().all(|&idx| {
                                        let s = &active[idx];
                                        let me = s.req.max_output_tokens.saturating_sub(s.generated);
                                        slot_dspark_synced[s.seq_slot]
                                            && me >= 2
                                            && s.pos > 0
                                            && s.pos + k_drafts + 1 < GB300_ACTUAL_MAX_CONTEXT_TOKENS
                                    });
                                    if all_eligible {
                                        let mut batch_items: Vec<DsparkBatchItem> = decode_indices
                                            .iter()
                                            .map(|&idx| {
                                                let s = &active[idx];
                                                DsparkBatchItem {
                                                    seq_slot: count_i32(s.seq_slot),
                                                    pos: s.pos,
                                                    tok_cur: s.last_token,
                                                    init_hist: s.engram_hist,
                                                    max_emit: s
                                                        .req
                                                        .max_output_tokens
                                                        .saturating_sub(s.generated),
                                                    ignore_eos: s.req.ignore_eos,
                                                    temperature: s.req.temperature,
                                                    top_p: s.req.top_p,
                                                    rng_state: s.rng_state,
                                                }
                                            })
                                            .collect();
                                        let trace_t0 = if crate::trace_dump::is_trace_active() {
                                            Some(Instant::now())
                                        } else {
                                            None
                                        };
                                        let trace_temps: Vec<f32> = if trace_t0.is_some() {
                                            batch_items.iter().map(|b| b.temperature).collect()
                                        } else {
                                            Vec::new()
                                        };
                                        let trace_pos_max =
                                            batch_items.iter().map(|b| b.pos).max().unwrap_or(0);
                                        match r.forward_real_dspark_decode_batch(&mut batch_items) {
                                            Ok(batch_out) => {
                                                for (bi, &d_idx) in decode_indices.iter().enumerate() {
                                                    active[d_idx].rng_state = batch_items[bi].rng_state;
                                                }
                                                if let Some(t0) = trace_t0 {
                                                    let tot_emit: usize =
                                                        batch_out.iter().map(|r| r.0.len()).sum();
                                                    let tot_acc: usize =
                                                        batch_out.iter().map(|r| r.2).sum();
                                                    let (d_us, v_us) = batch_out
                                                        .first()
                                                        .map_or((0, 0), |r| (r.3[0], r.3[1]));
                                                    crate::trace_dump::record_engine_step(&
                                                        crate::trace_dump::StepTraceEvent {
                                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                                            kind: match nb {
                                                                2 => "decode_dspark_b2",
                                                                3 => "decode_dspark_b3",
                                                                4 => "decode_dspark_b4",
                                                                5 => "decode_dspark_b5",
                                                                6 => "decode_dspark_b6",
                                                                7..=8 => "decode_dspark_b8",
                                                                9..=10 => "decode_dspark_b10",
                                                                _ => "decode_dspark_b16",
                                                            },
                                                            active: active.len(),
                                                            waiting: waiting.len(),
                                                            decode_ready: total_decode_ready,
                                                            prefill_ready: active.len().saturating_sub(total_decode_ready),
                                                            batch: nb,
                                                            pos_max: trace_pos_max,
                                                            prompt_tokens: 0,
                                                            cached_tokens: 0,
                                                            temps: trace_temps,
                                                            dspark_synced: nb,
                                                            dspark_emitted: tot_emit,
                                                            dspark_accepted: tot_acc,
                                                            dspark_skip_reason: None,
                                                            draft_us: d_us,
                                                            verify_us: v_us,
                                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                                        },
                                                    );
                                                }
                                                // Retire in descending index order so removals never shift lower indices!
                                                for bi in (0..nb).rev() {
                                                    let d_idx = decode_indices[bi];
                                                    let slot_u = active[d_idx].seq_slot;
                                                    let (ref emitted, new_hist, n_acc, step_us) =
                                                        batch_out[bi];
                                                    active[d_idx].pos += emitted.len();
                                                    active[d_idx].engram_hist = new_hist;
                                                    slot_dspark_steps[slot_u] += 1;
                                                    slot_dspark_drafts[slot_u] += k_drafts;
                                                    slot_dspark_accepted[slot_u] += n_acc;
                                                    slot_dspark_us[slot_u][0] += step_us[0];
                                                    slot_dspark_us[slot_u][1] += step_us[1];
                                                    slot_dspark_us[slot_u][2] += step_us[2];
                                                    emit_gb300_tokens_and_retire(
                                                        &mut active,
                                                        d_idx,
                                                        emitted,
                                                        GrammarStop::Continue,
                                                        &mut kv,
                                                        &mut free_slots,
                                                        &mut reserved_decode_blocks,
                                                        &slot_dspark_steps,
                                                        &slot_dspark_drafts,
                                                        &slot_dspark_accepted,
                                                        &slot_dspark_us,
                                                        &stats_tx_thread,
                                                        &metrics_thread,
                                                    );
                                                }
                                            }
                                            Err(e) => {
                                                let msg = format!("{e:#}");
                                                error!(
                                                    error = %msg,
                                                    "GPU batched DSpark decode step failed"
                                                );
                                                for seq in active.drain(..) {
                                                    record_aborted_seq(
                                                        &seq,
                                                        &slot_dspark_steps,
                                                        &slot_dspark_drafts,
                                                        &slot_dspark_accepted,
                                                        &metrics_thread,
                                                    );
                                                    kv.release_blocks(&seq.kv_blocks);
                                                    reserved_decode_blocks = reserved_decode_blocks
                                                        .saturating_sub(seq.reserved_decode_blocks);
                                                    free_slots.insert(seq.seq_slot);
                                                    let _ =
                                                        seq.tx.send(StreamEvent::Error(msg.clone()));
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                }

                                // Batched decode step for all ready decoding sequences
                                let nb = decode_indices.len();
                                let plain_step_writes_draft_kv = r.has_dspark() && nb <= runner_max_batch;
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_dspark_synced = decode_indices
                                    .iter()
                                    .filter(|&&idx| slot_dspark_synced[active[idx].seq_slot])
                                    .count();
                                let trace_skip_reason: Option<&'static str> = if !trace_on {
                                    None
                                } else if !r.has_dspark() {
                                    Some("no_dspark")
                                } else if nb > dspark_batch_max_streams
                                    || super::model::dspark_batch_k_drafts(nb, runner_max_batch)
                                        .is_none()
                                {
                                    Some("batch_gt_dspark_max")
                                } else if trace_dspark_synced < nb {
                                    Some("not_synced")
                                } else {
                                    Some("max_emit_or_ctx_guard")
                                };
                                let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(nb);
                                let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_hist =
                                    step_arena.new_vec_with_capacity::<[i64; 3]>(nb);
                                let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(nb);
                                for &idx in &decode_indices {
                                    let seq = &active[idx];
                                    batch_tids.push(seq.last_token);
                                    batch_pos.push(count_i32(seq.pos));
                                    batch_slots.push(count_i32(seq.seq_slot));
                                    batch_hist.push(seq.engram_hist);
                                    batch_temps.push(seq.req.temperature);
                                    batch_top_ps.push(seq.req.top_p);
                                    batch_rngs.push(seq.rng_state);
                                    // overlap_dspark_seed runs for all b in 1..=runner_max_batch behind Layer 39 LM head!
                                    if !r.has_dspark() || nb > runner_max_batch {
                                        slot_dspark_synced[seq.seq_slot] = false;
                                        slot_plain_steps_unsynced[seq.seq_slot] = 0;
                                    }
                                }
                                // Stage per-row llguidance allowed-token bitmasks when any sequence is constrained.
                                let mut owned_masks: Vec<Option<Vec<u32>>> =
                                    Vec::with_capacity(decode_indices.len());
                                for &d_idx in &decode_indices {
                                    let m = if let Some(ref mut c) = active[d_idx].constraint {
                                        c.compute_mask()
                                            .ok()
                                            .flatten()
                                            .map(<[u32]>::to_vec)
                                    } else {
                                        None
                                    };
                                    owned_masks.push(m);
                                }
                                let mask_refs: Vec<Option<&[u32]>> =
                                    owned_masks.iter().map(|o| o.as_deref()).collect();
                                r.set_batch_logit_masks(&mask_refs);
                                let res = r.forward_real_step_per_seq_rng(
                                    &batch_tids,
                                    &batch_pos,
                                    &batch_slots,
                                    &batch_hist,
                                    &batch_temps,
                                    &batch_top_ps,
                                    &mut batch_rngs,
                                );
                                if let Some(t0) = trace_t0 {
                                    crate::trace_dump::record_engine_step(&
                                        crate::trace_dump::StepTraceEvent {
                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                            kind: "decode_batched",
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: total_decode_ready,
                                            prefill_ready: active.len().saturating_sub(total_decode_ready),
                                            batch: nb,
                                            pos_max: idx_usize(batch_pos.iter().copied().max().unwrap_or(0)),
                                            prompt_tokens: 0,
                                            cached_tokens: 0,
                                            temps: batch_temps.to_vec(),
                                            dspark_synced: trace_dspark_synced,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: trace_skip_reason,
                                            draft_us: 0,
                                            verify_us: 0,
                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                        },
                                    );
                                }
                                match res {
                                    Ok(toks) => {
                                        for (bi, &idx) in decode_indices.iter().enumerate() {
                                            let consumed_tok = batch_tids[bi];
                                            let cid = engram_hasher_for_thread
                                                .as_deref()
                                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                                            let seq = &mut active[idx];
                                            seq.engram_hist[0] = seq.engram_hist[1];
                                            seq.engram_hist[1] = seq.engram_hist[2];
                                            seq.engram_hist[2] = cid;
                                            seq.pos += 1;
                                            seq.rng_state = batch_rngs[bi];
                                            let sl = seq.seq_slot;
                                            if plain_step_writes_draft_kv && !slot_dspark_synced[sl] {
                                                slot_plain_steps_unsynced[sl] += 1;
                                                if slot_plain_steps_unsynced[sl] >= ds41::SLIDING_WINDOW {
                                                    slot_dspark_synced[sl] = true;
                                                    slot_plain_steps_unsynced[sl] = 0;
                                                }
                                            }
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                        // Emit & retire in reverse active index order so swap_remove is safe!
                                        for (bi, &idx) in decode_indices.iter().enumerate().rev() {
                                            let tok = toks[bi];
                                            let mut grammar_stop = GrammarStop::Continue;
                                            if let Some(ref mut c) = active[idx].constraint {
                                                let _ = c.on_token(tok);
                                                if c.phase()
                                                    == crate::structured::ConstraintPhase::Done
                                                {
                                                    grammar_stop = GrammarStop::Complete;
                                                }
                                            }
                                            emit_gb300_tokens_and_retire(
                                                &mut active,
                                                idx,
                                                &[tok],
                                                grammar_stop,
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_steps,
                                                &slot_dspark_drafts,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        let _ = r.flush_async_prefill();
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU batched decode step failed");
                                        for seq in active.drain(..) {
                                            record_aborted_seq(
                                                &seq,
                                                &slot_dspark_steps,
                                                &slot_dspark_drafts,
                                                &slot_dspark_accepted,
                                                &metrics_thread,
                                            );
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.insert(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                    }
                                }
                                continue;
                            }
                        }

                    // Build batch arrays inside O(1)-reset StepArena (std::alloc::Allocator)
                    let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(active.len());
                    let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_hist = step_arena.new_vec_with_capacity::<[i64; 3]>(active.len());
                    let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(active.len());
                    for seq in &active {
                        let tok = if mode == EngineMode::Gb300Full
                            && seq_phase(seq.prefill_idx, seq.req.prompt_tokens.len())
                                == SeqPhase::Prefilling
                        {
                            seq.req.prompt_tokens[seq.prefill_idx]
                        } else {
                            seq.last_token
                        };
                        batch_tids.push(tok);
                        batch_pos.push(count_i32(seq.pos));
                        batch_slots.push(count_i32(seq.seq_slot));
                        batch_hist.push(seq.engram_hist);
                        batch_rngs.push(seq.rng_state);
                        if seq.prefill_idx + 1 >= seq.req.prompt_tokens.len() {
                            batch_temps.push(seq.req.temperature);
                            batch_top_ps.push(seq.req.top_p);
                        } else {
                            batch_temps.push(0.0);
                            batch_top_ps.push(1.0);
                        }
                    }

                    // Run real SM103 GPU step when runner is loaded!
                    let gpu_tokens = if let Some(ref mut r) = runner {
                        let res = if mode == EngineMode::Gb300Full {
                            r.forward_real_step_per_seq_rng(
                                &batch_tids,
                                &batch_pos,
                                &batch_slots,
                                &batch_hist,
                                &batch_temps,
                                &batch_top_ps,
                                &mut batch_rngs,
                            )
                        } else {
                            r.forward_step(&batch_tids, &batch_pos)
                        };
                        match res {
                            Ok(toks) => Some(toks),
                            Err(e) => {
                                let msg = format!("{e:#}");
                                error!(error = %msg, "GPU forward step failed");
                                for seq in active.drain(..) {
                                    kv.release_blocks(&seq.kv_blocks);
                                    reserved_decode_blocks =
                                        reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
                                    free_slots.insert(seq.seq_slot);
                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                }
                                drop(batch_tids);
                                drop(batch_pos);
                                drop(batch_slots);
                                drop(batch_hist);
                                drop(batch_temps);
                                drop(batch_top_ps);
                                drop(batch_rngs);
                                step_arena.reset();
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    // Update Engram compressed lookback histories + per-seq RNG states
                    for (idx, seq) in active.iter_mut().enumerate() {
                        if mode == EngineMode::Gb300Full {
                            let consumed_tok = batch_tids[idx];
                            let cid = engram_hasher_for_thread
                                .as_deref()
                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                            seq.engram_hist[0] = seq.engram_hist[1];
                            seq.engram_hist[1] = seq.engram_hist[2];
                            seq.engram_hist[2] = cid;
                            seq.rng_state = batch_rngs[idx];
                        }
                    }

                    drop(batch_tids);
                    drop(batch_pos);
                    drop(batch_slots);
                    drop(batch_hist);
                    drop(batch_temps);
                    drop(batch_top_ps);
                    drop(batch_rngs);
                    step_arena.reset();

                    // Emit tokens and retire finished sequences in reverse index order so
                    // swap_remove never shifts an unprocessed sequence onto an earlier batch slot.
                    deliver_step_and_retire(
                        &mut active,
                        gpu_tokens.as_deref(),
                        tok_for_thread.as_deref(),
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        Some(&stats_tx_thread),
                        Some(&metrics_thread),
                    );

                    // Yield briefly in pure mock mode so we don't spin CPU unnecessarily
                    if mode == EngineMode::Mock {
                        let _ = Instant::now();
                        thread::yield_now();
                    }
                }
            })?;

        Ok(Self {
            core: Arc::new(EngineCore {
                submit_tx: Some(submit_tx),
                stats_tx,
                metrics,
                structured_factory: structured_factory_for_core,
                has_real_runner,
                join: Some(join),
            }),
            mode,
            model_name: "deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string(),
            max_num_seqs: max_batch,
        })
    }

    /// Answers whether `prompt_tokens + max_output_tokens` fits this handle's admission bound.
    ///
    /// # Errors
    ///
    /// Returns the admission message when the pair overflows or exceeds the real-engine context.
    pub fn validate_admission_bounds(
        &self,
        prompt_tokens: usize,
        max_output_tokens: usize,
    ) -> std::result::Result<(), String> {
        validate_admission_bounds(self.mode, prompt_tokens, max_output_tokens)
    }

    /// Compiles a [`ds_frontend::StructuredOutputSpec`] once against the loaded `llguidance`
    /// grammar compiler so invalid JSON Schemas fail fast with HTTP 400 and the single-threaded
    /// GPU scheduler thread never compiles schemas on its hot path.
    ///
    /// Returns `Ok(None)` in mock mode when no `tokenizer.json` compiler is loaded.
    ///
    /// # Errors
    ///
    /// Returns an error message when the schema is malformed or rejected by `llguidance`, or when
    /// a real engine started without an initialized `llguidance` compiler.
    pub fn compile_structured_output(
        &self,
        spec: &ds_frontend::StructuredOutputSpec,
        thinking: crate::structured::ThinkingMode,
    ) -> std::result::Result<Option<crate::structured::StructuredConstraint>, String> {
        if let ds_frontend::StructuredOutputSpec::JsonSchema(schema) = spec
            && !schema.is_object()
            && !schema.is_boolean()
        {
            return Err("json_schema must be a JSON object or boolean schema".to_string());
        }
        if let Some(ref sf) = self.core.structured_factory {
            sf.build_constraint(spec, thinking)
                .map(Some)
                .map_err(|e| format!("invalid structured output JSON schema: {e:#}"))
        } else if self.core.has_real_runner {
            Err("structured output constraint compiler is unavailable on this engine".to_string())
        } else {
            Ok(None)
        }
    }

    /// Validates a [`ds_frontend::StructuredOutputSpec`] against the loaded `llguidance` grammar
    /// compiler at request admission.
    ///
    /// # Errors
    ///
    /// Returns an error message when the schema is malformed or rejected by `llguidance`, or when
    /// a real engine started without an initialized `llguidance` compiler.
    pub fn validate_structured_output(
        &self,
        spec: &ds_frontend::StructuredOutputSpec,
    ) -> std::result::Result<(), String> {
        self.compile_structured_output(spec, crate::structured::ThinkingMode::Disabled)
            .map(|_| ())
    }

    /// Queues `req` for the engine worker and returns the stream of its events.
    ///
    /// # Errors
    ///
    /// Returns the admission rejection (context overflow or over-limit) without queueing, and the
    /// "engine closed" error once the worker thread is gone.
    pub fn submit(
        &self,
        req: GenerationRequest,
    ) -> Result<flume::Receiver<StreamEvent>> {
        self.submit_with_stop_tokens(req, Vec::new())
    }

    /// Queues `req` together with an already-compiled structured-output constraint (avoiding
    /// redundant `llguidance` compilation on submit or on the GPU scheduler thread).
    ///
    /// # Errors
    ///
    /// Returns the admission rejection without queueing, or an error once the worker thread is gone.
    pub fn submit_with_constraint(
        &self,
        req: GenerationRequest,
        constraint: Option<crate::structured::StructuredConstraint>,
    ) -> Result<flume::Receiver<StreamEvent>> {
        self.submit_inner(req, Vec::new(), constraint)
    }

    /// Queues `req` for the engine worker with extra stop token IDs (e.g. `</think>` for
    /// slow-mode decision reasoning) and returns the stream of its events.
    ///
    /// # Errors
    ///
    /// Returns the admission rejection without queueing, or an error once the worker thread is gone.
    pub fn submit_with_stop_tokens(
        &self,
        req: GenerationRequest,
        stop_token_ids: Vec<u32>,
    ) -> Result<flume::Receiver<StreamEvent>> {
        let constraint = if let Some(ref spec) = req.structured_output {
            let tmode = if req.thinking_enabled {
                crate::structured::ThinkingMode::Enabled
            } else {
                crate::structured::ThinkingMode::Disabled
            };
            match self.compile_structured_output(spec, tmode) {
                Ok(c) => c,
                Err(msg) => {
                    self.core.metrics.record_admission_rejection(&msg);
                    anyhow::bail!(msg);
                }
            }
        } else {
            None
        };
        self.submit_inner(req, stop_token_ids, constraint)
    }

    fn submit_inner(
        &self,
        req: GenerationRequest,
        stop_token_ids: Vec<u32>,
        constraint: Option<crate::structured::StructuredConstraint>,
    ) -> Result<flume::Receiver<StreamEvent>> {
        if let Err(msg) =
            self.validate_admission_bounds(req.prompt_tokens.len(), req.max_output_tokens)
        {
            self.core.metrics.record_admission_rejection(&msg);
            anyhow::bail!(msg);
        }
        let image_keys = crate::vision::image_span_keys(&req.images);
        let (tx, rx) = flume::unbounded();
        self.core
            .submit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("engine scheduler shut down"))?
            .send(PendingJob {
                req,
                image_keys,
                tx,
                readout_spec: None,
                readout_tx: None,
                stop_token_ids,
                constraint,
                queued_at: Instant::now(),
            })
            .map_err(|_| anyhow::anyhow!("engine scheduler shut down"))?;
        Ok(rx)
    }

    /// Queues a single-pass zero-output-token prefill readout request for [`ReadoutSpec::token_ids`]
    /// (and optional Layer-39 normalized hidden state) through the continuous-batching scheduler.
    ///
    /// # Errors
    ///
    /// Fails if `prompt_tokens` or `spec.token_ids` is empty, if the prompt exceeds the context
    /// window, or if the engine scheduler has shut down.
    pub fn submit_readout(
        &self,
        mut req: GenerationRequest,
        spec: ReadoutSpec,
    ) -> Result<flume::Receiver<std::result::Result<ReadoutOutput, String>>> {
        ensure!(
            !req.prompt_tokens.is_empty(),
            "decision readout requires a non-empty prompt"
        );
        ensure!(
            !spec.token_ids.is_empty(),
            "decision readout requires at least one candidate token ID"
        );
        req.max_output_tokens = 0;
        req.temperature = 0.0;
        req.top_p = 1.0;
        req.structured_output = None;
        if let Err(msg) = self.validate_admission_bounds(req.prompt_tokens.len(), 0) {
            self.core.metrics.record_admission_rejection(&msg);
            anyhow::bail!(msg);
        }
        let image_keys = crate::vision::image_span_keys(&req.images);
        let (tx, _unused_stream_rx) = flume::bounded(1);
        let (readout_tx, readout_rx) = flume::bounded(1);
        self.core
            .submit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("engine scheduler shut down"))?
            .send(PendingJob {
                req,
                image_keys,
                tx,
                readout_spec: Some(spec),
                readout_tx: Some(readout_tx),
                stop_token_ids: Vec::new(),
                constraint: None,
                queued_at: Instant::now(),
            })
            .map_err(|_| anyhow::anyhow!("engine scheduler shut down"))?;
        Ok(readout_rx)
    }
}

/// What the deterministic mock backend scripts for one request.
///
/// The two independent request flags (`has_tools`, `thinking_enabled`) collapse into this one
/// answer, so the script builder reads as "what does this request ask for" instead of two bools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockScript {
    /// Thinking steps, then a plain code answer.
    ThinkingAnswer,
    /// Thinking steps, then a DSML tool call round trip.
    ThinkingToolCall,
    /// A plain code answer without reasoning.
    Answer,
    /// A DSML tool call round trip without reasoning.
    ToolCall,
}

impl MockScript {
    /// Reads the two request flags into the script variant they select.
    #[inline]
    fn from_request(req: &GenerationRequest) -> Self {
        match (req.has_tools, req.thinking_enabled) {
            (false, false) => Self::Answer,
            (true, false) => Self::ToolCall,
            (false, true) => Self::ThinkingAnswer,
            (true, true) => Self::ThinkingToolCall,
        }
    }

    /// Reports whether the script opens with `think` reasoning steps.
    #[inline]
    fn thinks(self) -> bool {
        matches!(self, Self::ThinkingAnswer | Self::ThinkingToolCall)
    }

    /// Reports whether the script emits a DSML tool call instead of a plain answer.
    #[inline]
    fn calls_tool(self) -> bool {
        matches!(self, Self::ToolCall | Self::ThinkingToolCall)
    }
}

fn build_coding_agent_chunks(script: MockScript, max_output_tokens: usize) -> VecDeque<String> {
    let mut chunks = VecDeque::new();
    if script.thinks() {
        chunks.push_back("Analyzing the Rust workspace and GB300 SM103 kernel layout. ".into());
        chunks.push_back("Verifying arena allocator lifetimes and zero-copy UVA staging.\n".into());
        chunks.push_back("</think>".into());
    }
    if script.calls_tool() {
        chunks.push_back("I'll inspect the requested file first.".into());
        chunks.push_back("\n\n<｜DSML｜ calls>\n".into());
        chunks.push_back("<｜DSML｜ invoke name=\"read_file\">\n".into());
        chunks.push_back(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">crates/ds-cuda/src/lib.rs</｜DSML｜ parameter>\n"
                .into(),
        );
        chunks.push_back("</｜DSML｜ invoke>\n</｜DSML｜ calls>".into());
    } else {
        let body = [
            "```python\n",
            "def fib(n: int) -> int:\n",
            "    a, b = 0, 1\n",
            "    for _ in range(n):\n",
            "        a, b = b, a + b\n",
            "    return a\n",
            "\n",
            "if __name__ == \"__main__\":\n",
            "    result = fib(10)\n",
            "    assert result == 55, f\"expected 55, got {result}\"\n",
            "    print(f\"COHERENT_PY_OK fib(10)={result}\")\n",
            "```\n",
        ];
        for piece in body {
            if chunks.len() >= max_output_tokens.min(64) {
                break;
            }
            chunks.push_back(piece.to_string());
        }
        while chunks.len() < max_output_tokens.min(64) {
            chunks.push_back("# verified\n".to_string());
        }
    }
    chunks
}

fn effective_output_budget(mode: EngineMode, req: &GenerationRequest) -> usize {
    match mode {
        EngineMode::Mock => {
            let scripted_len = build_coding_agent_chunks(
                MockScript::from_request(req),
                req.max_output_tokens,
            )
            .len();
            scripted_len.min(req.max_output_tokens)
        }
        EngineMode::Gb300Full | EngineMode::Gb300Probe => req.max_output_tokens,
    }
}

/// Cap upfront decode KV-block reservation per admitted sequence (512 blocks = 8,192 tokens)
/// so requests that omit `max_tokens` (defaulting to up to `1M - prompt_len`) or pass huge
/// caps (`131K–256K`) do not hoard >50% of the KV pool at admission and serialize concurrency.
/// Sequences still grow dynamically up to `max_output_tokens` as decode progresses, while
/// strictly respecting peer reservations (`kv.free_blocks() > *reserved_decode_blocks`).
const MAX_UPFRONT_DECODE_RESERVATION_BLOCKS: usize = 512;

#[expect(
    clippy::too_many_arguments,
    reason = "admission owns the waiting/active/KV/slot state machine together; spliting it would only pass the same 8 borrows on"
)]
#[expect(
    clippy::too_many_lines,
    reason = "two passes over the waiting deque (classify, then admit) stay one body so a reject cannot be split from its slot/KV reservation"
)]
fn admit_waiting_sequences(
    waiting: &mut VecDeque<PendingJob>,
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut BTreeSet<usize>,
    reserved_decode_blocks: &mut usize,
    max_batch: usize,
    mode: EngineMode,
    pad_cid: i64,
) {
    // Pass 1: Classify waiting jobs independently of slot/block availability so impossible
    // requests reject immediately and zero-output requests complete without scheduling a
    // decode row (preventing e.g. probe pos=8192 from failing a batch or HOL blocking).
    let mut ready = VecDeque::with_capacity(waiting.len());
    while let Some(job) = waiting.pop_front() {
        if job.is_cancelled() {
            continue;
        }
        if let Err(msg) = validate_admission_bounds(
            mode,
            job.req.prompt_tokens.len(),
            job.req.max_output_tokens,
        ) {
            job.send_error(msg);
            continue;
        }
        if job.req.max_output_tokens == 0 && job.readout_spec.is_none() {
            let _ = job.tx.send(StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: job.req.prompt_tokens.len(),
                cached_tokens: 0,
                output_tokens: 0,
            });
            continue;
        }
        let eff_out = if job.readout_spec.is_some() {
            0
        } else {
            effective_output_budget(mode, &job.req)
        };
        let Some(total_tokens) = job.req.prompt_tokens.len().checked_add(eff_out) else {
            job.send_error(format!(
                "context length overflow: prompt_tokens ({}) + max_output_tokens ({}) overflows usize",
                job.req.prompt_tokens.len(),
                eff_out
            ));
            continue;
        };
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        if total_blocks > kv.num_blocks() {
            job.send_error(format!(
                "KV cache capacity exceeded: request requires {total_blocks} blocks ({total_tokens} tokens) but pool has {} blocks ({} tokens)",
                kv.num_blocks(),
                kv.num_blocks().saturating_mul(KV_BLOCK_TOKENS)
            ));
            continue;
        }
        ready.push_back(job);
    }

    // Pass 2: Bounded admission pass over ready jobs; retain transiently deferred jobs
    // in FIFO order so smaller fitting requests behind a large deferred head can proceed.
    let mut deferred = VecDeque::new();
    while active.len() < max_batch {
        let Some(job) = ready.pop_front() else {
            break;
        };
        if job.is_cancelled() {
            continue;
        }

        let eff_out = if job.readout_spec.is_some() {
            0
        } else {
            effective_output_budget(mode, &job.req)
        };
        let total_tokens = job.req.prompt_tokens.len().saturating_add(eff_out);
        let total_prompt_blocks = job.req.prompt_tokens.len().div_ceil(KV_BLOCK_TOKENS);
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        let decode_blocks_needed = total_blocks.saturating_sub(total_prompt_blocks);
        let decode_blocks_reserved =
            decode_blocks_needed.min(MAX_UPFRONT_DECODE_RESERVATION_BLOCKS);

        let (mut blocks, matched_cached_tokens) =
            kv.match_prefix_with_images(&job.req.prompt_tokens, &job.image_keys);
        let cached_tokens = effective_cached_tokens(mode, matched_cached_tokens);
        let prompt_new_blocks = total_prompt_blocks.saturating_sub(blocks.len());
        let total_new_blocks_needed = prompt_new_blocks.saturating_add(decode_blocks_reserved);
        let available_free_blocks = kv.free_blocks().saturating_sub(*reserved_decode_blocks);

        if total_new_blocks_needed > available_free_blocks {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                job.send_error(format!(
                    "KV cache pool exhausted: request needs {total_new_blocks_needed} new blocks, only {available_free_blocks} available"
                ));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        // Allocate remaining prompt KV blocks; never silently drop alloc_block() == None.
        let mut parent_hash = 0u64;
        let mut alloc_failed = false;
        for b_idx in 0..total_prompt_blocks {
            let start = b_idx * KV_BLOCK_TOKENS;
            let end = (start + KV_BLOCK_TOKENS).min(job.req.prompt_tokens.len());
            let chunk = &job.req.prompt_tokens[start..end];
            let p_hash = if chunk.len() == KV_BLOCK_TOKENS {
                let h = PrefixHash::chain_multimodal(parent_hash, start, chunk, &job.image_keys);
                parent_hash = h.0;
                Some(h)
            } else {
                None
            };
            if b_idx >= blocks.len() {
                if let Some(bid) = kv.alloc_block(p_hash) {
                    blocks.push(bid);
                } else {
                    alloc_failed = true;
                    break;
                }
            }
        }
        if alloc_failed {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                job.send_error("KV cache pool exhausted during admission".to_string());
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        let Some(seq_slot) = free_slots.pop_first() else {
            kv.release_blocks(&blocks);
            deferred.push_back(job);
            break;
        };

        *reserved_decode_blocks += decode_blocks_reserved;
        let last_tok = *job.req.prompt_tokens.first().unwrap_or(&ds41::BOS_TOKEN_ID);
        let scripted = if job.readout_spec.is_none()
            && matches!(mode, EngineMode::Mock | EngineMode::Gb300Probe)
        {
            Some(build_coding_agent_chunks(
                MockScript::from_request(&job.req),
                job.req.max_output_tokens,
            ))
        } else {
            None
        };

        let init_pos = if mode == EngineMode::Gb300Full {
            0
        } else {
            job.req.prompt_tokens.len()
        };
        let seq_rng = seed_sequence_rng(job.req.seed);
        active.push(ActiveSeq {
            pos: init_pos,
            prefill_idx: 0,
            seq_slot,
            engram_hist: [pad_cid; 3],
            last_token: last_tok,
            rng_state: seq_rng,
            req: job.req,
            image_keys: job.image_keys,
            tx: job.tx,
            readout_spec: job.readout_spec,
            readout_tx: job.readout_tx,
            stop_token_ids: job.stop_token_ids,
            kv_blocks: blocks,
            reserved_decode_blocks: decode_blocks_reserved,
            cached_tokens,
            generated: 0,
            queued_at: job.queued_at,
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: scripted,
            encoded_images: Vec::new(),
            images_encoded_done: false,
            prefix_checked: false,
            constraint: job.constraint,
        });
    }

    // Restore deferred jobs ahead of any unexamined ready jobs in FIFO order.
    while let Some(job) = ready.pop_front() {
        deferred.push_back(job);
    }
    *waiting = deferred;
}

fn prune_cancelled_waiting(waiting: &mut VecDeque<PendingJob>) {
    waiting.retain(|job| !job.is_cancelled());
}

/// Read Linux cgroup v2 non-reclaimable memory (`anon + kernel + shmem`) vs `memory.max` and
/// proactively trim `prefix_cache` and `VisionLruCache` if non-reclaimable usage exceeds 75% of
/// the cgroup ceiling, ensuring clean file page cache can never be starved to `CONSTRAINT_MEMCG` OOM.
fn enforce_cgroup_memory_headroom(
    runner: &mut Gb300ModelRunner,
    prefix_bytes: usize,
    vision_bytes: usize,
) {
    #[cfg(target_os = "linux")]
    {
        let Ok(max_txt) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") else {
            return;
        };
        let max_trim = max_txt.trim();
        if max_trim == "max" {
            return;
        }
        let Ok(limit_bytes) = max_trim.parse::<u64>() else {
            return;
        };
        if limit_bytes == 0 {
            return;
        }
        let Ok(stat_txt) = std::fs::read_to_string("/sys/fs/cgroup/memory.stat") else {
            return;
        };
        let mut anon = 0u64;
        let mut kernel = 0u64;
        let mut shmem = 0u64;
        for line in stat_txt.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(k), Some(v)) = (parts.next(), parts.next())
                && let Ok(val) = v.parse::<u64>()
            {
                match k {
                    "anon" => anon = val,
                    "kernel" => kernel = val,
                    "shmem" => shmem = val,
                    _ => {}
                }
            }
        }
        let non_reclaimable = anon.saturating_add(kernel).saturating_add(shmem);
        let threshold = (limit_bytes / 4).saturating_mul(3); // 75% of cgroup memory.max
        if non_reclaimable > threshold {
            let need_reclaim =
                usize::try_from(non_reclaimable - threshold).unwrap_or(usize::MAX).max(512 * 1024 * 1024);
            let target_prefix = prefix_bytes.saturating_sub(need_reclaim);
            let evicted_prefix = runner.evict_prefix_cache_under_pressure(target_prefix);
            let prefix_after = runner.prefix_cache_resident_bytes();
            let reclaimed_prefix = prefix_bytes.saturating_sub(prefix_after);
            let rem_need = need_reclaim.saturating_sub(reclaimed_prefix);
            let evicted_vision = if rem_need > 0 && vision_bytes > 0 {
                let target_vision = vision_bytes.saturating_sub(rem_need);
                runner.evict_vision_cache_under_pressure(target_vision)
            } else {
                0
            };
            if evicted_prefix > 0 || evicted_vision > 0 {
                tracing::warn!(
                    evicted_prefix,
                    evicted_vision,
                    non_reclaimable_gib = format_args!("{:.2}", crate::nums::wide_f64(non_reclaimable) / 1_073_741_824.0),
                    limit_gib = format_args!("{:.2}", crate::nums::wide_f64(limit_bytes) / 1_073_741_824.0),
                    "Cgroup memory pressure guard evicted host caches to preserve Engram page cache"
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (runner, prefix_bytes, vision_bytes);
    }
}

fn record_aborted_seq(
    seq: &ActiveSeq,
    slot_dspark_steps: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_drafts: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_accepted: &[usize; MAX_RUNNER_TOKENS],
    metrics: &EngineMetrics,
) {
    let fin_now = Instant::now();
    let e2e_secs = fin_now.saturating_duration_since(seq.queued_at).as_secs_f64();
    let queue_secs = seq
        .started_at
        .saturating_duration_since(seq.queued_at)
        .as_secs_f64();
    let first_at = seq.first_token_at.unwrap_or(fin_now);
    let prefill_secs = first_at
        .saturating_duration_since(seq.started_at)
        .as_secs_f64();
    let ttft_secs = first_at
        .saturating_duration_since(seq.queued_at)
        .as_secs_f64();
    let decode_secs = fin_now.saturating_duration_since(first_at).as_secs_f64();
    metrics.record_request_finished_live(&RequestCompletion {
        prompt_tokens: seq.req.prompt_tokens.len(),
        cached_tokens: seq.cached_tokens,
        output_tokens: seq.generated,
        max_output_tokens: seq.req.max_output_tokens,
        finish_reason: "abort",
        queue_secs,
        prefill_secs,
        ttft_secs,
        decode_secs,
        e2e_secs,
        dspark_steps: slot_dspark_steps[seq.seq_slot],
        dspark_draft_tokens: slot_dspark_drafts[seq.seq_slot],
        dspark_accepted: slot_dspark_accepted[seq.seq_slot],
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "cancellation cleanup updates active list, KV pool, slots, and abort telemetry"
)]
fn prune_cancelled_active(
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut BTreeSet<usize>,
    reserved_decode_blocks: &mut usize,
    metrics: Option<&EngineMetrics>,
    slot_dspark_steps: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_drafts: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_accepted: &[usize; MAX_RUNNER_TOKENS],
) {
    let mut i = 0usize;
    while i < active.len() {
        if active[i].is_cancelled() {
            let cancelled = active.swap_remove(i);
            if let Some(m) = metrics {
                record_aborted_seq(
                    &cancelled,
                    slot_dspark_steps,
                    slot_dspark_drafts,
                    slot_dspark_accepted,
                    m,
                );
            }
            kv.release_blocks(&cancelled.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(cancelled.reserved_decode_blocks);
            free_slots.insert(cancelled.seq_slot);
        } else {
            i += 1;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "delivery mutates active rows, KV blocks, free slots, stats and metrics in one pass"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one reverse walk over the active rows retires finished sequences and delivers the rest in token order"
)]
fn deliver_step_and_retire(
    active: &mut Vec<ActiveSeq>,
    gpu_tokens: Option<&[u32]>,
    tokenizer: Option<&DeepSeekTokenizer>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut BTreeSet<usize>,
    reserved_decode_blocks: &mut usize,
    stats_tx: Option<&StatsBus>,
    metrics: Option<&EngineMetrics>,
) {
    let now = Instant::now();
    for i in (0..active.len()).rev() {
        if let Some(ref spec) = active[i].readout_spec {
            let prompt_seed = active[i]
                .req
                .prompt_tokens
                .iter()
                .fold(0x811c_9dc5_u64, |acc, &t| {
                    (acc ^ u64::from(t)).wrapping_mul(0x0100_0193)
                });
            let logits: Vec<f32> = spec
                .token_ids
                .iter()
                .enumerate()
                .map(|(k, &tid)| {
                    let h = (prompt_seed ^ u64::from(tid).wrapping_mul(0x9e37_79b9))
                        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let bucket = u32::try_from((h >> 56) & 0xff).unwrap_or(0);
                    let frac = f64::from(bucket) / 255.0;
                    // Deterministic bounded logit in [-1.5, 2.5], slight bump on index 0 for stable tests.
                    let base = -1.5 + 3.5 * frac + if k == 0 { 0.5 } else { 0.0 };
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::as_conversions,
                        reason = "bounded mock logit in [-1.5, 2.5] converts cleanly to f32"
                    )]
                    let v = base as f32;
                    v
                })
                .collect();
            let hidden = if spec.capture_hidden {
                Some(vec![0.0_f32; ds41::HIDDEN_SIZE])
            } else {
                None
            };
            retire_readout_seq(
                active,
                i,
                Ok((logits, hidden)),
                kv,
                free_slots,
                reserved_decode_blocks,
                stats_tx,
                metrics,
                ReadoutCompletionPath::Mock,
            );
            continue;
        }
        let seq = &mut active[i];
        let mut finished_reason: Option<&'static str> = None;
        let mut generated_token = false;

        if let Some(ref mut chunks) = seq.scripted_chunks {
            if let Some(chunk) = chunks.pop_front() {
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                let tid = tokenizer
                    .and_then(|t| t.encode(&chunk).ok())
                    .and_then(|v| v.first().copied())
                    .unwrap_or(100);
                if !seq.req.ignore_eos && seq.stop_token_ids.contains(&tid) {
                    finished_reason = Some("stop");
                } else {
                    seq.last_token = tid;
                    seq.pos += 1;
                    seq.generated += 1;
                    generated_token = true;
                    if seq
                        .tx
                        .send(StreamEvent::Token {
                            token_id: tid,
                            text_override: Some(chunk),
                        })
                        .is_err()
                    {
                        finished_reason = Some("cancelled");
                    }
                    if seq.generated >= seq.req.max_output_tokens {
                        finished_reason = Some("length");
                    }
                }
            } else {
                finished_reason = Some("stop");
            }
        } else if let Some(toks) = gpu_tokens {
            seq.pos += 1;
            if seq.prefill_idx + 1 < seq.req.prompt_tokens.len() {
                // Still prefilling prompt tokens into KV cache
                seq.prefill_idx += 1;
            } else {
                if seq.prefill_idx < seq.req.prompt_tokens.len() {
                    seq.prefill_idx = seq.req.prompt_tokens.len();
                }
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                let next_tok = toks[i];
                seq.last_token = next_tok;
                seq.generated += 1;
                generated_token = true;

                let is_eos = !seq.req.ignore_eos
                    && (next_tok == ds41::EOS_TOKEN_ID || seq.stop_token_ids.contains(&next_tok));
                if is_eos {
                    finished_reason = Some("stop");
                } else {
                    if seq
                        .tx
                        .send(StreamEvent::Token {
                            token_id: next_tok,
                            text_override: None,
                        })
                        .is_err()
                    {
                        finished_reason = Some("cancelled");
                    }
                    if seq.generated >= seq.req.max_output_tokens {
                        finished_reason = Some("length");
                    }
                }
            }
        }

        // Decode-time KV block accounting: when a sequence will continue to a subsequent decode
        // step, ensure physical blocks cover `prompt_tokens.len() + generated`, drawing from
        // its admission reservation without silently dropping `alloc_block() == None`.
        let mut decode_oom = false;
        if generated_token && finished_reason.is_none() {
            let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
            let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
            while seq.kv_blocks.len() < needed_blocks {
                if seq.reserved_decode_blocks > 0 {
                    seq.reserved_decode_blocks -= 1;
                    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
                } else if kv.free_blocks() <= *reserved_decode_blocks {
                    // Never steal a block reserved for another admitted sequence.
                    decode_oom = true;
                    break;
                }
                if let Some(bid) = kv.alloc_block(None) {
                    seq.kv_blocks.push(bid);
                } else {
                    decode_oom = true;
                    break;
                }
            }
        }

        if decode_oom {
            let failed = active.swap_remove(i);
            kv.release_blocks(&failed.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
            free_slots.insert(failed.seq_slot);
            let _ = failed
                .tx
                .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
        } else if let Some(reason) = finished_reason {
            let done = active.swap_remove(i);
            let fin_now = Instant::now();
            let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
            let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
            let queue_secs = done
                .started_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let first_at = done.first_token_at.unwrap_or(fin_now);
            let prefill_secs = first_at
                .saturating_duration_since(done.started_at)
                .as_secs_f64();
            let ttft_secs = first_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let decode_secs = fin_now
                .saturating_duration_since(first_at)
                .as_secs_f64();
            if let Some(m) = metrics {
                m.record_request_finished(&RequestCompletion {
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    max_output_tokens: done.req.max_output_tokens,
                    finish_reason: reason,
                    queue_secs,
                    prefill_secs,
                    ttft_secs,
                    decode_secs,
                    e2e_secs,
                    dspark_steps: 0,
                    dspark_draft_tokens: 0,
                    dspark_accepted: 0,
                });
            }
            if let Some(tx) = stats_tx {
                tx.send(&RequestStats {
                    request_id: done.req.request_id.clone(),
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    elapsed_ms,
                    dspark_steps: 0,
                    dspark_accepted: 0,
                    avg_tok_per_step: 1.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    seed_ms: 0.0,
                });
            }
            kv.release_blocks(&done.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
            free_slots.insert(done.seq_slot);
            let _ = done.tx.send(StreamEvent::Finished {
                finish_reason: reason,
                prompt_tokens: done.req.prompt_tokens.len(),
                cached_tokens: done.cached_tokens,
                output_tokens: done.generated,
            });
        }
    }
}

/// Whether `s` still has images to push through the encoder before its prompt can prefill.
fn needs_image_encode(s: &ActiveSeq) -> bool {
    !s.images_encoded_done && !s.req.images.is_empty()
}

/// The request the image encode parked in the vision arena belongs to: one that is still
/// prefilling, has not finished its images, and carries an image with that content hash.
///
/// `None` when nothing is parked or when that request is gone, in which case the parked encode is
/// an orphan and the scheduler drops it.
///
/// A request with images but no precomputed keys (never built by `submit_inner`, which always
/// derives `image_keys` from the images) counts as the owner of whatever is parked: wrongly
/// keeping a parked encode costs nothing, wrongly dropping one every iteration would never end.
fn parked_encode_owner(active: &[ActiveSeq], parked: Option<[u64; 2]>) -> Option<usize> {
    let key = parked?;
    active.iter().position(|s| {
        seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Prefilling
            && needs_image_encode(s)
            && (s.image_keys.is_empty() || s.image_keys.iter().any(|k| k.hash == key))
    })
}

/// Drops the image encode parked between two slices when the request it belongs to is gone
/// (cancelled, failed, or finished its images another way), so the arena and its pinned staging
/// slot are free again. Nothing of a parked encode runs on the card, so this never waits.
fn drop_orphaned_vision_encode(r: &mut Gb300ModelRunner, active: &[ActiveSeq]) {
    let parked = r.vision_encode_in_flight().map(|(key, _)| key);
    if parked.is_some() && parked_encode_owner(active, parked).is_none() {
        r.abort_vision_encode();
    }
}

/// Which prefilling request gets this prefill-lane turn.
///
/// The base rule is unchanged: the request furthest into its prompt, so shared prefix snapshots
/// reach waiting peers as early as possible (row 0 if nothing is prefilling, which the lane
/// machine never asks for). Sliced image encodes add two rules:
///
/// 1. The prefill turn after an encoder slice goes to the furthest request that needs no
///    encoder, if one is prefilling, so text prefill keeps moving while an image encodes.
/// 2. There is one arena. If the furthest request needs the encoder while another live
///    request's image is parked in it, that owner gets the turn, so a parked encode is finished
///    and never thrown away while its request is alive.
fn pick_prefill_seq(
    active: &[ActiveSeq],
    after_encode_slice: bool,
    parked: Option<[u64; 2]>,
) -> usize {
    let furthest = |skip_encoders: bool| {
        active
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Prefilling
                    && !(skip_encoders && needs_image_encode(s))
            })
            .max_by_key(|(_, s)| s.prefill_idx)
            .map(|(i, _)| i)
    };
    if after_encode_slice && let Some(i) = furthest(true) {
        return i;
    }
    let p_idx = furthest(false).unwrap_or(0);
    if active.get(p_idx).is_some_and(needs_image_encode)
        && let Some(owner) = parked_encode_owner(active, parked)
    {
        return owner;
    }
    p_idx
}

/// Step-trace records of one image-encoder slice: `vision_slice` (host time of the slice, `batch`
/// = `ViT` layers done so far) and, when the slice finished an image, `vision_encode` (card time:
/// the summed synced slices; `batch` = slices, `pos_max` = patches) and `vision_encode_wall`
/// (first slice to last, including the turns other requests took in between).
fn record_vision_trace(
    active: &[ActiveSeq],
    waiting: usize,
    p_idx: usize,
    step: &crate::vision::ImagesStep,
    slice: Duration,
) {
    let prefill_cnt = active
        .iter()
        .filter(|s| seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Prefilling)
        .count();
    let prompt_tokens = active.get(p_idx).map_or(0, |s| s.req.prompt_tokens.len());
    let event = |kind: &'static str, dur: Duration, batch: usize, pos_max: usize| {
        crate::trace_dump::StepTraceEvent {
            dur_us: total_u64(dur.as_micros()),
            kind,
            active: active.len(),
            waiting,
            decode_ready: active.len().saturating_sub(prefill_cnt),
            prefill_ready: prefill_cnt,
            batch,
            pos_max,
            prompt_tokens,
            cached_tokens: 0,
            temps: Vec::new(),
            dspark_synced: 0,
            dspark_emitted: 0,
            dspark_accepted: 0,
            dspark_skip_reason: None,
            draft_us: 0,
            verify_us: 0,
            node1_hbm_free_mib: None,
        }
    };
    crate::trace_dump::record_engine_step(&event("vision_slice", slice, step.layers_done, 0));
    if let Some(st) = step.finished {
        let slices = usize::try_from(st.slices).unwrap_or(usize::MAX);
        crate::trace_dump::record_engine_step(&event("vision_encode", st.gpu, slices, st.patches));
        crate::trace_dump::record_engine_step(&event(
            "vision_encode_wall",
            st.wall,
            slices,
            st.patches,
        ));
    }
}

fn highest_pow2_chunk(rem: usize, max_chunk: usize) -> usize {
    let cap = rem.min(max_chunk);
    if cap == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - cap.leading_zeros())
}

/// Select the next prefill chunk length:
/// - For `rem >= 64` when large-chunk prefill (`max_prefill_chunk >= 64`) is enabled, take the
///   largest multiple of 64 up to `max_prefill_chunk` (up to `2048`), minimizing cold Grace-C2C
///   expert sweeps while `forward_real_prefill_large` runs dense/attention ops in pre-warmed
///   power-of-2 strips `<= 512`.
/// - For `rem < 64` (short prompts / final tails), stay on the warm `B <= 16` CUDA-Graph path!
fn choose_prefill_chunk(rem: usize, max_prefill_chunk: usize) -> usize {
    if rem >= 64 && max_prefill_chunk >= 64 {
        rem.min(max_prefill_chunk)
    } else {
        highest_pow2_chunk(rem, max_prefill_chunk.min(16))
    }
}

/// A large prefill chunk at or above this size runs as two halves on two streams
/// (`forward_real_prefill_large`, `k >= 2048`), which costs less per token than a smaller chunk.
const PREFILL_SPLIT_MIN_CHUNK: usize = 2048;

/// `DS_PREFILL_TURN_MAX_TOKENS` (read once; unset or 0 = off): a prompt is processed in turns of about
/// this many tokens, so that a decode step can run between them instead of every stream waiting for the
/// whole prompt. It applies whether or not anything is decoding. See [`choose_prefill_chunk_split`].
fn prefill_turn_max_tokens() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("DS_PREFILL_TURN_MAX_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        if v > 0 {
            tracing::info!(
                turn_max_tokens = v.max(PREFILL_SPLIT_MIN_CHUNK),
                min_chunk = PREFILL_SPLIT_MIN_CHUNK,
                "prefill turn split"
            );
        }
        v
    })
}

/// [`choose_prefill_chunk`] with a turn cap. `turn_max == 0` (or a remainder that fits one turn) gives
/// exactly [`choose_prefill_chunk`]. Otherwise the remainder is cut into `n` near-equal chunks, with
/// `n = min(ceil(rem / turn_max), floor(rem / PREFILL_SPLIT_MIN_CHUNK))`: no chunk is shorter than
/// [`PREFILL_SPLIT_MIN_CHUNK`], so every chunk stays on the two-stream path, and a remainder under twice
/// that size is never split. The plan is recomputed every turn from what is left and from nothing else.
fn choose_prefill_chunk_split(rem: usize, max_prefill_chunk: usize, turn_max: usize) -> usize {
    let base = choose_prefill_chunk(rem, max_prefill_chunk);
    if turn_max == 0 || max_prefill_chunk < 2 * PREFILL_SPLIT_MIN_CHUNK || rem < 2 * PREFILL_SPLIT_MIN_CHUNK {
        return base;
    }
    let cap = turn_max.max(PREFILL_SPLIT_MIN_CHUNK);
    let n = rem.div_ceil(cap).min(rem / PREFILL_SPLIT_MIN_CHUNK);
    if n <= 1 {
        return base;
    }
    rem.div_ceil(n).min(max_prefill_chunk)
}

fn compute_shared_prefix_target(
    seq_idx: usize,
    active: &[ActiveSeq],
    waiting: &VecDeque<PendingJob>,
) -> Option<usize> {
    let seq = &active[seq_idx];
    let cur = seq.prefill_idx;
    let plen = seq.req.prompt_tokens.len();
    if plen < 65 || cur >= plen - 1 {
        return None;
    }
    let mut best_shared: Option<usize> = None;
    for (j, other) in active.iter().enumerate() {
        if j == seq_idx {
            continue;
        }
        let lcp = crate::vision::clamp_outside_image_spans(
            crate::vision::multimodal_common_prefix_len(
                &seq.req.prompt_tokens,
                &seq.image_keys,
                &other.req.prompt_tokens,
                &other.image_keys,
            )
            .min(plen - 1)
            .min(other.req.prompt_tokens.len().saturating_sub(1)),
            &seq.image_keys,
        );
        if lcp >= 64 && lcp > cur && other.prefill_idx < lcp {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    for job in waiting {
        let lcp = crate::vision::clamp_outside_image_spans(
            crate::vision::multimodal_common_prefix_len(
                &seq.req.prompt_tokens,
                &seq.image_keys,
                &job.req.prompt_tokens,
                &job.image_keys,
            )
            .min(plen - 1)
            .min(job.req.prompt_tokens.len().saturating_sub(1)),
            &seq.image_keys,
        );
        if lcp >= 64 && lcp > cur {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    let default_target = crate::vision::clamp_outside_image_spans(plen - 1, &seq.image_keys);
    let newly_prefilled = default_target.saturating_sub(seq.cached_tokens);
    best_shared.or_else(|| {
        (default_target >= 64 && default_target > cur && (seq.cached_tokens == 0 || newly_prefilled >= 256))
            .then_some(default_target)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadoutCompletionPath {
    Live,
    Mock,
}

#[expect(
    clippy::too_many_arguments,
    reason = "retiring a readout sequence updates active list, KV pool, free slots, stats bus, and metrics together"
)]
fn retire_readout_seq(
    active: &mut Vec<ActiveSeq>,
    idx: usize,
    readout_res: std::result::Result<(Vec<f32>, Option<Vec<f32>>), String>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut BTreeSet<usize>,
    reserved_decode_blocks: &mut usize,
    stats_tx: Option<&StatsBus>,
    metrics: Option<&EngineMetrics>,
    path: ReadoutCompletionPath,
) {
    let done = active.swap_remove(idx);
    let fin_now = Instant::now();
    let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
    let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
    let queue_secs = done
        .started_at
        .saturating_duration_since(done.queued_at)
        .as_secs_f64();
    let prefill_secs = fin_now.saturating_duration_since(done.started_at).as_secs_f64();
    let ttft_secs = e2e_secs;
    let finish_reason = if readout_res.is_ok() { "stop" } else { "error" };
    let prompt_tokens = done.req.prompt_tokens.len();
    let cached_tokens = done.cached_tokens;

    if let Some(m) = metrics {
        let comp = RequestCompletion {
            prompt_tokens,
            cached_tokens,
            output_tokens: 0,
            max_output_tokens: 0,
            finish_reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs: 0.0,
            e2e_secs,
            dspark_steps: 0,
            dspark_draft_tokens: 0,
            dspark_accepted: 0,
        };
        match path {
            ReadoutCompletionPath::Live => m.record_request_finished_live(&comp),
            ReadoutCompletionPath::Mock => m.record_request_finished(&comp),
        }
    }
    if let Some(tx) = stats_tx {
        tx.send(&RequestStats {
            request_id: done.req.request_id.clone(),
            prompt_tokens,
            cached_tokens,
            output_tokens: 0,
            finish_reason,
            elapsed_ms,
            dspark_steps: 0,
            dspark_accepted: 0,
            avg_tok_per_step: 1.0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            seed_ms: 0.0,
        });
    }
    kv.release_blocks(&done.kv_blocks);
    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
    free_slots.insert(done.seq_slot);

    if let Some(rtx) = done.readout_tx {
        let payload = readout_res.map(|(token_logits, hidden_state)| ReadoutOutput {
            token_logits,
            hidden_state,
            prompt_tokens,
            cached_tokens,
        });
        let _ = rtx.send(payload);
    }
}

/// Whether a structured-output grammar reached its terminal accepting state on this step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrammarStop {
    /// Grammar is absent or still accepting further tokens.
    Continue,
    /// Grammar reached [`crate::structured::ConstraintPhase::Done`] on the last emitted token;
    /// retire immediately with `finish_reason = "stop"` without fabricating a synthetic EOS token.
    Complete,
}

#[expect(
    clippy::too_many_arguments,
    reason = "retirement mutates active rows, KV blocks, free slots and stats in one pass by design"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one pass publishes the verified tokens and retires/finishes the rows they belong to"
)]
fn emit_gb300_tokens_and_retire(
    active: &mut Vec<ActiveSeq>,
    idx: usize,
    emitted_tokens: &[u32],
    grammar_stop: GrammarStop,
    kv: &mut PagedKvAllocator,
    free_slots: &mut BTreeSet<usize>,
    reserved_decode_blocks: &mut usize,
    slot_dspark_steps: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_drafts: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_accepted: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_us: &[[u64; 3]; MAX_RUNNER_TOKENS],
    stats_tx: &StatsBus,
    metrics: &EngineMetrics,
) {
    let now = Instant::now();
    let seq = &mut active[idx];
    if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
        seq.prompt_stats_sent = true;
        let _ = seq.tx.send(StreamEvent::PromptStats {
            prompt_tokens: seq.req.prompt_tokens.len(),
            cached_tokens: seq.cached_tokens,
        });
    }
    if !emitted_tokens.is_empty() {
        if let Some(prev) = seq.last_token_at {
            let step_dt = now.saturating_duration_since(prev).as_secs_f64();
            let per_tok_dt = step_dt / size_f64(emitted_tokens.len());
            for _ in 0..emitted_tokens.len() {
                metrics.itl_seconds.observe(per_tok_dt);
            }
        } else {
            seq.first_token_at = Some(now);
        }
        seq.last_token_at = Some(now);
    }
    let mut finished_reason: Option<&'static str> = None;
    let mut generated_any = false;
    let mut step_generated = 0usize;
    let last_i = emitted_tokens.len().saturating_sub(1);
    for (ti, &next_tok) in emitted_tokens.iter().enumerate() {
        seq.last_token = next_tok;
        seq.generated += 1;
        step_generated += 1;
        generated_any = true;
        let is_eos = !seq.req.ignore_eos
            && (next_tok == ds41::EOS_TOKEN_ID || seq.stop_token_ids.contains(&next_tok));
        if is_eos {
            finished_reason = Some("stop");
            break;
        }
        if seq
            .tx
            .send(StreamEvent::Token {
                token_id: next_tok,
                text_override: None,
            })
            .is_err()
        {
            finished_reason = Some("cancelled");
            break;
        }
        if ti == last_i && grammar_stop == GrammarStop::Complete {
            finished_reason = Some("stop");
            break;
        }
        if seq.generated >= seq.req.max_output_tokens {
            finished_reason = Some("length");
            break;
        }
    }
    metrics.add_generation_tokens(step_generated);

    let mut decode_oom = false;
    if generated_any && finished_reason.is_none() {
        let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
        let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
        while seq.kv_blocks.len() < needed_blocks {
            if seq.reserved_decode_blocks > 0 {
                seq.reserved_decode_blocks -= 1;
                *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
            } else if kv.free_blocks() <= *reserved_decode_blocks {
                // Never steal a block reserved for another admitted sequence.
                decode_oom = true;
                break;
            }
            if let Some(bid) = kv.alloc_block(None) {
                seq.kv_blocks.push(bid);
            } else {
                decode_oom = true;
                break;
            }
        }
    }

    if decode_oom {
        let failed = active.swap_remove(idx);
        record_aborted_seq(
            &failed,
            slot_dspark_steps,
            slot_dspark_drafts,
            slot_dspark_accepted,
            metrics,
        );
        kv.release_blocks(&failed.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
        free_slots.insert(failed.seq_slot);
        let _ = failed
            .tx
            .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
    } else if let Some(reason) = finished_reason {
        let done = active.swap_remove(idx);
        let fin_now = Instant::now();
        let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
        let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
        let queue_secs = done
            .started_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let first_at = done.first_token_at.unwrap_or(fin_now);
        let prefill_secs = first_at
            .saturating_duration_since(done.started_at)
            .as_secs_f64();
        let ttft_secs = first_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let decode_secs = fin_now
            .saturating_duration_since(first_at)
            .as_secs_f64();
        let ds_steps = slot_dspark_steps[done.seq_slot];
        let ds_acc = slot_dspark_accepted[done.seq_slot];
        let ds_draft_tokens = slot_dspark_drafts[done.seq_slot];
        metrics.record_request_finished_live(&RequestCompletion {
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            max_output_tokens: done.req.max_output_tokens,
            finish_reason: reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs,
            e2e_secs,
            dspark_steps: ds_steps,
            dspark_draft_tokens: ds_draft_tokens,
            dspark_accepted: ds_acc,
        });
        let (avg_tok_per_step, draft_ms, verify_ms, seed_ms) = if ds_steps > 0 {
            let us = slot_dspark_us[done.seq_slot];
            let denom = size_f64(ds_steps) * 1000.0;
            (
                size_f64(ds_steps + ds_acc) / size_f64(ds_steps),
                wide_f64(us[0]) / denom,
                wide_f64(us[1]) / denom,
                wide_f64(us[2]) / denom,
            )
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        if ds_steps > 0 {
            info!(
                request_id = %done.req.request_id,
                dspark_steps = ds_steps,
                dspark_accepted = ds_acc,
                avg_tok_per_step = format!("{avg_tok_per_step:.2}"),
                draft_ms = format!("{draft_ms:.2}"),
                verify_ms = format!("{verify_ms:.2}"),
                seed_ms = format!("{seed_ms:.2}"),
                cached_tokens = done.cached_tokens,
                "DSpark-5 speculative decode stats"
            );
        }
        stats_tx.send(&RequestStats {
            request_id: done.req.request_id.clone(),
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            elapsed_ms,
            dspark_steps: ds_steps,
            dspark_accepted: ds_acc,
            avg_tok_per_step,
            draft_ms,
            verify_ms,
            seed_ms,
        });
        kv.release_blocks(&done.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
        free_slots.insert(done.seq_slot);
        let _ = done.tx.send(StreamEvent::Finished {
            finish_reason: reason,
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn available_output_tokens_is_the_only_output_limit() {
        // The whole native window is available to a prompt-less request: no magic default cap.
        assert_eq!(
            available_output_tokens(EngineMode::Gb300Full, 0),
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        );
        assert_eq!(
            available_output_tokens(EngineMode::Gb300Probe, 1_048_576 - 131_072),
            131_072
        );
        // A prompt that fills (or somehow exceeds) the window leaves nothing and saturates to 0.
        assert_eq!(available_output_tokens(EngineMode::Gb300Full, 1_048_576), 0);
        assert_eq!(available_output_tokens(EngineMode::Gb300Full, 1_048_577), 0);
        // Mock allocates no KV buffers; its scripted completion is bounted by the script.
        assert_eq!(available_output_tokens(EngineMode::Mock, 999_999), usize::MAX);
    }

    #[test]
    fn effective_cached_tokens_is_zero_for_gb300_full_and_matches_in_mock() {
        assert_eq!(effective_cached_tokens(EngineMode::Gb300Full, 64), 0);
        assert_eq!(effective_cached_tokens(EngineMode::Mock, 64), 64);

        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let shared_prompt: Vec<u32> = (10..50).collect(); // 40 tokens -> 2 full blocks (32 tokens)

        let rx1 = engine
            .submit(GenerationRequest {
                request_id: "r1".into(),
                prompt_tokens: shared_prompt.clone(),
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            })
            .unwrap();
        let mut cached1 = None;
        while let Ok(ev) = rx1.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached1 = Some(cached_tokens);
            }
        }
        assert_eq!(cached1, Some(0));

        let rx2 = engine
            .submit(GenerationRequest {
                request_id: "r2".into(),
                prompt_tokens: shared_prompt,
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            })
            .unwrap();
        let mut cached2 = None;
        while let Ok(ev) = rx2.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached2 = Some(cached_tokens);
            }
        }
        assert_eq!(cached2, Some(32));
    }

    #[test]
    fn scheduler_prunes_cancelled_waiting_and_active_reclaiming_slots_and_kv() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new(); // saturated (0 free slots)
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut reserved_decode_blocks = 1usize;

        // Active sequence currently in prefill (prefill_idx=0 of 4 prompt tokens) holding slot 0 and 2 KV blocks.
        let b0 = kv.alloc_block(None).unwrap();
        let b1 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 6);
        let (active_tx, active_rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "active-prefill".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            },
            tx: active_tx,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            kv_blocks: vec![b0, b1],
            reserved_decode_blocks: 1,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 0,
            engram_hist: [2; 3],
            pos: 0,
            generated: 0,
            last_token: 1,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            images_encoded_done: false,
            prefix_checked: false,
            image_keys: Vec::new(),

            constraint: None,
        }];

        // Queue two waiting requests while batch is saturated; drop the first waiting receiver.
        let (wait_drop_tx, wait_drop_rx) = flume::unbounded();
        let (wait_live_tx, _wait_live_rx) = flume::unbounded();
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "wait-dropped".into(),
                prompt_tokens: vec![10; 32],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            },
            tx: wait_drop_tx,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            image_keys: Vec::new(),
            constraint: None,
            queued_at: Instant::now(),
        });
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "wait-live".into(),
                prompt_tokens: vec![20; 16],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            },
            tx: wait_live_tx,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            image_keys: Vec::new(),
            constraint: None,
            queued_at: Instant::now(),
        });

        drop(wait_drop_rx);
        prune_cancelled_waiting(&mut waiting);
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "wait-live");

        // Now drop the active prefilling request and verify slot + KV blocks + reservations are reclaimed immediately.
        drop(active_rx);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
        );
        assert!(active.is_empty());
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(kv.free_blocks(), 8);
        assert_eq!(reserved_decode_blocks, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "two-sequence retirement test builds both ActiveSeq fixtures inline"
    )]
    fn deliver_step_and_retire_preserves_token_index_when_first_row_finishes() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new();
        let mut reserved_decode_blocks = 0usize;
        let (tx_a, rx_a) = flume::unbounded();
        let (tx_b, rx_b) = flume::unbounded();
        let ba = kv.alloc_block(None).unwrap();
        let bb = kv.alloc_block(None).unwrap();

        let mut active = vec![
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "A".into(),
                    prompt_tokens: vec![10],
                    max_output_tokens: 1, // finishes on this step!
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                },
                tx: tx_a,
                readout_spec: None,
                readout_tx: None,
                stop_token_ids: Vec::new(),
                kv_blocks: vec![ba],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 0,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 10,
            rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),
            images_encoded_done: false,
            prefix_checked: false,
            image_keys: Vec::new(),

            constraint: None,
            },
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "B".into(),
                    prompt_tokens: vec![20],
                    max_output_tokens: 2, // continues after this step
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                },
                tx: tx_b,
                readout_spec: None,
                readout_tx: None,
                stop_token_ids: Vec::new(),
                kv_blocks: vec![bb],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 1,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 20,
            rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),
            images_encoded_done: false,
            prefix_checked: false,
            image_keys: Vec::new(),

            constraint: None,
            },
        ];

        // Distinct sampled tokens: row 0 (A) -> 111, row 1 (B) -> 222.
        deliver_step_and_retire(
            &mut active,
            Some(&[111, 222]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        match rx_a.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => assert_eq!(token_id, 111),
            other => panic!("expected token 111 for A, got {other:?}"),
        }
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Finished { .. }));

        match rx_b.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => {
                assert_eq!(token_id, 222, "B must receive its own token 222, not A's token 111");
            }
            other => panic!("expected token 222 for B, got {other:?}"),
        }
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].last_token, 222);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn admission_bounds_enforce_1m_and_overflow_for_real_engines_and_preserve_mock() {
        for mode in [EngineMode::Gb300Full, EngineMode::Gb300Probe] {
            assert_eq!(actual_max_context_tokens(mode), Some(1_048_576));
            // Real coding-agent workload (11,272 prompt + 131,072 output = 142,344) and 500k+/1M boundaries allowed
            assert!(validate_admission_bounds(mode, 11_272, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 500_000, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_575, 0).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_576, 0).is_ok());
            assert!(validate_admission_bounds(mode, 524_288, 524_288).is_ok());

            let err_over = validate_admission_bounds(mode, 1_048_577, 0).unwrap_err();
            assert!(err_over.contains("1048576"));

            let err_gen = validate_admission_bounds(mode, 524_289, 524_288).unwrap_err();
            assert!(err_gen.contains("1048577"));

            let err_ovf = validate_admission_bounds(mode, 16, usize::MAX).unwrap_err();
            assert!(err_ovf.contains("overflow"));
        }

        // Mock mode preserves unconstrained admission bounds (no GPU KV buffers).
        assert_eq!(actual_max_context_tokens(EngineMode::Mock), None);
        assert!(validate_admission_bounds(EngineMode::Mock, 2_000_000, 4_096).is_ok());
        assert!(validate_admission_bounds(EngineMode::Mock, 16, usize::MAX).is_ok());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the test drives one whole allocator-exhaustion scenario in order, mirroring the SchedulerLane.tla transition seqence"
    )]
    fn allocator_exhaustion_defers_rejects_impossible_and_reclaims_decode_blocks() {
        // Pool with 4 blocks (64 tokens total), batch capacity 2.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: BTreeSet<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![7; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                    },
                    tx,
                    readout_spec: None,
                    readout_tx: None,
                    stop_token_ids: Vec::new(),
                    image_keys: Vec::new(),
                    constraint: None,
                    queued_at: Instant::now(),
                },
                rx,
            )
        };

        // 1. Impossible request (needs 5 blocks > 4-block pool) must be rejected immediately
        // without deadlocking the queue.
        let (job_too_big, rx_too_big) = make_job("too-big", 65, 1);
        // 2. Request A: prompt=16 (1 block) + max_out=32 (2 decode blocks reserved) = 3 blocks total.
        let (job_a, rx_a) = make_job("A", 16, 32);
        // 3. Request B: prompt=16 (1 block) + max_out=16 (1 decode block reserved) = 2 blocks total.
        // Together A+B need 5 blocks > 4, so B must be deferred (not admitted with missing blocks!).
        let (job_b, rx_b) = make_job("B", 16, 16);

        waiting.push_back(job_too_big);
        waiting.push_back(job_a);
        waiting.push_back(job_b);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );

        // too-big rejected immediately; A admitted (1 prompt block allocated, 2 reserved); B deferred.
        assert!(matches!(rx_too_big.try_recv().unwrap(), StreamEvent::Error(_)));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "A");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 2);
        assert_eq!(reserved_decode_blocks, 2);
        assert_eq!(kv.free_blocks(), 3); // 1 allocated to A, 3 still free (2 reserved for A)
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B");
        assert!(rx_b.try_recv().is_err(), "B must remain deferred, not errored");

        // Advance A through its 16-token prefill into decode step 1 (prompt_len=16 + generated=1 = 17 tokens -> 2 blocks).
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[42]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Token { token_id: 42, .. }));
        assert_eq!(active[0].kv_blocks.len(), 2, "decode step crossing block boundary allocates 2nd block");
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);
        assert_eq!(kv.free_blocks(), 2);

        // Cancel A mid-decode: verify all allocated blocks, unused reservations, and slot reclaim,
        // allowing deferred B to be admitted cleanly.
        drop(rx_a);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
        );
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );
        assert!(waiting.is_empty());
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);

        // Finish B early (EOS) and verify full reclaim.
        active[0].req.ignore_eos = false;
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[ds41::EOS_TOKEN_ID]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );
        assert!(matches!(rx_b.try_recv().unwrap(), StreamEvent::Finished { finish_reason: "stop", .. }));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);
    }

    #[test]
    fn decode_pool_exhaustion_emits_error_and_reclaims_instead_of_skipping_block() {
        // Pool with 1 block total; active seq holds that 1 block without decode reservation.
        let mut kv = PagedKvAllocator::new(1);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new();
        let mut reserved_decode_blocks = 0usize;
        let b0 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 0);

        let (tx, rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "oom-decode".into(),
                prompt_tokens: vec![5; 16],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            },
            tx,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            kv_blocks: vec![b0],
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 15,
            engram_hist: [2; 3],
            pos: 15,
            generated: 0,
            last_token: 5,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            images_encoded_done: false,
            prefix_checked: false,
            image_keys: Vec::new(),

            constraint: None,
        }];

        deliver_step_and_retire(
            &mut active,
            Some(&[99]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Token { token_id: 99, .. }));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 1);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn zero_output_8192_probe_completes_without_scheduling_or_failing_live_peer() {
        let mut kv = PagedKvAllocator::new(600);
        let mut free_slots: BTreeSet<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let (tx_zero, rx_zero) = flume::unbounded();
        let (tx_peer, _rx_peer) = flume::unbounded();
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "probe-8192-zero".into(),
                prompt_tokens: vec![3; 8_192],
                max_output_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            },
            tx: tx_zero,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            image_keys: Vec::new(),
            constraint: None,
            queued_at: Instant::now(),
        });
        waiting.push_back(PendingJob {
            req: GenerationRequest {
                request_id: "live-peer".into(),
                prompt_tokens: vec![4; 32],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            },
            tx: tx_peer,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            image_keys: Vec::new(),
            constraint: None,
            queued_at: Instant::now(),
        });

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Probe,
            2,
        );

        assert!(matches!(
            rx_zero.try_recv().unwrap(),
            StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: 8_192,
                output_tokens: 0,
                ..
            }
        ));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "live-peer");
        assert!(active[0].pos < GB300_ACTUAL_MAX_CONTEXT_TOKENS);
    }

    #[test]
    fn deferred_queue_head_does_not_block_impossible_rejection_or_smaller_fitting_job() {
        // Pool with 4 blocks (64 tokens), batch capacity 3.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: BTreeSet<usize> = (0..3).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![9; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                    },
                    tx,
                    readout_spec: None,
                    readout_tx: None,
                    stop_token_ids: Vec::new(),
                    image_keys: Vec::new(),
                    constraint: None,
                    queued_at: Instant::now(),
                },
                rx,
            )
        };

        // A holds 2 blocks (1 prompt + 1 decode), leaving 2 blocks free.
        let (job_a, _rx_a) = make_job("A", 16, 16);
        // B needs 3 blocks -> must be deferred (2 free < 3).
        let (job_b, rx_b) = make_job("B-deferred", 16, 32);
        // C needs 5 blocks (> 4 pool total) -> must be rejected immediately despite B ahead of it.
        let (job_c, rx_c) = make_job("C-impossible", 65, 1);
        // D needs 2 blocks -> fits in remaining 2 free blocks despite B deferred ahead of it!
        let (job_d, _rx_d) = make_job("D-small", 16, 16);

        waiting.push_back(job_a);
        waiting.push_back(job_b);
        waiting.push_back(job_c);
        waiting.push_back(job_d);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            3,
            EngineMode::Gb300Full,
            2,
        );

        assert!(matches!(rx_c.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(rx_b.try_recv().is_err(), "B must remain deferred");
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B-deferred");
        let active_ids: Vec<&str> = active.iter().map(|s| s.req.request_id.as_str()).collect();
        assert_eq!(active_ids, vec!["A", "D-small"]);
    }

    #[test]
    fn uncapped_max_tokens_requests_admit_concurrently_without_serializing_pool() {
        // Production-scale pool (128,250 blocks = 2.05M tokens): 4 concurrent requests each
        // requesting full remaining 1M context (~1,000,000 max_output_tokens) must ALL admit
        // simultaneously instead of serializing at running=1, waiting=3.
        let mut kv = PagedKvAllocator::new(128_250);
        let mut free_slots: BTreeSet<usize> = (0..16).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let mut _rxs = Vec::with_capacity(4);
        for i in 0..4 {
            let (tx, rx) = flume::unbounded();
            _rxs.push(rx);
            let prompt_len = 32_768;
            waiting.push_back(PendingJob {
                req: GenerationRequest {
                    request_id: format!("uncapped-{i}"),
                    prompt_tokens: vec![100 + i; prompt_len],
                    max_output_tokens: GB300_ACTUAL_MAX_CONTEXT_TOKENS - prompt_len,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: true,
                    images: Vec::new(),
                    structured_output: None,
                },
                tx,
                readout_spec: None,
                readout_tx: None,
                stop_token_ids: Vec::new(),
                image_keys: Vec::new(),
                constraint: None,
                queued_at: Instant::now(),
            });
        }

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            16,
            EngineMode::Gb300Full,
            2,
        );

        assert_eq!(active.len(), 4, "all 4 uncapped requests must admit concurrently");
        assert!(waiting.is_empty(), "none should remain jammed in waiting");
        assert_eq!(
            reserved_decode_blocks,
            4 * MAX_UPFRONT_DECODE_RESERVATION_BLOCKS
        );
        assert!(kv.free_blocks() >= reserved_decode_blocks);
    }

    #[test]
    fn dynamic_decode_growth_respects_peer_reserved_decode_blocks() {
        // Pool with 3 blocks total:
        // - Seq A holds 1 prompt block and has 0 remaining upfront decode reservation.
        // - Seq B holds 1 prompt block and has 1 reserved decode block.
        // Remaining free_blocks = 1 == reserved_decode_blocks, so Seq A must NOT steal Seq B's
        // reserved block when growing to a 2nd block.
        let mut kv = PagedKvAllocator::new(3);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new();
        let mut reserved_decode_blocks = 1usize;
        let ba = kv.alloc_block(None).unwrap();
        let bb = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 1);

        let (tx_a, rx_a) = flume::unbounded();
        let (tx_b, _rx_b) = flume::unbounded();
        // Place `B-reserved` at index 0 and `A-overflow` at index 1 so `deliver_step_and_retire`
        // (which iterates in reverse) visits `A-overflow` FIRST while `kv.free_blocks() == 1 ==
        // reserved_decode_blocks`. If the peer-reservation guard were missing, `A-overflow` would
        // steal `B-reserved`'s block and break `B-reserved`.
        let mut active = vec![
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "B-reserved".into(),
                    prompt_tokens: vec![6; 16],
                    max_output_tokens: 16,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                    has_tools: false,
                    thinking_enabled: false,
                    images: Vec::new(),
                    structured_output: None,
                },
                image_keys: Vec::new(),
                tx: tx_b,
                readout_spec: None,
                readout_tx: None,
                stop_token_ids: Vec::new(),
                kv_blocks: vec![bb],
                reserved_decode_blocks: 1,
                cached_tokens: 0,
                seq_slot: 1,
                prefill_idx: 16,
                engram_hist: [2, 2, 2],
                pos: 16,
                generated: 0,
                last_token: 6,
                rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: true,
                scripted_chunks: None,
                encoded_images: Vec::new(),
                images_encoded_done: true,
                prefix_checked: true,
                constraint: None,
            },
            ActiveSeq {
                req: GenerationRequest {
                    request_id: "A-overflow".into(),
                    prompt_tokens: vec![5; 16],
                    max_output_tokens: 100,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: true,
                    has_tools: false,
                    thinking_enabled: false,
                    images: Vec::new(),
                    structured_output: None,
                },
                image_keys: Vec::new(),
                tx: tx_a,
                readout_spec: None,
                readout_tx: None,
                stop_token_ids: Vec::new(),
                kv_blocks: vec![ba],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 0,
                prefill_idx: 16,
                engram_hist: [2, 2, 2],
                pos: 16,
                generated: 0,
                last_token: 5,
                rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: true,
                scripted_chunks: None,
                encoded_images: Vec::new(),
                images_encoded_done: true,
                prefix_checked: true,
                constraint: None,
            },
        ];

        deliver_step_and_retire(
            &mut active,
            Some(&[43, 42]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        assert!(
            matches!(rx_a.try_recv(), Ok(StreamEvent::Token { .. })),
            "token emitted before OOM check"
        );
        assert!(
            matches!(rx_a.try_recv(), Ok(StreamEvent::Error(_))),
            "Seq A must abort cleanly instead of stealing Seq B's reserved block"
        );
        // Seq A ran first, hit the peer-reservation guard, and released `ba`; Seq B then ran and
        // consumed its own reserved block cleanly!
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B-reserved");
        assert_eq!(active[0].kv_blocks.len(), 2);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(kv.free_blocks(), 1);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn min_slot_allocator_returns_hot_slots_after_high_concurrency_burst() {
        // After a C=64 burst where high slots finish last, subsequent low-concurrency admissions
        // must still receive slots 0..8 (the 262K GDDR7 hot KV tier).
        let mut free_slots: BTreeSet<usize> = (0..64).collect();
        let mut allocated = Vec::new();
        for _ in 0..64 {
            allocated.push(free_slots.pop_first().unwrap());
        }
        assert!(free_slots.is_empty());
        // Retire in reverse order (slots 63, 62, ..., 0 — worst case for LIFO).
        for slot in allocated.into_iter().rev() {
            free_slots.insert(slot);
        }
        let next_four: Vec<usize> = (0..4).map(|_| free_slots.pop_first().unwrap()).collect();
        assert_eq!(next_four, vec![0, 1, 2, 3]);
    }

    #[test]
    fn mock_submit_completes_with_usize_max_output_budget() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let rx = engine
            .submit(GenerationRequest {
                request_id: "mock-max".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: usize::MAX,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
            })
            .expect("mock submit must accept usize::MAX");

        let mut finished = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Error(e) => panic!("mock must not error on usize::MAX: {e}"),
                StreamEvent::Finished { output_tokens, .. } => {
                    assert!(output_tokens > 0 && output_tokens <= 64);
                    finished = true;
                }
                StreamEvent::PromptStats { .. } | StreamEvent::Token { .. } => {}
            }
        }
        assert!(finished);
    }

    #[test]
    fn highest_pow2_chunk_supports_large_prefill_and_small_decode() {
        assert_eq!(highest_pow2_chunk(0, 512), 0);
        assert_eq!(highest_pow2_chunk(1, 512), 1);
        assert_eq!(highest_pow2_chunk(15, 512), 8);
        assert_eq!(highest_pow2_chunk(16, 512), 16);
        assert_eq!(highest_pow2_chunk(31, 512), 16);
        assert_eq!(highest_pow2_chunk(32, 512), 32);
        assert_eq!(highest_pow2_chunk(255, 512), 128);
        assert_eq!(highest_pow2_chunk(256, 512), 256);
        assert_eq!(highest_pow2_chunk(511, 512), 256);
        assert_eq!(highest_pow2_chunk(512, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 16), 16);

        assert_eq!(choose_prefill_chunk(58, 2048), 16);
        assert_eq!(choose_prefill_chunk(63, 2048), 16);
        assert_eq!(choose_prefill_chunk(64, 2048), 64);
        assert_eq!(choose_prefill_chunk(1751, 2048), 1751);
        assert_eq!(choose_prefill_chunk(3799, 2048), 2048);
        assert_eq!(choose_prefill_chunk(63200, 2048), 2048);
        assert_eq!(choose_prefill_chunk(3799, 4096), 3799);
        assert_eq!(choose_prefill_chunk(63200, 4096), 4096);
        assert_eq!(choose_prefill_chunk(63200, 8192), 8192);
        assert_eq!(choose_prefill_chunk(15667, 8192), 8192);
        assert_eq!(choose_prefill_chunk(3799, 16), 16);
    }

    #[test]
    fn prefill_turn_split_keeps_whole_chunks_unless_asked_and_never_goes_under_the_two_stream_size() {
        // Off, or a remainder that cannot be cut into two chunks of 2,048: exactly today's chunk.
        for rem in [1usize, 15, 63, 64, 1751, 2048, 4095, 4096, 8192, 12_254, 63_200] {
            assert_eq!(choose_prefill_chunk_split(rem, 8192, 0), choose_prefill_chunk(rem, 8192));
        }
        for turn_max in [1usize, 1024, 2048, 3072, 4096] {
            for rem in [1usize, 63, 64, 1751, 2048, 4095] {
                assert_eq!(choose_prefill_chunk_split(rem, 8192, turn_max), choose_prefill_chunk(rem, 8192));
            }
            // A scratch too small for two such chunks is left alone.
            assert_eq!(choose_prefill_chunk_split(63_200, 2048, turn_max), 2048);
        }
        assert_eq!(choose_prefill_chunk_split(4096, 8192, 2048), 2048);
        assert_eq!(choose_prefill_chunk_split(12_254, 8192, 2048), 2451); // 5 chunks
        assert_eq!(choose_prefill_chunk_split(12_254, 8192, 4096), 4085); // 3 chunks
        assert_eq!(choose_prefill_chunk_split(6000, 8192, 4096), 3000);
        assert_eq!(choose_prefill_chunk_split(6000, 8192, 1024), 3000); // a cap under 2,048 acts as 2,048
        // Following the plan turn by turn consumes the whole remainder in chunks of 2,048..=turn_max
        // (or under 4,096 when the cap is 2,048), and never more turns than ceil(rem / 2048).
        for turn_max in [2048usize, 3072, 4096, 6000] {
            for rem0 in (4096usize..40_000).step_by(487) {
                let (mut rem, mut turns) = (rem0, 0);
                while rem > 0 {
                    let k = choose_prefill_chunk_split(rem, 8192, turn_max);
                    assert!(k >= 2048 && k <= rem, "rem0={rem0} turn_max={turn_max} rem={rem} k={k}");
                    assert!(k <= turn_max.max(4095), "rem0={rem0} turn_max={turn_max} rem={rem} k={k}");
                    rem -= k;
                    turns += 1;
                }
                assert!(turns <= rem0.div_ceil(2048));
            }
        }
    }

    #[test]
    fn everystate_conform_expert_hot_swap_trace() {
        use std::io::Write as _;

        // Verify the exact pointer-patch-before-DMA + lazy spare UVA packing + commit protocol
        // against `specs/ExpertHotSwap.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":true,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[1,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[3,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","hbm","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,true,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[4,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[4,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","uva","hbm"],"gpuPtrSlot":[3,2,1,1],"hbmMask":[false,true,false,true],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-expert-hot-swap-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn everystate_conform_idle_warmup_trace() {
        use std::io::Write as _;

        // Verify post-boot deferred warmup + immediate incoming-request preemption + slot-0 reset
        // against `specs/IdleWarmup.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"SubmitRequest","state":{"warmupRemaining":3,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"AdmitAndStepRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":1,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"CompleteRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":1,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-idle-warmup-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn mock_submit_readout_returns_logits_and_optional_hidden() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 4, None)
            .expect("spawn mock engine");
        let rx = engine
            .submit_readout(
                GenerationRequest {
                    request_id: "readout-1".into(),
                    prompt_tokens: vec![1, 2, 3, 4, 5],
                    max_output_tokens: 0,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                    images: Vec::new(),
                    structured_output: None,
                },
                ReadoutSpec {
                    token_ids: vec![10, 20, 30],
                    capture_hidden: true,
                },
            )
            .expect("submit readout");
        let out = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("recv readout")
            .expect("readout succeeded");
        assert_eq!(out.token_logits.len(), 3, "one logit per requested token");
        assert_eq!(out.prompt_tokens, 5, "prompt tokens reported accurately");
        let hidden = out.hidden_state.expect("hidden state captured when requested");
        assert_eq!(hidden.len(), ds41::HIDDEN_SIZE, "hidden vector has 5120 dims");
    }

    #[test]
    fn mock_submit_with_stop_tokens_stops_early() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 2, None)
            .expect("spawn mock engine");
        // Without a tokenizer, mock chunks emit synthetic token_id 100; stopping on 100 halts immediately.
        let rx = engine
            .submit_with_stop_tokens(
                GenerationRequest {
                    request_id: "stop-tok-1".into(),
                    prompt_tokens: vec![1, 2, 3],
                    max_output_tokens: 32,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: true,
                    images: Vec::new(),
                    structured_output: None,
                },
                vec![100],
            )
            .expect("submit with stop tokens");
        let mut emitted = 0usize;
        let mut finish_reason = "";
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) {
            match ev {
                StreamEvent::Token { .. } => emitted += 1,
                StreamEvent::Finished {
                    finish_reason: r, ..
                } => {
                    finish_reason = r;
                    break;
                }
                StreamEvent::Error(e) => panic!("unexpected error: {e}"),
                StreamEvent::PromptStats { .. } => {}
            }
        }
        assert_eq!(emitted, 0, "stop token on first chunk must halt before emitting");
        assert_eq!(finish_reason, "stop", "stop token sets finish_reason to stop");
    }

    #[test]
    fn emit_gb300_tokens_and_retire_grammar_complete_stops_without_synthetic_eos() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new();
        let mut reserved_decode_blocks = 0usize;
        let b0 = kv.alloc_block(None).expect("allocate block");
        let (tx, rx) = flume::unbounded();
        let stats_tx = StatsBus::default();
        let metrics = EngineMetrics::new();
        let zeros = [0usize; MAX_RUNNER_TOKENS];
        let zero_us = [[0u64; 3]; MAX_RUNNER_TOKENS];

        let mut active = vec![ActiveSeq {
            req: GenerationRequest {
                request_id: "grammar-done-1".into(),
                prompt_tokens: vec![1, 2, 3],
                max_output_tokens: 1,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
            },
            image_keys: Vec::new(),
            tx,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            kv_blocks: vec![b0],
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 3,
            engram_hist: [2; 3],
            pos: 3,
            generated: 0,
            last_token: 3,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            images_encoded_done: false,
            prefix_checked: false,
            constraint: None,
        }];

        emit_gb300_tokens_and_retire(
            &mut active,
            0,
            &[42],
            GrammarStop::Complete,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            &zeros,
            &zeros,
            &zeros,
            &zero_us,
            &stats_tx,
            &metrics,
        );

        assert!(
            matches!(rx.try_recv(), Ok(StreamEvent::Token { token_id: 42, .. })),
            "real token 42 must be delivered"
        );
        assert!(
            matches!(
                rx.try_recv(),
                Ok(StreamEvent::Finished {
                    finish_reason: "stop",
                    output_tokens: 1,
                    ..
                })
            ),
            "GrammarStop::Complete must finish with stop and exact output_tokens=1 (no synthetic EOS)"
        );
        assert!(active.is_empty(), "sequence must be retired");
        assert_eq!(kv.free_blocks(), 8, "KV block must be reclaimed");
        assert_eq!(
            free_slots.into_iter().collect::<Vec<_>>(),
            vec![0],
            "sequence slot must be returned to free_slots"
        );
    }

    /// One active request for the prefill-turn selection tests: `prefill_idx` of an 8-token prompt
    /// (8 = prompt fully in KV, decoding), optionally carrying one image with content hash
    /// `image_hash` that is or is not encoded yet.
    fn seq_for_pick(
        prefill_idx: usize,
        image_hash: Option<[u64; 2]>,
        images_encoded_done: bool,
    ) -> (ActiveSeq, flume::Receiver<StreamEvent>) {
        let (tx, rx) = flume::unbounded();
        let images: Vec<ds_frontend::PreparedImage> = image_hash
            .iter()
            .map(|_| ds_frontend::PreparedImage {
                start: 1,
                patches_bf16: Vec::new(),
                n_vit_h: 0,
                n_vit_w: 0,
                n_llm_h: 0,
                n_llm_w: 0,
                types: vec![0; 4],
                img_idxs: vec![-1; 4],
            })
            .collect();
        let image_keys: Vec<crate::vision::ImageSpanKey> = image_hash
            .iter()
            .map(|&hash| crate::vision::ImageSpanKey { start: 1, end: 5, hash })
            .collect();
        let seq = ActiveSeq {
            req: GenerationRequest {
                request_id: "pick".into(),
                prompt_tokens: vec![1; 8],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images,

                structured_output: None,
            },
            tx,
            readout_spec: None,
            readout_tx: None,
            stop_token_ids: Vec::new(),
            kv_blocks: Vec::new(),
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx,
            engram_hist: [2; 3],
            pos: prefill_idx,
            generated: 0,
            last_token: 1,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),
            images_encoded_done,
            prefix_checked: true,
            image_keys,

            constraint: None,
        };
        (seq, rx)
    }

    #[test]
    fn encode_turn_pick_is_furthest_first_without_images() {
        let (a, _ra) = seq_for_pick(0, None, false);
        let (b, _rb) = seq_for_pick(5, None, false);
        let (c, _rc) = seq_for_pick(3, None, false);
        let (d, _rd) = seq_for_pick(8, None, false); // decoding: never picked
        let active = vec![a, b, c, d];
        assert_eq!(pick_prefill_seq(&active, false, None), 1);
        assert_eq!(
            pick_prefill_seq(&active, true, None),
            1,
            "with no image request the turn after a slice is still furthest-first"
        );
        // Nothing prefilling: row 0, the same neutral answer the loop used before.
        let (e, _re) = seq_for_pick(8, None, false);
        assert_eq!(pick_prefill_seq(&[e], false, None), 0);
    }

    #[test]
    fn encode_turn_is_followed_by_a_turn_for_a_request_that_needs_no_encoder() {
        let (img, _ri) = seq_for_pick(6, Some([7, 7]), false); // furthest, still encoding
        let (text, _rt) = seq_for_pick(2, None, false);
        let (cached_img, _rc) = seq_for_pick(1, Some([9, 9]), true); // images already encoded
        let active = vec![img, text, cached_img];
        assert!(needs_image_encode(&active[0]));
        assert!(!needs_image_encode(&active[1]));
        assert!(!needs_image_encode(&active[2]), "an encoded request prefills like text");
        assert_eq!(pick_prefill_seq(&active, false, Some([7, 7])), 0, "encoder turn");
        assert_eq!(
            pick_prefill_seq(&active, true, Some([7, 7])),
            1,
            "the turn after a slice goes to the furthest request that needs no encoder"
        );
        // Only image requests are prefilling: the encode keeps its turns, nothing idles.
        let (img_only, _r2) = seq_for_pick(6, Some([7, 7]), false);
        let (decoding, _r3) = seq_for_pick(8, None, false);
        let active = vec![decoding, img_only];
        assert_eq!(pick_prefill_seq(&active, true, Some([7, 7])), 1);
    }

    #[test]
    fn encode_turn_stays_with_the_parked_owner_until_its_request_is_gone() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new();
        let mut reserved_decode_blocks = 0usize;
        let (owner, owner_rx) = seq_for_pick(0, Some([1, 1]), false);
        let (newer, _newer_rx) = seq_for_pick(4, Some([2, 2]), false); // furthest, other image
        let (text, _text_rx) = seq_for_pick(7, None, false); // furthest of all, no image
        let mut active = vec![owner, newer];

        // Nothing parked: furthest-first picks the newer request.
        assert_eq!(parked_encode_owner(&active, None), None);
        assert_eq!(pick_prefill_seq(&active, false, None), 1);
        // The owner's image is parked in the arena: it keeps the encoder turn although the newer
        // request is further into its prompt.
        assert_eq!(parked_encode_owner(&active, Some([1, 1])), Some(0));
        assert_eq!(pick_prefill_seq(&active, false, Some([1, 1])), 0);
        // A request that needs no encoder is not redirected to the owner.
        active.push(text);
        assert_eq!(pick_prefill_seq(&active, false, Some([1, 1])), 2);
        active.pop();

        // The owner's client disconnects: the prune removes it, the parked encode has no owner
        // (the loop then drops it), and the newer request gets the encoder.
        drop(owner_rx);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
        );
        assert_eq!(active.len(), 1);
        assert_eq!(parked_encode_owner(&active, Some([1, 1])), None, "orphaned encode");
        assert_eq!(pick_prefill_seq(&active, false, Some([1, 1])), 0);

        // An owner that finished its images, or its prompt, no longer owns a parked encode.
        let (done, _rd) = seq_for_pick(0, Some([3, 3]), true);
        let (decoding, _rdd) = seq_for_pick(8, Some([3, 3]), false);
        assert_eq!(parked_encode_owner(&[done, decoding], Some([3, 3])), None);
    }

    #[test]
    fn encode_turn_parked_encode_passes_to_a_second_request_with_the_same_image() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: BTreeSet<usize> = BTreeSet::new();
        let mut reserved_decode_blocks = 0usize;
        let (first, first_rx) = seq_for_pick(0, Some([5, 5]), false);
        let (second, _second_rx) = seq_for_pick(0, Some([5, 5]), false); // same image content
        let mut active = vec![first, second];
        // Either request may drive the parked encode: it is keyed by the image, not the request.
        assert_eq!(parked_encode_owner(&active, Some([5, 5])), Some(0));
        // The first client disconnects between two slices: the parked encode still has an owner,
        // so the loop keeps it and the second request continues it where it stopped.
        drop(first_rx);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
            &[0; MAX_RUNNER_TOKENS],
        );
        assert_eq!(active.len(), 1);
        assert_eq!(parked_encode_owner(&active, Some([5, 5])), Some(0), "not an orphan");
        assert_eq!(pick_prefill_seq(&active, false, Some([5, 5])), 0);
    }
}
