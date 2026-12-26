//! `OpenAI` Responses API (`POST /v1/responses`) and Chat Completions API
//! (`POST /v1/chat/completions`), plus `GET /v1/models`, `GET /health`, `GET /metrics`,
//! and Pi bootstrap — running on pure Monoio (`io_uring`) + `sonic-rs` SIMD JSON + `ds-arena`
//! with zero Tokio or Axum dependencies.

mod bootstrap;
mod chat;
mod d1_proxy;
pub mod decision;
pub mod http;
pub mod sse_fsm;

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, IncompleteDetails, IncrementalDecoder,
    InputTokensDetails, OutputTextPart, OutputTokensDetails, ParseTools, ParsedEvent,
    ReasoningTextPart, ResponseOutputItem, ResponseUsage, ResponsesRequest, ResponsesResponse,
    StructuredOutputSpec, Thinking, ToolChoiceMode, format_deepseek_v41_prompt,
};
use serde_json::{Value, json};
use std::fmt::{self, Debug};
use sse_fsm::{SequencedSsePayload, SseEffect, SseInput, SseMachine, TerminalStatus};
use uuid::Uuid;

pub use d1_proxy::{SidecarKind, shutdown_d1_sidecar, sidecar_enabled, sidecars_enabled};
pub use http::{
    DEFAULT_MONOIO_WORKERS, MonoioServerHandle, preflight_bind_addr, spawn_monoio_server,
};
use http::{DispatchResult, HttpRequest, HttpResponse, SseNext, SseWriter};

#[derive(Clone)]
/// Shered server state handed to every Monoio worker and request handler.
pub struct AppState {
    /// Engine handle (mock for API tests, GB300 full model for serving).
    pub engine: EngineHandle,
    /// DeepSeek-V4.1 tokenizer used to build native prompt tokens.
    pub tokenizer: DeepSeekTokenizer,
    /// Shered `ds-arena` aerenas for per-step request formatting.
    pub arenas: ArenaPool,
    /// Model ids this server accepts in the `model` field.
    pub served_models: Vec<String>,
}

impl Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("model", &self.engine.model_name)
            .field("served_models", &self.served_models)
            .finish_non_exhaustive()
    }
}

/// Maximum HTTP request body size (64 MiB) so full 1,048,576-token prompts and large
/// multi-turn tool-call histories are never rejected with HTTP 413.
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Everything one streaming request needs after admission, owned by the SSE stream driver.
pub struct ResponsesSseJob {
    /// `OpenAI` `response.id` of this stream.
    pub response_id: String,
    /// Unix timestamp recorded in `response.created`.
    pub created_at: u64,
    /// Served model id reported in the response objects.
    pub model: String,
    /// Reasoning configuration to report in the response object.
    pub reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    /// Prompt token count to report when the engine never sends early prompt stats.
    pub fallback_prompt_tokens: usize,
    /// Whether `</think>` reasoning parsing is enabled for this request.
    pub thinking_enabled: bool,
    /// Whether `<｜DSML｜ calls>` tool-call parsing is enabled for this request.
    pub has_tools: bool,
    /// Stop sequences to match across token boundaries.
    pub stop_sequences: Vec<String>,
    /// Tokenizer owning the incremental decorder for this stream.
    pub tokenizer: DeepSeekTokenizer,
    /// Engine stream events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl Debug for ResponsesSseJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesSseJob")
            .field("response_id", &self.response_id)
            .field("model", &self.model)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("has_tools", &self.has_tools)
            .field("stop_sequences", &self.stop_sequences)
            .finish_non_exhaustive()
    }
}

pub(crate) async fn dispatch_request(state: Arc<AppState>, req: HttpRequest) -> DispatchResult {
    if req.method == "OPTIONS" {
        return DispatchResult::Response(HttpResponse::text(204, "text/plain", Vec::new()));
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => DispatchResult::Response(bootstrap::index()),
        ("GET", "/pi.sh") => DispatchResult::Response(bootstrap::installer(&state, &req)),
        ("GET", "/pi-status") => DispatchResult::Response(bootstrap::status(&state)),
        ("GET", "/health") => DispatchResult::Response(health(&state)),
        ("GET", "/metrics") => DispatchResult::Response(prometheus_metrics(&state)),
        ("GET", "/v1/models") => DispatchResult::Response(list_models(&state)),
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            DispatchResult::Response(get_model(&state, id))
        }
        ("POST", "/v1/responses") => create_response_route(&state, &req.body).await,
        ("POST", "/v1/chat/completions") => {
            chat::create_chat_completion_route(&state, &req.body).await
        }
        ("POST", "/v1/decisions" | "/v1/systemone") => {
            if decision::targets_legacy_d1_sidecar(&req.body) {
                d1_proxy::forward_decision_route(&req.path, &req.body).await
            } else {
                decision::create_decision_route(&state, &req.body)
            }
        }
        ("POST", "/v1/decisions/batch") => {
            if decision::targets_legacy_d1_sidecar(&req.body) {
                d1_proxy::forward_decision_route(&req.path, &req.body).await
            } else {
                decision::create_batch_decision_route(&state, &req.body)
            }
        }
        ("POST", "/v1/embeddings") => {
            d1_proxy::forward_embedding_route(&req.path, &req.body).await
        }
        _ => DispatchResult::Response(error_response(
            404,
            format!("Route {} {} not found", req.method, req.path),
            "invalid_request_error",
            None,
            "not_found",
        )),
    }
}

fn prometheus_metrics(state: &AppState) -> HttpResponse {
    let body = state
        .engine
        .metrics()
        .render_prometheus(&state.engine.model_name);
    HttpResponse::text(200, "text/plain; version=0.0.4; charset=utf-8", body)
}

pub(crate) fn error_response(
    status: u16,
    message: impl Into<String>,
    err_type: &'static str,
    param: Option<&'static str>,
    code: &'static str,
) -> HttpResponse {
    HttpResponse::json(
        status,
        &json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": param,
                "code": code,
            }
        }),
    )
}

/// Shared request validation, arena prompt formatting, admission bounds check, and engine
/// submission used by both `POST /v1/responses` and `POST /v1/chat/completions`.
/// Validate the requested sampling parameters (`temperature`, `top_p`) against the model card.
fn validate_sampling(req: &ResponsesRequest) -> std::result::Result<(f32, f32), HttpResponse> {
    // DeepSeek-V4.1-Flash-1017 model card recommended defaults: temperature=1.0, top_p=1.0.
    let temperature = req.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(error_response(
            400,
            format!("temperature must be a finite number >= 0 (got {temperature})"),
            "invalid_request_error",
            Some("temperature"),
            "invalid_parameter",
        ));
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(error_response(
            400,
            format!("top_p must be a finite number in (0, 1] (got {top_p})"),
            "invalid_request_error",
            Some("top_p"),
            "invalid_parameter",
        ));
    }
    Ok((temperature, top_p))
}

/// Format the request prompt inside a pooled arena and tokenize it into native `DeepSeek` tokens.
///
/// Rejects literal `<｜deepseek_image｜>` placeholders inside text fields and uses
/// [`DeepSeekTokenizer::encode_prompt`] so untrusted user/tool text cannot inject control tokens.
fn tokenize_prompt(
    state: &AppState,
    req: &ResponsesRequest,
) -> std::result::Result<(Vec<u32>, bool), HttpResponse> {
    if let Err(msg) = req.validate_image_parts() {
        return Err(error_response(
            400,
            msg,
            "invalid_request_error",
            Some("input"),
            "invalid_image",
        ));
    }
    if let Err(msg) = req.validate_no_literal_image_tokens() {
        return Err(error_response(
            400,
            msg,
            "invalid_request_error",
            Some("input"),
            "invalid_image",
        ));
    }
    // Direct hardcoded DeepSeek-V4.1 formatting inside a pooled BumpArena (zero global heap churn!)
    let arena = state.arenas.checkout();
    let (prompt, thinking) = format_deepseek_v41_prompt(req, &arena);
    match state.tokenizer.encode_prompt(&prompt) {
        Ok(ids) => Ok((ids, thinking)),
        Err(e) => Err(error_response(
            500,
            format!("tokenization failed: {e}"),
            "server_error",
            None,
            "tokenization_error",
        )),
    }
}

/// Number of dedicated OS threads for CPU image decoding, remote HTTP fetch, and resizing.
const IMAGE_DECODE_WORKERS: usize = 4;
/// Bounded queue depth for pending image decode jobs awaiting a worker thread.
const IMAGE_DECODE_QUEUE_CAP: usize = 64;

type ImageDecodeResult = std::result::Result<ds_frontend::vision::PreparedImage, HttpResponse>;

struct ImageDecodeJob {
    url: String,
    reply: flume::Sender<ImageDecodeResult>,
}

/// Dedicated bounded OS worker pool keeping CPU image decode/resize and remote fetches off
/// `monoio` `io_uring` worker threads.
struct ImageDecodePool {
    tx: flume::Sender<ImageDecodeJob>,
}

impl Debug for ImageDecodePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageDecodePool")
            .field("queued", &self.tx.len())
            .finish_non_exhaustive()
    }
}

impl ImageDecodePool {
    fn spawn() -> Self {
        let (tx, rx) = flume::bounded::<ImageDecodeJob>(IMAGE_DECODE_QUEUE_CAP);
        for idx in 0..IMAGE_DECODE_WORKERS {
            let worker_rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("ds-img-decode-{idx}"))
                .spawn(move || {
                    let cache = ds_frontend::global_prepared_image_cache();
                    while let Ok(job) = worker_rx.recv() {
                        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                            || cache.decode_and_preprocess_cached(&job.url),
                        )) {
                            Ok(Ok(img)) => Ok(img),
                            Ok(Err(e)) => Err(error_response(
                                400,
                                format!("{e:#}"),
                                "invalid_request_error",
                                Some("input"),
                                "invalid_image",
                            )),
                            Err(_) => {
                                tracing::error!("image decode worker caught panic; keeping worker alive");
                                Err(error_response(
                                    500,
                                    "image decode failed unexpectedly".to_owned(),
                                    "server_error",
                                    Some("input"),
                                    "image_decode_panic",
                                ))
                            }
                        };
                        let _ = job.reply.send(result);
                    }
                })
                .expect("spawn image decode worker thread");
        }
        Self { tx }
    }

    async fn submit(
        &self,
        url: String,
    ) -> std::result::Result<flume::Receiver<ImageDecodeResult>, HttpResponse> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ImageDecodeJob {
                url,
                reply: reply_tx,
            })
            .await
            .map_err(|_| {
                error_response(
                    500,
                    "image decode worker pool unavailable",
                    "server_error",
                    None,
                    "image_decode_error",
                )
            })?;
        Ok(reply_rx)
    }
}

fn image_decode_pool() -> &'static ImageDecodePool {
    static POOL: std::sync::OnceLock<ImageDecodePool> = std::sync::OnceLock::new();
    POOL.get_or_init(ImageDecodePool::spawn)
}

enum ImageDecodeSlot {
    Ready(ds_frontend::vision::PreparedImage),
    Pending(flume::Receiver<ImageDecodeResult>),
}

/// Decode/preprocess every requested image and expand the image placeholders in the prompt.
///
/// Repeated inline images hit [`ds_frontend::global_prepared_image_cache`] synchronously with zero
/// thread-pool hop; cache misses and remote `http(s)://` fetches run in parallel on the dedicated
/// OS [`ImageDecodePool`] so `monoio` worker threads never block.
///
/// Returns the image placeholders expanded into `prompt_tokens` plus the prepared images
/// (each carrying its first token position), or the mapped 400 response.
async fn expand_images(
    req: &ResponsesRequest,
    prompt_tokens: &mut Vec<u32>,
) -> std::result::Result<Vec<ds_frontend::vision::PreparedImage>, HttpResponse> {
    let image_urls = req.collect_image_urls();
    if image_urls.is_empty() {
        return Ok(Vec::new());
    }
    let cache = ds_frontend::global_prepared_image_cache();
    let mut slots = Vec::with_capacity(image_urls.len());
    for url in image_urls {
        if let Some(img) = cache.lookup_inline_url(&url) {
            slots.push(ImageDecodeSlot::Ready(img));
        } else {
            let reply_rx = image_decode_pool().submit(url).await?;
            slots.push(ImageDecodeSlot::Pending(reply_rx));
        }
    }
    let mut prepared_images = Vec::with_capacity(slots.len());
    for slot in slots {
        match slot {
            ImageDecodeSlot::Ready(img) => prepared_images.push(img),
            ImageDecodeSlot::Pending(reply_rx) => {
                let img = reply_rx.recv_async().await.map_err(|_| {
                    error_response(
                        500,
                        "image decode worker terminated unexpectedly",
                        "server_error",
                        None,
                        "image_decode_error",
                    )
                })??;
                prepared_images.push(img);
            }
        }
    }
    let placeholder_count = prompt_tokens
        .iter()
        .filter(|&&tok| tok == ds_frontend::vision::IMAGE_TOKEN_ID)
        .count();
    if placeholder_count != prepared_images.len() {
        return Err(error_response(
            400,
            format!(
                "image placeholder count mismatch: prompt has {placeholder_count} image placeholders for {} image(s)",
                prepared_images.len()
            ),
            "invalid_request_error",
            Some("input"),
            "invalid_image",
        ));
    }
    let mut expanded = Vec::with_capacity(prompt_tokens.len() + prepared_images.len() * 256);
    let mut img_cursor = 0usize;
    for tok in prompt_tokens.drain(..) {
        if tok == ds_frontend::vision::IMAGE_TOKEN_ID && img_cursor < prepared_images.len() {
            let img = &mut prepared_images[img_cursor];
            img.start = expanded.len();
            let n = img.num_tokens();
            expanded.resize(expanded.len() + n, ds_frontend::vision::IMAGE_TOKEN_ID);
            img_cursor += 1;
        } else {
            expanded.push(tok);
        }
    }
    *prompt_tokens = expanded;
    Ok(prepared_images)
}

/// Default server-side output token cap when a request omits `max_tokens` / `max_output_tokens`.
/// Matches official DeepSeek-V4.1-Flash-1214 model card (`>= 256K`); explicit caller limits still
/// allow up to the full remaining context window (`DS_DEFAULT_MAX_OUTPUT_TOKENS=0` disables).
const DEFAULT_MAX_OUTPUT_TOKENS: usize = 262_144;

fn default_max_output_tokens(available_output: usize) -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| {
        std::env::var("DS_DEFAULT_MAX_OUTPUT_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
    });
    if cap == 0 {
        available_output
    } else {
        cap.min(available_output)
    }
}

/// Admitted generation stream and parser flags returned by [`prepare_generation`].
pub(crate) struct PreparedGeneration {
    pub(crate) rx: flume::Receiver<StreamEvent>,
    pub(crate) prompt_tokens: usize,
    pub(crate) thinking_enabled: bool,
    pub(crate) has_tools: bool,
}

/// Validate thinking/effort, tool namespaces, `tool_choice`, and `response_format`
/// before tokenizing or downloading images.
fn validate_request_controls(
    req: &ResponsesRequest,
) -> Result<(ToolChoiceMode, Option<StructuredOutputSpec>), HttpResponse> {
    if let Err((msg, param)) = req.resolve_thinking_config() {
        return Err(error_response(
            400,
            msg,
            "invalid_request_error",
            Some(param),
            "invalid_parameter",
        ));
    }
    if let Err((msg, param)) = req.validate_tool_namespaces() {
        return Err(error_response(
            400,
            msg,
            "invalid_request_error",
            Some(param),
            "invalid_parameter",
        ));
    }
    let tool_choice = req.resolve_tool_choice().map_err(|(msg, param)| {
        error_response(
            400,
            msg,
            "invalid_request_error",
            Some(param),
            "invalid_parameter",
        )
    })?;
    let structured_output = req.structured_output_spec().map_err(|msg| {
        error_response(
            400,
            msg,
            "invalid_request_error",
            Some("response_format"),
            "invalid_response_format",
        )
    })?;
    if matches!(tool_choice, ToolChoiceMode::Required | ToolChoiceMode::Named(_))
        && structured_output.is_some()
    {
        return Err(error_response(
            400,
            "tool_choice \"required\" or named function cannot be combined with structured JSON response_format",
            "invalid_request_error",
            Some("tool_choice"),
            "invalid_parameter",
        ));
    }
    Ok((tool_choice, structured_output))
}

/// Shared request validation, arena prompt formatting, admission bounds check, and engine
/// submission used by both `POST /v1/responses` and `POST /v1/chat/completions`.
pub(crate) async fn prepare_generation(
    state: &AppState,
    req: &ResponsesRequest,
    request_id: String,
) -> Result<PreparedGeneration, HttpResponse> {
    let (temperature, top_p) = validate_sampling(req)?;
    let (tool_choice, structured_output) = validate_request_controls(req)?;
    let (mut prompt_tokens, thinking_enabled) = tokenize_prompt(state, req)?;
    // Compile the `llguidance` constraint ONCE here (before remote image fetches or GPU queueing)
    // using the actual post-template `thinking_enabled` mode.
    let compiled_constraint = if let Some(ref spec) = structured_output {
        let tmode = if thinking_enabled {
            ds_engine::structured::ThinkingMode::Enabled
        } else {
            ds_engine::structured::ThinkingMode::Disabled
        };
        state
            .engine
            .compile_structured_output(spec, tmode)
            .map_err(|msg| {
                error_response(
                    400,
                    msg,
                    "invalid_request_error",
                    Some("response_format"),
                    "invalid_response_format",
                )
            })?
    } else {
        None
    };
    let prepared_images = expand_images(req, &mut prompt_tokens).await?;

    let prompt_len = prompt_tokens.len();
    let available_output = ds_engine::available_output_tokens(state.engine.mode(), prompt_len);
    if available_output == 0 {
        state
            .engine
            .metrics()
            .record_admission_rejection("context_length_exceeded");
        return Err(error_response(
            400,
            format!(
                "prompt length ({prompt_len}) leaves no output capacity in the {} token context window",
                ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(0)
            ),
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }
    let default_output_cap = default_max_output_tokens(available_output);
    let max_output_tokens = req
        .max_output_tokens
        .unwrap_or(default_output_cap)
        .min(available_output);
    if let Err(msg) = state
        .engine
        .validate_admission_bounds(prompt_len, max_output_tokens)
    {
        state.engine.metrics().record_admission_rejection(&msg);
        return Err(error_response(
            400,
            msg,
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }
    let has_tools = !req.tools.is_empty() && !matches!(tool_choice, ToolChoiceMode::None);
    sub_generation(
        state,
        req,
        AdmittedRequest {
            request_id,
            prompt_tokens,
            max_output_tokens,
            temperature,
            top_p,
            thinking_enabled,
            has_tools,
            images: prepared_images,
            structured_output,
            constraint: compiled_constraint,
        },
    )
}

/// Everything one admitted request hands to engine submission.
struct AdmittedRequest {
    request_id: String,
    prompt_tokens: Vec<u32>,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    thinking_enabled: bool,
    has_tools: bool,
    images: Vec<ds_frontend::vision::PreparedImage>,
    structured_output: Option<StructuredOutputSpec>,
    constraint: Option<ds_engine::structured::StructuredConstraint>,
}

/// Build and submit the engine [`GenerationRequest`] for an admitted request.
fn sub_generation(
    state: &AppState,
    req: &ResponsesRequest,
    admitted: AdmittedRequest,
) -> std::result::Result<PreparedGeneration, HttpResponse> {
    let prompt_len = admitted.prompt_tokens.len();
    let gen_req = GenerationRequest {
        request_id: admitted.request_id,
        prompt_tokens: admitted.prompt_tokens,
        max_output_tokens: admitted.max_output_tokens,
        temperature: admitted.temperature,
        top_p: admitted.top_p,
        seed: req.seed,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        has_tools: admitted.has_tools,
        thinking_enabled: admitted.thinking_enabled,
        images: admitted.images,
        structured_output: admitted.structured_output,
    };
    let rx = state
        .engine
        .submit_with_constraint(gen_req, admitted.constraint)
        .map_err(|e| {
            error_response(
                503,
                e.to_string(),
                "server_error",
                None,
                "engine_unavailable",
            )
        })?;
    Ok(PreparedGeneration {
        rx,
        prompt_tokens: prompt_len,
        thinking_enabled: admitted.thinking_enabled,
        has_tools: admitted.has_tools,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "human-readable flight MiB/GiB in `/health`, rounded to one decimal; the exact u64 bytte counts stay available from `/metrics`"
)]
#[expect(
    clippy::as_conversions,
    reason = "intentional display conversion of the same rounded flight memory metrics"
)]
fn health(state: &AppState) -> HttpResponse {
    let flight = state.engine.metrics().flight_snapshot();
    HttpResponse::json(
        200,
        &json!({
            "status": "ok",
            "engine_mode": format!("{:?}", state.engine.mode()),
            "model": state.engine.model_name,
            "max_num_seqs": state.engine.max_num_seqs,
            "trace_active": ds_engine::is_trace_active(),
            "trace_dir": ds_engine::active_trace_dir(),
            "flight": {
                "phase": flight.phase.as_str(),
                "layer": flight.layer,
                "subop": flight.subop.as_str(),
                "batch": flight.batch,
                "step_seq": flight.step_seq,
                "inflight_ms": flight.inflight_ms,
                "running": flight.running,
                "waiting": flight.waiting,
                "node1_hbm_free_mib": flight.node1_hbm_free_bytes.map(|b| (b as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0),
                "node0_ram_free_gib": flight.node0_ram_free_bytes.map(|b| (b as f64 / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0),
            }
        }),
    )
}

/// Zero-overhead stream tap for `SIGUSR1` live trace capture (`requests.jsonl`).
/// Returns `rx` untouched when tracing is inactive.
pub(crate) fn maybe_tap_request_trace(
    endpoint: &'static str,
    raw_body: Option<(u64, String)>,
    fallback_prompt_tokens: usize,
    rx: flume::Receiver<StreamEvent>,
) -> flume::Receiver<StreamEvent> {
    let Some((arrival_ms, body_json)) = raw_body else {
        return rx;
    };
    let (tx, out_rx) = flume::unbounded();
    let started_at = Instant::now();
    monoio::spawn(async move {
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens = fallback_prompt_tokens;
        let mut cached_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut status: u16 = 200;
        loop {
            let ev = match rx.try_recv() {
                Ok(ev) => ev,
                Err(flume::TryRecvError::Disconnected) => break,
                Err(flume::TryRecvError::Empty) => {
                    if tx.is_disconnected() {
                        break;
                    }
                    let recv_fut = rx.recv_async();
                    let tick_fut = monoio::time::sleep(Duration::from_millis(50));
                    monoio::select! {
                        res = recv_fut => match res {
                            Ok(ev) => ev,
                            Err(_) => break,
                        },
                        () = tick_fut => continue,
                    }
                }
            };
            match &ev {
                StreamEvent::PromptStats {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                }
                StreamEvent::Token { .. } => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started_at.elapsed().as_secs_f64() * 1000.0);
                    }
                    output_tokens += 1;
                }
                StreamEvent::Finished {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    output_tokens: ot,
                    ..
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                    output_tokens = *ot;
                }
                StreamEvent::Error(_) => {
                    status = 500;
                }
            }
            if tx.send(ev).is_err() {
                break;
            }
        }
        ds_engine::record_http_request(
            endpoint,
            arrival_ms,
            &body_json,
            status,
            ttft_ms,
            started_at.elapsed().as_secs_f64() * 1000.0,
            prompt_tokens,
            cached_tokens,
            output_tokens,
        );
    });
    out_rx
}

fn model_card(state: &AppState, id: &str, created: u64) -> Value {
    let max_model_len =
        ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "deepseek-scratch-gb300",
        "root": state.engine.model_name,
        "parent": Value::Null,
        "max_model_len": max_model_len,
    })
}

struct SidecarModelEntry {
    kind: d1_proxy::SidecarKind,
    id: &'static str,
    owned_by: &'static str,
    max_model_len: usize,
    endpoint: &'static str,
}

/// Auxiliary RTX PRO 2000 sidecar models exposed alongside the primary GB300 model in `/v1/models`.
const SIDECAR_MODELS: [SidecarModelEntry; 2] = [
    SidecarModelEntry {
        kind: d1_proxy::SidecarKind::D1,
        id: "LiquidAI/d1-3B",
        owned_by: "liquid-ai",
        max_model_len: 32_768,
        endpoint: "/v1/decisions",
    },
    SidecarModelEntry {
        kind: d1_proxy::SidecarKind::Embed,
        id: "Qwen/Qwen3-Embedding-8B",
        owned_by: "qwen",
        max_model_len: 32_768,
        endpoint: "/v1/embeddings",
    },
];

fn sidecar_model_card(entry: &SidecarModelEntry, created: u64) -> Value {
    json!({
        "id": entry.id,
        "object": "model",
        "created": created,
        "owned_by": entry.owned_by,
        "root": entry.id,
        "parent": Value::Null,
        "max_model_len": entry.max_model_len,
        "endpoint": entry.endpoint,
    })
}

fn list_models(state: &AppState) -> HttpResponse {
    let now = unix_ts();
    let mut data: Vec<Value> = state
        .served_models
        .iter()
        .map(|id| model_card(state, id, now))
        .collect();
    for entry in &SIDECAR_MODELS {
        if d1_proxy::sidecar_enabled(entry.kind)
            && !state.served_models.iter().any(|m| m == entry.id)
        {
            data.push(sidecar_model_card(entry, now));
        }
    }
    HttpResponse::json(
        200,
        &json!({
            "object": "list",
            "data": data,
        }),
    )
}

fn get_model(state: &AppState, id: &str) -> HttpResponse {
    let requested = id.trim_start_matches('/');
    if let Some(found) = state.served_models.iter().find(|m| m.as_str() == requested) {
        return HttpResponse::json(200, &model_card(state, found, unix_ts()));
    }
    if let Some(entry) = SIDECAR_MODELS.iter().find(|e| e.id == requested)
        && d1_proxy::sidecar_enabled(entry.kind)
    {
        return HttpResponse::json(200, &sidecar_model_card(entry, unix_ts()));
    }
    error_response(
        404,
        format!("The model '{requested}' does not exist"),
        "invalid_request_error",
        Some("model"),
        "model_not_found",
    )
}

async fn create_response_route(state: &AppState, body: &[u8]) -> DispatchResult {
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(body).into_owned()));
    // ARM64 NEON SIMD JSON parsing via sonic-rs directly on the HTTP body buffer!
    let req: ResponsesRequest = match sonic_rs::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to deserialize the JSON body into the target type: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };

    let model = req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = req.stream.unwrap_or(false);
    let stop_sequences = req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_ts();

    let PreparedGeneration {
        rx,
        prompt_tokens: prompt_tokens_len,
        thinking_enabled,
        has_tools,
    } = match prepare_generation(state, &req, response_id.clone()).await {
        Ok(v) => v,
        Err(resp) => return DispatchResult::Response(resp),
    };
    let rx = maybe_tap_request_trace("/v1/responses", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        DispatchResult::StreamResponses(ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg: req.reasoning,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            has_tools,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        })
    } else {
        let job = ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg: req.reasoning,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            has_tools,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        };
        DispatchResult::CollectResponses(job)
    }
}

/// Accumulators of one non-streaming (`stream = false`) collection pass.
struct NonStreamingAccum {
    reasoning_text: String,
    message_text: String,
    tool_calls: Vec<(String, String, String)>,
    usage: Option<ResponseUsage>,
    status: &'static str,
    incomplete_details: Option<IncompleteDetails>,
    output_tokens_seen: usize,
    reasoning_tokens: usize,
    known_prompt_tokens: usize,
    known_cached_tokens: usize,
}

impl NonStreamingAccum {
    /// Fresh accumulator with `fallback_prompt_tokens` as the prompt-token estimate.
    fn new(fallback_prompt_tokens: usize) -> Self {
        Self {
            reasoning_text: String::new(),
            message_text: String::new(),
            tool_calls: Vec::new(),
            usage: None,
            status: "completed",
            incomplete_details: None,
            output_tokens_seen: 0,
            reasoning_tokens: 0,
            known_prompt_tokens: fallback_prompt_tokens,
            known_cached_tokens: 0,
        }
    }

    /// `usage` block describing the counters collected so far.
    fn usage_snapshot(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.known_prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: self.known_cached_tokens,
            },
            output_tokens: self.output_tokens_seen,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            total_tokens: self.known_prompt_tokens + self.output_tokens_seen,
        }
    }

    /// Apply one parsed output event; `true` when a stop sequence matched.
    fn apply_parsed(
        &mut self,
        ev: ParsedEvent,
        stopper: &mut chat::StopSequenceMatcher,
    ) -> bool {
        match ev {
            ParsedEvent::ReasoningDelta(d) => {
                self.reasoning_text.push_str(&d);
            }
            ParsedEvent::ReasoningDone => {}
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty() {
                    self.message_text.push_str(&safe);
                }
                if hit {
                    return true;
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.message_text.push_str(&rem);
                }
                self.tool_calls.push((call_id, name, arguments));
            }
        }
        false
    }

    /// Drian the parsed-event buffer; `true` when a stop sequence matched.
    fn apply_parsed_events(
        &mut self,
        events: &mut Vec<ParsedEvent>,
        stopper: &mut chat::StopSequenceMatcher,
    ) -> bool {
        for pe in events.drain(..) {
            if self.apply_parsed(pe, stopper) {
                return true;
            }
        }
        false
    }

    /// Push the remaining buffered stop-sequence text, if any.
    fn flush_remaining(&mut self, stopper: &mut chat::StopSequenceMatcher) {
        let rem = stopper.flush();
        if !rem.is_empty() {
            self.message_text.push_str(&rem);
        }
    }

    /// Build the response output items in reasonng -> message -> tool-call order.
    fn build_output(&mut self) -> Vec<ResponseOutputItem> {
        let mut output = Vec::new();
        if !self.reasoning_text.is_empty() {
            output.push(ResponseOutputItem::Reasoning {
                id: format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                content: vec![ReasoningTextPart {
                    kind: "reasoning_text".into(),
                    text: self.reasoning_text.clone(),
                }],
                summary: vec![],
            });
        }
        if !self.message_text.is_empty() || self.tool_calls.is_empty() {
            output.push(ResponseOutputItem::Message {
                id: format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                role: "assistant",
                content: vec![OutputTextPart::new(self.message_text.clone())],
            });
        }
        for (call_id, name, arguments) in std::mem::take(&mut self.tool_calls) {
            output.push(ResponseOutputItem::FunctionCall {
                id: format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                call_id,
                name,
                arguments,
            });
        }
        output
    }
}

/// Incremental decode + parse pipeline of one non-streaming response.
struct NonStreamingPipe {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: chat::StopSequenceMatcher,
}

impl NonStreamingPipe {
    /// Feed one decoded text piece through the parser and the stop-sequence matcher.
    fn push_piece(&mut self, piece: &str, acc: &mut NonStreamingAccum) -> bool {
        let was_in_thinking = self.parser.is_in_thinking();
        self.parsed_events.clear();
        self.parser.push(piece, &mut self.parsed_events);
        if was_in_thinking {
            acc.reasoning_tokens += 1;
        }
        acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper)
    }

    /// Feed one engine event; `Ok(false)` termin ates the loop, `Err(msg)` is an engine error.
    fn apply(&mut self, ev: StreamEvent, acc: &mut NonStreamingAccum) -> Result<bool, String> {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                acc.known_prompt_tokens = prompt_tokens;
                acc.known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.output_tokens_seen += 1;
                let piece = text_override.unwrap_or_else(|| self.dec.push_token(token_id));
                if self.push_piece(&piece, acc) {
                    acc.usage = Some(acc.usage_snapshot());
                    return Ok(false);
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    self.parser.push(&tail, &mut self.parsed_events);
                }
                self.parser.finish(&mut self.parsed_events);
                let hit = acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper);
                if !hit {
                    acc.flush_remaining(&mut self.stopper);
                }
                if !hit && finish_reason == "length" {
                    acc.status = "incomplete";
                    acc.incomplete_details = Some(IncompleteDetails {
                        reason: "max_output_tokens",
                    });
                }
                acc.usage = Some(ResponseUsage {
                    input_tokens: prompt_tokens,
                    input_tokens_details: InputTokensDetails { cached_tokens },
                    output_tokens,
                    output_tokens_details: OutputTokensDetails {
                        reasoning_tokens: acc.reasoning_tokens,
                    },
                    total_tokens: prompt_tokens + output_tokens,
                });
                return Ok(false);
            }
            StreamEvent::Error(msg) => return Err(msg),
        }
        Ok(true)
    }
}

/// Collect a whole non-streaming response (`stream = false`) into one JSON body.
pub(crate) async fn collect_non_streaming_response(job: ResponsesSseJob) -> HttpResponse {
    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        has_tools,
        stop_sequences,
        tokenizer,
        rx,
    } = job;
    let mut pipe = NonStreamingPipe {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new_with_tools(
            Thinking::from(thinking_enabled),
            ParseTools::from(has_tools),
        ),
        parsed_events: Vec::new(),
        stopper: chat::StopSequenceMatcher::new(stop_sequences),
    };
    let mut acc = NonStreamingAccum::new(fallback_prompt_tokens);

    let mut saw_terminal = false;
    while let Ok(ev) = rx.recv_async().await {
        match pipe.apply(ev, &mut acc) {
            Ok(true) => {}
            Ok(false) => {
                saw_terminal = true;
                break;
            }
            Err(msg) => return error_response(500, msg, "server_error", None, "server_error"),
        }
    }
    // Disconnect the engine receiver as soon as the stream is done, so generation stops early.
    drop(rx);
    if !saw_terminal {
        return error_response(
            500,
            "engine stream closed unexpectedly",
            "server_error",
            None,
            "engine_closed",
        );
    }
    if !pipe.stopper.is_stopped() {
        acc.flush_remaining(&mut pipe.stopper);
    }

    let resp = ResponsesResponse {
        id: response_id,
        object: "response",
        created_at,
        status: acc.status,
        model,
        output: acc.build_output(),
        output_text: acc.message_text,
        usage: acc.usage,
        reasoning: reasoning_cfg,
        incomplete_details: acc.incomplete_details,
        error: None,
    };
    HttpResponse::json(200, &resp)
}

async fn perform_sse_effects(writer: &mut SseWriter, effects: Vec<SseEffect>) -> bool {
    for eff in effects {
        match eff {
            SseEffect::Event {
                event_type,
                sequence_number,
                body,
            } => {
                let payload = SequencedSsePayload {
                    event_type,
                    sequence_number,
                    body: &body,
                };
                if !writer.send_json_event(Some(event_type), &payload).await {
                    return false;
                }
            }
            SseEffect::DoneFrame => {}
        }
    }
    true
}

/// Stream-side accumulators of one SSE run (`/v1/responses`).
struct SseDrain {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: chat::StopSequenceMatcher,
    final_usage: Option<ResponseUsage>,
    final_status: TerminalStatus,
    final_incomplete: Option<IncompleteDetails>,
    final_error: Option<Value>,
    output_tokens_seen: usize,
    reasoning_tokens: usize,
    known_prompt_tokens: usize,
    known_cached_tokens: usize,
    saw_terminal: bool,
}

impl SseDrain {
    /// Decode one generated token, parse it, and update output / reasoning token counts.
    fn push_token(&mut self, token_id: u32, text_override: Option<String>) {
        self.output_tokens_seen += 1;
        let piece = text_override.unwrap_or_else(|| self.dec.push_token(token_id));
        let was_in_thinking = self.parser.is_in_thinking();
        self.parsed_events.clear();
        self.parser.push(&piece, &mut self.parsed_events);
        if was_in_thinking {
            self.reasoning_tokens += 1;
        }
    }

    /// `usage` block for a stop-sequence truncation using the counters collected so far.
    fn usage_snapshot(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.known_prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: self.known_cached_tokens,
            },
            output_tokens: self.output_tokens_seen,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            total_tokens: self.known_prompt_tokens + self.output_tokens_seen,
        }
    }
}

/// Apply parsed output events to the SSE machine, writing every effect to the client.
///
/// Returns `(still_open, stoppped)`: `still_open == false` means the client disconnected and the
/// caller must stop immmediately; `stoppped == true` means a stop sequence matched.
async fn dispatch_parsed(
    events: &mut Vec<ParsedEvent>,
    fsm: &mut SseMachine,
    stopper: &mut chat::StopSequenceMatcher,
    writer: &mut SseWriter,
) -> (bool, bool) {
    for pe in events.drain(..) {
        match pe {
            ParsedEvent::ReasoningDelta(d) => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDelta(d))).await {
                    return (false, false);
                }
            }
            ParsedEvent::ReasoningDone => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDone)).await {
                    return (false, false);
                }
            }
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(safe))).await
                {
                    return (false, false);
                }
                if hit {
                    return (true, true);
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                {
                    return (false, false);
                }
                if !perform_sse_effects(
                    writer,
                    fsm.step(SseInput::ToolCall {
                        call_id,
                        name,
                        arguments,
                    }),
                )
                .await
                {
                    return (false, false);
                }
            }
        }
    }
    (true, false)
}

fn mark_sse_failed(d: &mut SseDrain, message: &str) {
    d.final_status = TerminalStatus::Failed;
    d.final_usage = None;
    d.final_incomplete = None;
    d.final_error = Some(json!({ "code": "server_error", "message": message }));
}

async fn finish_responses_sse_drain(
    d: &mut SseDrain,
    fsm: &mut SseMachine,
    writer: &mut SseWriter,
    finish_reason: &str,
    counts: (usize, usize, usize),
) -> bool {
    let (prompt_tokens, cached_tokens, output_tokens) = counts;
    let tail = d.dec.flush();
    if !tail.is_empty() {
        d.parser.push(&tail, &mut d.parsed_events);
    }
    d.parser.finish(&mut d.parsed_events);
    let (open, hit) = dispatch_parsed(
        &mut d.parsed_events,
        fsm,
        &mut d.stopper,
        writer,
    )
    .await;
    if !open {
        return false;
    }
    if !hit {
        let rem = d.stopper.flush();
        if !rem.is_empty()
            && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
        {
            return false;
        }
    }
    if !hit && finish_reason == "length" {
        d.final_status = TerminalStatus::Incomplete;
        d.final_incomplete = Some(IncompleteDetails {
            reason: "max_output_tokens",
        });
    }
    d.final_usage = Some(ResponseUsage {
        input_tokens: prompt_tokens,
        input_tokens_details: InputTokensDetails { cached_tokens },
        output_tokens,
        output_tokens_details: OutputTokensDetails {
            reasoning_tokens: d.reasoning_tokens,
        },
        total_tokens: prompt_tokens + output_tokens,
    });
    d.saw_terminal = true;
    true
}

/// Drian engine events into the SSE machine until the stream closests.
///
/// Returns `true` when the caller still has to emit the terminal `response.*` + `[DONE]` frames,
/// `false` when a terminal frame (or the disconnect path) already closured the response.
async fn drian_sse_events(
    d: &mut SseDrain,
    fsm: &mut SseMachine,
    writer: &mut SseWriter,
    rx: &flume::Receiver<StreamEvent>,
) -> bool {
    loop {
        let ev = match writer.next_event(rx).await {
            SseNext::Event(ev) => ev,
            SseNext::StreamClosed => {
                if !d.saw_terminal {
                    mark_sse_failed(d, "engine stream closed unexpectedly");
                }
                return true;
            }
            SseNext::ClientDisconnected => return false,
        };
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                d.known_prompt_tokens = prompt_tokens;
                d.known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                d.push_token(token_id, text_override);
                let (open, hit) = dispatch_parsed(
                    &mut d.parsed_events,
                    fsm,
                    &mut d.stopper,
                    writer,
                )
                .await;
                if !open {
                    return false;
                }
                if hit {
                    d.saw_terminal = true;
                    d.final_usage = Some(d.usage_snapshot());
                    return true;
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                return finish_responses_sse_drain(
                    d,
                    fsm,
                    writer,
                    finish_reason,
                    (prompt_tokens, cached_tokens, output_tokens),
                )
                .await;
            }
            StreamEvent::Error(msg) => {
                d.saw_terminal = true;
                mark_sse_failed(d, &msg);
                return true;
            }
        }
    }
}

/// Drian one `/v1/responses` engine stream into verified SSE frames.
pub(crate) async fn run_responses_sse_stream(mut writer: SseWriter, job: ResponsesSseJob) {
    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        has_tools,
        stop_sequences,
        tokenizer,
        rx,
    } = job;

    let mut fsm = SseMachine::new(response_id, created_at, model, reasoning_cfg);
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitCreated)).await {
        return;
    }
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitInProgress)).await {
        return;
    }

    let mut d = SseDrain {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new_with_tools(
            Thinking::from(thinking_enabled),
            ParseTools::from(has_tools),
        ),
        parsed_events: Vec::new(),
        stopper: chat::StopSequenceMatcher::new(stop_sequences),
        final_usage: None,
        final_status: TerminalStatus::Completed,
        final_incomplete: None,
        final_error: None,
        output_tokens_seen: 0,
        reasoning_tokens: 0,
        known_prompt_tokens: fallback_prompt_tokens,
        known_cached_tokens: 0,
        saw_terminal: false,
    };
    let drain_finished = drian_sse_events(&mut d, &mut fsm, &mut writer, &rx).await;
    drop(rx);
    if !drain_finished {
        return;
    }

    let _ = perform_sse_effects(
        &mut writer,
        fsm.step(SseInput::Finish {
            status: d.final_status,
            usage: d.final_usage,
            incomplete_details: d.final_incomplete,
            error: d.final_error,
        }),
    )
    .await;
    let _ = perform_sse_effects(&mut writer, fsm.step(SseInput::EmitDone)).await;
    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}


pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
pub(crate) fn test_tiny_tokenizer() -> DeepSeekTokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 100, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 101, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 102, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 103, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 104, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 105, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 106, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 107, "content": "｜DSML｜", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 108, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "hello": 1, "sys": 2, "kernel": 3, "tma": 4, "fib": 5},
            "unk_token": "<unk>"
        }
    }"#;
    DeepSeekTokenizer::from_json_str(json).expect("build tiny test tokenizer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_engine::{EngineMode, GB300_ACTUAL_MAX_CONTEXT_TOKENS};
    use std::io::{BufRead, BufReader, Read as _, Write as _};
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::time::Duration;

    /// Whether the request asked for a final `usage` chunk before `[DONE]`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum IncludeUsage {
        /// No usage chunk is written.
        No,
        /// A final usage chunk is written before `[DONE]`.
        Yes,
    }

    impl IncludeUsage {
        /// `include_usage` spelling used in trace file names and assertion messages.
        fn as_str(self) -> &'static str {
            match self {
                Self::No => "false",
                Self::Yes => "true",
            }
        }
    }

    /// One `ChatCompletionsSse.tla` state observed on the real SSE wire.
    struct ChatTraceProgress {
        include_usage: IncludeUsage,
        phase: &'static str,
        delta_count: usize,
        tool_call_count: usize,
        engine_finish: &'static str,
        wire_finish: &'static str,
        usage_emitted: bool,
        done_emitted: bool,
        engine_rx_open: bool,
    }

    impl ChatTraceProgress {
        /// Fresh `init` state for one streaming request.
        fn new(include_usage: IncludeUsage) -> Self {
            Self {
                include_usage,
                phase: "init",
                delta_count: 0,
                tool_call_count: 0,
                engine_finish: "none",
                wire_finish: "none",
                usage_emitted: false,
                done_emitted: false,
                engine_rx_open: true,
            }
        }

        /// `everystate conform` state snaphot of the current values.
        fn state(&self) -> Value {
            json!({
                "phase": self.phase,
                "includeUsage": matches!(self.include_usage, IncludeUsage::Yes),
                "deltaCount": self.delta_count,
                "toolCallCount": self.tool_call_count,
                "stopSeqHit": false,
                "engineFinish": self.engine_finish,
                "wireFinish": self.wire_finish,
                "usageEmitted": self.usage_emitted,
                "doneEmitted": self.done_emitted,
                "engineRxOpen": self.engine_rx_open,
                "violation": "none",
            })
        }

        /// One trace step: `action` applied to `self`, recorded with the resulting state.
        fn step(&self, action: &'static str) -> Value {
            json!({ "action": action, "state": self.state() })
        }
    }

    /// Rebuild the `ChatCompletionsSse.tla` action trace from a real chat-completion SSE body.
    fn chat_trace_from_sse(sse: &str, usage: IncludeUsage) -> Vec<Value> {
        let mut p = ChatTraceProgress::new(usage);
        let mut trace = Vec::new();
        trace.push(json!({ "state": p.state() }));
        for line in sse.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                p.phase = "done";
                p.done_emitted = true;
                trace.push(p.step("EmitDone"));
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            let choices = v["choices"].as_array().unwrap();
            if choices.is_empty() && v.get("usage").is_some() && !v["usage"].is_null() {
                p.phase = "usage_sent";
                p.usage_emitted = true;
                trace.push(p.step("EmitUsageChunk"));
                continue;
            }
            let ch0 = &choices[0];
            let delta = &ch0["delta"];
            if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                p.phase = "role_sent";
                trace.push(p.step("EmitRoleChunk"));
            } else if let Some(fr) = ch0.get("finish_reason").and_then(Value::as_str) {
                p.phase = "finished";
                p.engine_rx_open = false;
                p.engine_finish = if fr == "length" { "length" } else { "stop" };
                p.wire_finish = match fr {
                    "length" => "length",
                    "tool_calls" => "tool_calls",
                    _ => "stop",
                };
                trace.push(p.step("EngineFinish"));
            } else if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for _ in tcs {
                    if p.tool_call_count < 2 {
                        p.phase = "streaming";
                        p.tool_call_count += 1;
                        trace.push(p.step("EmitToolCall"));
                    }
                }
            } else if (delta.get("content").is_some() || delta.get("reasoning_content").is_some())
                && p.delta_count < 3
            {
                p.phase = "streaming";
                p.delta_count += 1;
                trace.push(p.step("EmitContentDelta"));
            }
        }
        assert!(
            p.done_emitted,
            "the stream must emit `[DONE]` (include_usage={})",
            p.include_usage.as_str()
        );
        assert_eq!(
            p.usage_emitted,
            matches!(p.include_usage, IncludeUsage::Yes),
            "a usage chunk is emitted exactly when stream_options.include_usage asked for one"
        );
        trace
    }

    /// Run `everystate conform` against `specs/ChatCompletionsSse.tla` when the toolchain has it.
    fn chat_conform_check(trace: &[Value], usage: IncludeUsage) {
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.cfg");
        if !spec_path.exists() || !cfg_path.exists() {
            return;
        }
        if std::process::Command::new("everystate")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "ds-chat-sse-conform-{}-{}.jsonl",
            usage.as_str(),
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for line in trace {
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
            "everystate conform failed (include_usage={}):\nstdout: {}\nstderr: {}",
            usage.as_str(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn tiny_test_tokenizer() -> DeepSeekTokenizer {
        crate::test_tiny_tokenizer()
    }

    fn spawn_test_server(mode: EngineMode, admission_override: Option<EngineMode>) -> (MonoioServerHandle, ureq::Agent) {
        let engine = match admission_override {
            Some(adm) => EngineHandle::spawn_mock_for_admission_test(adm, 4).unwrap(),
            None => EngineHandle::spawn(mode, &PathBuf::new(), 4, None).unwrap(),
        };
        let state = Arc::new(AppState {
            engine,
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec![
                "current".into(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
            ],
        });
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let srv = spawn_monoio_server(addr, &state, 2).expect("spawn monoio server");
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .build();
        (srv, agent)
    }

    #[test]
    fn bootstrap_routes_use_actual_catalog_and_context_without_gpu_allocation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::Gb300Full));
        let addr = srv.local_addr();

        let resp = agent
            .get(&format!("http://{addr}/pi.sh"))
            .set("Host", "gb300.example.ts.net:8443")
            .set("X-Forwarded-Proto", "https")
            .call()
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.header("cache-control"), Some("no-store"));
        let script = resp.into_string().unwrap();
        assert!(!script.contains("@@"));
        assert!(script.contains("https://gb300.example.ts.net:8443/v1"));
        let embedded = script
            .split("<<'PI_LOCAL_MODELS'\n")
            .nth(1)
            .unwrap()
            .split("\nPI_LOCAL_MODELS")
            .next()
            .unwrap();
        let config: Value = serde_json::from_str(embedded).unwrap();
        let models = config["providers"]["ds-local"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(
            models[0]["input"],
            json!(["text", "image"]),
            "pi bootstrap must advertise both text and image modalities"
        );
        assert_eq!(models[0]["contextWindow"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));
        assert_eq!(models[0]["maxTokens"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));

        let status: Value = agent
            .get(&format!("http://{addr}/pi-status"))
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(status["is_real_model"], true);
        assert_eq!(status["supported_context"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));

        srv.shutdown_and_join();
    }

    #[test]
    fn sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill() {
        // Real TCP loopback test on Monoio `io_uring`: client reads `response.created` +
        // `response.in_progress`, then drops its TCP socket while `engine_tx` sits idle in prefill.
        // `SseWriter::next_event` must wake via `io_uring` peer-EOF read and drop `engine_rx` promptly!
        let (engine_tx, engine_rx) = flume::unbounded::<StreamEvent>();
        let tokenizer = tiny_test_tokenizer();

        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .unwrap();
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").unwrap();
                addr_tx.send(listener.local_addr().unwrap()).unwrap();
                let (stream, _) = listener.accept().await.unwrap();
                let _ = stream.set_nodelay(true);
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .unwrap();
                run_responses_sse_stream(
                    writer,
                    ResponsesSseJob {
                        response_id: "resp_disconnect_test".into(),
                        created_at: 0,
                        model: "current".into(),
                        reasoning_cfg: None,
                        fallback_prompt_tokens: 0,
                        thinking_enabled: false,
                        has_tools: false,
                        stop_sequences: Vec::new(),
                        tokenizer,
                        rx: engine_rx,
                    },
                )
                .await;
            });
        });

        let addr = addr_rx.recv().unwrap();
        let tcp = std::net::TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut reader = BufReader::new(tcp);

        let mut seen_created = false;
        let mut seen_in_progress = false;
        let mut line = String::new();
        while !(seen_created && seen_in_progress) {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF before lifecycle events");
            if line.contains("response.created") {
                seen_created = true;
            }
            if line.contains("response.in_progress") {
                seen_in_progress = true;
            }
        }
        assert!(
            !engine_tx.is_disconnected(),
            "engine receiver must stay open while SSE client is connected"
        );

        // Drop client TCP socket while engine sits idle in prefill (zero tokens sent).
        drop(reader);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !engine_tx.is_disconnected() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            engine_tx.is_disconnected(),
            "SSE disconnect during prefill wait must close engine receiver promptly"
        );
        worker.join().unwrap();
    }

    #[test]
    fn create_response_clamps_output_budget_to_the_kv_window() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::Gb300Full));
        let addr = srv.local_addr();

        // Explicit over-window max_output_tokens must clamp cleanly instead of failing.
        let r: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "max_output_tokens": GB300_ACTUAL_MAX_CONTEXT_TOKENS + 9999,
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["status"], "completed");

        // Negative temperature must fail cleanly with 400.
        let err = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "temperature": -0.5,
                "stream": false
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn stop_sequence_matcher_handles_split_boundaries_and_utf8() {
        let mut m = chat::StopSequenceMatcher::new(vec!["</STOP>".into(), "###".into()]);
        let mut emitted = String::new();
        for piece in ["héllo ", "world</", "ST", "OP>ignored"] {
            let (safe, hit) = m.push(piece);
            emitted.push_str(&safe);
            if hit {
                break;
            }
        }
        assert!(m.is_stopped());
        assert_eq!(emitted, "héllo world");
        assert_eq!(m.flush(), "");
    }

    #[test]
    fn chat_completions_streaming_nonstreaming_tools_stop_and_validation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // 1. Non-streaming JSON
        let r: Value = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Write a Rust ring buffer."}],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["object"], "chat.completion");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 0);

        // 2. Streaming SSE with include_usage=true
        let sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Say hello."}],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        assert!(sse.contains("data: [DONE]"));
        assert!(sse.contains("\"usage\""));

        // 3. Invalid n != 1 returns 400
        let err = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 2
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn metrics_endpoint_exposes_vllm_prometheus_stats_and_cache_hit_rate() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        let shared_sys = "sys kernel tma fib ".repeat(40);
        let r1: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "hello",
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        let r1_in = r1["usage"]["input_tokens"].as_u64().unwrap();
        let r1_out = r1["usage"]["output_tokens"].as_u64().unwrap();
        assert!(r1_in >= 64 && r1_out > 0);
        assert_eq!(r1["usage"]["total_tokens"].as_u64().unwrap(), r1_in + r1_out);

        let r2: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "fib",
                "stop": ["for _"],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert!(
            r2["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let chat_sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "tma"}
                ],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        let usage_chunk = chat_sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("usage").is_some() && !v["usage"].is_null())
            .expect("expected final usage chunk");
        assert!(
            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let m_resp = agent.get(&format!("http://{addr}/metrics")).call().unwrap();
        assert!(
            m_resp
                .header("content-type")
                .unwrap_or("")
                .contains("text/plain")
        );
        let body = m_resp.into_string().unwrap();
        assert!(body.contains("vllm:prefix_cache_queries_total{"));
        assert!(body.contains("vllm:prefix_cache_hits_total{"));
        assert!(body.contains("vllm:prefix_cache_hit_rate{"));
        assert!(body.contains("vllm:kv_cache_usage_perc{"));
        assert!(body.contains("vllm:spec_decode_num_drafts_total{"));
        assert!(body.contains("http_requests_total{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"} 2"));
        assert!(body.contains("http_requests_total{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"} 1"));

        srv.shutdown_and_join();
    }

    #[test]
    fn everystate_conform_chat_completions_sse_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        for usage in [IncludeUsage::No, IncludeUsage::Yes] {
            let sse = agent
                .post(&format!("http://{addr}/v1/chat/completions"))
                .send_json(json!({
                    "model": "current",
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "stream": true,
                    "stream_options": {"include_usage": matches!(usage, IncludeUsage::Yes)}
                }))
                .unwrap()
                .into_string()
                .unwrap();
            let trace = chat_trace_from_sse(&sse, usage);
            chat_conform_check(&trace, usage);
        }
        srv.shutdown_and_join();
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum UsageCheck {
        Valid,
        Violated,
    }

    fn http_surface_state(
        server_phase: &str,
        slot_route: [&str; 2],
        slot_state: [&str; 2],
        counts: (usize, usize, usize),
        last: (&str, u16),
        usage_check: UsageCheck,
    ) -> Value {
        let (http2xx, http4xx, http5xx) = counts;
        json!({
            "serverPhase": server_phase,
            "slotRoute": slot_route,
            "slotState": slot_state,
            "http2xx": http2xx,
            "http4xx": http4xx,
            "http5xx": http5xx,
            "httpTotal": http2xx + http4xx + http5xx,
            "admissionRejects": 0,
            "lastRoute": last.0,
            "lastStatus": last.1,
            "usageViolation": matches!(usage_check, UsageCheck::Violated),
            "validationViolation": false,
            "reloadDropViolation": false,
        })
    }

    fn make_responses_job(rx: flume::Receiver<StreamEvent>) -> ResponsesSseJob {
        ResponsesSseJob {
            response_id: "resp_drop_test".into(),
            created_at: 0,
            model: "current".into(),
            reasoning_cfg: None,
            fallback_prompt_tokens: 4,
            thinking_enabled: false,
            has_tools: false,
            stop_sequences: Vec::new(),
            tokenizer: tiny_test_tokenizer(),
            rx,
        }
    }

    #[test]
    fn responses_non_streaming_fails_closed_on_abrupt_engine_drop() {
        let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .enable_timer()
            .build()
            .expect("build monoio runtime");

        for send_partial in [false, true] {
            let (tx, rx) = flume::unbounded::<StreamEvent>();
            if send_partial {
                tx.send(StreamEvent::Token {
                    token_id: 1,
                    text_override: Some("partial ".into()),
                })
                .expect("send partial token");
            }
            drop(tx);

            let resp = rt.block_on(collect_non_streaming_response(make_responses_job(rx)));
            assert_eq!(
                resp.status, 500,
                "abrupt engine drop must return 500 (send_partial={send_partial})"
            );
            let body: Value = serde_json::from_slice(&resp.body).expect("parse error JSON body");
            assert_eq!(
                body["error"]["code"], "engine_closed",
                "error code must be engine_closed (send_partial={send_partial})"
            );
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum DropAfter {
        ZeroTokens,
        OneToken,
    }

    fn run_responses_sse_abrupt_drop(drop_after: DropAfter) -> String {
        let (tx, rx) = flume::unbounded::<StreamEvent>();
        if matches!(drop_after, DropAfter::OneToken) {
            tx.send(StreamEvent::Token {
                token_id: 1,
                text_override: Some("partial ".into()),
            })
            .expect("send partial token");
        }
        drop(tx);

        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .expect("build monoio runtime");
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").expect("monoio bind");
                addr_tx
                    .send(listener.local_addr().expect("local addr"))
                    .expect("send addr");
                let (stream, _) = listener.accept().await.expect("accept client");
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .expect("start SSE writer");
                run_responses_sse_stream(writer, make_responses_job(rx)).await;
            });
        });

        let addr = addr_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("receive bound addr");
        let mut tcp = std::net::TcpStream::connect(addr).expect("connect SSE test");
        tcp.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        let mut raw = String::new();
        tcp.read_to_string(&mut raw).expect("read SSE stream");
        worker.join().expect("join SSE worker");
        raw
    }

    #[test]
    fn responses_streaming_emits_failed_on_abrupt_engine_drop() {
        for drop_after in [DropAfter::ZeroTokens, DropAfter::OneToken] {
            let wire = run_responses_sse_abrupt_drop(drop_after);
            assert!(
                wire.contains("event: response.failed\n"),
                "SSE must emit response.failed on abrupt drop ({drop_after:?}): {wire}"
            );
            assert!(
                wire.contains("engine stream closed unexpectedly"),
                "SSE failure payload must explain abrupt close ({drop_after:?}): {wire}"
            );
            assert!(
                wire.contains("data: [DONE]"),
                "SSE must emit [DONE] after response.failed ({drop_after:?}): {wire}"
            );
            assert!(
                !wire.contains("response.completed"),
                "abrupt drop must never emit response.completed ({drop_after:?}): {wire}"
            );
        }
    }

    fn run_everystate_conform(spec: &str, cfg: &str, tmp_prefix: &str, trace: &[Value]) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let spec_path = root.join(spec);
        let cfg_path = root.join(cfg);
        if !spec_path.exists()
            || !cfg_path.exists()
            || std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_err()
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("{tmp_prefix}-{}.jsonl", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).expect("create everystate trace");
            for line in trace {
                writeln!(f, "{line}").expect("write everystate trace line");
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

    /// Exercises the live Monoio HTTP routes and projects observed HTTP statuses, usage bounds,
    /// and clean `shutdown_and_join()` completion into `specs/HttpApiSurface.tla` (`MaxCompletedReqs = 3`).
    #[test]
    fn everystate_conform_http_api_surface_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        for path in [
            "/",
            "/pi.sh",
            "/pi-status",
            "/metrics",
            "/v1/models",
            "/v1/models/current",
        ] {
            let r = agent
                .get(&format!("http://{addr}{path}"))
                .call()
                .expect("GET read-only route");
            assert_eq!(r.status(), 200, "GET {path} failed");
        }
        match agent.get(&format!("http://{addr}/v1/models/no-such-model")).call() {
            Err(ureq::Error::Status(404, _)) => {}
            other => panic!("expected 404, got {other:?}"),
        }

        // Record the 3 live HTTP outcomes that drive the bounded `MaxCompletedReqs = 3` trace.
        let health_status = agent
            .get(&format!("http://{addr}/health"))
            .call()
            .expect("GET /health")
            .status();
        assert_eq!(health_status, 200, "GET /health must return 200");

        let invalid_status = match agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hi", "temperature": -1.0}))
        {
            Err(ureq::Error::Status(code, _)) => code,
            other => panic!("expected HTTP 400 status, got {other:?}"),
        };
        assert_eq!(invalid_status, 400, "negative temperature must return 400");

        let gen_http = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hello", "stream": false}))
            .expect("POST /v1/responses");
        let gen_status = gen_http.status();
        assert_eq!(gen_status, 200, "valid POST /v1/responses must return 200");
        let r_resp: Value = gen_http.into_json().expect("parse /v1/responses json");
        let u = &r_resp["usage"];
        let in_tok = u["input_tokens"].as_u64().expect("input_tokens u64");
        let cached_tok = u["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .expect("cached_tokens u64");
        let out_tok = u["output_tokens"].as_u64().expect("output_tokens u64");
        let reason_tok = u["output_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .expect("reasoning_tokens u64");
        let total_tok = u["total_tokens"].as_u64().expect("total_tokens u64");
        let usage_check =
            if cached_tok <= in_tok && reason_tok <= out_tok && total_tok == in_tok + out_tok {
                UsageCheck::Valid
            } else {
                UsageCheck::Violated
            };
        assert_eq!(
            usage_check,
            UsageCheck::Valid,
            "observed usage must satisfy cached<=input, reasoning<=output, total=input+output"
        );

        srv.shutdown_and_join();

        let h2xx_1 = usize::from((200..300).contains(&health_status));
        let h4xx_1 = usize::from((400..500).contains(&invalid_status));
        let h2xx_2 = h2xx_1 + usize::from((200..300).contains(&gen_status));
        let idle = ["idle", "idle"];
        let running = ["running", "idle"];
        let resp_route = ["responses_json", "idle"];
        let trace = [
            json!({"state": http_surface_state("serving", idle, idle, (0, 0, 0), ("none", 0), UsageCheck::Valid)}),
            json!({"action": "HandleReadOnlyGet", "state": http_surface_state("serving", idle, idle, (h2xx_1, 0, 0), ("/health", health_status), UsageCheck::Valid)}),
            json!({"action": "RejectInvalidPost", "state": http_surface_state("serving", idle, idle, (h2xx_1, h4xx_1, 0), ("/v1/responses", invalid_status), UsageCheck::Valid)}),
            json!({"action": "AdmitGenerationPost", "state": http_surface_state("serving", resp_route, running, (h2xx_1, h4xx_1, 0), ("/v1/responses", invalid_status), UsageCheck::Valid)}),
            json!({"action": "BeginSighupDrain", "state": http_surface_state("draining", resp_route, running, (h2xx_1, h4xx_1, 0), ("/v1/responses", invalid_status), UsageCheck::Valid)}),
            json!({"action": "CompleteGenerationOk", "state": http_surface_state("draining", idle, idle, (h2xx_2, h4xx_1, 0), ("/v1/responses", gen_status), usage_check)}),
            json!({"action": "FinishReloadExec", "state": http_surface_state("reloaded", idle, idle, (h2xx_2, h4xx_1, 0), ("/v1/responses", gen_status), usage_check)}),
        ];
        run_everystate_conform(
            "specs/HttpApiSurface.tla",
            "specs/HttpApiSurface.cfg",
            "ds-http-api-surface-conform",
            &trace,
        );
    }
}
