//! Pure Monoio (`io_uring`) + `flume` HTTP/1.1 decision server for `ds-d1`.
//!
//! Zero Tokio, zero Axum, zero Hyper, zero Tower:
//! - `workers` thread-per-core Monoio `io_uring` HTTP workers (`SO_REUSEPORT`).
//! - One dedicated GPU/inference worker thread draining a bounded `flume` channel
//!   (capacity `max_concurrent`), returning `503 server_busy` immediately when full.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use indexmap::IndexMap;
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::{ListenerOpts, TcpListener, TcpStream};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::engine::{DecisionService, build_decision_response};
use crate::nums::{count_u64, tokens_usize};
use crate::prompt::{MAX_CONTEXT_TOKENS, PreparedDecision, QuestionSpec};

/// 16 MiB body cap (sufficient for 32,768-token text/JSON states).
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Bounded in-flight decision requests (matching `specs/DecisionEndpoint.tla`).
pub const MAX_CONCURRENT_DECISIONS: usize = 8;
/// Default thread-per-core Monoio HTTP workers.
pub const DEFAULT_HTTP_WORKERS: usize = 2;

#[derive(Debug)]
/// Lock-free decision counters the `/metrics` and `/health` surfaces scrape.
pub struct DecisionMetrics {
/// Admitted `2xx` responses.
    pub http_2xx: AtomicU64,
/// Client-side `4xx` responses.
    pub http_4xx: AtomicU64,
/// Server-side `5xx` responses.
    pub http_5xx: AtomicU64,
/// Decisions that reached the backend and completed.
    pub decisions_total: AtomicU64,
/// Input tokens the completed decisions carried.
    pub input_tokens_total: AtomicU64,
/// Requests rejicted by the bounded admission cap.
    pub admission_rejects: AtomicU64,
/// Requests currently in flight (never above `max_concurrent`).
    pub in_flight: AtomicU64,
}

impl Default for DecisionMetrics {
    fn default() -> Self {
        Self {
            http_2xx: AtomicU64::new(0),
            http_4xx: AtomicU64::new(0),
            http_5xx: AtomicU64::new(0),
            decisions_total: AtomicU64::new(0),
            input_tokens_total: AtomicU64::new(0),
            admission_rejects: AtomicU64::new(0),
            in_flight: AtomicU64::new(0),
        }
    }
}

struct DecisionJob {
    prepared: Vec<PreparedDecision>,
    reply_tx: flume::Sender<anyhow::Result<Vec<Value>>>,
}

#[derive(Debug)]
/// Sharing surface of one running decision server: provider, counters, admission state.
pub struct AppState {
/// The loaded provider this server serves (tokenizer plus backend).
    pub service: DecisionService,
/// Lock-free counters every response updates.
    pub metrics: DecisionMetrics,
/// `true` once the provider finished loading and the worker is draining.
    pub ready: AtomicBool,
/// Bounded in-flight decision cap (`MAX_CONCURRENT_DECISIONS` unless narrowed by the operator).
    pub max_concurrent: usize,
/// Last activity epoch second, used by the idle watchdog.
    pub last_activity_secs: AtomicU64,
    job_tx: flume::Sender<DecisionJob>,
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl AppState {
/// Spawns the dedicated decision worker and returns the shared server state.
///
/// # Panics
///
/// Panics when the OS rejicts the worker thread spawn, which no recovery could make servicable.
    pub fn new(service: DecisionService, max_concurrent: usize) -> Arc<Self> {
        let (job_tx, job_rx) = flume::bounded::<DecisionJob>(max_concurrent);
        let backend = Arc::clone(&service.backend);

        // Dedicated inference worker thread with dynamic flume micro-batching:
        // drains pending single-question jobs via try_recv() and packs them into
        // one zero-padding TreeSchedule forward pass on RTX PRO 2000.
        thread::Builder::new()
            .name("ds-d1-worker".to_string())
            .spawn(move || {
                while let Ok(first) = job_rx.recv() {
                    let mut batch = vec![first];
                    while batch.len() < max_concurrent {
                        match job_rx.try_recv() {
                            Ok(j) => batch.push(j),
                            Err(_) => break,
                        }
                    }

                    // Separate packable single-question jobs from multi-question / batch jobs.
                    let mut single_indices = Vec::new();
                    for (i, j) in batch.iter().enumerate() {
                        if j.prepared.len() == 1 && j.prepared[0].branch_ids.len() == 1 {
                            single_indices.push(i);
                        }
                    }

                    let mut replies: Vec<Option<anyhow::Result<Vec<Value>>>> =
                        (0..batch.len()).map(|_| None).collect();

                    if single_indices.len() > 1 {
                        let refs: Vec<&PreparedDecision> = single_indices
                            .iter()
                            .map(|&i| &batch[i].prepared[0])
                            .collect();
                        match backend.eval_packed_single(&refs) {
                            Ok(all_probs) => {
                                for (&job_i, probs) in single_indices.iter().zip(all_probs.iter()) {
                                    let resp = build_decision_response(&batch[job_i].prepared[0], probs);
                                    replies[job_i] = Some(Ok(vec![resp]));
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                for &job_i in &single_indices {
                                    replies[job_i] = Some(Err(anyhow!("{msg}")));
                                }
                            }
                        }
                    }

                    for (i, job) in batch.into_iter().enumerate() {
                        let res = match replies[i].take() {
                            Some(r) => r,
                            None => (|| -> anyhow::Result<Vec<Value>> {
                                let mut out = Vec::with_capacity(job.prepared.len());
                                for p in &job.prepared {
                                    let probs = backend.eval_prepared(p)?;
                                    out.push(build_decision_response(p, &probs));
                                }
                                Ok(out)
                            })(),
                        };
                        let _ = job.reply_tx.send(res);
                    }
                }
            })
            .expect("spawn ds-d1-worker thread");

        Arc::new(Self {
            service,
            metrics: DecisionMetrics::default(),
            ready: AtomicBool::new(true),
            max_concurrent,
            last_activity_secs: AtomicU64::new(now_epoch_secs()),
            job_tx,
        })
    }
}

#[derive(Debug)]
/// One HTTP response: status, content type, and the serialized body.
pub struct HttpResponse {
/// HTTP status code sent to the client.
    pub status: u16,
/// `Content-Type` of the body.
    pub content_type: &'static str,
/// Serialized body bythes.
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn json(status: u16, value: &Value) -> Self {
        let body = sonic_rs::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        Self {
            status,
            content_type: "application/json",
            body,
        }
    }

    fn text(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            content_type,
            body: body.into(),
        }
    }

    fn error(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self::json(
            status,
            &json!({
                "error": {
                    "code": code,
                    "message": message.into(),
                }
            }),
        )
    }
}

#[expect(
    clippy::match_same_arms,
    reason = "the wildcard is the HTTP status-line fallback: an unknown code still needs a syntactically valid reason phrase, and naming it `OK` keeps that phrase unchanged"
)]
fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

#[derive(Debug, Deserialize)]
/// One decision request exactly as `LiquidAI/d1-3B`'s `api.py` accepts it.
pub struct DecisionRequest {
    #[serde(default)]
/// Optional state the questions are asked about.
    pub state: Option<Value>,
/// Ordered question map, in the order the branches are queued.
    pub questions: IndexMap<String, QuestionSpec>,
    #[serde(default)]
/// Optional images; rejicted, because the decision provider is text-only.
    pub images: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
/// Batched form of `DecisionRequest` (`{ "requests": [ ... ] }`).
pub struct BatchDecisionRequest {
/// One decision request per batched entrie.
    pub requests: Vec<DecisionRequest>,
}

fn validate_and_prepare(
    state: &AppState,
    req: &DecisionRequest,
) -> Result<PreparedDecision, HttpResponse> {
    if let Some(imgs) = &req.images
        && !imgs.is_empty() {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return Err(HttpResponse::error(
                400,
                "images_not_supported",
                "image inputs are not yet supported on ds-d1; send text/JSON state only",
            ));
        }
    match PreparedDecision::prepare(&state.service.tokenizer, &req.state, &req.questions) {
        Ok(p) => Ok(p),
        Err(e) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            let msg = e.to_string();
            let code = if msg.contains("context_length_exceeded") {
                "context_length_exceeded"
            } else {
                "invalid_request"
            };
            Err(HttpResponse::error(400, code, msg))
        }
    }
}

struct InFlightGuard<'a>(&'a DecisionMetrics);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Dispatch one HTTP request against `AppState` (usable both from Monoio `io_uring`
/// connections and directly in fast CPU unit tests).
pub async fn handle_request(
    state: &AppState,
    method: &str,
    raw_path: &str,
    body: &[u8],
) -> HttpResponse {
    let path = raw_path.split('?').next().unwrap_or(raw_path);
    let resp = dispatch_route(state, method, path, body).await;
    if (200..300).contains(&resp.status) {
        state.metrics.http_2xx.fetch_add(1, Ordering::Relaxed);
    } else if (400..500).contains(&resp.status) {
        state.metrics.http_4xx.fetch_add(1, Ordering::Relaxed);
    } else if resp.status >= 500 {
        state.metrics.http_5xx.fetch_add(1, Ordering::Relaxed);
    }
    resp
}

async fn dispatch_route(
    state: &AppState,
    method: &str,
    path: &str,
    body: &[u8],
) -> HttpResponse {
    if method == "OPTIONS" {
        return HttpResponse::text(204, "text/plain", Vec::new());
    }

    match (method, path) {
        ("GET", "/health") => {
            if !state.ready.load(Ordering::Acquire) {
                return HttpResponse::error(503, "not_ready", "engine not ready");
            }
            HttpResponse::json(
                200,
                &json!({
                    "status": "ok",
                    "model": state.service.model_id,
                    "backend": state.service.backend.backend_name(),
                    "max_context_tokens": MAX_CONTEXT_TOKENS,
                }),
            )
        }
        ("GET", "/metrics") => {
            let m = &state.metrics;
            let text = format!(
                "# TYPE d1_http_requests_total counter\n                 d1_http_requests_total{{class=\"2xx\"}} {}\n                 d1_http_requests_total{{class=\"4xx\"}} {}\n                 d1_http_requests_total{{class=\"5xx\"}} {}\n                 # TYPE d1_decisions_total counter\n                 d1_decisions_total {}\n                 # TYPE d1_input_tokens_total counter\n                 d1_input_tokens_total {}\n                 # TYPE d1_admission_rejects_total counter\n                 d1_admission_rejects_total {}\n                 # TYPE d1_in_flight gauge\n                 d1_in_flight {}\n",
                m.http_2xx.load(Ordering::Relaxed),
                m.http_4xx.load(Ordering::Relaxed),
                m.http_5xx.load(Ordering::Relaxed),
                m.decisions_total.load(Ordering::Relaxed),
                m.input_tokens_total.load(Ordering::Relaxed),
                m.admission_rejects.load(Ordering::Relaxed),
                m.in_flight.load(Ordering::Relaxed),
            );
            HttpResponse::text(200, "text/plain; version=0.0.4; charset=utf-8", text)
        }
        ("GET", "/v1/models") => {
            let data: Vec<Value> = state
                .service
                .served_models
                .iter()
                .map(|id| {
                    json!({
                        "id": id,
                        "object": "model",
                        "owned_by": "LiquidAI",
                        "max_context_tokens": MAX_CONTEXT_TOKENS,
                    })
                })
                .collect();
            HttpResponse::json(200, &json!({ "object": "list", "data": data }))
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            if state.service.served_models.iter().any(|m| m == id) {
                HttpResponse::json(
                    200,
                    &json!({
                        "id": id,
                        "object": "model",
                        "owned_by": "LiquidAI",
                        "max_context_tokens": MAX_CONTEXT_TOKENS,
                    }),
                )
            } else {
                HttpResponse::error(404, "model_not_found", format!("unknown model '{id}'"))
            }
        }
        ("POST", "/v1/decisions" | "/v1/systemone") => handle_single_decision(state, body).await,
        ("POST", "/v1/decisions/batch") => handle_batch_decision(state, body).await,
        _ => HttpResponse::error(404, "not_found", format!("unknown route {method} {path}")),
    }
}

async fn submit_jobs(
    state: &AppState,
    prepared: Vec<PreparedDecision>,
) -> Result<Vec<Value>, HttpResponse> {
    state
        .last_activity_secs
        .store(now_epoch_secs(), Ordering::Relaxed);
    // Bounded admission: atomic in-flight cap + bounded flume channel.
    let prev = state.metrics.in_flight.fetch_add(1, Ordering::AcqRel);
    if tokens_usize(prev) >= state.max_concurrent {
        state.metrics.in_flight.fetch_sub(1, Ordering::AcqRel);
        state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
        return Err(HttpResponse::error(
            503,
            "server_busy",
            format!("max concurrent decisions ({}) reached", state.max_concurrent),
        ));
    }
    let _guard = InFlightGuard(&state.metrics);

    let (reply_tx, reply_rx) = flume::bounded(1);
    if state
        .job_tx
        .try_send(DecisionJob { prepared, reply_tx })
        .is_err()
    {
        state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
        return Err(HttpResponse::error(
            503,
            "server_busy",
            format!("max concurrent decisions ({}) reached", state.max_concurrent),
        ));
    }

    match reply_rx.recv_async().await {
        Ok(Ok(vals)) => Ok(vals),
        Ok(Err(e)) => Err(HttpResponse::error(500, "inference_error", e.to_string())),
        Err(_) => Err(HttpResponse::error(
            500,
            "worker_closed",
            "decision worker exited",
        )),
    }
}

async fn handle_single_decision(state: &AppState, body: &[u8]) -> HttpResponse {
    if !state.ready.load(Ordering::Acquire) {
        return HttpResponse::error(503, "not_ready", "engine not ready");
    }
    let req: DecisionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return HttpResponse::error(400, "invalid_json", e.to_string());
        }
    };
    let prepared = match validate_and_prepare(state, &req) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let input_tokens = count_u64(prepared.input_tokens);

    match submit_jobs(state, vec![prepared]).await {
        Ok(mut vals) => {
            state.metrics.decisions_total.fetch_add(1, Ordering::Relaxed);
            state
                .metrics
                .input_tokens_total
                .fetch_add(input_tokens, Ordering::Relaxed);
            HttpResponse::json(200, &vals.pop().unwrap_or_else(|| json!({})))
        }
        Err(resp) => resp,
    }
}

async fn handle_batch_decision(state: &AppState, body: &[u8]) -> HttpResponse {
    if !state.ready.load(Ordering::Acquire) {
        return HttpResponse::error(503, "not_ready", "engine not ready");
    }
    let batch: BatchDecisionRequest = match serde_json::from_slice(body) {
        Ok(b) => b,
        Err(e) => {
            state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
            return HttpResponse::error(400, "invalid_json", e.to_string());
        }
    };
    if batch.requests.is_empty() {
        state.metrics.admission_rejects.fetch_add(1, Ordering::Relaxed);
        return HttpResponse::error(400, "invalid_request", "requests must be non-empty");
    }

    let mut prepared_list = Vec::with_capacity(batch.requests.len());
    for req in &batch.requests {
        match validate_and_prepare(state, req) {
            Ok(p) => prepared_list.push(p),
            Err(resp) => return resp,
        }
    }
    let tok_sum: u64 = prepared_list.iter().map(|p| count_u64(p.input_tokens)).sum();
    let count = count_u64(prepared_list.len());

    match submit_jobs(state, prepared_list).await {
        Ok(results) => {
            state.metrics.decisions_total.fetch_add(count, Ordering::Relaxed);
            state
                .metrics
                .input_tokens_total
                .fetch_add(tok_sum, Ordering::Relaxed);
            HttpResponse::json(200, &json!({ "results": results }))
        }
        Err(resp) => resp,
    }
}

// ---------------------------------------------------------------------------
// Monoio io_uring HTTP/1.1 server
// ---------------------------------------------------------------------------

/// Serves the decision API on `addr` until the idle watchdog or a shutdown request stops it.
///
/// # Errors
///
/// Fails when the loopback listener cannot bind, when a worker thread cannot spawn, or when the
/// `io_uring` loop reports a fatal error.
pub fn serve(
    addr: SocketAddr,
    state: &Arc<AppState>,
    workers: usize,
    idle_timeout_secs: u64,
) -> Result<()> {
    if idle_timeout_secs > 0 {
        let st = Arc::clone(state);
        thread::Builder::new()
            .name("ds-d1-idle-watchdog".to_string())
            .spawn(move || loop {
                thread::sleep(Duration::from_secs(5));
                let in_flight = st.metrics.in_flight.load(Ordering::Acquire);
                let last = st.last_activity_secs.load(Ordering::Relaxed);
                let now = now_epoch_secs();
                if in_flight == 0 && now.saturating_sub(last) >= idle_timeout_secs {
                    tracing::info!(
                        idle_secs = now.saturating_sub(last),
                        "ds-d1 idle timeout reached; exiting to unload RTX PRO 2000 VRAM"
                    );
                    std::process::exit(0);
                }
            })
            .context("spawn idle watchdog")?;
    }
    let n_workers = workers.max(1);
    let mut handles: Vec<JoinHandle<Result<()>>> = Vec::with_capacity(n_workers);

    for idx in 0..n_workers {
        let st = Arc::clone(state);
        let h = thread::Builder::new()
            .name(format!("ds-d1-http-{idx}"))
            .spawn(move || {
                let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                    .enable_timer()
                    .build()
                    .context("build monoio runtime")?;
                rt.block_on(run_worker(addr, st))
            })
            .context("spawn monoio worker")?;
        handles.push(h);
    }

    for h in handles {
        h.join()
            .map_err(|_| anyhow!("monoio worker thread panicked"))??;
    }
    Ok(())
}

async fn run_worker(addr: SocketAddr, state: Arc<AppState>) -> Result<()> {
    let opts = ListenerOpts::new().reuse_addr(true).reuse_port(true);
    let listener = TcpListener::bind_with_config(addr, &opts)
        .with_context(|| format!("bind {addr}"))?;

    loop {
        let (stream, _) = listener.accept().await.context("accept TCP connection")?;
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        monoio::spawn(async move {
            handle_connection(stream, st).await;
        });
    }
}

async fn handle_connection(mut stream: TcpStream, state: Arc<AppState>) {
    let mut read_buf = Vec::with_capacity(4096);
    let mut chunk = Vec::with_capacity(4096);

    loop {
        let Some((method, path, body, keep_alive, consumed)) =
            read_http_request(&mut stream, &mut read_buf, &mut chunk).await
        else {
            return;
        };

        let resp = if body.len() > MAX_BODY_BYTES {
            state.metrics.http_4xx.fetch_add(1, Ordering::Relaxed);
            HttpResponse::error(413, "payload_too_large", "request body exceeds 16 MiB")
        } else {
            handle_request(&state, &method, &path, &body).await
        };

        read_buf.drain(..consumed);

        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let header_str = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n\r\n",
            resp.status,
            status_reason(resp.status),
            resp.content_type,
            resp.body.len(),
            conn_hdr,
        );
        let mut wire = Vec::with_capacity(header_str.len() + resp.body.len());
        wire.extend_from_slice(header_str.as_bytes());
        wire.extend_from_slice(&resp.body);

        let (res, _) = stream.write_all(wire).await;
        if res.is_err() || !keep_alive {
            return;
        }
    }
}

async fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    chunk: &mut Vec<u8>,
) -> Option<(String, String, Vec<u8>, bool, usize)> {
    let header_end = loop {
        if let Some(pos) = find_header_end(buf) {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return None;
        }
        chunk.clear();
        let tmp = std::mem::take(chunk);
        let (res, returned) = stream.read(tmp).await;
        *chunk = returned;
        let n = res.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut headers);
    match req.parse(&buf[..header_end]) {
        Ok(httparse::Status::Complete(_)) => {}
        _ => return None,
    }

    let method = req.method?.to_string();
    let path = req.path?.to_string();
    let mut content_length = 0usize;
    let mut keep_alive = req.version.unwrap_or(1) == 1;

    for h in req.headers.iter() {
        if h.name.eq_ignore_ascii_case("content-length") {
            if let Ok(s) = std::str::from_utf8(h.value) {
                content_length = s.trim().parse().unwrap_or(0);
            }
        } else if h.name.eq_ignore_ascii_case("connection")
            && let Ok(s) = std::str::from_utf8(h.value) {
                if s.eq_ignore_ascii_case("close") {
                    keep_alive = false;
                } else if s.eq_ignore_ascii_case("keep-alive") {
                    keep_alive = true;
                }
            }
    }

    if content_length > MAX_BODY_BYTES {
        return Some((method, path, vec![0u8; MAX_BODY_BYTES + 1], false, buf.len()));
    }

    let total_needed = header_end + content_length;
    while buf.len() < total_needed {
        chunk.clear();
        let tmp = std::mem::take(chunk);
        let (res, returned) = stream.read(tmp).await;
        *chunk = returned;
        let n = res.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    }

    let body = buf[header_end..total_needed].to_vec();
    Some((method, path, body, keep_alive, total_needed))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4)
}
