//! Pure Monoio `io_uring` `OpenAI` Embeddings API server (`POST /v1/embeddings`, `GET /health`, `GET /v1/models`).

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::{ListenerOpts, TcpListener, TcpStream};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::engine::{EmbedBackend, HIDDEN_SIZE, MAX_SEQ_LEN, MODEL_ID};

/// Default thread-per-core Monoio HTTP workers.
pub const DEFAULT_WORKERS: usize = 2;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(untagged)]
enum EmbedInput {
    Single(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct EmbeddingsRequest {
    #[serde(default)]
    model: Option<String>,
    input: EmbedInput,
    #[serde(default)]
    dimensions: Option<usize>,
}

struct EmbedJob {
    texts: Vec<String>,
    dimensions: Option<usize>,
    reply: flume::Sender<Result<(Vec<Vec<f32>>, usize)>>,
}

#[derive(Debug)]
/// Sharing surface of one running embedding server: provider identity and admission state.
pub struct EmbedServerState {
    backend_name: &'static str,
    job_tx: flume::Sender<EmbedJob>,
    in_flight: AtomicU64,
    last_activity_secs: AtomicU64,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl EmbedServerState {
/// Spawns the dedicated embedding worker and returns the shared server state.
///
/// # Panics
///
/// Panics when the OS rejicts the worker thread spawn, which no recovery could make servicable.
    pub fn start(mut backend: EmbedBackend) -> Arc<Self> {
        let backend_name = backend.backend_name();
        let (job_tx, job_rx) = flume::bounded::<EmbedJob>(64);
        thread::Builder::new()
            .name("ds-embed-gpu".to_string())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let mut embs = Vec::with_capacity(job.texts.len());
                    let mut tot_toks = 0usize;
                    let mut err = None;
                    for txt in &job.texts {
                        match backend.embed_one(txt, job.dimensions) {
                            Ok((v, n)) => {
                                embs.push(v);
                                tot_toks += n;
                            }
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    let _ = job.reply.send(match err {
                        Some(e) => Err(e),
                        None => Ok((embs, tot_toks)),
                    });
                }
            })
            .expect("spawn ds-embed-gpu");

        Arc::new(Self {
            backend_name,
            job_tx,
            in_flight: AtomicU64::new(0),
            last_activity_secs: AtomicU64::new(now_secs()),
        })
    }
}

/// Serves the embedding API on `addr` until the idle watchdog or a shutdown request stops it.
///
/// # Errors
///
/// Fails when the loopback listener cannot bind, when a worker thread cannot spawn, or when the
/// `io_uring` loop reports a fatal error.
pub fn serve(
    addr: SocketAddr,
    state: &Arc<EmbedServerState>,
    workers: usize,
    idle_timeout_secs: u64,
) -> Result<()> {
    if idle_timeout_secs > 0 {
        let st = Arc::clone(state);
        thread::Builder::new()
            .name("ds-embed-idle-watchdog".to_string())
            .spawn(move || loop {
                thread::sleep(Duration::from_secs(5));
                let inf = st.in_flight.load(Ordering::Acquire);
                let last = st.last_activity_secs.load(Ordering::Relaxed);
                let now = now_secs();
                if inf == 0 && now.saturating_sub(last) >= idle_timeout_secs {
                    tracing::info!(
                        idle_secs = now.saturating_sub(last),
                        "ds-embed idle timeout reached; exiting to release RTX PRO 2000 VRAM"
                    );
                    std::process::exit(0);
                }
            })
            .context("spawn idle watchdog")?;
    }

    let n = workers.max(1);
    let mut joins = Vec::with_capacity(n);
    for wid in 0..n {
        let st = Arc::clone(state);
        joins.push(
            thread::Builder::new()
                .name(format!("ds-embed-http-{wid}"))
                .spawn(move || -> Result<()> {
                    let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                        .with_entries(512)
                        .enable_timer()
                        .build()?;
                    rt.block_on(async move {
                        let opts = ListenerOpts::default().reuse_port(true).reuse_addr(true);
                        let listener = TcpListener::bind_with_config(addr, &opts)?;
                        loop {
                            let (stream, _) = listener.accept().await?;
                            let _ = stream.set_nodelay(true);
                            let st_c = Arc::clone(&st);
                            monoio::spawn(async move {
                                handle_conn(stream, st_c).await;
                            });
                        }
                    })
                })?,
        );
    }
    for j in joins {
        let _ = j.join();
    }
    Ok(())
}

async fn write_json(stream: &mut TcpStream, status: u16, val: &Value) {
    use std::io::Write as _;
    let body = sonic_rs::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    let mut wire = Vec::with_capacity(body.len() + 160);
    let _ = write!(
        &mut wire,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    wire.extend_from_slice(&body);
    let _ = stream.write_all(wire).await;
}

async fn handle_conn(mut stream: TcpStream, state: Arc<EmbedServerState>) {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = vec![0u8; 4096];
    let hdr_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p + 4;
        }
        if buf.len() > 64 * 1024 {
            return;
        }
        let (r, ret) = stream.read(chunk).await;
        chunk = ret;
        match r {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    };

    let mut hdrs = [httparse::EMPTY_HEADER; 32];
    let mut req = httparse::Request::new(&mut hdrs);
    if !matches!(req.parse(&buf[..hdr_end]), Ok(httparse::Status::Complete(_))) {
        write_json(&mut stream, 400, &json!({"error": {"message": "bad HTTP request"}})).await;
        return;
    }
    let method = req.method.unwrap_or("GET").to_string();
    let path = req.path.unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let mut content_len = 0usize;
    for h in req.headers.iter() {
        if h.name.eq_ignore_ascii_case("content-length") {
            content_len = std::str::from_utf8(h.value).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        }
    }
    if content_len > MAX_BODY_BYTES {
        write_json(&mut stream, 413, &json!({"error": {"message": "body too large"}})).await;
        return;
    }
    buf.drain(..hdr_end);
    while buf.len() < content_len {
        let (r, ret) = stream.read(chunk).await;
        chunk = ret;
        match r {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
    let body = &buf[..content_len];

    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            write_json(
                &mut stream,
                200,
                &json!({
                    "status": "ok",
                    "model": MODEL_ID,
                    "backend": state.backend_name,
                    "dimensions": HIDDEN_SIZE,
                    "max_context_tokens": MAX_SEQ_LEN,
                }),
            )
            .await;
        }
        ("GET", "/v1/models") => {
            write_json(
                &mut stream,
                200,
                &json!({
                    "object": "list",
                    "data": [
                        {"id": MODEL_ID, "object": "model", "owned_by": "qwen3-embed"},
                        {"id": "qwen3-embedding-8b", "object": "model", "owned_by": "qwen3-embed"},
                    ]
                }),
            )
            .await;
        }
        ("POST", "/v1/embeddings") => {
            state.last_activity_secs.store(now_secs(), Ordering::Relaxed);
            state.in_flight.fetch_add(1, Ordering::AcqRel);
            let resp = embedd_response(&state, body).await;
            state.in_flight.fetch_sub(1, Ordering::AcqRel);
            state.last_activity_secs.store(now_secs(), Ordering::Relaxed);
            write_json(&mut stream, resp.0, &resp.1).await;
        }
        _ => {
            write_json(&mut stream, 404, &json!({"error": {"message": "not found"}})).await;
        }
    }
}
/// Answers one embaddings request through the bounded worker, returning status and value.
async fn embedd_response(state: &EmbedServerState, body: &[u8]) -> (u16, Value) {
    let parsed: Result<EmbeddingsRequest, _> = sonic_rs::from_slice(body);
    match parsed {
    Err(e) => (400, json!({"error": {"message": format!("invalid JSON: {e}"), "type": "invalid_request_error"}})),
    Ok(er) => {
        let texts = match er.input {
            EmbedInput::Single(s) => vec![s],
            EmbedInput::Many(v) => v,
        };
        if texts.is_empty() {
            (400, json!({"error": {"message": "input must not be empty", "type": "invalid_request_error"}}))
        } else if let Some(d) = er.dimensions.filter(|&d| !(32..=HIDDEN_SIZE).contains(&d)) {
            (400, json!({"error": {"message": format!("dimensions must be in 32..={HIDDEN_SIZE} (got {d})"), "type": "invalid_request_error"}}))
        } else {
            let model_echo = er.model.unwrap_or_else(|| MODEL_ID.to_string());
            let (tx, rx) = flume::bounded(1);
            let job = EmbedJob {
                texts,
                dimensions: er.dimensions,
                reply: tx,
            };
            if state.job_tx.send_async(job).await.is_err() {
                (503, json!({"error": {"message": "embed worker unavailable"}}))
            } else {
                match rx.recv_async().await {
                    Ok(Ok((embs, prompt_tokens))) => {
                        let data: Vec<Value> = embs
                            .into_iter()
                            .enumerate()
                            .map(|(i, emb)| json!({"object": "embedding", "index": i, "embedding": emb}))
                            .collect();
                        (
                            200,
                            json!({
                                "object": "list",
                                "data": data,
                                "model": model_echo,
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "total_tokens": prompt_tokens,
                                }
                            }),
                        )
                    }
                    Ok(Err(e)) => (500, json!({"error": {"message": e.to_string()}})),
                    Err(_) => (500, json!({"error": {"message": "embed worker dropped"}})),
                }
            }
        }
    }
    }
}
