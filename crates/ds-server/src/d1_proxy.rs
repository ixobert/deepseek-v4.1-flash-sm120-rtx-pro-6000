//! Mutually-exclusive lazy sidecar proxy on RTX PRO 2000 Blackwell (16 GiB VRAM):
//!   - `ds-d1` (`127.0.0.1:18003`): `LiquidAI/d1-3B` BF16 (`~5.82 GiB`) for `/v1/decisions`, `/v1/systemone`, `/v1/decisions/batch`
//!   - `ds-embed` (`127.0.0.1:18004`): `Qwen/Qwen3-Embedding-8B` BF16 (`~12.62 GiB` VRAM + `1.18 GiB` host mmap) for `/v1/embeddings`
//!
//! Safety invariants (formally verified in `specs/D1Sidecar.tla`):
//! - Zero RTX 2000 VRAM used until first decision or embedding request arrives.
//! - Mutual exclusion: before spawning one sidecar, cleanly stops the other so RTX 2000
//!   never OOMs (`5.82 + 12.62 > 15.44 GiB`).
//! - Strict GPU isolation: spawns with `CUDA_DEVICE_MODALITY` removed and
//!   `CUDA_VISIBLE_DEVICES=RTX2000_UUID` (never mixes GB300 ATS and RTX 2000 HMM).
//! - 15-minute (`900s`) idle auto-unload on both sidecars.
//! - Once running, forwards directly over native Monoio `io_uring` `TcpStream` (0 OS threads/req).

use std::io::{Read, Write};
use std::net::TcpStream as StdTcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
use monoio::net::TcpStream as MonoioTcpStream;
use tracing::info;

use crate::http::HttpResponse;
use crate::{DispatchResult, error_response};

const SIDECAR_HOST: &str = "127.0.0.1";
const D1_PORT: u16 = 18003;
const EMBED_PORT: u16 = 18004;
const IDLE_TIMEOUT_SECS: u64 = 900; // 15 minutes
const RTX2000_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SidecarKind {
    D1,
    Embed,
}

impl SidecarKind {
    fn bin_name(self) -> &'static str {
        match self {
            Self::D1 => "ds-d1",
            Self::Embed => "ds-embed",
        }
    }
    fn port(self) -> u16 {
        match self {
            Self::D1 => D1_PORT,
            Self::Embed => EMBED_PORT,
        }
    }
}

struct ActiveSidecar {
    kind: SidecarKind,
    child: Child,
}

struct RtxSidecarMux {
    active: Mutex<Option<ActiveSidecar>>,
}

impl RtxSidecarMux {
    fn global() -> &'static Self {
        static MUX: OnceLock<RtxSidecarMux> = OnceLock::new();
        MUX.get_or_init(|| RtxSidecarMux {
            active: Mutex::new(None),
        })
    }

    fn resolve_binary(kind: SidecarKind) -> Result<PathBuf> {
        let name = kind.bin_name();
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent() {
                let sibling = dir.join(name);
                if sibling.is_file() {
                    return Ok(sibling);
                }
            }
        let fallback = PathBuf::from(format!("./target/release/{name}"));
        if fallback.is_file() {
            return Ok(fallback);
        }
        bail!("{name} binary not found next to ds or at ./target/release/{name}");
    }

    fn is_kind_alive(&self, kind: SidecarKind) -> bool {
        let mut guard = self
        .active
        .lock()
        .expect("d1 sidecar mutex is never poisoned");
        if let Some(act) = guard.as_mut()
            && act.kind == kind {
                if matches!(act.child.try_wait(), Ok(None)) {
                    return true;
                }
                let _ = act.child.wait();
                *guard = None;
            }
        false
    }

    fn ensure_running(&self, kind: SidecarKind) -> Result<()> {
        let mut guard = self
        .active
        .lock()
        .expect("d1 sidecar mutex is never poisoned");
        if let Some(act) = guard.as_mut() {
            if act.kind == kind && matches!(act.child.try_wait(), Ok(None)) {
                return Ok(());
            }
            // Mutual exclusion: stop any other RTX PRO 2000 sidecar cleanly before spawning!
            let _ = act.child.kill();
            let _ = act.child.wait();
            *guard = None;
        }

        let port = kind.port();
        if probe_health(port) {
            return Ok(());
        }

        let bin = Self::resolve_binary(kind)?;
        info!(
            sidecar = kind.bin_name(),
            bin = %bin.display(),
            port,
            idle_timeout_secs = IDLE_TIMEOUT_SECS,
            "lazy-spawning RTX PRO 2000 Blackwell sidecar"
        );
        let child = Command::new(&bin)
            .args([
                "--host",
                SIDECAR_HOST,
                "--port",
                &port.to_string(),
                "--idle-timeout-secs",
                &IDLE_TIMEOUT_SECS.to_string(),
            ])
            .env_remove("CUDA_DEVICE_MODALITY")
            .env("CUDA_VISIBLE_DEVICES", RTX2000_UUID)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawn {}", bin.display()))?;
        *guard = Some(ActiveSidecar { kind, child });

        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if probe_health(port) {
                return Ok(());
            }
            if let Some(act) = guard.as_mut()
                && let Ok(Some(status)) = act.child.try_wait() {
                    *guard = None;
                    bail!("{} exited during startup with status {status}", kind.bin_name());
                }
            std::thread::sleep(Duration::from_millis(50));
        }
        bail!(
            "timed out waiting for {} /health on {SIDECAR_HOST}:{port}",
            kind.bin_name()
        );
    }

    fn shutdown(&self) {
        let mut guard = self
        .active
        .lock()
        .expect("d1 sidecar mutex is never poisoned");
        if let Some(mut act) = guard.take() {
            let _ = act.child.kill();
            let _ = act.child.wait();
        }
    }
}

/// Cleanly terminate any lazily spawned RTX PRO 2000 sidecar (`ds-d1` or `ds-embed`).
pub fn shutdown_d1_sidecar() {
    RtxSidecarMux::global().shutdown();
}

fn probe_health(port: u16) -> bool {
    let addr = format!("{SIDECAR_HOST}:{port}");
    let Ok(mut stream) = StdTcpStream::connect(&addr) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 64];
    match stream.read(&mut buf) {
        Ok(n) if n > 12 => buf[..n].starts_with(b"HTTP/1.1 200"),
        _ => false,
    }
}

async fn forward_over_monoio(port: u16, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
    let addr = format!("{SIDECAR_HOST}:{port}");
    let mut stream = MonoioTcpStream::connect(&addr)
        .await
        .with_context(|| format!("connect {addr}"))?;
    let _ = stream.set_nodelay(true);

    let mut req = Vec::with_capacity(body.len() + 160);
    {
        use std::io::Write as _;
        let _ = write!(
            &mut req,
            "POST {path} HTTP/1.1\r\n\
Host: {addr}\r\n\
Content-Type: application/json\r\n\
Content-Length: {}\r\n\
Connection: close\r\n\r\n",
            body.len()
        );
    }
    req.extend_from_slice(body);
    let (res, _) = stream.write_all(req).await;
    res.context("write request to RTX sidecar")?;

    let mut raw = Vec::with_capacity(4096);
    let mut chunk = vec![0u8; 4096];
    loop {
        let (r, returned) = stream.read(chunk).await;
        chunk = returned;
        match r {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) => return Err(e).context("read response from RTX sidecar"),
        }
    }

    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("malformed HTTP response from RTX sidecar"))?;
    let status_line = std::str::from_utf8(&raw[..hdr_end])
        .unwrap_or("")
        .lines()
        .next()
        .unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(502);
    Ok((status, raw[hdr_end + 4..].to_vec()))
}

async fn forward_to_sidecar(kind: SidecarKind, path: &str, body: Vec<u8>) -> DispatchResult {
    if !RtxSidecarMux::global().is_kind_alive(kind) {
        let (tx, rx) = flume::bounded(1);
        std::thread::spawn(move || {
            let _ = tx.send(RtxSidecarMux::global().ensure_running(kind));
        });
        match rx.recv_async().await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                return DispatchResult::Response(error_response(
                    503,
                    format!("{} sidecar unavailable: {e}", kind.bin_name()),
                    "service_unavailable",
                    None,
                    "sidecar_unavailable",
                ));
            }
            Err(_) => {
                return DispatchResult::Response(error_response(
                    500,
                    "RTX sidecar launcher exited unexpectedly",
                    "server_error",
                    None,
                    "sidecar_proxy_error",
                ));
            }
        }
    }

    match forward_over_monoio(kind.port(), path, &body).await {
        Ok((status, resp_body)) => {
            DispatchResult::Response(HttpResponse::text(status, "application/json", resp_body))
        }
        Err(e) => DispatchResult::Response(error_response(
            503,
            format!("{} sidecar error: {e}", kind.bin_name()),
            "service_unavailable",
            None,
            "sidecar_unavailable",
        )),
    }
}

pub(crate) async fn forward_decision_route(path: &str, body: Vec<u8>) -> DispatchResult {
    forward_to_sidecar(SidecarKind::D1, path, body).await
}

pub(crate) async fn forward_embedding_route(path: &str, body: Vec<u8>) -> DispatchResult {
    forward_to_sidecar(SidecarKind::Embed, path, body).await
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    #[test]
    fn everystate_conform_rtx_sidecar_mux_trace() {
        // Verify full mutually-exclusive ds-d1 <-> ds-embed swap lifecycle against
        // `specs/RtxSidecarMux.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"state":{"d1":"stopped","embed":"stopped"},"vramLoaded":{"d1":false,"embed":false},"submitted":{"d1":0,"embed":0},"pending":{"d1":0,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Arrive","state":{"state":{"d1":"stopped","embed":"stopped"},"vramLoaded":{"d1":false,"embed":false},"submitted":{"d1":1,"embed":0},"pending":{"d1":1,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Spawn","state":{"state":{"d1":"spawning","embed":"stopped"},"vramLoaded":{"d1":false,"embed":false},"submitted":{"d1":1,"embed":0},"pending":{"d1":1,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Ready","state":{"state":{"d1":"ready","embed":"stopped"},"vramLoaded":{"d1":true,"embed":false},"submitted":{"d1":1,"embed":0},"pending":{"d1":1,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Forward","state":{"state":{"d1":"ready","embed":"stopped"},"vramLoaded":{"d1":true,"embed":false},"submitted":{"d1":1,"embed":0},"pending":{"d1":0,"embed":0},"inFlight":{"d1":1,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Complete","state":{"state":{"d1":"ready","embed":"stopped"},"vramLoaded":{"d1":true,"embed":false},"submitted":{"d1":1,"embed":0},"pending":{"d1":0,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Arrive","state":{"state":{"d1":"ready","embed":"stopped"},"vramLoaded":{"d1":true,"embed":false},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":1},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Unload","state":{"state":{"d1":"stopped","embed":"stopped"},"vramLoaded":{"d1":false,"embed":false},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":1},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Spawn","state":{"state":{"d1":"stopped","embed":"spawning"},"vramLoaded":{"d1":false,"embed":false},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":1},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Ready","state":{"state":{"d1":"stopped","embed":"ready"},"vramLoaded":{"d1":false,"embed":true},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":1},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Forward","state":{"state":{"d1":"stopped","embed":"ready"},"vramLoaded":{"d1":false,"embed":true},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":0},"inFlight":{"d1":0,"embed":1},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Complete","state":{"state":{"d1":"stopped","embed":"ready"},"vramLoaded":{"d1":false,"embed":true},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
            r#"{"action":"Unload","state":{"state":{"d1":"stopped","embed":"stopped"},"vramLoaded":{"d1":false,"embed":false},"submitted":{"d1":1,"embed":1},"pending":{"d1":0,"embed":0},"inFlight":{"d1":0,"embed":0},"gpuIsolated":true,"killBusyBug":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/RtxSidecarMux.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/RtxSidecarMux.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-rtx-sidecar-mux-conform-{}.jsonl",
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
    fn everystate_conform_d1_sidecar_trace() {
            use std::io::Write as _;
            let trace = [
                r#"{"state":{"sidecar":"stopped","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":0,"pendingReqs":0,"inFlight":0,"unloadBusyBug":false}}"#,
                r#"{"state":{"sidecar":"stopped","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":1,"inFlight":0,"unloadBusyBug":false}}"#,
                r#"{"state":{"sidecar":"spawning","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":1,"inFlight":0,"unloadBusyBug":false}}"#,
                r#"{"state":{"sidecar":"ready","rtxVramLoaded":true,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":1,"inFlight":0,"unloadBusyBug":false}}"#,
                r#"{"state":{"sidecar":"ready","rtxVramLoaded":true,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":0,"inFlight":1,"unloadBusyBug":false}}"#,
                r#"{"state":{"sidecar":"ready","rtxVramLoaded":true,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":0,"inFlight":0,"unloadBusyBug":false}}"#,
                r#"{"state":{"sidecar":"stopped","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":0,"inFlight":0,"unloadBusyBug":false}}"#,
            ];
            let tmp = std::env::temp_dir().join("ds_d1_sidecar_conform.jsonl");
            let mut f = std::fs::File::create(&tmp).expect("create trace");
            for line in &trace {
                writeln!(f, "{line}").expect("write trace");
            }
            drop(f);
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            let out = std::process::Command::new("everystate")
                .args([
                    "conform",
                    "-config",
                    root.join("specs/D1Sidecar.cfg").to_str().unwrap(),
                    "-trace",
                    tmp.to_str().unwrap(),
                    root.join("specs/D1Sidecar.tla").to_str().unwrap(),
                ])
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "D1Sidecar conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
}
