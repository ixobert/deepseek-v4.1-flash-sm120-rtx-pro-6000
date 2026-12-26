//! Mutually-exclusive lazy sidecar proxy on RTX PRO 2000 Blackwell (16 GiB VRAM):
//!   - `ds-d1` (`127.0.0.1:18003`): `LiquidAI/d1-3B` BF16 (`~5.82 GiB`) for `/v1/decisions`, `/v1/systemone`, `/v1/decisions/batch`
//!   - `ds-embed` (`127.0.0.1:18004`): `Qwen/Qwen3-Embedding-8B` BF16 (`~12.62 GiB` VRAM + `1.18 GiB` host mmap) for `/v1/embeddings`
//!
//! Safety invariants (formally verified in `specs/RtxSidecarMux.tla` and `specs/D1Sidecar.tla`):
//! - Zero RTX 2000 VRAM used until first decision or embedding request arrives.
//! - Mutual exclusion (`MutualExclusionNoOom`): before spawning one sidecar, cleanly stops the
//!   other (and refuses to spawn if the opposite sidecar is already healthy externally) so
//!   RTX 2000 never OOMs (`5.82 + 12.62 > 15.44 GiB`).
//! - Drain-before-swap (`SwapDrainsBeforeUnload`): RAII `SidecarLease` holds `in_flight` across
//!   the full Monoio round-trip, and opposite-kind swaps wait on a `Condvar` until `in_flight == 0`
//!   while blocking new same-kind leases from starving the swap.
//! - Non-blocking Monoio integration: lease acquisition, `Condvar` waits, `/health` polling, and
//!   child spawning run on a dedicated OS thread pool bridged via `flume::bounded(1)` oneshots.
//! - Strict GPU isolation: spawns with `CUDA_DEVICE_MODALITY` removed and
//!   `CUDA_VISIBLE_DEVICES=RTX2000_UUID` (never mixes GB300 ATS and RTX 2000 HMM).
//! - 15-minute (`900s`) idle auto-unload on both sidecars.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, WaitTimeoutResult};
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
const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const STARTUP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_SIDECAR_REQUEST_TIMEOUT_MS: u64 = 120_000;
const SIDECAR_LEASE_WORKERS: usize = 4;
const SIDECAR_LEASE_QUEUE_CAP: usize = 256;

/// Mutually exclusive RTX PRO 2000 Blackwell sidecar services managed by `ds-server`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SidecarKind {
    /// `ds-d1` (`LiquidAI/d1-3B`) decision sidecar on `127.0.0.1:18003`.
    D1,
    /// `ds-embed` (`Qwen/Qwen3-Embedding-8B`) embedding sidecar on `127.0.0.1:18004`.
    Embed,
}

impl SidecarKind {
    fn other(self) -> Self {
        match self {
            Self::D1 => Self::Embed,
            Self::Embed => Self::D1,
        }
    }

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

fn resolve_binary(kind: SidecarKind) -> Result<PathBuf> {
    let name = kind.bin_name();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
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

/// Returns `true` when the given RTX PRO 2000 sidecar (`ds-d1` or `ds-embed`) is enabled via
/// `DS_ENABLE_RTX_SIDECARS` or its binary is present on disk.
pub fn sidecar_enabled(kind: SidecarKind) -> bool {
    match std::env::var("DS_ENABLE_RTX_SIDECARS") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => false,
            "1" | "true" | "yes" | "on" => true,
            _ => resolve_binary(kind).is_ok(),
        },
        Err(_) => resolve_binary(kind).is_ok(),
    }
}

/// Returns `true` when at least one RTX PRO 2000 sidecar (`ds-d1` or `ds-embed`) is enabled.
pub fn sidecars_enabled() -> bool {
    sidecar_enabled(SidecarKind::D1) || sidecar_enabled(SidecarKind::Embed)
}

/// Injectable OS/process operations so unit tests can exercise the real `RtxSidecarMux` state
/// machine in-process without needing `ds-d1`/`ds-embed` binaries or GPUs.
trait SidecarOps: Send + Sync + 'static {
    type Child: Send + 'static;

    fn is_alive(&self, child: &mut Self::Child) -> bool;
    fn try_wait_exit(&self, child: &mut Self::Child) -> Option<String>;
    fn kill_and_wait(&self, child: Self::Child);
    fn probe_health(&self, kind: SidecarKind) -> bool;
    fn spawn(&self, kind: SidecarKind) -> Result<Self::Child>;
    fn startup_timeout(&self) -> Duration;
    fn poll_interval(&self) -> Duration;
    fn shutdown_drain_timeout(&self) -> Duration {
        SHUTDOWN_DRAIN_TIMEOUT
    }
}

struct OsSidecarOps;

impl SidecarOps for OsSidecarOps {
    type Child = Child;

    fn is_alive(&self, child: &mut Self::Child) -> bool {
        matches!(child.try_wait(), Ok(None))
    }

    fn try_wait_exit(&self, child: &mut Self::Child) -> Option<String> {
        match child.try_wait() {
            Ok(Some(status)) => Some(status.to_string()),
            Ok(None) => None,
            Err(err) => Some(format!("wait error: {err}")),
        }
    }

    fn kill_and_wait(&self, mut child: Self::Child) {
        let _ = child.kill();
        let _ = child.wait();
    }

    fn probe_health(&self, kind: SidecarKind) -> bool {
        probe_health(kind.port())
    }

    fn spawn(&self, kind: SidecarKind) -> Result<Self::Child> {
        let port = kind.port();
        let bin = resolve_binary(kind)?;
        info!(
            sidecar = kind.bin_name(),
            bin = %bin.display(),
            port,
            idle_timeout_secs = IDLE_TIMEOUT_SECS,
            "lazy-spawning RTX PRO 2000 Blackwell sidecar"
        );
        Command::new(&bin)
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
            .with_context(|| format!("spawn {}", bin.display()))
    }

    fn startup_timeout(&self) -> Duration {
        STARTUP_TIMEOUT
    }

    fn poll_interval(&self) -> Duration {
        STARTUP_POLL_INTERVAL
    }
}

enum SidecarSlotState<C> {
    Unloaded,
    Managed { kind: SidecarKind, child: C },
    External { kind: SidecarKind },
}

struct MuxInner<C> {
    state: SidecarSlotState<C>,
    in_flight: usize,
    swapping: bool,
    shutdown_gen: u64,
    #[cfg(test)]
    swapping_waiters: usize,
}

struct RtxSidecarMux<O: SidecarOps> {
    inner: Mutex<MuxInner<O::Child>>,
    cv: Condvar,
    shutting_down: AtomicBool,
    ops: O,
}

/// RAII guard guaranteeing `swapping` is always cleared and waiters notified on error or unwind.
struct SwapGuard<'a, O: SidecarOps> {
    mux: &'a RtxSidecarMux<O>,
    active: bool,
}

impl<'a, O: SidecarOps> SwapGuard<'a, O> {
    fn inactive(mux: &'a RtxSidecarMux<O>) -> Self {
        Self { mux, active: false }
    }

    fn arm(&mut self) {
        self.active = true;
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl<O: SidecarOps> Drop for SwapGuard<'_, O> {
    fn drop(&mut self) {
        if self.active {
            let mut guard = self.mux.lock_inner();
            guard.swapping = false;
            self.mux.cv.notify_all();
        }
    }
}

/// RAII lease held across `forward_over_monoio`; decrements `in_flight` and wakes swappers on drop.
struct SidecarLease<O: SidecarOps> {
    mux: Arc<RtxSidecarMux<O>>,
    kind: SidecarKind,
}

impl<O: SidecarOps> SidecarLease<O> {
    fn kind(&self) -> SidecarKind {
        self.kind
    }
}

impl<O: SidecarOps> Drop for SidecarLease<O> {
    fn drop(&mut self) {
        // Fast uncontended critical section: zero I/O or sleep is ever performed under `inner`.
        let mut guard = self.mux.lock_inner();
        guard.in_flight = guard.in_flight.saturating_sub(1);
        if guard.in_flight == 0 {
            self.mux.cv.notify_all();
        }
    }
}

impl RtxSidecarMux<OsSidecarOps> {
    fn global() -> &'static Arc<Self> {
        static MUX: OnceLock<Arc<RtxSidecarMux<OsSidecarOps>>> = OnceLock::new();
        MUX.get_or_init(|| Arc::new(RtxSidecarMux::new(OsSidecarOps)))
    }
}

impl<O: SidecarOps> RtxSidecarMux<O> {
    fn new(ops: O) -> Self {
        Self {
            inner: Mutex::new(MuxInner {
                state: SidecarSlotState::Unloaded,
                in_flight: 0,
                swapping: false,
                shutdown_gen: 0,
                #[cfg(test)]
                swapping_waiters: 0,
            }),
            cv: Condvar::new(),
            shutting_down: AtomicBool::new(false),
            ops,
        }
    }

    fn lock_inner(&self) -> MutexGuard<'_, MuxInner<O::Child>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn wait_cv<'a>(
        &self,
        guard: MutexGuard<'a, MuxInner<O::Child>>,
    ) -> MutexGuard<'a, MuxInner<O::Child>> {
        self.cv
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn wait_cv_timeout<'a>(
        &self,
        guard: MutexGuard<'a, MuxInner<O::Child>>,
        dur: Duration,
    ) -> (MutexGuard<'a, MuxInner<O::Child>>, WaitTimeoutResult) {
        self.cv
            .wait_timeout(guard, dur)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Acquire a lease for `kind`, draining in-flight opposite-kind requests before unloading and
    /// never holding `self.inner` across I/O, health polling, spawning, or process teardown.
    fn acquire_lease(self: &Arc<Self>, kind: SidecarKind) -> Result<SidecarLease<O>> {
        // Declared before acquiring `inner` so any early return or unwind always drops the
        // `MutexGuard` before `SwapGuard::drop` re-locks `inner`.
        let mut swap_guard = SwapGuard::inactive(self);
        let (my_gen, prev) = {
            let mut guard = self.lock_inner();
            let my_gen = guard.shutdown_gen;
            loop {
                if self.shutting_down.load(Ordering::SeqCst) || guard.shutdown_gen != my_gen {
                    bail!(
                        "{} sidecar unavailable: server is shutting down",
                        kind.bin_name()
                    );
                }
                if !guard.swapping {
                    break;
                }
                #[cfg(test)]
                {
                    guard.swapping_waiters += 1;
                }
                guard = self.wait_cv(guard);
                #[cfg(test)]
                {
                    guard.swapping_waiters -= 1;
                }
            }

            // Fast path: requested kind is already loaded and healthy.
            let fast_ready = match &mut guard.state {
                SidecarSlotState::Managed { kind: cur, child } => {
                    *cur == kind && self.ops.is_alive(child)
                }
                SidecarSlotState::External { kind: cur } => *cur == kind,
                SidecarSlotState::Unloaded => false,
            };
            if fast_ready {
                guard.in_flight += 1;
                return Ok(SidecarLease {
                    mux: Arc::clone(self),
                    kind,
                });
            }

            // Slow path: claim `swapping = true` immediately so incoming same-kind leases cannot
            // starve a pending swap, then drain all active leases before tearing down the old slot.
            guard.swapping = true;
            swap_guard.arm();
            loop {
                if self.shutting_down.load(Ordering::SeqCst) || guard.shutdown_gen != my_gen {
                    guard.swapping = false;
                    swap_guard.disarm();
                    self.cv.notify_all();
                    bail!(
                        "{} sidecar unavailable: server is shutting down",
                        kind.bin_name()
                    );
                }
                if guard.in_flight == 0 {
                    break;
                }
                guard = self.wait_cv(guard);
            }
            (
                my_gen,
                std::mem::replace(&mut guard.state, SidecarSlotState::Unloaded),
            )
        };

        if let SidecarSlotState::Managed { child, .. } = prev {
            self.ops.kill_and_wait(child);
        }
        self.probe_or_spawn_locked(kind, my_gen, &mut swap_guard)
    }

    fn probe_or_spawn_locked(
        self: &Arc<Self>,
        kind: SidecarKind,
        my_gen: u64,
        swap_guard: &mut SwapGuard<'_, O>,
    ) -> Result<SidecarLease<O>> {
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("{} startup aborted: server is shutting down", kind.bin_name());
        }
        // Probe both ports before spawning:
        // 1. Adopt an already-healthy external instance of `kind`.
        if self.ops.probe_health(kind) {
            let mut guard = self.lock_inner();
            if self.shutting_down.load(Ordering::SeqCst) || guard.shutdown_gen != my_gen {
                guard.swapping = false;
                swap_guard.disarm();
                self.cv.notify_all();
                bail!("{} startup aborted: server is shutting down", kind.bin_name());
            }
            guard.state = SidecarSlotState::External { kind };
            guard.in_flight += 1;
            guard.swapping = false;
            swap_guard.disarm();
            self.cv.notify_all();
            return Ok(SidecarLease {
                mux: Arc::clone(self),
                kind,
            });
        }
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("{} startup aborted: server is shutting down", kind.bin_name());
        }
        // 2. Mutual exclusion (`MutualExclusionNoOom`): if the opposite sidecar is running
        //    externally, refuse to spawn `kind` concurrently to prevent RTX 2000 16 GiB OOM.
        let other = kind.other();
        if self.ops.probe_health(other) {
            let mut guard = self.lock_inner();
            if self.shutting_down.load(Ordering::SeqCst) || guard.shutdown_gen != my_gen {
                guard.swapping = false;
                swap_guard.disarm();
                self.cv.notify_all();
                bail!("{} startup aborted: server is shutting down", kind.bin_name());
            }
            guard.state = SidecarSlotState::External { kind: other };
            guard.swapping = false;
            swap_guard.disarm();
            self.cv.notify_all();
            bail!(
                "cannot start {}: external {} is already healthy on {SIDECAR_HOST}:{} and holds the RTX PRO 2000 GPU (16 GiB VRAM mutual exclusion)",
                kind.bin_name(),
                other.bin_name(),
                other.port()
            );
        }
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("{} startup aborted: server is shutting down", kind.bin_name());
        }

        self.spawn_and_wait_healthy(kind, my_gen, swap_guard)
    }

    fn spawn_and_wait_healthy(
        self: &Arc<Self>,
        kind: SidecarKind,
        my_gen: u64,
        swap_guard: &mut SwapGuard<'_, O>,
    ) -> Result<SidecarLease<O>> {
        // 3. Spawn `kind` and poll `/health` until ready; only store `Managed` once `/health`
        //    succeeds, and kill/reap the child immediately on startup timeout or shutdown.
        let mut child = self.ops.spawn(kind)?;
        let deadline = Instant::now() + self.ops.startup_timeout();
        let poll_interval = self.ops.poll_interval();
        loop {
            if self.ops.probe_health(kind) {
                let mut guard = self.lock_inner();
                if self.shutting_down.load(Ordering::SeqCst) || guard.shutdown_gen != my_gen {
                    drop(guard);
                    self.ops.kill_and_wait(child);
                    bail!("{} startup aborted: server is shutting down", kind.bin_name());
                }
                guard.state = SidecarSlotState::Managed { kind, child };
                guard.in_flight += 1;
                guard.swapping = false;
                swap_guard.disarm();
                self.cv.notify_all();
                return Ok(SidecarLease {
                    mux: Arc::clone(self),
                    kind,
                });
            }
            if let Some(status) = self.ops.try_wait_exit(&mut child) {
                bail!(
                    "{} exited during startup with status {status}",
                    kind.bin_name()
                );
            }
            if self.shutting_down.load(Ordering::SeqCst) {
                self.ops.kill_and_wait(child);
                bail!("{} startup aborted: server is shutting down", kind.bin_name());
            }
            if Instant::now() >= deadline {
                self.ops.kill_and_wait(child);
                bail!(
                    "timed out waiting for {} /health on {SIDECAR_HOST}:{}",
                    kind.bin_name(),
                    kind.port()
                );
            }
            std::thread::sleep(poll_interval);
        }
    }

    /// Clear a cached `External { kind }` marker after a forward error so the next request re-probes.
    fn invalidate_if_external(&self, kind: SidecarKind) {
        if let Ok(mut guard) = self.inner.try_lock()
            && !guard.swapping
            && guard.in_flight == 0
            && matches!(guard.state, SidecarSlotState::External { kind: cur } if cur == kind)
        {
            guard.state = SidecarSlotState::Unloaded;
        }
    }

    fn shutdown(&self) {
        let mut swap_guard = SwapGuard::inactive(self);
        let drain_deadline = Instant::now() + self.ops.shutdown_drain_timeout();
        let prev = {
            let mut guard = self.lock_inner();
            self.shutting_down.store(true, Ordering::SeqCst);
            guard.shutdown_gen = guard.shutdown_gen.wrapping_add(1);
            self.cv.notify_all();

            while guard.swapping {
                let Some(rem) = drain_deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                else {
                    break;
                };
                let (next_guard, wait_res) = self.wait_cv_timeout(guard, rem);
                guard = next_guard;
                if wait_res.timed_out() {
                    break;
                }
            }

            guard.swapping = true;
            swap_guard.arm();

            while guard.in_flight > 0 {
                let Some(rem) = drain_deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                else {
                    break;
                };
                let (next_guard, wait_res) = self.wait_cv_timeout(guard, rem);
                guard = next_guard;
                if wait_res.timed_out() {
                    break;
                }
            }
            std::mem::replace(&mut guard.state, SidecarSlotState::Unloaded)
        };

        if let SidecarSlotState::Managed { child, .. } = prev {
            self.ops.kill_and_wait(child);
        }

        let mut guard = self.lock_inner();
        guard.swapping = false;
        swap_guard.disarm();
        self.shutting_down.store(false, Ordering::SeqCst);
        self.cv.notify_all();
    }

    #[cfg(test)]
    fn is_swapping(&self) -> bool {
        self.lock_inner().swapping
    }

    #[cfg(test)]
    fn swapping_waiters(&self) -> usize {
        self.lock_inner().swapping_waiters
    }

    #[cfg(test)]
    fn snapshot_counts(&self) -> (usize, bool, bool) {
        let g = self.lock_inner();
        (
            g.in_flight,
            g.swapping,
            matches!(g.state, SidecarSlotState::Unloaded),
        )
    }
}

struct LeaseRequest {
    kind: SidecarKind,
    reply: flume::Sender<Result<SidecarLease<OsSidecarOps>>>,
}

/// Dedicated OS worker pool keeping all sidecar mutex/condvar waits, `/health` polling, and
/// child spawning completely off `monoio` `io_uring` worker threads.
struct SidecarLeasePool {
    tx: flume::Sender<LeaseRequest>,
}

impl SidecarLeasePool {
    fn global() -> &'static Self {
        static POOL: OnceLock<SidecarLeasePool> = OnceLock::new();
        POOL.get_or_init(Self::spawn)
    }

    fn spawn() -> Self {
        let (tx, rx) = flume::bounded::<LeaseRequest>(SIDECAR_LEASE_QUEUE_CAP);
        for idx in 0..SIDECAR_LEASE_WORKERS {
            let worker_rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("ds-sidecar-lease-{idx}"))
                .spawn(move || {
                    while let Ok(req) = worker_rx.recv() {
                        if req.reply.is_disconnected() {
                            continue;
                        }
                        let res = RtxSidecarMux::global().acquire_lease(req.kind);
                        // If the Monoio caller already cancelled and dropped `reply`, dropping
                        // `Ok(lease)` here releases `in_flight` immediately without leaking.
                        let _ = req.reply.send(res);
                    }
                })
                .expect("spawn ds-sidecar-lease worker thread");
        }
        Self { tx }
    }

    async fn acquire(
        &self,
        kind: SidecarKind,
    ) -> std::result::Result<SidecarLease<OsSidecarOps>, HttpResponse> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        match self.tx.try_send(LeaseRequest {
            kind,
            reply: reply_tx,
        }) {
            Ok(()) => {}
            Err(flume::TrySendError::Full(_)) => {
                return Err(error_response(
                    503,
                    format!("{} sidecar lease queue is saturated", kind.bin_name()),
                    "service_unavailable",
                    None,
                    "sidecar_busy",
                ));
            }
            Err(flume::TrySendError::Disconnected(_)) => {
                return Err(error_response(
                    500,
                    "RTX sidecar lease pool exited unexpectedly",
                    "server_error",
                    None,
                    "sidecar_proxy_error",
                ));
            }
        }
        match reply_rx.recv_async().await {
            Ok(Ok(lease)) => Ok(lease),
            Ok(Err(e)) => Err(error_response(
                503,
                format!("{} sidecar unavailable: {e}", kind.bin_name()),
                "service_unavailable",
                None,
                "sidecar_unavailable",
            )),
            Err(_) => Err(error_response(
                500,
                "RTX sidecar launcher exited unexpectedly",
                "server_error",
                None,
                "sidecar_proxy_error",
            )),
        }
    }
}

/// Cleanly terminate any lazily spawned RTX PRO 2000 sidecar (`ds-d1` or `ds-embed`).
pub fn shutdown_d1_sidecar() {
    RtxSidecarMux::global().shutdown();
}

fn probe_health(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = StdTcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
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

fn sidecar_request_timeout() -> Duration {
    let ms = std::env::var("DS_SIDECAR_REQUEST_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .unwrap_or(DEFAULT_SIDECAR_REQUEST_TIMEOUT_MS);
    Duration::from_millis(ms)
}

async fn forward_over_monoio(port: u16, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
    let timeout = sidecar_request_timeout();
    let req_fut = forward_over_monoio_inner(port, path, body);
    monoio::select! {
        res = req_fut => res,
        () = monoio::time::sleep(timeout) => Err(anyhow::anyhow!(
            "RTX sidecar request to {SIDECAR_HOST}:{port}{path} timed out after {} ms",
            timeout.as_millis()
        )),
    }
}

async fn forward_over_monoio_inner(port: u16, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
    let addr = format!("{SIDECAR_HOST}:{port}");
    let mut stream = MonoioTcpStream::connect(&addr)
        .await
        .with_context(|| format!("connect {addr}"))?;
    let _ = stream.set_nodelay(true);

    let mut req = Vec::with_capacity(body.len() + 160);
    let _ = write!(
        &mut req,
        "POST {path} HTTP/1.1\r\n\
Host: {addr}\r\n\
Content-Type: application/json\r\n\
Content-Length: {}\r\n\
Connection: close\r\n\r\n",
        body.len()
    );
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

async fn forward_to_sidecar(kind: SidecarKind, path: &str, body: &[u8]) -> DispatchResult {
    let lease = match SidecarLeasePool::global().acquire(kind).await {
        Ok(lease) => lease,
        Err(resp) => return DispatchResult::Response(resp),
    };

    // Hold `lease` across the entire Monoio HTTP round-trip so no opposite-kind swap can kill
    // this sidecar mid-request (`SwapDrainsBeforeUnload`).
    let forwarded = forward_over_monoio(lease.kind().port(), path, body).await;
    drop(lease);

    match forwarded {
        Ok((status, resp_body)) => {
            DispatchResult::Response(HttpResponse::text(status, "application/json", resp_body))
        }
        Err(e) => {
            RtxSidecarMux::global().invalidate_if_external(kind);
            DispatchResult::Response(error_response(
                503,
                format!("{} sidecar error: {e}", kind.bin_name()),
                "service_unavailable",
                None,
                "sidecar_unavailable",
            ))
        }
    }
}

pub(crate) async fn forward_decision_route(path: &str, body: &[u8]) -> DispatchResult {
    forward_to_sidecar(SidecarKind::D1, path, body).await
}

pub(crate) async fn forward_embedding_route(path: &str, body: &[u8]) -> DispatchResult {
    forward_to_sidecar(SidecarKind::Embed, path, body).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::mpsc;

    #[derive(Default)]
    struct MockState {
        healthy_kinds: HashSet<SidecarKind>,
        auto_healthy_on_spawn: bool,
        active_child: Option<SidecarKind>,
        co_resident_spawns: usize,
        events: Vec<String>,
        spawn_count: usize,
        kills: Vec<SidecarKind>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum SpawnOutcome {
        Healthy,
        Timeout,
    }

    struct MockOps {
        state: Arc<Mutex<MockState>>,
        startup_timeout: Duration,
        shutdown_drain_timeout: Duration,
    }

    impl MockOps {
        fn new(
            spawn_outcome: SpawnOutcome,
            startup_timeout: Duration,
        ) -> (Self, Arc<Mutex<MockState>>) {
            let state = Arc::new(Mutex::new(MockState {
                auto_healthy_on_spawn: matches!(spawn_outcome, SpawnOutcome::Healthy),
                ..MockState::default()
            }));
            (
                Self {
                    state: Arc::clone(&state),
                    startup_timeout,
                    shutdown_drain_timeout: SHUTDOWN_DRAIN_TIMEOUT,
                },
                state,
            )
        }

        fn with_drain_timeout(mut self, timeout: Duration) -> Self {
            self.shutdown_drain_timeout = timeout;
            self
        }
    }

    struct MockChild {
        kind: SidecarKind,
    }

    impl SidecarOps for MockOps {
        type Child = MockChild;

        fn is_alive(&self, _child: &mut Self::Child) -> bool {
            true
        }

        fn try_wait_exit(&self, _child: &mut Self::Child) -> Option<String> {
            None
        }

        fn kill_and_wait(&self, child: Self::Child) {
            let mut st = self.state.lock().expect("lock mock state");
            st.kills.push(child.kind);
            st.events.push(format!("kill:{}", child.kind.bin_name()));
            if st.active_child == Some(child.kind) {
                st.active_child = None;
            }
            st.healthy_kinds.remove(&child.kind);
        }

        fn probe_health(&self, kind: SidecarKind) -> bool {
            self.state
                .lock()
                .expect("lock mock state")
                .healthy_kinds
                .contains(&kind)
        }

        fn spawn(&self, kind: SidecarKind) -> Result<Self::Child> {
            let mut st = self.state.lock().expect("lock mock state");
            if st.active_child.is_some() {
                st.co_resident_spawns += 1;
            }
            st.active_child = Some(kind);
            st.spawn_count += 1;
            st.events.push(format!("spawn:{}", kind.bin_name()));
            if st.auto_healthy_on_spawn {
                st.healthy_kinds.insert(kind);
            }
            Ok(MockChild { kind })
        }

        fn startup_timeout(&self) -> Duration {
            self.startup_timeout
        }

        fn poll_interval(&self) -> Duration {
            Duration::from_millis(5)
        }

        fn shutdown_drain_timeout(&self) -> Duration {
            self.shutdown_drain_timeout
        }
    }

    #[test]
    fn mux_drains_in_flight_before_swapping_sidecars() {
        let (ops, mock) = MockOps::new(SpawnOutcome::Healthy, Duration::from_millis(200));
        let mux = Arc::new(RtxSidecarMux::new(ops));

        let d1_lease = mux
            .acquire_lease(SidecarKind::D1)
            .expect("acquire initial ds-d1 lease");

        let (embed_tx, embed_rx) = mpsc::channel();
        let mux_embed = Arc::clone(&mux);
        let embed_thread = std::thread::spawn(move || {
            let lease = mux_embed
                .acquire_lease(SidecarKind::Embed)
                .expect("acquire ds-embed lease after drain");
            embed_tx.send(lease).expect("send embed lease");
        });

        let wait_until = Instant::now() + Duration::from_secs(2);
        while !mux.is_swapping() && Instant::now() < wait_until {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(mux.is_swapping(), "opposite-kind swap must mark swapping=true");

        // A new same-kind request must wait behind the pending swap instead of starving it.
        let (d1_again_tx, d1_again_rx) = mpsc::channel();
        let mux_d1 = Arc::clone(&mux);
        let d1_thread = std::thread::spawn(move || {
            let lease = mux_d1
                .acquire_lease(SidecarKind::D1)
                .expect("acquire ds-d1 lease after embed completes");
            d1_again_tx.send(lease).expect("send second d1 lease");
        });

        std::thread::sleep(Duration::from_millis(25));
        assert!(
            mock.lock().expect("lock mock").kills.is_empty(),
            "ds-d1 must not be killed while an in-flight lease is still active"
        );
        assert!(
            embed_rx.try_recv().is_err(),
            "ds-embed must wait until ds-d1 in-flight lease drops"
        );
        assert!(
            d1_again_rx.try_recv().is_err(),
            "new ds-d1 lease must not jump ahead of pending ds-embed swap"
        );

        mock.lock()
            .expect("lock mock")
            .events
            .push("release:ds-d1".to_string());
        drop(d1_lease);

        let embed_lease = embed_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("embed lease granted once ds-d1 drained");
        assert!(
            d1_again_rx.try_recv().is_err(),
            "second ds-d1 lease must wait until ds-embed drains"
        );
        drop(embed_lease);

        let d1_lease_2 = d1_again_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("second ds-d1 lease granted after ds-embed drained");
        drop(d1_lease_2);
        embed_thread.join().expect("join embed thread");
        d1_thread.join().expect("join second d1 thread");
        mux.shutdown();

        let st = mock.lock().expect("lock mock");
        assert_eq!(
            st.co_resident_spawns, 0,
            "ds-d1 and ds-embed must never be spawned concurrently"
        );
        assert_eq!(
            st.events,
            vec![
                "spawn:ds-d1",
                "release:ds-d1",
                "kill:ds-d1",
                "spawn:ds-embed",
                "kill:ds-embed",
                "spawn:ds-d1",
                "kill:ds-d1",
            ],
            "sidecar swap lifecycle must strictly drain before unload"
        );
    }

    #[test]
    fn mux_kills_wedged_child_and_resets_state_on_startup_timeout() {
        let (ops, mock) = MockOps::new(SpawnOutcome::Timeout, Duration::from_millis(35));
        let mux = Arc::new(RtxSidecarMux::new(ops));

        let err = mux
            .acquire_lease(SidecarKind::D1)
            .err()
            .expect("unhealthy child must time out during startup");
        assert!(
            err.to_string().contains("timed out"),
            "startup timeout error must report timeout: {err}"
        );
        assert_eq!(
            mock.lock().expect("lock mock").kills,
            vec![SidecarKind::D1],
            "timed-out child must be killed and reaped immediately"
        );
        assert_eq!(
            mux.snapshot_counts(),
            (0, false, true),
            "mux must reset to Unloaded with in_flight=0 and swapping=false after timeout"
        );

        // Subsequent request recovers cleanly once health checks pass.
        mock.lock().expect("lock mock").auto_healthy_on_spawn = true;
        let lease = mux
            .acquire_lease(SidecarKind::D1)
            .expect("mux must recover cleanly after a prior startup timeout");
        drop(lease);
        mux.shutdown();
    }

    #[test]
    fn mux_rejects_spawn_when_external_opposite_sidecar_holds_gpu() {
        let (ops, mock) = MockOps::new(SpawnOutcome::Healthy, Duration::from_millis(200));
        mock.lock()
            .expect("lock mock")
            .healthy_kinds
            .insert(SidecarKind::D1);
        let mux = Arc::new(RtxSidecarMux::new(ops));

        let err = mux
            .acquire_lease(SidecarKind::Embed)
            .err()
            .expect("must refuse spawning ds-embed while external ds-d1 is healthy");
        assert!(
            err.to_string().contains("external ds-d1"),
            "error must explain opposite external sidecar holds RTX 2000 VRAM: {err}"
        );
        assert_eq!(
            mock.lock().expect("lock mock").spawn_count,
            0,
            "must never spawn ds-embed concurrently with external ds-d1"
        );

        // Adopting the external ds-d1 works without spawning a duplicate process.
        let d1_lease = mux
            .acquire_lease(SidecarKind::D1)
            .expect("must adopt healthy external ds-d1");
        assert_eq!(
            mock.lock().expect("lock mock").spawn_count,
            0,
            "adopting external ds-d1 must not spawn a managed child"
        );
        drop(d1_lease);

        // Once the external ds-d1 stops, ds-embed can spawn cleanly.
        mock.lock()
            .expect("lock mock")
            .healthy_kinds
            .remove(&SidecarKind::D1);
        let embed_lease = mux
            .acquire_lease(SidecarKind::Embed)
            .expect("ds-embed must spawn after external ds-d1 stops");
        assert_eq!(
            mock.lock().expect("lock mock").spawn_count,
            1,
            "ds-embed should be spawned once external ds-d1 is gone"
        );
        drop(embed_lease);
        mux.shutdown();
    }

    #[test]
    fn mux_shutdown_does_not_allow_parked_waiter_to_respawn() {
        let (ops, mock) = MockOps::new(SpawnOutcome::Healthy, Duration::from_millis(200));
        let mux = Arc::new(RtxSidecarMux::new(ops));

        let d1_lease = mux
            .acquire_lease(SidecarKind::D1)
            .expect("acquire initial ds-d1 lease");

        let (swap_tx, swap_rx) = mpsc::channel();
        let mux_swap = Arc::clone(&mux);
        let swap_thread = std::thread::spawn(move || {
            let res = mux_swap.acquire_lease(SidecarKind::Embed).err();
            swap_tx.send(res).expect("send swapper outcome");
        });

        let wait_until = Instant::now() + Duration::from_secs(2);
        while !mux.is_swapping() && Instant::now() < wait_until {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(mux.is_swapping(), "swapper must claim swapping=true");

        let (waiter_tx, waiter_rx) = mpsc::channel();
        let mux_waiter = Arc::clone(&mux);
        let waiter_thread = std::thread::spawn(move || {
            let res = mux_waiter.acquire_lease(SidecarKind::Embed).err();
            waiter_tx.send(res).expect("send parked waiter outcome");
        });

        let waiter_deadline = Instant::now() + Duration::from_secs(2);
        while mux.swapping_waiters() == 0 && Instant::now() < waiter_deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            mux.swapping_waiters(),
            1,
            "second waiter must be parked on swapping condvar before shutdown"
        );

        let mux_sd = Arc::clone(&mux);
        let sd_thread = std::thread::spawn(move || mux_sd.shutdown());

        let swap_err = swap_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("draining swapper must wake promptly on shutdown")
            .expect("draining swapper must fail when server shuts down");
        assert!(
            swap_err.to_string().contains("shutting down"),
            "swapper error must report shutdown: {swap_err}"
        );

        drop(d1_lease);
        sd_thread.join().expect("join shutdown thread");
        swap_thread.join().expect("join swapper thread");
        waiter_thread.join().expect("join waiter thread");

        let waiter_err = waiter_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("parked waiter must wake promptly on shutdown")
            .expect("parked waiter must fail instead of respawning after shutdown");
        assert!(
            waiter_err.to_string().contains("shutting down"),
            "parked waiter error must report shutdown: {waiter_err}"
        );

        let st = mock.lock().expect("lock mock");
        assert_eq!(
            st.spawn_count, 1,
            "parked waiter must never respawn a sidecar after shutdown"
        );
        assert_eq!(
            st.kills,
            vec![SidecarKind::D1],
            "only the original ds-d1 child should have been killed"
        );
        drop(st);
        assert_eq!(
            mux.snapshot_counts(),
            (0, false, true),
            "mux must remain unloaded with in_flight=0 and swapping=false after shutdown"
        );
    }

    #[test]
    fn mux_shutdown_unblocks_draining_swapper_without_deadlock() {
        let (ops, mock) = MockOps::new(SpawnOutcome::Healthy, Duration::from_millis(200));
        let mux = Arc::new(RtxSidecarMux::new(
            ops.with_drain_timeout(Duration::from_millis(80)),
        ));

        let d1_lease = mux
            .acquire_lease(SidecarKind::D1)
            .expect("acquire initial ds-d1 lease");

        let (swap_tx, swap_rx) = mpsc::channel();
        let mux_swap = Arc::clone(&mux);
        let swap_thread = std::thread::spawn(move || {
            let res = mux_swap.acquire_lease(SidecarKind::Embed).err();
            swap_tx.send(res).expect("send swapper outcome");
        });

        let wait_until = Instant::now() + Duration::from_secs(2);
        while !mux.is_swapping() && Instant::now() < wait_until {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            mux.is_swapping(),
            "swapper must be parked draining in_flight before shutdown"
        );

        // Trigger shutdown while `d1_lease` is still held (simulating a stalled request):
        // shutdown must wake the draining swapper and finish without deadlocking.
        let (sd_tx, sd_rx) = mpsc::channel();
        let mux_sd = Arc::clone(&mux);
        let sd_thread = std::thread::spawn(move || {
            mux_sd.shutdown();
            sd_tx.send(()).expect("signal shutdown complete");
        });

        let swap_err = swap_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("shutdown must unblock draining swapper promptly")
            .expect("draining swapper must abort on shutdown");
        assert!(
            swap_err.to_string().contains("shutting down"),
            "swapper abort error must report shutdown: {swap_err}"
        );
        sd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("shutdown must complete within drain timeout without deadlocking");

        sd_thread.join().expect("join shutdown thread");
        swap_thread.join().expect("join swapper thread");
        drop(d1_lease);

        let st = mock.lock().expect("lock mock");
        assert_eq!(
            st.spawn_count, 1,
            "aborted swapper must never spawn ds-embed during shutdown"
        );
        assert_eq!(
            st.kills,
            vec![SidecarKind::D1],
            "shutdown must still kill and reap the active ds-d1 child"
        );
        drop(st);
        assert_eq!(
            mux.snapshot_counts(),
            (0, false, true),
            "mux must be clean (in_flight=0, swapping=false, Unloaded) after shutdown"
        );
    }

    /// Static TLA+ spec conformance smoke check against `specs/RtxSidecarMux.tla` verifying that
    /// the canonical `ds-d1 <-> ds-embed` swap sequence satisfies the formal model; live runtime
    /// `RtxSidecarMux` behavior is verified by the unit tests above.
    #[test]
    fn everystate_conform_rtx_sidecar_mux_trace() {
        let trace = [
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
            && Command::new("everystate").arg("--version").output().is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-rtx-sidecar-mux-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).expect("create RtxSidecarMux trace");
                for line in &trace {
                    writeln!(f, "{line}").expect("write RtxSidecarMux trace line");
                }
            }
            let out = Command::new("everystate")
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

    /// Static TLA+ spec conformance smoke check against `specs/D1Sidecar.tla` verifying that the
    /// canonical lazy-spawn -> forward -> idle-unload trace satisfies the formal model; live
    /// runtime `RtxSidecarMux` behavior is verified by the unit tests above.
    #[test]
    fn everystate_conform_d1_sidecar_trace() {
        let trace = [
            r#"{"state":{"sidecar":"stopped","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":0,"pendingReqs":0,"inFlight":0,"unloadBusyBug":false}}"#,
            r#"{"state":{"sidecar":"stopped","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":1,"inFlight":0,"unloadBusyBug":false}}"#,
            r#"{"state":{"sidecar":"spawning","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":1,"inFlight":0,"unloadBusyBug":false}}"#,
            r#"{"state":{"sidecar":"ready","rtxVramLoaded":true,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":1,"inFlight":0,"unloadBusyBug":false}}"#,
            r#"{"state":{"sidecar":"ready","rtxVramLoaded":true,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":0,"inFlight":1,"unloadBusyBug":false}}"#,
            r#"{"state":{"sidecar":"ready","rtxVramLoaded":true,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":0,"inFlight":0,"unloadBusyBug":false}}"#,
            r#"{"state":{"sidecar":"stopped","rtxVramLoaded":false,"gpuIsolated":true,"reqsSubmitted":1,"pendingReqs":0,"inFlight":0,"unloadBusyBug":false}}"#,
        ];
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let spec_path = root.join("specs/D1Sidecar.tla");
        let cfg_path = root.join("specs/D1Sidecar.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && Command::new("everystate").arg("--version").output().is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds_d1_sidecar_conform_{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).expect("create D1Sidecar trace");
                for line in &trace {
                    writeln!(f, "{line}").expect("write D1Sidecar trace line");
                }
            }
            let out = Command::new("everystate")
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
                "D1Sidecar conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
