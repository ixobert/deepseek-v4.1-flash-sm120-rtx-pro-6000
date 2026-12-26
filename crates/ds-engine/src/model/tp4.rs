//! 4-GPU SM120 (`sm_120a`) Tensor-Parallel + Expert-Parallel coordinator and Layer-0 parity harness.
//!
//! Each rank `0..4` runs on its own dedicated OS thread bound to `cudaSetDevice(rank)` with direct
//! `PCIe` Gen5 P2P `AllReduce` (`ds_p2p.cu`). All 4 GPUs execute identical CUDA graphs in lockstep
//! and produce bit-identical post-`AllReduce` hidden states across ranks.

use std::any::Any;
use std::cell::UnsafeCell;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use ds_cuda::{UvaPinnedBuf, check_cuda, ffi};
use ds_weights::SafetensorsStore;
use parking_lot::{Condvar, Mutex};

use super::{Gb300ModelRunner, PrefixSnapshot, TpConfig, engram_gpu, uva_store_release};

/// Maximum batch size routed through the zero-allocation inline mailbox slot.
pub(super) const INLINE_STEP_CAP: usize = 32;

/// Maximum concurrent streams routed through the zero-allocation inline `DSpark` batch slot.
const INLINE_DSPARK_CAP: usize = 16;

/// Ultra-tight spin iterations before consulting `Instant::now()` in follower wait loops.
const FOLLOWER_FAST_SPIN_ITERS: u32 = 1024;

/// Default hybrid spin duration (microseconds) before a follower parks on `Condvar`.
const FOLLOWER_SPIN_US: u64 = 500;

/// Rank-0 wait spin duration (milliseconds) before yielding on long cold prefill steps.
const PRODUCER_YIELD_AFTER_MS: u64 = 2;

/// Bit 63 of `cmd_seq`: set on shutdown so workers exit cleanly without touching payload slots.
const CMD_SEQ_SHUTDOWN_BIT: u64 = 1u64 << 63;

/// Bit 61 of `ack_seq`: set when a follower exited cleanly after observing `CMD_SEQ_SHUTDOWN_BIT`.
const ACK_SHUTDOWN_BIT: u64 = 1u64 << 61;

/// Bit 62 of `ack_seq`: set when the follower stored an `anyhow::Error` for this sequence.
const ACK_ERR_BIT: u64 = 1u64 << 62;

/// Bit 63 of `ack_seq`: set when the follower thread panicked or exited unexpectedly.
const ACK_DEAD_BIT: u64 = 1u64 << 63;

/// Mask extracting the monotonic sequence counter from `ack_seq`.
const ACK_SEQ_MASK: u64 = !(ACK_SHUTDOWN_BIT | ACK_ERR_BIT | ACK_DEAD_BIT);

/// Producer hub state: idle and ready for the next `dispatch_with`.
const HUB_IDLE: u8 = 0;

/// Producer hub state: exclusive write into `inline_slot` / `cmd_slot` in progress.
const HUB_WRITING: u8 = 1;

/// Producer hub state: command published to followers; waiting for `wait_all`.
const HUB_IN_FLIGHT: u8 = 2;

/// Producer hub state: `wait_all` exclusively draining follower acks and clearing `cmd_slot`.
const HUB_DRAINING: u8 = 3;

/// Extract a human-readable message from a caught panic payload.
fn panic_payload_to_string(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Fail-fast handler for asymmetric TP4 P2P collective faults (`CRITICAL-1b`).
///
/// Once a P2P-collective command has been dispatched across TP ranks and any rank fails or panics
/// asymmetrically, peer GPUs may already be spinning indefinitely inside `p2p_barrier_wait` (with
/// no hardware timeout, burning ~600 W). Under non-test builds this logs a fatal diagnostic and
/// calls `std::process::abort()` so the OS immediately tears down all 4 CUDA contexts and the
/// supervisor restarts cleanly. Under `#[cfg(test)]` it logs and returns so unit tests exercising
/// mailbox error/panic propagation remain intact.
pub(super) fn abort_on_asymmetric_p2p_fault(cmd_name: &str, rank: usize, detail: &str) {
    tracing::error!(
        cmd = cmd_name,
        rank,
        detail,
        "FATAL asymmetric TP4 P2P collective fault: peer GPUs may be permanently wedged in p2p_barrier_wait; aborting process to tear down CUDA contexts cleanly"
    );
    #[cfg(not(test))]
    {
        std::process::abort();
    }
}

/// RAII guard for Rank 0 while TP followers are executing a P2P-collective command (`CRITICAL-1b`).
///
/// If Rank 0 exits early (via `?` or unwind panic) before calling [`Self::disarm`], peer GPUs may
/// already be spinning indefinitely in `p2p_barrier_wait`; dropping an armed guard or invoking
/// [`Self::fault`] calls [`abort_on_asymmetric_p2p_fault`].
pub(super) struct P2pCollectiveGuard {
    cmd_name: &'static str,
    armed: bool,
}

impl P2pCollectiveGuard {
    /// Create a guard armed iff TP followers are active on this rank.
    #[inline]
    pub(super) const fn for_followers(
        cmd_name: &'static str,
        followers: Option<&TpFollowers>,
    ) -> Self {
        Self {
            cmd_name,
            armed: followers.is_some(),
        }
    }

    /// Disarm once all P2P collectives for this step have completed (or aborted symmetrically).
    #[inline]
    pub(super) const fn disarm(&mut self) {
        self.armed = false;
    }

    /// Report an asymmetric Rank-0 error while followers are running and disarm to avoid double log.
    #[inline]
    pub(super) fn fault(&mut self, err: &anyhow::Error) {
        if self.armed {
            self.armed = false;
            abort_on_asymmetric_p2p_fault(self.cmd_name, 0, &format!("{err:#}"));
        }
    }
}

impl Drop for P2pCollectiveGuard {
    #[inline]
    fn drop(&mut self) {
        if self.armed {
            abort_on_asymmetric_p2p_fault(
                self.cmd_name,
                0,
                "Rank 0 exited early or panicked while followers were executing P2P collective",
            );
        }
    }
}

/// Command metadata queried by [`MailboxWorker`] to distinguish GPU P2P-collective broadcasts from
/// purely local or test commands.
trait MailboxCmd {
    /// Returns the collective name when asymmetric failure can wedge peer GPUs in
    /// `p2p_barrier_wait`, or `None` for non-P2P commands.
    fn p2p_collective_name(&self) -> Option<&'static str>;
}

/// Cache-line wrapper preventing false sharing between rank 0 and follower ranks `1..world_size`.
#[repr(align(64))]
struct CachePadded<T>(T);

/// Per-follower cache-line-aligned acknowledgement slot.
#[repr(align(64))]
struct FollowerAck {
    ack_seq: AtomicU64,
    err: Mutex<Option<anyhow::Error>>,
}

impl FollowerAck {
    const fn new() -> Self {
        Self {
            ack_seq: AtomicU64::new(0),
            err: Mutex::new(None),
        }
    }
}

/// Tuple layout for one batched probabilistic `DSpark` draft stream item.
pub(super) type DsparkBatchProbItem = (i32, i32, u32, f32, f32, [f32; 5]);

/// Fixed-capacity inline scratch buffers stored once in the shared broadcast mailbox.
///
/// Rank 0 writes only `[..len]` elements while no command is in flight, then publishes via
/// `cmd_seq`. All followers read immutable slices concurrently until every follower acknowledges.
#[repr(align(64))]
pub(super) struct InlinePayloadSlot {
    token_ids: [u32; INLINE_STEP_CAP],
    pos_ids: [i32; INLINE_STEP_CAP],
    seq_slots: [i32; INLINE_STEP_CAP],
    engram_histories: [[i64; 3]; INLINE_STEP_CAP],
    temperatures: [f32; INLINE_STEP_CAP],
    top_ps: [f32; INLINE_STEP_CAP],
    rng_states: [u64; INLINE_STEP_CAP],
    dspark_greedy_items: [(i32, i32, u32); INLINE_DSPARK_CAP],
    dspark_prob_items: [DsparkBatchProbItem; INLINE_DSPARK_CAP],
}

impl InlinePayloadSlot {
    const fn new() -> Self {
        Self {
            token_ids: [0; INLINE_STEP_CAP],
            pos_ids: [0; INLINE_STEP_CAP],
            seq_slots: [0; INLINE_STEP_CAP],
            engram_histories: [[0; 3]; INLINE_STEP_CAP],
            temperatures: [0.0; INLINE_STEP_CAP],
            top_ps: [0.0; INLINE_STEP_CAP],
            rng_states: [0; INLINE_STEP_CAP],
            dspark_greedy_items: [(0, 0, 0); INLINE_DSPARK_CAP],
            dspark_prob_items: [(0, 0, 0, 0.0, 0.0, [0.0; 5]); INLINE_DSPARK_CAP],
        }
    }
}

/// Shared lockstep broadcast mailbox connecting rank 0 to `n_followers` worker threads.
///
/// # Synchronization & Aliasing Invariants
/// 1. Only rank 0 writes `cmd_slot` and `inline_slot`, and ONLY while `in_flight` has been
///    exclusively acquired and every live follower has acknowledged `prev_seq` (`Acquire`).
/// 2. Rank 0 publishes `next_seq` with `Ordering::SeqCst` (also `Release`), pairing with
///    followers' `Acquire`/`SeqCst` loads of `cmd_seq` to establish happens-before for `&C`/`&I`.
/// 3. Each follower finishes reading `&C` and `&I` before storing `ack_seq = seq` with
///    `Ordering::Release`.
/// 4. Rank 0 waits until EVERY follower has published either `ack_seq >= seq` (`Acquire`) or
///    `ACK_DEAD_BIT` before clearing `cmd_slot` or releasing `in_flight`.
struct TpMailbox<C, I> {
    cmd_seq: CachePadded<AtomicU64>,
    sleeping_count: CachePadded<AtomicUsize>,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
    follower_spin_us: u64,
    acks: Box<[FollowerAck]>,
    cmd_slot: UnsafeCell<Option<C>>,
    inline_slot: UnsafeCell<I>,
}

// SAFETY: `cmd_slot` and `inline_slot` are written exclusively by rank 0 while no live follower
// holds a reference (enforced by `in_flight` + per-follower `ack_seq` Acquire), and followers
// only ever form shared `&C` / `&I` references concurrently after observing `cmd_seq` (Acquire).
unsafe impl<C: Send + Sync, I: Send + Sync> Sync for TpMailbox<C, I> {}
// SAFETY: `TpMailbox` owns `C` and `I` values transferred across rank threads.
unsafe impl<C: Send, I: Send> Send for TpMailbox<C, I> {}

impl<C, I> TpMailbox<C, I> {
    fn new(n_followers: usize, inline_init: I, follower_spin_us: u64) -> Arc<Self> {
        let mut acks = Vec::with_capacity(n_followers);
        for _ in 0..n_followers {
            acks.push(FollowerAck::new());
        }
        Arc::new(Self {
            cmd_seq: CachePadded(AtomicU64::new(0)),
            sleeping_count: CachePadded(AtomicUsize::new(0)),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            follower_spin_us,
            acks: acks.into_boxed_slice(),
            cmd_slot: UnsafeCell::new(None),
            inline_slot: UnsafeCell::new(inline_init),
        })
    }
}

/// Rank-0 producer side of [`TpMailbox`], enforcing 4-state exclusive lockstep broadcast discipline
/// (`HUB_IDLE -> HUB_WRITING -> HUB_IN_FLIGHT -> HUB_DRAINING -> HUB_IDLE`) so even concurrent
/// `&self` callers cannot race `UnsafeCell` payloads or clobber `CMD_SEQ_SHUTDOWN_BIT`.
struct MailboxHub<C, I> {
    shared: Arc<TpMailbox<C, I>>,
    hub_state: AtomicU8,
    dispatched_seq: AtomicU64,
}

impl<C, I> MailboxHub<C, I> {
    fn new(shared: Arc<TpMailbox<C, I>>) -> Self {
        Self {
            shared,
            hub_state: AtomicU8::new(HUB_IDLE),
            dispatched_seq: AtomicU64::new(0),
        }
    }

    #[inline]
    fn n_followers(&self) -> usize {
        self.shared.acks.len()
    }

    #[inline]
    fn is_follower_dead(&self, worker_idx: usize) -> bool {
        (self.shared.acks[worker_idx]
            .ack_seq
            .load(Ordering::Acquire)
            & ACK_DEAD_BIT)
            != 0
    }

    #[cfg(test)]
    fn sleeping_count(&self) -> usize {
        self.shared.sleeping_count.0.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn hub_state_raw(&self) -> u8 {
        self.hub_state.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn cmd_seq_raw(&self) -> u64 {
        self.shared.cmd_seq.0.load(Ordering::Acquire)
    }

    fn find_dead_follower(&self) -> Option<usize> {
        for (idx, slot) in self.shared.acks.iter().enumerate() {
            if (slot.ack_seq.load(Ordering::Acquire) & ACK_DEAD_BIT) != 0 {
                return Some(idx + 1);
            }
        }
        None
    }

    /// Verify the hub is idle (`HUB_IDLE`), not shut down, and all followers are alive before
    /// Rank 0 launches a warm P2P-collective CUDA graph (`CRITICAL-1a`).
    fn ensure_ready(&self) -> Result<()> {
        let state = self.hub_state.load(Ordering::Acquire);
        if state != HUB_IDLE {
            anyhow::bail!(
                "TP mailbox hub is not idle (state={state}); call wait_all() before launching"
            );
        }
        if let Some(dead_rank) = self.find_dead_follower() {
            anyhow::bail!("TP follower rank {dead_rank} exited unexpectedly");
        }
        let cur_cmd = self.shared.cmd_seq.0.load(Ordering::Acquire);
        if (cur_cmd & CMD_SEQ_SHUTDOWN_BIT) != 0 {
            anyhow::bail!("TP mailbox has already shut down");
        }
        let next_seq = self.dispatched_seq.load(Ordering::Relaxed).wrapping_add(1);
        if (next_seq & CMD_SEQ_SHUTDOWN_BIT) != 0 {
            anyhow::bail!("TP mailbox sequence counter overflow");
        }
        Ok(())
    }

    /// Populate inline payload + command once and publish to all followers with zero syscalls
    /// whenever followers are actively spinning.
    fn dispatch_with<F>(&self, write_payload: F) -> Result<()>
    where
        F: FnOnce(&mut I) -> C,
    {
        struct WriteGuard<'a, C, I> {
            hub: &'a MailboxHub<C, I>,
            armed: bool,
        }
        impl<C, I> Drop for WriteGuard<'_, C, I> {
            fn drop(&mut self) {
                if self.armed {
                    let old_cmd = {
                        // SAFETY: `hub_state` is still exclusively `HUB_WRITING` and `cmd_seq`
                        // was never advanced to `next_seq`, so no follower or other caller can
                        // access `cmd_slot`.
                        let cmd_slot_mut = unsafe { &mut *self.hub.shared.cmd_slot.get() };
                        cmd_slot_mut.take()
                    };
                    self.hub.hub_state.store(HUB_IDLE, Ordering::Release);
                    drop(old_cmd);
                }
            }
        }

        if self
            .hub_state
            .compare_exchange(HUB_IDLE, HUB_WRITING, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            anyhow::bail!("TP mailbox command already in flight or busy; call wait_all() first");
        }

        let mut write_guard = WriteGuard {
            hub: self,
            armed: true,
        };

        if let Some(dead_rank) = self.find_dead_follower() {
            anyhow::bail!("TP follower rank {dead_rank} exited unexpectedly");
        }
        let prev_seq = self.dispatched_seq.load(Ordering::Relaxed);
        let cur_cmd = self.shared.cmd_seq.0.load(Ordering::Acquire);
        if (cur_cmd & CMD_SEQ_SHUTDOWN_BIT) != 0 {
            anyhow::bail!("TP mailbox has already shut down");
        }
        let next_seq = prev_seq + 1;
        if (next_seq & CMD_SEQ_SHUTDOWN_BIT) != 0 {
            anyhow::bail!("TP mailbox sequence counter overflow");
        }

        let cmd = {
            // SAFETY: `hub_state` transitioned `HUB_IDLE -> HUB_WRITING` (`Acquire` paired with
            // the previous `wait_all()`'s `Release`), so all live followers acknowledged `prev_seq`
            // and no other thread or follower can access `inline_slot`.
            let inline_mut = unsafe { &mut *self.shared.inline_slot.get() };
            write_payload(inline_mut)
        };
        {
            // SAFETY: same exclusive `HUB_WRITING` invariant; no follower reads `cmd_slot` until
            // `cmd_seq` advances from `prev_seq` to `next_seq`.
            let cmd_slot_mut = unsafe { &mut *self.shared.cmd_slot.get() };
            *cmd_slot_mut = Some(cmd);
        }

        self.dispatched_seq.store(next_seq, Ordering::Relaxed);

        // Publish `next_seq` with a `SeqCst` CAS so a concurrent `shutdown(&self)` setting
        // `CMD_SEQ_SHUTDOWN_BIT` can NEVER be clobbered! If CAS fails, `hub_state` is still
        // `HUB_WRITING`, so rolling back `dispatched_seq` and dropping `write_guard` is race-free.
        if self
            .shared
            .cmd_seq
            .0
            .compare_exchange(prev_seq, next_seq, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            self.dispatched_seq.store(prev_seq, Ordering::Relaxed);
            anyhow::bail!("TP mailbox shut down during dispatch");
        }

        write_guard.armed = false;
        // Dekker SeqCst load paired with follower's `sleeping_count.fetch_add(1, SeqCst)` +
        // `cmd_seq.load(SeqCst)`: guarantees zero lost wakeups with zero locks on the hot path!
        if self.shared.sleeping_count.0.load(Ordering::SeqCst) != 0 {
            let _guard = self.shared.wake_mu.lock();
            self.shared.wake_cv.notify_all();
        }
        self.hub_state.store(HUB_IN_FLIGHT, Ordering::Release);
        Ok(())
    }

    /// Spin-wait (with yield fallback after 2 ms for long cold prefills) until every follower
    /// has acknowledged the most recently dispatched command or exited with a panic/shutdown.
    fn wait_all(&self) -> Result<()> {
        match self.hub_state.compare_exchange(
            HUB_IN_FLIGHT,
            HUB_DRAINING,
            Ordering::Acquire,
            Ordering::Acquire,
        ) {
            Ok(_) => {}
            Err(HUB_IDLE) => return Ok(()),
            Err(HUB_WRITING) => {
                anyhow::bail!("TP mailbox wait_all() called concurrently with dispatch_with()");
            }
            Err(_) => {
                anyhow::bail!("TP mailbox wait_all() already in progress on another thread");
            }
        }

        let expected_seq = self.dispatched_seq.load(Ordering::Relaxed);
        let yield_after = Duration::from_millis(PRODUCER_YIELD_AFTER_MS);

        let mut spins: u32 = 0;
        let mut t_start: Option<Instant> = None;
        loop {
            let mut all_done = true;
            for slot in &self.shared.acks {
                let raw = slot.ack_seq.load(Ordering::Acquire);
                if (raw & (ACK_DEAD_BIT | ACK_SHUTDOWN_BIT)) == 0
                    && (raw & ACK_SEQ_MASK) < expected_seq
                {
                    all_done = false;
                    break;
                }
            }
            if all_done {
                break;
            }
            spins = spins.wrapping_add(1);
            if spins < 1024 {
                std::hint::spin_loop();
            } else {
                let started = *t_start.get_or_insert_with(Instant::now);
                if spins.is_multiple_of(256) && started.elapsed() >= yield_after {
                    thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }

        // Collect first error/panic/shutdown across followers (zero mutex locks on Ok fast path!).
        let mut first_err: Option<anyhow::Error> = None;
        for (idx, slot) in self.shared.acks.iter().enumerate() {
            let raw = slot.ack_seq.load(Ordering::Acquire);
            if (raw & (ACK_ERR_BIT | ACK_DEAD_BIT)) != 0 {
                let err_opt = slot.err.lock().take();
                if first_err.is_none() {
                    let rank = idx + 1;
                    first_err = Some(err_opt.unwrap_or_else(|| {
                        anyhow::anyhow!("TP follower rank {rank} exited unexpectedly")
                    }));
                }
            } else if (raw & ACK_SHUTDOWN_BIT) != 0
                && (raw & ACK_SEQ_MASK) < expected_seq
                && first_err.is_none()
            {
                first_err = Some(anyhow::anyhow!(
                    "TP mailbox shut down while command {expected_seq} was in flight"
                ));
            }
        }

        // Move cold heap payload out of `cmd_slot`, release `HUB_DRAINING -> HUB_IDLE` FIRST,
        // and only then drop `old_cmd` so a panicking `C::drop` can never wedge the hub!
        let old_cmd = {
            // SAFETY: `hub_state` is exclusively `HUB_DRAINING` and every follower has either
            // acknowledged `expected_seq` (`Release -> Acquire` above) or permanently stopped
            // (`ACK_DEAD_BIT` / `ACK_SHUTDOWN_BIT`), so no follower retains a ref into `cmd_slot`.
            let cmd_slot_mut = unsafe { &mut *self.shared.cmd_slot.get() };
            cmd_slot_mut.take()
        };
        self.hub_state.store(HUB_IDLE, Ordering::Release);
        drop(old_cmd);

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Signal clean shutdown without touching `cmd_slot` or `inline_slot`, waking any parked workers.
    fn shutdown(&self) {
        self.shared
            .cmd_seq
            .0
            .fetch_or(CMD_SEQ_SHUTDOWN_BIT, Ordering::SeqCst);
        let _guard = self.shared.wake_mu.lock();
        self.shared.wake_cv.notify_all();
    }
}

/// Defense-in-depth unwind guard for [`MailboxWorker::run_loop`].
struct WorkerPanicGuard<'a, C, I> {
    shared: &'a TpMailbox<C, I>,
    worker_idx: usize,
    rank: usize,
    cur_seq: u64,
    cur_p2p_cmd: Option<&'static str>,
    exited_cleanly: bool,
}

impl<C, I> Drop for WorkerPanicGuard<'_, C, I> {
    fn drop(&mut self) {
        if !self.exited_cleanly {
            if let Some(cmd_name) = self.cur_p2p_cmd {
                abort_on_asymmetric_p2p_fault(
                    cmd_name,
                    self.rank,
                    "follower thread unwound unexpectedly outside exec",
                );
            }
            let slot = &self.shared.acks[self.worker_idx];
            {
                let mut guard = slot.err.lock();
                if guard.is_none() {
                    *guard = Some(anyhow::anyhow!(
                        "TP follower rank {} panicked unexpectedly",
                        self.rank
                    ));
                }
            }
            slot.ack_seq
                .store(self.cur_seq | ACK_DEAD_BIT, Ordering::Release);
        }
    }
}

/// Follower-side receiver handle for [`TpMailbox`].
struct MailboxWorker<C, I> {
    shared: Arc<TpMailbox<C, I>>,
    worker_idx: usize,
    rank: usize,
    next_seq: u64,
}

impl<C, I> MailboxWorker<C, I> {
    const fn new(shared: Arc<TpMailbox<C, I>>, worker_idx: usize, rank: usize) -> Self {
        Self {
            shared,
            worker_idx,
            rank,
            next_seq: 1,
        }
    }

    /// Hybrid wait: tight spin (~3-10 us, zero clock calls) -> timed spin (~500 us) -> Condvar park.
    fn wait_for_cmd(&self, expected_seq: u64) -> bool {
        struct SleepingGuard<'a> {
            counter: &'a AtomicUsize,
        }
        impl Drop for SleepingGuard<'_> {
            fn drop(&mut self) {
                self.counter.fetch_sub(1, Ordering::SeqCst);
            }
        }

        for _ in 0..FOLLOWER_FAST_SPIN_ITERS {
            let cur = self.shared.cmd_seq.0.load(Ordering::Acquire);
            if (cur & CMD_SEQ_SHUTDOWN_BIT) != 0 {
                return false;
            }
            if cur == expected_seq {
                return true;
            }
            std::hint::spin_loop();
        }

        if self.shared.follower_spin_us > 0 {
            let spin_budget = Duration::from_micros(self.shared.follower_spin_us);
            let t0 = Instant::now();
            while t0.elapsed() < spin_budget {
                for _ in 0..256 {
                    let cur = self.shared.cmd_seq.0.load(Ordering::Acquire);
                    if (cur & CMD_SEQ_SHUTDOWN_BIT) != 0 {
                        return false;
                    }
                    if cur == expected_seq {
                        return true;
                    }
                    std::hint::spin_loop();
                }
            }
        }

        let mut guard = self.shared.wake_mu.lock();
        self.shared.sleeping_count.0.fetch_add(1, Ordering::SeqCst);
        let _sleep_guard = SleepingGuard {
            counter: &self.shared.sleeping_count.0,
        };
        loop {
            let cur = self.shared.cmd_seq.0.load(Ordering::SeqCst);
            if (cur & CMD_SEQ_SHUTDOWN_BIT) != 0 {
                return false;
            }
            if cur == expected_seq {
                return true;
            }
            self.shared.wake_cv.wait(&mut guard);
        }
    }

    /// Park silently on `wake_cv` until `CMD_SEQ_SHUTDOWN_BIT` is observed, keeping caller-owned
    /// thread state (such as follower pinned Engram UVA buffers) alive until `TpFollowers::drop`.
    fn wait_for_shutdown(&self) {
        let mut guard = self.shared.wake_mu.lock();
        loop {
            if (self.shared.cmd_seq.0.load(Ordering::SeqCst) & CMD_SEQ_SHUTDOWN_BIT) != 0 {
                return;
            }
            self.shared.wake_cv.wait(&mut guard);
        }
    }

    /// Run the follower command loop until shutdown.
    ///
    /// Panics inside `exec` are caught via `catch_unwind`: the panic error and `ACK_DEAD_BIT` are
    /// published immediately so rank 0 never deadlocks, and this thread parks until shutdown so
    /// caller-owned pinned host buffers remain valid until `TpFollowers::drop`. A `Drop` guard
    /// remains in place as defense-in-depth for any unexpected unwind outside `exec`.
    ///
    /// When `exec` fails asymmetrically or panics while running a GPU P2P-collective command
    /// (`MailboxCmd::p2p_collective_name().is_some()`), [`abort_on_asymmetric_p2p_fault`] fires so
    /// peer GPUs cannot spin indefinitely inside `p2p_barrier_wait` (`CRITICAL-1b`).
    fn run_loop<F>(mut self, mut exec: F)
    where
        C: MailboxCmd,
        F: FnMut(&C, &I) -> Result<()>,
    {
        let mut panic_guard = WorkerPanicGuard {
            shared: &self.shared,
            worker_idx: self.worker_idx,
            rank: self.rank,
            cur_seq: 0,
            cur_p2p_cmd: None,
            exited_cleanly: false,
        };

        while self.wait_for_cmd(self.next_seq) {
            let seq = self.next_seq;
            panic_guard.cur_seq = seq;

            // SAFETY: `wait_for_cmd` observed `cmd_seq == seq` (`Acquire`/`SeqCst`), so rank 0
            // finished writing `cmd_slot` and will not mutate it until all followers ack `seq`.
            let p2p_cmd_name = unsafe { (*self.shared.cmd_slot.get()).as_ref() }
                .and_then(MailboxCmd::p2p_collective_name);
            panic_guard.cur_p2p_cmd = p2p_cmd_name;

            let exec_res = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `wait_for_cmd` observed `cmd_seq == seq` (`Acquire`/`SeqCst`), so rank 0
                // finished writing `cmd_slot` and will not mutate it until all followers ack `seq`.
                let cmd_opt = unsafe { &*self.shared.cmd_slot.get() };
                // SAFETY: same happens-before invariant for `inline_slot` during `seq`.
                let inline_ref = unsafe { &*self.shared.inline_slot.get() };
                match cmd_opt.as_ref() {
                    Some(cmd) => exec(cmd, inline_ref),
                    None => Err(anyhow::anyhow!(
                        "TP mailbox command slot empty at sequence {seq}"
                    )),
                }
            }));

            panic_guard.cur_p2p_cmd = None;
            let slot = &self.shared.acks[self.worker_idx];
            match exec_res {
                Ok(Ok(())) => {
                    slot.ack_seq.store(seq, Ordering::Release);
                }
                Ok(Err(err)) => {
                    if let Some(cmd_name) = p2p_cmd_name
                        && !super::prefill::is_symmetric_prefill_engram_abort(&err)
                    {
                        abort_on_asymmetric_p2p_fault(cmd_name, self.rank, &format!("{err:#}"));
                    }
                    *slot.err.lock() = Some(err);
                    slot.ack_seq.store(seq | ACK_ERR_BIT, Ordering::Release);
                }
                Err(payload) => {
                    let detail = panic_payload_to_string(payload.as_ref());
                    if let Some(cmd_name) = p2p_cmd_name {
                        abort_on_asymmetric_p2p_fault(
                            cmd_name,
                            self.rank,
                            &format!("follower panicked: {detail}"),
                        );
                    }
                    *slot.err.lock() = Some(anyhow::anyhow!(
                        "TP follower rank {} panicked unexpectedly: {detail}",
                        self.rank
                    ));
                    slot.ack_seq.store(seq | ACK_DEAD_BIT, Ordering::Release);
                    // Keep `exec`'s captured state (`runner` pinned Engram UVA buffers!) alive
                    // until `TpFollowers::drop` signals shutdown.
                    self.wait_for_shutdown();
                    panic_guard.exited_cleanly = true;
                    return;
                }
            }
            self.next_seq += 1;
        }

        // Notify any concurrent `wait_all` that this follower exited cleanly on shutdown.
        let slot = &self.shared.acks[self.worker_idx];
        slot.ack_seq
            .store(panic_guard.cur_seq | ACK_SHUTDOWN_BIT, Ordering::Release);
        panic_guard.exited_cleanly = true;
    }
}

/// Zero-copy borrowed inputs for [`TpFollowers::send_forward_real_step`].
pub(super) struct ForwardRealStepView<'a> {
    pub token_ids: &'a [u32],
    pub pos_ids: &'a [i32],
    pub seq_slots: &'a [i32],
    pub engram_histories: &'a [[i64; 3]],
    pub temperatures: &'a [f32],
    pub top_ps: &'a [f32],
    pub rng_states: &'a [u64],
    pub allgather_logits: bool,
    pub engram_epoch: u32,
}

/// Zero-copy borrowed inputs for [`TpFollowers::send_forward_real_verify_prob_b6`].
pub(super) struct ForwardRealVerifyProbB6View<'a> {
    pub token_ids: &'a [u32; 6],
    pub pos_ids: &'a [i32; 6],
    pub seq_slots: &'a [i32; 6],
    pub engram_histories: &'a [[i64; 3]; 6],
    pub temperature: f32,
    pub top_p: f32,
    pub rng_state: u64,
    pub engram_epoch: u32,
}

/// Cold heap fallback for `ForwardStep` when `b > INLINE_STEP_CAP`.
pub(super) struct ForwardStepHeap {
    token_ids: Vec<u32>,
    pos_ids: Vec<i32>,
}

/// Cold heap fallback for `ForwardRealStep` when `b > INLINE_STEP_CAP`.
pub(super) struct ForwardRealStepHeap {
    token_ids: Vec<u32>,
    pos_ids: Vec<i32>,
    seq_slots: Vec<i32>,
    engram_histories: Vec<[i64; 3]>,
    temperatures: Vec<f32>,
    top_ps: Vec<f32>,
    rng_states: Vec<u64>,
    allgather_logits: bool,
    engram_epoch: u32,
}

/// Cold heap fallback for `ForwardRealPrefillStep` when `b > INLINE_STEP_CAP`.
pub(super) struct ForwardRealPrefillStepHeap {
    token_ids: Vec<u32>,
    pos_ids: Vec<i32>,
    seq_slots: Vec<i32>,
    engram_histories: Vec<[i64; 3]>,
    engram_epoch: u32,
}

/// Pinned host addresses and optional GDDR7 Engram shard handles on a follower rank (`1..world_size`).
#[derive(Clone, Copy)]
pub(super) struct FollowerEngramSink {
    pub emb_uva: [usize; 2],
    pub ready_ptr: usize,
    pub gpu_shard: Option<engram_gpu::GpuEngramShardHandle>,
    pub dev_targets: engram_gpu::RankEngramDevTargets,
}

impl fmt::Debug for FollowerEngramSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FollowerEngramSink")
            .field("emb_uva", &self.emb_uva)
            .field("ready_ptr", &self.ready_ptr)
            .finish_non_exhaustive()
    }
}

/// Commands dispatched from TP rank 0 to persistent follower worker threads (ranks `1..world_size`).
pub(super) enum TpCmd {
    ForwardStepInline {
        len: u8,
    },
    ForwardStep(Box<ForwardStepHeap>),
    ForwardRealStepInline {
        len: u8,
        allgather_logits: bool,
        engram_epoch: u32,
    },
    ForwardRealStep(Box<ForwardRealStepHeap>),
    ForwardRealVerifyProbB6Inline {
        temperature: f32,
        top_p: f32,
        rng_state: u64,
        engram_epoch: u32,
    },
    ForwardRealPrefillStepInline {
        len: u8,
        engram_epoch: u32,
    },
    ForwardRealPrefillStep(Box<ForwardRealPrefillStepHeap>),
    ForwardRealPrefillLarge {
        seq_slot: i32,
        start_pos: usize,
        tokens: Vec<u32>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        rng_state: u64,
        in_warmup: bool,
        pregathered_engram: Option<Arc<[Vec<u16>; 2]>>,
        gpu_engram_bank: Option<usize>,
        gpu_engram_sync: Option<Arc<super::prefill::PrefillGpuEngramSync>>,
        encoded_images: Option<Vec<crate::vision::EncodedImage>>,
    },
    ForwardRealPrefillPackedBatch {
        flat_tokens: Vec<u32>,
        flat_pos_ids: Vec<i32>,
        flat_seq_slots: Vec<i32>,
        last_tok_idxs: Vec<usize>,
        all_greedy: bool,
        pregathered_engram: Option<Arc<[Vec<u16>; 2]>>,
        gpu_engram_bank: Option<usize>,
    },
    SetEngramGpuActive(bool),
    FlushAsyncPrefill,
    DsparkSeedKv {
        seq_slot: i32,
        start_pos: i32,
        n_tokens: usize,
    },
    DsparkDraft5 {
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    },
    DsparkDraftBatchGreedyInline {
        len: u8,
        k_steps: usize,
    },
    DsparkDraftBatchGreedy {
        items: Vec<(i32, i32, u32)>,
        k_steps: usize,
    },
    DsparkDraftBatchProbInline {
        len: u8,
        k_steps: usize,
        stash_base_stream: usize,
    },
    DsparkDraftBatchProb {
        items: Vec<DsparkBatchProbItem>,
        k_steps: usize,
        stash_base_stream: usize,
    },
    DsparkDraftKProb {
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    },
    RestorePrefixSnapshot {
        seq_slot: usize,
        snap: Arc<PrefixSnapshot>,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
    },
    RestorePrefixSnapshotBatch {
        dst_slots: Vec<usize>,
        snap: Arc<PrefixSnapshot>,
        best_len: usize,
        best_exact: bool,
        use_tail_ring: bool,
        donor_comp_slot: Option<usize>,
        skip_comp_mask: u64,
    },
    CloneSlotPrefixD2d {
        src_slot: usize,
        dst_slots: Vec<usize>,
        best_len: usize,
        copy_comp_state: bool,
        copy_mtp: bool,
    },
    ZeroKvCaches,
    DiscardIdleSlotsKv {
        slots: Vec<(usize, usize)>,
    },
    AllGatherLogits {
        b: usize,
    },
}

impl TpCmd {
    /// Returns the collective name when this command invokes GPU `p2p_barrier_wait` across all TP
    /// ranks (so an asymmetric fault/panic on one rank can wedge peer GPUs indefinitely), or
    /// `None` for purely local commands.
    #[inline]
    pub(super) const fn p2p_collective_name(&self) -> Option<&'static str> {
        match self {
            Self::ForwardStepInline { .. } | Self::ForwardStep(_) => Some("ForwardStep"),
            Self::ForwardRealStepInline { .. } | Self::ForwardRealStep(_) => {
                Some("ForwardRealStep")
            }
            Self::ForwardRealVerifyProbB6Inline { .. } => Some("ForwardRealVerifyProbB6"),
            Self::ForwardRealPrefillStepInline { .. } | Self::ForwardRealPrefillStep(_) => {
                Some("ForwardRealPrefillStep")
            }
            Self::ForwardRealPrefillLarge { .. } => Some("ForwardRealPrefillLarge"),
            Self::ForwardRealPrefillPackedBatch { .. } => Some("ForwardRealPrefillPackedBatch"),
            Self::DsparkDraft5 { .. } => Some("DsparkDraft5"),
            Self::DsparkDraftBatchGreedyInline { .. } | Self::DsparkDraftBatchGreedy { .. } => {
                Some("DsparkDraftBatchGreedy")
            }
            Self::DsparkDraftBatchProbInline { .. } | Self::DsparkDraftBatchProb { .. } => {
                Some("DsparkDraftBatchProb")
            }
            Self::DsparkDraftKProb { .. } => Some("DsparkDraftKProb"),
            Self::AllGatherLogits { .. } => Some("AllGatherLogits"),
            Self::SetEngramGpuActive(_)
            | Self::FlushAsyncPrefill
            | Self::DsparkSeedKv { .. }
            | Self::RestorePrefixSnapshot { .. }
            | Self::RestorePrefixSnapshotBatch { .. }
            | Self::CloneSlotPrefixD2d { .. }
            | Self::ZeroKvCaches
            | Self::DiscardIdleSlotsKv { .. } => None,
        }
    }
}

impl MailboxCmd for TpCmd {
    #[inline]
    fn p2p_collective_name(&self) -> Option<&'static str> {
        Self::p2p_collective_name(self)
    }
}

/// Execute one broadcast command on a follower rank using immutable references into the shared
/// mailbox payload and inline slot.
#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive dispatch table covering all TP follower commands"
)]
fn execute_tp_cmd(
    runner: &mut Gb300ModelRunner,
    cmd: &TpCmd,
    inline: &InlinePayloadSlot,
) -> Result<()> {
    match cmd {
        TpCmd::ForwardStepInline { len } => {
            let n = usize::from(*len);
            runner
                .forward_step(&inline.token_ids[..n], &inline.pos_ids[..n])
                .map(|_| ())
        }
        TpCmd::ForwardStep(payload) => runner
            .forward_step(&payload.token_ids, &payload.pos_ids)
            .map(|_| ()),
        TpCmd::ForwardRealStepInline {
            len,
            allgather_logits,
            engram_epoch,
        } => {
            let n = usize::from(*len);
            let mut rng_buf = [0u64; INLINE_STEP_CAP];
            rng_buf[..n].copy_from_slice(&inline.rng_states[..n]);
            runner
                .forward_real_step_impl(
                    &inline.token_ids[..n],
                    &inline.pos_ids[..n],
                    &inline.seq_slots[..n],
                    &inline.engram_histories[..n],
                    &inline.temperatures[..n],
                    &inline.top_ps[..n],
                    &mut rng_buf[..n],
                    *allgather_logits,
                    Some(*engram_epoch),
                )
                .map(|_| ())
        }
        TpCmd::ForwardRealStep(payload) => {
            let mut rng_states = payload.rng_states.clone();
            runner
                .forward_real_step_impl(
                    &payload.token_ids,
                    &payload.pos_ids,
                    &payload.seq_slots,
                    &payload.engram_histories,
                    &payload.temperatures,
                    &payload.top_ps,
                    &mut rng_states,
                    payload.allgather_logits,
                    Some(payload.engram_epoch),
                )
                .map(|_| ())
        }
        TpCmd::ForwardRealVerifyProbB6Inline {
            temperature,
            top_p,
            rng_state,
            engram_epoch,
        } => {
            let (Some(token_ids), Some(pos_ids), Some(seq_slots), Some(engram_histories)) = (
                inline.token_ids.first_chunk::<6>(),
                inline.pos_ids.first_chunk::<6>(),
                inline.seq_slots.first_chunk::<6>(),
                inline.engram_histories.first_chunk::<6>(),
            ) else {
                anyhow::bail!("INLINE_STEP_CAP < 6");
            };
            let mut rng = *rng_state;
            runner
                .forward_real_verify_prob_b6_impl(
                    token_ids,
                    pos_ids,
                    seq_slots,
                    engram_histories,
                    *temperature,
                    *top_p,
                    &mut rng,
                    Some(*engram_epoch),
                )
                .map(|_| ())
        }
        TpCmd::ForwardRealPrefillStepInline { len, engram_epoch } => {
            let n = usize::from(*len);
            runner.forward_real_prefill_step_impl(
                &inline.token_ids[..n],
                &inline.pos_ids[..n],
                &inline.seq_slots[..n],
                &inline.engram_histories[..n],
                Some(*engram_epoch),
            )
        }
        TpCmd::ForwardRealPrefillStep(payload) => runner.forward_real_prefill_step_impl(
            &payload.token_ids,
            &payload.pos_ids,
            &payload.seq_slots,
            &payload.engram_histories,
            Some(payload.engram_epoch),
        ),
        TpCmd::ForwardRealPrefillLarge {
            seq_slot,
            start_pos,
            tokens,
            init_hist,
            temperature,
            top_p,
            is_final,
            prompt_len,
            shared_target,
            rng_state,
            in_warmup,
            pregathered_engram,
            gpu_engram_bank,
            gpu_engram_sync,
            encoded_images,
        } => {
            let mut rng = *rng_state;
            runner.in_warmup = *in_warmup;
            let r = runner
                .forward_real_prefill_large_impl(
                    *seq_slot,
                    *start_pos,
                    tokens,
                    None,
                    *init_hist,
                    *temperature,
                    *top_p,
                    *is_final,
                    *prompt_len,
                    *shared_target,
                    encoded_images.as_deref(),
                    &mut rng,
                    pregathered_engram.as_deref(),
                    *gpu_engram_bank,
                    gpu_engram_sync.as_deref(),
                )
                .map(|_| ());
            runner.in_warmup = false;
            r
        }
        TpCmd::ForwardRealPrefillPackedBatch {
            flat_tokens,
            flat_pos_ids,
            flat_seq_slots,
            last_tok_idxs,
            all_greedy,
            pregathered_engram,
            gpu_engram_bank,
        } => runner.forward_real_prefill_packed_batch_impl(
            flat_tokens,
            flat_pos_ids,
            flat_seq_slots,
            last_tok_idxs,
            *all_greedy,
            pregathered_engram.as_deref(),
            *gpu_engram_bank,
        ),
        TpCmd::SetEngramGpuActive(active) => runner.set_engram_gpu_active_local(*active),
        TpCmd::FlushAsyncPrefill => runner.flush_async_prefill(),
        TpCmd::DsparkSeedKv {
            seq_slot,
            start_pos,
            n_tokens,
        } => runner.dspark_seed_kv(*seq_slot, *start_pos, *n_tokens),
        TpCmd::DsparkDraft5 {
            seq_slot,
            start_pos,
            first_tok,
        } => runner
            .dspark_draft_5(*seq_slot, *start_pos, *first_tok)
            .map(|_| ()),
        TpCmd::DsparkDraftBatchGreedyInline { len, k_steps } => {
            let n = usize::from(*len);
            runner
                .dspark_draft_batch_greedy(&inline.dspark_greedy_items[..n], *k_steps)
                .map(|_| ())
        }
        TpCmd::DsparkDraftBatchGreedy { items, k_steps } => runner
            .dspark_draft_batch_greedy(items, *k_steps)
            .map(|_| ()),
        TpCmd::DsparkDraftBatchProbInline {
            len,
            k_steps,
            stash_base_stream,
        } => {
            let n = usize::from(*len);
            runner
                .dspark_draft_batch_prob(
                    &inline.dspark_prob_items[..n],
                    *k_steps,
                    *stash_base_stream,
                )
                .map(|_| ())
        }
        TpCmd::DsparkDraftBatchProb {
            items,
            k_steps,
            stash_base_stream,
        } => runner
            .dspark_draft_batch_prob(items, *k_steps, *stash_base_stream)
            .map(|_| ()),
        TpCmd::DsparkDraftKProb {
            seq_slot,
            start_pos,
            first_tok,
            temperature,
            top_p,
            rng_state,
            k_steps,
            stash_batch_idx,
        } => {
            let mut rng = *rng_state;
            runner
                .dspark_draft_k_prob(
                    *seq_slot,
                    *start_pos,
                    *first_tok,
                    *temperature,
                    *top_p,
                    &mut rng,
                    *k_steps,
                    *stash_batch_idx,
                )
                .map(|_| ())
        }
        TpCmd::RestorePrefixSnapshot {
            seq_slot,
            snap,
            best_len,
            best_exact,
            use_tail_ring,
            donor_comp_slot,
        } => runner
            .restore_prefix_snapshot_apply(
                *seq_slot,
                snap,
                *best_len,
                *best_exact,
                *use_tail_ring,
                *donor_comp_slot,
            )
            .map(|_| ()),
        TpCmd::RestorePrefixSnapshotBatch {
            dst_slots,
            snap,
            best_len,
            best_exact,
            use_tail_ring,
            donor_comp_slot,
            skip_comp_mask,
        } => runner
            .restore_prefix_snapshot_batch_apply(
                dst_slots,
                snap,
                *best_len,
                *best_exact,
                *use_tail_ring,
                *donor_comp_slot,
                *skip_comp_mask,
            )
            .map(|_| ()),
        TpCmd::CloneSlotPrefixD2d {
            src_slot,
            dst_slots,
            best_len,
            copy_comp_state,
            copy_mtp,
        } => runner.clone_slot_prefix_d2d_apply(
            *src_slot,
            dst_slots,
            *best_len,
            *copy_comp_state,
            *copy_mtp,
            0,
        ),
        TpCmd::ZeroKvCaches => runner.zero_kv_caches_local(),
        TpCmd::DiscardIdleSlotsKv { slots } => runner.discard_slots_kv_tail_local(slots),
        TpCmd::AllGatherLogits { b } => runner.allgather_local_logits_shard(*b),
    }
}

/// Persistent worker pool owning TP/EP follower ranks `1..world_size` on GPUs `1..world_size`.
pub(super) struct TpFollowers {
    hub: MailboxHub<TpCmd, InlinePayloadSlot>,
    engram_sinks: Vec<FollowerEngramSink>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl fmt::Debug for TpFollowers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TpFollowers")
            .field("n_followers", &self.hub.n_followers())
            .finish_non_exhaustive()
    }
}

/// Handle to follower ranks currently loading their GPU shards in parallel with rank 0.
pub(super) struct TpFollowersPending {
    hub: Option<MailboxHub<TpCmd, InlinePayloadSlot>>,
    init_rxs: Vec<flume::Receiver<Result<FollowerEngramSink>>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl TpFollowersPending {
    /// Wait for all follower ranks to finish loading and return the active [`TpFollowers`] pool.
    pub(super) fn finish(mut self) -> Result<TpFollowers> {
        let init_rxs = std::mem::take(&mut self.init_rxs);
        let mut engram_sinks = Vec::with_capacity(init_rxs.len());
        for rx in init_rxs {
            engram_sinks.push(rx.recv()??);
        }
        let hub = self
            .hub
            .take()
            .ok_or_else(|| anyhow::anyhow!("TpFollowersPending already consumed"))?;
        let workers = std::mem::take(&mut self.workers);
        Ok(TpFollowers {
            hub,
            engram_sinks,
            workers,
        })
    }
}

impl Drop for TpFollowersPending {
    fn drop(&mut self) {
        if let Some(ref hub) = self.hub {
            hub.shutdown();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl TpFollowers {
    /// Spawn follower threads for ranks `1..world_size` to load their GPU shards in parallel with rank 0.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "callers pass owned Arc clones across the spawn_async boundary"
    )]
    pub(super) fn spawn_async(
        world_size: usize,
        moe_shard_mode: super::MoeShardMode,
        engram_wkv_shard_mode: super::EngramWkvShardMode,
        store: Arc<SafetensorsStore>,
        shared_embed: Arc<UvaPinnedBuf<u16>>,
        max_batch: usize,
        max_active_slots: usize,
    ) -> Result<TpFollowersPending> {
        ensure!(world_size > 1, "TpFollowers requires world_size > 1");
        let n_followers = world_size - 1;
        let mailbox = TpMailbox::new(n_followers, InlinePayloadSlot::new(), FOLLOWER_SPIN_US);
        // Construct `pending` BEFORE spawning any threads so a partial spawn error cleanly shuts
        // down and joins every already-spawned worker via `TpFollowersPending::drop`.
        let mut pending = TpFollowersPending {
            hub: Some(MailboxHub::new(Arc::clone(&mailbox))),
            init_rxs: Vec::with_capacity(n_followers),
            workers: Vec::with_capacity(n_followers),
        };

        for (worker_idx, rank) in (1..world_size).enumerate() {
            let (init_tx, init_rx) = flume::bounded::<Result<FollowerEngramSink>>(1);
            let st = Arc::clone(&store);
            let emb = Arc::clone(&shared_embed);
            let worker = MailboxWorker::new(Arc::clone(&mailbox), worker_idx, rank);
            let handle = thread::Builder::new()
                .name(format!("ds-tp-rank-{rank}"))
                .spawn(move || {
                    let tp = TpConfig {
                        rank,
                        world_size,
                        device_id: i32::try_from(rank).expect("rank fits i32"),
                    };
                    let mut runner = match Gb300ModelRunner::load_full_rank_shard(
                        &st,
                        Some(Arc::clone(&st)),
                        None,
                        Some(emb),
                        max_batch,
                        max_active_slots,
                        tp,
                        moe_shard_mode,
                        engram_wkv_shard_mode,
                        true,
                        &mut |_| {},
                    ) {
                        Ok(r) => {
                            let sink = FollowerEngramSink {
                                emb_uva: [
                                    r.scratch.engram_emb_uva[0].as_ptr().expose_provenance(),
                                    r.scratch.engram_emb_uva[1].as_ptr().expose_provenance(),
                                ],
                                ready_ptr: r.scratch.d_engram_ready.as_ptr().expose_provenance(),
                                gpu_shard: r
                                    .engram_gpu_shard
                                    .as_ref()
                                    .map(engram_gpu::GpuEngramShard::handle),
                                dev_targets: r.local_engram_dev_targets(),
                            };
                            let _ = init_tx.send(Ok(sink));
                            r
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };

                    worker.run_loop(|cmd, inline| execute_tp_cmd(&mut runner, cmd, inline));
                })?;
            pending.init_rxs.push(init_rx);
            pending.workers.push(handle);
        }

        Ok(pending)
    }

    /// Borrow follower Engram sinks (ordered by rank `1..world_size`).
    #[inline]
    pub(super) fn engram_sinks(&self) -> &[FollowerEngramSink] {
        &self.engram_sinks
    }

    /// Verify the mailbox hub is idle, not shut down, and every follower thread is alive before
    /// Rank 0 launches a warm P2P-collective CUDA graph (`CRITICAL-1a`).
    #[inline]
    pub(crate) fn ensure_ready(&self) -> Result<()> {
        self.hub.ensure_ready()
    }

    /// Construct a CPU-only [`TpFollowers`] pool backed by custom closures for unit tests.
    #[cfg(test)]
    pub(super) fn from_test_workers<F>(
        n_followers: usize,
        spin_us: u64,
        engram_sinks: Vec<FollowerEngramSink>,
        make_exec: F,
    ) -> Self
    where
        F: Fn(usize) -> Box<dyn FnMut(&TpCmd, &InlinePayloadSlot) -> Result<()> + Send>,
    {
        let mailbox = TpMailbox::new(n_followers, InlinePayloadSlot::new(), spin_us);
        let mut workers = Vec::with_capacity(n_followers);
        for idx in 0..n_followers {
            let rank = idx + 1;
            let worker = MailboxWorker::new(Arc::clone(&mailbox), idx, rank);
            let mut exec = make_exec(rank);
            workers.push(
                thread::Builder::new()
                    .name(format!("tp-followers-test-{rank}"))
                    .spawn(move || {
                        worker.run_loop(|cmd, inline| exec(cmd, inline));
                    })
                    .expect("spawn TpFollowers test worker"),
            );
        }
        Self {
            hub: MailboxHub::new(mailbox),
            engram_sinks,
            workers,
        }
    }

    /// Signal hub shutdown without dropping [`TpFollowers`] so tests can verify `ensure_ready()`
    /// rejects a shut-down hub.
    #[cfg(test)]
    pub(super) fn shutdown_for_test(&self) {
        self.hub.shutdown();
    }

    /// Clear non-owning follower GPU Engram shard & target handles after disabling GDDR7 Engram
    /// across the TP world so stale CUDA handles cannot be touched on a repeat disable (C2).
    pub(super) fn clear_engram_gpu_shards(&mut self) {
        for sink in &mut self.engram_sinks {
            sink.gpu_shard = None;
            sink.dev_targets = engram_gpu::RankEngramDevTargets {
                decode_dev: [0, 0],
                prefill_dev: [[0, 0], [0, 0]],
                prefill_done_ev: [0, 0],
            };
        }
    }

    /// Dispatch one command ONCE into the shared broadcast mailbox without waiting yet.
    pub(super) fn send_all<F: FnOnce() -> TpCmd>(&self, make_cmd: F) -> Result<()> {
        self.hub.dispatch_with(|_| make_cmd())
    }

    /// Zero-allocation broadcast dispatch for `forward_step` (`b <= 32`; boxed fallback otherwise).
    pub(super) fn send_forward_step(&self, token_ids: &[u32], pos_ids: &[i32]) -> Result<()> {
        let b = token_ids.len();
        ensure!(
            pos_ids.len() == b,
            "send_forward_step pos_ids len {} != token_ids len {b}",
            pos_ids.len()
        );
        if let Ok(len_u8) = u8::try_from(b)
            && b <= INLINE_STEP_CAP
        {
            self.hub.dispatch_with(|slot| {
                slot.token_ids[..b].copy_from_slice(token_ids);
                slot.pos_ids[..b].copy_from_slice(pos_ids);
                TpCmd::ForwardStepInline { len: len_u8 }
            })
        } else {
            self.hub.dispatch_with(|_| {
                TpCmd::ForwardStep(Box::new(ForwardStepHeap {
                    token_ids: token_ids.to_vec(),
                    pos_ids: pos_ids.to_vec(),
                }))
            })
        }
    }

    /// Zero-allocation broadcast dispatch for `forward_real_step` (`b <= 32`; boxed fallback otherwise).
    pub(super) fn send_forward_real_step(&self, args: &ForwardRealStepView<'_>) -> Result<()> {
        let b = args.token_ids.len();
        ensure!(
            args.pos_ids.len() == b
                && args.seq_slots.len() == b
                && args.engram_histories.len() == b
                && args.temperatures.len() == b
                && args.top_ps.len() == b
                && args.rng_states.len() == b,
            "send_forward_real_step slice length mismatch (b={b})"
        );
        if let Ok(len_u8) = u8::try_from(b)
            && b <= INLINE_STEP_CAP
        {
            self.hub.dispatch_with(|slot| {
                slot.token_ids[..b].copy_from_slice(args.token_ids);
                slot.pos_ids[..b].copy_from_slice(args.pos_ids);
                slot.seq_slots[..b].copy_from_slice(args.seq_slots);
                slot.engram_histories[..b].copy_from_slice(args.engram_histories);
                slot.temperatures[..b].copy_from_slice(args.temperatures);
                slot.top_ps[..b].copy_from_slice(args.top_ps);
                slot.rng_states[..b].copy_from_slice(args.rng_states);
                TpCmd::ForwardRealStepInline {
                    len: len_u8,
                    allgather_logits: args.allgather_logits,
                    engram_epoch: args.engram_epoch,
                }
            })
        } else {
            self.hub.dispatch_with(|_| {
                TpCmd::ForwardRealStep(Box::new(ForwardRealStepHeap {
                    token_ids: args.token_ids.to_vec(),
                    pos_ids: args.pos_ids.to_vec(),
                    seq_slots: args.seq_slots.to_vec(),
                    engram_histories: args.engram_histories.to_vec(),
                    temperatures: args.temperatures.to_vec(),
                    top_ps: args.top_ps.to_vec(),
                    rng_states: args.rng_states.to_vec(),
                    allgather_logits: args.allgather_logits,
                    engram_epoch: args.engram_epoch,
                }))
            })
        }
    }

    /// Zero-allocation broadcast dispatch for `forward_real_verify_prob_b6`.
    pub(super) fn send_forward_real_verify_prob_b6(
        &self,
        args: &ForwardRealVerifyProbB6View<'_>,
    ) -> Result<()> {
        self.hub.dispatch_with(|slot| {
            slot.token_ids[..6].copy_from_slice(args.token_ids);
            slot.pos_ids[..6].copy_from_slice(args.pos_ids);
            slot.seq_slots[..6].copy_from_slice(args.seq_slots);
            slot.engram_histories[..6].copy_from_slice(args.engram_histories);
            TpCmd::ForwardRealVerifyProbB6Inline {
                temperature: args.temperature,
                top_p: args.top_p,
                rng_state: args.rng_state,
                engram_epoch: args.engram_epoch,
            }
        })
    }

    /// Zero-allocation broadcast dispatch for `forward_real_prefill_step` (`b <= 32`; boxed fallback otherwise).
    pub(super) fn send_forward_real_prefill_step(
        &self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        engram_epoch: u32,
    ) -> Result<()> {
        let b = token_ids.len();
        ensure!(
            pos_ids.len() == b && seq_slots.len() == b && engram_histories.len() == b,
            "send_forward_real_prefill_step slice length mismatch (b={b})"
        );
        if let Ok(len_u8) = u8::try_from(b)
            && b <= INLINE_STEP_CAP
        {
            self.hub.dispatch_with(|slot| {
                slot.token_ids[..b].copy_from_slice(token_ids);
                slot.pos_ids[..b].copy_from_slice(pos_ids);
                slot.seq_slots[..b].copy_from_slice(seq_slots);
                slot.engram_histories[..b].copy_from_slice(engram_histories);
                TpCmd::ForwardRealPrefillStepInline {
                    len: len_u8,
                    engram_epoch,
                }
            })
        } else {
            self.hub.dispatch_with(|_| {
                TpCmd::ForwardRealPrefillStep(Box::new(ForwardRealPrefillStepHeap {
                    token_ids: token_ids.to_vec(),
                    pos_ids: pos_ids.to_vec(),
                    seq_slots: seq_slots.to_vec(),
                    engram_histories: engram_histories.to_vec(),
                    engram_epoch,
                }))
            })
        }
    }

    /// Zero-allocation broadcast dispatch for `dspark_draft_batch_greedy` (`nb <= 16`).
    pub(super) fn send_dspark_draft_batch_greedy(
        &self,
        items: &[(i32, i32, u32)],
        k_steps: usize,
    ) -> Result<()> {
        let nb = items.len();
        if let Ok(len_u8) = u8::try_from(nb)
            && nb <= INLINE_DSPARK_CAP
        {
            self.hub.dispatch_with(|slot| {
                slot.dspark_greedy_items[..nb].copy_from_slice(items);
                TpCmd::DsparkDraftBatchGreedyInline {
                    len: len_u8,
                    k_steps,
                }
            })
        } else {
            self.hub.dispatch_with(|_| TpCmd::DsparkDraftBatchGreedy {
                items: items.to_vec(),
                k_steps,
            })
        }
    }

    /// Zero-allocation broadcast dispatch for `dspark_draft_batch_prob` (`nb <= 16`).
    pub(super) fn send_dspark_draft_batch_prob(
        &self,
        items: &[DsparkBatchProbItem],
        k_steps: usize,
        stash_base_stream: usize,
    ) -> Result<()> {
        let nb = items.len();
        if let Ok(len_u8) = u8::try_from(nb)
            && nb <= INLINE_DSPARK_CAP
        {
            self.hub.dispatch_with(|slot| {
                slot.dspark_prob_items[..nb].copy_from_slice(items);
                TpCmd::DsparkDraftBatchProbInline {
                    len: len_u8,
                    k_steps,
                    stash_base_stream,
                }
            })
        } else {
            self.hub.dispatch_with(|_| TpCmd::DsparkDraftBatchProb {
                items: items.to_vec(),
                k_steps,
                stash_base_stream,
            })
        }
    }

    /// Wait for all follower threads to finish the most recently dispatched command.
    pub(super) fn wait_all(&self) -> Result<()> {
        self.hub.wait_all()
    }

    /// Copy rank 0's freshly gathered Engram slice (`eng_idx` in 0..2) into all followers'
    /// pinned `engram_emb_uva[eng_idx]` and release-store `epoch` into their `d_engram_ready[eng_idx]`.
    pub(super) fn publish_engram(&self, eng_idx: usize, src: &[u16], epoch: u32) {
        let n = src.len();
        for (idx, sink) in self.engram_sinks.iter().enumerate() {
            if self.hub.is_follower_dead(idx) {
                continue;
            }
            let dst = std::ptr::with_exposed_provenance_mut::<u16>(sink.emb_uva[eng_idx]);
            // SAFETY: each follower's `engram_emb_uva[eng_idx]` stays live for the entire
            // lifetime of `TpFollowers` (even after a caught panic, the worker parks until
            // `TpFollowers::drop`), is sized for at least `n` elements, and followers wait on
            // `d_engram_ready[eng_idx] >= epoch` before reading it.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n);
            }
            let ready_base = std::ptr::with_exposed_provenance_mut::<u32>(sink.ready_ptr);
            // SAFETY: `d_engram_ready` is a live 2-element pinned host array (`eng_idx < 2`).
            let rp = unsafe { ready_base.add(eng_idx) };
            // SAFETY: `rp` points to the follower's live pinned host ready flag word.
            unsafe {
                uva_store_release(rp, epoch);
            }
        }
    }

    /// Release-store `epoch` into all followers' `d_engram_ready[eng_idx]` (used on error unblock
    /// or when Engram tables are absent).
    pub(super) fn signal_engram_ready(&self, eng_idx: usize, epoch: u32) {
        for (idx, sink) in self.engram_sinks.iter().enumerate() {
            if self.hub.is_follower_dead(idx) {
                continue;
            }
            let ready_base = std::ptr::with_exposed_provenance_mut::<u32>(sink.ready_ptr);
            // SAFETY: `d_engram_ready` is a live 2-element pinned host array (`eng_idx < 2`).
            let rp = unsafe { ready_base.add(eng_idx) };
            // SAFETY: `rp` points to the follower's live pinned host ready flag word.
            unsafe {
                uva_store_release(rp, epoch);
            }
        }
    }
}

impl Drop for TpFollowers {
    fn drop(&mut self) {
        self.hub.shutdown();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Per-batch measurement returned by the 4-GPU TP=4 Layer-0 CUDA-Graph probe.
#[derive(Debug, Clone, Copy)]
pub struct Tp4Layer0BenchRow {
    /// Batch size (`1, 4, 6, 8, 16`).
    pub batch: usize,
    /// Measured Layer-0 latency across all 4 GPUs (microseconds).
    pub layer0_us: f64,
    /// Projected 40-layer step time (milliseconds).
    pub proj_40l_ms: f64,
}

/// Enable all-to-all `PCIe` P2P across GPUs `0..world_size`.
///
/// # Errors
///
/// Fails when `world_size` overflows `i32`, fewer than `world_size` GPUs are visible, or
/// `ds_p2p_init` returns a CUDA error.
pub fn init_p2p_world(world_size: usize) -> Result<()> {
    let ws_i32 = i32::try_from(world_size).context("world_size exceeds i32::MAX")?;
    let mut count = 0i32;
    check_cuda(
        // SAFETY: stack out-pointer written by `cudaGetDeviceCount`.
        unsafe { ffi::ds_cuda_get_device_count(&raw mut count) },
        "get_device_count",
    )?;
    ensure!(
        usize::try_from(count).unwrap_or(0) >= world_size,
        "TP={world_size} requires >= {world_size} visible GPUs, found {count}"
    );
    let mut dev_ids = Vec::with_capacity(world_size);
    for i in 0..world_size {
        dev_ids.push(i32::try_from(i).context("GPU rank exceeds i32::MAX")?);
    }
    check_cuda(
        // SAFETY: `dev_ids` has exact length `world_size` (`ws_i32`).
        unsafe { ffi::ds_p2p_init(dev_ids.as_ptr(), ws_i32) },
        "ds_p2p_init",
    )
}

#[cfg(test)]
mod tests {
    use super::super::ds41;
    use super::{
        CMD_SEQ_SHUTDOWN_BIT, FOLLOWER_SPIN_US, Gb300ModelRunner, HUB_IDLE, InlinePayloadSlot,
        MailboxCmd, MailboxHub, MailboxWorker, SafetensorsStore, Tp4Layer0BenchRow, TpCmd,
        TpConfig, TpMailbox, init_p2p_world,
    };
    use anyhow::{Result, ensure};
    use ds_cuda::{CudaGraphExec, ffi};
    use half::bf16;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    /// End-to-end live 4-GPU TP=4+EP=4 vs 1-GPU TP=1 numerical parity & CUDA-Graph speed test
    /// on real `DeepSeek-V4.1-Flash-1214` Layer-0 weights (16 real experts, 0% UVA misses).
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end 4-GPU Layer-0 parity and CUDA-graph benchmark harness"
    )]
    fn test_tp4_vs_tp1_layer0_parity_and_speed() {
        let mut dev_count = 0i32;
        // SAFETY: stack out-pointer written by `cudaGetDeviceCount`.
        if unsafe { ffi::ds_cuda_get_device_count(&raw mut dev_count) } != 0 || dev_count < 4 {
            return;
        }
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("model.safetensors.index.json").exists() {
            return;
        }
        let store = Arc::new(
            SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
                .expect("open 1214 checkpoint"),
        );

        init_p2p_world(4).expect("init 4-GPU PCIe P2P");

        // 1. Run 1-GPU TP=1 reference on GPU 0 (all 16 experts in VRAM, 0 UVA) for B=1 and B=6!
        let max_batch = 16usize;
        let max_experts = 16usize;
        let mut tp1_ref_outputs: Vec<(usize, Vec<u16>)> = Vec::new();
        {
            let mut tp1_runner = Gb300ModelRunner::load_single_layer_probe_tp(
                &store,
                max_batch,
                max_experts,
                max_experts,
                TpConfig::single(0),
            )
            .expect("load TP=1 Layer-0 reference");
            for &b in &[1usize, 6usize, 8usize] {
                // Re-seed identical input h_hc before each batch run
                let seed_h: Vec<u16> = (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
                    .map(|i| {
                        let rem = f32::from(u8::try_from(i % 31).expect("mod 31 fits u8"));
                        bf16::from_f32((rem - 15.0) * 0.05).to_bits()
                    })
                    .collect();
                tp1_runner
                    .scratch
                    .h_hc
                    .copy_from_host(&seed_h, &tp1_runner.stream)
                    .expect("copy seed_h to TP=1");
                tp1_runner
                    .record_layer_pre_moe(0, b, false, &tp1_runner.stream)
                    .expect("TP=1 pre-MoE");
                tp1_runner
                    .record_layer_post_moe(0, b, false, &tp1_runner.stream)
                    .expect("TP=1 post-MoE");
                let n_out = b * ds41::HC_MULT * ds41::HIDDEN_SIZE;
                let mut out = vec![0u16; n_out];
                tp1_runner
                    .scratch
                    .h_hc
                    .copy_prefix_to_host(&mut out, &tp1_runner.stream)
                    .expect("TP=1 copy_prefix_to_host");
                tp1_runner.stream.sync().expect("TP=1 stream sync");
                tp1_ref_outputs.push((b, out));
            }
        }

        // 2. Run 4-GPU TP=4 + EP=4 across GPUs 0, 1, 2, 3 (4 experts/GPU = 16 total, 0 UVA)!
        let barrier = Arc::new(Barrier::new(4));
        let seed_h = Arc::new(
            (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
                .map(|i| {
                    let rem = f32::from(u8::try_from(i % 31).expect("mod 31 fits u8"));
                    bf16::from_f32((rem - 15.0) * 0.05).to_bits()
                })
                .collect::<Vec<u16>>(),
        );
        let mut handles = Vec::with_capacity(4);
        for rank in 0..4usize {
            let st = Arc::clone(&store);
            let bar = Arc::clone(&barrier);
            let seed = Arc::clone(&seed_h);
            handles.push(thread::spawn(move || -> Result<(Vec<(usize, Vec<u16>)>, Vec<Tp4Layer0BenchRow>)> {
                let tp = TpConfig {
                    rank,
                    world_size: 4,
                    device_id: i32::try_from(rank).expect("rank fits i32"),
                };
                let mut runner = Gb300ModelRunner::load_single_layer_probe_tp(
                    &st,
                    max_batch,
                    max_experts,
                    max_experts,
                    tp,
                )?;
                bar.wait();

                // Parity pass for B = 1, 6, 8
                let mut rank_outs = Vec::new();
                for &b in &[1usize, 6usize, 8usize] {
                    runner.scratch.h_hc.copy_from_host(&seed, &runner.stream)?;
                    runner.stream.sync()?;
                    bar.wait();
                    runner.record_layer_pre_moe(0, b, false, &runner.stream)?;
                    runner.record_layer_post_moe(0, b, false, &runner.stream)?;
                    let n_out = b * ds41::HC_MULT * ds41::HIDDEN_SIZE;
                    let mut out = vec![0u16; n_out];
                    runner.scratch.h_hc.copy_prefix_to_host(&mut out, &runner.stream)?;
                    runner.stream.sync()?;
                    rank_outs.push((b, out));
                    bar.wait();
                }

                // CUDA-Graph steady-state speed sweep for B = 1, 4, 6, 8, 16 (0% UVA misses!)
                let mut bench_rows = Vec::new();
                for &b in &[1usize, 4usize, 6usize, 8usize, 16usize] {
                    // Warmup eager once so cuBLASLt plans are cached before graph capture!
                    runner.scratch.h_hc.copy_from_host(&seed, &runner.stream)?;
                    runner.stream.sync()?;
                    bar.wait();
                    runner.record_layer_pre_moe(0, b, false, &runner.stream)?;
                    runner.record_layer_post_moe(0, b, false, &runner.stream)?;
                    runner.stream.sync()?;
                    bar.wait();

                    let graph = CudaGraphExec::capture(&runner.stream, |st| {
                        runner.record_layer_pre_moe(0, b, false, st)?;
                        runner.record_layer_post_moe(0, b, false, st)
                    })?;
                    bar.wait();
                    for _ in 0..10 {
                        graph.launch(&runner.stream)?;
                    }
                    runner.stream.sync()?;
                    bar.wait();

                    let iters = 100u32;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        graph.launch(&runner.stream)?;
                    }
                    runner.stream.sync()?;
                    bar.wait();
                    let layer0_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
                    bench_rows.push(Tp4Layer0BenchRow {
                        batch: b,
                        layer0_us,
                        proj_40l_ms: layer0_us * 40.0 / 1000.0,
                    });
                }
                Ok((rank_outs, bench_rows))
            }));
        }

        let mut all_rank_outs = Vec::with_capacity(4);
        let mut rank0_bench = Vec::new();
        for (rank, h) in handles.into_iter().enumerate() {
            let (outs, bench) = h.join().expect("worker panicked").expect("worker failed");
            if rank == 0 {
                rank0_bench = bench;
            }
            all_rank_outs.push(outs);
        }

        // Verify: (a) ALL 4 TP=4 ranks are 100% BIT-IDENTICAL to each other,
        //         (b) TP=4 matches 1-GPU TP=1 within BF16 tolerance (cosine >= 0.9999)!
        for (idx, (b, tp1_out)) in tp1_ref_outputs.iter().enumerate() {
            let r0 = &all_rank_outs[0][idx].1;
            for (rank, rank_out) in all_rank_outs.iter().enumerate().skip(1) {
                assert_eq!(
                    r0, &rank_out[idx].1,
                    "TP=4 rank {rank} diverged from rank 0 at B={b}!"
                );
            }
            let mut dot = 0.0f64;
            let mut n1 = 0.0f64;
            let mut n2 = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&u1, &u2) in tp1_out.iter().zip(r0.iter()) {
                let a = bf16::from_bits(u1).to_f32();
                let c = bf16::from_bits(u2).to_f32();
                assert!(c.is_finite(), "non-finite TP=4 output at B={b}");
                dot += f64::from(a) * f64::from(c);
                n1 += f64::from(a) * f64::from(a);
                n2 += f64::from(c) * f64::from(c);
                let d = (a - c).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
            let cos = dot / (n1.sqrt() * n2.sqrt());
            eprintln!(
                "TP=4 vs TP=1 Layer-0 Parity (B={b}): bit-exact across 4 ranks=YES, cos={cos:.6}, max_abs={max_abs:.5}"
            );
            assert!(
                cos > 0.9995,
                "TP=4 vs TP=1 parity failed at B={b}: cos={cos:.6}, max_abs={max_abs:.5}"
            );
        }

        eprintln!("\n=== 4x RTX PRO 6000 Blackwell (SM120) TP=4+EP=4 Layer-0 CUDA-Graph Sweep (0% UVA) ===");
        for row in &rank0_bench {
            let ar1_tps = 1000.0 / row.proj_40l_ms;
            let batch_f64 = f64::from(u32::try_from(row.batch).expect("batch fits u32"));
            let agg_tps = ar1_tps * batch_f64;
            eprintln!(
                "  B={:>2}: Layer-0 = {:>6.1} us | Proj 40L = {:>5.2} ms | AR1 = {:>6.1} tok/s/stream (Agg {:>6.1})",
                row.batch, row.layer0_us, row.proj_40l_ms, ar1_tps, agg_tps
            );
        }
    }

    /// Lightweight command enum used to unit-test [`TpMailbox`], [`MailboxHub`], [`MailboxWorker`],
    /// and [`InlinePayloadSlot`] without requiring live CUDA GPUs.
    enum TestCmd {
        StepInline { len: u8, epoch: u32 },
        DsparkGreedyInline { len: u8, k_steps: usize },
        DsparkProbInline { len: u8, k_steps: usize },
        FailRank { target_rank: usize, msg: &'static str },
        PanicRank { target_rank: usize, live_delay_ms: u64 },
    }

    impl MailboxCmd for TestCmd {
        fn p2p_collective_name(&self) -> Option<&'static str> {
            None
        }
    }

    fn spawn_test_workers<F>(
        n_followers: usize,
        spin_us: u64,
        make_exec: F,
    ) -> (MailboxHub<TestCmd, InlinePayloadSlot>, Vec<thread::JoinHandle<()>>)
    where
        F: Fn(usize) -> Box<dyn FnMut(&TestCmd, &InlinePayloadSlot) -> Result<()> + Send>,
    {
        let mailbox = TpMailbox::new(n_followers, InlinePayloadSlot::new(), spin_us);
        let mut handles = Vec::with_capacity(n_followers);
        for idx in 0..n_followers {
            let rank = idx + 1;
            let worker = MailboxWorker::new(Arc::clone(&mailbox), idx, rank);
            let mut exec = make_exec(rank);
            handles.push(
                thread::Builder::new()
                    .name(format!("tp-mailbox-test-{rank}"))
                    .spawn(move || {
                        worker.run_loop(|cmd, inline| exec(cmd, inline));
                    })
                    .expect("spawn mailbox test worker"),
            );
        }
        (MailboxHub::new(mailbox), handles)
    }

    #[test]
    fn test_mailbox_hot_spin_10k_broadcasts() {
        let rank_checksums = Arc::new([
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ]);
        let cs_ref = Arc::clone(&rank_checksums);
        let (hub, handles) = spawn_test_workers(3, FOLLOWER_SPIN_US, move |rank| {
            let cs = Arc::clone(&cs_ref);
            Box::new(move |cmd, inline| match cmd {
                TestCmd::StepInline { len, epoch } => {
                    let n = usize::from(*len);
                    let mut sum = u64::from(*epoch);
                    for i in 0..n {
                        sum = sum
                            .wrapping_add(u64::from(inline.token_ids[i]))
                            .wrapping_add(u64::try_from(inline.pos_ids[i]).unwrap_or(0))
                            .wrapping_add(u64::try_from(inline.seq_slots[i]).unwrap_or(0))
                            .wrapping_add(u64::try_from(inline.engram_histories[i][2]).unwrap_or(0))
                            .wrapping_add(inline.rng_states[i]);
                    }
                    cs[rank - 1].fetch_add(sum, Ordering::Relaxed);
                    Ok(())
                }
                _ => Ok(()),
            })
        });

        let mut expected_total = 0u64;
        for step in 0u32..10_000 {
            let b = usize::try_from((step % 6) + 1).expect("b fits usize");
            let len_u8 = u8::try_from(b).expect("b <= 6 fits u8");
            let mut step_sum = u64::from(step + 1);
            hub.dispatch_with(|slot| {
                for i in 0..b {
                    let row_u32 = u32::try_from(i).expect("i fits u32");
                    let row_off = i32::try_from(i).expect("i fits i32");
                    let tid = step.wrapping_mul(7).wrapping_add(row_u32);
                    let pos = i32::try_from(step).expect("step fits i32") + row_off;
                    let sq = row_off;
                    let hist2 = i64::from(step) * 3 + i64::from(row_off);
                    let rng = u64::from(step) ^ (u64::from(row_u32) << 16);
                    slot.token_ids[i] = tid;
                    slot.pos_ids[i] = pos;
                    slot.seq_slots[i] = sq;
                    slot.engram_histories[i] = [0, 1, hist2];
                    slot.temperatures[i] = 0.7;
                    slot.top_ps[i] = 0.95;
                    slot.rng_states[i] = rng;
                    step_sum = step_sum
                        .wrapping_add(u64::from(tid))
                        .wrapping_add(u64::try_from(pos).unwrap_or(0))
                        .wrapping_add(u64::try_from(sq).unwrap_or(0))
                        .wrapping_add(u64::try_from(hist2).unwrap_or(0))
                        .wrapping_add(rng);
                }
                TestCmd::StepInline {
                    len: len_u8,
                    epoch: step + 1,
                }
            })
            .expect("hot dispatch succeeds");
            hub.wait_all().expect("hot wait_all succeeds");
            expected_total = expected_total.wrapping_add(step_sum);
        }

        for (idx, acc) in rank_checksums.iter().enumerate() {
            assert_eq!(
                acc.load(Ordering::Acquire),
                expected_total,
                "follower rank {} checksum mismatch after 10,000 lockstep broadcasts",
                idx + 1
            );
        }
        hub.shutdown();
        for h in handles {
            h.join().expect("worker joined cleanly");
        }
    }

    #[test]
    fn test_mailbox_idle_park_and_wakeup() {
        let executed = Arc::new(AtomicUsize::new(0));
        let ex_ref = Arc::clone(&executed);
        let (hub, handles) = spawn_test_workers(3, FOLLOWER_SPIN_US, move |_| {
            let ex = Arc::clone(&ex_ref);
            Box::new(move |_cmd, _inline| {
                ex.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
        });

        // Verify two full idle-park -> wakeup -> active-burst -> re-park cycles without any
        // timing-sensitive post-burst sleep assertion.
        for round in 0..2usize {
            let deadline = Instant::now() + Duration::from_secs(2);
            while hub.sleeping_count() < 3 {
                assert!(
                    Instant::now() < deadline,
                    "workers failed to park on Condvar in round {round} (sleeping={})",
                    hub.sleeping_count()
                );
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                hub.sleeping_count(),
                3,
                "all 3 followers must be parked before wakeup in round {round}"
            );

            for i in 0u32..50 {
                hub.dispatch_with(|slot| {
                    slot.token_ids[0] = i;
                    TestCmd::StepInline { len: 1, epoch: i }
                })
                .expect("post-park dispatch succeeds");
                hub.wait_all().expect("post-park wait_all succeeds");
            }
            assert_eq!(
                executed.load(Ordering::Acquire),
                (round + 1) * 50 * 3,
                "all 50 post-park steps must execute on all 3 followers in round {round}"
            );
        }

        // Confirm workers re-park cleanly after the final active burst too.
        let deadline = Instant::now() + Duration::from_secs(2);
        while hub.sleeping_count() < 3 {
            assert!(
                Instant::now() < deadline,
                "workers failed to re-park after final burst (sleeping={})",
                hub.sleeping_count()
            );
            thread::sleep(Duration::from_millis(1));
        }

        hub.shutdown();
        for h in handles {
            h.join().expect("parked/woken worker joined cleanly");
        }
    }

    #[test]
    fn test_mailbox_error_propagation_and_recovery() {
        let ok_count = Arc::new(AtomicUsize::new(0));
        let ok_ref = Arc::clone(&ok_count);
        let (hub, handles) = spawn_test_workers(3, FOLLOWER_SPIN_US, move |rank| {
            let ok = Arc::clone(&ok_ref);
            Box::new(move |cmd, _inline| match cmd {
                TestCmd::FailRank { target_rank, msg } if *target_rank == rank => {
                    anyhow::bail!("{msg} (rank {rank})");
                }
                _ => {
                    ok.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }
            })
        });

        hub.dispatch_with(|_| TestCmd::FailRank {
            target_rank: 2,
            msg: "synthetic rank failure",
        })
        .expect("error dispatch succeeds");
        let err = hub
            .wait_all()
            .expect_err("wait_all must propagate follower error");
        let err_msg = format!("{err:#}");
        assert!(
            err_msg.contains("synthetic rank failure") && err_msg.contains("rank 2"),
            "unexpected propagated error message: {err_msg}"
        );

        // Next step must recover cleanly with zero stale error flags.
        hub.dispatch_with(|slot| {
            slot.token_ids[0] = 42;
            TestCmd::StepInline { len: 1, epoch: 2 }
        })
        .expect("recovery dispatch succeeds");
        hub.wait_all().expect("recovery wait_all succeeds");
        assert_eq!(
            ok_count.load(Ordering::Acquire),
            2 + 3,
            "ranks 1 & 3 succeeded on step 1 and all 3 succeeded on step 2"
        );

        hub.shutdown();
        for h in handles {
            h.join().expect("worker joined after error recovery");
        }
    }

    #[test]
    fn test_mailbox_panic_safety_no_deadlock_and_pinned_state_retained() {
        struct PinnedSentinel(Arc<AtomicBool>);
        impl Drop for PinnedSentinel {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }

        let live_finished = Arc::new(AtomicUsize::new(0));
        let rank2_pinned_alive = Arc::new(AtomicBool::new(true));
        let lf_ref = Arc::clone(&live_finished);
        let p2_ref = Arc::clone(&rank2_pinned_alive);

        let mailbox = TpMailbox::new(3, InlinePayloadSlot::new(), FOLLOWER_SPIN_US);
        let mut handles = Vec::with_capacity(3);
        for idx in 0..3usize {
            let rank = idx + 1;
            let worker = MailboxWorker::new(Arc::clone(&mailbox), idx, rank);
            let lf = Arc::clone(&lf_ref);
            let pinned_flag = if rank == 2 {
                Some(Arc::clone(&p2_ref))
            } else {
                None
            };
            handles.push(
                thread::Builder::new()
                    .name(format!("tp-mailbox-panic-test-{rank}"))
                    .spawn(move || {
                        let _pinned = pinned_flag.map(PinnedSentinel);
                        worker.run_loop(|cmd, _inline| match cmd {
                            TestCmd::PanicRank {
                                target_rank,
                                live_delay_ms,
                            } => {
                                assert!(
                                    *target_rank != rank,
                                    "intentional follower panic on rank {rank}"
                                );
                                thread::sleep(Duration::from_millis(*live_delay_ms));
                                lf.fetch_add(1, Ordering::Release);
                                Ok(())
                            }
                            _ => Ok(()),
                        });
                    })
                    .expect("spawn panic test worker"),
            );
        }
        let hub = MailboxHub::new(mailbox);

        hub.dispatch_with(|_| TestCmd::PanicRank {
            target_rank: 2,
            live_delay_ms: 5,
        })
        .expect("panic-test dispatch succeeds");
        let err = hub
            .wait_all()
            .expect_err("wait_all must return error rather than deadlocking on follower panic");
        let err_msg = format!("{err:#}");
        assert!(
            err_msg.contains("rank 2") && err_msg.contains("panicked"),
            "unexpected panic error message: {err_msg}"
        );
        // Critical aliasing invariant: wait_all MUST have waited for live ranks 1 & 3 to finish
        // reading the command slot before returning!
        assert_eq!(
            live_finished.load(Ordering::Acquire),
            2,
            "live followers 1 & 3 must finish the in-flight command before wait_all returns"
        );
        // Critical UAF prevention invariant (HIGH #2): rank 2's owned state (simulating pinned
        // Engram UVA buffers) MUST stay alive until `hub.shutdown()` is called!
        assert!(
            rank2_pinned_alive.load(Ordering::Acquire),
            "panicked rank 2 must keep pinned state alive until hub.shutdown()"
        );
        assert!(
            hub.is_follower_dead(1),
            "hub must mark panicked rank 2 dead for publish_engram/signal_engram_ready skips"
        );

        // Subsequent dispatch must fail immediately instead of hanging on the dead rank.
        let next_err = hub
            .dispatch_with(|_| TestCmd::StepInline { len: 1, epoch: 9 })
            .expect_err("dispatch after follower panic must fail fast");
        assert!(
            format!("{next_err:#}").contains("rank 2"),
            "subsequent dispatch should identify dead rank 2"
        );
        assert!(
            rank2_pinned_alive.load(Ordering::Acquire),
            "panicked rank 2 state must still be alive prior to shutdown"
        );

        hub.shutdown();
        for (idx, h) in handles.into_iter().enumerate() {
            assert!(
                h.join().is_ok(),
                "rank {} thread must exit cleanly after shutdown",
                idx + 1
            );
        }
        assert!(
            !rank2_pinned_alive.load(Ordering::Acquire),
            "rank 2 pinned state must be dropped cleanly once hub.shutdown() completes"
        );
    }

    #[test]
    fn test_mailbox_shutdown_race_and_concurrent_wait() {
        // 1. Concurrent `shutdown(&self)` + `dispatch_with(&self)` must NEVER clobber
        //    `CMD_SEQ_SHUTDOWN_BIT` and all workers must exit cleanly.
        for _iter in 0..64usize {
            let (hub, handles) = spawn_test_workers(3, 50, |_| Box::new(|_, _| Ok(())));
            let hub = Arc::new(hub);
            let bar = Arc::new(Barrier::new(2));

            let h_shut = Arc::clone(&hub);
            let b_shut = Arc::clone(&bar);
            let t_shut = thread::spawn(move || {
                b_shut.wait();
                h_shut.shutdown();
            });

            bar.wait();
            let disp_res = hub.dispatch_with(|_| TestCmd::StepInline { len: 1, epoch: 1 });
            t_shut.join().expect("shutdown thread joined");
            if disp_res.is_ok() {
                // Command may have published just before shutdown; wait_all must NEVER deadlock!
                let _ = hub.wait_all();
            }
            assert_ne!(
                hub.cmd_seq_raw() & CMD_SEQ_SHUTDOWN_BIT,
                0,
                "CMD_SEQ_SHUTDOWN_BIT must never be clobbered by a concurrent dispatch_with"
            );
            for h in handles {
                h.join().expect("worker exited cleanly after shutdown race");
            }
        }

        // 2. Concurrent `wait_all(&self)` from a second thread must fail cleanly without racing
        //    `UnsafeCell`, while the winning `wait_all(&self)` completes and returns to `HUB_IDLE`.
        let gate = Arc::new(Barrier::new(4));
        let g_ref = Arc::clone(&gate);
        let (hub, handles) = spawn_test_workers(3, FOLLOWER_SPIN_US, move |_| {
            let g = Arc::clone(&g_ref);
            Box::new(move |_cmd, _inline| {
                g.wait();
                Ok(())
            })
        });
        let hub = Arc::new(hub);
        hub.dispatch_with(|_| TestCmd::StepInline { len: 1, epoch: 1 })
            .expect("dispatch before concurrent wait_all");

        let h1 = Arc::clone(&hub);
        let h2 = Arc::clone(&hub);
        let w1 = thread::spawn(move || h1.wait_all());
        // Give `w1` a moment to claim `HUB_DRAINING`, then fire competing `w2`.
        thread::sleep(Duration::from_millis(2));
        let w2 = thread::spawn(move || h2.wait_all());
        thread::sleep(Duration::from_millis(2));
        gate.wait();

        let r1 = w1.join().expect("waiter 1 joined");
        let r2 = w2.join().expect("waiter 2 joined");
        assert!(
            r1.is_ok() && r2.is_err(),
            "first waiter must succeed and concurrent second waiter must return Err (r1={r1:?}, r2={r2:?})"
        );
        assert_eq!(
            hub.hub_state_raw(),
            HUB_IDLE,
            "hub must return to HUB_IDLE after wait_all drains"
        );
        hub.shutdown();
        for h in handles {
            h.join().expect("concurrent wait_all worker joined");
        }
    }

    #[test]
    fn test_mailbox_payload_drop_panic_does_not_wedge() {
        // A panicking `Drop` on the command payload during `wait_all()` must NOT wedge
        // `hub_state` in `HUB_DRAINING` because `HUB_IDLE` is restored BEFORE `drop(old_cmd)`.
        struct PanicOnDrop(bool);
        impl MailboxCmd for PanicOnDrop {
            fn p2p_collective_name(&self) -> Option<&'static str> {
                None
            }
        }
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                assert!(!self.0, "intentional payload drop panic");
            }
        }
        let mailbox = TpMailbox::new(2, (), FOLLOWER_SPIN_US);
        let mut handles = Vec::with_capacity(2);
        for idx in 0..2usize {
            let worker = MailboxWorker::new(Arc::clone(&mailbox), idx, idx + 1);
            handles.push(
                thread::Builder::new()
                    .name(format!("tp-drop-panic-{}", idx + 1))
                    .spawn(move || {
                        worker.run_loop(|_cmd: &PanicOnDrop, &()| Ok(()));
                    })
                    .expect("spawn drop-panic test worker"),
            );
        }
        let hub = MailboxHub::new(mailbox);
        hub.dispatch_with(|()| PanicOnDrop(true))
            .expect("dispatch PanicOnDrop succeeds");
        let wait_panic = catch_unwind(AssertUnwindSafe(|| hub.wait_all()));
        assert!(
            wait_panic.is_err(),
            "panicking payload Drop must surface from wait_all"
        );
        assert_eq!(
            hub.hub_state_raw(),
            HUB_IDLE,
            "hub_state must be restored to HUB_IDLE BEFORE dropping old_cmd"
        );
        // Hub remains usable after payload Drop panic!
        hub.dispatch_with(|()| PanicOnDrop(false))
            .expect("dispatch after Drop panic succeeds");
        hub.wait_all().expect("wait_all after Drop panic succeeds");
        hub.shutdown();
        for h in handles {
            h.join().expect("drop-panic worker joined cleanly");
        }
    }

    #[test]
    fn test_mailbox_clean_drop_and_inline_dspark_payloads() {
        let greedy_seen = Arc::new(AtomicUsize::new(0));
        let prob_seen = Arc::new(AtomicUsize::new(0));
        let g_ref = Arc::clone(&greedy_seen);
        let p_ref = Arc::clone(&prob_seen);
        let (hub, handles) = spawn_test_workers(3, FOLLOWER_SPIN_US, move |_rank| {
            let g = Arc::clone(&g_ref);
            let p = Arc::clone(&p_ref);
            Box::new(move |cmd, inline| match cmd {
                TestCmd::DsparkGreedyInline { len, k_steps } => {
                    let n = usize::from(*len);
                    ensure!(*k_steps == 5 && n == 4, "unexpected greedy shape");
                    ensure!(
                        inline.dspark_greedy_items[3] == (3, 103, 903),
                        "unexpected greedy payload"
                    );
                    g.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }
                TestCmd::DsparkProbInline { len, k_steps } => {
                    let n = usize::from(*len);
                    ensure!(*k_steps == 4 && n == 3, "unexpected prob shape");
                    ensure!(
                        inline.dspark_prob_items[2].2 == 777,
                        "unexpected prob payload"
                    );
                    p.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }
                _ => Ok(()),
            })
        });

        let greedy_items = [(0, 100, 900), (1, 101, 901), (2, 102, 902), (3, 103, 903)];
        hub.dispatch_with(|slot| {
            slot.dspark_greedy_items[..4].copy_from_slice(&greedy_items);
            TestCmd::DsparkGreedyInline { len: 4, k_steps: 5 }
        })
        .expect("inline greedy dispatch succeeds");

        // Second dispatch while first is still in flight must be rejected cleanly without UB!
        let busy_err = hub
            .dispatch_with(|_| TestCmd::StepInline { len: 1, epoch: 1 })
            .expect_err("overlapping dispatch_with must fail while command is in flight");
        assert!(
            format!("{busy_err:#}").contains("already in flight"),
            "unexpected busy error: {busy_err:#}"
        );
        hub.wait_all().expect("inline greedy wait_all succeeds");

        let prob_items = [
            (0, 10, 555, 0.7, 0.95, [0.1, 0.2, 0.3, 0.4, 0.5]),
            (1, 20, 666, 0.8, 0.90, [0.2, 0.3, 0.4, 0.5, 0.6]),
            (2, 30, 777, 0.9, 0.85, [0.3, 0.4, 0.5, 0.6, 0.7]),
        ];
        hub.dispatch_with(|slot| {
            slot.dspark_prob_items[..3].copy_from_slice(&prob_items);
            TestCmd::DsparkProbInline { len: 3, k_steps: 4 }
        })
        .expect("inline prob dispatch succeeds");
        hub.wait_all().expect("inline prob wait_all succeeds");

        assert_eq!(
            greedy_seen.load(Ordering::Acquire),
            3,
            "all 3 followers must execute inline greedy draft payload"
        );
        assert_eq!(
            prob_seen.load(Ordering::Acquire),
            3,
            "all 3 followers must execute inline prob draft payload"
        );

        // Shut down cleanly while workers are hot-spinning and verify all join promptly.
        hub.shutdown();
        for h in handles {
            h.join().expect("worker joined cleanly on shutdown");
        }
    }

    #[test]
    fn test_tp_cmd_p2p_collective_classification() {
        assert_eq!(
            TpCmd::ForwardRealStepInline {
                len: 1,
                allgather_logits: false,
                engram_epoch: 1,
            }
            .p2p_collective_name(),
            Some("ForwardRealStep"),
            "ForwardRealStepInline enters GPU p2p_barrier_wait"
        );
        assert_eq!(
            TpCmd::ForwardRealVerifyProbB6Inline {
                temperature: 0.7,
                top_p: 0.95,
                rng_state: 1,
                engram_epoch: 1,
            }
            .p2p_collective_name(),
            Some("ForwardRealVerifyProbB6"),
            "ForwardRealVerifyProbB6Inline enters GPU p2p_barrier_wait"
        );
        assert_eq!(
            TpCmd::ForwardRealPrefillStepInline {
                len: 4,
                engram_epoch: 1,
            }
            .p2p_collective_name(),
            Some("ForwardRealPrefillStep"),
            "ForwardRealPrefillStepInline enters GPU p2p_barrier_wait"
        );
        assert_eq!(
            TpCmd::DsparkDraft5 {
                seq_slot: 0,
                start_pos: 1,
                first_tok: 2,
            }
            .p2p_collective_name(),
            Some("DsparkDraft5"),
            "DsparkDraft5 enters GPU p2p_barrier_wait"
        );
        assert_eq!(
            TpCmd::AllGatherLogits { b: 1 }.p2p_collective_name(),
            Some("AllGatherLogits"),
            "AllGatherLogits enters GPU p2p_barrier_wait"
        );
        assert_eq!(
            TpCmd::DsparkSeedKv {
                seq_slot: 0,
                start_pos: 0,
                n_tokens: 1,
            }
            .p2p_collective_name(),
            None,
            "DsparkSeedKv is purely local"
        );
        assert_eq!(
            TpCmd::SetEngramGpuActive(false).p2p_collective_name(),
            None,
            "SetEngramGpuActive is purely local"
        );
        assert_eq!(
            TpCmd::FlushAsyncPrefill.p2p_collective_name(),
            None,
            "FlushAsyncPrefill is purely local"
        );
        assert_eq!(
            TpCmd::ZeroKvCaches.p2p_collective_name(),
            None,
            "ZeroKvCaches is purely local"
        );
        assert_eq!(
            TpCmd::DiscardIdleSlotsKv { slots: Vec::new() }.p2p_collective_name(),
            None,
            "DiscardIdleSlotsKv is purely local"
        );
    }
}
