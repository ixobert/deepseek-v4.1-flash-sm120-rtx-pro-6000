# bench-queue

Serialized, single-GB300 benchmark, correctness, and profiling queue inside the
Ultimate host (code-only executor pattern, zero LLM tokens per job). Multiple
coordinators can develop and build in parallel in their own worktrees while one
serial runner executes bounded `<=300s` cycles from committed source in a
dedicated detached worktree (`<host.home>/bench-runner`).

## Hardware & Safety Contract

- **Fixed GB300 target:** `GPU-266a22fe-380a-3200-afa4-40faf996ff4a`,
  `CUDA_DEVICE_MODALITY=ATS`, `CUDA_HOME=/usr/local/cuda`. No hardware
  selectors or user tuning knobs.
- **Hard 300-second cycle cap:** Every job runs through
  `./scripts/run_test_cycle.sh` with `expectedSeconds` in `1..=300`.
- **Startup paused:** Initial durable state is `paused: true` so the queue
  never auto-drains on startup until explicitly resumed via `bench_queue`
  `resume`.
- **Advisory lock:** Non-build GPU jobs coordinate via `/usr/bin/flock -n` on
  `/tmp/gb300-266a22fe-380a-3200-afa4-40faf996ff4a.lock` (shared across
  projects, previews, and homes). **`flock` is advisory** and only coordinates
  participating executors; it cannot prevent an external process from touching
  the GPU.
- **Passive GPU preflight:** Before launching any non-build job, the runner
  queries `nvidia-smi` (memory and compute apps) and `systemctl is-active
  vllm-current.service`. If free HBM is below `hbmBoundGib` or any compute app
  occupies the GB300, the queue pauses with `blockedReason` and leaves the job
  queued. It **never** kills, stops, or restarts external services.
- **Trust model:** Arbitrary shell strings are rejected and only allowlisted
  `./scripts/run_test_cycle.sh` templates are executed. However, repository
  commits contain native Rust/CUDA source, `build.rs`, and scripts, so this
  queue executes **trusted project code only** and is **not** an untrusted-code
  security sandbox.

## Scheduling, Limits & Validation

- **Priority order:** `correctness` (0) > `kernel` (1) > `fullmodel` (2) >
  `profile` (3), FIFO within each priority class.
- **Phases:** `combined` (default, rejected for `profile`), `build` (CPU
  workspace release build in the runner worktree), `eval` (runs pre-built
  `./target/release/ds-bench` directly through `./scripts/run_test_cycle.sh
  --command`, verifying `lastBuilt.commit` and binary SHA-256 match before
  running).
- **HBM admission floor:** `hbmBoundGib` defaults to the built-in minimum for
  `(kind, phase, workload)` (e.g. `220 GiB` for `fullmodel`, `2 GiB` for probe
  eval, `0 GiB` for `build`) and cannot be lowered below that floor. Note that
  the `220 GiB` minimum is a safety floor, **not** the actual 336-expert launch
  budget (~250,580 MiB process); submitters must declare actual headroom needed.
- **Backlog caps:** Maximum 12 queued jobs total, maximum 2 queued jobs per
  submitting conversation.
- **Context floor:** Optional `contextFloorTokens` (default `null` = requested
  native context scope, **not** validated runtime capability). If specified,
  must be an integer `>= 500_000`.
- **Concurrencies:** Subset of `[1, 4, 6, 8]` (deduped, sorted).
- **Atomic commit pinning & cycle protocol check:** `commit` (and optional
  `baseCommit`) must be verified 40-hex commit SHAs, and `commit`'s
  `scripts/run_test_cycle.sh` must support `emit_fallback_receipt` and
  `EXTRA_BENCH_ARGS`. Jobs enter `submitting` while create-only CAS ref
  `refs/bench-queue/bq-<seq>-<hex>` is created and verified, then transition to
  `queued`, and compare-and-delete unpin when terminal.

## Crash Recovery & Artifact Publication

- **PID ownership & full tree termination:** Each spawned job carries
  `BENCH_QUEUE_JOB_ID=<jobId>` and records `{ bootId, pid, pgid, startTicks }`
  from `/proc/sys/kernel/random/boot_id` and `/proc/<pid>/stat`. Outer
  termination starts at `expectedSeconds * 1000` (never exceeding 300s) and
  scans `/proc/<pid>/environ` for all same-UID tagged processes plus verified
  `-pgid`. On host restart (`onOpen`), stuck `submitting` jobs are marked
  `failed` (`incomplete_submission`), any `running` job is terminated via
  `BENCH_QUEUE_JOB_ID` + verified identity, marked `failed`
  (`interrupted_by_restart`, never silently retried), and pauses the queue if
  cleanup is uncertain or `proc === null`.
- **Durable streaming logs, quarantine & canonical publication:** Child
  stdout/stderr streams directly to `runnerDir/results/bench-queue-<jobId>.log`.
  Uncollected `cycle-*.json` and `bench-queue-*.log` files are quarantined
  (no-clobber) into `<projectRoot>/results/quarantine-*` before `git clean` or
  during `onOpen` recovery. Outcomes require a published raw `cycle-*.json`
  receipt (`missing_receipt` otherwise) and are recorded durably in
  `BenchQueueDoc` with `host.notice(...)` (zero LLM turns). Before resetting or
  cleaning up the runner worktree, the runner publishes to
  `<projectRoot>/results/`:
  1. Raw `cycle-*.json` copied **byte-for-byte unchanged** (atomic no-clobber;
     uses a collision-safe `-<jobId>.json` suffix if a different file already
     exists at the target name).
  2. Job stdout/stderr log at `results/bench-queue-<jobId>.log` (atomic
     no-clobber).
  3. Provenance sidecar at `results/bench-queue-<jobId>.json` including
     `receiptSha256`, `logSha256`, `binarySha256`, `commit`, `baseCommit`,
     `workload`, `concurrencies`, `cacheState`, `contextFloorTokens`, and
     `unmeasured` (atomic no-clobber).
- Publication is idempotent and **never overwrites `<projectRoot>/results/latest.md`**.

## Tool & Actions

- **Tool `bench_queue`:** `action` in `'submit' | 'status' | 'list' | 'cancel' | 'pause' | 'resume'`.
- **Read-only actions:** `status` (in `pollActions`, returns `QueueStatusSummary`)
  and `list` (returns recorded jobs).
