import { execFile as execFileCb, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  closeSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  statSync,
  writeSync,
} from 'node:fs'
import { basename, join } from 'node:path'
import { promisify } from 'node:util'
import { cleanupRunnerResults, writeFileAtomicNoClobber } from './git-pin.ts'
import {
  BENCH_QUEUE_JOB_ID_ENV,
  captureProcIdentity,
  findJobTaggedPids,
  terminateJobProcesses,
} from './proc-guard.ts'
import type { TerminateResult } from './proc-guard.ts'
import {
  CUDA_DEVICE_MODALITY,
  CUDA_HOME,
  GB300_LOCK_PATH,
  GB300_UUID,
} from './types.shared.ts'
import type {
  BenchJob,
  BenchJobResult,
  GpuComputeApp,
  GpuPreflightSnapshot,
  LastBuiltInfo,
  ProcIdentity,
  SidecarProvenance,
} from './types.shared.ts'

export { writeFileAtomicNoClobber }

const execFile = promisify(execFileCb)

const FLOCK_BIN = '/usr/bin/flock'
const MAX_LOG_BYTES = 8 * 1024 * 1024
const PREFLIGHT_TIMEOUT_MS = 10_000
const ESCALATION_GRACE_RESERVE_MS = 3_000
const POST_TERMINATE_SETTLE_MS = 1_500

export function sha256Buffer(data: Buffer): string {
  return createHash('sha256').update(data).digest('hex')
}

export function sha256FileIfExists(filePath: string): string | null {
  if (!existsSync(filePath)) return null
  return sha256Buffer(readFileSync(filePath))
}

export function checkMatchingBuild(
  lastBuilt: LastBuiltInfo | null,
  commit: string,
  runnerDir: string,
): { ok: true; binarySha256: string } | { ok: false; reason: 'missing_matching_build'; error: string } {
  if (!lastBuilt) {
    return {
      ok: false,
      reason: 'missing_matching_build',
      error: `No recorded build in runner worktree for commit ${commit}; run a matching phase 'build' or 'combined' job first`,
    }
  }
  if (lastBuilt.commit !== commit) {
    return {
      ok: false,
      reason: 'missing_matching_build',
      error: `Runner binary was built for commit ${lastBuilt.commit}, not ${commit}; refusing to eval stale binary`,
    }
  }
  const binaryPath = join(runnerDir, 'target', 'release', 'ds-bench')
  const currentSha = sha256FileIfExists(binaryPath)
  if (!currentSha || currentSha !== lastBuilt.binarySha256) {
    return {
      ok: false,
      reason: 'missing_matching_build',
      error: `Runner binary digest mismatch at ${binaryPath} (expected ${lastBuilt.binarySha256}, found ${currentSha ?? 'missing'}); refusing to eval stale binary`,
    }
  }
  return { ok: true, binarySha256: currentSha }
}

export function parseNvidiaSmiMemoryCsv(stdout: string): {
  freeMib: number
  usedMib: number
  totalMib: number
} {
  const line = stdout
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0)
  if (!line) throw new Error('Empty nvidia-smi memory output')
  const parts = line.split(',').map((p) => p.trim())
  if (parts.length < 3) {
    throw new Error(`Unexpected nvidia-smi memory CSV: ${line}`)
  }
  const freeMib = Number(parts[0])
  const usedMib = Number(parts[1])
  const totalMib = Number(parts[2])
  if (!Number.isFinite(freeMib) || !Number.isFinite(usedMib) || !Number.isFinite(totalMib)) {
    throw new Error(`Non-numeric nvidia-smi memory CSV: ${line}`)
  }
  return { freeMib, usedMib, totalMib }
}

export function parseNvidiaSmiAppsCsv(stdout: string): GpuComputeApp[] {
  const apps: GpuComputeApp[] = []
  for (const rawLine of stdout.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line) continue
    if (line.toLowerCase().includes('no running processes found')) continue
    const parts = line.split(',').map((p) => p.trim())
    if (parts.length < 3) continue
    const pid = Number(parts[0])
    const processName = parts[1] ?? ''
    const usedMatch = (parts[2] ?? '').match(/\d+/)
    const usedMib = usedMatch ? Number(usedMatch[0]) : 0
    if (Number.isInteger(pid) && pid > 0) {
      apps.push({ pid, processName, usedMib })
    }
  }
  return apps
}

export async function runPassiveGpuPreflight(): Promise<GpuPreflightSnapshot> {
  const [memOut, appsOut, vllmState] = await Promise.all([
    execFile(
      'nvidia-smi',
      [
        `--id=${GB300_UUID}`,
        '--query-gpu=memory.free,memory.used,memory.total',
        '--format=csv,noheader,nounits',
      ],
      { timeout: PREFLIGHT_TIMEOUT_MS, maxBuffer: 256 * 1024 },
    ).then((r) => r.stdout),
    execFile(
      'nvidia-smi',
      [
        `--id=${GB300_UUID}`,
        '--query-compute-apps=pid,process_name,used_memory',
        '--format=csv,noheader',
      ],
      { timeout: PREFLIGHT_TIMEOUT_MS, maxBuffer: 256 * 1024 },
    ).then((r) => r.stdout),
    execFile('systemctl', ['is-active', 'vllm-current.service'], {
      timeout: PREFLIGHT_TIMEOUT_MS,
      maxBuffer: 64 * 1024,
    })
      .then((r) => r.stdout.trim() || 'active')
      .catch((err: unknown) => {
        const stdout = (err as { stdout?: string }).stdout
        return typeof stdout === 'string' && stdout.trim() ? stdout.trim() : 'inactive'
      }),
  ])

  const mem = parseNvidiaSmiMemoryCsv(memOut)
  const computeApps = parseNvidiaSmiAppsCsv(appsOut)
  return {
    checkedAt: Date.now(),
    freeMib: mem.freeMib,
    usedMib: mem.usedMib,
    totalMib: mem.totalMib,
    computeApps,
    vllmServiceState: vllmState,
  }
}

export function evaluatePreflight(
  snapshot: GpuPreflightSnapshot,
  hbmBoundGib: number,
): { ok: boolean; reason: string | null } {
  if (snapshot.computeApps.length > 0) {
    const desc = snapshot.computeApps
      .map((a) => `${a.processName}(pid=${a.pid},${a.usedMib}MiB)`)
      .join(', ')
    return {
      ok: false,
      reason: `GB300 occupied by compute app(s): ${desc} (vllm-current.service=${snapshot.vllmServiceState}); refusing to stop external processes`,
    }
  }
  const requiredMib = Math.ceil(hbmBoundGib * 1024)
  if (snapshot.freeMib < requiredMib) {
    return {
      ok: false,
      reason: `Insufficient GB300 free HBM: ${snapshot.freeMib} MiB free < ${requiredMib} MiB required (vllm-current.service=${snapshot.vllmServiceState})`,
    }
  }
  return { ok: true, reason: null }
}

export async function probeAdvisoryLock(lockPath: string = GB300_LOCK_PATH): Promise<boolean> {
  try {
    await execFile(FLOCK_BIN, ['-n', lockPath, 'true'], { timeout: 5_000 })
    return true
  } catch {
    return false
  }
}

function findLatestCycleReceipt(runnerResultsDir: string): string | null {
  if (!existsSync(runnerResultsDir)) return null
  const candidates = readdirSync(runnerResultsDir)
    .filter((name) => name.startsWith('cycle-') && name.endsWith('.json'))
    .map((name) => {
      const fullPath = join(runnerResultsDir, name)
      const st = statSync(fullPath)
      return { name, fullPath, mtimeMs: st.mtimeMs }
    })
    .sort((a, b) => b.mtimeMs - a.mtimeMs || b.name.localeCompare(a.name))
  return candidates[0]?.fullPath ?? null
}

export type PublishedArtifacts = {
  authoritativeOutcome: 'complete' | 'failed'
  receiptFile: string | null
  receiptSha256: string | null
  logFile: string
  logSha256: string
  sidecarFile: string
  binarySha256: string | null
  alreadyPublished: boolean
}

/**
 * Publish raw `cycle-*.json` receipt, job stdout/stderr log, and provenance sidecar
 * into canonical `<projectRoot>/results/` BEFORE any runner worktree cleanup.
 * Strictly byte-for-byte, idempotent, no-clobber, and never touches `results/latest.md`.
 */
export function publishJobArtifacts(params: {
  job: BenchJob
  runnerDir: string
  canonicalResultsDir: string
  logBuffer: Buffer
  exitCode: number | null
  exitSignal?: string | null
  timedOut: boolean
  abortRequested?: boolean
  durationMs: number
  binaryPath?: string
  now?: number
}): PublishedArtifacts {
  const {
    job,
    runnerDir,
    canonicalResultsDir,
    logBuffer,
    exitCode,
    exitSignal = null,
    timedOut,
    abortRequested = false,
    durationMs,
    binaryPath,
    now = Date.now(),
  } = params

  mkdirSync(canonicalResultsDir, { recursive: true })

  const sidecarName = `bench-queue-${job.id}.json`
  const sidecarPath = join(canonicalResultsDir, sidecarName)

  // Idempotent no-clobber: if this job's sidecar already exists in canonical results,
  // verify provenance matches this exact job & commit before returning its metadata.
  if (existsSync(sidecarPath)) {
    const existing = JSON.parse(readFileSync(sidecarPath, 'utf8')) as SidecarProvenance
    if (existing.jobId !== job.id || existing.commit !== job.commit) {
      throw new Error(
        `Existing sidecar ${sidecarName} provenance mismatch: expected jobId=${job.id} commit=${job.commit}, found jobId=${String(existing.jobId)} commit=${String(existing.commit)}`,
      )
    }
    return {
      authoritativeOutcome: existing.authoritativeOutcome,
      receiptFile: existing.receiptFile ?? null,
      receiptSha256: existing.receiptSha256 ?? null,
      logFile: existing.logFile ?? `bench-queue-${job.id}.log`,
      logSha256: existing.logSha256 ?? sha256Buffer(logBuffer),
      sidecarFile: sidecarName,
      binarySha256: existing.binarySha256 ?? null,
      alreadyPublished: true,
    }
  }

  // 1. Copy raw cycle-*.json receipt byte-for-byte unchanged, with collision-safe no-clobber naming.
  let receiptFile: string | null = null
  let receiptSha256: string | null = null
  const runnerResultsDir = join(runnerDir, 'results')
  const srcReceipt = findLatestCycleReceipt(runnerResultsDir)

  if (srcReceipt) {
    const rawBytes = readFileSync(srcReceipt)
    receiptSha256 = sha256Buffer(rawBytes)
    const originalName = basename(srcReceipt)
    const primaryTarget = join(canonicalResultsDir, originalName)
    const primaryWrite = writeFileAtomicNoClobber(primaryTarget, rawBytes)

    if (primaryWrite.written) {
      receiptFile = originalName
    } else {
      // Target filename already exists. Check if identical bytes; if different, use collision-safe suffix.
      const existingBytes = readFileSync(primaryTarget)
      if (existingBytes.equals(rawBytes)) {
        receiptFile = originalName
      } else {
        const stem = originalName.slice(0, -'.json'.length)
        const suffixedName = `${stem}-${job.id}.json`
        const suffixedTarget = join(canonicalResultsDir, suffixedName)
        writeFileAtomicNoClobber(suffixedTarget, rawBytes)
        receiptFile = suffixedName
      }
    }
  }

  // 2. Publish job stdout/stderr log (atomic no-clobber).
  const logFile = `bench-queue-${job.id}.log`
  const logPath = join(canonicalResultsDir, logFile)
  const logSha256 = sha256Buffer(logBuffer)
  writeFileAtomicNoClobber(logPath, logBuffer)

  // 3. Compute binary sha256 if built binary exists.
  const effectiveBinaryPath = binaryPath ?? join(runnerDir, 'target', 'release', 'ds-bench')
  const binarySha256 = sha256FileIfExists(effectiveBinaryPath)

  // 4. Write provenance sidecar (atomic no-clobber).
  // Authoritative outcome is computed ONCE here and reused for both sidecar and BenchJobResult:
  // requires no timeout, no cancellation/abort, exitCode === 0, no signal, AND a published cycle receipt.
  const authoritativeOutcome: 'complete' | 'failed' =
    !timedOut && !abortRequested && exitCode === 0 && exitSignal === null && receiptFile !== null
      ? 'complete'
      : 'failed'
  const sidecar: SidecarProvenance = {
    jobId: job.id,
    authoritativeOutcome,
    kind: job.kind,
    phase: job.phase,
    commit: job.commit,
    baseCommit: job.baseCommit,
    binarySha256,
    workload: job.workload,
    concurrencies: [...job.concurrencies],
    cacheState: job.cacheState,
    contextFloorTokens: job.contextFloorTokens,
    unmeasured: [...job.unmeasured],
    exitCode,
    exitSignal,
    timedOut,
    durationMs,
    receiptFile,
    receiptSha256,
    logFile,
    logSha256,
    publishedAt: now,
  }
  const sidecarBuf = Buffer.from(JSON.stringify(sidecar, null, 2) + '\n', 'utf8')
  writeFileAtomicNoClobber(sidecarPath, sidecarBuf)

  return {
    authoritativeOutcome,
    receiptFile,
    receiptSha256,
    logFile,
    logSha256,
    sidecarFile: sidecarName,
    binarySha256,
    alreadyPublished: false,
  }
}

export async function executeJobInRunner(params: {
  job: BenchJob
  runnerDir: string
  canonicalResultsDir: string
  lockPath?: string
  onProcStarted: (proc: ProcIdentity) => Promise<void>
  signal?: AbortSignal
  postTerminateSettleMs?: number
}): Promise<BenchJobResult> {
  const {
    job,
    runnerDir,
    canonicalResultsDir,
    lockPath = GB300_LOCK_PATH,
    onProcStarted,
    signal,
    postTerminateSettleMs = POST_TERMINATE_SETTLE_MS,
  } = params

  // Never launch a child if cancellation was already requested.
  if (signal?.aborted) {
    return {
      authoritativeOutcome: 'failed',
      exitCode: null,
      exitSignal: null,
      timedOut: false,
      durationMs: 0,
      receiptFile: null,
      receiptSha256: null,
      logFile: null,
      logSha256: null,
      sidecarFile: null,
      binarySha256: null,
      reason: 'cancelled',
    }
  }

  // Clear stale runner results before running this job so only fresh receipts are picked up.
  cleanupRunnerResults(runnerDir)

  // Open a durable log file in runnerDir/results/ so stdout/stderr survives host crashes.
  const runnerResultsDir = join(runnerDir, 'results')
  mkdirSync(runnerResultsDir, { recursive: true })
  const runnerLogPath = join(runnerResultsDir, `bench-queue-${job.id}.log`)
  let runnerLogFd: number | null = openSync(runnerLogPath, 'w', 0o644)

  const writeToDurableLog = (buf: Buffer) => {
    if (runnerLogFd === null) return
    try {
      let offset = 0
      while (offset < buf.length) {
        offset += writeSync(runnerLogFd, buf, offset, buf.length - offset)
      }
    } catch {
      // Best-effort durable log write; in-memory buffer still captures output.
    }
  }

  const closeDurableLog = () => {
    if (runnerLogFd === null) return
    try {
      fsyncSync(runnerLogFd)
    } catch {
      // ignore
    }
    try {
      closeSync(runnerLogFd)
    } catch {
      // ignore
    }
    runnerLogFd = null
  }

  const useFlock = job.phase !== 'build'
  const spawnBin = useFlock ? FLOCK_BIN : job.command[0]!
  const spawnArgs = useFlock ? ['-n', lockPath, ...job.command] : job.command.slice(1)

  const startedAt = Date.now()
  const chunks: Buffer[] = []
  let capturedBytes = 0
  let logTruncated = false

  const appendChunk = (chunk: Buffer) => {
    if (capturedBytes >= MAX_LOG_BYTES) {
      logTruncated = true
      return
    }
    const remaining = MAX_LOG_BYTES - capturedBytes
    const slice = chunk.length <= remaining ? chunk : chunk.subarray(0, remaining)
    chunks.push(slice)
    capturedBytes += slice.length
    writeToDurableLog(slice)
    if (chunk.length > remaining) {
      logTruncated = true
    }
  }

  let timedOut = false
  let abortRequested = false
  let capturedIdentity: ProcIdentity | null = null
  let terminationPromise: Promise<TerminateResult> | null = null

  // Reserve escalation grace inside expectedSeconds * 1000 so termination finishes within the <=300s budget.
  const escalationReserveMs = job.expectedSeconds > 4 ? ESCALATION_GRACE_RESERVE_MS : 0
  const termGraceMs = escalationReserveMs > 0 ? 2000 : 0

  let resolveTerminationStarted: ((p: Promise<TerminateResult>) => void) | null = null
  const terminationStartedPromise = new Promise<Promise<TerminateResult>>((resolve) => {
    resolveTerminationStarted = resolve
  })

  const triggerTermination = (): Promise<TerminateResult> => {
    if (!terminationPromise) {
      // NEVER call process.kill(-child.pid, ...) without verified ownership;
      // always terminate via verified identity + BENCH_QUEUE_JOB_ID /proc env scan.
      terminationPromise = terminateJobProcesses(capturedIdentity, job.id, {
        graceMs: termGraceMs,
      })
      resolveTerminationStarted?.(terminationPromise)
    }
    return terminationPromise
  }

  const child = spawn(spawnBin, spawnArgs, {
    cwd: runnerDir,
    detached: true,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      CUDA_VISIBLE_DEVICES: GB300_UUID,
      CUDA_DEVICE_MODALITY: CUDA_DEVICE_MODALITY,
      CUDA_HOME: CUDA_HOME,
      MAX_CYCLE_SECONDS: String(job.expectedSeconds),
      [BENCH_QUEUE_JOB_ID_ENV]: job.id,
    },
  })

  // Attach stdout/stderr and error/exit/close listeners synchronously IMMEDIATELY after spawn(),
  // BEFORE awaiting onProcStarted, so a fast-exiting child can never wedge the queue.
  child.stdout?.on('data', (d: Buffer) => appendChunk(d))
  child.stderr?.on('data', (d: Buffer) => appendChunk(d))

  let observedExitCode: number | null = null
  let observedExitSignal: string | null = null
  child.once('exit', (code, sig) => {
    observedExitCode = code
    observedExitSignal = sig
  })

  let closeSettled = false
  const closePromise = new Promise<{
    exitCode: number | null
    exitSignal: string | null
  }>((resolve) => {
    child.once('error', (err) => {
      closeSettled = true
      appendChunk(Buffer.from(`\n[bench-queue] spawn error: ${err.message}\n`, 'utf8'))
      resolve({ exitCode: null, exitSignal: null })
    })
    child.once('close', (code, sig) => {
      closeSettled = true
      resolve({ exitCode: code, exitSignal: sig })
    })
  })

  // Enforce actual <=300s deadline by firing SIGTERM with escalation reserve inside expectedSeconds * 1000.
  const outerTimeoutMs = Math.max(0, job.expectedSeconds * 1000 - escalationReserveMs)
  const timeoutHandle = setTimeout(() => {
    timedOut = true
    void triggerTermination()
  }, outerTimeoutMs)

  const onAbort = () => {
    abortRequested = true
    void triggerTermination()
  }
  signal?.addEventListener('abort', onAbort, { once: true })
  if (signal?.aborted) {
    onAbort()
  }

  if (child.pid !== undefined) {
    try {
      capturedIdentity = captureProcIdentity(child.pid, child.pid)
      await onProcStarted(capturedIdentity)
    } catch {
      // Child may have exited immediately (e.g. flock -n contention or fast exit); handled on exit.
    }
  }

  // Race closePromise against bounded post-termination settle so a surviving grandchild
  // holding stdout/stderr pipes open after termination can never wedge the drain loop or reload.
  let settleTimer: ReturnType<typeof setTimeout> | null = null
  const postTermSettlePromise = terminationStartedPromise.then(async (termP) => {
    const termRes = await termP
    if (closeSettled) {
      return { kind: 'term_after_close' as const, termRes }
    }
    await new Promise<void>((resolve) => {
      settleTimer = setTimeout(resolve, postTerminateSettleMs)
    })
    return { kind: 'settle_timeout' as const, termRes }
  })

  const raceResult = await Promise.race([
    closePromise.then((res) => ({ kind: 'closed' as const, ...res })),
    postTermSettlePromise,
  ])
  if (settleTimer) clearTimeout(settleTimer)

  clearTimeout(timeoutHandle)
  signal?.removeEventListener('abort', onAbort)

  let exitCode: number | null
  let exitSignal: string | null
  let cleanupUncertain = false
  let cleanupUncertainReason: string | undefined

  if (raceResult.kind === 'settle_timeout') {
    child.stdout?.destroy()
    child.stderr?.destroy()
    exitCode = observedExitCode
    exitSignal = observedExitSignal
    cleanupUncertain = true
    cleanupUncertainReason = raceResult.termRes.uncertain
      ? `child stdio pipes remained open after termination (${raceResult.termRes.reason})`
      : 'child stdio pipes remained open after termination'
  } else {
    const closedRes = raceResult.kind === 'closed' ? raceResult : await closePromise
    exitCode = closedRes.exitCode
    exitSignal = closedRes.exitSignal

    const activeTermination = terminationPromise as Promise<TerminateResult> | null
    if (activeTermination) {
      const termRes = await activeTermination
      if (termRes.uncertain) {
        cleanupUncertain = true
        cleanupUncertainReason = termRes.reason
      } else if (!capturedIdentity) {
        cleanupUncertain = true
        cleanupUncertainReason = `process identity was not captured before termination (${termRes.reason})`
      }
    } else {
      // Even after normal exit, verify no tagged descendant processes leaked behind.
      const postScan = findJobTaggedPids(job.id, {
        minStartTicks: capturedIdentity?.startTicks,
      })
      if (!postScan.scanComplete || postScan.uncertain) {
        cleanupUncertain = true
        cleanupUncertainReason = postScan.reason
      } else if (postScan.matched.length > 0) {
        const cleanupRes = await terminateJobProcesses(capturedIdentity, job.id)
        if (cleanupRes.uncertain) {
          cleanupUncertain = true
          cleanupUncertainReason = cleanupRes.reason
        }
      }
    }
  }

  if (logTruncated) {
    const notice = Buffer.from('\n[bench-queue] log output truncated at 8 MiB\n', 'utf8')
    chunks.push(notice)
    writeToDurableLog(notice)
  }
  closeDurableLog()

  const logBuffer = Buffer.concat(chunks)
  const durationMs = Math.max(0, Date.now() - startedAt)

  // Publish raw receipt + log + provenance sidecar BEFORE cleaning runner results.
  let published: PublishedArtifacts
  try {
    published = publishJobArtifacts({
      job,
      runnerDir,
      canonicalResultsDir,
      logBuffer,
      exitCode,
      exitSignal,
      timedOut,
      abortRequested,
      durationMs,
    })
  } catch (err) {
    // Do NOT call cleanupRunnerResults on publication failure so receipts/logs remain intact for inspection.
    const detail = err instanceof Error ? err.message : String(err)
    return {
      authoritativeOutcome: 'failed',
      exitCode,
      exitSignal,
      timedOut,
      durationMs,
      receiptFile: null,
      receiptSha256: null,
      logFile: null,
      logSha256: null,
      sidecarFile: null,
      binarySha256: null,
      reason: 'publication_error',
      error: detail,
      ...(cleanupUncertain ? { cleanupUncertain, cleanupUncertainReason } : {}),
    }
  }

  // Safe to clean runner worktree results only AFTER canonical publication succeeded and cleanup is certain.
  if (!cleanupUncertain) {
    cleanupRunnerResults(runnerDir)
  }

  const authoritativeOutcome = published.authoritativeOutcome
  const missingReceipt =
    !timedOut && !abortRequested && exitCode === 0 && exitSignal === null && published.receiptFile === null

  return {
    authoritativeOutcome,
    exitCode,
    exitSignal,
    timedOut,
    durationMs,
    receiptFile: published.receiptFile,
    receiptSha256: published.receiptSha256,
    logFile: published.logFile,
    logSha256: published.logSha256,
    sidecarFile: published.sidecarFile,
    binarySha256: published.binarySha256,
    reason: abortRequested
      ? 'cancelled'
      : timedOut
        ? 'timed_out'
        : missingReceipt
          ? 'missing_receipt'
          : authoritativeOutcome === 'complete'
            ? 'ok'
            : exitSignal !== null
              ? `signal_${exitSignal}`
              : `exit_code_${String(exitCode)}`,
    ...(cleanupUncertain ? { cleanupUncertain, cleanupUncertainReason } : {}),
  }
}
