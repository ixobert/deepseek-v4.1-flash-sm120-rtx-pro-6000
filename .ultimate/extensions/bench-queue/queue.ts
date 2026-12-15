import { randomBytes } from 'node:crypto'
import {
  ALLOWED_CONCURRENCIES,
  CACHE_STATES,
  DEFAULT_MAX_OUTPUT_TOKENS,
  INITIAL_PAUSE_REASON,
  JOB_KINDS,
  JOB_PHASES,
  JOB_PRIORITY,
  JOB_WORKLOADS,
  MAX_CYCLE_SECONDS,
  MAX_HISTORY_JOBS,
  MAX_LABEL_CHARS,
  MAX_OUTPUT_TOKENS_LIMIT,
  MAX_QUEUED_PER_SUBMITTER,
  MAX_QUEUED_TOTAL,
  MIN_CONTEXT_FLOOR_TOKENS,
  MIN_CYCLE_SECONDS,
} from './types.shared.ts'
import type {
  BenchJob,
  BenchJobSubmitInput,
  BenchQueueState,
  CacheState,
  JobKind,
  JobPhase,
  JobWorkload,
  QueueStatusSummary,
} from './types.shared.ts'

const HEX_SHA_40 = /^[0-9a-f]{40}$/i
const ALLOWED_CONCURRENCY_SET = new Set<number>(ALLOWED_CONCURRENCIES)
const NCU_BIN = '/usr/local/cuda-13.2/bin/ncu'

export const ALLOWED_WORKLOADS_BY_KIND: Record<JobKind, readonly JobWorkload[]> = {
  correctness: ['gpu_only', 'coherence_only', 'fullmodel_correctness'],
  kernel: ['gpu_only'],
  fullmodel: ['fullmodel_sweep'],
  profile: ['ncu_probe'],
}

export function clonePlain<T>(value: T): T {
  if (value === undefined) return value
  return JSON.parse(JSON.stringify(value)) as T
}

export function createInitialQueueState(): BenchQueueState {
  return {
    nextSeq: 1,
    paused: true,
    pauseReason: INITIAL_PAUSE_REASON,
    blockedReason: null,
    jobs: [],
    lastPreflight: null,
    lastBuilt: null,
  }
}

export function isHexSha40(value: unknown): value is string {
  return typeof value === 'string' && HEX_SHA_40.test(value)
}

export function normalizeHexSha40(value: unknown, fieldName: string): string {
  if (!isHexSha40(value)) {
    throw new Error(`${fieldName} must be a 40-character hexadecimal git commit SHA`)
  }
  return value.toLowerCase()
}

export function defaultWorkloadForKind(kind: JobKind): JobWorkload {
  switch (kind) {
    case 'correctness':
      return 'gpu_only'
    case 'kernel':
      return 'gpu_only'
    case 'fullmodel':
      return 'fullmodel_sweep'
    case 'profile':
      return 'ncu_probe'
  }
}

export function defaultHbmBoundGib(
  kind: JobKind,
  phase: JobPhase,
  workload: JobWorkload,
): number {
  if (phase === 'build') return 0
  if (
    kind === 'fullmodel' ||
    (kind === 'correctness' &&
      (workload === 'fullmodel_correctness' || workload === 'coherence_only'))
  ) {
    return 220
  }
  return 2
}

export function normalizeConcurrencies(
  kind: JobKind,
  workload: JobWorkload,
  raw: unknown,
): number[] {
  if (raw === undefined || raw === null) {
    if (kind === 'fullmodel') return [...ALLOWED_CONCURRENCIES]
    if (kind === 'correctness' && workload === 'fullmodel_correctness') return [1]
    return []
  }
  if (!Array.isArray(raw)) {
    throw new Error('concurrencies must be an array of integers in [1, 4, 6, 8]')
  }
  const unique = new Set<number>()
  for (const item of raw) {
    if (typeof item !== 'number' || !Number.isInteger(item) || !ALLOWED_CONCURRENCY_SET.has(item)) {
      throw new Error(
        `Invalid concurrency ${String(item)}: must be a subset of [${ALLOWED_CONCURRENCIES.join(', ')}]`,
      )
    }
    unique.add(item)
  }
  const sorted = [...unique].sort((a, b) => a - b)
  if (
    (kind === 'fullmodel' || (kind === 'correctness' && workload === 'fullmodel_correctness')) &&
    sorted.length === 0
  ) {
    throw new Error(`${kind}/${workload} requires at least one concurrency in [1, 4, 6, 8]`)
  }
  return sorted
}

export function buildAllowlistedCommand(params: {
  kind: JobKind
  phase: JobPhase
  workload: JobWorkload
  expectedSeconds: number
  concurrencies: number[]
  maxOutputTokens: number
}): string[] {
  const { kind, phase, workload, expectedSeconds, concurrencies, maxOutputTokens } = params
  if (
    !Number.isInteger(expectedSeconds) ||
    expectedSeconds < MIN_CYCLE_SECONDS ||
    expectedSeconds > MAX_CYCLE_SECONDS
  ) {
    throw new Error(
      `expectedSeconds must be an integer between ${MIN_CYCLE_SECONDS} and ${MAX_CYCLE_SECONDS}`,
    )
  }
  if (
    !Number.isInteger(maxOutputTokens) ||
    maxOutputTokens < 1 ||
    maxOutputTokens > MAX_OUTPUT_TOKENS_LIMIT
  ) {
    throw new Error(`maxOutputTokens must be an integer between 1 and ${MAX_OUTPUT_TOKENS_LIMIT}`)
  }

  if (phase === 'build') {
    return ['./scripts/run_test_cycle.sh', '--command', 'cargo', 'build', '--release', '--workspace']
  }

  if (kind === 'profile' && phase === 'combined') {
    throw new Error(
      "kind 'profile' cannot use phase 'combined'; submit a matching phase 'build' followed by phase 'eval'",
    )
  }

  const evalMaxSeconds = String(Math.max(10, expectedSeconds - 15))
  const tokensStr = String(maxOutputTokens)

  if (kind === 'profile') {
    return [
      './scripts/run_test_cycle.sh',
      '--command',
      NCU_BIN,
      '--set',
      'basic',
      '--target-processes',
      'all',
      './target/release/ds-bench',
      '--mode',
      'probe',
      '--gpu-only',
      '--max-seconds',
      evalMaxSeconds,
      '--results-dir',
      'results',
    ]
  }

  if (kind === 'kernel') {
    if (phase === 'eval') {
      return [
        './scripts/run_test_cycle.sh',
        '--command',
        './target/release/ds-bench',
        '--mode',
        'probe',
        '--gpu-only',
        '--max-seconds',
        evalMaxSeconds,
        '--results-dir',
        'results',
      ]
    }
    return ['./scripts/run_test_cycle.sh', 'probe', '--gpu-only']
  }

  if (kind === 'fullmodel') {
    const csv = (concurrencies.length ? concurrencies : [...ALLOWED_CONCURRENCIES]).join(',')
    if (phase === 'eval') {
      return [
        './scripts/run_test_cycle.sh',
        '--command',
        './target/release/ds-bench',
        '--mode',
        'gb300',
        '--concurrencies',
        csv,
        '--max-output-tokens',
        tokensStr,
        '--max-seconds',
        evalMaxSeconds,
        '--results-dir',
        'results',
      ]
    }
    return [
      './scripts/run_test_cycle.sh',
      'gb300',
      '--concurrencies',
      csv,
      '--max-output-tokens',
      tokensStr,
    ]
  }

  // kind === 'correctness'
  if (workload === 'coherence_only') {
    if (phase === 'eval') {
      return [
        './scripts/run_test_cycle.sh',
        '--command',
        './target/release/ds-bench',
        '--mode',
        'gb300',
        '--coherence-only',
        '--max-output-tokens',
        tokensStr,
        '--max-seconds',
        evalMaxSeconds,
        '--results-dir',
        'results',
      ]
    }
    return [
      './scripts/run_test_cycle.sh',
      'gb300',
      '--coherence-only',
      '--max-output-tokens',
      tokensStr,
    ]
  }

  if (workload === 'fullmodel_correctness') {
    const csv = (concurrencies.length ? concurrencies : [1]).join(',')
    if (phase === 'eval') {
      return [
        './scripts/run_test_cycle.sh',
        '--command',
        './target/release/ds-bench',
        '--mode',
        'gb300',
        '--concurrencies',
        csv,
        '--max-output-tokens',
        tokensStr,
        '--max-seconds',
        evalMaxSeconds,
        '--results-dir',
        'results',
      ]
    }
    return [
      './scripts/run_test_cycle.sh',
      'gb300',
      '--concurrencies',
      csv,
      '--max-output-tokens',
      tokensStr,
    ]
  }

  // Default correctness: probe --gpu-only
  if (phase === 'eval') {
    return [
      './scripts/run_test_cycle.sh',
      '--command',
      './target/release/ds-bench',
      '--mode',
      'probe',
      '--gpu-only',
      '--max-seconds',
      evalMaxSeconds,
      '--results-dir',
      'results',
    ]
  }
  return ['./scripts/run_test_cycle.sh', 'probe', '--gpu-only']
}

export type ValidatedSubmitInput = {
  kind: JobKind
  phase: JobPhase
  workload: JobWorkload
  commit: string
  baseCommit: string | null
  label: string
  submittedBy: number
  expectedSeconds: number
  hbmBoundGib: number
  concurrencies: number[]
  maxOutputTokens: number
  cacheState: CacheState
  contextFloorTokens: number | null
  unmeasured: string[]
  command: string[]
}

export function validateSubmitInput(input: BenchJobSubmitInput): ValidatedSubmitInput {
  if (!JOB_KINDS.includes(input.kind)) {
    throw new Error(`kind must be one of: ${JOB_KINDS.join(', ')}`)
  }
  const phase: JobPhase = input.phase ?? 'combined'
  if (!JOB_PHASES.includes(phase)) {
    throw new Error(`phase must be one of: ${JOB_PHASES.join(', ')}`)
  }
  if (input.kind === 'profile' && phase === 'combined') {
    throw new Error(
      "kind 'profile' cannot use phase 'combined'; submit a matching phase 'build' followed by phase 'eval'",
    )
  }
  const workload: JobWorkload = input.workload ?? defaultWorkloadForKind(input.kind)
  if (!JOB_WORKLOADS.includes(workload)) {
    throw new Error(`workload must be one of: ${JOB_WORKLOADS.join(', ')}`)
  }
  const allowedWorkloads = ALLOWED_WORKLOADS_BY_KIND[input.kind]
  if (!allowedWorkloads.includes(workload)) {
    throw new Error(
      `workload '${workload}' is not allowed for kind '${input.kind}'; allowed: ${allowedWorkloads.join(', ')}`,
    )
  }

  const commit = normalizeHexSha40(input.commit, 'commit')
  const baseCommit =
    input.baseCommit !== undefined && input.baseCommit !== null
      ? normalizeHexSha40(input.baseCommit, 'baseCommit')
      : null

  if (typeof input.label !== 'string' || !input.label.trim()) {
    throw new Error('label must be a non-empty string')
  }
  const label = input.label.trim()
  if (label.length > MAX_LABEL_CHARS) {
    throw new Error(`label must be at most ${MAX_LABEL_CHARS} characters`)
  }

  if (
    typeof input.submittedBy !== 'number' ||
    !Number.isInteger(input.submittedBy) ||
    input.submittedBy < 1
  ) {
    throw new Error('submittedBy must be a positive integer conversation ID')
  }

  const expectedSeconds = input.expectedSeconds ?? MAX_CYCLE_SECONDS
  if (
    typeof expectedSeconds !== 'number' ||
    !Number.isInteger(expectedSeconds) ||
    expectedSeconds < MIN_CYCLE_SECONDS ||
    expectedSeconds > MAX_CYCLE_SECONDS
  ) {
    throw new Error(
      `expectedSeconds must be an integer between ${MIN_CYCLE_SECONDS} and ${MAX_CYCLE_SECONDS}`,
    )
  }

  const maxOutputTokens = input.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS
  if (
    typeof maxOutputTokens !== 'number' ||
    !Number.isInteger(maxOutputTokens) ||
    maxOutputTokens < 1 ||
    maxOutputTokens > MAX_OUTPUT_TOKENS_LIMIT
  ) {
    throw new Error(`maxOutputTokens must be an integer between 1 and ${MAX_OUTPUT_TOKENS_LIMIT}`)
  }

  let contextFloorTokens: number | null = null
  if (input.contextFloorTokens !== undefined && input.contextFloorTokens !== null) {
    if (
      typeof input.contextFloorTokens !== 'number' ||
      !Number.isInteger(input.contextFloorTokens) ||
      input.contextFloorTokens < MIN_CONTEXT_FLOOR_TOKENS
    ) {
      throw new Error(
        `contextFloorTokens must be an integer >= ${MIN_CONTEXT_FLOOR_TOKENS} (or omitted for full native context)`,
      )
    }
    contextFloorTokens = input.contextFloorTokens
  }

  const cacheState: CacheState = input.cacheState ?? 'unspecified'
  if (!CACHE_STATES.includes(cacheState)) {
    throw new Error(`cacheState must be one of: ${CACHE_STATES.join(', ')}`)
  }

  const minHbmBoundGib = defaultHbmBoundGib(input.kind, phase, workload)
  const hbmBoundGib = input.hbmBoundGib ?? minHbmBoundGib
  if (
    typeof hbmBoundGib !== 'number' ||
    !Number.isFinite(hbmBoundGib) ||
    hbmBoundGib < 0 ||
    hbmBoundGib > 256
  ) {
    throw new Error('hbmBoundGib must be a finite number between 0 and 256')
  }
  if (hbmBoundGib < minHbmBoundGib) {
    throw new Error(
      `hbmBoundGib (${hbmBoundGib}) cannot be below the minimum ${minHbmBoundGib} GiB for ${input.kind}/${phase}/${workload}`,
    )
  }

  const concurrencies = normalizeConcurrencies(input.kind, workload, input.concurrencies)

  const unmeasured: string[] = []
  if (input.unmeasured !== undefined) {
    if (!Array.isArray(input.unmeasured) || input.unmeasured.length > 20) {
      throw new Error('unmeasured must be an array of at most 20 strings')
    }
    for (const entry of input.unmeasured) {
      if (typeof entry !== 'string' || !entry.trim()) {
        throw new Error('unmeasured entries must be non-empty strings')
      }
      unmeasured.push(entry.trim())
    }
  }

  const command = buildAllowlistedCommand({
    kind: input.kind,
    phase,
    workload,
    expectedSeconds,
    concurrencies,
    maxOutputTokens,
  })

  return {
    kind: input.kind,
    phase,
    workload,
    commit,
    baseCommit,
    label,
    submittedBy: input.submittedBy,
    expectedSeconds,
    hbmBoundGib,
    concurrencies,
    maxOutputTokens,
    cacheState,
    contextFloorTokens,
    unmeasured,
    command,
  }
}

export function compareQueuedJobs(a: BenchJob, b: BenchJob): number {
  const prio = JOB_PRIORITY[a.kind] - JOB_PRIORITY[b.kind]
  if (prio !== 0) return prio
  return a.seq - b.seq
}

export function submitJob(
  state: BenchQueueState,
  input: BenchJobSubmitInput,
  now: number = Date.now(),
): BenchJob {
  const validated = validateSubmitInput(input)

  const pending = state.jobs.filter((j) => j.status === 'queued' || j.status === 'submitting')
  if (pending.length >= MAX_QUEUED_TOTAL) {
    throw new Error(`Queue backlog full: maximum ${MAX_QUEUED_TOTAL} queued jobs reached`)
  }
  const bySubmitter = pending.filter((j) => j.submittedBy === validated.submittedBy)
  if (bySubmitter.length >= MAX_QUEUED_PER_SUBMITTER) {
    throw new Error(
      `Submitter #${validated.submittedBy} already has ${MAX_QUEUED_PER_SUBMITTER} queued jobs (per-submitter cap)`,
    )
  }

  const seq = state.nextSeq++
  const id = `bq-${seq}-${randomBytes(4).toString('hex')}`
  const job: BenchJob = {
    id,
    seq,
    kind: validated.kind,
    phase: validated.phase,
    workload: validated.workload,
    status: 'submitting',
    commit: validated.commit,
    baseCommit: validated.baseCommit,
    label: validated.label,
    submittedBy: validated.submittedBy,
    submittedAt: now,
    startedAt: null,
    finishedAt: null,
    expectedSeconds: validated.expectedSeconds,
    hbmBoundGib: validated.hbmBoundGib,
    concurrencies: validated.concurrencies,
    maxOutputTokens: validated.maxOutputTokens,
    cacheState: validated.cacheState,
    contextFloorTokens: validated.contextFloorTokens,
    unmeasured: validated.unmeasured,
    pinRef: `refs/bench-queue/${id}`,
    command: validated.command,
    proc: null,
    preflight: null,
    result: null,
    cancelRequested: false,
    runToken: null,
  }
  state.jobs.push(job)
  return clonePlain(job)
}

export function markJobQueued(state: BenchQueueState, jobId: string): BenchJob {
  const job = state.jobs.find((j) => j.id === jobId)
  if (!job) throw new Error(`No bench-queue job ${jobId}`)
  if (job.status !== 'submitting') {
    throw new Error(`Job ${jobId} is ${job.status}, expected submitting`)
  }
  job.status = 'queued'
  return clonePlain(job)
}

export function reconcileSubmittingJobs(
  state: BenchQueueState,
  now: number = Date.now(),
): BenchJob[] {
  const reconciled: BenchJob[] = []
  for (const job of state.jobs) {
    if (job.status !== 'submitting') continue
    job.status = 'failed'
    job.finishedAt = now
    job.proc = null
    job.runToken = null
    job.result = {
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
      reason: 'incomplete_submission',
      error: 'Submission did not complete git ref pinning before host restart.',
    }
    reconciled.push(clonePlain(job))
  }
  return reconciled
}

export function selectNextQueuedJob(state: BenchQueueState): BenchJob | null {
  if (state.paused) return null
  if (state.jobs.some((j) => j.status === 'running')) return null
  const queued = state.jobs.filter((j) => j.status === 'queued')
  if (queued.length === 0) return null
  queued.sort(compareQueuedJobs)
  return queued[0] ? clonePlain(queued[0]) : null
}

export function cancelJob(
  state: BenchQueueState,
  jobId: string,
  now: number = Date.now(),
): { job: BenchJob; wasRunning: boolean } {
  const job = state.jobs.find((j) => j.id === jobId)
  if (!job) throw new Error(`No bench-queue job ${jobId}`)
  if (job.status === 'submitting') {
    throw new Error('Job is still submitting; retry cancel once queued')
  }
  if (job.status === 'complete' || job.status === 'failed' || job.status === 'cancelled') {
    throw new Error(`Job ${jobId} is already ${job.status}`)
  }
  if (job.status === 'running') {
    // Do NOT mark a running job terminal or unpin its ref until process cleanup is confirmed.
    job.cancelRequested = true
    return { job: clonePlain(job), wasRunning: true }
  }
  job.status = 'cancelled'
  job.finishedAt = now
  job.result ??= {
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
  return { job: clonePlain(job), wasRunning: false }
}

export function pauseQueue(state: BenchQueueState, reason?: string): void {
  state.paused = true
  state.pauseReason = reason?.trim() || 'Paused manually'
}

export function resumeQueue(state: BenchQueueState): void {
  state.paused = false
  state.pauseReason = null
  state.blockedReason = null
}

export function markRunningJobsInterrupted(
  state: BenchQueueState,
  now: number,
  details?: Map<string, { uncertain: boolean; reason: string }>,
): BenchJob[] {
  const interrupted: BenchJob[] = []
  let uncertainPauseReason: string | null = null

  for (const job of state.jobs) {
    if (job.status !== 'running') continue
    const detail = details?.get(job.id)
    job.status = 'failed'
    job.finishedAt = now
    job.proc = null
    job.runToken = null
    job.result = {
      authoritativeOutcome: 'failed',
      exitCode: null,
      exitSignal: null,
      timedOut: false,
      durationMs: job.startedAt !== null ? Math.max(0, now - job.startedAt) : 0,
      receiptFile: null,
      receiptSha256: null,
      logFile: null,
      logSha256: null,
      sidecarFile: null,
      binarySha256: null,
      reason: 'interrupted_by_restart',
      error: detail?.reason ?? 'Interrupted by Ultimate host restart; not retried automatically.',
    }
    interrupted.push(clonePlain(job))
    if (detail?.uncertain) {
      uncertainPauseReason = `Paused after restart: uncertain cleanup for ${job.id} (${detail.reason})`
    }
  }

  if (uncertainPauseReason) {
    state.paused = true
    state.pauseReason = uncertainPauseReason
  }

  return interrupted
}

export function trimFinishedJobs(
  state: BenchQueueState,
  maxHistory: number = MAX_HISTORY_JOBS,
): void {
  const active = state.jobs.filter(
    (j) => j.status === 'submitting' || j.status === 'queued' || j.status === 'running',
  )
  const terminal = state.jobs
    .filter((j) => j.status === 'complete' || j.status === 'failed' || j.status === 'cancelled')
    .sort((a, b) => (b.finishedAt ?? b.submittedAt) - (a.finishedAt ?? a.submittedAt))
    .slice(0, maxHistory)
  const keepIds = new Set([...active.map((j) => j.id), ...terminal.map((j) => j.id)])
  state.jobs = state.jobs.filter((j) => keepIds.has(j.id))
}

export function summarizeQueue(state: BenchQueueState): QueueStatusSummary {
  const running = state.jobs.find((j) => j.status === 'running') ?? null
  const queued = state.jobs
    .filter((j) => j.status === 'queued')
    .sort(compareQueuedJobs)
  const recentFinished = state.jobs
    .filter((j) => j.status === 'complete' || j.status === 'failed' || j.status === 'cancelled')
    .sort((a, b) => (b.finishedAt ?? b.submittedAt) - (a.finishedAt ?? a.submittedAt))
    .slice(0, 10)

  return clonePlain({
    paused: state.paused,
    pauseReason: state.pauseReason,
    blockedReason: state.blockedReason,
    queuedCount: queued.length,
    running,
    queued,
    recentFinished,
    lastPreflight: state.lastPreflight,
    lastBuilt: state.lastBuilt,
    limits: {
      maxQueuedTotal: MAX_QUEUED_TOTAL,
      maxQueuedPerSubmitter: MAX_QUEUED_PER_SUBMITTER,
      maxCycleSeconds: MAX_CYCLE_SECONDS,
      minContextFloorTokens: MIN_CONTEXT_FLOOR_TOKENS,
    },
  })
}
