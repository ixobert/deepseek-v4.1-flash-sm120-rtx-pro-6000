export const GB300_UUID = 'GPU-266a22fe-380a-3200-afa4-40faf996ff4a' as const
export const GB300_LOCK_PATH = `/tmp/gb300-266a22fe-380a-3200-afa4-40faf996ff4a.lock` as const
export const CUDA_DEVICE_MODALITY = 'ATS' as const
export const CUDA_HOME = '/usr/local/cuda' as const

export const MIN_CYCLE_SECONDS = 1
export const MAX_CYCLE_SECONDS = 300
export const MAX_QUEUED_TOTAL = 12
export const MAX_QUEUED_PER_SUBMITTER = 2
export const MIN_CONTEXT_FLOOR_TOKENS = 500_000
export const MAX_OUTPUT_TOKENS_LIMIT = 4096
export const DEFAULT_MAX_OUTPUT_TOKENS = 64
export const MAX_LABEL_CHARS = 160
export const MAX_HISTORY_JOBS = 50

export const ALLOWED_CONCURRENCIES = [1, 4, 6, 8] as const
export type AllowedConcurrency = (typeof ALLOWED_CONCURRENCIES)[number]

export const JOB_KINDS = ['correctness', 'kernel', 'fullmodel', 'profile'] as const
export type JobKind = (typeof JOB_KINDS)[number]

export const JOB_PHASES = ['combined', 'build', 'eval'] as const
export type JobPhase = (typeof JOB_PHASES)[number]

export const JOB_WORKLOADS = [
  'gpu_only',
  'coherence_only',
  'fullmodel_correctness',
  'fullmodel_sweep',
  'ncu_probe',
] as const
export type JobWorkload = (typeof JOB_WORKLOADS)[number]

export const CACHE_STATES = ['cold', 'warm', 'mixed', 'unspecified'] as const
export type CacheState = (typeof CACHE_STATES)[number]

export const JOB_STATUSES = [
  'submitting',
  'queued',
  'running',
  'complete',
  'failed',
  'cancelled',
] as const
export type JobStatus = (typeof JOB_STATUSES)[number]

export const JOB_PRIORITY: Record<JobKind, number> = {
  correctness: 0,
  kernel: 1,
  fullmodel: 2,
  profile: 3,
}

export const INITIAL_PAUSE_REASON =
  'Initial startup paused until @ultimate explicitly hands off GB300.'

export type ProcIdentity = {
  bootId: string
  pid: number
  pgid: number
  startTicks: number
}

export type GpuComputeApp = {
  pid: number
  processName: string
  usedMib: number
}

export type GpuPreflightSnapshot = {
  checkedAt: number
  freeMib: number
  usedMib: number
  totalMib: number
  computeApps: GpuComputeApp[]
  vllmServiceState: string
}

export type LastBuiltInfo = {
  commit: string
  binarySha256: string
  builtAt: number
}

export type BenchJobResult = {
  authoritativeOutcome: 'complete' | 'failed'
  exitCode: number | null
  exitSignal?: string | null
  timedOut: boolean
  durationMs: number
  receiptFile: string | null
  receiptSha256: string | null
  logFile: string | null
  logSha256: string | null
  sidecarFile: string | null
  binarySha256: string | null
  reason?: string
  error?: string
  cleanupUncertain?: boolean
  cleanupUncertainReason?: string
}

export type BenchJob = {
  id: string
  seq: number
  kind: JobKind
  phase: JobPhase
  workload: JobWorkload
  status: JobStatus
  commit: string
  baseCommit: string | null
  label: string
  submittedBy: number
  submittedAt: number
  startedAt: number | null
  finishedAt: number | null
  expectedSeconds: number
  hbmBoundGib: number
  concurrencies: number[]
  maxOutputTokens: number
  cacheState: CacheState
  contextFloorTokens: number | null
  unmeasured: string[]
  pinRef: string | null
  command: string[]
  proc: ProcIdentity | null
  preflight: GpuPreflightSnapshot | null
  result: BenchJobResult | null
  cancelRequested?: boolean
  runToken?: string | null
}

export type BenchQueueState = {
  nextSeq: number
  paused: boolean
  pauseReason: string | null
  blockedReason: string | null
  jobs: BenchJob[]
  lastPreflight: GpuPreflightSnapshot | null
  lastBuilt: LastBuiltInfo | null
}

export type BenchJobSubmitInput = {
  kind: JobKind
  phase?: JobPhase
  workload?: JobWorkload
  commit: string
  baseCommit?: string | null
  label: string
  submittedBy: number
  expectedSeconds?: number
  hbmBoundGib?: number
  concurrencies?: number[]
  maxOutputTokens?: number
  cacheState?: CacheState
  contextFloorTokens?: number | null
  unmeasured?: string[]
}

export type QueueStatusSummary = {
  paused: boolean
  pauseReason: string | null
  blockedReason: string | null
  queuedCount: number
  running: BenchJob | null
  queued: BenchJob[]
  recentFinished: BenchJob[]
  lastPreflight: GpuPreflightSnapshot | null
  lastBuilt: LastBuiltInfo | null
  limits: {
    maxQueuedTotal: number
    maxQueuedPerSubmitter: number
    maxCycleSeconds: number
    minContextFloorTokens: number
  }
}

export type SidecarProvenance = {
  jobId: string
  authoritativeOutcome: 'complete' | 'failed'
  kind: JobKind
  phase: JobPhase
  commit: string
  baseCommit: string | null
  binarySha256: string | null
  workload: JobWorkload
  concurrencies: number[]
  cacheState: CacheState
  contextFloorTokens: number | null
  unmeasured: string[]
  exitCode: number | null
  exitSignal: string | null
  timedOut: boolean
  durationMs: number
  receiptFile: string | null
  receiptSha256: string | null
  logFile: string | null
  logSha256: string | null
  publishedAt: number
}
