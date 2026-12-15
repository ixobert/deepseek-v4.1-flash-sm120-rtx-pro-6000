export type ReceiptKind =
  | 'full_model'
  | 'baseline'
  | 'probe'
  | 'agent_eval'
  | 'verification'
  | 'failed'
  | 'malformed'
  | 'unknown'

export type ReceiptStatus = 'pass' | 'fail' | 'timeout' | 'partial' | 'error'

export type ConcurrencyPoint = {
  concurrency: number
  requestsOk: number | null
  aggregateE2eTps: number | null
  perStreamE2eTps: number | null
  meanDecodeTps: number | null
  meanTtftMs: number | null
  meanItlMs: number | null
}

export type BaselineEntry = {
  file: string
  name: string
  model: string | null
  timestamp: string | null
  historical: true
  note: string
  correctnessPrompts: number
  sweep: ConcurrencyPoint[]
}

export type KernelPoint = {
  name: string
  tier: string
  avgUs: number
  effectiveGbS: number | null
}

export type ProbeLayer0Point = {
  batchSize: number
  projectedPerStreamTps: number
  projectedAggregateTps: number
}

export type ReceiptSummary = {
  file: string
  kind: ReceiptKind
  status: ReceiptStatus
  label: string
  timestampMs: number | null
  timestampText: string | null
  elapsedSeconds: number | null
  gb300FreeGib: number | null
  gb300TotalGib: number | null
  /** Populated only for real full-model runs (`full_model` / `baseline`), never Probe/Mock. */
  realModelSweep: ConcurrencyPoint[]
  probeLayer0: ProbeLayer0Point[]
  kernels: KernelPoint[]
  hasProbeApi: boolean
  coherence: 'passed' | 'failed' | 'not_run'
  qualitySummary: string
  contextKvValidation: string
  blockers: string[]
  parseError: string | null
}

export type LatestMd = {
  text: string
  mtimeMs: number
  firstHeading: string | null
  isRealModelResult: boolean
  kindHint: string
}

export type ResultsSummary = {
  resultsDir: string
  scannedAtMs: number
  baselines: BaselineEntry[]
  latestRealModel: ReceiptSummary | null
  latestAgentEval: ReceiptSummary | null
  latestProbe: ReceiptSummary | null
  receipts: ReceiptSummary[]
  counts: Record<ReceiptKind, number>
  latestMd: LatestMd | null
}

export type ReceiptDetail = {
  file: string
  parseError: string | null
  raw: string
  truncated: boolean
}

export type QueueBannerJob = {
  id: string
  kind: string
  status: string
  commit: string
  result?: { reason?: string } | null
}

export type QueueBannerSummary = {
  paused: boolean
  pauseReason: string | null
  blockedReason: string | null
  queuedCount: number
  running: QueueBannerJob | null
  recentFinished: QueueBannerJob[]
}
