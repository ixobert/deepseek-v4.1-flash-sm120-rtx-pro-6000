import { constants } from 'node:fs'
import { open, readdir } from 'node:fs/promises'
import { join } from 'node:path'
import type {
  BaselineEntry,
  ConcurrencyPoint,
  KernelPoint,
  LatestMd,
  ProbeLayer0Point,
  ReceiptDetail,
  ReceiptKind,
  ReceiptStatus,
  ReceiptSummary,
  ResultsSummary,
} from './types.shared.ts'

const SAFE_JSON_FILE = /^[A-Za-z0-9._-]+\.json$/
const MAX_DETAIL_BYTES = 256 * 1024
const GB300_UUID = 'GPU-266a22fe-380a-3200-afa4-40faf996ff4a'
const HISTORICAL_BASELINE_NOTE =
  'Historical reported baseline — not newly validated for correctness, quality, or full context.'

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const str = (v: unknown): string | null => (typeof v === 'string' && v.trim() ? v.trim() : null)
const rec = (v: unknown): Record<string, unknown> | null =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null

function parseCompactLocal(compact: RegExpExecArray): { ms: number; text: string } | null {
  const dt = new Date(
    Number(compact[1]),
    Number(compact[2]) - 1,
    Number(compact[3]),
    Number(compact[4]),
    Number(compact[5]),
    Number(compact[6]),
  )
  const ms = dt.getTime()
  return Number.isNaN(ms) ? null : { ms, text: dt.toISOString() }
}

function parseTimestamp(d: Record<string, unknown>, file: string, mtimeMs: number): { ms: number | null; text: string | null } {
  const unix = num(d.timestamp_unix)
  if (unix !== null) {
    const ms = unix > 1e12 ? unix : unix * 1000
    return { ms, text: new Date(ms).toISOString() }
  }
  const ts = str(d.timestamp)
  if (ts) {
    const compact = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$/.exec(ts)
    if (compact) {
      const parsed = parseCompactLocal(compact)
      if (parsed) return parsed
    }
    const parsed = Date.parse(ts)
    if (!Number.isNaN(parsed)) return { ms: parsed, text: ts }
  }
  return { ms: mtimeMs, text: new Date(mtimeMs).toISOString() }
}

function extractGb300Hbm(d: Record<string, unknown>): { freeGib: number | null; totalGib: number | null } {
  const free = num(d.gb300_free_gib)
  const total = num(d.gb300_total_gib)
  if (free !== null || total !== null) return { freeGib: free, totalGib: total }
  const gpuState = str(d.gpu_state)
  if (gpuState) {
    for (const line of gpuState.split('\n')) {
      if (!line.includes(GB300_UUID)) continue
      const m = /(\d+(?:\.\d+)?)\s*MiB,\s*(\d+(?:\.\d+)?)\s*MiB/.exec(line)
      if (m) {
        const freeMib = Number(m[1])
        const usedMib = Number(m[2])
        if (Number.isFinite(freeMib) && Number.isFinite(usedMib)) {
          return { freeGib: freeMib / 1024, totalGib: (freeMib + usedMib) / 1024 }
        }
      }
    }
  }
  return { freeGib: null, totalGib: null }
}

function extractSweep(rows: unknown): ConcurrencyPoint[] {
  if (!Array.isArray(rows)) return []
  const out: ConcurrencyPoint[] = []
  for (const item of rows) {
    const r = rec(item)
    const c = r ? num(r.concurrency) : null
    if (!r || c === null) continue
    out.push({
      concurrency: c,
      requestsOk: num(r.requests_ok),
      aggregateE2eTps: num(r.aggregate_e2e_tps) ?? num(r.aggregate_tps),
      perStreamE2eTps: num(r.per_stream_e2e_tps) ?? num(r.mean_per_stream_tps),
      meanDecodeTps: num(r.mean_decode_tps) ?? num(r.decode_tps),
      meanTtftMs: num(r.mean_ttft_ms),
      meanItlMs: num(r.mean_itl_ms),
    })
  }
  return out.sort((a, b) => a.concurrency - b.concurrency)
}

function extractKernels(rows: unknown): KernelPoint[] {
  if (!Array.isArray(rows)) return []
  const out: KernelPoint[] = []
  for (const item of rows) {
    const r = rec(item)
    const name = r ? str(r.name) : null
    const avgUs = r ? num(r.avg_us) : null
    if (!r || !name || avgUs === null) continue
    out.push({
      name,
      tier: str(r.tier) ?? 'unknown',
      avgUs,
      effectiveGbS: num(r.effective_gb_s),
    })
  }
  return out
}

function extractLayer0(rows: unknown): ProbeLayer0Point[] {
  if (!Array.isArray(rows)) return []
  const out: ProbeLayer0Point[] = []
  for (const item of rows) {
    const r = rec(item)
    const batchSize = r ? num(r.batch_size) : null
    const per = r ? num(r.projected_tps_per_stream) : null
    const agg = r ? num(r.projected_aggregate_tps) : null
    if (batchSize === null || per === null || agg === null) continue
    out.push({ batchSize, projectedPerStreamTps: per, projectedAggregateTps: agg })
  }
  return out.sort((a, b) => a.batchSize - b.batchSize)
}

function extractContextKv(d: Record<string, unknown>): string {
  const parts: string[] = []
  for (const key of ['context_length', 'max_context', 'kv_capacity', 'kv_cache_gib', 'kv_precision']) {
    if (d[key] !== undefined && d[key] !== null) parts.push(`${key}=${String(d[key])}`)
  }
  return parts.length ? parts.join(', ') : 'not recorded in receipt'
}

export function parseReceipt(
  file: string,
  rawText: string,
  mtimeMs: number,
): { receipt: ReceiptSummary; baseline?: BaselineEntry } {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText)
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    return {
      receipt: {
        file,
        kind: 'malformed',
        status: 'error',
        label: `${file} (malformed JSON)`,
        timestampMs: mtimeMs,
        timestampText: new Date(mtimeMs).toISOString(),
        elapsedSeconds: null,
        gb300FreeGib: null,
        gb300TotalGib: null,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'unreadable JSON',
        contextKvValidation: 'not recorded',
        blockers: [`Malformed JSON: ${msg}`],
        parseError: msg,
      },
    }
  }

  const d = rec(parsed)
  if (!d) {
    return {
      receipt: {
        file,
        kind: 'malformed',
        status: 'error',
        label: `${file} (non-object JSON)`,
        timestampMs: mtimeMs,
        timestampText: new Date(mtimeMs).toISOString(),
        elapsedSeconds: null,
        gb300FreeGib: null,
        gb300TotalGib: null,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'unexpected JSON root',
        contextKvValidation: 'not recorded',
        blockers: ['Expected a JSON object at top level'],
        parseError: 'Top-level JSON value is not an object',
      },
    }
  }

  const ts = parseTimestamp(d, file, mtimeMs)
  const elapsedSeconds = num(d.elapsed_seconds)
  const { freeGib: gb300FreeGib, totalGib: gb300TotalGib } = extractGb300Hbm(d)
  const contextKvValidation = extractContextKv(d)

  // 1. Historical baseline sweep (`baseline-*.json`)
  if (file.startsWith('baseline-') && Array.isArray(d.sweep)) {
    const sweep = extractSweep(d.sweep)
    const name = str(d.name) ?? file.replace(/\.json$/, '')
    const correctnessPrompts = Array.isArray(d.correctness) ? d.correctness.length : 0
    const baseline: BaselineEntry = {
      file,
      name,
      model: str(d.model),
      timestamp: ts.text,
      historical: true,
      note: HISTORICAL_BASELINE_NOTE,
      correctnessPrompts,
      sweep,
    }
    return {
      baseline,
      receipt: {
        file,
        kind: 'baseline',
        status: 'pass',
        label: `Historical baseline: ${name}`,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: sweep,
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: `${correctnessPrompts} historical prompt samples (not newly validated)`,
        contextKvValidation: 'historical baseline — not newly validated',
        blockers: [],
        parseError: null,
      },
    }
  }

  // 2. Agent benchmark (`terminal-bench@2.0`, etc.)
  if (str(d.benchmark)) {
    const benchmark = str(d.benchmark)!
    const task = str(d.task)
    const rawStatus = str(d.status) ?? 'unknown'
    const exception = str(d.exception)
    const validScore = d.valid_suite_score === true
    const exitCode = num(d.exit_code)
    const preflight = rec(d.preflight)
    const status: ReceiptStatus =
      rawStatus.includes('timeout') || rawStatus.includes('timed_out') || exception?.includes('Timeout')
        ? 'timeout'
        : validScore && exitCode === 0
          ? 'pass'
          : 'fail'
    const blockers: string[] = []
    if (status === 'timeout') blockers.push(`${benchmark}: ${rawStatus}${exception ? ` (${exception})` : ''}`)
    else if (status === 'fail') blockers.push(`${benchmark}: ${rawStatus} (exit ${exitCode ?? '?'})`)
    if (!validScore) blockers.push('No valid suite score (capped smoke test)')
    const pfStatus = preflight ? str(preflight.status) : null
    const qualitySummary = pfStatus
      ? `${rawStatus}; preflight ${pfStatus}; valid_suite_score=${String(validScore)}`
      : `${rawStatus}; valid_suite_score=${String(validScore)}`

    return {
      receipt: {
        file,
        kind: 'agent_eval',
        status,
        label: task ? `${benchmark} · ${task}` : benchmark,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary,
        contextKvValidation,
        blockers,
        parseError: null,
      },
    }
  }

  // 3. Setup or path verification (`worktree-setup`, `fixed-model-path`)
  if (str(d.kind) === 'worktree-setup' || str(d.scope) === 'fixed-model-path') {
    const label = str(d.kind) === 'worktree-setup' ? 'Worktree setup verification' : 'Fixed model-path verification (cpu/mock)'
    const passed = str(d.result) === 'pass' || num(d.exit_code) === 0
    const blockers: string[] = []
    if (!passed) {
      const reasons: string[] = []
      if (str(d.build) === 'failed') reasons.push('build failed')
      if (num(d.exit_code) !== null && num(d.exit_code) !== 0) reasons.push(`exit ${num(d.exit_code)}`)
      blockers.push(`${label} failed${reasons.length ? ` (${reasons.join(', ')})` : ''}`)
    }
    const gap = str(d.measurement_gap)
    if (gap) blockers.push(gap)
    return {
      receipt: {
        file,
        kind: 'verification',
        status: passed ? 'pass' : 'fail',
        label,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'Setup/path check only — inference not measured',
        contextKvValidation: 'not measured (setup/path check)',
        blockers,
        parseError: null,
      },
    }
  }

  // 4. Failed cycle receipt (`*-failed.json` or explicit `failure` field)
  if (file.endsWith('-failed.json') || str(d.failure)) {
    const failure = str(d.failure) ?? 'Cycle failed'
    return {
      receipt: {
        file,
        kind: 'failed',
        status: 'fail',
        label: 'Failed cycle',
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep: [],
        probeLayer0: [],
        kernels: [],
        hasProbeApi: false,
        coherence: 'not_run',
        qualitySummary: 'Not run (failed before benchmark)',
        contextKvValidation: 'not run',
        blockers: [failure],
        parseError: null,
      },
    }
  }

  // 5. `ds-bench` cycle (`Probe` / `Gb300` / `Full` / `Mock`)
  const mode = str(d.mode)
  const modeLower = mode?.toLowerCase() ?? ''
  if (modeLower === 'gb300' || modeLower === 'full' || modeLower === 'probe' || modeLower === 'mock') {
    const isFullMode = modeLower === 'gb300' || modeLower === 'full'
    const isMock = modeLower === 'mock'
    const coh = rec(d.coherence)
    const coherence: 'passed' | 'failed' | 'not_run' = coh
      ? coh.passed === true
        ? 'passed'
        : 'failed'
      : 'not_run'
    const kernels = extractKernels(d.kernels)
    const allSweepRows = extractSweep(d.sweep ?? d.responses_api)
    const hasInferenceEvidence = allSweepRows.length > 0 || coherence !== 'not_run'
    const isFullModel = isFullMode && hasInferenceEvidence
    const isGpuOnlyFull = isFullMode && !hasInferenceEvidence
    const kind: ReceiptKind = isFullModel ? 'full_model' : isMock ? 'verification' : 'probe'
    const probeLayer0 = isFullModel ? [] : extractLayer0(d.layer0_probe)
    const realModelSweep = isFullModel ? allSweepRows : []
    const hasProbeApi = !isFullModel && Array.isArray(d.responses_api) && d.responses_api.length > 0
    const incompleteRows = allSweepRows.filter((p) => p.requestsOk !== null && p.requestsOk < p.concurrency)
    const blockers: string[] = []
    if (d.timed_out === true) blockers.push('Hit 5-minute cycle cap (timed_out=true)')
    if (coherence === 'failed') blockers.push(`Coherence failed: ${str(coh?.error) ?? 'see detail'}`)
    for (const p of incompleteRows) {
      blockers.push(`Partial ${isFullModel ? 'sweep' : 'API sweep'} at C=${p.concurrency}: ${p.requestsOk}/${p.concurrency} requests ok`)
    }
    const verification = rec(d.verification)
    const vNote = verification ? str(verification.note) : null
    if (vNote) blockers.push(vNote)

    const status: ReceiptStatus =
      d.timed_out === true
        ? 'timeout'
        : coherence === 'failed'
          ? 'fail'
          : incompleteRows.length > 0
            ? 'partial'
            : 'pass'
    const qualitySummary =
      coherence === 'passed'
        ? 'Python coherence passed (ast + exec)'
        : coherence === 'failed'
          ? 'Python coherence failed'
          : isFullModel
            ? 'Coherence not recorded'
            : isGpuOnlyFull
              ? 'Kernel-only run (coherence & API not run)'
              : isMock
                ? 'Mock engine only (not real-model inference)'
                : 'Probe only (coherence not run)'

    return {
      receipt: {
        file,
        kind,
        status,
        label: isFullModel
          ? `Full-model ${mode}`
          : isGpuOnlyFull
            ? `${mode} kernel-only (no inference)`
            : isMock
              ? 'Mock cycle (not real-model)'
              : `SM103 Probe${hasProbeApi ? ' + mock API' : ''}`,
        timestampMs: ts.ms,
        timestampText: ts.text,
        elapsedSeconds,
        gb300FreeGib,
        gb300TotalGib,
        realModelSweep,
        probeLayer0,
        kernels,
        hasProbeApi,
        coherence,
        qualitySummary,
        contextKvValidation,
        blockers,
        parseError: null,
      },
    }
  }

  // 6. Unknown valid JSON
  return {
    receipt: {
      file,
      kind: 'unknown',
      status: 'partial',
      label: file,
      timestampMs: ts.ms,
      timestampText: ts.text,
      elapsedSeconds,
      gb300FreeGib,
      gb300TotalGib,
      realModelSweep: [],
      probeLayer0: [],
      kernels: [],
      hasProbeApi: false,
      coherence: 'not_run',
      qualitySummary: 'Unrecognized receipt schema',
      contextKvValidation,
      blockers: [],
      parseError: null,
    },
  }
}

function classifyLatestMd(text: string, mtimeMs: number): LatestMd {
  const headingMatch = /^#\s+(.+)$/m.exec(text)
  const firstHeading = headingMatch ? headingMatch[1].trim() : null
  const head = `${firstHeading ?? ''}\n${text.slice(0, 800)}`
  const modeMatch = /\bmode\*{0,2}\s*:\s*`?(gb300|full|probe|mock)`?/i.exec(head)
  if (modeMatch) {
    const m = modeMatch[1].toLowerCase()
    if (m === 'gb300' || m === 'full') {
      const hasThroughput =
        /##\s+.*(responses api|throughput)/i.test(text) && !/not measured/i.test(head)
      if (hasThroughput) {
        return { text, mtimeMs, firstHeading, isRealModelResult: true, kindHint: `Full-model cycle summary (${modeMatch[1]})` }
      }
      const hasCoherence = /-\s+\*\*[^*]*coherence[^*]*\*\*\s*:/i.test(text) || /##\s+.*coherence/i.test(text)
      if (hasCoherence) {
        return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: `${modeMatch[1]} mode (coherence recorded; throughput not measured)` }
      }
      return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: `${modeMatch[1]} mode (inference not recorded)` }
    }
    if (m === 'mock') {
      return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Mock mode (not real-model)' }
    }
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'SM103 Probe (not full-model)' }
  }
  const lower = head.toLowerCase()
  if (lower.includes('worktree setup')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Worktree setup verification (not speed)' }
  }
  if (lower.includes('terminal-bench')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Terminal-Bench smoke test (not throughput)' }
  }
  if (lower.includes('model path')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Model-path check (cpu/mock)' }
  }
  if (lower.includes('mock engine')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Mock mode (not real-model)' }
  }
  if (lower.includes('probe') || lower.includes('not measured')) {
    return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Non-full-model / partial receipt' }
  }
  return { text, mtimeMs, firstHeading, isRealModelResult: false, kindHint: 'Unclassified latest.md note' }
}

const OPEN_DIR_FLAGS = constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW
const OPEN_FILE_FLAGS = constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK

async function withPinnedResultsDir<T>(
  projectRoot: string,
  fn: (dirPath: string) => Promise<T>,
): Promise<T | null> {
  const resultsDir = join(projectRoot, 'results')
  let dirFh
  try {
    dirFh = await open(resultsDir, OPEN_DIR_FLAGS)
  } catch {
    return null
  }
  try {
    const pinnedPath = `/proc/self/fd/${dirFh.fd}`
    return await fn(pinnedPath)
  } finally {
    await dirFh.close()
  }
}

async function readRegularNoFollow(
  pinnedDir: string,
  file: string,
  maxBytes?: number,
): Promise<{ buf: Buffer; mtimeMs: number; truncated: boolean }> {
  const fh = await open(join(pinnedDir, file), OPEN_FILE_FLAGS)
  try {
    const st = await fh.stat()
    if (!st.isFile()) throw new Error('Refusing to read non-regular file in results/')
    if (maxBytes !== undefined && st.size > maxBytes) {
      const buf = Buffer.allocUnsafe(maxBytes)
      const { bytesRead } = await fh.read(buf, 0, maxBytes, 0)
      return { buf: buf.subarray(0, bytesRead), mtimeMs: st.mtimeMs, truncated: true }
    }
    const buf = await fh.readFile()
    return { buf, mtimeMs: st.mtimeMs, truncated: false }
  } finally {
    await fh.close()
  }
}

export async function readResultsSummary(projectRoot: string): Promise<ResultsSummary> {
  const resultsDir = join(projectRoot, 'results')
  const counts: Record<ReceiptKind, number> = {
    full_model: 0,
    baseline: 0,
    probe: 0,
    agent_eval: 0,
    verification: 0,
    failed: 0,
    malformed: 0,
    unknown: 0,
  }
  const baselines: BaselineEntry[] = []
  const receipts: ReceiptSummary[] = []
  let latestMd: LatestMd | null = null

  await withPinnedResultsDir(projectRoot, async (pinnedDir) => {
    let entries: string[]
    try {
      entries = await readdir(pinnedDir)
    } catch {
      return
    }

    // Load authoritative bench-queue sidecars so crashed outer exits (e.g. exit 139 after receipt)
    // are never displayed as passing or selected as latestRealModel/latestProbe.
    const failedSidecarByReceipt = new Map<string, string>()
    const sidecarFiles = entries.filter(
      (f) => SAFE_JSON_FILE.test(f) && f.startsWith('bench-queue-'),
    )
    await Promise.all(
      sidecarFiles.map(async (file) => {
        try {
          const { buf } = await readRegularNoFollow(pinnedDir, file)
          const parsed = rec(JSON.parse(buf.toString('utf8')))
          if (!parsed) return
          const receiptFile = str(parsed.receiptFile)
          const outcome = str(parsed.authoritativeOutcome)
          if (receiptFile && outcome === 'failed') {
            const jobId = str(parsed.jobId) ?? file
            const sig = str(parsed.exitSignal)
            const code = num(parsed.exitCode)
            const detail = sig
              ? `signal ${sig}`
              : code !== null
                ? `exit ${code}`
                : parsed.timedOut === true
                  ? 'timed out'
                  : 'failed'
            failedSidecarByReceipt.set(
              receiptFile,
              `Authoritative queue sidecar (${jobId}) marked run failed (${detail})`,
            )
          }
        } catch {
          // Ignore unreadable/non-regular sidecars.
        }
      }),
    )

    // Exclude bench-queue sidecars and quarantine forensic copies from normal receipt selection.
    const jsonFiles = entries.filter(
      (f) => SAFE_JSON_FILE.test(f) && !f.startsWith('bench-queue-') && !f.startsWith('quarantine-'),
    )
    await Promise.all(
      jsonFiles.map(async (file) => {
        try {
          const { buf, mtimeMs } = await readRegularNoFollow(pinnedDir, file)
          const { receipt, baseline } = parseReceipt(file, buf.toString('utf8'), mtimeMs)
          const sidecarFailure = failedSidecarByReceipt.get(file)
          if (sidecarFailure) {
            receipt.status = 'fail'
            receipt.kind = 'failed'
            if (!receipt.blockers.includes(sidecarFailure)) {
              receipt.blockers.push(sidecarFailure)
            }
          }
          receipts.push(receipt)
          if (baseline) baselines.push(baseline)
        } catch (err) {
          const code = (err as NodeJS.ErrnoException)?.code
          if (code === 'ELOOP' || code === 'EISDIR') return
          const msg = err instanceof Error ? err.message : String(err)
          if (msg.includes('non-regular file')) return
          receipts.push({
            file,
            kind: 'malformed',
            status: 'error',
            label: `${file} (read error)`,
            timestampMs: null,
            timestampText: null,
            elapsedSeconds: null,
            gb300FreeGib: null,
            gb300TotalGib: null,
            realModelSweep: [],
            probeLayer0: [],
            kernels: [],
            hasProbeApi: false,
            coherence: 'not_run',
            qualitySummary: 'unreadable file',
            contextKvValidation: 'not recorded',
            blockers: [`Read error: ${msg}`],
            parseError: msg,
          })
        }
      }),
    )

    // Deterministic sort: newest timestamp first, then filename descending.
    receipts.sort((a, b) => (b.timestampMs ?? 0) - (a.timestampMs ?? 0) || b.file.localeCompare(a.file))
    baselines.sort((a, b) => a.file.localeCompare(b.file))
    for (const r of receipts) counts[r.kind]++

    if (entries.includes('latest.md')) {
      try {
        const { buf, mtimeMs } = await readRegularNoFollow(pinnedDir, 'latest.md')
        latestMd = classifyLatestMd(buf.toString('utf8'), mtimeMs)
      } catch {
        latestMd = null
      }
    }
  })

  return {
    resultsDir,
    scannedAtMs: Date.now(),
    baselines,
    latestRealModel: receipts.find((r) => r.kind === 'full_model' && r.realModelSweep.length > 0) ?? null,
    latestAgentEval: receipts.find((r) => r.kind === 'agent_eval') ?? null,
    latestProbe: receipts.find((r) => r.kind === 'probe') ?? null,
    receipts,
    counts,
    latestMd,
  }
}

export async function readReceiptDetail(projectRoot: string, file: unknown): Promise<ReceiptDetail> {
  if (typeof file !== 'string' || !SAFE_JSON_FILE.test(file)) {
    throw new Error('Expected a safe JSON filename in results/')
  }
  const result = await withPinnedResultsDir(projectRoot, async (pinnedDir) => {
    try {
      return await readRegularNoFollow(pinnedDir, file, MAX_DETAIL_BYTES)
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code === 'ELOOP') {
        throw new Error('Refusing to read symlink in results/')
      }
      throw err
    }
  })
  if (!result) {
    throw new Error('Refusing to read: results/ is missing or is a symlink')
  }
  const { buf, truncated } = result
  const text = buf.toString('utf8')
  if (truncated) {
    return { file, parseError: null, raw: text, truncated: true }
  }
  try {
    const parsed = JSON.parse(text)
    return { file, parseError: null, raw: JSON.stringify(parsed, null, 2), truncated: false }
  } catch (err) {
    return {
      file,
      parseError: err instanceof Error ? err.message : String(err),
      raw: text,
      truncated: false,
    }
  }
}
