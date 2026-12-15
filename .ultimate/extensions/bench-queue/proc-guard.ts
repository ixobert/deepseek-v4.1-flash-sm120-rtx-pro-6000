import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import type { ProcIdentity } from './types.shared.ts'

export const BENCH_QUEUE_JOB_ID_ENV = 'BENCH_QUEUE_JOB_ID' as const

export function readBootId(procRoot: string = '/proc'): string {
  const raw = readFileSync(join(procRoot, 'sys/kernel/random/boot_id'), 'utf8').trim()
  if (!raw) throw new Error('Empty /proc/sys/kernel/random/boot_id')
  return raw
}

/**
 * Parse field 22 (`starttime`, in clock ticks since boot) from `/proc/<pid>/stat`.
 * The process name `comm` (field 2) is wrapped in parentheses and may itself contain
 * spaces or parentheses, so we locate the last `)` and index from field 3 (`state` = index 0).
 * Field 22 is index 22 - 3 = 19.
 */
export function parseProcStatStartTicks(statContent: string): number {
  const closeParen = statContent.lastIndexOf(')')
  if (closeParen === -1) {
    throw new Error('Malformed /proc/<pid>/stat: missing closing parenthesis')
  }
  const rest = statContent.slice(closeParen + 1).trim()
  const fields = rest.split(/\s+/)
  if (fields.length <= 19) {
    throw new Error(`Malformed /proc/<pid>/stat: expected >= 20 trailing fields, got ${fields.length}`)
  }
  const rawTicks = fields[19]
  if (!rawTicks || !/^\d+$/.test(rawTicks)) {
    throw new Error(`Malformed /proc/<pid>/stat starttime field: ${String(rawTicks)}`)
  }
  const ticks = Number(rawTicks)
  if (!Number.isSafeInteger(ticks) || ticks < 0) {
    throw new Error(`Invalid /proc/<pid>/stat starttime value: ${rawTicks}`)
  }
  return ticks
}

export function readProcStartTicks(pid: number, procRoot: string = '/proc'): number | null {
  if (!Number.isInteger(pid) || pid <= 0) {
    throw new Error(`Invalid PID: ${pid}`)
  }
  try {
    const content = readFileSync(join(procRoot, String(pid), 'stat'), 'utf8')
    return parseProcStatStartTicks(content)
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ENOENT' || code === 'ESRCH') {
      return null
    }
    throw err
  }
}

export function captureProcIdentity(
  pid: number,
  pgid: number,
  procRoot: string = '/proc',
): ProcIdentity {
  const bootId = readBootId(procRoot)
  const startTicks = readProcStartTicks(pid, procRoot)
  if (startTicks === null) {
    throw new Error(`Process ${pid} vanished before /proc/<pid>/stat could be captured`)
  }
  return { bootId, pid, pgid, startTicks }
}

export type OwnershipCheck = {
  alive: boolean
  owned: boolean
  uncertain: boolean
  reason: string
}

export function verifyProcOwnership(
  identity: ProcIdentity,
  procRoot: string = '/proc',
): OwnershipCheck {
  let currentBootId: string
  try {
    currentBootId = readBootId(procRoot)
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    return {
      alive: true,
      owned: false,
      uncertain: true,
      reason: `boot_id_unreadable: ${detail}`,
    }
  }

  if (currentBootId !== identity.bootId) {
    return {
      alive: false,
      owned: false,
      uncertain: false,
      reason: 'boot_id_changed',
    }
  }

  let currentTicks: number | null
  try {
    currentTicks = readProcStartTicks(identity.pid, procRoot)
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    return {
      alive: true,
      owned: false,
      uncertain: true,
      reason: `proc_stat_unreadable: ${detail}`,
    }
  }

  if (currentTicks === null) {
    return {
      alive: false,
      owned: false,
      uncertain: false,
      reason: 'process_exited',
    }
  }

  if (currentTicks !== identity.startTicks) {
    return {
      alive: false,
      owned: false,
      uncertain: false,
      reason: 'pid_reused',
    }
  }

  return {
    alive: true,
    owned: true,
    uncertain: false,
    reason: 'verified_owner',
  }
}

export type TerminateResult = {
  terminated: boolean
  uncertain: boolean
  reason: string
}

export async function terminateOwnedProcessGroup(
  identity: ProcIdentity,
  options?: {
    procRoot?: string
    killFn?: (pid: number, signal: NodeJS.Signals) => void
    graceMs?: number
    pollMs?: number
  },
): Promise<TerminateResult> {
  const procRoot = options?.procRoot ?? '/proc'
  const killFn = options?.killFn ?? ((pid: number, signal: NodeJS.Signals) => process.kill(pid, signal))
  const graceMs = options?.graceMs ?? 2000
  const pollMs = options?.pollMs ?? 100

  const initial = verifyProcOwnership(identity, procRoot)
  if (initial.uncertain) {
    return { terminated: false, uncertain: true, reason: initial.reason }
  }
  if (!initial.alive || !initial.owned) {
    return { terminated: false, uncertain: false, reason: initial.reason }
  }

  const targetPgid = -Math.abs(identity.pgid)
  try {
    killFn(targetPgid, 'SIGTERM')
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ESRCH') {
      return { terminated: false, uncertain: false, reason: 'process_group_already_exited' }
    }
    const detail = err instanceof Error ? err.message : String(err)
    return { terminated: false, uncertain: true, reason: `sigterm_failed: ${detail}` }
  }

  const deadline = Date.now() + graceMs
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, pollMs))
    const check = verifyProcOwnership(identity, procRoot)
    if (check.uncertain) {
      return { terminated: false, uncertain: true, reason: check.reason }
    }
    if (!check.alive || !check.owned) {
      return { terminated: true, uncertain: false, reason: 'terminated_by_sigterm' }
    }
  }

  const beforeKill = verifyProcOwnership(identity, procRoot)
  if (beforeKill.uncertain) {
    return { terminated: false, uncertain: true, reason: beforeKill.reason }
  }
  if (!beforeKill.alive || !beforeKill.owned) {
    return { terminated: true, uncertain: false, reason: 'terminated_by_sigterm' }
  }

  try {
    killFn(targetPgid, 'SIGKILL')
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ESRCH') {
      return { terminated: true, uncertain: false, reason: 'terminated_before_sigkill' }
    }
    const detail = err instanceof Error ? err.message : String(err)
    return { terminated: false, uncertain: true, reason: `sigkill_failed: ${detail}` }
  }

  await new Promise((resolve) => setTimeout(resolve, Math.min(pollMs, 100)))
  const afterKill = verifyProcOwnership(identity, procRoot)
  if (afterKill.uncertain) {
    return { terminated: false, uncertain: true, reason: afterKill.reason }
  }
  if (afterKill.alive && afterKill.owned) {
    return { terminated: false, uncertain: true, reason: 'still_alive_after_sigkill' }
  }
  return { terminated: true, uncertain: false, reason: 'terminated_by_sigkill' }
}

export type MatchedProc = {
  pid: number
  startTicks: number
}

export type TaggedPidScan = {
  matched: MatchedProc[]
  pids: number[]
  scanComplete: boolean
  unreadableSameUidCount: number
  uncertain: boolean
  reason: string
}

/**
 * Scan `<procRoot>/<pid>/environ` for all same-UID processes carrying
 * `BENCH_QUEUE_JOB_ID=<jobId>`. Catches grandchildren even when GNU `timeout`
 * starts a new process group.
 * Tracks `unreadableSameUidCount` for EACCES/EPERM on same-UID PIDs so callers
 * never treat an incomplete observation as verified absence.
 */
export function findJobTaggedPids(
  jobId: string,
  options?: {
    procRoot?: string
    uid?: number
    selfPid?: number
    minStartTicks?: number
  },
): TaggedPidScan {
  const procRoot = options?.procRoot ?? '/proc'
  const targetUid = options?.uid ?? (typeof process.getuid === 'function' ? process.getuid() : 0)
  const selfPid = options?.selfPid ?? process.pid
  const minStartTicks = options?.minStartTicks
  const needle = `${BENCH_QUEUE_JOB_ID_ENV}=${jobId}`

  let entries: string[]
  try {
    entries = readdirSync(procRoot)
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    return {
      matched: [],
      pids: [],
      scanComplete: false,
      unreadableSameUidCount: 0,
      uncertain: true,
      reason: `proc_scan_failed: ${detail}`,
    }
  }

  const matched: MatchedProc[] = []
  let unreadableSameUidCount = 0

  for (const entry of entries) {
    if (!/^\d+$/.test(entry)) continue
    const pid = Number(entry)
    if (!Number.isSafeInteger(pid) || pid <= 0 || pid === selfPid) continue

    const pidDir = join(procRoot, entry)
    let st
    try {
      st = statSync(pidDir)
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code
      if (code === 'ENOENT' || code === 'ESRCH' || code === 'EACCES' || code === 'EPERM') {
        continue
      }
      const detail = err instanceof Error ? err.message : String(err)
      return {
        matched: [],
        pids: [],
        scanComplete: false,
        unreadableSameUidCount,
        uncertain: true,
        reason: `proc_stat_failed(${pid}): ${detail}`,
      }
    }
    if (st.uid !== targetUid) continue

    // When minStartTicks is provided (from the job's root ProcIdentity), any process that
    // started strictly before the job cannot be a descendant of this job (e.g. pre-existing
    // systemd/sshd/gpg-agent daemons whose /proc/<pid>/environ is non-dumpable).
    let preReadStartTicks: number | null | undefined
    if (minStartTicks !== undefined) {
      try {
        preReadStartTicks = readProcStartTicks(pid, procRoot)
      } catch (err) {
        const code = (err as NodeJS.ErrnoException).code
        if (code === 'EACCES' || code === 'EPERM') {
          unreadableSameUidCount += 1
          continue
        }
        const detail = err instanceof Error ? err.message : String(err)
        return {
          matched: [],
          pids: [],
          scanComplete: false,
          unreadableSameUidCount,
          uncertain: true,
          reason: `proc_stat_failed(${pid}): ${detail}`,
        }
      }
      if (preReadStartTicks === null || preReadStartTicks < minStartTicks) {
        continue
      }
    }

    let environRaw: string
    try {
      environRaw = readFileSync(join(pidDir, 'environ'), 'utf8')
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code
      if (code === 'ENOENT' || code === 'ESRCH') {
        continue
      }
      if (code === 'EACCES' || code === 'EPERM') {
        unreadableSameUidCount += 1
        continue
      }
      const detail = err instanceof Error ? err.message : String(err)
      return {
        matched: [],
        pids: [],
        scanComplete: false,
        unreadableSameUidCount,
        uncertain: true,
        reason: `proc_environ_failed(${pid}): ${detail}`,
      }
    }

    if (environRaw.split('\0').includes(needle)) {
      let startTicks: number | null
      if (preReadStartTicks !== undefined) {
        startTicks = preReadStartTicks
      } else {
        try {
          startTicks = readProcStartTicks(pid, procRoot)
        } catch (err) {
          const code = (err as NodeJS.ErrnoException).code
          if (code === 'EACCES' || code === 'EPERM') {
            unreadableSameUidCount += 1
            continue
          }
          const detail = err instanceof Error ? err.message : String(err)
          return {
            matched: [],
            pids: [],
            scanComplete: false,
            unreadableSameUidCount,
            uncertain: true,
            reason: `proc_stat_failed(${pid}): ${detail}`,
          }
        }
      }
      if (startTicks !== null) {
        matched.push({ pid, startTicks })
      }
    }
  }

  const scanComplete = unreadableSameUidCount === 0
  return {
    matched,
    pids: matched.map((m) => m.pid),
    scanComplete,
    unreadableSameUidCount,
    uncertain: !scanComplete,
    reason: scanComplete
      ? 'ok'
      : `proc_scan_incomplete: ${unreadableSameUidCount} same-UID process(es) had unreadable environ/stat`,
  }
}

/**
 * Terminate all processes belonging to a bench-queue job:
 * 1. Scans `/proc/<pid>/environ` for all same-UID processes carrying `BENCH_QUEUE_JOB_ID=<jobId>`.
 * 2. Re-verifies each matched PID's `startTicks` right before signaling to prevent PID-reuse kills.
 * 3. Sends SIGTERM to all matched PIDs plus verified `-pgid` (if `identity` matches `bootId` + `startTicks`).
 * 4. Polls up to `graceMs`, then sends SIGKILL to any remaining matched PIDs / verified `-pgid`.
 * 5. Re-scans `/proc` to confirm ZERO processes still carry `BENCH_QUEUE_JOB_ID=<jobId>` with `scanComplete === true`.
 * Returns `{ uncertain: true }` if any tagged process survives, signaling fails, or `/proc` scan is incomplete.
 */
export async function terminateJobProcesses(
  identity: ProcIdentity | null,
  jobId: string,
  options?: {
    procRoot?: string
    uid?: number
    selfPid?: number
    killFn?: (pid: number, signal: NodeJS.Signals) => void
    graceMs?: number
    pollMs?: number
  },
): Promise<TerminateResult> {
  const procRoot = options?.procRoot ?? '/proc'
  const killFn = options?.killFn ?? ((pid: number, signal: NodeJS.Signals) => process.kill(pid, signal))
  const graceMs = options?.graceMs ?? 2000
  const pollMs = options?.pollMs ?? 100
  const scanOpts = {
    procRoot,
    uid: options?.uid,
    selfPid: options?.selfPid,
    minStartTicks: identity?.startTicks,
  }

  const initialScan = findJobTaggedPids(jobId, scanOpts)
  if (initialScan.uncertain && initialScan.matched.length === 0) {
    return { terminated: false, uncertain: true, reason: initialScan.reason }
  }
  const initialIdentity = identity ? verifyProcOwnership(identity, procRoot) : null
  if (initialIdentity?.uncertain) {
    return { terminated: false, uncertain: true, reason: initialIdentity.reason }
  }

  const hasOwnedGroup = Boolean(identity && initialIdentity?.alive && initialIdentity?.owned)
  if (initialScan.matched.length === 0 && !hasOwnedGroup) {
    if (!initialScan.scanComplete) {
      return { terminated: false, uncertain: true, reason: initialScan.reason }
    }
    return {
      terminated: false,
      uncertain: false,
      reason: initialIdentity ? initialIdentity.reason : 'no_matching_processes',
    }
  }

  const sendSignalToTargets = (
    signal: NodeJS.Signals,
    groupActive: boolean,
    targets: MatchedProc[],
  ): string | null => {
    if (groupActive && identity) {
      try {
        killFn(-Math.abs(identity.pgid), signal)
      } catch (err) {
        const code = (err as NodeJS.ErrnoException).code
        if (code !== 'ESRCH') {
          const detail = err instanceof Error ? err.message : String(err)
          return `${signal.toLowerCase()}_pgid_failed: ${detail}`
        }
      }
    }
    for (const target of targets) {
      let currentTicks: number | null
      try {
        currentTicks = readProcStartTicks(target.pid, procRoot)
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err)
        return `${signal.toLowerCase()}_pid_${target.pid}_stat_failed: ${detail}`
      }
      if (currentTicks === null || currentTicks !== target.startTicks) {
        // Process exited or PID was reused between scan and signal; refuse to signal.
        continue
      }
      try {
        killFn(target.pid, signal)
      } catch (err) {
        const code = (err as NodeJS.ErrnoException).code
        if (code !== 'ESRCH') {
          const detail = err instanceof Error ? err.message : String(err)
          return `${signal.toLowerCase()}_pid_${target.pid}_failed: ${detail}`
        }
      }
    }
    return null
  }

  const termErr = sendSignalToTargets('SIGTERM', hasOwnedGroup, initialScan.matched)
  if (termErr) {
    return { terminated: false, uncertain: true, reason: termErr }
  }

  const deadline = Date.now() + graceMs
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, pollMs))
    const scan = findJobTaggedPids(jobId, scanOpts)
    const idCheck = identity ? verifyProcOwnership(identity, procRoot) : null
    if (idCheck?.uncertain) {
      return { terminated: false, uncertain: true, reason: idCheck.reason }
    }
    const groupStillAlive = Boolean(identity && idCheck?.alive && idCheck?.owned)
    if (scan.matched.length === 0 && !groupStillAlive) {
      if (!scan.scanComplete) {
        return { terminated: false, uncertain: true, reason: scan.reason }
      }
      return { terminated: true, uncertain: false, reason: 'terminated_by_sigterm' }
    }
  }

  const beforeKillScan = findJobTaggedPids(jobId, scanOpts)
  if (beforeKillScan.uncertain && beforeKillScan.matched.length === 0) {
    return { terminated: false, uncertain: true, reason: beforeKillScan.reason }
  }
  const beforeKillId = identity ? verifyProcOwnership(identity, procRoot) : null
  if (beforeKillId?.uncertain) {
    return { terminated: false, uncertain: true, reason: beforeKillId.reason }
  }
  const groupBeforeKill = Boolean(identity && beforeKillId?.alive && beforeKillId?.owned)
  if (beforeKillScan.matched.length === 0 && !groupBeforeKill) {
    if (!beforeKillScan.scanComplete) {
      return { terminated: false, uncertain: true, reason: beforeKillScan.reason }
    }
    return { terminated: true, uncertain: false, reason: 'terminated_by_sigterm' }
  }

  const killErr = sendSignalToTargets('SIGKILL', groupBeforeKill, beforeKillScan.matched)
  if (killErr) {
    return { terminated: false, uncertain: true, reason: killErr }
  }

  await new Promise((resolve) => setTimeout(resolve, Math.min(pollMs, 100)))
  const finalScan = findJobTaggedPids(jobId, scanOpts)
  if (!finalScan.scanComplete) {
    return { terminated: false, uncertain: true, reason: finalScan.reason }
  }
  const finalId = identity ? verifyProcOwnership(identity, procRoot) : null
  if (finalId?.uncertain) {
    return { terminated: false, uncertain: true, reason: finalId.reason }
  }
  if (finalScan.matched.length > 0) {
    return {
      terminated: false,
      uncertain: true,
      reason: `tagged_processes_survived_sigkill: [${finalScan.pids.join(', ')}]`,
    }
  }
  if (identity && finalId?.alive && finalId?.owned) {
    return { terminated: false, uncertain: true, reason: 'still_alive_after_sigkill' }
  }
  return { terminated: true, uncertain: false, reason: 'terminated_by_sigkill' }
}

/**
 * Crash-recovery helper for a job found in `running` state on `onOpen`.
 * Always scans `/proc` for `BENCH_QUEUE_JOB_ID=<jobId>` and terminates any surviving
 * processes; if `proc === null`, always marks cleanup `uncertain: true` so the queue
 * pauses rather than resuming without verified process ownership.
 */
export async function recoverRunningJobProcess(
  proc: ProcIdentity | null,
  jobId: string,
  options?: {
    procRoot?: string
    uid?: number
    selfPid?: number
    killFn?: (pid: number, signal: NodeJS.Signals) => void
    graceMs?: number
    pollMs?: number
  },
): Promise<{ uncertain: boolean; reason: string }> {
  const term = await terminateJobProcesses(proc, jobId, options)
  if (proc === null) {
    return {
      uncertain: true,
      reason: `Interrupted by restart before process identity was recorded (${term.reason})`,
    }
  }
  return {
    uncertain: term.uncertain,
    reason: `Interrupted by restart (${term.reason})`,
  }
}
