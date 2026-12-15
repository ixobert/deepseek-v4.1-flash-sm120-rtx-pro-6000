import { randomBytes } from 'node:crypto'
import { join } from 'node:path'
import { BACKGROUND_CONTEXT } from '@earendil-works/chord/context'
import type { Context } from '@earendil-works/chord/context'
import type { JsonValue } from '@earendil-works/chord/json'
import {
  defineDoc,
  defineExtension,
  defineTool,
  ROOT_CONVERSATION_ID,
} from '@earendil-works/pi-durable'
import type { CheckpointInfo, Tx } from '@earendil-works/pi-durable'
import { arr, int, num, obj, oneOf, opt, str } from '@earendil-works/pi-schema'
import type { Annotations, Schema } from '@earendil-works/pi-schema'
import {
  ensureRunnerWorktree,
  pinCommit,
  quarantineRunnerResults,
  unpinCommit,
  verifyCommit,
  verifyCycleProtocol,
} from './git-pin.ts'
import { recoverRunningJobProcess } from './proc-guard.ts'
import {
  cancelJob,
  clonePlain,
  createInitialQueueState,
  markJobQueued,
  markRunningJobsInterrupted,
  pauseQueue,
  reconcileSubmittingJobs,
  resumeQueue,
  selectNextQueuedJob,
  submitJob,
  summarizeQueue,
  trimFinishedJobs,
} from './queue.ts'
import {
  checkMatchingBuild,
  evaluatePreflight,
  executeJobInRunner,
  probeAdvisoryLock,
  runPassiveGpuPreflight,
} from './runner.ts'
import {
  CACHE_STATES,
  GB300_LOCK_PATH,
  JOB_KINDS,
  JOB_PHASES,
  JOB_WORKLOADS,
  MAX_CYCLE_SECONDS,
  MIN_CONTEXT_FLOOR_TOKENS,
  MIN_CYCLE_SECONDS,
} from './types.shared.ts'
import type {
  BenchJob,
  BenchJobResult,
  BenchQueueState,
  CacheState,
  GpuPreflightSnapshot,
  JobKind,
  JobPhase,
  JobWorkload,
  QueueStatusSummary,
} from './types.shared.ts'

type ExtensionHost = {
  projectRoot: string
  home: string
  harness(): {
    commit<T>(fn: (tx: Tx) => Promise<T>, ctx: Context): Promise<T>
  }
  resource<T>(key: string, create: () => T): T
  onOpen(
    cb: (opened: { defer(fn: () => void | Promise<void>): void }) => void | Promise<void>,
  ): void
  notice(message: string): void
}

type ActionCtx = {
  host: ExtensionHost
}

type BenchQueueRuntime = {
  draining: boolean
  drainPromise: Promise<void> | null
  generation: number
  activeAbort: AbortController | null
  activeJobId: string | null
}

function strEnum<const V extends readonly string[]>(
  values: V,
  options?: Annotations<V[number]>,
): Schema<V[number]> {
  return { ...oneOf(values, options), type: 'string' }
}

const checkpointEvery =
  (deltas: number) =>
  (_value: unknown, _ops: unknown, { deltasSinceBase }: CheckpointInfo) =>
    deltasSinceBase >= deltas

export const BenchQueueDoc = defineDoc<BenchQueueState>({
  kind: 'bench-queue.state',
  checkpointWhen: checkpointEvery(100),
  version: 1,
  scope: 'conversation',
  history: 'latest',
  fork: 'initial',
  initial: createInitialQueueState,
})

export const docs = [BenchQueueDoc]

export const pollActions = ['status']

export const actions = {
  async status(_args: JsonValue, ctx: ActionCtx): Promise<QueueStatusSummary> {
    return ctx.host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return clonePlain(summarizeQueue(state))
    }, BACKGROUND_CONTEXT)
  },
  async list(_args: JsonValue, ctx: ActionCtx): Promise<BenchJob[]> {
    return ctx.host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return clonePlain(state.jobs)
    }, BACKGROUND_CONTEXT)
  },
}

function formatJobSummaryLine(job: BenchJob): string {
  const shortCommit = job.commit.slice(0, 12)
  const suffix =
    job.result?.receiptFile
      ? ` receipt=${job.result.receiptFile}`
      : job.result?.reason
        ? ` reason=${job.result.reason}`
        : ''
  return `${job.id} [${job.status}] ${job.kind}/${job.phase}/${job.workload} @${shortCommit} by #${job.submittedBy} "${job.label}"${suffix}`
}

function formatStatusText(summary: QueueStatusSummary): string {
  const lines: string[] = [
    `bench-queue: ${summary.paused ? 'PAUSED' : 'ACTIVE'}`,
  ]
  if (summary.pauseReason) lines.push(`pauseReason: ${summary.pauseReason}`)
  if (summary.blockedReason) lines.push(`blockedReason: ${summary.blockedReason}`)
  lines.push(
    `queued: ${summary.queuedCount}/${summary.limits.maxQueuedTotal} (max ${summary.limits.maxQueuedPerSubmitter}/submitter)`,
  )
  if (summary.running) {
    lines.push(`running: ${formatJobSummaryLine(summary.running)}`)
  }
  if (summary.queued.length > 0) {
    lines.push('queue:')
    for (const j of summary.queued) lines.push(`  - ${formatJobSummaryLine(j)}`)
  }
  if (summary.recentFinished.length > 0) {
    lines.push('recent:')
    for (const j of summary.recentFinished.slice(0, 5)) {
      lines.push(`  - ${formatJobSummaryLine(j)}`)
    }
  }
  return lines.join('\n')
}

export default function benchQueueExtension(host: ExtensionHost) {
  const runtime = host.resource<BenchQueueRuntime>('bench-queue.runtime', () => ({
    draining: false,
    drainPromise: null,
    generation: 0,
    activeAbort: null,
    activeJobId: null,
  }))
  runtime.draining ??= false
  runtime.drainPromise ??= null
  runtime.generation ??= 0
  runtime.activeAbort ??= null
  runtime.activeJobId ??= null

  let closed = false
  const runnerDir = join(host.home, 'bench-runner')
  const canonicalResultsDir = join(host.projectRoot, 'results')

  async function drainQueue(myGeneration: number): Promise<void> {
    if (closed || runtime.draining || runtime.generation !== myGeneration) return
    runtime.draining = true
    try {
      while (!closed && runtime.generation === myGeneration) {
        const selection = await host.harness().commit(async (tx) => {
          const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
          const selected = selectNextQueuedJob(state)
          return clonePlain({
            nextJob: selected,
            lastBuilt: state.lastBuilt,
          })
        }, BACKGROUND_CONTEXT)

        const { nextJob, lastBuilt } = selection
        if (!nextJob) break

        // Verify matching build + binary digest BEFORE executing any phase: 'eval' job.
        if (nextJob.phase === 'eval') {
          const buildCheck = checkMatchingBuild(lastBuilt, nextJob.commit, runnerDir)
          if (!buildCheck.ok) {
            const failedJob = await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              const target = state.jobs.find((j) => j.id === nextJob.id && j.status === 'queued')
              if (!target) return null
              const now = Date.now()
              target.status = 'failed'
              target.startedAt = now
              target.finishedAt = now
              target.proc = null
              target.runToken = null
              target.result = {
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
                reason: buildCheck.reason,
                error: buildCheck.error,
              }
              trimFinishedJobs(state)
              return clonePlain(target)
            }, BACKGROUND_CONTEXT)

            if (failedJob) {
              await unpinCommit(host.projectRoot, failedJob.id, failedJob.commit)
              host.notice(
                `bench-queue job ${failedJob.id} failed (${buildCheck.reason}): ${buildCheck.error}`,
              )
            }
            continue
          }
        }

        // Passive GPU preflight and advisory lock check for non-build jobs.
        let preflightSnapshot: GpuPreflightSnapshot | null = null
        if (nextJob.phase !== 'build') {
          const lockFree = await probeAdvisoryLock(GB300_LOCK_PATH)
          if (!lockFree) {
            const reason = `GB300 advisory lock ${GB300_LOCK_PATH} is currently held by another process`
            await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              state.paused = true
              state.pauseReason = reason
              state.blockedReason = reason
            }, BACKGROUND_CONTEXT)
            host.notice(`bench-queue paused before ${nextJob.id}: ${reason}`)
            break
          }

          try {
            preflightSnapshot = await runPassiveGpuPreflight()
          } catch (err) {
            const detail = err instanceof Error ? err.message : String(err)
            const reason = `Passive GB300 preflight failed: ${detail}`
            await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              state.paused = true
              state.pauseReason = reason
              state.blockedReason = reason
            }, BACKGROUND_CONTEXT)
            host.notice(`bench-queue paused: ${reason}`)
            break
          }

          const check = evaluatePreflight(preflightSnapshot, nextJob.hbmBoundGib)
          if (!check.ok) {
            const reason = check.reason ?? 'GB300 preflight blocked'
            await host.harness().commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              state.lastPreflight = preflightSnapshot
              state.paused = true
              state.pauseReason = reason
              state.blockedReason = reason
            }, BACKGROUND_CONTEXT)
            host.notice(`bench-queue paused before ${nextJob.id}: ${reason}`)
            break
          }
        }

        if (closed || runtime.generation !== myGeneration) break

        // Transition job to running in durable state with a unique per-run fence token.
        const runToken = randomBytes(8).toString('hex')
        const claimed = await host.harness().commit(async (tx) => {
          const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
          if (state.paused) return null
          const target = state.jobs.find((j) => j.id === nextJob.id && j.status === 'queued')
          if (!target) return null
          target.status = 'running'
          target.startedAt = Date.now()
          target.preflight = preflightSnapshot
          target.cancelRequested = false
          target.runToken = runToken
          if (preflightSnapshot) state.lastPreflight = preflightSnapshot
          state.blockedReason = null
          return clonePlain(target)
        }, BACKGROUND_CONTEXT)

        if (!claimed) continue

        // If closed or reloaded while awaiting the claim commit (nothing spawned yet),
        // revert the claimed job back to queued (fenced by runToken) and exit drain cleanly.
        if (closed || runtime.generation !== myGeneration) {
          await host.harness().commit(async (tx) => {
            const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
            const target = state.jobs.find(
              (j) => j.id === claimed.id && j.status === 'running' && j.runToken === runToken,
            )
            if (!target) return
            target.status = 'queued'
            target.startedAt = null
            target.runToken = null
            target.preflight = null
            target.cancelRequested = false
          }, BACKGROUND_CONTEXT)
          break
        }

        const abortController = new AbortController()
        runtime.activeAbort = abortController
        runtime.activeJobId = claimed.id

        let jobResult: BenchJobResult
        try {
          if (abortController.signal.aborted) {
            jobResult = {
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
          } else {
            await ensureRunnerWorktree(
              host.projectRoot,
              runnerDir,
              claimed.commit,
              canonicalResultsDir,
            )
            if (abortController.signal.aborted) {
              jobResult = {
                authoritativeOutcome: 'failed',
                exitCode: null,
                exitSignal: null,
                timedOut: false,
                durationMs: claimed.startedAt ? Math.max(0, Date.now() - claimed.startedAt) : 0,
                receiptFile: null,
                receiptSha256: null,
                logFile: null,
                logSha256: null,
                sidecarFile: null,
                binarySha256: null,
                reason: 'cancelled',
              }
            } else {
              jobResult = await executeJobInRunner({
                job: claimed,
                runnerDir,
                canonicalResultsDir,
                lockPath: GB300_LOCK_PATH,
                signal: abortController.signal,
                onProcStarted: async (proc) => {
                  await host.harness().commit(async (tx) => {
                    const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
                    const running = state.jobs.find(
                      (j) => j.id === claimed.id && j.status === 'running' && j.runToken === runToken,
                    )
                    if (running) running.proc = proc
                  }, BACKGROUND_CONTEXT)
                },
              })
            }
          }
        } catch (err) {
          const detail = err instanceof Error ? err.message : String(err)
          jobResult = {
            authoritativeOutcome: 'failed',
            exitCode: null,
            exitSignal: null,
            timedOut: false,
            durationMs: claimed.startedAt ? Math.max(0, Date.now() - claimed.startedAt) : 0,
            receiptFile: null,
            receiptSha256: null,
            logFile: null,
            logSha256: null,
            sidecarFile: null,
            binarySha256: null,
            reason: 'runner_error',
            error: detail,
          }
        } finally {
          if (runtime.activeAbort === abortController) {
            runtime.activeAbort = null
            runtime.activeJobId = null
          }
        }

        // Fence terminal state write by runToken so a stale drain can never overwrite interrupted_by_restart.
        const finishedJob = await host.harness().commit(async (tx) => {
          const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
          const target = state.jobs.find(
            (j) => j.id === claimed.id && j.status === 'running' && j.runToken === runToken,
          )
          if (!target) return null
          // When cleanup is uncertain, preserve proc/runToken/pinRef ownership evidence until resolved.
          if (!jobResult.cleanupUncertain) {
            target.proc = null
            target.runToken = null
          }
          target.finishedAt = Date.now()
          target.result = jobResult

          if (target.cancelRequested || abortController.signal.aborted) {
            target.status = 'cancelled'
          } else {
            target.status = jobResult.authoritativeOutcome
          }

          // Update lastBuilt only on completed build/combined jobs with a verified binary digest.
          if (
            target.status === 'complete' &&
            (target.phase === 'build' || target.phase === 'combined') &&
            jobResult.authoritativeOutcome === 'complete' &&
            jobResult.binarySha256 !== null
          ) {
            state.lastBuilt = {
              commit: target.commit,
              binarySha256: jobResult.binarySha256,
              builtAt: target.finishedAt,
            }
          }

          if (jobResult.reason === 'publication_error') {
            state.paused = true
            state.pauseReason = `Paused: artifact publication failed for ${claimed.id} (${jobResult.error ?? 'unknown error'}); inspect runner results before resuming`
          } else if (jobResult.cleanupUncertain) {
            state.paused = true
            state.pauseReason = `Paused: uncertain process cleanup for ${claimed.id} (${jobResult.cleanupUncertainReason ?? 'unknown'}); inspect GB300 before resuming`
          }

          trimFinishedJobs(state)
          return clonePlain(target)
        }, BACKGROUND_CONTEXT)

        // Only unpin after process cleanup is confirmed and fenced terminal state commit succeeded.
        if (finishedJob) {
          if (!jobResult.cleanupUncertain) {
            await unpinCommit(host.projectRoot, finishedJob.id, finishedJob.commit)
          }

          const summaryMsg = [
            `bench-queue job ${finishedJob.id} finished: ${finishedJob.status}`,
            `kind=${finishedJob.kind}/${finishedJob.phase}/${finishedJob.workload} commit=${finishedJob.commit.slice(0, 12)}`,
            finishedJob.result?.receiptFile
              ? `receipt=results/${finishedJob.result.receiptFile}`
              : 'receipt=none',
            finishedJob.result?.sidecarFile
              ? `sidecar=results/${finishedJob.result.sidecarFile}`
              : null,
            finishedJob.result?.logFile ? `log=results/${finishedJob.result.logFile}` : null,
            finishedJob.result?.reason ? `reason=${finishedJob.result.reason}` : null,
          ]
            .filter(Boolean)
            .join(' | ')

          host.notice(summaryMsg)
        }
      }
    } finally {
      runtime.draining = false
    }
  }

  function scheduleDrain(myGeneration: number): void {
    if (closed || runtime.draining || runtime.generation !== myGeneration) return
    const p = drainQueue(myGeneration).finally(() => {
      if (runtime.drainPromise === p) {
        runtime.drainPromise = null
      }
    })
    runtime.drainPromise = p
  }

  host.onOpen(async (opened) => {
    closed = false
    runtime.generation += 1
    const myGeneration = runtime.generation

    opened.defer(async () => {
      closed = true
      runtime.activeAbort?.abort()
      if (runtime.drainPromise) {
        await runtime.drainPromise
      }
    })

    // Wait for any prior reload's drain to settle before running crash recovery.
    if (runtime.drainPromise) {
      runtime.activeAbort?.abort()
      await runtime.drainPromise
    }
    if (closed || runtime.generation !== myGeneration) return

    // 1. Reconcile any leftover 'submitting' jobs whose git ref pin did not finish.
    const stuckSubmitting = await host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      const reconciled = reconcileSubmittingJobs(state, Date.now())
      if (reconciled.length > 0) trimFinishedJobs(state)
      return clonePlain(reconciled)
    }, BACKGROUND_CONTEXT)
    for (const job of stuckSubmitting) {
      await unpinCommit(host.projectRoot, job.id, job.commit)
      host.notice(
        `bench-queue job ${job.id} marked failed (incomplete_submission) during startup reconciliation.`,
      )
    }

    // 2. Crash recovery: inspect any job left in `running` state before this open.
    const runningJobs = await host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return clonePlain(state.jobs.filter((j) => j.status === 'running'))
    }, BACKGROUND_CONTEXT)

    if (runningJobs.length > 0) {
      const details = new Map<string, { uncertain: boolean; reason: string }>()
      for (const job of runningJobs) {
        details.set(job.id, await recoverRunningJobProcess(job.proc, job.id))
      }

      const interrupted = await host.harness().commit(async (tx) => {
        const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
        const list = markRunningJobsInterrupted(state, Date.now(), details)
        trimFinishedJobs(state)
        return clonePlain(list)
      }, BACKGROUND_CONTEXT)

      // Quarantine any uncollected receipts/logs left behind in the runner worktree.
      quarantineRunnerResults(runnerDir, canonicalResultsDir)

      for (const job of interrupted) {
        const detail = details.get(job.id)
        if (!detail?.uncertain) {
          await unpinCommit(host.projectRoot, job.id, job.commit)
        }
        host.notice(
          `bench-queue job ${job.id} marked failed (interrupted_by_restart) after host restart; not retried automatically.`,
        )
      }
    } else {
      // Quarantine any stray uncollected receipts/logs from a previous crash even if no job is marked running.
      quarantineRunnerResults(runnerDir, canonicalResultsDir)
    }

    if (closed || runtime.generation !== myGeneration) return

    // Never auto-drain while paused (default initial state is paused: true).
    const isPaused = await host.harness().commit(async (tx) => {
      const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
      return state.paused
    }, BACKGROUND_CONTEXT)
    if (!isPaused) {
      scheduleDrain(myGeneration)
    }
  })

  return defineExtension({
    name: 'bench-queue',
    tools: [
      defineTool({
        name: 'bench_queue',
        description:
          'Serialized GB300 benchmark/correctness/profile queue (<=300s bounded cycles, zero LLM tokens per job). Actions: submit, status, list, cancel, pause, resume.',
        parameters: obj({
          action: strEnum(['submit', 'status', 'list', 'cancel', 'pause', 'resume']),
          kind: opt(strEnum(JOB_KINDS)),
          phase: opt(strEnum(JOB_PHASES)),
          workload: opt(strEnum(JOB_WORKLOADS)),
          commit: opt(str()),
          baseCommit: opt(str()),
          label: opt(str()),
          expectedSeconds: opt(int({ minimum: MIN_CYCLE_SECONDS, maximum: MAX_CYCLE_SECONDS })),
          hbmBoundGib: opt(num({ minimum: 0, maximum: 256 })),
          concurrencies: opt(arr(int({ minimum: 1, maximum: 8 }))),
          maxOutputTokens: opt(int({ minimum: 1, maximum: 4096 })),
          cacheState: opt(strEnum(CACHE_STATES)),
          contextFloorTokens: opt(int({ minimum: MIN_CONTEXT_FLOOR_TOKENS })),
          unmeasured: opt(arr(str())),
          jobId: opt(str()),
          reason: opt(str()),
        }),
        execute: async (args, api, ctx) => {
          if (args.action === 'status') {
            const summary = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              return clonePlain(summarizeQueue(state))
            }, ctx)
            return { output: [{ type: 'text', text: formatStatusText(summary) }] }
          }

          if (args.action === 'list') {
            const jobs = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              return clonePlain(state.jobs)
            }, ctx)
            const text =
              jobs.length === 0
                ? 'bench-queue: no jobs recorded.'
                : jobs.map(formatJobSummaryLine).join('\n')
            return { output: [{ type: 'text', text }] }
          }

          if (args.action === 'pause') {
            const summary = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              pauseQueue(state, args.reason)
              return clonePlain(summarizeQueue(state))
            }, ctx)
            return { output: [{ type: 'text', text: formatStatusText(summary) }] }
          }

          if (args.action === 'resume') {
            const summary = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              resumeQueue(state)
              return clonePlain(summarizeQueue(state))
            }, ctx)
            scheduleDrain(runtime.generation)
            return { output: [{ type: 'text', text: formatStatusText(summary) }] }
          }

          if (args.action === 'cancel') {
            if (!args.jobId) throw new Error('jobId is required for cancel')
            const { job, wasRunning } = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              return clonePlain(cancelJob(state, args.jobId!))
            }, ctx)

            if (wasRunning) {
              if (runtime.activeJobId === job.id && runtime.activeAbort) {
                runtime.activeAbort.abort()
              }
              return {
                output: [
                  {
                    type: 'text',
                    text: `Cancel requested for running job ${formatJobSummaryLine(job)} (will finalize and unpin after process cleanup completes)`,
                  },
                ],
              }
            }

            await unpinCommit(host.projectRoot, job.id, job.commit)
            return {
              output: [{ type: 'text', text: `Cancelled ${formatJobSummaryLine(job)}` }],
            }
          }

          // action === 'submit'
          if (!args.kind) throw new Error('kind is required for submit')
          if (!args.commit) throw new Error('commit (40-hex SHA) is required for submit')
          if (!args.label) throw new Error('label is required for submit')

          const verifiedCommit = await verifyCommit(host.projectRoot, args.commit)
          await verifyCycleProtocol(host.projectRoot, verifiedCommit)
          const verifiedBase = args.baseCommit
            ? await verifyCommit(host.projectRoot, args.baseCommit)
            : null

          // Step 1: Commit job in 'submitting' state (not runnable until git pin succeeds).
          const submitting = await api.commit(async (tx) => {
            const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
            const job = submitJob(state, {
              kind: args.kind as JobKind,
              phase: args.phase as JobPhase | undefined,
              workload: args.workload as JobWorkload | undefined,
              commit: verifiedCommit,
              baseCommit: verifiedBase,
              label: args.label!,
              submittedBy: api.conversationId,
              expectedSeconds: args.expectedSeconds,
              hbmBoundGib: args.hbmBoundGib,
              concurrencies: args.concurrencies,
              maxOutputTokens: args.maxOutputTokens,
              cacheState: args.cacheState as CacheState | undefined,
              contextFloorTokens: args.contextFloorTokens,
              unmeasured: args.unmeasured,
            })
            return clonePlain(job)
          }, ctx)

          // Step 2: Atomically create & verify git ref pin; roll back on failure.
          let pinCreated = false
          try {
            await pinCommit(host.projectRoot, submitting.id, submitting.commit)
            pinCreated = true
          } catch (err) {
            await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              const target = state.jobs.find((j) => j.id === submitting.id && j.status === 'submitting')
              if (target) {
                target.status = 'failed'
                target.finishedAt = Date.now()
                target.result = {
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
                  error: err instanceof Error ? err.message : String(err),
                }
                trimFinishedJobs(state)
              }
            }, ctx)
            if (pinCreated) {
              await unpinCommit(host.projectRoot, submitting.id, submitting.commit)
            }
            throw err
          }

          // Step 3: Transition 'submitting' -> 'queued' now that the pin is verified.
          let queued: { job: BenchJob; paused: boolean }
          try {
            queued = await api.commit(async (tx) => {
              const state = await tx.doc(BenchQueueDoc, ROOT_CONVERSATION_ID)
              const job = markJobQueued(state, submitting.id)
              return clonePlain({ job, paused: state.paused })
            }, ctx)
          } catch (err) {
            if (pinCreated) {
              await unpinCommit(host.projectRoot, submitting.id, submitting.commit)
            }
            throw err
          }

          if (!queued.paused) {
            scheduleDrain(runtime.generation)
          }

          const note = queued.paused
            ? ' (queue is currently PAUSED; job will wait until resumed)'
            : ''
          return {
            output: [
              {
                type: 'text',
                text: `Queued ${formatJobSummaryLine(queued.job)}${note}`,
              },
            ],
          }
        },
      }),
    ],
  })
}
