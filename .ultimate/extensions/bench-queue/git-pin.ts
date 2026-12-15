import { execFile as execFileCb } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import {
  closeSync,
  copyFileSync,
  existsSync,
  fsyncSync,
  linkSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  rmSync,
  unlinkSync,
  writeSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import { promisify } from 'node:util'
import { normalizeHexSha40 } from './queue.ts'

const execFile = promisify(execFileCb)

const GIT_TIMEOUT_MS = 30_000
const SETUP_TIMEOUT_MS = 120_000
const SAFE_JOB_ID = /^[a-z0-9-]+$/

function assertSafeJobId(jobId: string): void {
  if (!SAFE_JOB_ID.test(jobId)) {
    throw new Error(`Invalid jobId for git ref: ${jobId}`)
  }
}

async function runGit(args: string[], timeoutMs: number = GIT_TIMEOUT_MS): Promise<string> {
  const { stdout } = await execFile('git', args, {
    timeout: timeoutMs,
    maxBuffer: 4 * 1024 * 1024,
  })
  return stdout.trim()
}

/**
 * Atomically write `data` to `targetPath` without ever overwriting an existing file.
 * Uses a unique temp file in the same directory + POSIX `link(2)` (which fails with
 * EEXIST if `targetPath` already exists) + cleanup of the temp file.
 */
export function writeFileAtomicNoClobber(
  targetPath: string,
  data: Buffer,
): { written: boolean; existed: boolean } {
  if (existsSync(targetPath)) {
    return { written: false, existed: true }
  }
  const tmpPath = `${targetPath}.tmp.${process.pid}.${randomBytes(6).toString('hex')}`
  let fd: number | null = null
  try {
    fd = openSync(tmpPath, 'wx', 0o644)
    let offset = 0
    while (offset < data.length) {
      offset += writeSync(fd, data, offset, data.length - offset)
    }
    fsyncSync(fd)
    closeSync(fd)
    fd = null
    linkSync(tmpPath, targetPath)
    return { written: true, existed: false }
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'EEXIST') {
      return { written: false, existed: true }
    }
    throw err
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd)
      } catch {
        // ignore
      }
    }
    try {
      if (existsSync(tmpPath)) unlinkSync(tmpPath)
    } catch {
      // ignore
    }
  }
}

export async function verifyCommit(projectRoot: string, sha: string): Promise<string> {
  const normalized = normalizeHexSha40(sha, 'commit')
  let resolved: string
  try {
    resolved = await runGit(['-C', projectRoot, 'rev-parse', '--verify', `${normalized}^{commit}`])
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    throw new Error(`Commit ${normalized} not found in ${projectRoot}: ${detail}`)
  }
  return normalizeHexSha40(resolved, 'resolved commit')
}

export async function verifyCycleProtocol(projectRoot: string, commit: string): Promise<void> {
  const normalized = normalizeHexSha40(commit, 'commit')
  let script: string
  try {
    script = await runGit(['-C', projectRoot, 'show', `${normalized}:scripts/run_test_cycle.sh`])
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err)
    throw new Error(
      `Commit ${normalized} is missing scripts/run_test_cycle.sh (${detail})`,
    )
  }
  const missing: string[] = []
  if (!script.includes('emit_fallback_receipt')) missing.push('emit_fallback_receipt')
  if (!script.includes('EXTRA_BENCH_ARGS')) missing.push('EXTRA_BENCH_ARGS')
  if (missing.length > 0) {
    throw new Error(
      `Commit ${normalized} has an incompatible scripts/run_test_cycle.sh (missing: ${missing.join(', ')}); rebase onto a commit with the bounded fallback-receipt cycle protocol`,
    )
  }
}

export async function pinCommit(
  projectRoot: string,
  jobId: string,
  commit: string,
): Promise<string> {
  assertSafeJobId(jobId)
  const normalized = normalizeHexSha40(commit, 'commit')
  const refName = `refs/bench-queue/${jobId}`
  // Create-only compare-and-set: empty oldvalue requires the ref to not already exist.
  await runGit(['-C', projectRoot, 'update-ref', refName, normalized, ''])
  const verified = await runGit(['-C', projectRoot, 'rev-parse', '--verify', refName])
  if (normalizeHexSha40(verified, 'pinned ref') !== normalized) {
    throw new Error(`Git ref ${refName} verification mismatch: expected ${normalized}, got ${verified}`)
  }
  return refName
}

export async function unpinCommit(
  projectRoot: string,
  jobId: string,
  expectedCommit: string,
): Promise<void> {
  assertSafeJobId(jobId)
  const normalized = normalizeHexSha40(expectedCommit, 'commit')
  const refName = `refs/bench-queue/${jobId}`
  try {
    // Compare-and-delete: only delete if ref still points to this job's commit.
    await runGit(['-C', projectRoot, 'update-ref', '-d', refName, normalized])
  } catch {
    // Best-effort cleanup; ref may already have been deleted or not yet created.
  }
}

function formatQuarantineStamp(now: number): string {
  const d = new Date(now)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}-${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}${pad(d.getUTCSeconds())}`
}

/**
 * Copy any uncollected `cycle-*.json` or `bench-queue-*.log` files from `runnerDir/results/`
 * into `canonicalResultsDir` using atomic no-clobber `quarantine-<stamp>-<name>` naming
 * BEFORE any `git clean -fdx` or crash-recovery cleanup.
 */
export function quarantineRunnerResults(
  runnerDir: string,
  canonicalResultsDir: string,
  now: number = Date.now(),
): string[] {
  const runnerResultsDir = join(runnerDir, 'results')
  if (!existsSync(runnerResultsDir)) return []

  const entries = readdirSync(runnerResultsDir).filter(
    (entry) =>
      (entry.startsWith('cycle-') && entry.endsWith('.json')) ||
      (entry.startsWith('bench-queue-') && entry.endsWith('.log')),
  )
  if (entries.length === 0) return []

  mkdirSync(canonicalResultsDir, { recursive: true })
  const stamp = formatQuarantineStamp(now)
  const quarantined: string[] = []

  for (const entry of entries) {
    const srcPath = join(runnerResultsDir, entry)
    const rawBytes = readFileSync(srcPath)
    let targetName = `quarantine-${stamp}-${entry}`
    let targetPath = join(canonicalResultsDir, targetName)
    const first = writeFileAtomicNoClobber(targetPath, rawBytes)
    if (!first.written) {
      const existing = readFileSync(targetPath)
      if (!existing.equals(rawBytes)) {
        targetName = `quarantine-${stamp}-${randomBytes(4).toString('hex')}-${entry}`
        targetPath = join(canonicalResultsDir, targetName)
        writeFileAtomicNoClobber(targetPath, rawBytes)
      }
    }
    quarantined.push(targetName)
  }

  return quarantined
}

function syncCargoLock(projectRoot: string, runnerDir: string): void {
  const srcLock = join(projectRoot, 'Cargo.lock')
  if (existsSync(srcLock)) {
    copyFileSync(srcLock, join(runnerDir, 'Cargo.lock'))
  }
}

export async function ensureRunnerWorktree(
  projectRoot: string,
  runnerDir: string,
  commit: string,
  canonicalResultsDir?: string,
): Promise<void> {
  const normalized = normalizeHexSha40(commit, 'commit')
  const gitMarker = join(runnerDir, '.git')

  if (!existsSync(gitMarker)) {
    mkdirSync(dirname(runnerDir), { recursive: true })
    // Prune stale worktree metadata in case a previous runner directory was removed manually.
    try {
      await runGit(['-C', projectRoot, 'worktree', 'prune'])
    } catch {
      // Non-fatal
    }
    await runGit(['-C', projectRoot, 'worktree', 'add', '--detach', runnerDir, normalized], 60_000)
    await runWorktreeSetupIfPresent(projectRoot, runnerDir)
    syncCargoLock(projectRoot, runnerDir)
    return
  }

  // Quarantine any uncollected receipts/logs before cleaning the runner worktree.
  if (canonicalResultsDir) {
    quarantineRunnerResults(runnerDir, canonicalResultsDir)
  }

  await runGit(['-C', runnerDir, 'reset', '--hard'])
  // Preserve runner's target/, models/, results/, and Cargo.lock across runs while removing stale untracked artifacts.
  await runGit([
    '-C',
    runnerDir,
    'clean',
    '-fdx',
    '-e',
    'target',
    '-e',
    'models',
    '-e',
    'results',
    '-e',
    'Cargo.lock',
  ])
  await runGit(['-C', runnerDir, 'checkout', '--detach', normalized])

  const modelLink = join(runnerDir, 'models', 'deepseek-4.1-flash-1017')
  if (!existsSync(modelLink)) {
    await runWorktreeSetupIfPresent(projectRoot, runnerDir)
  }
  syncCargoLock(projectRoot, runnerDir)
}

async function runWorktreeSetupIfPresent(projectRoot: string, runnerDir: string): Promise<void> {
  const setupScript = join(runnerDir, '.ultimate', 'worktree-setup.sh')
  if (!existsSync(setupScript)) return
  await execFile('sh', ['-e', '.ultimate/worktree-setup.sh'], {
    cwd: runnerDir,
    timeout: SETUP_TIMEOUT_MS,
    maxBuffer: 4 * 1024 * 1024,
    env: {
      ...process.env,
      ULTIMATE_SOURCE: projectRoot,
    },
  })
}

export function cleanupRunnerResults(runnerDir: string): void {
  const resultsDir = join(runnerDir, 'results')
  if (!existsSync(resultsDir)) return
  for (const entry of readdirSync(resultsDir)) {
    if (
      (entry.startsWith('cycle-') && entry.endsWith('.json')) ||
      entry === 'latest.md' ||
      entry.startsWith('bench-queue-')
    ) {
      rmSync(join(resultsDir, entry), { force: true })
    }
  }
}
