export const INITIAL_WORKSPACE_FILES: Record<string, string> = {
  "/workspace/package.json": JSON.stringify(
    {
      name: "chronoflow",
      version: "0.4.0",
      type: "module",
      scripts: {
        test: "bun test",
      },
    },
    null,
    2,
  ) + "\n",

  "/workspace/README.md": `# ChronoFlow

Deterministic discrete-event DAG task scheduler with duration expressions,
named resource pools, retry backoff, and execution tracing.

## Structure
- \`src/types.ts\` — Core data models and error types
- \`src/duration.ts\` — Duration parser/formatter and deterministic exponential backoff
- \`src/graph.ts\` — DAG validation, cycle detection, topological ordering, dependency queries
- \`src/policy.ts\` — Named resource pool quotas and priority scheduling helpers
- \`src/scheduler.ts\` — Discrete-event DAG execution engine
- \`src/index.ts\` — Public exports
- \`tests/scheduler.test.ts\` — Test suite

## Running Tests
\`\`\`bash
bun test
\`\`\`
`,

  "/workspace/src/types.ts": `export type TaskStatus =
  | "pending"
  | "running"
  | "succeeded"
  | "failed"
  | "skipped"
  | "cancelled";

export type FailureMode = "fail-fast" | "continue-independent";

export interface RetryPolicy {
  /** Maximum retry attempts after the initial attempt (0 = no retries). */
  maxRetries: number;
  /** Initial backoff delay in ms or duration string (e.g. "250ms", "1s500ms"). */
  initialDelay: number | string;
  /** Exponential multiplier applied per retry attempt (default 2). */
  multiplier?: number;
  /** Maximum backoff delay cap in ms or duration string (default "30s"). */
  maxDelay?: number | string;
  /** Deterministic jitter ratio in [0, 1] (default 0). */
  jitterRatio?: number;
  /** Deterministic seed for jitter (default 1). */
  jitterSeed?: number;
}

export interface TaskSpec {
  id: string;
  /** Simulated execution time per attempt in ms or duration string (e.g. "1s500ms"). */
  duration: number | string;
  /** Optional dependency task IDs that must succeed before this task starts. */
  dependsOn?: string[];
  /** Higher priority tasks are scheduled first when ready (default 0). */
  priority?: number;
  /** Named resource pool units required while executing (e.g. { gpu: 1, mem: 4 }). */
  resources?: Record<string, number>;
  /** Optional per-attempt timeout in ms or duration string. */
  timeout?: number | string;
  /** Optional retry configuration. */
  retry?: RetryPolicy;
  /**
   * Deterministic failure injection for simulation:
   * fail on the first N attempts (1..failFirstAttempts), succeed afterwards.
   * Use Infinity to always fail.
   */
  failFirstAttempts?: number;
}

export interface SchedulerOptions {
  /** Maximum concurrent running tasks across the whole DAG (default Infinity). */
  maxConcurrency?: number;
  /** Named resource pool capacities (e.g. { gpu: 2, cpu: 8 }). */
  resourcePools?: Record<string, number>;
  /** Failure propagation behavior (default "continue-independent"). */
  failureMode?: FailureMode;
}

export interface TaskRunRecord {
  id: string;
  status: TaskStatus;
  attempts: number;
  startedAt: number | null;
  endedAt: number | null;
  error?: string;
}

export interface TraceEvent {
  at: number;
  type: "start" | "retry_scheduled" | "succeed" | "fail" | "timeout" | "skip" | "cancel";
  taskId: string;
  attempt: number;
  detail?: string;
}

export interface RunSummary {
  tasks: Record<string, TaskRunRecord>;
  events: TraceEvent[];
  totalDurationMs: number;
  succeeded: number;
  failed: number;
  skipped: number;
  cancelled: number;
  maxConcurrencyUsed: number;
  poolPeakUsage: Record<string, number>;
}

export class GraphCycleError extends Error {
  readonly cycle: string[];
  constructor(cycle: string[]) {
    super(\`Dependency cycle detected: \${cycle.join(" -> ")}\`);
    this.name = "GraphCycleError";
    this.cycle = cycle;
  }
}

export class GraphValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "GraphValidationError";
  }
}
`,

  "/workspace/src/duration.ts": `import type { RetryPolicy } from "./types.ts";

const UNIT_MS: Record<string, number> = {
  d: 86_400_000,
  h: 3_600_000,
  m: 60_000,
  s: 1_000,
  ms: 1,
};

/**
 * Parse a duration expression into integer milliseconds.
 * Examples: "250ms", "5s", "1m30s", "2h15m10s500ms", "1d12h".
 */
export function parseDuration(input: number | string): number {
  if (typeof input === "number") {
    if (!Number.isFinite(input) || input < 0) {
      throw new Error(\`Invalid numeric duration: \${input}\`);
    }
    return Math.round(input);
  }

  const trimmed = input.trim();
  if (!trimmed) {
    throw new Error("Duration string cannot be empty");
  }

  // BUG: only matches a single value+unit pair; fails on compound strings like "1m30s" or "1h2m3s4ms".
  const match = /^(\\d+(?:\\.\\d+)?)(ms|d|h|m|s)$/.exec(trimmed);
  if (!match) {
    throw new Error(\`Invalid duration format: "\${input}"\`);
  }

  const value = Number(match[1]);
  const unit = match[2]!;
  return Math.round(value * UNIT_MS[unit]!);
}

/**
 * Format non-negative milliseconds into a canonical compact duration string.
 */
export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) {
    throw new Error(\`Invalid duration ms: \${ms}\`);
  }
  let rem = Math.round(ms);
  if (rem === 0) return "0ms";

  const order: Array<[string, number]> = [
    ["d", 86_400_000],
    ["h", 3_600_000],
    ["m", 60_000],
    ["s", 1_000],
    ["ms", 1],
  ];
  let out = "";
  for (const [unit, size] of order) {
    if (rem >= size) {
      const count = Math.floor(rem / size);
      rem -= count * size;
      out += \`\${count}\${unit}\`;
    }
  }
  return out;
}

/**
 * Deterministic PRNG mapping (seed, attempt) -> float in [0, 1).
 */
export function deterministicUnitFloat(seed: number, attempt: number): number {
  let x = (Math.imul(seed | 0, 0x9e3779b1) ^ Math.imul(attempt | 0, 0x85ebca77)) >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
}

/**
 * Compute retry backoff delay in integer ms for a 1-indexed retry attempt (attempt >= 1).
 * attempt = 1 should use initialDelay, attempt = 2 uses initialDelay * multiplier, etc.
 */
export function computeBackoffMs(policy: RetryPolicy, attempt: number): number {
  if (!Number.isInteger(attempt) || attempt < 1) {
    throw new Error(\`Retry attempt must be an integer >= 1, got \${attempt}\`);
  }
  const initialMs = parseDuration(policy.initialDelay);
  const multiplier = policy.multiplier ?? 2;
  const maxDelayMs = policy.maxDelay !== undefined ? parseDuration(policy.maxDelay) : 30_000;
  const jitterRatio = policy.jitterRatio ?? 0;
  const seed = policy.jitterSeed ?? 1;

  if (!Number.isFinite(multiplier) || multiplier < 1) {
    throw new Error(\`Backoff multiplier must be >= 1, got \${multiplier}\`);
  }
  if (!Number.isFinite(jitterRatio) || jitterRatio < 0 || jitterRatio > 1) {
    throw new Error(\`Backoff jitterRatio must be in [0, 1], got \${jitterRatio}\`);
  }

  // BUG 1: off-by-one exponent (uses attempt instead of attempt - 1)
  const raw = initialMs * Math.pow(multiplier, attempt);
  // BUG 2: applies jitter before capping and fails to clamp final result to [0, maxDelayMs]
  let delay = raw;
  if (jitterRatio > 0) {
    const u = deterministicUnitFloat(seed, attempt);
    const factor = 1 - jitterRatio + 2 * jitterRatio * u;
    delay = delay * factor;
  }
  return Math.round(delay);
}
`,

  "/workspace/src/graph.ts": `import { GraphCycleError, GraphValidationError, type TaskSpec } from "./types.ts";

/**
 * Validate a DAG of tasks and return task IDs in deterministic topological order.
 * Ties among ready tasks must be broken by: priority DESC, then id ASC.
 */
export function validateAndSortGraph(tasks: TaskSpec[]): string[] {
  const byId = new Map<string, TaskSpec>();
  for (const t of tasks) {
    if (!t.id || !t.id.trim()) {
      throw new GraphValidationError("Task id must be non-empty");
    }
    if (byId.has(t.id)) {
      throw new GraphValidationError(\`Duplicate task id: "\${t.id}"\`);
    }
    byId.set(t.id, t);
  }

  const dependents = new Map<string, string[]>();
  const inDegree = new Map<string, number>();

  for (const t of tasks) {
    dependents.set(t.id, []);
    inDegree.set(t.id, 0);
  }

  for (const t of tasks) {
    const seenDeps = new Set<string>();
    for (const dep of t.dependsOn ?? []) {
      if (!byId.has(dep)) {
        throw new GraphValidationError(\`Task "\${t.id}" depends on unknown task "\${dep}"\`);
      }
      if (dep === t.id) {
        throw new GraphCycleError([t.id, t.id]);
      }
      if (seenDeps.has(dep)) continue;
      seenDeps.add(dep);
      dependents.get(dep)!.push(t.id);
      inDegree.set(t.id, (inDegree.get(t.id) ?? 0) + 1);
    }
  }

  // BUG: plain FIFO queue depends on input array order instead of deterministic (priority DESC, id ASC).
  const ready: string[] = [];
  for (const t of tasks) {
    if (inDegree.get(t.id) === 0) {
      ready.push(t.id);
    }
  }

  const order: string[] = [];
  while (ready.length > 0) {
    const cur = ready.shift()!;
    order.push(cur);
    for (const next of dependents.get(cur) ?? []) {
      const deg = (inDegree.get(next) ?? 0) - 1;
      inDegree.set(next, deg);
      if (deg === 0) {
        ready.push(next);
      }
    }
  }

  if (order.length !== tasks.length) {
    // BUG: does not reconstruct the actual cycle path [A, B, ..., A]
    throw new GraphCycleError(["cycle"]);
  }

  return order;
}

/**
 * Find direct dependency map and reverse dependent map for validated tasks.
 */
export function buildAdjacency(tasks: TaskSpec[]): {
  byId: Map<string, TaskSpec>;
  depsOf: Map<string, string[]>;
  dependentsOf: Map<string, string[]>;
} {
  const byId = new Map<string, TaskSpec>();
  const depsOf = new Map<string, string[]>();
  const dependentsOf = new Map<string, string[]>();

  for (const t of tasks) {
    byId.set(t.id, t);
    depsOf.set(t.id, []);
    dependentsOf.set(t.id, []);
  }

  for (const t of tasks) {
    const seen = new Set<string>();
    for (const dep of t.dependsOn ?? []) {
      if (seen.has(dep)) continue;
      seen.add(dep);
      depsOf.get(t.id)!.push(dep);
      dependentsOf.get(dep)?.push(t.id);
    }
  }

  return { byId, depsOf, dependentsOf };
}
`,

  "/workspace/src/policy.ts": `import type { TaskSpec } from "./types.ts";

export class ResourcePoolManager {
  private readonly capacity: Map<string, number>;
  private readonly inUse: Map<string, number>;
  private readonly peakUsage: Map<string, number>;
  private readonly heldByTask: Map<string, Record<string, number>>;

  constructor(pools: Record<string, number> = {}) {
    this.capacity = new Map();
    this.inUse = new Map();
    this.peakUsage = new Map();
    this.heldByTask = new Map();

    for (const [name, cap] of Object.entries(pools)) {
      if (!Number.isFinite(cap) || cap < 0) {
        throw new Error(\`Invalid capacity for resource pool "\${name}": \${cap}\`);
      }
      this.capacity.set(name, cap);
      this.inUse.set(name, 0);
      this.peakUsage.set(name, 0);
    }
  }

  validateRequirements(taskId: string, requirements?: Record<string, number>): void {
    if (!requirements) return;
    for (const [pool, units] of Object.entries(requirements)) {
      if (!this.capacity.has(pool)) {
        throw new Error(\`Task "\${taskId}" requests unknown resource pool "\${pool}"\`);
      }
      if (!Number.isFinite(units) || units < 0) {
        throw new Error(\`Task "\${taskId}" requests invalid units (\${units}) from pool "\${pool}"\`);
      }
      const cap = this.capacity.get(pool)!;
      if (units > cap) {
        throw new Error(
          \`Task "\${taskId}" requests \${units} units of "\${pool}", exceeding pool capacity \${cap}\`,
        );
      }
    }
  }

  /**
   * Atomically acquire all required resource pool units for taskId.
   * Returns true if acquired, false if insufficient capacity is currently available.
   */
  tryAcquireAll(taskId: string, requirements?: Record<string, number>): boolean {
    if (!requirements || Object.keys(requirements).length === 0) {
      return true;
    }

    // BUG: mutates inUse greedily without rollback if a later pool fails, leaking resources!
    const acquired: Record<string, number> = {};
    for (const [pool, units] of Object.entries(requirements)) {
      const cap = this.capacity.get(pool) ?? 0;
      const used = this.inUse.get(pool) ?? 0;
      if (used + units > cap) {
        return false;
      }
      const next = used + units;
      this.inUse.set(pool, next);
      if (next > (this.peakUsage.get(pool) ?? 0)) {
        this.peakUsage.set(pool, next);
      }
      acquired[pool] = units;
    }

    this.heldByTask.set(taskId, acquired);
    return true;
  }

  /**
   * Release all pools currently held by taskId (must be idempotent).
   */
  releaseAll(taskId: string): void {
    const held = this.heldByTask.get(taskId);
    if (!held) return;
    for (const [pool, units] of Object.entries(held)) {
      const used = this.inUse.get(pool) ?? 0;
      this.inUse.set(pool, Math.max(0, used - units));
    }
    // BUG: forgets to delete taskId from heldByTask, so double-release subtracts twice!
  }

  getInUse(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of this.inUse.entries()) out[k] = v;
    return out;
  }

  getPeakUsage(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of this.peakUsage.entries()) out[k] = v;
    return out;
  }
}

/**
 * Compare two ready tasks for deterministic dispatch:
 * higher priority first, then lexicographically smaller id.
 */
export function compareReadyTasks(a: TaskSpec, b: TaskSpec): number {
  const pa = a.priority ?? 0;
  const pb = b.priority ?? 0;
  if (pa !== pb) return pb - pa;
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}
`,

  "/workspace/src/scheduler.ts": `import { computeBackoffMs, parseDuration } from "./duration.ts";
import { buildAdjacency, validateAndSortGraph } from "./graph.ts";
import { compareReadyTasks, ResourcePoolManager } from "./policy.ts";
import type {
  RunSummary,
  SchedulerOptions,
  TaskRunRecord,
  TaskSpec,
  TraceEvent,
} from "./types.ts";

interface ScheduledEvent {
  at: number;
  seq: number;
  kind: "complete" | "retry_ready";
  taskId: string;
  attempt: number;
  timedOut: boolean;
}

/**
 * Deterministically simulate execution of a task DAG with concurrency limits,
 * resource pools, timeouts, retries with backoff, and failure propagation.
 */
export function runSchedule(tasks: TaskSpec[], options: SchedulerOptions = {}): RunSummary {
  validateAndSortGraph(tasks);

  const maxConcurrency = options.maxConcurrency ?? Infinity;
  if (maxConcurrency !== Infinity && (!Number.isInteger(maxConcurrency) || maxConcurrency < 1)) {
    throw new Error(\`maxConcurrency must be an integer >= 1, got \${maxConcurrency}\`);
  }

  const pools = new ResourcePoolManager(options.resourcePools);
  for (const t of tasks) {
    pools.validateRequirements(t.id, t.resources);
  }

  const { byId, depsOf, dependentsOf } = buildAdjacency(tasks);

  const records = new Map<string, TaskRunRecord>();
  const readySet = new Set<string>();
  const waitingRetry = new Set<string>();
  const runningSet = new Set<string>();
  const events: TraceEvent[] = [];

  for (const t of tasks) {
    records.set(t.id, {
      id: t.id,
      status: "pending",
      attempts: 0,
      startedAt: null,
      endedAt: null,
    });
    if ((depsOf.get(t.id)?.length ?? 0) === 0) {
      readySet.add(t.id);
    }
  }

  let now = 0;
  let seq = 0;
  let maxConcurrencyUsed = 0;
  const eventQueue: ScheduledEvent[] = [];

  const pushEvent = (ev: Omit<ScheduledEvent, "seq">) => {
    eventQueue.push({ ...ev, seq: seq++ });
    eventQueue.sort((a, b) => (a.at !== b.at ? a.at - b.at : a.seq - b.seq));
  };

  const dispatchReady = () => {
    const candidates = Array.from(readySet)
      .map((id) => byId.get(id)!)
      .sort(compareReadyTasks);

    for (const task of candidates) {
      if (runningSet.size >= maxConcurrency) break;
      if (!pools.tryAcquireAll(task.id, task.resources)) continue;

      readySet.delete(task.id);
      runningSet.add(task.id);
      if (runningSet.size > maxConcurrencyUsed) {
        maxConcurrencyUsed = runningSet.size;
      }

      const rec = records.get(task.id)!;
      rec.attempts += 1;
      rec.status = "running";
      if (rec.startedAt === null) {
        rec.startedAt = now;
      }

      const attempt = rec.attempts;
      const execMs = parseDuration(task.duration);
      const timeoutMs = task.timeout !== undefined ? parseDuration(task.timeout) : Infinity;
      const timedOut = execMs > timeoutMs;
      const finishAt = now + (timedOut ? timeoutMs : execMs);

      events.push({ at: now, type: "start", taskId: task.id, attempt });
      pushEvent({
        at: finishAt,
        kind: "complete",
        taskId: task.id,
        attempt,
        timedOut,
      });
    }
  };

  dispatchReady();

  while (eventQueue.length > 0) {
    const nextTime = eventQueue[0]!.at;
    now = nextTime;

    const batch: ScheduledEvent[] = [];
    while (eventQueue.length > 0 && eventQueue[0]!.at === nextTime) {
      batch.push(eventQueue.shift()!);
    }

    for (const ev of batch) {
      const task = byId.get(ev.taskId)!;
      const rec = records.get(ev.taskId)!;

      if (ev.kind === "retry_ready") {
        if (waitingRetry.has(ev.taskId) && rec.status === "pending") {
          waitingRetry.delete(ev.taskId);
          readySet.add(ev.taskId);
        }
        continue;
      }

      if (!runningSet.has(ev.taskId)) continue;
      runningSet.delete(ev.taskId);
      pools.releaseAll(ev.taskId);

      const failBudget = task.failFirstAttempts ?? 0;
      const failedAttempt = ev.timedOut || ev.attempt <= failBudget;

      if (!failedAttempt) {
        rec.status = "succeeded";
        rec.endedAt = now;
        events.push({ at: now, type: "succeed", taskId: ev.taskId, attempt: ev.attempt });

        for (const depId of dependentsOf.get(ev.taskId) ?? []) {
          const depRec = records.get(depId)!;
          if (depRec.status !== "pending") continue;
          const allDone = (depsOf.get(depId) ?? []).every(
            (parentId) => records.get(parentId)!.status === "succeeded",
          );
          if (allDone) {
            readySet.add(depId);
          }
        }
      } else {
        const reason = ev.timedOut
          ? \`Task "\${ev.taskId}" timed out after \${parseDuration(task.timeout!)}ms\`
          : \`Task "\${ev.taskId}" failed on attempt \${ev.attempt}\`;

        events.push({
          at: now,
          type: ev.timedOut ? "timeout" : "fail",
          taskId: ev.taskId,
          attempt: ev.attempt,
          detail: reason,
        });

        const maxRetries = task.retry?.maxRetries ?? 0;
        if (ev.attempt <= maxRetries) {
          const delayMs = computeBackoffMs(task.retry!, ev.attempt);
          rec.status = "pending";
          waitingRetry.add(ev.taskId);
          events.push({
            at: now,
            type: "retry_scheduled",
            taskId: ev.taskId,
            attempt: ev.attempt + 1,
            detail: \`backoff=\${delayMs}ms\`,
          });
          pushEvent({
            at: now + delayMs,
            kind: "retry_ready",
            taskId: ev.taskId,
            attempt: ev.attempt + 1,
            timedOut: false,
          });
        } else {
          rec.status = "failed";
          rec.endedAt = now;
          rec.error = reason;
          // TODO: implement failure propagation for "continue-independent" (skip transitive dependents)
          // and "fail-fast" (cancel running & non-dependent pending tasks, skip transitive dependents).
        }
      }
    }

    dispatchReady();
  }

  let succeeded = 0;
  let failed = 0;
  let skipped = 0;
  let cancelled = 0;
  const tasksOut: Record<string, TaskRunRecord> = {};

  for (const [id, rec] of records.entries()) {
    tasksOut[id] = rec;
    if (rec.status === "succeeded") succeeded++;
    else if (rec.status === "failed") failed++;
    else if (rec.status === "skipped") skipped++;
    else if (rec.status === "cancelled") cancelled++;
  }

  return {
    tasks: tasksOut,
    events,
    totalDurationMs: now,
    succeeded,
    failed,
    skipped,
    cancelled,
    maxConcurrencyUsed,
    poolPeakUsage: pools.getPeakUsage(),
  };
}
`,

  "/workspace/src/index.ts": `export { computeBackoffMs, deterministicUnitFloat, formatDuration, parseDuration } from "./duration.ts";
export { buildAdjacency, validateAndSortGraph } from "./graph.ts";
export { compareReadyTasks, ResourcePoolManager } from "./policy.ts";
export { runSchedule } from "./scheduler.ts";
export {
  GraphCycleError,
  GraphValidationError,
  type FailureMode,
  type RetryPolicy,
  type RunSummary,
  type SchedulerOptions,
  type TaskRunRecord,
  type TaskSpec,
  type TaskStatus,
  type TraceEvent,
} from "./types.ts";
`,

  "/workspace/tests/scheduler.test.ts": `import { describe, expect, test } from "bun:test";
import {
  computeBackoffMs,
  formatDuration,
  GraphCycleError,
  parseDuration,
  ResourcePoolManager,
  runSchedule,
  validateAndSortGraph,
  type TaskSpec,
} from "../src/index.ts";

describe("duration utilities", () => {
  test("parses single-unit durations", () => {
    expect(parseDuration("250ms")).toBe(250);
    expect(parseDuration("5s")).toBe(5000);
    expect(parseDuration("2m")).toBe(120000);
    expect(parseDuration("1h")).toBe(3600000);
  });

  test("parses compound durations in strictly descending unit order", () => {
    expect(parseDuration("1m30s")).toBe(90000);
    expect(parseDuration("1h2m3s4ms")).toBe(3723004);
    expect(parseDuration("1d12h")).toBe(129600000);
    expect(() => parseDuration("30s1m")).toThrow();
    expect(() => parseDuration("1s2s")).toThrow();
  });

  test("formats durations canonically", () => {
    expect(formatDuration(0)).toBe("0ms");
    expect(formatDuration(90500)).toBe("1m30s500ms");
  });

  test("computes exponential backoff with 1-indexed attempt and maxDelay cap", () => {
    const policy = { maxRetries: 4, initialDelay: "100ms", multiplier: 2, maxDelay: "350ms" };
    expect(computeBackoffMs(policy, 1)).toBe(100);
    expect(computeBackoffMs(policy, 2)).toBe(200);
    expect(computeBackoffMs(policy, 3)).toBe(350);
    expect(computeBackoffMs(policy, 4)).toBe(350);
  });
});

describe("graph validation & topological sort", () => {
  test("breaks ties deterministically by priority desc then id asc", () => {
    const tasks: TaskSpec[] = [
      { id: "zeta", duration: 10, priority: 1 },
      { id: "alpha", duration: 10, priority: 1 },
      { id: "urgent", duration: 10, priority: 5 },
      { id: "child", duration: 10, priority: 3, dependsOn: ["alpha"] },
    ];
    expect(validateAndSortGraph(tasks)).toEqual(["urgent", "alpha", "child", "zeta"]);
  });

  test("reports exact cycle path on circular dependencies", () => {
    const tasks: TaskSpec[] = [
      { id: "a", duration: 10, dependsOn: ["c"] },
      { id: "b", duration: 10, dependsOn: ["a"] },
      { id: "c", duration: 10, dependsOn: ["b"] },
    ];
    let caught: unknown;
    try {
      validateAndSortGraph(tasks);
    } catch (e) {
      caught = e;
    }
    expect(caught instanceof GraphCycleError).toBe(true);
    const cycle = (caught as GraphCycleError).cycle;
    expect(cycle.length).toBe(4);
    expect(cycle[0]).toBe(cycle[cycle.length - 1]);
  });
});

describe("resource pool manager", () => {
  test("tryAcquireAll rolls back atomically on partial failure and releaseAll is idempotent", () => {
    const mgr = new ResourcePoolManager({ gpu: 2, mem: 4 });
    expect(mgr.tryAcquireAll("t1", { gpu: 1, mem: 3 })).toBe(true);
    // t2 fits gpu (1+1<=2) but exceeds mem (3+2>4); must NOT leak gpu!
    expect(mgr.tryAcquireAll("t2", { gpu: 1, mem: 2 })).toBe(false);
    expect(mgr.getInUse()).toEqual({ gpu: 1, mem: 3 });

    // Double release must not underflow or corrupt subsequent acquisitions
    mgr.releaseAll("t1");
    mgr.releaseAll("t1");
    expect(mgr.getInUse()).toEqual({ gpu: 0, mem: 0 });
    expect(mgr.tryAcquireAll("t3", { gpu: 2, mem: 4 })).toBe(true);
    expect(mgr.getInUse()).toEqual({ gpu: 2, mem: 4 });
  });
});

describe("scheduler core", () => {
  test("runs a simple diamond DAG respecting concurrency", () => {
    const tasks: TaskSpec[] = [
      { id: "build", duration: "100ms" },
      { id: "lint", duration: "200ms", dependsOn: ["build"] },
      { id: "unit", duration: "150ms", dependsOn: ["build"] },
      { id: "deploy", duration: "50ms", dependsOn: ["lint", "unit"] },
    ];
    const res = runSchedule(tasks, { maxConcurrency: 2 });
    expect(res.succeeded).toBe(4);
    expect(res.failed).toBe(0);
    expect(res.totalDurationMs).toBe(350);
    expect(res.maxConcurrencyUsed).toBe(2);
  });
});
`,
};

export const CODING_JOB_PROMPT = `We need to fix three bugs and implement two new features in the ChronoFlow DAG scheduler project in \`/workspace\`.

First, inspect the repository files and run \`bun test\` to see the current failing tests. Then complete ALL FIVE items below carefully across the relevant source files, expand \`tests/scheduler.test.ts\` to cover the new functionality, and make sure \`bun test\` passes with 0 failures.

### Required Fixes & Features

1. **Fix \`parseDuration\` and \`computeBackoffMs\` in \`src/duration.ts\`**
   - \`parseDuration(input)\`: support both single-unit and compound duration strings composed of strictly descending units from \`d\`, \`h\`, \`m\`, \`s\`, \`ms\` (e.g. \`"1m30s"\`, \`"1h2m3s4ms"\`, \`"1d12h"\`, \`"250ms"\`, \`"1.5s"\`). Leading/trailing whitespace is allowed. Reject empty strings, negative values, unknown units, duplicate units (e.g. \`"1s2s"\`), out-of-order units (e.g. \`"30s1m"\`), or trailing junk by throwing an \`Error\`. Return \`Math.round(totalMs)\`.
   - \`computeBackoffMs(policy, attempt)\`:
     - For 1-indexed \`attempt >= 1\`, compute \`raw = initialMs * Math.pow(multiplier, attempt - 1)\`.
     - Cap base delay first: \`capped = Math.min(raw, maxDelayMs)\`.
     - If \`jitterRatio > 0\`, compute deterministic factor \`1 - jitterRatio + 2 * jitterRatio * deterministicUnitFloat(seed, attempt)\`, apply to \`capped\`, and clamp the final result to \`[0, maxDelayMs]\`. Return \`Math.round(delay)\`.

2. **Fix \`validateAndSortGraph\` and add \`getTransitiveDependents\` in \`src/graph.ts\` (and export from \`src/index.ts\`)**
   - \`validateAndSortGraph(tasks)\`:
     - Break ties among all currently-ready (in-degree 0) tasks deterministically by \`priority DESC\`, then \`id ASC\` (lexicographical \`<\` / \`>\`). Notice that as soon as a newly-unlocked task becomes ready, it competes by priority/id with existing ready tasks before the next task is chosen.
     - When a dependency cycle exists, reconstruct and throw \`new GraphCycleError(cycle)\` where \`cycle\` is an actual closed cycle path \`[v0, v1, ..., v0]\` (length >= 2) following the dependency edges (e.g. if \`a\` depends on \`c\`, \`b\` depends on \`a\`, \`c\` depends on \`b\`, then \`a -> b -> c -> a\` or \`a -> c -> b -> a\` with exact repeating start/end node and every consecutive edge belonging to the cycle).
   - Add and export \`getTransitiveDependents(tasks: TaskSpec[], rootId: string): string[]\`:
     - Throws \`GraphValidationError\` if \`rootId\` does not exist in \`tasks\`.
     - Returns all task IDs that transitively depend on \`rootId\` (excluding \`rootId\` itself), sorted lexicographically ascending.

3. **Fix \`ResourcePoolManager\` in \`src/policy.ts\`**
   - \`tryAcquireAll(taskId, requirements)\` must be **atomic**: check capacity for all requested pools first (and do not double-acquire if \`taskId\` already holds resources), and only mutate \`inUse\` / \`peakUsage\` / \`heldByTask\` when every requested pool has sufficient capacity. If any pool lacks capacity, return \`false\` without mutating \`inUse\` or \`peakUsage\`.
   - \`releaseAll(taskId)\` must delete \`taskId\` from \`heldByTask\` so calling \`releaseAll\` multiple times is strictly idempotent and never corrupts pool counts.

4. **Implement failure propagation modes (\`"continue-independent"\` and \`"fail-fast"\`) in \`src/scheduler.ts\`**
   - Default \`options.failureMode\` is \`"continue-independent"\`.
   - When a task permanently fails (after exhausting \`retry.maxRetries\`):
     - In \`"continue-independent"\` mode:
       - Mark all transitive dependents of the failed task that are still \`"pending"\` as \`status: "skipped"\`, \`endedAt: now\`, \`error: "Skipped due to failed dependency: <failedTaskId>"\`, remove them from \`readySet\` / \`waitingRetry\`, and append a trace event \`{ at: now, type: "skip", taskId, attempt: 0, detail: rec.error }\` (in deterministic sorted \`taskId\` order).
       - Independent tasks continue executing normally to completion.
     - In \`"fail-fast"\` mode:
       - Immediately stop starting any further tasks once a permanent failure occurs at time \`now\`.
       - Any other currently-running tasks are immediately aborted at \`now\`: release their resource pools, remove them from \`runningSet\`, mark \`status: "cancelled"\`, \`endedAt: now\`, \`error: "Cancelled due to fail-fast after: <failedTaskId>"\`, and append a trace event \`{ at: now, type: "cancel", taskId, attempt: rec.attempts, detail: rec.error }\` (in sorted \`taskId\` order).
       - Discard any remaining queued future events for cancelled/skipped tasks.
       - Among not-yet-completed \`"pending"\` tasks (including those waiting for retry):
         - Transitive dependents of the failed task are marked \`status: "skipped"\`, \`endedAt: now\`, \`error: "Skipped due to failed dependency: <failedTaskId>"\`, with a \`"skip"\` trace event.
         - All other non-dependent \`"pending"\` tasks are marked \`status: "cancelled"\`, \`endedAt: now\`, \`error: "Cancelled due to fail-fast after: <failedTaskId>"\`, with a \`"cancel"\` trace event.
       - Ensure \`RunSummary\` counts (\`succeeded\`, \`failed\`, \`skipped\`, \`cancelled\`) and \`totalDurationMs\` (which equals \`now\`, the fail-fast termination timestamp) are exact.

5. **Implement \`dryRunCriticalPath(tasks: TaskSpec[]): CriticalPathReport\` in \`src/scheduler.ts\` (add types to \`src/types.ts\` and export from \`src/index.ts\`)**
   - Export these interfaces from \`src/types.ts\` and \`src/index.ts\`:
     \`\`\`ts
     export interface TaskScheduleBounds {
       id: string;
       durationMs: number;
       earliestStart: number;
       earliestFinish: number;
       latestStart: number;
       latestFinish: number;
       slackMs: number;
       isCritical: boolean;
     }

     export interface CriticalPathReport {
       makespanMs: number;
       criticalPath: string[];
       criticalTaskIds: string[];
       tasks: Record<string, TaskScheduleBounds>;
     }
     \`\`\`
   - \`dryRunCriticalPath(tasks)\` must:
     - Validate the DAG via \`validateAndSortGraph(tasks)\` (so cycles / missing deps / duplicate IDs throw the proper graph errors).
     - Handle empty \`tasks = []\` cleanly: \`{ makespanMs: 0, criticalPath: [], criticalTaskIds: [], tasks: {} }\`.
     - Parse each task's \`duration\` via \`parseDuration\`.
     - Forward pass in topological order:
       - \`earliestStart = deps.length === 0 ? 0 : Math.max(...deps.map(d => EF[d]))\`
       - \`earliestFinish = earliestStart + durationMs\`
     - \`makespanMs = Math.max(...all EF)\`.
     - Backward pass in reverse topological order:
       - \`latestFinish = dependents.length === 0 ? makespanMs : Math.min(...dependents.map(d => LS[d]))\`
       - \`latestStart = latestFinish - durationMs\`
     - \`slackMs = latestStart - earliestStart\`, \`isCritical = slackMs === 0\`.
     - \`criticalTaskIds\`: all task IDs with \`slackMs === 0\`, sorted lexicographically ascending.
     - \`criticalPath\`: one complete zero-slack chain from a critical root (\`earliestStart === 0\`) to a critical sink (\`earliestFinish === makespanMs\`) where each step \`u -> v\` has \`v\` depending on \`u\`, \`v\` is critical, and \`EF[u] === ES[v]\`. Break ties deterministically by picking the lexicographically smallest task ID at each step that can still reach a critical sink with \`EF === makespanMs\`.

After implementing everything, add thorough unit tests in \`tests/scheduler.test.ts\`, run \`bun test\`, and give a brief summary of your changes.`;

/**
 * Hidden grading suite injected ONLY after the agent finishes.
 * Tests all 3 bug fixes, both new features, edge cases, and determinism.
 */
export const HIDDEN_GRADER_TEST_SOURCE = `import { describe, expect, test } from "bun:test";
import {
  computeBackoffMs,
  dryRunCriticalPath,
  formatDuration,
  getTransitiveDependents,
  GraphCycleError,
  GraphValidationError,
  parseDuration,
  ResourcePoolManager,
  runSchedule,
  validateAndSortGraph,
  type TaskSpec,
} from "../src/index.ts";

describe("[hidden] duration & backoff", () => {
  test("parses complex compound & decimal durations and trims whitespace", () => {
    expect(parseDuration("  2h15m30s250ms  ")).toBe(2 * 3600000 + 15 * 60000 + 30 * 1000 + 250);
    expect(parseDuration("1.5s")).toBe(1500);
    expect(parseDuration("0ms")).toBe(0);
    expect(parseDuration("1d2h3m4s5ms")).toBe(86400000 + 7200000 + 180000 + 4000 + 5);
    expect(parseDuration("2m500ms")).toBe(120500);
    expect(parseDuration(42.6)).toBe(43);
  });

  test("rejects malformed, duplicate, out-of-order, negative, and empty durations", () => {
    for (const bad of ["", "   ", "-5s", "5x", "10s20s", "500ms1s", "2m1h", "1m30", "abc", "1h 2m"]) {
      expect(() => parseDuration(bad)).toThrow();
    }
    expect(() => parseDuration(-1)).toThrow();
    expect(() => parseDuration(Number.NaN)).toThrow();
  });

  test("computeBackoffMs applies 1-indexed exponent, caps before jitter, and clamps within [0, maxDelay]", () => {
    const base = { maxRetries: 5, initialDelay: "200ms", multiplier: 3, maxDelay: "1s" };
    expect(computeBackoffMs(base, 1)).toBe(200);
    expect(computeBackoffMs(base, 2)).toBe(600);
    expect(computeBackoffMs(base, 3)).toBe(1000);
    expect(computeBackoffMs(base, 4)).toBe(1000);

    const jittered = {
      maxRetries: 5,
      initialDelay: "500ms",
      multiplier: 2,
      maxDelay: "1s",
      jitterRatio: 0.5,
      jitterSeed: 42,
    };
    const d1 = computeBackoffMs(jittered, 1);
    const d2 = computeBackoffMs(jittered, 2);
    const d3 = computeBackoffMs(jittered, 3);
    expect(d1).toBeGreaterThanOrEqual(250);
    expect(d1).toBeLessThanOrEqual(750);
    expect(d2).toBeGreaterThanOrEqual(500);
    expect(d2).toBeLessThanOrEqual(1000);
    expect(d3).toBeGreaterThanOrEqual(500);
    expect(d3).toBeLessThanOrEqual(1000);
    // Deterministic across calls
    expect(computeBackoffMs(jittered, 2)).toBe(d2);
    expect(formatDuration(parseDuration("1h30m"))).toBe("1h30m");
  });
});

describe("[hidden] graph validation, deterministic topo sort & transitive dependents", () => {
  test("topo sort is invariant to input shuffling and respects priority unlocking mid-traversal", () => {
    const tasksA: TaskSpec[] = [
      { id: "d", duration: 10, priority: 1 },
      { id: "b", duration: 10, priority: 10, dependsOn: ["a"] },
      { id: "a", duration: 10, priority: 2 },
      { id: "c", duration: 10, priority: 2 },
      { id: "e", duration: 10, priority: 5, dependsOn: ["c"] },
    ];
    const tasksB = [...tasksA].reverse();
    // Ready initially: a(2), c(2), d(1). Pick a -> unlocks b(10). Ready: b(10), c(2), d(1). Pick b -> Pick c -> unlocks e(5). Pick e -> Pick d.
    expect(validateAndSortGraph(tasksA)).toEqual(["a", "b", "c", "e", "d"]);
    expect(validateAndSortGraph(tasksB)).toEqual(["a", "b", "c", "e", "d"]);
  });

  test("cycle detection returns exact closed cycle inside a larger graph with non-cycle nodes", () => {
    const tasks: TaskSpec[] = [
      { id: "root", duration: 10 },
      { id: "x", duration: 10, dependsOn: ["root", "z"] },
      { id: "y", duration: 10, dependsOn: ["x"] },
      { id: "z", duration: 10, dependsOn: ["y"] },
      { id: "tail", duration: 10, dependsOn: ["z"] },
    ];
    let err: unknown;
    try {
      validateAndSortGraph(tasks);
    } catch (e) {
      err = e;
    }
    expect(err instanceof GraphCycleError).toBe(true);
    const cycle = (err as GraphCycleError).cycle;
    expect(cycle.length).toBe(4);
    expect(cycle[0]).toBe(cycle[3]);
    const unique = new Set(cycle.slice(0, 3));
    expect(unique.size).toBe(3);
    expect(unique.has("x")).toBe(true);
    expect(unique.has("y")).toBe(true);
    expect(unique.has("z")).toBe(true);
    expect(unique.has("root")).toBe(false);
    expect(unique.has("tail")).toBe(false);
  });

  test("getTransitiveDependents handles diamond graphs and unknown rootId", () => {
    const tasks: TaskSpec[] = [
      { id: "a", duration: 10 },
      { id: "b", duration: 10, dependsOn: ["a"] },
      { id: "c", duration: 10, dependsOn: ["a"] },
      { id: "d", duration: 10, dependsOn: ["b", "c"] },
      { id: "e", duration: 10, dependsOn: ["d"] },
      { id: "indep", duration: 10 },
    ];
    expect(getTransitiveDependents(tasks, "a")).toEqual(["b", "c", "d", "e"]);
    expect(getTransitiveDependents(tasks, "d")).toEqual(["e"]);
    expect(getTransitiveDependents(tasks, "e")).toEqual([]);
    expect(getTransitiveDependents(tasks, "indep")).toEqual([]);
    expect(() => getTransitiveDependents(tasks, "missing")).toThrow(GraphValidationError);
  });
});

describe("[hidden] resource pools under contention & retries", () => {
  test("atomic acquisition prevents peakUsage inflation on failed acquire and handles retry release cleanly", () => {
    const mgr = new ResourcePoolManager({ gpu: 2, cpu: 4 });
    expect(mgr.tryAcquireAll("t1", { gpu: 1, cpu: 3 })).toBe(true);
    expect(mgr.tryAcquireAll("t2", { gpu: 1, cpu: 2 })).toBe(false);
    // Peak usage for gpu must still be 1, not 2!
    expect(mgr.getPeakUsage()).toEqual({ gpu: 1, cpu: 3 });
    expect(mgr.getInUse()).toEqual({ gpu: 1, cpu: 3 });
    mgr.releaseAll("t1");
    mgr.releaseAll("t1");
    expect(mgr.getInUse()).toEqual({ gpu: 0, cpu: 0 });
  });

  test("scheduler retries free pools during backoff and re-acquire cleanly", () => {
    const tasks: TaskSpec[] = [
      {
        id: "flaky",
        duration: "100ms",
        resources: { gpu: 1 },
        failFirstAttempts: 1,
        retry: { maxRetries: 1, initialDelay: "100ms" },
      },
      {
        id: "other",
        duration: "80ms",
        resources: { gpu: 1 },
      },
    ];
    const res = runSchedule(tasks, { resourcePools: { gpu: 1 } });
    // t=0: flaky starts (alphabetically before other). t=100: flaky fails, releases gpu, retry at t=200.
    // t=100: other acquires gpu, finishes at t=180. t=200: flaky retries, finishes at t=300.
    expect(res.succeeded).toBe(2);
    expect(res.failed).toBe(0);
    expect(res.tasks["flaky"]!.attempts).toBe(2);
    expect(res.tasks["other"]!.startedAt).toBe(100);
    expect(res.tasks["other"]!.endedAt).toBe(180);
    expect(res.totalDurationMs).toBe(300);
    expect(res.poolPeakUsage).toEqual({ gpu: 1 });
  });
});

describe("[hidden] failure propagation modes", () => {
  test("continue-independent skips transitive dependents while finishing independent tasks", () => {
    const tasks: TaskSpec[] = [
      { id: "root_bad", duration: "100ms", failFirstAttempts: Infinity },
      { id: "child1", duration: "50ms", dependsOn: ["root_bad"] },
      { id: "grandchild", duration: "50ms", dependsOn: ["child1"] },
      { id: "indep_a", duration: "150ms" },
      { id: "indep_b", duration: "100ms", dependsOn: ["indep_a"] },
    ];
    const res = runSchedule(tasks, { failureMode: "continue-independent" });
    expect(res.failed).toBe(1);
    expect(res.skipped).toBe(2);
    expect(res.succeeded).toBe(2);
    expect(res.cancelled).toBe(0);
    expect(res.tasks["child1"]!.status).toBe("skipped");
    expect(res.tasks["grandchild"]!.status).toBe("skipped");
    expect(res.tasks["child1"]!.endedAt).toBe(100);
    expect(res.tasks["child1"]!.error).toContain("root_bad");
    expect(res.tasks["indep_b"]!.status).toBe("succeeded");
    expect(res.totalDurationMs).toBe(250);
    const skipEvents = res.events.filter((e) => e.type === "skip");
    expect(skipEvents.map((e) => e.taskId)).toEqual(["child1", "grandchild"]);
  });

  test("fail-fast cancels running and independent pending tasks, skips dependents, and halts at failure time", () => {
    const tasks: TaskSpec[] = [
      { id: "fast_fail", duration: "100ms", failFirstAttempts: Infinity, resources: { cpu: 1 } },
      { id: "long_running", duration: "500ms", resources: { cpu: 2 } },
      { id: "dep_of_fail", duration: "50ms", dependsOn: ["fast_fail"] },
      { id: "dep_of_long", duration: "50ms", dependsOn: ["long_running"] },
      { id: "queued_indep", duration: "50ms", resources: { cpu: 2 } },
    ];
    const res = runSchedule(tasks, {
      failureMode: "fail-fast",
      resourcePools: { cpu: 3 },
    });
    expect(res.totalDurationMs).toBe(100);
    expect(res.failed).toBe(1);
    expect(res.skipped).toBe(1);
    expect(res.cancelled).toBe(3);
    expect(res.succeeded).toBe(0);
    expect(res.tasks["fast_fail"]!.status).toBe("failed");
    expect(res.tasks["dep_of_fail"]!.status).toBe("skipped");
    expect(res.tasks["long_running"]!.status).toBe("cancelled");
    expect(res.tasks["long_running"]!.endedAt).toBe(100);
    expect(res.tasks["dep_of_long"]!.status).toBe("cancelled");
    expect(res.tasks["queued_indep"]!.status).toBe("cancelled");
    const cancelEvents = res.events.filter((e) => e.type === "cancel");
    expect(cancelEvents.length).toBe(3);
  });

  test("fail-fast does NOT trigger on transient failure that still has retries remaining", () => {
    const tasks: TaskSpec[] = [
      {
        id: "recoverable",
        duration: "50ms",
        failFirstAttempts: 1,
        retry: { maxRetries: 1, initialDelay: "50ms" },
      },
      { id: "steady", duration: "200ms" },
    ];
    const res = runSchedule(tasks, { failureMode: "fail-fast" });
    expect(res.succeeded).toBe(2);
    expect(res.failed).toBe(0);
    expect(res.cancelled).toBe(0);
    expect(res.totalDurationMs).toBe(200);
  });
});

describe("[hidden] dryRunCriticalPath (CPM forward/backward pass)", () => {
  test("handles empty task list", () => {
    expect(dryRunCriticalPath([])).toEqual({
      makespanMs: 0,
      criticalPath: [],
      criticalTaskIds: [],
      tasks: {},
    });
  });

  test("computes exact ES/EF/LS/LF/slack and critical path on multi-branch DAG", () => {
    const tasks: TaskSpec[] = [
      { id: "init", duration: "100ms" },
      { id: "compile_a", duration: "300ms", dependsOn: ["init"] },
      { id: "compile_b", duration: "120ms", dependsOn: ["init"] },
      { id: "link", duration: "200ms", dependsOn: ["compile_a", "compile_b"] },
      { id: "docs", duration: "150ms", dependsOn: ["init"] },
      { id: "package", duration: "50ms", dependsOn: ["link", "docs"] },
    ];
    const report = dryRunCriticalPath(tasks);
    expect(report.makespanMs).toBe(650);
    expect(report.criticalPath).toEqual(["init", "compile_a", "link", "package"]);
    expect(report.criticalTaskIds).toEqual(["compile_a", "init", "link", "package"]);

    expect(report.tasks["compile_b"]).toEqual({
      id: "compile_b",
      durationMs: 120,
      earliestStart: 100,
      earliestFinish: 220,
      latestStart: 280,
      latestFinish: 400,
      slackMs: 180,
      isCritical: false,
    });
    expect(report.tasks["docs"]).toEqual({
      id: "docs",
      durationMs: 150,
      earliestStart: 100,
      earliestFinish: 250,
      latestStart: 450,
      latestFinish: 600,
      slackMs: 350,
      isCritical: false,
    });
    expect(report.tasks["link"]!.slackMs).toBe(0);
    expect(report.tasks["link"]!.isCritical).toBe(true);
  });

  test("breaks equal-length critical path ties deterministically by lexicographical task id", () => {
    const tasks: TaskSpec[] = [
      { id: "start", duration: "10ms" },
      { id: "branch_z", duration: "50ms", dependsOn: ["start"] },
      { id: "branch_a", duration: "50ms", dependsOn: ["start"] },
      { id: "end", duration: "20ms", dependsOn: ["branch_z", "branch_a"] },
    ];
    const report = dryRunCriticalPath(tasks);
    expect(report.makespanMs).toBe(80);
    expect(report.criticalTaskIds).toEqual(["branch_a", "branch_z", "end", "start"]);
    expect(report.criticalPath).toEqual(["start", "branch_a", "end"]);
  });

  test("handles zero-duration milestone tasks and throws on cyclic DAG", () => {
    const tasks: TaskSpec[] = [
      { id: "a", duration: "0ms" },
      { id: "b", duration: "100ms", dependsOn: ["a"] },
    ];
    const report = dryRunCriticalPath(tasks);
    expect(report.makespanMs).toBe(100);
    expect(report.criticalPath).toEqual(["a", "b"]);

    expect(() =>
      dryRunCriticalPath([
        { id: "x", duration: 10, dependsOn: ["y"] },
        { id: "y", duration: 10, dependsOn: ["x"] },
      ]),
    ).toThrow(GraphCycleError);
  });
});
`;
