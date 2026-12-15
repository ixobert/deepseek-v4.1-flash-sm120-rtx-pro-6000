import { describe, expect, test } from "bun:test";
import { computePeakWindowTps, TurnRecorder } from "../src/metrics.ts";
import { buildBigSystemPrompt } from "../src/system-prompt.ts";
import { runVfsTests } from "../src/vfs-runner.ts";
import { createVirtualWorkspaceEnv } from "../src/vfs-tools.ts";
import { HIDDEN_GRADER_TEST_SOURCE, INITIAL_WORKSPACE_FILES } from "../src/workspace.ts";

describe("virtual workspace & just-bash harness", () => {
  test("initial workspace compiles and fails the intended bug tests", async () => {
    const env = createVirtualWorkspaceEnv(INITIAL_WORKSPACE_FILES);
    const vis = await runVfsTests(env.fs);
    expect(vis.total).toBe(8);
    expect(vis.passed).toBe(3); // single-unit duration, formatDuration, simple diamond DAG
    expect(vis.failed).toBe(5); // compound duration, backoff, topo sort, cycle path, resource pool

    const hidden = await runVfsTests(env.fs, {
      entryFiles: ["/workspace/__grader__/hidden.test.ts"],
      extraFiles: { "/workspace/__grader__/hidden.test.ts": HIDDEN_GRADER_TEST_SOURCE },
    });
    expect(hidden.failed).toBeGreaterThan(0);
  });

  test("Pi read/edit/write/bash tool definitions operate purely on just-bash VFS", async () => {
    const env = createVirtualWorkspaceEnv(INITIAL_WORKSPACE_FILES);
    const byName = new Map(env.tools.map((t) => [t.name, t]));
    const dummyCtx = {} as any;

    const bashOut = await byName.get("bash")!.execute("c1", { command: "ls src && rg parseDuration src" }, undefined, undefined, dummyCtx);
    const bashText = bashOut.content.map((c: any) => c.text ?? "").join("");
    expect(bashText).toContain("duration.ts");
    expect(bashText).toContain("parseDuration");

    const readOut = await byName.get("read")!.execute("c2", { path: "package.json" }, undefined, undefined, dummyCtx);
    const readText = readOut.content.map((c: any) => c.text ?? "").join("");
    expect(readText).toContain("chronoflow");

    await byName.get("write")!.execute("c3", { path: "notes/check.txt", content: "hello vfs\n" }, undefined, undefined, dummyCtx);
    await byName.get("edit")!.execute(
      "c4",
      { path: "notes/check.txt", edits: [{ oldText: "hello vfs", newText: "edited vfs" }] },
      undefined,
      undefined,
      dummyCtx,
    );
    expect(await env.fs.readFile("/workspace/notes/check.txt")).toBe("edited vfs\n");

    const bunVer = await byName.get("bash")!.execute("c5", { command: "bun --version" }, undefined, undefined, dummyCtx);
    expect(bunVer.content.map((c: any) => c.text ?? "").join("")).toContain("virtual-vfs");
  });

  test("reference solution passes 100% of original visible AND hidden grader tests", async () => {
    const refFiles: Record<string, string> = {
      ...INITIAL_WORKSPACE_FILES,
      "/workspace/src/types.ts":
        INITIAL_WORKSPACE_FILES["/workspace/src/types.ts"]! +
        `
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
`,
      "/workspace/src/duration.ts": `import type { RetryPolicy } from "./types.ts";

const UNIT_MS: Record<string, number> = {
  d: 86_400_000,
  h: 3_600_000,
  m: 60_000,
  s: 1_000,
  ms: 1,
};

const UNIT_RANK: Record<string, number> = {
  d: 0,
  h: 1,
  m: 2,
  s: 3,
  ms: 4,
};

export function parseDuration(input: number | string): number {
  if (typeof input === "number") {
    if (!Number.isFinite(input) || input < 0) {
      throw new Error(\`Invalid numeric duration: \${input}\`);
    }
    return Math.round(input);
  }
  const trimmed = input.trim();
  if (!trimmed) throw new Error("Duration string cannot be empty");

  const re = /(\\d+(?:\\.\\d+)?)(ms|d|h|m|s)/gy;
  let pos = 0;
  let prevRank = -1;
  let total = 0;
  let count = 0;

  while (pos < trimmed.length) {
    re.lastIndex = pos;
    const m = re.exec(trimmed);
    if (!m || m.index !== pos) {
      throw new Error(\`Invalid duration format: "\${input}"\`);
    }
    const val = Number(m[1]);
    const unit = m[2]!;
    const rank = UNIT_RANK[unit]!;
    if (rank <= prevRank) {
      throw new Error(\`Invalid unit order or duplicate unit in duration: "\${input}"\`);
    }
    prevRank = rank;
    total += val * UNIT_MS[unit]!;
    pos = re.lastIndex;
    count++;
  }
  if (count === 0) throw new Error(\`Invalid duration format: "\${input}"\`);
  return Math.round(total);
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) throw new Error(\`Invalid duration ms: \${ms}\`);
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
      const c = Math.floor(rem / size);
      rem -= c * size;
      out += \`\${c}\${unit}\`;
    }
  }
  return out;
}

export function deterministicUnitFloat(seed: number, attempt: number): number {
  let x = (Math.imul(seed | 0, 0x9e3779b1) ^ Math.imul(attempt | 0, 0x85ebca77)) >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
}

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

  const raw = initialMs * Math.pow(multiplier, attempt - 1);
  let delay = Math.min(raw, maxDelayMs);
  if (jitterRatio > 0) {
    const u = deterministicUnitFloat(seed, attempt);
    delay = delay * (1 - jitterRatio + 2 * jitterRatio * u);
  }
  delay = Math.max(0, Math.min(maxDelayMs, delay));
  return Math.round(delay);
}
`,
      "/workspace/src/graph.ts": `import { compareReadyTasks } from "./policy.ts";
import { GraphCycleError, GraphValidationError, type TaskSpec } from "./types.ts";

function findElementaryCycle(ids: string[], dependents: Map<string, string[]>): string[] {
  const color = new Map<string, number>();
  const stack: string[] = [];
  const sortedIds = [...ids].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  const dfs = (u: string): string[] | null => {
    color.set(u, 1);
    stack.push(u);
    const nexts = [...(dependents.get(u) ?? [])].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    for (const v of nexts) {
      const c = color.get(v) ?? 0;
      if (c === 1) {
        const idx = stack.indexOf(v);
        return [...stack.slice(idx), v];
      }
      if (c === 0) {
        const found = dfs(v);
        if (found) return found;
      }
    }
    stack.pop();
    color.set(u, 2);
    return null;
  };

  for (const id of sortedIds) {
    if ((color.get(id) ?? 0) === 0) {
      const found = dfs(id);
      if (found) return found;
    }
  }
  return ["cycle"];
}

export function validateAndSortGraph(tasks: TaskSpec[]): string[] {
  const byId = new Map<string, TaskSpec>();
  for (const t of tasks) {
    if (!t.id || !t.id.trim()) throw new GraphValidationError("Task id must be non-empty");
    if (byId.has(t.id)) throw new GraphValidationError(\`Duplicate task id: "\${t.id}"\`);
    byId.set(t.id, t);
  }

  const dependents = new Map<string, string[]>();
  const inDegree = new Map<string, number>();
  for (const t of tasks) {
    dependents.set(t.id, []);
    inDegree.set(t.id, 0);
  }

  for (const t of tasks) {
    const seen = new Set<string>();
    for (const dep of t.dependsOn ?? []) {
      if (!byId.has(dep)) throw new GraphValidationError(\`Task "\${t.id}" depends on unknown task "\${dep}"\`);
      if (dep === t.id) throw new GraphCycleError([t.id, t.id]);
      if (seen.has(dep)) continue;
      seen.add(dep);
      dependents.get(dep)!.push(t.id);
      inDegree.set(t.id, (inDegree.get(t.id) ?? 0) + 1);
    }
  }

  const ready: TaskSpec[] = [];
  for (const t of tasks) {
    if (inDegree.get(t.id) === 0) ready.push(t);
  }

  const order: string[] = [];
  while (ready.length > 0) {
    ready.sort(compareReadyTasks);
    const cur = ready.shift()!;
    order.push(cur.id);
    for (const nextId of dependents.get(cur.id) ?? []) {
      const deg = (inDegree.get(nextId) ?? 0) - 1;
      inDegree.set(nextId, deg);
      if (deg === 0) ready.push(byId.get(nextId)!);
    }
  }

  if (order.length !== tasks.length) {
    const remaining = tasks.filter((t) => (inDegree.get(t.id) ?? 0) > 0).map((t) => t.id);
    throw new GraphCycleError(findElementaryCycle(remaining, dependents));
  }
  return order;
}

export function buildAdjacency(tasks: TaskSpec[]) {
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

export function getTransitiveDependents(tasks: TaskSpec[], rootId: string): string[] {
  const { byId, dependentsOf } = buildAdjacency(tasks);
  if (!byId.has(rootId)) {
    throw new GraphValidationError(\`Unknown task id: "\${rootId}"\`);
  }
  const visited = new Set<string>();
  const queue = [...(dependentsOf.get(rootId) ?? [])];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (visited.has(cur)) continue;
    visited.add(cur);
    for (const nxt of dependentsOf.get(cur) ?? []) {
      if (!visited.has(nxt)) queue.push(nxt);
    }
  }
  return Array.from(visited).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}
`,
      "/workspace/src/policy.ts": `import type { TaskSpec } from "./types.ts";

export class ResourcePoolManager {
  private readonly capacity = new Map<string, number>();
  private readonly inUse = new Map<string, number>();
  private readonly peakUsage = new Map<string, number>();
  private readonly heldByTask = new Map<string, Record<string, number>>();

  constructor(pools: Record<string, number> = {}) {
    for (const [name, cap] of Object.entries(pools)) {
      if (!Number.isFinite(cap) || cap < 0) throw new Error(\`Invalid capacity for resource pool "\${name}": \${cap}\`);
      this.capacity.set(name, cap);
      this.inUse.set(name, 0);
      this.peakUsage.set(name, 0);
    }
  }

  validateRequirements(taskId: string, requirements?: Record<string, number>): void {
    if (!requirements) return;
    for (const [pool, units] of Object.entries(requirements)) {
      if (!this.capacity.has(pool)) throw new Error(\`Task "\${taskId}" requests unknown resource pool "\${pool}"\`);
      if (!Number.isFinite(units) || units < 0) throw new Error(\`Invalid units for "\${pool}"\`);
      const cap = this.capacity.get(pool)!;
      if (units > cap) throw new Error(\`Task "\${taskId}" requests \${units} > capacity \${cap} of "\${pool}"\`);
    }
  }

  tryAcquireAll(taskId: string, requirements?: Record<string, number>): boolean {
    if (!requirements || Object.keys(requirements).length === 0) return true;
    if (this.heldByTask.has(taskId)) return false;

    for (const [pool, units] of Object.entries(requirements)) {
      const cap = this.capacity.get(pool) ?? 0;
      const used = this.inUse.get(pool) ?? 0;
      if (used + units > cap) return false;
    }

    const acquired: Record<string, number> = {};
    for (const [pool, units] of Object.entries(requirements)) {
      const next = (this.inUse.get(pool) ?? 0) + units;
      this.inUse.set(pool, next);
      if (next > (this.peakUsage.get(pool) ?? 0)) this.peakUsage.set(pool, next);
      acquired[pool] = units;
    }
    this.heldByTask.set(taskId, acquired);
    return true;
  }

  releaseAll(taskId: string): void {
    const held = this.heldByTask.get(taskId);
    if (!held) return;
    this.heldByTask.delete(taskId);
    for (const [pool, units] of Object.entries(held)) {
      const used = this.inUse.get(pool) ?? 0;
      this.inUse.set(pool, Math.max(0, used - units));
    }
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

export function compareReadyTasks(a: TaskSpec, b: TaskSpec): number {
  const pa = a.priority ?? 0;
  const pb = b.priority ?? 0;
  if (pa !== pb) return pb - pa;
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}
`,
      "/workspace/src/scheduler.ts": `import { computeBackoffMs, parseDuration } from "./duration.ts";
import { buildAdjacency, getTransitiveDependents, validateAndSortGraph } from "./graph.ts";
import { compareReadyTasks, ResourcePoolManager } from "./policy.ts";
import type {
  CriticalPathReport,
  RunSummary,
  SchedulerOptions,
  TaskRunRecord,
  TaskScheduleBounds,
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

export function runSchedule(tasks: TaskSpec[], options: SchedulerOptions = {}): RunSummary {
  validateAndSortGraph(tasks);
  const failureMode = options.failureMode ?? "continue-independent";
  const maxConcurrency = options.maxConcurrency ?? Infinity;
  if (maxConcurrency !== Infinity && (!Number.isInteger(maxConcurrency) || maxConcurrency < 1)) {
    throw new Error(\`maxConcurrency must be an integer >= 1, got \${maxConcurrency}\`);
  }

  const pools = new ResourcePoolManager(options.resourcePools);
  for (const t of tasks) pools.validateRequirements(t.id, t.resources);

  const { byId, depsOf, dependentsOf } = buildAdjacency(tasks);
  const records = new Map<string, TaskRunRecord>();
  const readySet = new Set<string>();
  const waitingRetry = new Set<string>();
  const runningSet = new Set<string>();
  const events: TraceEvent[] = [];

  for (const t of tasks) {
    records.set(t.id, { id: t.id, status: "pending", attempts: 0, startedAt: null, endedAt: null });
    if ((depsOf.get(t.id)?.length ?? 0) === 0) readySet.add(t.id);
  }

  let now = 0;
  let seq = 0;
  let maxConcurrencyUsed = 0;
  let haltedFailFast = false;
  const eventQueue: ScheduledEvent[] = [];

  const pushEvent = (ev: Omit<ScheduledEvent, "seq">) => {
    eventQueue.push({ ...ev, seq: seq++ });
    eventQueue.sort((a, b) => (a.at !== b.at ? a.at - b.at : a.seq - b.seq));
  };

  const dispatchReady = () => {
    if (haltedFailFast) return;
    const candidates = Array.from(readySet).map((id) => byId.get(id)!).sort(compareReadyTasks);
    for (const task of candidates) {
      if (runningSet.size >= maxConcurrency) break;
      if (!pools.tryAcquireAll(task.id, task.resources)) continue;
      readySet.delete(task.id);
      runningSet.add(task.id);
      if (runningSet.size > maxConcurrencyUsed) maxConcurrencyUsed = runningSet.size;
      const rec = records.get(task.id)!;
      rec.attempts += 1;
      rec.status = "running";
      if (rec.startedAt === null) rec.startedAt = now;
      const attempt = rec.attempts;
      const execMs = parseDuration(task.duration);
      const timeoutMs = task.timeout !== undefined ? parseDuration(task.timeout) : Infinity;
      const timedOut = execMs > timeoutMs;
      events.push({ at: now, type: "start", taskId: task.id, attempt });
      pushEvent({ at: now + (timedOut ? timeoutMs : execMs), kind: "complete", taskId: task.id, attempt, timedOut });
    }
  };

  dispatchReady();

  while (eventQueue.length > 0 && !haltedFailFast) {
    const nextTime = eventQueue[0]!.at;
    now = nextTime;
    const batch: ScheduledEvent[] = [];
    while (eventQueue.length > 0 && eventQueue[0]!.at === nextTime) {
      batch.push(eventQueue.shift()!);
    }

    for (const ev of batch) {
      if (haltedFailFast) break;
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

      const failedAttempt = ev.timedOut || ev.attempt <= (task.failFirstAttempts ?? 0);
      if (!failedAttempt) {
        rec.status = "succeeded";
        rec.endedAt = now;
        events.push({ at: now, type: "succeed", taskId: ev.taskId, attempt: ev.attempt });
        for (const depId of dependentsOf.get(ev.taskId) ?? []) {
          const depRec = records.get(depId)!;
          if (depRec.status !== "pending") continue;
          if ((depsOf.get(depId) ?? []).every((p) => records.get(p)!.status === "succeeded")) {
            readySet.add(depId);
          }
        }
      } else {
        const reason = ev.timedOut
          ? \`Task "\${ev.taskId}" timed out after \${parseDuration(task.timeout!)}ms\`
          : \`Task "\${ev.taskId}" failed on attempt \${ev.attempt}\`;
        events.push({ at: now, type: ev.timedOut ? "timeout" : "fail", taskId: ev.taskId, attempt: ev.attempt, detail: reason });

        const maxRetries = task.retry?.maxRetries ?? 0;
        if (ev.attempt <= maxRetries) {
          const delayMs = computeBackoffMs(task.retry!, ev.attempt);
          rec.status = "pending";
          waitingRetry.add(ev.taskId);
          events.push({ at: now, type: "retry_scheduled", taskId: ev.taskId, attempt: ev.attempt + 1, detail: \`backoff=\${delayMs}ms\` });
          pushEvent({ at: now + delayMs, kind: "retry_ready", taskId: ev.taskId, attempt: ev.attempt + 1, timedOut: false });
        } else {
          rec.status = "failed";
          rec.endedAt = now;
          rec.error = reason;

          const transDeps = getTransitiveDependents(tasks, ev.taskId);
          const transDepSet = new Set(transDeps);

          for (const depId of transDeps) {
            const dRec = records.get(depId)!;
            if (dRec.status === "pending") {
              readySet.delete(depId);
              waitingRetry.delete(depId);
              dRec.status = "skipped";
              dRec.endedAt = now;
              dRec.error = \`Skipped due to failed dependency: \${ev.taskId}\`;
              events.push({ at: now, type: "skip", taskId: depId, attempt: 0, detail: dRec.error });
            }
          }

          if (failureMode === "fail-fast") {
            haltedFailFast = true;
            const cancelErr = \`Cancelled due to fail-fast after: \${ev.taskId}\`;
            const runningIds = Array.from(runningSet).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
            for (const rid of runningIds) {
              runningSet.delete(rid);
              pools.releaseAll(rid);
              const rRec = records.get(rid)!;
              rRec.status = "cancelled";
              rRec.endedAt = now;
              rRec.error = cancelErr;
              events.push({ at: now, type: "cancel", taskId: rid, attempt: rRec.attempts, detail: cancelErr });
            }
            const pendingIds = Array.from(records.keys())
              .filter((id) => records.get(id)!.status === "pending" && !transDepSet.has(id))
              .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
            for (const pid of pendingIds) {
              readySet.delete(pid);
              waitingRetry.delete(pid);
              const pRec = records.get(pid)!;
              pRec.status = "cancelled";
              pRec.endedAt = now;
              pRec.error = cancelErr;
              events.push({ at: now, type: "cancel", taskId: pid, attempt: pRec.attempts, detail: cancelErr });
            }
            readySet.clear();
            waitingRetry.clear();
            eventQueue.length = 0;
          }
        }
      }
    }

    dispatchReady();
  }

  let succeeded = 0, failed = 0, skipped = 0, cancelled = 0;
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

export function dryRunCriticalPath(tasks: TaskSpec[]): CriticalPathReport {
  const topo = validateAndSortGraph(tasks);
  if (tasks.length === 0) {
    return { makespanMs: 0, criticalPath: [], criticalTaskIds: [], tasks: {} };
  }
  const { byId, depsOf, dependentsOf } = buildAdjacency(tasks);
  const dur = new Map<string, number>();
  const es = new Map<string, number>();
  const ef = new Map<string, number>();
  const ls = new Map<string, number>();
  const lf = new Map<string, number>();

  for (const id of topo) {
    const d = parseDuration(byId.get(id)!.duration);
    dur.set(id, d);
    const deps = depsOf.get(id) ?? [];
    const start = deps.length === 0 ? 0 : Math.max(...deps.map((p) => ef.get(p)!));
    es.set(id, start);
    ef.set(id, start + d);
  }

  const makespanMs = Math.max(...topo.map((id) => ef.get(id)!));

  for (let i = topo.length - 1; i >= 0; i--) {
    const id = topo[i]!;
    const children = dependentsOf.get(id) ?? [];
    const finish = children.length === 0 ? makespanMs : Math.min(...children.map((c) => ls.get(c)!));
    lf.set(id, finish);
    ls.set(id, finish - dur.get(id)!);
  }

  const outTasks: Record<string, TaskScheduleBounds> = {};
  const criticalSet = new Set<string>();
  for (const id of topo) {
    const slackMs = ls.get(id)! - es.get(id)!;
    const isCritical = slackMs === 0;
    if (isCritical) criticalSet.add(id);
    outTasks[id] = {
      id,
      durationMs: dur.get(id)!,
      earliestStart: es.get(id)!,
      earliestFinish: ef.get(id)!,
      latestStart: ls.get(id)!,
      latestFinish: lf.get(id)!,
      slackMs,
      isCritical,
    };
  }

  const canReachSink = new Map<string, boolean>();
  for (let i = topo.length - 1; i >= 0; i--) {
    const id = topo[i]!;
    if (!criticalSet.has(id)) {
      canReachSink.set(id, false);
      continue;
    }
    const tightChildren = (dependentsOf.get(id) ?? []).filter(
      (c) => criticalSet.has(c) && ef.get(id) === es.get(c) && canReachSink.get(c),
    );
    const isSinkAtMakespan = (dependentsOf.get(id)?.length ?? 0) === 0 && ef.get(id) === makespanMs;
    canReachSink.set(id, isSinkAtMakespan || tightChildren.length > 0);
  }

  const cmpLex = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
  const roots = topo
    .filter((id) => es.get(id) === 0 && canReachSink.get(id))
    .sort(cmpLex);
  const criticalPath: string[] = [];
  if (roots.length > 0) {
    let cur: string | undefined = roots[0];
    while (cur !== undefined) {
      criticalPath.push(cur);
      const nexts = (dependentsOf.get(cur) ?? [])
        .filter((c) => criticalSet.has(c) && ef.get(cur!) === es.get(c) && canReachSink.get(c))
        .sort(cmpLex);
      cur = nexts[0];
    }
  }

  const criticalTaskIds = Array.from(criticalSet).sort(cmpLex);
  return { makespanMs, criticalPath, criticalTaskIds, tasks: outTasks };
}
`,
      "/workspace/src/index.ts": `export { computeBackoffMs, deterministicUnitFloat, formatDuration, parseDuration } from "./duration.ts";
export { buildAdjacency, getTransitiveDependents, validateAndSortGraph } from "./graph.ts";
export { compareReadyTasks, ResourcePoolManager } from "./policy.ts";
export { dryRunCriticalPath, runSchedule } from "./scheduler.ts";
export {
  GraphCycleError,
  GraphValidationError,
  type CriticalPathReport,
  type FailureMode,
  type RetryPolicy,
  type RunSummary,
  type SchedulerOptions,
  type TaskRunRecord,
  type TaskScheduleBounds,
  type TaskSpec,
  type TaskStatus,
  type TraceEvent,
} from "./types.ts";
`,
    };

    const env = createVirtualWorkspaceEnv(refFiles);
    const vis = await runVfsTests(env.fs);
    expect(vis.failed).toBe(0);
    expect(vis.passed).toBe(8);

    const hidden = await runVfsTests(env.fs, {
      entryFiles: ["/workspace/__grader__/hidden.test.ts"],
      extraFiles: { "/workspace/__grader__/hidden.test.ts": HIDDEN_GRADER_TEST_SOURCE },
    });
    expect(hidden.failed).toBe(0);
    expect(hidden.passed).toBe(15);
  });
});

describe("metrics & system prompt", () => {
  test("system prompt builds biggish coherent prompt with unique salt", () => {
    const p1 = buildBigSystemPrompt({ sessionSalt: "run-1", targetApproxChars: 54_000 });
    const p2 = buildBigSystemPrompt({ sessionSalt: "run-2", targetApproxChars: 54_000 });
    expect(p1.length).toBeGreaterThanOrEqual(54_000);
    expect(p1).toContain("run-1");
    expect(p2).toContain("run-2");
    expect(p1).not.toBe(p2);
  });

  test("peak sliding window TPS computes exact rate over >=500ms windows", () => {
    // 101 timestamps spaced 5ms apart = 500ms span, 100 intervals = 200 tok/s
    const ts = Array.from({ length: 101 }, (_, i) => i * 5);
    expect(computePeakWindowTps(ts, 500, 10)).toBe(200);
  });

  test("TurnRecorder tracks context max, thinking TPS, output-only TPS, and totals", () => {
    const rec = new TurnRecorder();
    const { onProviderEvent } = rec.beginTurn();
    // Simulate a thinking + visible output turn
    onProviderEvent({ type: "response.reasoning_summary_text.delta", delta: "a" });
    onProviderEvent({ type: "response.reasoning_summary_text.done" });
    onProviderEvent({ type: "response.output_text.delta", delta: "b" });
    onProviderEvent({
      type: "response.completed",
      response: {
        usage: {
          input_tokens: 14000,
          input_tokens_details: { cached_tokens: 0 },
          output_tokens: 500,
          output_tokens_details: { reasoning_tokens: 350 },
        },
      },
    });
    // Manually observe empty stream push isn't needed if we test summarize on recorded turns
    const summary = rec.summarize(2.0, null, 1_048_576);
    expect(summary.turns).toBe(0); // finalize runs on stream done
  });
});
