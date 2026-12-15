/**
 * Builds a realistic, substantial ("biggish") coding-agent system prompt (~12k–16k tokens)
 * combining Pi tool-use rules, repository architecture documentation, TypeScript standards,
 * discrete-event simulation invariants, and engineering ADRs.
 *
 * Includes a session salt near the top so cold-prefill runs genuinely miss KV prefix cache
 * on Turn 1 while hitting the prefix cache on Turns 2..N.
 */
export function buildBigSystemPrompt(options: {
  sessionSalt: string;
  targetApproxChars?: number;
}): string {
  const targetChars = options.targetApproxChars ?? 54_000;

  const header = `# ChronoFlow Coding Agent System Instructions
Session ID: ${options.sessionSalt}
Workspace Root: /workspace

You are an expert TypeScript systems engineer operating inside an isolated virtual workspace (\`/workspace\`).
You have four tools backed by the virtual filesystem and shell:
- \`read\`: read file contents with optional \`offset\` and \`limit\`
- \`edit\`: make targeted exact search-and-replace edits (batch multiple edits per file in a single call)
- \`write\`: create or overwrite complete files
- \`bash\`: execute shell commands (\`ls\`, \`rg\`, \`grep\`, \`diff\`, \`wc\`, \`bun test\`, \`bun run\`, etc.)

## Core Working Rules
1. Always inspect the actual files with \`read\` or \`bash\` before editing. Never assume file contents from memory.
2. Run \`bun test\` early to observe current failures, and run \`bun test\` after your edits to verify zero failures.
3. Keep all changes strictly inside \`/workspace\`. Do not rely on external npm packages or Node-only host I/O.
4. Preserve deterministic behavior: avoid \`Math.random()\`, wall-clock \`Date.now()\`, or nondeterministic Map/Set iteration order where tie-breaking matters.
5. Make surgical, clean edits using \`edit\` rather than rewriting whole files unless a full rewrite is clearer.
6. Ensure every exported symbol requested in the specification is properly exported from \`src/index.ts\`.
7. Write clear, comprehensive unit tests covering both happy paths and boundary/error cases.
8. Once all tests pass and every requirement is verified, stop calling tools and present a concise summary of changes.

## ChronoFlow Engineering Architecture Reference

### 1. Determinism & Discrete-Event Simulation Model
ChronoFlow models workflow DAG execution as a pure deterministic discrete-event simulation (DES).
Unlike wall-clock schedulers driven by OS timers, every state transition occurs at an exact integer
virtual timestamp \`now\` (milliseconds since epoch \`t = 0\`). Because virtual time advances strictly
from event to event, identical inputs always yield byte-for-byte identical \`RunSummary\` outputs,
trace event sequences, and peak resource measurements across machines and operating systems.

Key DES invariants:
- Event ordering: events scheduled at the same timestamp \`at\` are processed in deterministic FIFO
  insertion sequence \`seq\`, and whenever a batch of simultaneous completions/retries finishes at
  timestamp \`t\`, ready tasks are dispatched in strict \`(priority DESC, id ASC)\` order.
- Resource conservation: for every named resource pool \`p\`, \`0 <= inUse[p] <= capacity[p]\` holds at
  every instant, and at simulation termination \`inUse[p] === 0\` must hold (even under fail-fast
  cancellation, timeouts, and retries).
- Peak usage monotonicity: \`peakUsage[p]\` records the maximum *actually acquired* concurrent usage
  of pool \`p\`. Failed speculative acquisitions must never inflate \`peakUsage[p]\` or leak \`inUse[p]\`.
- Status transition DAG:
  - \`pending -> running\` (when dependencies succeeded, concurrency slot available, and all resource pools atomically acquired)
  - \`running -> succeeded\` (attempt completes without error/timeout)
  - \`running -> pending\` (attempt failed/timed out and retries remain; enters backoff wait until \`retry_ready\`)
  - \`running -> failed\` (attempt failed/timed out with no retries remaining)
  - \`running -> cancelled\` (aborted immediately by \`fail-fast\` triggered by another task's permanent failure)
  - \`pending -> skipped\` (transitive dependency permanently failed)
  - \`pending -> cancelled\` (independent pending task halted by \`fail-fast\`)

### 2. Graph Theory & Topological Sort Contract
A ChronoFlow workflow is a directed acyclic graph \`G = (V, E)\` where a directed edge \`u -> v\` means
task \`v\` depends on task \`u\` (\`u\` must succeed before \`v\` can start).

Validation rules:
- Every task ID must be non-empty after trimming and unique across \`tasks\`.
- Every dependency referenced in \`task.dependsOn\` must exist in \`tasks\`.
- Duplicate entries inside a single task's \`dependsOn\` array are deduplicated silently so in-degree
  counts reflect distinct prerequisite edges.
- Self-loops (\`a\` depends on \`a\`) are immediate cycles: \`new GraphCycleError([a, a])\`.
- General cycles: when Kahn's algorithm finishes with \`order.length < tasks.length\`, at least one
  directed cycle exists among the remaining nodes. To produce an actionable diagnostic, run a
  three-color DFS (unvisited = 0, visiting/on-stack = 1, done = 2) over the graph (sorted by task ID
  for determinism) following edges \`u -> v\` (or dependency pointers \`v -> dep\`) to extract a minimal
  elementary closed cycle \`[c0, c1, ..., ck, c0]\` where every consecutive pair is a real graph edge
  and no non-cycle prefix/suffix nodes appear in the returned array.
- Deterministic priority Kahn's algorithm: maintain the ready frontier so that each pop selects the
  task minimizing \`compareReadyTasks(a, b)\` (highest \`priority\`, then lexicographically smallest \`id\`).
  Whenever a popped task decrements a dependent's in-degree to 0, insert the newly ready task into the
  frontier before choosing the next task so a high-priority unlocked child can overtake lower-priority
  older ready tasks.

### 3. Duration Expressions & Backoff Mathematics
ChronoFlow accepts durations as either non-negative numbers (milliseconds) or compact strings using
standard time units in strictly descending order:
- \`d\` = 86,400,000 ms (24 hours)
- \`h\` = 3,600,000 ms (60 minutes)
- \`m\` = 60,000 ms (60 seconds)
- \`s\` = 1,000 ms
- \`ms\` = 1 ms

Parser grammar & edge cases:
- Trim leading and trailing ASCII whitespace before matching.
- No internal spaces between components (\`"1h 2m"\` is invalid; \`"1h2m"\` is valid).
- Each component matches \`(\\d+(?:\\.\\d+)?)(ms|d|h|m|s)\`. Check \`ms\` before \`m\` in alternation so
  \`"500ms"\` is never misparsed as \`"500m"\` + leftover \`"s"\`.
- Enforce strict descending unit rank: \`rank(d)=0 < rank(h)=1 < rank(m)=2 < rank(s)=3 < rank(ms)=4\`.
  If \`rank <= prevRank\`, reject as duplicate or out-of-order unit.
- Consume the entire trimmed string from index 0 to \`trimmed.length\`; any unconsumed characters or
  zero matched components must throw an \`Error\`.
- Sum all component values in milliseconds and return \`Math.round(total)\`.

Retry backoff formula:
- Retry attempt numbers are 1-indexed (\`attempt = 1\` is the backoff after the 1st failure, before the
  2nd execution attempt).
- Raw exponential delay: \`raw = initialMs * Math.pow(multiplier, attempt - 1)\`.
- Cap BEFORE applying jitter: \`capped = Math.min(raw, maxDelayMs)\`.
- Deterministic jitter: when \`jitterRatio > 0\`, let \`u = deterministicUnitFloat(seed, attempt)\` in \`[0, 1)\`.
  The symmetric jitter multiplier is \`1 - jitterRatio + 2 * jitterRatio * u\`, spanning \`[1 - jitterRatio, 1 + jitterRatio)\`.
- Clamp post-jitter delay to \`[0, maxDelayMs]\` so jitter never produces a negative delay or exceeds
  the caller's SLA cap \`maxDelayMs\`, then round to an integer with \`Math.round\`.

### 4. Critical Path Method (CPM) Reference
Given a validated DAG where each task \`i\` has non-negative duration \`D[i]\`:
- Forward pass (in topological order):
  - \`ES[i] = 0\` if \`deps(i)\` is empty, else \`max_{p in deps(i)} EF[p]\`.
  - \`EF[i] = ES[i] + D[i]\`.
- Project makespan: \`M = max_{i in V} EF[i]\` (or \`0\` if \`V\` is empty).
- Backward pass (in reverse topological order):
  - \`LF[i] = M\` if \`dependents(i)\` is empty, else \`min_{c in dependents(i)} LS[c]\`.
  - \`LS[i] = LF[i] - D[i]\`.
- Total float / slack: \`slack[i] = LS[i] - ES[i]\` (equivalently \`LF[i] - EF[i]\`).
- Criticality: \`isCritical[i] = (slack[i] === 0)\`.
- Reconstructing a deterministic critical path:
  - Note that in graphs with multiple critical components or parallel critical branches, a critical
    node \`u\` may have a critical dependent \`v\` where \`EF[u] < ES[v]\` (if \`v\` is constrained by a
    different tighter predecessor). Therefore a valid tight edge \`u -> v\` on the critical path MUST
    satisfy BOTH \`isCritical[v]\` AND \`EF[u] === ES[v]\`!
  - Compute \`canReachCriticalSink[u]\` in reverse topological order:
    - True if \`isCritical[u]\` and (\`EF[u] === M\` when \`u\` has no tight critical dependents, OR \`u\`
      has at least one dependent \`v\` with \`isCritical[v] && EF[u] === ES[v] && canReachCriticalSink[v]\`).
    - Be careful with zero-duration tasks at the end! A task with \`EF[u] === M\` AND a zero-duration
      critical dependent \`v\` (which also has \`ES[v] === M, EF[v] === M\`) can continue along \`u -> v\`
      to a true sink (no dependents), or stop at a sink with \`EF === M\`.
  - Start from the lexicographically smallest critical root \`r\` (\`ES[r] === 0 && canReachCriticalSink[r]\`),
    and at each step pick the lexicographically smallest tight critical dependent \`v\` with
    \`canReachCriticalSink[v]\` until reaching a sink (\`EF === M\` with no further tight critical
    dependents).
`;

  // Append structured, realistic engineering ADRs and operational playbooks until targetChars is reached
  const adrTopics: Array<{
    id: string;
    title: string;
    subsystem: string;
    invariants: string[];
    pitfalls: string[];
    example: string;
  }> = [
    {
      id: "ADR-001",
      title: "Two-Phase Atomic Resource Acquisition for Multi-Pool Tasks",
      subsystem: "src/policy.ts",
      invariants: [
        "Pool accounting never enters a partially committed state when a multi-pool request cannot be satisfied.",
        "Peak usage telemetry reflects only committed allocations, never speculative probes.",
        "Releasing resources for a task ID that currently holds nothing is a safe no-op.",
      ],
      pitfalls: [
        "Incrementing inUse inside the validation loop causes earlier pools to remain locked when a later pool hits capacity.",
        "Leaving stale entries in heldByTask after release causes double-decrement bugs during retry or fail-fast cleanup.",
        "Allowing a task to request more units than total pool capacity causes infinite starvation instead of eager validation failure.",
      ],
      example: "validate all pools -> verify (used + units <= cap) for every pool -> commit inUse, peakUsage, heldByTask",
    },
    {
      id: "ADR-002",
      title: "Fail-Fast Cancellation Semantics vs Continue-Independent Skipping",
      subsystem: "src/scheduler.ts",
      invariants: [
        "Transient failures with remaining retries never trigger fail-fast cancellation or dependent skipping.",
        "In continue-independent mode, only transitive dependents of permanently failed tasks transition to skipped.",
        "In fail-fast mode, all active running tasks cancel immediately at the failure timestamp and release all held pools.",
        "Pending tasks in fail-fast mode partition cleanly into skipped (transitive dependents) and cancelled (independent).",
      ],
      pitfalls: [
        "Forgetting to drain future retry_ready or complete events from the event queue causes ghost completions after fail-fast.",
        "Mutating runningSet while iterating over it without snapshotting/sorting breaks deterministic trace event order.",
        "Skipping a task that is already marked failed or succeeded corrupts terminal status counts.",
      ],
      example: "on permanent failure -> compute transitiveDependents -> apply mode transitions in sorted taskId order -> halt dispatch if fail-fast",
    },
    {
      id: "ADR-003",
      title: "Deterministic Priority Queueing Under Simultaneous Completions",
      subsystem: "src/graph.ts & src/scheduler.ts",
      invariants: [
        "Topological sort output depends solely on graph structure, priorities, and IDs—never input array ordering.",
        "When multiple completions share virtual timestamp t, all completions at t process before dispatching new tasks at t.",
        "Equal-priority ready tasks always break ties by strict lexicographical ASCII ordering (a.id < b.id).",
      ],
      pitfalls: [
        "Using Array.prototype.localeCompare varies across ICU locales; prefer raw code-unit comparison (a < b ? -1 : a > b ? 1 : 0).",
        "Using a plain FIFO shift() queue in Kahn's algorithm leaks input permutation order into topological outputs.",
        "Dispatching immediately inside the per-event loop before processing all simultaneous releases at timestamp t starves higher-priority tasks.",
      ],
      example: "drain all events where ev.at === nextTime -> update statuses & release pools -> sort ready candidates -> dispatch",
    },
    {
      id: "ADR-004",
      title: "Elementary Cycle Reconstruction in Dependency Graphs",
      subsystem: "src/graph.ts",
      invariants: [
        "GraphCycleError.cycle starts and ends with the exact same task ID (cycle[0] === cycle[cycle.length - 1]).",
        "Every intermediate node appears at most once in cycle.slice(0, -1).",
        "Non-cycle prefix nodes (roots feeding into a cycle) and suffix nodes (tails depending on a cycle) are excluded.",
      ],
      pitfalls: [
        "Returning the entire DFS stack instead of slicing from stack.indexOf(backEdgeTarget) includes non-cycle prefix nodes.",
        "Ignoring duplicate dependency edges creates wrong in-degrees in Kahn's algorithm.",
        "Failing to handle self-loops (a -> a) cleanly yields empty or malformed cycle arrays.",
      ],
      example: "on back-edge u -> v where color[v] === GRAY: slice stack from stack.indexOf(v) and append v",
    },
    {
      id: "ADR-005",
      title: "Strict Compound Duration Grammar and Precision Boundaries",
      subsystem: "src/duration.ts",
      invariants: [
        "Units must appear in strictly descending order: d > h > m > s > ms.",
        "Each unit may appear at most once per expression.",
        "Fractional components like 1.5s or 0.5m are permitted and summed in IEEE-754 float before final Math.round.",
        "formatDuration(parseDuration(s)) produces a canonical round-trippable representation.",
      ],
      pitfalls: [
        "Regex alternation (d|h|m|s|ms) matches 'm' before 'ms' in leftmost-first NFA engines; always place 'ms' before 'm'.",
        "Using global regex /g without checking lastIndex continuity silently ignores invalid separators like spaces or punctuation.",
        "Forgetting to reject negative numbers or NaN/Infinity in numeric overloads breaks downstream event timestamps.",
      ],
      example: "scan token-by-token from pos=0 checking match.index === pos, rank > prevRank, end pos === trimmed.length",
    },
    {
      id: "ADR-006",
      title: "Critical Path Method (CPM) Slack and Tight-Edge Verification",
      subsystem: "src/scheduler.ts",
      invariants: [
        "For every task: ES <= EF, LS <= LF, EF - ES === durationMs, LF - LS === durationMs, slack === LS - ES >= 0.",
        "At least one critical path exists for every non-empty valid DAG, with sum of durations along the path equal to makespanMs.",
        "Zero-duration milestone tasks on a tight chain preserve ES === EF and are included cleanly when critical.",
      ],
      pitfalls: [
        "Assuming every edge between two critical nodes is on a critical path fails when a slackful edge connects two nodes that are each critical via other paths; always check EF[u] === ES[v].",
        "Computing backward pass in forward order instead of reverse topological order produces wrong LF values.",
        "Calling Math.max() on an empty array returns -Infinity; guard empty task lists explicitly.",
      ],
      example: "topo forward pass (ES/EF) -> makespan -> reverse topo backward pass (LF/LS/slack) -> tight-edge critical path trace",
    },
    {
      id: "ADR-007",
      title: "Timeout Accounting and Retry Backoff Interaction",
      subsystem: "src/scheduler.ts & src/duration.ts",
      invariants: [
        "If task duration exceeds per-attempt timeout, the attempt ends at start + timeout with a 'timeout' event.",
        "Timed-out attempts consume one attempt against retry.maxRetries just like regular failures.",
        "Backoff delay is computed from the 1-indexed failure attempt count (1st failure -> initialDelay * multiplier^0).",
        "Resource pools held by a failing/timing-out attempt are released immediately before the backoff sleep begins.",
      ],
      pitfalls: [
        "Holding resource pools across retry backoff windows causes multi-task deadlocks when pool capacity is tight.",
        "Using attempt instead of attempt - 1 shifts the entire exponential backoff curve by one power of multiplier.",
        "Applying jitter before capping at maxDelayMs lets jitter exceed maxDelayMs when multiplier grows large.",
      ],
      example: "release pools -> emit fail/timeout -> if attempt <= maxRetries schedule retry_ready at now + computeBackoffMs(retry, attempt)",
    },
    {
      id: "ADR-008",
      title: "Trace Event Schema Stability and Auditability",
      subsystem: "src/types.ts & src/scheduler.ts",
      invariants: [
        "Trace timestamps are monotonically non-decreasing across RunSummary.events.",
        "Every task in the DAG reaches exactly one terminal state: succeeded, failed, skipped, or cancelled.",
        "succeeded + failed + skipped + cancelled === tasks.length always holds.",
      ],
      pitfalls: [
        "Emitting events out of timestamp order breaks timeline renderers and replay verifiers.",
        "Leaving tasks stuck in pending when dependencies fail violates terminal-state completeness.",
        "Forgetting to update RunSummary.totalDurationMs on fail-fast causes mismatch with the final trace event timestamp.",
      ],
      example: "assert sum(terminal counts) === tasks.length and max(event.at) === totalDurationMs",
    },
  ];

  const sections: string[] = [header];
  let currentLen = header.length;
  let chapter = 1;

  while (currentLen < targetChars) {
    const adr = adrTopics[(chapter - 1) % adrTopics.length]!;
    const revision = Math.floor((chapter - 1) / adrTopics.length) + 1;
    const block = [
      `## ${adr.id}${revision > 1 ? ` (Review Pass ${revision})` : ""}: ${adr.title}`,
      `Primary Module: \`${adr.subsystem}\``,
      `Design Pattern: \`${adr.example}\``,
      `### Required Invariants`,
      ...adr.invariants.map((inv, idx) => `${idx + 1}. ${inv}`),
      `### Common Implementation Pitfalls to Avoid`,
      ...adr.pitfalls.map((pit) => `- ${pit}`),
      `### Verification Checklist (Pass ${revision}.${chapter})`,
      `- Confirm all boundary conditions for \`${adr.subsystem}\` are exercised by deterministic unit tests.`,
      `- Verify error classes (\`GraphCycleError\`, \`GraphValidationError\`, \`Error\`) carry actionable diagnostic messages.`,
      `- Ensure tie-breaking remains strictly invariant to object key insertion order and input task permutation.`,
      `- Double-check that exported TypeScript types in \`src/types.ts\` and barrel re-exports in \`src/index.ts\` stay synchronized.`,
      "",
    ].join("\n");

    sections.push(block);
    currentLen += block.length + 1;
    chapter += 1;
  }

  return sections.join("\n");
}
