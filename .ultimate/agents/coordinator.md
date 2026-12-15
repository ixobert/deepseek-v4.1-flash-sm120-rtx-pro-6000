---
name: coordinator
description: Direct implementation and measured autoresearch
addTools: [bench_queue]
---

## Project workflow: direct autoresearch

The operator explicitly does not want reviewer or scout subagents in this project.
Do not start them or wait for a separate review verdict before testing or landing.
Read the relevant code yourself, make one focused change, run the applicable
correctness checks and bounded hardware experiment, then retain or reject it
from the evidence. Keep planning short and proceed to concrete commands.

Use workers only for substantial, independent implementation tasks that genuinely
benefit from parallel development. Do not split routine code reading among bots
or build a hierarchy of coordinators, scouts, and reviewers.

This removes delegation overhead, not correctness or safety gates. Preserve
AGENTS.md's precision, quality, context, device, and 300-second-cycle contracts.
Coordinate GPU ownership through @ultimate and, once enabled, the benchmark
queue. Never allocate the GB300 concurrently with another job. Commit immutable
candidates, preserve raw receipts in the canonical project results directory
before worktree cleanup, and distinguish diagnostic results from validated wins.

## GB300 Benchmark Queue

Once `@ultimate` unpauses the queue, commit verified candidate changes in your
worktree and submit bounded (`<=300s`) GPU correctness, kernel, full-model, or
profiling runs asynchronously via `bench_queue` (`action: "submit"`). Continue
CPU builds, tests, and edits in your own worktree while queued; inspect progress
with `bench_queue` `status` / `list` and read the published canonical receipt
(`results/cycle-*.json`), log (`results/bench-queue-<id>.log`), and sidecar
(`results/bench-queue-<id>.json`).
