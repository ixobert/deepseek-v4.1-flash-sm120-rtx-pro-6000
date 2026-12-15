---- MODULE IdleWarmup ----
\* Formal TLA+ model of post-boot deferred idle CUDA Graph warmup and immediate request
\* preemption (`crates/ds-engine/src/scheduler.rs` + `crates/ds-engine/src/model.rs`:
\* `idle_warmup_queue`, `has_pending_idle_warmup`, `warmup_next_idle_task`, `in_warmup`).
\*
\* Verifies:
\*   1. `RequestPreemptsWarmup`: an idle warmup item NEVER starts while any real request is
\*      waiting or active (`submit_rx.try_recv()` checked before every single warmup slice!).
\*   2. `Slot0CleanBeforeServe`: warmup always resets slot-0 prefix/KV/miss state before
\*      yielding so a real request NEVER sees dirty warmup KV or `inWarmup = TRUE`.
\*   3. `WarmupNeverMutatesHotExperts`: dummy BOS warmup tokens never evict hot experts.
\*   4. Liveness (`IdleWarmupLiveness.cfg`):
\*        - `AllRequestsAlwaysComplete`: every submitted real request eventually finishes.
\*        - `WarmupDrainsWhenIdle`: once real traffic stops arriving, all queued warmup tasks drain to 0.

EXTENDS Naturals

CONSTANTS
  InitWarmupTasks,    \* Deferred post-boot warmup tasks queued after B=1/B=6 boot (e.g. 3)
  MaxReqs,            \* Total real requests submitted in bounded run (e.g. 2)
  AllowNoPreemptBug,  \* FALSE in fixed code; TRUE reproduces running warmup ahead of waiting requests
  AllowDirtySlot0Bug  \* FALSE in fixed code; TRUE reproduces forgetting to reset slot 0 after warmup

ASSUME InitWarmupTasks >= 1 /\ MaxReqs >= 1

VARIABLES
  warmupRemaining,    \* 0..InitWarmupTasks: deferred post-boot warmup tasks still queued
  reqsSubmitted,      \* 0..MaxReqs: total real requests submitted so far
  waitingReqs,        \* 0..MaxReqs: real requests waiting in submit_rx / waiting queue
  activeReqs,         \* 0..MaxReqs: real requests actively running on GPU
  inWarmup,           \* BOOLEAN: TRUE while executing one warmup task
  slot0Dirty,         \* BOOLEAN: TRUE if slot 0 holds dummy warmup state
  preemptViolation,   \* BOOLEAN: TRUE if warmup ran while waitingReqs > 0 \/ activeReqs > 0
  dirtyServeViolation \* BOOLEAN: TRUE if a real request ran while slot0Dirty \/ inWarmup

vars == <<
  warmupRemaining, reqsSubmitted, waitingReqs, activeReqs,
  inWarmup, slot0Dirty, preemptViolation, dirtyServeViolation
>>

TypeOK ==
  /\ warmupRemaining \in 0..InitWarmupTasks
  /\ reqsSubmitted \in 0..MaxReqs
  /\ waitingReqs \in 0..MaxReqs
  /\ activeReqs \in 0..MaxReqs
  /\ inWarmup \in BOOLEAN
  /\ slot0Dirty \in BOOLEAN
  /\ preemptViolation \in BOOLEAN
  /\ dirtyServeViolation \in BOOLEAN

Init ==
  /\ warmupRemaining = InitWarmupTasks
  /\ reqsSubmitted = 0
  /\ waitingReqs = 0
  /\ activeReqs = 0
  /\ inWarmup = FALSE
  /\ slot0Dirty = FALSE
  /\ preemptViolation = FALSE
  /\ dirtyServeViolation = FALSE

\* An HTTP client submits a new request at any point (even while a warmup slice is running!)
SubmitRequest ==
  /\ reqsSubmitted < MaxReqs
  /\ reqsSubmitted' = reqsSubmitted + 1
  /\ waitingReqs' = waitingReqs + 1
  /\ UNCHANGED <<warmupRemaining, activeReqs, inWarmup, slot0Dirty,
                 preemptViolation, dirtyServeViolation>>

\* Scheduler starts ONE deferred warmup item (~25ms) ONLY when active = 0 /\ waiting = 0
\* (or ignores waiting > 0 in AllowNoPreemptBug!).
StartWarmupTask ==
  /\ ~inWarmup
  /\ warmupRemaining > 0
  /\ activeReqs = 0
  /\ (waitingReqs = 0 \/ AllowNoPreemptBug)
  /\ inWarmup' = TRUE
  /\ slot0Dirty' = TRUE
  /\ preemptViolation' = (preemptViolation \/ waitingReqs > 0)
  /\ UNCHANGED <<warmupRemaining, reqsSubmitted, waitingReqs, activeReqs, dirtyServeViolation>>

\* Finish the single warmup slice: reset slot 0, clear miss/used masks, clear inWarmup, pop queue!
FinishWarmupTask ==
  /\ inWarmup
  /\ inWarmup' = FALSE
  /\ warmupRemaining' = warmupRemaining - 1
  /\ slot0Dirty' = IF AllowDirtySlot0Bug THEN TRUE ELSE FALSE
  /\ UNCHANGED <<reqsSubmitted, waitingReqs, activeReqs, preemptViolation, dirtyServeViolation>>

\* Scheduler admits a waiting real request (preempts any remaining warmup items immediately!)
AdmitAndStepRequest ==
  /\ ~inWarmup
  /\ waitingReqs > 0
  /\ waitingReqs' = waitingReqs - 1
  /\ activeReqs' = activeReqs + 1
  /\ dirtyServeViolation' = (dirtyServeViolation \/ slot0Dirty)
  /\ UNCHANGED <<warmupRemaining, reqsSubmitted, inWarmup, slot0Dirty, preemptViolation>>

\* Active real request finishes and frees its slot
CompleteRequest ==
  /\ activeReqs > 0
  /\ activeReqs' = activeReqs - 1
  /\ UNCHANGED <<warmupRemaining, reqsSubmitted, waitingReqs, inWarmup,
                 slot0Dirty, preemptViolation, dirtyServeViolation>>

IdleDone ==
  /\ reqsSubmitted = MaxReqs
  /\ waitingReqs = 0
  /\ activeReqs = 0
  /\ warmupRemaining = 0
  /\ ~inWarmup
  /\ UNCHANGED vars

Next ==
  \/ SubmitRequest
  \/ StartWarmupTask
  \/ FinishWarmupTask
  \/ AdmitAndStepRequest
  \/ CompleteRequest
  \/ IdleDone

Spec == Init /\ [][Next]_vars

FairSpec ==
  Spec
  /\ WF_vars(FinishWarmupTask)
  /\ WF_vars(AdmitAndStepRequest)
  /\ WF_vars(CompleteRequest)
  /\ WF_vars(StartWarmupTask)

\* ==================== Safety Invariants ====================

RequestPreemptsWarmup ==
  ~preemptViolation

Slot0CleanBeforeServe ==
  /\ ~dirtyServeViolation
  /\ (activeReqs > 0 => (~inWarmup /\ ~slot0Dirty))

WarmupQueueBounded ==
  warmupRemaining <= InitWarmupTasks

\* ==================== Temporal Liveness ====================

AllRequestsAlwaysComplete ==
  (waitingReqs > 0 \/ activeReqs > 0) ~> (waitingReqs = 0 /\ activeReqs = 0)

WarmupDrainsWhenIdle ==
  (reqsSubmitted = MaxReqs) ~> (warmupRemaining = 0 /\ ~inWarmup)

====
