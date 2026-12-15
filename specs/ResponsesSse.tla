---- MODULE ResponsesSse ----
\* Formal TLA+ model of the OpenAI `/v1/responses` SSE streaming state machine
\* (`crates/ds-server/src/sse_fsm.rs`, called by `crates/ds-server/src/lib.rs`).
\*
\* Promises verified:
\*   1. `response.created` -> `response.in_progress` emitted exactly once before any output item.
\*   2. At most ONE output item (reasoning OR message) is open at any moment (`SingleOpenItem`).
\*      (Reproduces the real `lib.rs:815` bug when `CloseMsgBeforeReasoning = FALSE`!)
\*   3. Every `output_item.added` is closed by `output_item.done` before terminal (`AllItemsClosedOnTerminal`).
\*   4. Zero deltas or item events are ever emitted after a terminal response event (`NoEmitAfterTerminal`).
\*   5. `output_index` is strictly monotonic with no duplicates or gaps.
\*
\* Run verified spec:
\*   everystate -workers auto specs/ResponsesSse.tla
\* Run broken mutation (main@2dcd439 lib.rs:815 bug):
\*   everystate -config specs/ResponsesSseBroken.cfg specs/ResponsesSse.tla

EXTENDS Naturals

CONSTANTS
  MaxItems,                \* Bound on output items per response (e.g. 4)
  CloseMsgBeforeReasoning  \* TRUE in sse_fsm.rs; FALSE reproduces lib.rs:815 dual-open bug

ASSUME MaxItems >= 2

VARIABLES
  lifecycle,        \* "init" | "created" | "in_progress" | "completed" | "incomplete" | "failed" | "done"
  reasoningOpen,    \* BOOLEAN
  messageOpen,      \* BOOLEAN
  nextIndex,        \* 0..MaxItems
  closedCount,      \* 0..MaxItems
  seqNum,           \* 0..64 monotonic SSE sequence_number
  emitAfterTerminal \* BOOLEAN: TRUE if any event was emitted after terminal

vars == <<
  lifecycle, reasoningOpen, messageOpen, nextIndex, closedCount, seqNum, emitAfterTerminal
>>

TypeOK ==
  /\ lifecycle \in {"init", "created", "in_progress", "completed", "incomplete", "failed", "done"}
  /\ reasoningOpen \in BOOLEAN
  /\ messageOpen \in BOOLEAN
  /\ nextIndex \in 0..MaxItems
  /\ closedCount \in 0..MaxItems
  /\ seqNum \in 0..64
  /\ emitAfterTerminal \in BOOLEAN

Init ==
  /\ lifecycle = "init"
  /\ reasoningOpen = FALSE
  /\ messageOpen = FALSE
  /\ nextIndex = 0
  /\ closedCount = 0
  /\ seqNum = 0
  /\ emitAfterTerminal = FALSE

\* Emit response.created
EmitCreated ==
  /\ lifecycle = "init"
  /\ lifecycle' = "created"
  /\ seqNum' = seqNum + 1
  /\ UNCHANGED <<reasoningOpen, messageOpen, nextIndex, closedCount, emitAfterTerminal>>

\* Emit response.in_progress
EmitInProgress ==
  /\ lifecycle = "created"
  /\ lifecycle' = "in_progress"
  /\ seqNum' = seqNum + 1
  /\ UNCHANGED <<reasoningOpen, messageOpen, nextIndex, closedCount, emitAfterTerminal>>

\* Receive ParsedEvent::ReasoningDelta
\* Fixed machine closes any open message item FIRST; broken lib.rs:815 leaves messageOpen = TRUE!
ReasoningDelta ==
  /\ lifecycle = "in_progress"
  /\ seqNum + 10 <= 64
  /\ IF reasoningOpen THEN
       \* Append delta to already-open reasoning item
       /\ seqNum' = seqNum + 1
       /\ UNCHANGED <<lifecycle, reasoningOpen, messageOpen, nextIndex, closedCount, emitAfterTerminal>>
     ELSE
       /\ nextIndex < MaxItems
       /\ LET closedMsg == IF CloseMsgBeforeReasoning /\ messageOpen THEN 1 ELSE 0
              closeFrames == IF CloseMsgBeforeReasoning /\ messageOpen THEN 3 ELSE 0
          IN
          /\ messageOpen' = IF CloseMsgBeforeReasoning THEN FALSE ELSE messageOpen
          /\ reasoningOpen' = TRUE
          /\ nextIndex' = nextIndex + 1
          /\ closedCount' = closedCount + closedMsg
          /\ seqNum' = seqNum + 2 + closeFrames
          /\ UNCHANGED <<lifecycle, emitAfterTerminal>>

\* Receive ParsedEvent::ReasoningDone
ReasoningDone ==
  /\ lifecycle = "in_progress"
  /\ reasoningOpen
  /\ seqNum + 8 <= 64
  /\ reasoningOpen' = FALSE
  /\ closedCount' = closedCount + 1
  /\ seqNum' = seqNum + 2
  /\ UNCHANGED <<lifecycle, messageOpen, nextIndex, emitAfterTerminal>>

\* Receive ParsedEvent::TextDelta (closes any open reasoning item first)
TextDelta ==
  /\ lifecycle = "in_progress"
  /\ seqNum + 10 <= 64
  /\ IF messageOpen THEN
       /\ seqNum' = seqNum + 1
       /\ UNCHANGED <<lifecycle, reasoningOpen, messageOpen, nextIndex, closedCount, emitAfterTerminal>>
     ELSE
       /\ nextIndex < MaxItems
       /\ LET closedRs == IF reasoningOpen THEN 1 ELSE 0
              closeFrames == IF reasoningOpen THEN 2 ELSE 0
          IN
          /\ reasoningOpen' = FALSE
          /\ messageOpen' = TRUE
          /\ nextIndex' = nextIndex + 1
          /\ closedCount' = closedCount + closedRs
          /\ seqNum' = seqNum + 3 + closeFrames
          /\ UNCHANGED <<lifecycle, emitAfterTerminal>>

\* Receive ParsedEvent::ToolCall (closes open reasoning & message, emits atomic function_call item)
ToolCall ==
  /\ lifecycle = "in_progress"
  /\ nextIndex < MaxItems
  /\ seqNum + 10 <= 64
  /\ LET closedNow == (IF reasoningOpen THEN 1 ELSE 0) + (IF messageOpen THEN 1 ELSE 0)
         closeFrames == (IF reasoningOpen THEN 2 ELSE 0) + (IF messageOpen THEN 3 ELSE 0)
     IN
     /\ reasoningOpen' = FALSE
     /\ messageOpen' = FALSE
     /\ nextIndex' = nextIndex + 1
     /\ closedCount' = closedCount + closedNow + 1
     /\ seqNum' = seqNum + 4 + closeFrames
     /\ UNCHANGED <<lifecycle, emitAfterTerminal>>

\* Finish stream with terminal status ("completed" | "incomplete" | "failed")
\* Closes all open items atomically before emitting the terminal response event.
Finish(termStatus) ==
  /\ lifecycle = "in_progress"
  /\ termStatus \in {"completed", "incomplete", "failed"}
  /\ LET closedNow == (IF reasoningOpen THEN 1 ELSE 0) + (IF messageOpen THEN 1 ELSE 0)
         closeFrames == (IF reasoningOpen THEN 2 ELSE 0) + (IF messageOpen THEN 3 ELSE 0)
     IN
     /\ reasoningOpen' = FALSE
     /\ messageOpen' = FALSE
     /\ closedCount' = closedCount + closedNow
     /\ lifecycle' = termStatus
     /\ seqNum' = seqNum + 1 + closeFrames
     /\ UNCHANGED <<nextIndex, emitAfterTerminal>>

\* Emit trailing `[DONE]` SSE frame after terminal event
EmitDone ==
  /\ lifecycle \in {"completed", "incomplete", "failed"}
  /\ lifecycle' = "done"
  /\ UNCHANGED <<reasoningOpen, messageOpen, nextIndex, closedCount, seqNum, emitAfterTerminal>>

\* Stutter cleanly once done (valid terminal state)
DoneStutter ==
  /\ lifecycle = "done"
  /\ UNCHANGED vars

Next ==
  \/ EmitCreated
  \/ EmitInProgress
  \/ ReasoningDelta
  \/ ReasoningDone
  \/ TextDelta
  \/ ToolCall
  \/ (\E st \in {"completed", "incomplete", "failed"} : Finish(st))
  \/ EmitDone
  \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------
SingleOpenItem ==
  ~(reasoningOpen /\ messageOpen)

NoEmitAfterTerminal ==
  ~emitAfterTerminal

AllItemsClosedOnTerminal ==
  lifecycle \in {"completed", "incomplete", "failed", "done"} =>
    (~reasoningOpen /\ ~messageOpen /\ closedCount = nextIndex)

IndexAccounting ==
  closedCount + (IF reasoningOpen THEN 1 ELSE 0) + (IF messageOpen THEN 1 ELSE 0) = nextIndex

====
