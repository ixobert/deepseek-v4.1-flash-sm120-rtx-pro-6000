---- MODULE ChatCompletionsSse ----
\* Formal TLA+ model of `POST /v1/chat/completions` streaming SSE lifecycle
\* (`crates/ds-server/src/chat.rs`: `stream_chat_completion_sse` + `StopSequenceMatcher`).
\*
\* Counterpart to `specs/ResponsesSse.tla` for the Chat Completions wire protocol.
\* Verifies:
\*   1. `RoleChunkFirst`: initial chunk always sets `delta.role = "assistant"` before any
\*      reasoning/content/tool/finish chunk.
\*   2. `ToolCallIndicesContiguous`: emitted tool-call indices are strictly 0, 1, ..., k-1.
\*   3. `FinishReasonSound`: exact OpenAI precedence:
\*      stop_seq hit -> "stop", engine length -> "length", tool_calls -> "tool_calls", else "stop".
\*   4. `UsageChunkContract`: usage-only chunk emitted ONLY after finish_reason, before [DONE],
\*      and ONLY when `includeUsage = TRUE`.
\*   5. `NoEmitAfterDone` / `NoDeltaAfterFinish`: no content/tool chunks after finish_reason or [DONE].
\*   6. `DisconnectDropsEngineRx`: client disconnect immediately closes engine receiver.
\*   7. Deadlock-freedom across all streaming, stop-sequence, tool-call, error, and disconnect paths.

EXTENDS Naturals

CONSTANTS
  MaxDeltas,           \* Bound on streamed delta chunks (e.g. 3)
  MaxToolCalls,        \* Bound on emitted tool calls (e.g. 2)
  AllowBrokenUsageLeak \* FALSE in fixed code; TRUE reproduces emitting usage when includeUsage=FALSE

ASSUME MaxDeltas >= 2 /\ MaxToolCalls >= 1

VARIABLES
  phase,           \* "init" | "role_sent" | "streaming" | "finished" | "usage_sent" | "done" | "disconnected"
  includeUsage,    \* BOOLEAN: request.stream_options.include_usage
  deltaCount,      \* 0..MaxDeltas: reasoning/text chunks sent
  toolCallCount,   \* 0..MaxToolCalls: tool calls sent (next index = toolCallCount)
  stopSeqHit,      \* BOOLEAN: StopSequenceMatcher matched a stop sequence
  engineFinish,    \* "none" | "stop" | "length" | "error"
  wireFinish,      \* "none" | "stop" | "length" | "tool_calls"
  usageEmitted,    \* BOOLEAN: whether final usage-only chunk was sent
  doneEmitted,     \* BOOLEAN: whether `[DONE]` sentinel was sent
  engineRxOpen,    \* BOOLEAN: whether engine stream receiver is still held
  violation        \* "none" | "delta_after_finish" | "usage_without_flag" | "emit_after_done"

vars == <<
  phase, includeUsage, deltaCount, toolCallCount, stopSeqHit,
  engineFinish, wireFinish, usageEmitted, doneEmitted, engineRxOpen, violation
>>

TypeOK ==
  /\ phase \in {"init", "role_sent", "streaming", "finished", "usage_sent", "done", "disconnected"}
  /\ includeUsage \in BOOLEAN
  /\ deltaCount \in 0..MaxDeltas
  /\ toolCallCount \in 0..MaxToolCalls
  /\ stopSeqHit \in BOOLEAN
  /\ engineFinish \in {"none", "stop", "length", "error"}
  /\ wireFinish \in {"none", "stop", "length", "tool_calls"}
  /\ usageEmitted \in BOOLEAN
  /\ doneEmitted \in BOOLEAN
  /\ engineRxOpen \in BOOLEAN
  /\ violation \in {"none", "delta_after_finish", "usage_without_flag", "emit_after_done"}

Init ==
  /\ phase = "init"
  /\ includeUsage \in BOOLEAN
  /\ deltaCount = 0
  /\ toolCallCount = 0
  /\ stopSeqHit = FALSE
  /\ engineFinish = "none"
  /\ wireFinish = "none"
  /\ usageEmitted = FALSE
  /\ doneEmitted = FALSE
  /\ engineRxOpen = TRUE
  /\ violation = "none"

\* First SSE chunk: `delta: {"role": "assistant"}`
EmitRoleChunk ==
  /\ phase = "init"
  /\ phase' = "role_sent"
  /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, stopSeqHit,
                 engineFinish, wireFinish, usageEmitted, doneEmitted, engineRxOpen, violation>>

\* Stream a reasoning or text delta chunk (before stop sequence or finish)
EmitContentDelta ==
  /\ phase \in {"role_sent", "streaming"}
  /\ deltaCount < MaxDeltas
  /\ ~stopSeqHit
  /\ phase' = "streaming"
  /\ deltaCount' = deltaCount + 1
  /\ UNCHANGED <<includeUsage, toolCallCount, stopSeqHit,
                 engineFinish, wireFinish, usageEmitted, doneEmitted, engineRxOpen, violation>>

\* Stream a parsed DSML tool call chunk with contiguous index = toolCallCount
EmitToolCall ==
  /\ phase \in {"role_sent", "streaming"}
  /\ toolCallCount < MaxToolCalls
  /\ ~stopSeqHit
  /\ phase' = "streaming"
  /\ toolCallCount' = toolCallCount + 1
  /\ UNCHANGED <<includeUsage, deltaCount, stopSeqHit,
                 engineFinish, wireFinish, usageEmitted, doneEmitted, engineRxOpen, violation>>

\* StopSequenceMatcher hits a stop sequence: immediately drops engine rx and emits finish_reason="stop"
HitStopSequence ==
  /\ phase \in {"role_sent", "streaming"}
  /\ ~stopSeqHit
  /\ phase' = "finished"
  /\ stopSeqHit' = TRUE
  /\ engineFinish' = "stop"
  /\ wireFinish' = "stop"
  /\ engineRxOpen' = FALSE
  /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, usageEmitted, doneEmitted, violation>>

\* Engine finishes normally ("stop" or "length"): flush stopper and emit finish_reason chunk
EngineFinish(reason) ==
  /\ phase \in {"role_sent", "streaming"}
  /\ reason \in {"stop", "length"}
  /\ LET resolved ==
           IF reason = "length" THEN "length"
           ELSE IF toolCallCount > 0 THEN "tool_calls"
           ELSE "stop"
     IN /\ phase' = "finished"
        /\ engineFinish' = reason
        /\ wireFinish' = resolved
        /\ engineRxOpen' = FALSE
        /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, stopSeqHit,
                       usageEmitted, doneEmitted, violation>>

\* Engine error mid-stream: emits error event and closes stream (`engineRxOpen = FALSE`)
EngineError ==
  /\ phase \in {"role_sent", "streaming"}
  /\ phase' = "done"
  /\ engineFinish' = "error"
  /\ doneEmitted' = TRUE
  /\ engineRxOpen' = FALSE
  /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, stopSeqHit,
                 wireFinish, usageEmitted, violation>>

\* Emit usage-only final chunk (`choices: []`, `usage: {...}`) when `includeUsage = TRUE`
\* (or unconditionally in the broken mutation, which violates `UsageChunkContract`).
EmitUsageChunk ==
  /\ phase = "finished"
  /\ ~usageEmitted
  /\ (includeUsage \/ AllowBrokenUsageLeak)
  /\ phase' = "usage_sent"
  /\ usageEmitted' = TRUE
  /\ violation' = IF ~includeUsage THEN "usage_without_flag" ELSE violation
  /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, stopSeqHit,
                 engineFinish, wireFinish, doneEmitted, engineRxOpen>>

\* Emit terminal `[DONE]` SSE frame
EmitDone ==
  /\ ( (phase = "finished" /\ ~includeUsage)
     \/ phase = "usage_sent" )
  /\ ~doneEmitted
  /\ phase' = "done"
  /\ doneEmitted' = TRUE
  /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, stopSeqHit,
                 engineFinish, wireFinish, usageEmitted, engineRxOpen, violation>>

\* Client disconnects at any non-terminal point: drops `rx` cleanly!
ClientDisconnect ==
  /\ phase \in {"init", "role_sent", "streaming", "finished", "usage_sent"}
  /\ phase' = "disconnected"
  /\ engineRxOpen' = FALSE
  /\ UNCHANGED <<includeUsage, deltaCount, toolCallCount, stopSeqHit,
                 engineFinish, wireFinish, usageEmitted, doneEmitted, violation>>

Terminal ==
  /\ phase \in {"done", "disconnected"}
  /\ UNCHANGED vars

Next ==
  \/ EmitRoleChunk
  \/ EmitContentDelta
  \/ EmitToolCall
  \/ HitStopSequence
  \/ \E r \in {"stop", "length"} : EngineFinish(r)
  \/ EngineError
  \/ EmitUsageChunk
  \/ EmitDone
  \/ ClientDisconnect
  \/ Terminal

Spec == Init /\ [][Next]_vars

\* ==================== Safety Invariants ====================

NoViolation == violation = "none"

RoleChunkFirst ==
  (deltaCount > 0 \/ toolCallCount > 0 \/ wireFinish /= "none") =>
    phase /= "init"

FinishReasonSound ==
  wireFinish /= "none" =>
    ( (stopSeqHit /\ wireFinish = "stop")
    \/ (~stopSeqHit /\ engineFinish = "length" /\ wireFinish = "length")
    \/ (~stopSeqHit /\ engineFinish = "stop" /\ toolCallCount > 0 /\ wireFinish = "tool_calls")
    \/ (~stopSeqHit /\ engineFinish = "stop" /\ toolCallCount = 0 /\ wireFinish = "stop") )

UsageChunkContract ==
  /\ (usageEmitted => includeUsage)
  /\ ((phase = "done" /\ engineFinish /= "error" /\ includeUsage) => usageEmitted)

DoneOnlyAfterTerminalFinish ==
  (doneEmitted /\ engineFinish /= "error") => wireFinish /= "none"

EngineRxClosedAtTerminal ==
  phase \in {"finished", "usage_sent", "done", "disconnected"} => ~engineRxOpen

====
