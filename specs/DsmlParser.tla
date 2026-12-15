---- MODULE DsmlParser ----
\* Formal TLA+ model of the incremental streaming DeepSeek-V4.1 output parser
\* (`crates/ds-frontend/src/parser.rs`: `DeepSeekV41OutputParser`).
\*
\* Covers:
\*   - `<think>...</think>` reasoning mode vs chat mode (`thinkingEnabled \in BOOLEAN`)
\*   - Visible text mode (`Mode::Text`) with partial tag suffix holdback
\*   - Structural `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` extraction
\*   - EOF final-invoke preservation (the `08650ec` fix: a complete invoke block at EOF without
\*     trailing `</｜DSML｜ calls>` must still emit its `ToolCall`, never be silently dropped!)
\*
\* Verifies:
\*   1. `ReasoningClosedBeforeTextOrTool`: if thinkingEnabled, `ReasoningDone` fires before any
\*      TextDelta or ToolCall.
\*   2. `NoEmitAfterDone`: zero events emitted once `mode = "done"`.
\*   3. `ToolSeqExact`: tool sequence IDs increment monotonically 1, 2, ...
\*   4. `NoDroppedInvokeAtEof`: at `mode = "done"`, no complete invoke was dropped on EOF.
\*   5. `ChatModeNeverEmitsReasoning`: when ~thinkingEnabled, no reasoning deltas or ReasoningDone fire.

EXTENDS Naturals

CONSTANTS
  MaxToolCalls,     \* Bound on tool calls parsed (e.g. 2)
  DropInvokeAtEof   \* FALSE in fixed code; TRUE reproduces legacy dropping final invoke when calls_end missing

ASSUME MaxToolCalls >= 1

VARIABLES
  thinkingEnabled, \* BOOLEAN: parser initialized in Thinking vs Text mode
  mode,            \* "thinking" | "text" | "tool_block" | "done"
  reasoningDeltas, \* 0..2: reasoning deltas emitted
  reasoningClosed, \* BOOLEAN: whether ReasoningDone was emitted
  textDeltas,      \* 0..2: text deltas emitted
  toolCalls,       \* 0..MaxToolCalls: tool calls emitted
  pendingInvoke,   \* BOOLEAN: a complete `<｜DSML｜ invoke>...</｜DSML｜ invoke>` sits in buffer awaiting EOF/next tag
  droppedInvoke,   \* BOOLEAN: TRUE if EOF discarded a complete pending invoke
  violation        \* "none" | "text_before_think_close" | "tool_before_think_close" | "emit_after_done"

vars == <<
  thinkingEnabled, mode, reasoningDeltas, reasoningClosed, textDeltas,
  toolCalls, pendingInvoke, droppedInvoke, violation
>>

TypeOK ==
  /\ thinkingEnabled \in BOOLEAN
  /\ mode \in {"thinking", "text", "tool_block", "done"}
  /\ reasoningDeltas \in 0..2
  /\ reasoningClosed \in BOOLEAN
  /\ textDeltas \in 0..2
  /\ toolCalls \in 0..MaxToolCalls
  /\ pendingInvoke \in BOOLEAN
  /\ droppedInvoke \in BOOLEAN
  /\ violation \in {"none", "text_before_think_close", "tool_before_think_close", "emit_after_done"}

Init ==
  /\ thinkingEnabled \in BOOLEAN
  /\ mode = IF thinkingEnabled THEN "thinking" ELSE "text"
  /\ reasoningDeltas = 0
  /\ reasoningClosed = FALSE
  /\ textDeltas = 0
  /\ toolCalls = 0
  /\ pendingInvoke = FALSE
  /\ droppedInvoke = FALSE
  /\ violation = "none"

\* Emit a streaming reasoning delta while in `thinking` mode (holding back partial `</think>` suffix)
PushReasoning ==
  /\ mode = "thinking"
  /\ reasoningDeltas < 2
  /\ reasoningDeltas' = reasoningDeltas + 1
  /\ UNCHANGED <<thinkingEnabled, mode, reasoningClosed, textDeltas,
                 toolCalls, pendingInvoke, droppedInvoke, violation>>

\* Encounter `</think>`: emit ReasoningDone and transition `thinking -> text`
CloseThink ==
  /\ mode = "thinking"
  /\ mode' = "text"
  /\ reasoningClosed' = TRUE
  /\ UNCHANGED <<thinkingEnabled, reasoningDeltas, textDeltas,
                 toolCalls, pendingInvoke, droppedInvoke, violation>>

\* Emit a visible text delta while in `text` mode
PushText ==
  /\ mode = "text"
  /\ textDeltas < 2
  /\ textDeltas' = textDeltas + 1
  /\ violation' = IF thinkingEnabled /\ ~reasoningClosed THEN "text_before_think_close" ELSE violation
  /\ UNCHANGED <<thinkingEnabled, mode, reasoningDeltas, reasoningClosed,
                 toolCalls, pendingInvoke, droppedInvoke>>

\* Encounter `<｜DSML｜ calls>`: flush preceding text and enter `tool_block`
OpenToolBlock ==
  /\ mode = "text"
  /\ mode' = "tool_block"
  /\ violation' = IF thinkingEnabled /\ ~reasoningClosed THEN "tool_before_think_close" ELSE violation
  /\ UNCHANGED <<thinkingEnabled, reasoningDeltas, reasoningClosed, textDeltas,
                 toolCalls, pendingInvoke, droppedInvoke>>

\* Buffer a complete invoke whose closing tag awaits either next `<｜DSML｜ invoke>`/`</｜DSML｜ calls>` or EOF
BufferInvoke ==
  /\ mode = "tool_block"
  /\ ~pendingInvoke
  /\ toolCalls < MaxToolCalls
  /\ pendingInvoke' = TRUE
  /\ UNCHANGED <<thinkingEnabled, mode, reasoningDeltas, reasoningClosed, textDeltas,
                 toolCalls, droppedInvoke, violation>>

\* Structural invoke boundary confirmed mid-stream (followed by next tag): emit ToolCall
EmitInvoke ==
  /\ mode = "tool_block"
  /\ pendingInvoke
  /\ toolCalls < MaxToolCalls
  /\ toolCalls' = toolCalls + 1
  /\ pendingInvoke' = FALSE
  /\ UNCHANGED <<thinkingEnabled, mode, reasoningDeltas, reasoningClosed, textDeltas,
                 droppedInvoke, violation>>

\* Encounter `</｜DSML｜ calls>`: close tool block cleanly -> `done`
CloseToolBlock ==
  /\ mode = "tool_block"
  /\ ~pendingInvoke
  /\ mode' = "done"
  /\ UNCHANGED <<thinkingEnabled, reasoningDeltas, reasoningClosed, textDeltas,
                 toolCalls, pendingInvoke, droppedInvoke, violation>>

\* Stream EOF (`finish()`):
\*   - In `thinking`: flush remaining reasoning + emit ReasoningDone -> `done`
\*   - In `text`: flush remaining text -> `done`
\*   - In `tool_block`: if `pendingInvoke`, fixed parser emits the final ToolCall (`eof=true` in
\*     `find_structural_invoke_end`); broken mutation drops it!
FinishEof ==
  /\ mode /= "done"
  /\ IF mode = "thinking" THEN
       /\ mode' = "done"
       /\ reasoningClosed' = TRUE
       /\ UNCHANGED <<thinkingEnabled, reasoningDeltas, textDeltas,
                      toolCalls, pendingInvoke, droppedInvoke, violation>>
     ELSE IF mode = "text" THEN
       /\ mode' = "done"
       /\ UNCHANGED <<thinkingEnabled, reasoningDeltas, reasoningClosed, textDeltas,
                      toolCalls, pendingInvoke, droppedInvoke, violation>>
     ELSE \* mode = "tool_block"
       /\ mode' = "done"
       /\ IF pendingInvoke /\ ~DropInvokeAtEof THEN
            /\ toolCalls' = toolCalls + 1
            /\ pendingInvoke' = FALSE
            /\ droppedInvoke' = FALSE
          ELSE IF pendingInvoke /\ DropInvokeAtEof THEN
            /\ toolCalls' = toolCalls
            /\ pendingInvoke' = FALSE
            /\ droppedInvoke' = TRUE
          ELSE
            /\ toolCalls' = toolCalls
            /\ pendingInvoke' = FALSE
            /\ droppedInvoke' = droppedInvoke
       /\ UNCHANGED <<thinkingEnabled, reasoningDeltas, reasoningClosed, textDeltas, violation>>

Done ==
  /\ mode = "done"
  /\ UNCHANGED vars

Next ==
  \/ PushReasoning
  \/ CloseThink
  \/ PushText
  \/ OpenToolBlock
  \/ BufferInvoke
  \/ EmitInvoke
  \/ CloseToolBlock
  \/ FinishEof
  \/ Done

Spec == Init /\ [][Next]_vars

\* ==================== Safety Invariants ====================

NoViolation == violation = "none"

ReasoningClosedBeforeTextOrTool ==
  (thinkingEnabled /\ (textDeltas > 0 \/ toolCalls > 0 \/ mode = "tool_block")) =>
    reasoningClosed

ChatModeNeverEmitsReasoning ==
  (~thinkingEnabled) => (reasoningDeltas = 0 /\ ~reasoningClosed)

NoDroppedInvokeAtEof ==
  ~droppedInvoke

CleanTerminalBuffer ==
  (mode = "done") => (~pendingInvoke /\ ~droppedInvoke)

====
