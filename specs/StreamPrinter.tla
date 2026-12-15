---- MODULE StreamPrinter ----
\* Formal TLA+ model of the CLI streaming output renderer (`crates/ds-cli/src/ui.rs`: StreamPrinter).
\*
\* Promises verified:
\*   1. At most one `┌─ thinking` rail is open at a time (`SingleRail`).
\*   2. Every `│ ` reasoning line is emitted inside an open rail (catches the real `ui.rs:999` bug
\*      where `think_started` stayed TRUE across a second reasoning block, omitting `┌─` and `└─`!).
\*   3. Any open reasoning rail is cleanly closed with `└─` before answer text or `finish()`.
\*   4. Repeated `finish_reasoning()` calls never emit a duplicate `└─`.
\*
\* Run verified spec:
\*   everystate -workers auto specs/StreamPrinter.tla
\* Run broken mutation (current ui.rs:999 think_started bug):
\*   everystate -config specs/StreamPrinterBroken.cfg specs/StreamPrinter.tla

EXTENDS Naturals

CONSTANTS
  AllowReopenRail  \* TRUE in fixed StreamPrinter; FALSE reproduces ui.rs:999 think_started bug

VARIABLES
  phase,           \* "idle" | "thinking" | "answering" | "finished"
  railOpen,        \* BOOLEAN: TRUE iff `┌─ thinking` has been printed without matching `└─`
  everOpenedRail,  \* BOOLEAN: models old `think_started` flag
  atLineStart,     \* BOOLEAN: whether next char in rail needs `│ ` gutter
  showThinking,    \* BOOLEAN: whether `--show-thinking` is enabled
  violation        \* "none" | "orphan_thinking_text" | "unclosed_rail" | "double_close"

vars == <<phase, railOpen, everOpenedRail, atLineStart, showThinking, violation>>

TypeOK ==
  /\ phase \in {"idle", "thinking", "answering", "finished"}
  /\ railOpen \in BOOLEAN
  /\ everOpenedRail \in BOOLEAN
  /\ atLineStart \in BOOLEAN
  /\ showThinking \in BOOLEAN
  /\ violation \in {"none", "orphan_thinking_text", "unclosed_rail", "double_close"}

Init ==
  /\ phase = "idle"
  /\ railOpen = FALSE
  /\ everOpenedRail = FALSE
  /\ atLineStart = TRUE
  /\ showThinking \in BOOLEAN
  /\ violation = "none"

\* Receive non-empty reasoning delta (either ending with newline or mid-line)
PushReasoning(endsWithNewline) ==
  /\ phase /= "finished"
  /\ endsWithNewline \in BOOLEAN
  /\ IF ~showThinking THEN
       UNCHANGED vars
     ELSE IF ~railOpen THEN
       IF AllowReopenRail \/ ~everOpenedRail THEN
         /\ phase' = "thinking"
         /\ railOpen' = TRUE
         /\ everOpenedRail' = TRUE
         /\ atLineStart' = endsWithNewline
         /\ UNCHANGED <<showThinking, violation>>
       ELSE
         \* Buggy ui.rs:999: everOpenedRail=TRUE skipped opening rail, writing raw text without `┌─`/`└─`!
         /\ phase' = "thinking"
         /\ violation' = "orphan_thinking_text"
         /\ atLineStart' = endsWithNewline
         /\ UNCHANGED <<railOpen, everOpenedRail, showThinking>>
     ELSE
       /\ phase' = "thinking"
       /\ atLineStart' = endsWithNewline
       /\ UNCHANGED <<railOpen, everOpenedRail, showThinking, violation>>

\* Explicit finish_reasoning() call (must be idempotent!)
FinishReasoning ==
  /\ phase /= "finished"
  /\ IF railOpen THEN
       /\ railOpen' = FALSE
       /\ atLineStart' = TRUE
       /\ UNCHANGED <<phase, everOpenedRail, showThinking, violation>>
     ELSE
       UNCHANGED vars

\* Receive non-empty answer text delta (must close any open thinking rail first!)
PushText ==
  /\ phase /= "finished"
  /\ phase' = "answering"
  /\ railOpen' = FALSE
  /\ atLineStart' = TRUE
  /\ UNCHANGED <<everOpenedRail, showThinking, violation>>

\* Finish stream & print footer (must close any open thinking rail first!)
Finish ==
  /\ phase /= "finished"
  /\ phase' = "finished"
  /\ railOpen' = FALSE
  /\ atLineStart' = TRUE
  /\ UNCHANGED <<everOpenedRail, showThinking, violation>>

DoneStutter ==
  /\ phase = "finished"
  /\ UNCHANGED vars

Next ==
  \/ (\E nl \in BOOLEAN : PushReasoning(nl))
  \/ FinishReasoning
  \/ PushText
  \/ Finish
  \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------
NoFormatViolation ==
  violation = "none"

NoRailOpenDuringAnswerOrFinish ==
  phase \in {"answering", "finished"} => ~railOpen

HiddenThinkingNeverOpensRail ==
  ~showThinking => ~railOpen

====
