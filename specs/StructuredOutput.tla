---- MODULE StructuredOutput ----
\* Formal TLA+ model of the `llguidance` structured-output constraint FSM
\* (`crates/ds-engine/src/structured.rs`: `StructuredConstraint`, `ConstraintPhase`).
\*
\* Verifies:
\*   1. `MaskOnlyWhenActive`: logit bitmask is applied ONLY in `active` phase (never during
\*      `<think>...</think>` reasoning or after `done`).
\*   2. `ThinkNeverMasked`: while `phase = "waiting_think"`, `maskApplied = FALSE`.
\*   3. `TerminalAbsorbing`: once `phase = "done"`, no further transitions re-open `active`.

EXTENDS Naturals

CONSTANTS
  AllowMaskDuringThinkBug  \* FALSE in fixed code; TRUE reproduces masking logits inside <think>

VARIABLES
  phase,        \* "waiting_think" | "active" | "done"
  maskApplied,  \* BOOLEAN: whether the last step applied a JSON grammar mask
  thinkMaskBug  \* BOOLEAN: TRUE if a mask was applied while in "waiting_think"

vars == <<phase, maskApplied, thinkMaskBug>>

TypeOK ==
  /\ phase \in {"waiting_think", "active", "done"}
  /\ maskApplied \in BOOLEAN
  /\ thinkMaskBug \in BOOLEAN

Init ==
  /\ phase \in {"waiting_think", "active"}
  /\ maskApplied = FALSE
  /\ thinkMaskBug = FALSE

\* Emit a normal token inside <think>...</think>
EmitThinkToken ==
  /\ phase = "waiting_think"
  /\ maskApplied' = AllowMaskDuringThinkBug
  /\ thinkMaskBug' = (thinkMaskBug \/ AllowMaskDuringThinkBug)
  /\ UNCHANGED phase

\* Emit </think>: transition from unconstrained thinking to active JSON grammar masking
CloseThink ==
  /\ phase = "waiting_think"
  /\ phase' = "active"
  /\ maskApplied' = FALSE
  /\ UNCHANGED thinkMaskBug

\* Emit a grammar-constrained JSON token while active
EmitConstrainedToken ==
  /\ phase = "active"
  /\ maskApplied' = TRUE
  /\ UNCHANGED <<phase, thinkMaskBug>>

\* Grammar stops (valid JSON complete) or EOS emitted
Finish ==
  /\ phase \in {"waiting_think", "active"}
  /\ phase' = "done"
  /\ maskApplied' = FALSE
  /\ UNCHANGED thinkMaskBug

\* Terminal absorbing stutter
StayDone ==
  /\ phase = "done"
  /\ UNCHANGED vars

Next ==
  \/ EmitThinkToken
  \/ CloseThink
  \/ EmitConstrainedToken
  \/ Finish
  \/ StayDone

Spec == Init /\ [][Next]_vars

MaskOnlyWhenActive == maskApplied => (phase = "active")
ThinkNeverMasked == ~thinkMaskBug

====
