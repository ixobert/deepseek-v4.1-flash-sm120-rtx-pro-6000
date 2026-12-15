---- MODULE PrefixCacheThinking ----
\* Formal TLA+ model of DeepSeek-V4.1 prompt thinking-drop semantics
\* (`crates/ds-frontend/src/template.rs`, matching `encoding/encoding.py`)
\* coupled with prefix-cache snapshotting & restore
\* (`crates/ds-engine/src/scheduler.rs`, `crates/ds-engine/src/model.rs`).
\*
\* Verifies:
\*   1. `CachedPrefixExactMatch`: restored KV prefix matches Turn N+1 tokens 100% verbatim
\*      (never restores stale `<think>` KV into a `</think>` drop-thinking turn).
\*   2. `EvenAlignedPartialRestore`: any partial restore stops on an even token index so
\*      ratio-2 MLA compressor pairs [0..cachedLen) have zero live odd-token state.
\*   3. `NeverMissPriorPromptOnNextTurn`: across every (hasTools, clientEchoesThink,
\*      post-decode snapshot) interleaving, Turn t+1 ALWAYS achieves >= (Len(prevPrompt) - 1)
\*      cached tokens — never loses the pre-`<think>` prefix cache hit.
\*   4. `ToolContinuationHitsPostDecode`: when post-decode snapshotting is enabled and a
\*      tool-using client echoes reasoning, Turn t+1 caches the full prior turn (including
\*      `<think> R_t </think> A_t EOS`).
\*   5. Deadlock-freedom across all multi-turn trajectories.
\*
\* Run verified spec:
\*   everystate -workers auto -config specs/PrefixCacheThinking.cfg specs/PrefixCacheThinking.tla
\* Run broken mutation #1 (snapshotting full prompt including `<think>` instead of plen - 1):
\*   everystate -config specs/PrefixCacheThinkingBrokenSnap.cfg specs/PrefixCacheThinking.tla
\* Run broken mutation #2 (overwriting pre-`<think>` snapshot with post-decode snapshot):
\*   everystate -config specs/PrefixCacheThinkingBrokenEvict.cfg specs/PrefixCacheThinking.tla

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  MaxTurns,              \* Number of user turns to explore (e.g. 3)
  SnapshotIncludesThink, \* FALSE in fixed code (saves plen - 1); TRUE reproduces caching `<think>` bug
  AllowPostDecodeSnap,   \* TRUE models future post-decode turn snapshotting
  OverwritePreThinkSnap  \* FALSE in fixed design (keep pre-`<think>` snap); TRUE reproduces eviction bug

ASSUME MaxTurns >= 2

\* Symbolic token alphabet (exact structural positions for DeepSeek-V4.1 prompt encoding)
Tokens == {"BOS", "SYS", "USER", "ASST", "THK_OPEN", "REASON", "THK_CLOSE", "ANS", "EOS"}

\* Longest common prefix length of two sequences (capped at maxLen)
RECURSIVE LcpLen(_, _, _, _)
LcpLen(a, b, idx, maxLen) ==
  IF idx > maxLen \/ idx > Len(a) \/ idx > Len(b) THEN idx - 1
  ELSE IF a[idx] = b[idx] THEN LcpLen(a, b, idx + 1, maxLen)
  ELSE idx - 1

\* Match length of a cached snapshot `snap` against `prompt` under our exact + even-partial rule
\* (`model.rs: restore_prefix_snapshot`):
\*   - Exact match (`lcp = Len(snap)`): restores full `Len(snap)` (even or odd, with live comp_state)
\*   - Partial match (`lcp < Len(snap)`): must floor to EVEN index `(lcp \div 2) * 2`
SnapMatchLen(snap, prompt) ==
  LET maxStrict == Len(prompt) - 1
      lcp == LcpLen(snap, prompt, 1, maxStrict)
  IN IF lcp = Len(snap) THEN lcp
     ELSE (lcp \div 2) * 2

\* Whether `snap` yields an exact (non-partial) match against `prompt`
SnapIsExact(snap, prompt) ==
  LcpLen(snap, prompt, 1, Len(prompt) - 1) = Len(snap)

\* Build the prompt sequence for turn `t` (1-indexed) given `(hasTools, clientEchoesThink)`.
\*   Turn 1: <<BOS, SYS, USER, ASST, THK_OPEN>>
\*   Each prior turn k < t contributes:
\*     - If keepPriorThink: <<THK_OPEN, REASON, THK_CLOSE, ANS, EOS, USER, ASST>>
\*     - Else (drop_thinking or stripped): <<THK_CLOSE, ANS, EOS, USER, ASST>>
\*   Followed by the open generation header `<<THK_OPEN>>`.
\* Note: Turn 1's pre-`<think>` prefix is <<BOS, SYS, USER, ASST>> (len 4, EVEN).
RECURSIVE BuildPriorBody(_, _)
BuildPriorBody(nPrior, keepPriorThink) ==
  IF nPrior = 0 THEN <<>>
  ELSE LET seg == IF keepPriorThink
                  THEN <<"THK_OPEN", "REASON", "THK_CLOSE", "ANS", "EOS", "USER", "ASST">>
                  ELSE <<"THK_CLOSE", "ANS", "EOS", "USER", "ASST">>
       IN BuildPriorBody(nPrior - 1, keepPriorThink) \o seg

BuildPrompt(t, hasTools, clientEchoesThink) ==
  LET dropThinking == ~hasTools
      keepPriorThink == (~dropThinking) /\ clientEchoesThink
      base == <<"BOS", "SYS", "USER", "ASST">>
  IN base \o BuildPriorBody(t - 1, keepPriorThink) \o <<"THK_OPEN">>

\* Post-decode full sequence at the end of turn `t` (before Turn t+1 user message arrives):
\*   prompt(t) \o <<REASON, THK_CLOSE, ANS, EOS>>
BuildPostDecodeSeq(t, hasTools, clientEchoesThink) ==
  BuildPrompt(t, hasTools, clientEchoesThink) \o <<"REASON", "THK_CLOSE", "ANS", "EOS">>

\* Best matching cached length across snapshot set `snaps`
MaxMatchLen(snaps, prompt) ==
  IF snaps = {} THEN 0
  ELSE LET lens == {SnapMatchLen(s, prompt) : s \in snaps}
       IN CHOOSE m \in lens : \A x \in lens : m >= x

VARIABLES
  phase,             \* "init" | "prefilled" | "decoded" | "done"
  turn,              \* 0..MaxTurns
  hasTools,          \* BOOLEAN: whether tools are declared (controls drop_thinking = ~hasTools)
  clientEchoesThink, \* BOOLEAN: whether client echoes prior reasoning items on subsequent turns
  snaps,             \* SUBSET Seq(Tokens): currently resident prefix cache snapshots
  lastPrompt,        \* Seq(Tokens): prompt tokens of the current/last turn
  prevPromptLen,     \* Nat: length of previous turn's prompt (0 on turn 1)
  lastCachedLen,     \* Nat: cached tokens restored on the current turn
  lastRestoreExact,  \* BOOLEAN: whether current turn's restore was an exact snapshot match
  lastRestoreSnap    \* Seq(Tokens): snapshot chosen for restore (<<>> if miss)

vars == <<
  phase, turn, hasTools, clientEchoesThink, snaps,
  lastPrompt, prevPromptLen, lastCachedLen, lastRestoreExact, lastRestoreSnap
>>

TypeOK ==
  /\ phase \in {"init", "prefilled", "decoded", "done"}
  /\ turn \in 0..MaxTurns
  /\ hasTools \in BOOLEAN
  /\ clientEchoesThink \in BOOLEAN
  /\ prevPromptLen \in Nat
  /\ lastCachedLen \in Nat
  /\ lastRestoreExact \in BOOLEAN

Init ==
  /\ phase = "init"
  /\ turn = 0
  /\ hasTools \in BOOLEAN
  /\ clientEchoesThink \in BOOLEAN
  /\ snaps = {}
  /\ lastPrompt = <<>>
  /\ prevPromptLen = 0
  /\ lastCachedLen = 0
  /\ lastRestoreExact = FALSE
  /\ lastRestoreSnap = <<>>

\* Start turn `turn + 1`: format prompt, look up best prefix snapshot, restore KV, and save
\* pre-`<think>` prompt snapshot (`plen - 1`, or full `plen` in broken mutation).
PrefillTurn ==
  /\ phase \in {"init", "decoded"}
  /\ turn < MaxTurns
  /\ LET nextTurn == turn + 1
         prompt == BuildPrompt(nextTurn, hasTools, clientEchoesThink)
         bestLen == MaxMatchLen(snaps, prompt)
         chosenSnap ==
           IF snaps = {} \/ bestLen = 0 THEN <<>>
           ELSE CHOOSE s \in snaps : SnapMatchLen(s, prompt) = bestLen
         isExact == (chosenSnap /= <<>>) /\ SnapIsExact(chosenSnap, prompt)
         newPromptSnap ==
           IF SnapshotIncludesThink THEN prompt
           ELSE SubSeq(prompt, 1, Len(prompt) - 1)
     IN /\ phase' = "prefilled"
        /\ turn' = nextTurn
        /\ prevPromptLen' = Len(lastPrompt)
        /\ lastPrompt' = prompt
        /\ lastCachedLen' = bestLen
        /\ lastRestoreExact' = isExact
        /\ lastRestoreSnap' = chosenSnap
        /\ snaps' = snaps \cup {newPromptSnap}
        /\ UNCHANGED <<hasTools, clientEchoesThink>>

\* Complete decode for `turn`: generate `<think> REASON </think> ANS EOS`.
\* If `AllowPostDecodeSnap` is TRUE, also snapshot the post-decode turn state.
\* In the broken mutation (`OverwritePreThinkSnap = TRUE`), this replaces the pre-`<think>`
\* prompt snapshot instead of retaining both.
DecodeTurn ==
  /\ phase = "prefilled"
  /\ LET preThinkSnap ==
           IF SnapshotIncludesThink THEN lastPrompt
           ELSE SubSeq(lastPrompt, 1, Len(lastPrompt) - 1)
         postSnap == BuildPostDecodeSeq(turn, hasTools, clientEchoesThink)
         nextSnaps ==
           IF ~AllowPostDecodeSnap THEN snaps
           ELSE IF OverwritePreThinkSnap THEN (snaps \ {preThinkSnap}) \cup {postSnap}
           ELSE snaps \cup {postSnap}
     IN /\ phase' = IF turn = MaxTurns THEN "done" ELSE "decoded"
        /\ snaps' = nextSnaps
        /\ UNCHANGED <<turn, hasTools, clientEchoesThink,
                       lastPrompt, prevPromptLen, lastCachedLen,
                       lastRestoreExact, lastRestoreSnap>>

\* Terminal stuttering step (deadlock-freedom check)
Done ==
  /\ phase = "done"
  /\ UNCHANGED vars

Next ==
  \/ PrefillTurn
  \/ DecodeTurn
  \/ Done

Spec == Init /\ [][Next]_vars

\* ==================== Safety Invariants ====================

\* 1. Every restored token position matches the new prompt verbatim (no stale `<think>` KV!).
CachedPrefixExactMatch ==
  lastCachedLen > 0 =>
    /\ lastCachedLen < Len(lastPrompt)
    /\ lastCachedLen <= Len(lastRestoreSnap)
    /\ \A i \in 1..lastCachedLen : lastRestoreSnap[i] = lastPrompt[i]

\* 2. Partial restores MUST stop on an even boundary so ratio-2 MLA pairs are complete.
EvenAlignedPartialRestore ==
  (lastCachedLen > 0 /\ ~lastRestoreExact) => (lastCachedLen % 2 = 0)

\* 3. On Turn >= 2, prefix cache MUST hit at least the full previous turn's pre-`<think>` prompt
\*    (`prevPromptLen - 1`) — regardless of `drop_thinking`, `hasTools`, `clientEchoesThink`,
\*    or post-decode snapshotting!
NeverMissPriorPromptOnNextTurn ==
  (phase \in {"prefilled", "decoded", "done"} /\ turn >= 2) =>
    lastCachedLen >= prevPromptLen - 1

\* 4. When post-decode snapshotting is enabled AND tools keep thinking AND client echoes it,
\*    Turn >= 2 MUST reuse the entire previous turn's post-decode KV (`prevPromptLen + 4` tokens:
\*    `THK_OPEN + REASON + THK_CLOSE + ANS + EOS`, zero re-prefill of prior reasoning/tool call!).
ToolContinuationHitsPostDecode ==
  (AllowPostDecodeSnap /\ phase \in {"prefilled", "decoded", "done"} /\ turn >= 2 /\ hasTools /\ clientEchoesThink) =>
    lastCachedLen >= prevPromptLen + 4

\* 5. Fixed snapshot policy never stores a prompt snapshot whose final token is `THK_OPEN`
\*    (unless it is a longer post-decode snapshot ending in `EOS`).
PreThinkSnapStopsBeforeThink ==
  \A s \in snaps : Len(s) > 0 => s[Len(s)] /= "THK_OPEN"

====
