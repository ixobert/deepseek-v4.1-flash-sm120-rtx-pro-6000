---- MODULE SchedulerLane ----
\* Formal TLA+ model of the continuous-batching scheduler & lane/KV/DSpark state machine
\* (`crates/ds-engine/src/lane.rs` + `crates/ds-engine/src/scheduler.rs`).
\*
\* Verifies:
\*   1. Exact KV block conservation & decode-reservation safety across admit/decode/finish/abort
\*   2. Bounded prefill fairness (decode cannot be starved by continuous prefill chunks)
\*   3. DSpark-5 MTP sync soundness (never runs speculative decode on unsynced/stale MTP KV)
\*   4. Clean slot teardown on completion, max_tokens truncation, or client disconnect/abort
\*
\* Run verified spec:
\*   everystate -workers auto specs/SchedulerLane.tla
\* Run broken mutation (forgetting reservation release on abort):
\*   everystate -config specs/SchedulerLaneBroken.cfg specs/SchedulerLane.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
  MaxSlots,             \* Number of concurrent sequence slots (e.g. 3)
  KvTotal,              \* Total paged KV blocks available (e.g. 6)
  ReleaseReserveOnAbort \* TRUE in fixed code; FALSE reproduces reservation leak bug

ASSUME MaxSlots >= 2 /\ KvTotal >= 4

Slots == 1..MaxSlots

RECURSIVE SumFn(_, _)
SumFn(f, S) ==
  IF S = {} THEN 0
  ELSE LET x == CHOOSE y \in S : TRUE
       IN f[x] + SumFn(f, S \ {x})

VARIABLES
  slotPhase,      \* [Slots -> {"idle", "prefill", "decode"}]
  kvAlloc,        \* [Slots -> 0..KvTotal] blocks physically allocated to slot
  kvReserved,     \* [Slots -> 0..KvTotal] blocks reserved for slot's remaining decode allowance
  kvFree,         \* 0..KvTotal unallocated KV blocks
  totalReserved,  \* 0..KvTotal aggregate reserved decode blocks across active slots
  dsparkSynced,   \* [Slots -> BOOLEAN] whether slot's 3-layer DSpark MTP KV matches backbone KV
  laneTurn,       \* "prefill" | "decode" (mirrors `lane::Turn`)
  lastLane,       \* "prefill" | "decode" | "batched" (mirrors `lane::Lane`)
  prefillStreak,  \* consecutive prefill iterations while >=1 slot was waiting to decode
  dsparkViolation \* TRUE if DSpark ever ran on unsynced or multi-stream state

vars == <<
  slotPhase, kvAlloc, kvReserved, kvFree, totalReserved,
  dsparkSynced, laneTurn, lastLane, prefillStreak, dsparkViolation
>>

ActiveSlots == {s \in Slots : slotPhase[s] /= "idle"}
PrefillSlots == {s \in Slots : slotPhase[s] = "prefill"}
DecodeSlots == {s \in Slots : slotPhase[s] = "decode"}

TypeOK ==
  /\ slotPhase \in [Slots -> {"idle", "prefill", "decode"}]
  /\ kvAlloc \in [Slots -> 0..KvTotal]
  /\ kvReserved \in [Slots -> 0..KvTotal]
  /\ kvFree \in 0..KvTotal
  /\ totalReserved \in 0..KvTotal
  /\ dsparkSynced \in [Slots -> BOOLEAN]
  /\ laneTurn \in {"prefill", "decode"}
  /\ lastLane \in {"prefill", "decode", "batched"}
  /\ prefillStreak \in 0..3
  /\ dsparkViolation \in BOOLEAN

Init ==
  /\ slotPhase = [s \in Slots |-> "idle"]
  /\ kvAlloc = [s \in Slots |-> 0]
  /\ kvReserved = [s \in Slots |-> 0]
  /\ kvFree = KvTotal
  /\ totalReserved = 0
  /\ dsparkSynced = [s \in Slots |-> FALSE]
  /\ laneTurn = "prefill"
  /\ lastLane = "batched"
  /\ prefillStreak = 0
  /\ dsparkViolation = FALSE

\* Admit a new request into idle slot `s`, allocating 1 prompt block and reserving 1 decode block.
\* Mirrors `scheduler.rs: admit_waiting_sequences`.
Admit(s) ==
  /\ slotPhase[s] = "idle"
  /\ kvFree >= totalReserved + 2
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "prefill"]
  /\ kvAlloc' = [kvAlloc EXCEPT ![s] = 1]
  /\ kvReserved' = [kvReserved EXCEPT ![s] = 1]
  /\ kvFree' = kvFree - 1
  /\ totalReserved' = totalReserved + 1
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = FALSE]
  /\ UNCHANGED <<laneTurn, lastLane, prefillStreak, dsparkViolation>>

\* Lane selects Prefill (`lane::step` when has_prefill /\ (~has_decode \/ laneTurn = "prefill")).
\* Advances an intermediate prefill chunk (stays in "prefill").
\* One slice of an image encode (`scheduler.rs`: `needs_image_encode` + `encode_images_step`) is
\* this same action: the slot stays in "prefill", no KV moves, and the turn passes to decode, so a
\* multi-slice encode is bounded by `NoDecodeStarvation` exactly like a multi-chunk prompt.
PrefillChunk(s) ==
  /\ slotPhase[s] = "prefill"
  /\ (DecodeSlots = {} \/ laneTurn = "prefill")
  /\ laneTurn' = "decode"
  /\ lastLane' = "prefill"
  /\ prefillStreak' = IF DecodeSlots /= {} THEN prefillStreak + 1 ELSE 0
  /\ UNCHANGED <<slotPhase, kvAlloc, kvReserved, kvFree, totalReserved,
                 dsparkSynced, dsparkViolation>>

\* Final prefill chunk completes for slot `s`: transitions to "decode" and seeds DSpark KV (`synced \in BOOLEAN`).
PrefillFinish(s, synced) ==
  /\ slotPhase[s] = "prefill"
  /\ synced \in BOOLEAN
  /\ (DecodeSlots = {} \/ laneTurn = "prefill")
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "decode"]
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = synced]
  /\ laneTurn' = "decode"
  /\ lastLane' = "prefill"
  /\ prefillStreak' = IF DecodeSlots /= {} THEN prefillStreak + 1 ELSE 0
  /\ UNCHANGED <<kvAlloc, kvReserved, kvFree, totalReserved, dsparkViolation>>

\* Single- or 2-stream DSpark-5 fast path (`scheduler.rs:677..740`): requires 1 or 2 decoding slots
\* with `dsparkSynced[s] = TRUE` on every participating slot. Consumes 1 reserved decode block if available.
DecodeDsparkB1(s) ==
  /\ ActiveSlots = {s}
  /\ slotPhase[s] = "decode"
  /\ dsparkSynced[s] = TRUE
  /\ (PrefillSlots = {} \/ laneTurn = "decode")
  /\ LET useRes == IF kvReserved[s] > 0 /\ kvFree > 0 THEN 1 ELSE 0
     IN
     /\ kvAlloc' = [kvAlloc EXCEPT ![s] = @ + useRes]
     /\ kvReserved' = [kvReserved EXCEPT ![s] = @ - useRes]
     /\ kvFree' = kvFree - useRes
     /\ totalReserved' = totalReserved - useRes
     /\ laneTurn' = "prefill"
     /\ lastLane' = "decode"
     /\ prefillStreak' = 0
     /\ dsparkViolation' = (dsparkViolation \/ ~dsparkSynced[s] \/ Cardinality(ActiveSlots) /= 1)
     /\ UNCHANGED <<slotPhase, dsparkSynced>>

DecodeDsparkB2(s1, s2) ==
  /\ s1 /= s2
  /\ DecodeSlots = {s1, s2}
  /\ dsparkSynced[s1] /\ dsparkSynced[s2]
  /\ (PrefillSlots = {} \/ laneTurn = "decode")
  /\ laneTurn' = "prefill"
  /\ lastLane' = "decode"
  /\ prefillStreak' = 0
  /\ dsparkViolation' = (dsparkViolation \/ ~dsparkSynced[s1] \/ ~dsparkSynced[s2])
  /\ UNCHANGED <<slotPhase, kvAlloc, kvReserved, kvFree, totalReserved, dsparkSynced>>

\* Batched decode step across all decoding slots (`scheduler.rs:748`).
\* Invalidates `dsparkSynced` on all decoding slots because batched verify does not advance MTP KV.
DecodeBatched ==
  /\ DecodeSlots /= {}
  /\ (PrefillSlots = {} \/ laneTurn = "decode")
  /\ dsparkSynced' = [s \in Slots |-> IF s \in DecodeSlots THEN FALSE ELSE dsparkSynced[s]]
  /\ laneTurn' = "prefill"
  /\ lastLane' = "decode"
  /\ prefillStreak' = 0
  /\ UNCHANGED <<slotPhase, kvAlloc, kvReserved, kvFree, totalReserved, dsparkViolation>>

\* Normal completion of a decoding slot `s`: releases all allocated KV blocks and remaining reservations.
CompleteDecode(s) ==
  /\ slotPhase[s] = "decode"
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "idle"]
  /\ kvFree' = kvFree + kvAlloc[s]
  /\ totalReserved' = totalReserved - kvReserved[s]
  /\ kvAlloc' = [kvAlloc EXCEPT ![s] = 0]
  /\ kvReserved' = [kvReserved EXCEPT ![s] = 0]
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = FALSE]
  /\ UNCHANGED <<laneTurn, lastLane, prefillStreak, dsparkViolation>>

\* Client disconnect / mid-prefill or mid-decode abort of slot `s`.
\* Mirrors `scheduler.rs: cleanup_cancelled_sequences` & error cleanup paths.
AbortSlot(s) ==
  /\ slotPhase[s] \in {"prefill", "decode"}
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "idle"]
  /\ kvFree' = kvFree + kvAlloc[s]
  /\ totalReserved' = IF ReleaseReserveOnAbort
                      THEN totalReserved - kvReserved[s]
                      ELSE totalReserved
  /\ kvAlloc' = [kvAlloc EXCEPT ![s] = 0]
  /\ kvReserved' = [kvReserved EXCEPT ![s] = 0]
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = FALSE]
  /\ UNCHANGED <<laneTurn, lastLane, prefillStreak, dsparkViolation>>

Next ==
  \/ (\E s \in Slots : Admit(s) \/ PrefillChunk(s)
                       \/ (\E syn \in BOOLEAN : PrefillFinish(s, syn))
                       \/ DecodeDsparkB1(s) \/ CompleteDecode(s) \/ AbortSlot(s))
  \/ (\E s1, s2 \in Slots : DecodeDsparkB2(s1, s2))
  \/ DecodeBatched

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------
KvAccountingExact ==
  /\ kvFree + SumFn(kvAlloc, Slots) = KvTotal
  /\ totalReserved = SumFn(kvReserved, Slots)
  /\ totalReserved <= kvFree

NoDecodeStarvation ==
  prefillStreak <= 1

DsparkSyncSoundness ==
  ~dsparkViolation

CleanIdleSlots ==
  \A s \in Slots :
    slotPhase[s] = "idle" => (kvAlloc[s] = 0 /\ kvReserved[s] = 0 /\ ~dsparkSynced[s])

====
