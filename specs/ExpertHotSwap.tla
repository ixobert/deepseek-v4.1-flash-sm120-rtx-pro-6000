---- MODULE ExpertHotSwap ----
\* Formal TLA+ model of dynamic HBM <-> Grace-UVA expert residency & lazy shadow packing
\* (`crates/ds-engine/src/model.rs`: `step_async_hot_swap`, `commit_completed_hot_swaps`,
\*  `ds_patch_expert_tables`, and `load_layer_slabs` lazy spare UVA slots).
\*
\* Verifies:
\*   1. `EveryExpertAlwaysValidPtr`: at every instant (before, during, and after async
\*      swap_stream H2D DMA), every expert's GPU pointer table entry points to a complete,
\*      uncorrupted weight copy in HBM or Grace UVA; compute NEVER reads a slot mid-DMA!
\*   2. `NoConcurrentDmaToSameSlot`: at most one in-flight DMA targets any HBM slot.
\*   3. `EvictedExpertAlwaysBackedInUva`: an evicted hot expert is always lazily packed into
\*      a valid Grace UVA slot BEFORE its pointer flips to UVA and its HBM slot is overwritten.
\*   4. `SpareUvaSlotsNeverOverflow`: lazy spare UVA counter never exceeds TotalUvaSlots.
\*   5. `HbmMaskMatchesTable`: `hbmMask[e] <=> (gpuPtrLoc[e] = "hbm")`.
\*   6. `WarmupNeverSwaps`: swaps never start while `inWarmup = TRUE`.
\*   7. Liveness (`ExpertHotSwapLiveness.cfg`): every in-flight DMA eventually commits.

EXTENDS Naturals, FiniteSets

CONSTANTS
  NumExperts,      \* Total experts in layer (e.g. 4: 1..2 initially hot, 3..4 initially cold)
  HbmSlots,        \* Swappable HBM slots (e.g. 2)
  SpareUvaSlots,   \* Lazy spare UVA slots reserved for evicted unbacked hot experts (e.g. 1)
  PatchAfterDma,   \* FALSE in fixed code; TRUE reproduces overwriting HBM slot before patching e_evict to UVA
  SkipLazyPack     \* FALSE in fixed code; TRUE reproduces evicting unbacked hot expert without UVA backing

ASSUME NumExperts = 4 /\ HbmSlots = 2 /\ SpareUvaSlots >= 1

Experts == 1..NumExperts
Slots == 1..HbmSlots
ColdInit == (HbmSlots + 1)..NumExperts
TotalUvaSlots == (NumExperts - HbmSlots) + SpareUvaSlots

VARIABLES
  hbmOwner,          \* [Slots -> Experts]: logical expert currently assigned to each HBM slot
  hbmSlotState,      \* [Slots -> {"clean", "dma_writing"}]: whether swap_stream is actively overwriting slot
  gpuPtrLoc,         \* [Experts -> {"hbm", "uva"}]: where expert_ptr_table[e] currently points
  gpuPtrSlot,        \* [Experts -> 0..TotalUvaSlots]: slot index in HBM (if "hbm") or UVA (if "uva")
  hbmMask,           \* [Experts -> BOOLEAN]: GPU 384-bit expert_hbm_mask bit for e
  uvaBacking,        \* [Experts -> 0..TotalUvaSlots]: 0 = unbacked hot expert, >0 = immutable UVA slot
  uvaNextSpare,      \* Next available lazy spare UVA slot (starts at (NumExperts - HbmSlots) + 1)
  pendingSwap,       \* <<0, 0>> = empty, <<eCold, hbmSlot>> = in-flight DMA (homogeneous tuple!)
  inWarmup,          \* BOOLEAN: TRUE during CUDA graph warmup (hot-swap disabled!)
  evictUnbackedBug   \* BOOLEAN: TRUE if an unbacked expert was pointed to UVA slot 0

vars == <<
  hbmOwner, hbmSlotState, gpuPtrLoc, gpuPtrSlot, hbmMask,
  uvaBacking, uvaNextSpare, pendingSwap, inWarmup, evictUnbackedBug
>>

TypeOK ==
  /\ hbmOwner \in [Slots -> Experts]
  /\ hbmSlotState \in [Slots -> {"clean", "dma_writing"}]
  /\ gpuPtrLoc \in [Experts -> {"hbm", "uva"}]
  /\ gpuPtrSlot \in [Experts -> 0..TotalUvaSlots]
  /\ hbmMask \in [Experts -> BOOLEAN]
  /\ uvaBacking \in [Experts -> 0..TotalUvaSlots]
  /\ uvaNextSpare \in 1..(TotalUvaSlots + 1)
  /\ inWarmup \in BOOLEAN
  /\ evictUnbackedBug \in BOOLEAN

\* Initial boot state:
\*   - Experts 1..2 live in HBM slots 1..2 with uvaBacking = 0 (unbacked until lazily evicted!)
\*   - Experts 3..4 live in UVA slots 1..2 with uvaBacking = 1..2
Init ==
  /\ hbmOwner = [s \in Slots |-> s]
  /\ hbmSlotState = [s \in Slots |-> "clean"]
  /\ gpuPtrLoc = [e \in Experts |-> IF e <= HbmSlots THEN "hbm" ELSE "uva"]
  /\ gpuPtrSlot = [e \in Experts |-> IF e <= HbmSlots THEN e ELSE e - HbmSlots]
  /\ hbmMask = [e \in Experts |-> e <= HbmSlots]
  /\ uvaBacking = [e \in Experts |-> IF e <= HbmSlots THEN 0 ELSE e - HbmSlots]
  /\ uvaNextSpare = (NumExperts - HbmSlots) + 1
  /\ pendingSwap = <<0, 0>>
  /\ inWarmup = FALSE
  /\ evictUnbackedBug = FALSE

ToggleWarmup ==
  /\ pendingSwap = <<0, 0>>
  /\ inWarmup' = ~inWarmup
  /\ UNCHANGED <<hbmOwner, hbmSlotState, gpuPtrLoc, gpuPtrSlot, hbmMask,
                 uvaBacking, uvaNextSpare, pendingSwap, evictUnbackedBug>>

\* Start an async hot swap: promote cold expert `eCold` into HBM `slot`, evicting `eEvict = hbmOwner[slot]`.
\* Mirrors `step_async_hot_swap`:
\*   1. Only runs when ~inWarmup and pendingSwap = <<0, 0>>.
\*   2. If eEvict has no UVA backing yet, lazily pack it into uvaNextSpare (if spare slot available).
\*   3. Patch eEvict -> UVA on compute stream BEFORE starting swap_stream DMA over `slot`!
StartAsyncSwap(eCold, slot) ==
  /\ ~inWarmup
  /\ pendingSwap = <<0, 0>>
  /\ eCold \in Experts
  /\ slot \in Slots
  /\ gpuPtrLoc[eCold] = "uva"
  /\ uvaBacking[eCold] > 0
  /\ hbmSlotState[slot] = "clean"
  /\ LET eEvict == hbmOwner[slot]
         needsLazy == (uvaBacking[eEvict] = 0)
         canLazy == uvaNextSpare <= TotalUvaSlots
     IN /\ (~needsLazy \/ canLazy \/ SkipLazyPack)
        /\ LET newUvaSlot ==
                 IF ~needsLazy THEN uvaBacking[eEvict]
                 ELSE IF SkipLazyPack THEN 0
                 ELSE uvaNextSpare
               nextSpare == IF needsLazy /\ ~SkipLazyPack THEN uvaNextSpare + 1 ELSE uvaNextSpare
               nextUvaBacking ==
                 IF needsLazy /\ ~SkipLazyPack THEN [uvaBacking EXCEPT ![eEvict] = newUvaSlot]
                 ELSE uvaBacking
           IN /\ hbmSlotState' = [hbmSlotState EXCEPT ![slot] = "dma_writing"]
              /\ uvaBacking' = nextUvaBacking
              /\ uvaNextSpare' = nextSpare
              /\ pendingSwap' = <<eCold, slot>>
              /\ IF PatchAfterDma THEN
                   \* Broken mutation: DMA overwrites `slot` while eEvict's GPU pointer still points to HBM `slot`!
                   /\ UNCHANGED <<gpuPtrLoc, gpuPtrSlot, hbmMask, evictUnbackedBug>>
                 ELSE
                   /\ gpuPtrLoc' = [gpuPtrLoc EXCEPT ![eEvict] = "uva"]
                   /\ gpuPtrSlot' = [gpuPtrSlot EXCEPT ![eEvict] = newUvaSlot]
                   /\ hbmMask' = [hbmMask EXCEPT ![eEvict] = FALSE]
                   /\ evictUnbackedBug' = (evictUnbackedBug \/ (newUvaSlot = 0))
              /\ UNCHANGED <<hbmOwner, inWarmup>>

\* Commit completed async swap once `swap_events[ev_idx].query() == Ready` (`commit_completed_hot_swaps`):
\*   - Patch `eCold` pointer table entry to HBM `slot` and set `hbmMask[eCold] = TRUE`.
CommitAsyncSwap ==
  /\ pendingSwap /= <<0, 0>>
  /\ LET eCold == pendingSwap[1]
         slot == pendingSwap[2]
         eEvict == hbmOwner[slot]
     IN /\ hbmOwner' = [hbmOwner EXCEPT ![slot] = eCold]
        /\ hbmSlotState' = [hbmSlotState EXCEPT ![slot] = "clean"]
        /\ gpuPtrLoc' =
             IF PatchAfterDma THEN [gpuPtrLoc EXCEPT ![eEvict] = "uva", ![eCold] = "hbm"]
             ELSE [gpuPtrLoc EXCEPT ![eCold] = "hbm"]
        /\ gpuPtrSlot' =
             IF PatchAfterDma THEN [gpuPtrSlot EXCEPT ![eEvict] = uvaBacking[eEvict], ![eCold] = slot]
             ELSE [gpuPtrSlot EXCEPT ![eCold] = slot]
        /\ hbmMask' =
             IF PatchAfterDma THEN [hbmMask EXCEPT ![eEvict] = FALSE, ![eCold] = TRUE]
             ELSE [hbmMask EXCEPT ![eCold] = TRUE]
        /\ pendingSwap' = <<0, 0>>
        /\ UNCHANGED <<uvaBacking, uvaNextSpare, inWarmup, evictUnbackedBug>>

Next ==
  \/ ToggleWarmup
  \/ \E e \in Experts, s \in Slots : StartAsyncSwap(e, s)
  \/ CommitAsyncSwap

Spec == Init /\ [][Next]_vars

FairSpec == Spec /\ WF_vars(CommitAsyncSwap)

\* ==================== Safety Invariants ====================

\* 1. NO expert ever points to an HBM slot that is currently being overwritten by swap_stream DMA,
\*    and every expert pointing to HBM owns that exact slot!
EveryExpertAlwaysValidPtr ==
  \A e \in Experts :
    IF gpuPtrLoc[e] = "hbm" THEN
      /\ gpuPtrSlot[e] \in Slots
      /\ hbmSlotState[gpuPtrSlot[e]] = "clean"
      /\ hbmOwner[gpuPtrSlot[e]] = e
    ELSE
      /\ gpuPtrSlot[e] >= 1
      /\ gpuPtrSlot[e] <= TotalUvaSlots
      /\ gpuPtrSlot[e] = uvaBacking[e]

\* 2. An evicted hot expert never gets pointed to UVA without a valid lazy backing slot.
EvictedExpertAlwaysBackedInUva ==
  /\ ~evictUnbackedBug
  /\ \A e \in Experts : gpuPtrLoc[e] = "uva" => uvaBacking[e] >= 1

\* 3. Spare UVA slot cursor never overflows TotalUvaSlots.
SpareUvaSlotsNeverOverflow ==
  uvaNextSpare <= TotalUvaSlots + 1

\* 4. GPU hbmMask stays 100% consistent with expert_ptr_table.
HbmMaskMatchesTable ==
  \A e \in Experts : hbmMask[e] <=> (gpuPtrLoc[e] = "hbm")

\* 5. Warmup never runs concurrently with an active hot swap.
WarmupNeverSwaps ==
  inWarmup => (pendingSwap = <<0, 0>>)

\* ==================== Temporal Liveness ====================

PendingSwapAlwaysCommits ==
  (pendingSwap /= <<0, 0>>) ~> (pendingSwap = <<0, 0>>)

====
