---- MODULE KvCachePool ----
\* Formal TLA+ model of `PagedKvAllocator` + `IntrusiveFreeList`
\* (`crates/ds-engine/src/kv_block.rs` + `crates/ds-engine/src/kv_cache.rs`).
\*
\* Verifies:
\*   1. `BlockConservation`: |freeList| + |pinnedBlocks| = NumBlocks and freeList has no duplicates.
\*   2. `FreeListMatchesZeroRef`: block b is in freeList <=> refCount[b] = 0 (exact IntrusiveFreeList invariant).
\*   3. `HashIndexExact`: hashIndex[h] = b => b \in 1..NumBlocks /\ blockHash[b] = h, and
\*      blockHash[b] = h => hashIndex[h] = b (zero stale prefix-hash pointers after LRU eviction!).
\*   4. `SeqRefCountsExact`: refCount[b] equals the exact number of active sequence holdings of block b.
\*   5. `NeverEvictPinned`: LRU allocation NEVER recycles a block with refCount > 0.
\*   6. Deadlock-freedom across concurrent alloc, prefix-hit share, release, and LRU eviction.

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  NumBlocks,          \* Physical KV blocks in pool (e.g. 3)
  NumSeqs,            \* Concurrent sequences sharing blocks (e.g. 2)
  NumHashes,          \* Distinct content hashes (e.g. 3)
  BrokenEvictPinned,  \* FALSE in fixed code; TRUE reproduces evicting a refCount > 0 block
  BrokenStaleHash     \* FALSE in fixed code; TRUE reproduces forgetting to clear oldHash on recycle

ASSUME NumBlocks >= 2 /\ NumSeqs >= 2 /\ NumHashes >= 2

Blocks == 1..NumBlocks
Seqs == 1..NumSeqs
Hashes == 1..NumHashes

\* Helper: set of elements in sequence `seq`
Range(seq) == {seq[i] : i \in 1..Len(seq)}

\* Helper: remove first occurrence of `elem` from sequence `seq`
RECURSIVE RemoveElem(_, _)
RemoveElem(seq, elem) ==
  IF Len(seq) = 0 THEN <<>>
  ELSE IF Head(seq) = elem THEN Tail(seq)
  ELSE <<Head(seq)>> \o RemoveElem(Tail(seq), elem)

\* Helper: count how many sequences currently hold block `b`
RECURSIVE CountHolders(_, _, _)
CountHolders(held, b, S) ==
  IF S = {} THEN 0
  ELSE LET s == CHOOSE x \in S : TRUE
           c == IF b \in held[s] THEN 1 ELSE 0
       IN c + CountHolders(held, b, S \ {s})

VARIABLES
  freeList,       \* Seq(Blocks): LRU queue of zero-ref blocks (Head = oldest/evict next, Tail = newest)
  refCount,       \* [Blocks -> 0..NumSeqs]: reference count of each block
  blockHash,      \* [Blocks -> 0..NumHashes]: 0 = unhashed, 1..NumHashes = cached prefix hash
  hashIndex,      \* [Hashes -> 0..NumBlocks]: 0 = absent, 1..NumBlocks = resident block ID
  seqHeld,        \* [Seqs -> SUBSET Blocks]: physical blocks currently held by each sequence
  evictViolation  \* BOOLEAN: TRUE if a pinned block was ever evicted

vars == <<freeList, refCount, blockHash, hashIndex, seqHeld, evictViolation>>

TypeOK ==
  /\ freeList \in Seq(Blocks)
  /\ Len(freeList) <= NumBlocks
  /\ refCount \in [Blocks -> 0..NumSeqs]
  /\ blockHash \in [Blocks -> 0..NumHashes]
  /\ hashIndex \in [Hashes -> 0..NumBlocks]
  /\ seqHeld \in [Seqs -> SUBSET Blocks]
  /\ evictViolation \in BOOLEAN

\* Initial free list <<1, 2, ..., NumBlocks>>
InitFreeList == [i \in 1..NumBlocks |-> i]

Init ==
  /\ freeList = InitFreeList
  /\ refCount = [b \in Blocks |-> 0]
  /\ blockHash = [b \in Blocks |-> 0]
  /\ hashIndex = [h \in Hashes |-> 0]
  /\ seqHeld = [s \in Seqs |-> {}]
  /\ evictViolation = FALSE

\* Sequence `s` hits an existing cached prefix block for hash `h` (`match_prefix`):
\*   - If refCount[b] = 0, O(1) IntrusiveFreeList::remove(b) takes it out of freeList.
\*   - If refCount[b] > 0, shares the already-pinned block across concurrent sequences!
MatchPrefixHit(s, h) ==
  /\ h \in Hashes
  /\ hashIndex[h] /= 0
  /\ LET b == hashIndex[h]
     IN /\ b \notin seqHeld[s]
        /\ freeList' = IF refCount[b] = 0 THEN RemoveElem(freeList, b) ELSE freeList
        /\ refCount' = [refCount EXCEPT ![b] = @ + 1]
        /\ seqHeld' = [seqHeld EXCEPT ![s] = @ \cup {b}]
        /\ UNCHANGED <<blockHash, hashIndex, evictViolation>>

\* Sequence `s` allocates a block (popping oldest LRU entry from `freeList`), clearing any
\* evicted hash from `hashIndex` (unless `BrokenStaleHash = TRUE`), and optionally tagging
\* the newly allocated block with `newH` (0 = unhashed decode block, 1..NumHashes = prefix block).
AllocBlock(s, newH) ==
  /\ Len(freeList) > 0
  /\ newH \in 0..NumHashes
  /\ IF newH = 0 THEN TRUE ELSE hashIndex[newH] = 0
  /\ LET b == Head(freeList)
         oldH == blockHash[b]
         hiAfterClear ==
           IF oldH /= 0 /\ ~BrokenStaleHash THEN [hashIndex EXCEPT ![oldH] = 0]
           ELSE hashIndex
         hiFinal ==
           IF newH /= 0 THEN [hiAfterClear EXCEPT ![newH] = b]
           ELSE hiAfterClear
     IN /\ b \notin seqHeld[s]
        /\ freeList' = Tail(freeList)
        /\ refCount' = [refCount EXCEPT ![b] = 1]
        /\ blockHash' = [blockHash EXCEPT ![b] = newH]
        /\ hashIndex' = hiFinal
        /\ seqHeld' = [seqHeld EXCEPT ![s] = @ \cup {b}]
        /\ UNCHANGED evictViolation

\* Broken mutation: forcefully evict a pinned block when freeList is empty!
BrokenForceEvictPinned(s) ==
  /\ BrokenEvictPinned
  /\ Len(freeList) = 0
  /\ \E b \in Blocks :
       /\ refCount[b] > 0
       /\ b \notin seqHeld[s]
       /\ evictViolation' = TRUE
       /\ UNCHANGED <<freeList, refCount, blockHash, hashIndex, seqHeld>>

\* Sequence `s` releases held block `b` (`release_blocks`):
\*   - Decrements refCount[b].
\*   - When refCount[b] reaches 0, appends `b` to `freeList` tail (LRU) while KEEPING
\*     `blockHash[b]` in `hashIndex` so future requests can still get a prefix cache hit!
ReleaseBlock(s, b) ==
  /\ b \in seqHeld[s]
  /\ LET newRef == refCount[b] - 1
     IN /\ refCount' = [refCount EXCEPT ![b] = newRef]
        /\ freeList' = IF newRef = 0 THEN Append(freeList, b) ELSE freeList
        /\ seqHeld' = [seqHeld EXCEPT ![s] = @ \ {b}]
        /\ UNCHANGED <<blockHash, hashIndex, evictViolation>>

Next ==
  \/ \E s \in Seqs, h \in Hashes : MatchPrefixHit(s, h)
  \/ \E s \in Seqs, h \in 0..NumHashes : AllocBlock(s, h)
  \/ \E s \in Seqs : BrokenForceEvictPinned(s)
  \/ \E s \in Seqs, b \in Blocks : ReleaseBlock(s, b)

Spec == Init /\ [][Next]_vars

\* ==================== Safety Invariants ====================

NeverEvictPinned == ~evictViolation

\* No duplicate block IDs in IntrusiveFreeList
FreeListUnique ==
  Cardinality(Range(freeList)) = Len(freeList)

\* Block b is in IntrusiveFreeList iff refCount[b] = 0
FreeListMatchesZeroRef ==
  \A b \in Blocks : (b \in Range(freeList)) <=> (refCount[b] = 0)

\* Conservation: |freeList| + |pinned| = NumBlocks
BlockConservation ==
  Len(freeList) + Cardinality({b \in Blocks : refCount[b] > 0}) = NumBlocks

\* Every block's refCount equals exact count of sequences holding it
SeqRefCountsExact ==
  \A b \in Blocks : refCount[b] = CountHolders(seqHeld, b, Seqs)

\* hashIndex and blockHash are exact inverses (zero stale pointers after eviction!)
HashIndexExact ==
  /\ \A h \in Hashes : hashIndex[h] /= 0 => blockHash[hashIndex[h]] = h
  /\ \A b \in Blocks : blockHash[b] /= 0 => hashIndex[blockHash[b]] = b

====
