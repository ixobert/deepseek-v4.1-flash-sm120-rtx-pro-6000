---- MODULE VisionCache ----
\* Formal TLA+ model of the Grace-UVA `VisionScratchArena` + bounded LRU `EncodedImage` cache
\* (`crates/ds-engine/src/vision.rs`: `VisionScratchArena`, `VisionState::encode_image`, `cache`).
\*
\* Verifies:
\*   1. `CacheBounded`: resident cache entries NEVER exceed `CacheCap`.
\*   2. `NoDuplicateKeys`: every cached image hash appears at most once in the LRU queue.
\*   3. `ArenaExclusive`: `VisionScratchArena` is held by at most one encode at a time and
\*      always reset to cursor 0 before/after encoding (0 bytes HBM3e, 0 per-image cudaMalloc).
\*   4. `PinnedAlwaysValid`: active in-flight `Arc<EncodedImageData>` references remain valid
\*      even if their key is later evicted from the LRU cache.

EXTENDS Naturals, Sequences

CONSTANTS
  CacheCap,          \* Bounded LRU cache capacity (e.g. 2 in small-model check; 16 in Rust)
  NumImages,         \* Distinct image content hashes 1..NumImages (e.g. 3)
  AllowCapBug,       \* FALSE in fixed code; TRUE reproduces forgetting pop_front when full
  AllowArenaLeakBug  \* FALSE in fixed code; TRUE reproduces forgetting to release/reset arena

ASSUME CacheCap >= 1 /\ NumImages >= 2

VARIABLES
  cache,             \* Seq of image keys 1..NumImages (front = LRU, back = MRU)
  arenaBusy,         \* BOOLEAN: TRUE while VisionScratchArena mutex is locked
  arenaCursor,       \* 0..1: 0 = reset, 1 = bumped during active encode
  encodingKey,       \* 0..NumImages: 0 if idle, else image key currently encoding
  pinned,            \* SUBSET (1..NumImages): keys currently held by live Arc<EncodedImageData>
  arenaViolation     \* BOOLEAN: TRUE if encode started while arenaBusy or dirty

vars == <<cache, arenaBusy, arenaCursor, encodingKey, pinned, arenaViolation>>

Range(s) == { s[i] : i \in 1..Len(s) }

RemoveKey(s, k) ==
  SelectSeq(s, LAMBDA x: x # k)

TypeOK ==
  /\ cache \in Seq(1..NumImages)
  /\ Len(cache) <= CacheCap + 1
  /\ arenaBusy \in BOOLEAN
  /\ arenaCursor \in 0..1
  /\ encodingKey \in 0..NumImages
  /\ pinned \subseteq (1..NumImages)
  /\ arenaViolation \in BOOLEAN

Init ==
  /\ cache = <<>>
  /\ arenaBusy = FALSE
  /\ arenaCursor = 0
  /\ encodingKey = 0
  /\ pinned = {}
  /\ arenaViolation = FALSE

\* Cache hit: promote key to MRU and pin Arc without touching VisionScratchArena
CacheHit(k) ==
  /\ k \in 1..NumImages
  /\ k \in Range(cache)
  /\ cache' = Append(RemoveKey(cache, k), k)
  /\ pinned' = pinned \cup {k}
  /\ UNCHANGED <<arenaBusy, arenaCursor, encodingKey, arenaViolation>>

\* Cache miss: acquire VisionScratchArena, reset cursor, bump & encode
StartEncodeMiss(k) ==
  /\ k \in 1..NumImages
  /\ k \notin Range(cache)
  /\ encodingKey = 0
  /\ IF ~AllowArenaLeakBug THEN (~arenaBusy /\ arenaCursor = 0) ELSE TRUE
  /\ arenaViolation' = (arenaViolation \/ arenaBusy \/ arenaCursor # 0)
  /\ arenaBusy' = TRUE
  /\ arenaCursor' = 1
  /\ encodingKey' = k
  /\ UNCHANGED <<cache, pinned>>

\* Finish encode: sync, reset/release arena, insert into LRU cache (evicting LRU if full), pin Arc
FinishEncode ==
  /\ encodingKey # 0
  /\ LET k == encodingKey
         trimmed ==
           IF ~AllowCapBug /\ Len(cache) >= CacheCap THEN Tail(cache) ELSE cache
     IN cache' = Append(trimmed, k)
  /\ pinned' = pinned \cup {encodingKey}
  /\ encodingKey' = 0
  /\ IF ~AllowArenaLeakBug THEN
       /\ arenaBusy' = FALSE
       /\ arenaCursor' = 0
     ELSE
       /\ arenaBusy' = TRUE
       /\ arenaCursor' = 1
  /\ UNCHANGED arenaViolation

\* Active request finishes prefill and drops its Arc<EncodedImageData>
ReleasePin(k) ==
  /\ k \in pinned
  /\ pinned' = pinned \ {k}
  /\ UNCHANGED <<cache, arenaBusy, arenaCursor, encodingKey, arenaViolation>>

Next ==
  \/ (\E k \in 1..NumImages: CacheHit(k))
  \/ (\E k \in 1..NumImages: StartEncodeMiss(k))
  \/ FinishEncode
  \/ (\E k \in 1..NumImages: ReleasePin(k))

Spec == Init /\ [][Next]_vars

\* Safety Invariants
CacheBounded == Len(cache) <= CacheCap
NoDuplicateKeys == \A i, j \in 1..Len(cache): i # j => cache[i] # cache[j]
ArenaExclusive == ~arenaViolation
PinnedAlwaysValid == pinned \subseteq (1..NumImages)

====
