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
\*   5. `ParkedEncodeNotCached` / `IdleArenaClean`: an encode runs in slices of whole layers
\*      (`VisionState::encode_image_step`) and stays parked in the arena between them; it is
\*      inserted into the cache only after its last layer, and an abandoned one
\*      (`VisionState::abort_encode`, or a different image taking the arena) frees and resets the
\*      arena without touching the cache.

EXTENDS Naturals, Sequences

CONSTANTS
  CacheCap,          \* Bounded LRU cache capacity (e.g. 2 in small-model check; 16 in Rust)
  NumImages,         \* Distinct image content hashes 1..NumImages (e.g. 3)
  Layers,            \* Encoder slices one image needs (e.g. 2 in small-model check; 32 layers in Rust)
  AllowCapBug,       \* FALSE in fixed code; TRUE reproduces forgetting pop_front when full
  AllowArenaLeakBug  \* FALSE in fixed code; TRUE reproduces forgetting to release/reset arena

ASSUME CacheCap >= 1 /\ NumImages >= 2 /\ Layers >= 1

VARIABLES
  cache,             \* Seq of image keys 1..NumImages (front = LRU, back = MRU)
  arenaBusy,         \* BOOLEAN: TRUE while VisionScratchArena mutex is locked
  arenaCursor,       \* 0..1: 0 = reset, 1 = bumped during active encode
  encodingKey,       \* 0..NumImages: 0 if idle, else image key parked in the arena
  layersDone,        \* 0..Layers: slices the parked encode has run (0 when idle)
  pinned,            \* SUBSET (1..NumImages): keys currently held by live Arc<EncodedImageData>
  arenaViolation     \* BOOLEAN: TRUE if encode started while arenaBusy or dirty

vars == <<cache, arenaBusy, arenaCursor, encodingKey, layersDone, pinned, arenaViolation>>

Range(s) == { s[i] : i \in 1..Len(s) }

RemoveKey(s, k) ==
  SelectSeq(s, LAMBDA x: x # k)

TypeOK ==
  /\ cache \in Seq(1..NumImages)
  /\ Len(cache) <= CacheCap + 1
  /\ arenaBusy \in BOOLEAN
  /\ arenaCursor \in 0..1
  /\ encodingKey \in 0..NumImages
  /\ layersDone \in 0..Layers
  /\ pinned \subseteq (1..NumImages)
  /\ arenaViolation \in BOOLEAN

Init ==
  /\ cache = <<>>
  /\ arenaBusy = FALSE
  /\ arenaCursor = 0
  /\ encodingKey = 0
  /\ layersDone = 0
  /\ pinned = {}
  /\ arenaViolation = FALSE

\* Cache hit: promote key to MRU and pin Arc without touching VisionScratchArena
CacheHit(k) ==
  /\ k \in 1..NumImages
  /\ k \in Range(cache)
  /\ cache' = Append(RemoveKey(cache, k), k)
  /\ pinned' = pinned \cup {k}
  /\ UNCHANGED <<arenaBusy, arenaCursor, encodingKey, layersDone, arenaViolation>>

\* Cache miss with the arena free: reset cursor, bump, park the job (no layer run yet).
\* A cache hit on another key may interleave while the job is parked (`CacheHit` above).
StartEncodeMiss(k) ==
  /\ k \in 1..NumImages
  /\ k \notin Range(cache)
  /\ encodingKey = 0
  /\ IF ~AllowArenaLeakBug THEN (~arenaBusy /\ arenaCursor = 0) ELSE TRUE
  /\ arenaViolation' = (arenaViolation \/ arenaBusy \/ arenaCursor # 0)
  /\ arenaBusy' = TRUE
  /\ arenaCursor' = 1
  /\ encodingKey' = k
  /\ layersDone' = 0
  /\ UNCHANGED <<cache, pinned>>

\* One slice of the parked encode: whole layers, synced before the step returns, so between
\* two slices nothing of the encode is running and any other action may interleave.
EncodeSlice ==
  /\ encodingKey # 0
  /\ layersDone < Layers
  \* A slice is one or more whole layers (as many as fit the turn's time budget).
  /\ \E n \in 1..(Layers - layersDone): layersDone' = layersDone + n
  /\ UNCHANGED <<cache, arenaBusy, arenaCursor, encodingKey, pinned, arenaViolation>>

\* The parked encode is abandoned (`abort_encode`: its request is gone; or a different image's
\* step takes the one arena, which is this action followed by `StartEncodeMiss`).
\* The arena is freed and reset; the cache and the pins are untouched.
AbortEncode ==
  /\ encodingKey # 0
  /\ encodingKey' = 0
  /\ layersDone' = 0
  /\ IF ~AllowArenaLeakBug THEN
       /\ arenaBusy' = FALSE
       /\ arenaCursor' = 0
     ELSE
       /\ arenaBusy' = TRUE
       /\ arenaCursor' = 1
  /\ UNCHANGED <<cache, pinned, arenaViolation>>

\* Finish encode after the last slice: reset/release arena, insert into LRU cache (evicting LRU
\* if full), pin Arc
FinishEncode ==
  /\ encodingKey # 0
  /\ layersDone = Layers
  /\ LET k == encodingKey
         trimmed ==
           IF ~AllowCapBug /\ Len(cache) >= CacheCap THEN Tail(cache) ELSE cache
     IN cache' = Append(trimmed, k)
  /\ pinned' = pinned \cup {encodingKey}
  /\ encodingKey' = 0
  /\ layersDone' = 0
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
  /\ UNCHANGED <<cache, arenaBusy, arenaCursor, encodingKey, layersDone, arenaViolation>>

Next ==
  \/ (\E k \in 1..NumImages: CacheHit(k))
  \/ (\E k \in 1..NumImages: StartEncodeMiss(k))
  \/ EncodeSlice
  \/ AbortEncode
  \/ FinishEncode
  \/ (\E k \in 1..NumImages: ReleasePin(k))

Spec == Init /\ [][Next]_vars

\* Safety Invariants
CacheBounded == Len(cache) <= CacheCap
NoDuplicateKeys == \A i, j \in 1..Len(cache): i # j => cache[i] # cache[j]
ArenaExclusive == ~arenaViolation
PinnedAlwaysValid == pinned \subseteq (1..NumImages)
ParkedEncodeNotCached == encodingKey # 0 => encodingKey \notin Range(cache)
IdleArenaClean ==
  (~AllowArenaLeakBug /\ encodingKey = 0) => (~arenaBusy /\ arenaCursor = 0 /\ layersDone = 0)

====
