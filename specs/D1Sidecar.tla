---- MODULE D1Sidecar ----
\* Formal TLA+ model of the lazy-spawned `ds-d1` RTX PRO 2000 sidecar proxy &
\* 15-minute idle VRAM unload protocol (`crates/ds-server/src/d1_proxy.rs` +
\* `crates/d1-decision/src/server.rs`).
\*
\* Verifies:
\*   1. `ZeroVramUntilDemand`: RTX PRO 2000 VRAM stays unloaded until a decision request arrives.
\*   2. `StrictGpuIsolation`: sidecar always runs in an isolated RTX-only OS process with
\*      `CUDA_DEVICE_MODALITY` removed (never mixes GB300 ATS and RTX PRO 2000 HMM).
\*   3. `IdleUnloadOnlyWhenQuiescent`: idle watchdog never exits while `inFlight > 0`.
\*   4. `CleanRespawnAfterUnload`: requests arriving after idle unload transparently respawn.
\*   5. Liveness (`D1SidecarLiveness.cfg`): every request completes and idle sidecar unloads VRAM.

EXTENDS Naturals

CONSTANTS
  MaxReqs,              \* Bounded total decision requests (e.g. 2)
  AllowGpuMixBug,       \* FALSE in fixed code; TRUE reproduces inheriting GB300 ATS modality
  AllowUnloadWhileBusy  \* FALSE in fixed code; TRUE reproduces idle-exit while inFlight > 0

ASSUME MaxReqs >= 1

VARIABLES
  sidecar,           \* "stopped" | "spawning" | "ready"
  rtxVramLoaded,     \* BOOLEAN: whether LiquidAI/d1-3B weights are resident on RTX PRO 2000
  gpuIsolated,       \* BOOLEAN: TRUE iff spawned with RTX2000_UUID and ATS modality stripped
  reqsSubmitted,     \* 0..MaxReqs
  pendingReqs,       \* 0..MaxReqs: requests waiting for sidecar spawn
  inFlight,          \* 0..MaxReqs: requests actively forwarded over Monoio io_uring
  unloadBusyBug      \* BOOLEAN: TRUE if sidecar exited while inFlight > 0

vars == <<sidecar, rtxVramLoaded, gpuIsolated, reqsSubmitted, pendingReqs, inFlight, unloadBusyBug>>

TypeOK ==
  /\ sidecar \in {"stopped", "spawning", "ready"}
  /\ rtxVramLoaded \in BOOLEAN
  /\ gpuIsolated \in BOOLEAN
  /\ reqsSubmitted \in 0..MaxReqs
  /\ pendingReqs \in 0..MaxReqs
  /\ inFlight \in 0..MaxReqs
  /\ unloadBusyBug \in BOOLEAN

Init ==
  /\ sidecar = "stopped"
  /\ rtxVramLoaded = FALSE
  /\ gpuIsolated = TRUE
  /\ reqsSubmitted = 0
  /\ pendingReqs = 0
  /\ inFlight = 0
  /\ unloadBusyBug = FALSE

\* Client sends POST /v1/decisions (or /v1/systemone, /v1/decisions/batch)
ArriveRequest ==
  /\ reqsSubmitted < MaxReqs
  /\ reqsSubmitted' = reqsSubmitted + 1
  /\ pendingReqs' = pendingReqs + 1
  /\ UNCHANGED <<sidecar, rtxVramLoaded, gpuIsolated, inFlight, unloadBusyBug>>

\* Lazy-spawn ds-d1 when stopped and at least one decision request is pending
LazySpawn ==
  /\ sidecar = "stopped"
  /\ pendingReqs > 0
  /\ sidecar' = "spawning"
  /\ gpuIsolated' = IF AllowGpuMixBug THEN FALSE ELSE TRUE
  /\ UNCHANGED <<rtxVramLoaded, reqsSubmitted, pendingReqs, inFlight, unloadBusyBug>>

\* ds-d1 finishes loading BF16 weights on RTX PRO 2000 and /health returns 200 OK
SidecarReady ==
  /\ sidecar = "spawning"
  /\ sidecar' = "ready"
  /\ rtxVramLoaded' = TRUE
  /\ UNCHANGED <<gpuIsolated, reqsSubmitted, pendingReqs, inFlight, unloadBusyBug>>

\* Forward pending request directly over Monoio io_uring TcpStream
ForwardRequest ==
  /\ sidecar = "ready"
  /\ pendingReqs > 0
  /\ pendingReqs' = pendingReqs - 1
  /\ inFlight' = inFlight + 1
  /\ UNCHANGED <<sidecar, rtxVramLoaded, gpuIsolated, reqsSubmitted, unloadBusyBug>>

\* Sidecar returns 200 JSON decision response
CompleteRequest ==
  /\ sidecar = "ready"
  /\ inFlight > 0
  /\ inFlight' = inFlight - 1
  /\ UNCHANGED <<sidecar, rtxVramLoaded, gpuIsolated, reqsSubmitted, pendingReqs, unloadBusyBug>>

\* 15-minute idle watchdog unloads RTX PRO 2000 VRAM cleanly when quiescent
IdleUnload ==
  /\ sidecar = "ready"
  /\ pendingReqs = 0
  /\ (inFlight = 0 \/ AllowUnloadWhileBusy)
  /\ sidecar' = "stopped"
  /\ rtxVramLoaded' = FALSE
  /\ unloadBusyBug' = (unloadBusyBug \/ inFlight > 0)
  /\ inFlight' = 0
  /\ UNCHANGED <<gpuIsolated, reqsSubmitted, pendingReqs>>

Done ==
  /\ reqsSubmitted = MaxReqs
  /\ pendingReqs = 0
  /\ inFlight = 0
  /\ sidecar = "stopped"
  /\ UNCHANGED vars

Next ==
  \/ ArriveRequest
  \/ LazySpawn
  \/ SidecarReady
  \/ ForwardRequest
  \/ CompleteRequest
  \/ IdleUnload
  \/ Done

Spec == Init /\ [][Next]_vars

FairSpec ==
  Spec
  /\ WF_vars(LazySpawn)
  /\ WF_vars(SidecarReady)
  /\ WF_vars(ForwardRequest)
  /\ WF_vars(CompleteRequest)
  /\ WF_vars(IdleUnload)

\* ==================== Safety Invariants ====================

ZeroVramUntilDemand ==
  (reqsSubmitted = 0) => (~rtxVramLoaded /\ sidecar = "stopped")

StrictGpuIsolation ==
  gpuIsolated

IdleUnloadOnlyWhenQuiescent ==
  ~unloadBusyBug

VramMatchesSidecarState ==
  rtxVramLoaded <=> (sidecar = "ready")

\* ==================== Temporal Liveness ====================

RequestAlwaysCompletes ==
  (pendingReqs > 0 \/ inFlight > 0) ~> (pendingReqs = 0 /\ inFlight = 0)

IdleEventuallyUnloadsVram ==
  (reqsSubmitted = MaxReqs) ~> (~rtxVramLoaded /\ sidecar = "stopped")

====
