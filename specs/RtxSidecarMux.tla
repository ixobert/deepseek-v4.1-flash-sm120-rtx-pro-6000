---- MODULE RtxSidecarMux ----
\* Formal TLA+ model of mutually-exclusive lazy sidecar swapping on RTX PRO 2000 Blackwell
\* (`crates/ds-server/src/d1_proxy.rs`: `ds-d1` 5.82 GiB <-> `ds-embed` 12.62 GiB on 15.44 GiB VRAM).
\*
\* Verifies:
\*   1. `MutualExclusionNoOom`: ds-d1 and ds-embed are NEVER simultaneously resident in RTX 2000 VRAM.
\*   2. `SwapDrainsBeforeUnload`: swapping sidecars never kills a sidecar while its inFlight > 0.
\*   3. `ZeroVramUntilDemand`: 0 VRAM used before the first decision or embedding request arrives.
\*   4. `StrictGpuIsolation`: every spawn pins RTX2000_UUID and strips CUDA_DEVICE_MODALITY=ATS.
\*   5. Liveness (`RtxSidecarMuxLiveness.cfg`): all decision & embedding requests complete across
\*      arbitrary interleavings/swaps, and RTX 2000 returns to 0% VRAM when idle.

EXTENDS Naturals

CONSTANTS
  MaxReqsPerKind,     \* Bounded requests per sidecar kind (e.g. 1 each = 2 total)
  AllowCoResident,    \* FALSE in fixed code; TRUE reproduces OOM by spawning both simultaneously
  AllowKillWhileBusy, \* FALSE in fixed code; TRUE reproduces killing active sidecar mid-request
  AllowGpuMix         \* FALSE in fixed code; TRUE reproduces inheriting GB300 ATS modality

ASSUME MaxReqsPerKind >= 1

Kinds == {"d1", "embed"}

VARIABLES
  state,         \* [Kinds -> "stopped" | "spawning" | "ready"]
  vramLoaded,    \* [Kinds -> BOOLEAN]
  submitted,     \* [Kinds -> 0..MaxReqsPerKind]
  pending,       \* [Kinds -> 0..MaxReqsPerKind]
  inFlight,      \* [Kinds -> 0..MaxReqsPerKind]
  gpuIsolated,   \* BOOLEAN
  killBusyBug    \* BOOLEAN

vars == <<state, vramLoaded, submitted, pending, inFlight, gpuIsolated, killBusyBug>>

Other(k) == IF k = "d1" THEN "embed" ELSE "d1"

TypeOK ==
  /\ state \in [Kinds -> {"stopped", "spawning", "ready"}]
  /\ vramLoaded \in [Kinds -> BOOLEAN]
  /\ submitted \in [Kinds -> 0..MaxReqsPerKind]
  /\ pending \in [Kinds -> 0..MaxReqsPerKind]
  /\ inFlight \in [Kinds -> 0..MaxReqsPerKind]
  /\ gpuIsolated \in BOOLEAN
  /\ killBusyBug \in BOOLEAN

Init ==
  /\ state = [k \in Kinds |-> "stopped"]
  /\ vramLoaded = [k \in Kinds |-> FALSE]
  /\ submitted = [k \in Kinds |-> 0]
  /\ pending = [k \in Kinds |-> 0]
  /\ inFlight = [k \in Kinds |-> 0]
  /\ gpuIsolated = TRUE
  /\ killBusyBug = FALSE

Arrive(k) ==
  /\ k \in Kinds
  /\ submitted[k] < MaxReqsPerKind
  /\ submitted' = [submitted EXCEPT ![k] = @ + 1]
  /\ pending' = [pending EXCEPT ![k] = @ + 1]
  /\ UNCHANGED <<state, vramLoaded, inFlight, gpuIsolated, killBusyBug>>

\* Unload sidecar `k` ONLY after its own pending & in-flight requests drain (prevents swap livelock!).
Unload(k) ==
  /\ k \in Kinds
  /\ state[k] = "ready"
  /\ pending[k] = 0
  /\ (inFlight[k] = 0 \/ AllowKillWhileBusy)
  /\ state' = [state EXCEPT ![k] = "stopped"]
  /\ vramLoaded' = [vramLoaded EXCEPT ![k] = FALSE]
  /\ killBusyBug' = (killBusyBug \/ inFlight[k] > 0)
  /\ inFlight' = [inFlight EXCEPT ![k] = 0]
  /\ UNCHANGED <<submitted, pending, gpuIsolated>>

\* Lazy-spawn sidecar `k` when `pending[k] > 0`; requires `Other(k)` to be stopped (unless AllowCoResident!).
Spawn(k) ==
  /\ k \in Kinds
  /\ state[k] = "stopped"
  /\ pending[k] > 0
  /\ (state[Other(k)] = "stopped" \/ AllowCoResident)
  /\ state' = [state EXCEPT ![k] = "spawning"]
  /\ gpuIsolated' = IF AllowGpuMix THEN FALSE ELSE gpuIsolated
  /\ UNCHANGED <<vramLoaded, submitted, pending, inFlight, killBusyBug>>

Ready(k) ==
  /\ k \in Kinds
  /\ state[k] = "spawning"
  /\ state' = [state EXCEPT ![k] = "ready"]
  /\ vramLoaded' = [vramLoaded EXCEPT ![k] = TRUE]
  /\ UNCHANGED <<submitted, pending, inFlight, gpuIsolated, killBusyBug>>

Forward(k) ==
  /\ k \in Kinds
  /\ state[k] = "ready"
  /\ pending[k] > 0
  /\ pending' = [pending EXCEPT ![k] = @ - 1]
  /\ inFlight' = [inFlight EXCEPT ![k] = @ + 1]
  /\ UNCHANGED <<state, vramLoaded, submitted, gpuIsolated, killBusyBug>>

Complete(k) ==
  /\ k \in Kinds
  /\ state[k] = "ready"
  /\ inFlight[k] > 0
  /\ inFlight' = [inFlight EXCEPT ![k] = @ - 1]
  /\ UNCHANGED <<state, vramLoaded, submitted, pending, gpuIsolated, killBusyBug>>

Done ==
  /\ \A k \in Kinds : submitted[k] = MaxReqsPerKind /\ pending[k] = 0 /\ inFlight[k] = 0 /\ state[k] = "stopped"
  /\ UNCHANGED vars

Next ==
  \/ \E k \in Kinds : Arrive(k)
  \/ \E k \in Kinds : Unload(k)
  \/ \E k \in Kinds : Spawn(k)
  \/ \E k \in Kinds : Ready(k)
  \/ \E k \in Kinds : Forward(k)
  \/ \E k \in Kinds : Complete(k)
  \/ Done

Spec == Init /\ [][Next]_vars

FairSpec ==
  Spec
  /\ \A k \in Kinds : WF_vars(Unload(k))
  /\ \A k \in Kinds : WF_vars(Spawn(k))
  /\ \A k \in Kinds : WF_vars(Ready(k))
  /\ \A k \in Kinds : WF_vars(Forward(k))
  /\ \A k \in Kinds : WF_vars(Complete(k))

\* ==================== Safety Invariants ====================

MutualExclusionNoOom ==
  ~(vramLoaded["d1"] /\ vramLoaded["embed"])

SwapDrainsBeforeUnload ==
  ~killBusyBug

ZeroVramUntilDemand ==
  (submitted["d1"] = 0 /\ submitted["embed"] = 0) => (~vramLoaded["d1"] /\ ~vramLoaded["embed"])

StrictGpuIsolation ==
  gpuIsolated

\* ==================== Temporal Liveness ====================

AllDecisionReqsComplete ==
  (pending["d1"] > 0 \/ inFlight["d1"] > 0) ~> (pending["d1"] = 0 /\ inFlight["d1"] = 0)

AllEmbedReqsComplete ==
  (pending["embed"] > 0 \/ inFlight["embed"] > 0) ~> (pending["embed"] = 0 /\ inFlight["embed"] = 0)

IdleEventuallyUnloadsBoth ==
  (submitted["d1"] = MaxReqsPerKind /\ submitted["embed"] = MaxReqsPerKind) ~>
    (~vramLoaded["d1"] /\ ~vramLoaded["embed"])

====
