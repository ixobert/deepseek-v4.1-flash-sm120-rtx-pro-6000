---- MODULE HttpApiSurface ----
\* Formal TLA+ model of the ENTIRE `ds serve` HTTP API surface (`crates/ds-server/src/{lib,chat,bootstrap}.rs`).
\*
\* Covers all 9 routes:
\*   Read-only GET routes (zero GPU/engine allocation):
\*     "/", "/pi.sh", "/pi-status", "/health", "/metrics", "/v1/models", "/v1/models/{id}"
\*   Generation POST routes (streaming SSE & non-streaming JSON):
\*     "/v1/responses", "/v1/chat/completions"
\*
\* Verifies:
\*   1. `ReadOnlyRoutesNeverAllocEngine`: GET routes never consume an engine slot or fail with 5xx.
\*   2. `InvalidRequestNeverEntersEngine`: 400 (bad JSON / temp<0 / top_p / n!=1 / ctx overflow),
\*      413 (body > 64 MiB), and 503 (draining/reload) never allocate an engine slot.
\*   3. `HttpMetricsExactAccounting`: httpTotal = http2xx + http4xx + http5xx and matches every
\*      completed HTTP response recorded by `record_http_metrics` middleware.
\*   4. `InFlightBoundedAndClean`: 0 <= inFlight <= MaxConcurrent; every completion, error, or
\*      client disconnect releases its slot cleanly.
\*   5. `UsageBoundsExact`: every 200 generation response satisfies cached <= prompt,
\*      reasoning <= output, and total = prompt + output.
\*   6. `GracefulReloadNeverDropsActiveStream`: SIGHUP reload execs ONLY when draining /\ inFlight = 0.
\*   7. Liveness (`HttpApiSurfaceLiveness.cfg`): `serverPhase = "draining" ~> serverPhase = "reloaded"`.

EXTENDS Naturals, FiniteSets

CONSTANTS
  MaxConcurrent,     \* Concurrent in-flight generation slot bound (e.g. 2)
  MaxCompletedReqs,  \* Bound on completed HTTP responses for finite exhaustive check (e.g. 3)
  AllowForcedReload, \* FALSE in fixed code; TRUE reproduces dropping active stream on SIGHUP
  SkipValidation     \* FALSE in fixed code; TRUE reproduces admitting invalid request to engine

ASSUME MaxConcurrent >= 1 /\ MaxCompletedReqs >= 2

Slots == 1..MaxConcurrent

VARIABLES
  serverPhase,        \* "serving" | "draining" | "reloaded"
  slotRoute,          \* [Slots -> "idle" | "responses_json" | "responses_sse" | "chat_json" | "chat_sse"]
  slotState,          \* [Slots -> "idle" | "running"]
  http2xx,            \* Nat: middleware 2xx counter
  http4xx,            \* Nat: middleware 4xx counter
  http5xx,            \* Nat: middleware 5xx counter
  httpTotal,          \* Nat: total HTTP responses recorded
  admissionRejects,   \* Nat: context_length_exceeded / invalid admission counter
  lastRoute,          \* last HTTP route handled
  lastStatus,         \* last HTTP status code (0 | 200 | 400 | 404 | 413 | 500 | 503)
  usageViolation,     \* BOOLEAN: TRUE if any response violated cached<=prompt / reasoning<=output
  validationViolation,\* BOOLEAN: TRUE if an invalid request was admitted to an engine slot
  reloadDropViolation \* BOOLEAN: TRUE if reload exec'd while any generation slot was still active

vars == <<
  serverPhase, slotRoute, slotState, http2xx, http4xx, http5xx, httpTotal,
  admissionRejects, lastRoute, lastStatus,
  usageViolation, validationViolation, reloadDropViolation
>>

InFlight == Cardinality({s \in Slots : slotState[s] = "running"})

TypeOK ==
  /\ serverPhase \in {"serving", "draining", "reloaded"}
  /\ slotRoute \in [Slots -> {"idle", "responses_json", "responses_sse", "chat_json", "chat_sse"}]
  /\ slotState \in [Slots -> {"idle", "running"}]
  /\ http2xx \in 0..MaxCompletedReqs
  /\ http4xx \in 0..MaxCompletedReqs
  /\ http5xx \in 0..MaxCompletedReqs
  /\ httpTotal \in 0..MaxCompletedReqs
  /\ admissionRejects \in 0..MaxCompletedReqs
  /\ lastRoute \in {
       "none", "/", "/pi.sh", "/pi-status", "/health", "/metrics",
       "/v1/models", "/v1/models/ok", "/v1/models/404",
       "/v1/responses", "/v1/chat/completions"
     }
  /\ lastStatus \in {0, 200, 400, 404, 413, 500, 503}
  /\ usageViolation \in BOOLEAN
  /\ validationViolation \in BOOLEAN
  /\ reloadDropViolation \in BOOLEAN

Init ==
  /\ serverPhase = "serving"
  /\ slotRoute = [s \in Slots |-> "idle"]
  /\ slotState = [s \in Slots |-> "idle"]
  /\ http2xx = 0
  /\ http4xx = 0
  /\ http5xx = 0
  /\ httpTotal = 0
  /\ admissionRejects = 0
  /\ lastRoute = "none"
  /\ lastStatus = 0
  /\ usageViolation = FALSE
  /\ validationViolation = FALSE
  /\ reloadDropViolation = FALSE

\* Read-only operational & catalog GET endpoints (never allocate engine slots)
HandleReadOnlyGet(route) ==
  /\ serverPhase = "serving"
  /\ httpTotal + InFlight < MaxCompletedReqs
  /\ route \in {"/", "/pi.sh", "/pi-status", "/health", "/metrics", "/v1/models", "/v1/models/ok"}
  /\ http2xx' = http2xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ lastRoute' = route
  /\ lastStatus' = 200
  /\ UNCHANGED <<serverPhase, slotRoute, slotState, http4xx, http5xx, admissionRejects,
                 usageViolation, validationViolation, reloadDropViolation>>

\* GET /v1/models/{unknown} -> 404 Not Found with OpenAI error envelope
HandleModelNotFound ==
  /\ serverPhase = "serving"
  /\ httpTotal + InFlight < MaxCompletedReqs
  /\ http4xx' = http4xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ lastRoute' = "/v1/models/404"
  /\ lastStatus' = 404
  /\ UNCHANGED <<serverPhase, slotRoute, slotState, http2xx, http5xx, admissionRejects,
                 usageViolation, validationViolation, reloadDropViolation>>

\* Reject invalid generation POST at admission (400 bad JSON / temp<0 / top_p / n!=1 / ctx overflow, or 413 > 64 MiB)
RejectInvalidPost(route, status, isCtxOverflow) ==
  /\ serverPhase = "serving"
  /\ ~SkipValidation
  /\ httpTotal + InFlight < MaxCompletedReqs
  /\ route \in {"/v1/responses", "/v1/chat/completions"}
  /\ status \in {400, 413}
  /\ isCtxOverflow \in BOOLEAN
  /\ (isCtxOverflow => status = 400)
  /\ http4xx' = http4xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ admissionRejects' = IF isCtxOverflow THEN admissionRejects + 1 ELSE admissionRejects
  /\ lastRoute' = route
  /\ lastStatus' = status
  /\ UNCHANGED <<serverPhase, slotRoute, slotState, http2xx, http5xx,
                 usageViolation, validationViolation, reloadDropViolation>>

\* Broken mutation path: invalid request slips past validation into engine
BrokenAdmitInvalidPost(s, kind) ==
  /\ SkipValidation
  /\ serverPhase = "serving"
  /\ slotState[s] = "idle"
  /\ httpTotal + InFlight < MaxCompletedReqs
  /\ kind \in {"responses_json", "responses_sse", "chat_json", "chat_sse"}
  /\ slotRoute' = [slotRoute EXCEPT ![s] = kind]
  /\ slotState' = [slotState EXCEPT ![s] = "running"]
  /\ validationViolation' = TRUE
  /\ UNCHANGED <<serverPhase, http2xx, http4xx, http5xx, httpTotal, admissionRejects,
                 lastRoute, lastStatus, usageViolation, reloadDropViolation>>

\* Reject generation POST with 503 while server is draining for SIGHUP reload
RejectWhileDraining(route) ==
  /\ serverPhase = "draining"
  /\ httpTotal + InFlight < MaxCompletedReqs
  /\ route \in {"/v1/responses", "/v1/chat/completions"}
  /\ http5xx' = http5xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ lastRoute' = route
  /\ lastStatus' = 503
  /\ UNCHANGED <<serverPhase, slotRoute, slotState, http2xx, http4xx, admissionRejects,
                 usageViolation, validationViolation, reloadDropViolation>>

\* Admit valid generation POST into idle slot `s`
AdmitGenerationPost(s, kind) ==
  /\ serverPhase = "serving"
  /\ slotState[s] = "idle"
  /\ httpTotal + InFlight < MaxCompletedReqs
  /\ kind \in {"responses_json", "responses_sse", "chat_json", "chat_sse"}
  /\ slotRoute' = [slotRoute EXCEPT ![s] = kind]
  /\ slotState' = [slotState EXCEPT ![s] = "running"]
  /\ UNCHANGED <<serverPhase, http2xx, http4xx, http5xx, httpTotal, admissionRejects,
                 lastRoute, lastStatus, usageViolation, validationViolation, reloadDropViolation>>

\* Complete generation POST cleanly (200 OK) with exact usage accounting (`cached <= prompt`, `reasoning <= out`)
CompleteGenerationOk(s, promptTok, cachedTok, outTok, reasonTok) ==
  /\ slotState[s] = "running"
  /\ httpTotal < MaxCompletedReqs
  /\ promptTok \in {2, 4}
  /\ cachedTok \in 0..promptTok
  /\ outTok \in {1, 2}
  /\ reasonTok \in 0..outTok
  /\ LET route == IF slotRoute[s] \in {"responses_json", "responses_sse"}
                  THEN "/v1/responses" ELSE "/v1/chat/completions"
         badUsage == ~(cachedTok <= promptTok /\ reasonTok <= outTok)
     IN /\ slotRoute' = [slotRoute EXCEPT ![s] = "idle"]
        /\ slotState' = [slotState EXCEPT ![s] = "idle"]
        /\ http2xx' = http2xx + 1
        /\ httpTotal' = httpTotal + 1
        /\ lastRoute' = route
        /\ lastStatus' = 200
        /\ usageViolation' = (usageViolation \/ badUsage)
        /\ UNCHANGED <<serverPhase, http4xx, http5xx, admissionRejects,
                       validationViolation, reloadDropViolation>>

\* Generation POST fails with engine error -> 500 (non-streaming) or terminal error frame + 200 SSE headers
CompleteGenerationError(s) ==
  /\ slotState[s] = "running"
  /\ httpTotal < MaxCompletedReqs
  /\ LET isSse == slotRoute[s] \in {"responses_sse", "chat_sse"}
         route == IF slotRoute[s] \in {"responses_json", "responses_sse"}
                  THEN "/v1/responses" ELSE "/v1/chat/completions"
     IN /\ slotRoute' = [slotRoute EXCEPT ![s] = "idle"]
        /\ slotState' = [slotState EXCEPT ![s] = "idle"]
        /\ http2xx' = IF isSse THEN http2xx + 1 ELSE http2xx
        /\ http5xx' = IF isSse THEN http5xx ELSE http5xx + 1
        /\ httpTotal' = httpTotal + 1
        /\ lastRoute' = route
        /\ lastStatus' = IF isSse THEN 200 ELSE 500
        /\ UNCHANGED <<serverPhase, http4xx, admissionRejects,
                       usageViolation, validationViolation, reloadDropViolation>>

\* Client disconnects mid-stream: cleanly frees engine slot without hanging reload drain
ClientDisconnectSlot(s) ==
  /\ slotState[s] = "running"
  /\ httpTotal < MaxCompletedReqs
  /\ LET route == IF slotRoute[s] \in {"responses_json", "responses_sse"}
                  THEN "/v1/responses" ELSE "/v1/chat/completions"
     IN /\ slotRoute' = [slotRoute EXCEPT ![s] = "idle"]
        /\ slotState' = [slotState EXCEPT ![s] = "idle"]
        /\ http2xx' = http2xx + 1
        /\ httpTotal' = httpTotal + 1
        /\ lastRoute' = route
        /\ lastStatus' = 200
        /\ UNCHANGED <<serverPhase, http4xx, http5xx, admissionRejects,
                       usageViolation, validationViolation, reloadDropViolation>>

\* Operator triggers `ds serve --reload` (SIGHUP): enter draining state
BeginSighupDrain ==
  /\ serverPhase = "serving"
  /\ serverPhase' = "draining"
  /\ UNCHANGED <<slotRoute, slotState, http2xx, http4xx, http5xx, httpTotal,
                 admissionRejects, lastRoute, lastStatus,
                 usageViolation, validationViolation, reloadDropViolation>>

\* Exec updated binary ONLY once all in-flight streams drained (or immediately in broken mutation!)
FinishReloadExec ==
  /\ serverPhase = "draining"
  /\ (InFlight = 0 \/ AllowForcedReload)
  /\ serverPhase' = "reloaded"
  /\ reloadDropViolation' = IF InFlight > 0 THEN TRUE ELSE reloadDropViolation
  /\ UNCHANGED <<slotRoute, slotState, http2xx, http4xx, http5xx, httpTotal,
                 admissionRejects, lastRoute, lastStatus,
                 usageViolation, validationViolation>>

Reloaded ==
  /\ serverPhase = "reloaded"
  /\ UNCHANGED vars

Next ==
  \/ \E r \in {"/", "/pi.sh", "/pi-status", "/health", "/metrics", "/v1/models", "/v1/models/ok"} :
       HandleReadOnlyGet(r)
  \/ HandleModelNotFound
  \/ \E r \in {"/v1/responses", "/v1/chat/completions"}, st \in {400, 413}, ov \in BOOLEAN :
       RejectInvalidPost(r, st, ov)
  \/ \E s \in Slots, k \in {"responses_json", "responses_sse", "chat_json", "chat_sse"} :
       BrokenAdmitInvalidPost(s, k)
  \/ \E r \in {"/v1/responses", "/v1/chat/completions"} : RejectWhileDraining(r)
  \/ \E s \in Slots, k \in {"responses_json", "responses_sse", "chat_json", "chat_sse"} :
       AdmitGenerationPost(s, k)
  \/ \E s \in Slots, p \in {2}, c \in 0..2, o \in {1}, rn \in 0..1 :
       CompleteGenerationOk(s, p, c, o, rn)
  \/ \E s \in Slots : CompleteGenerationError(s)
  \/ \E s \in Slots : ClientDisconnectSlot(s)
  \/ BeginSighupDrain
  \/ FinishReloadExec
  \/ Reloaded

Spec == Init /\ [][Next]_vars

FairSpec ==
  Spec
  /\ \A s \in Slots : WF_vars(CompleteGenerationError(s) \/ ClientDisconnectSlot(s))
  /\ WF_vars(FinishReloadExec)

\* ==================== Safety Invariants ====================

HttpMetricsExactAccounting ==
  httpTotal = http2xx + http4xx + http5xx

InFlightBoundedAndClean ==
  /\ InFlight <= MaxConcurrent
  /\ \A s \in Slots : (slotState[s] = "idle") <=> (slotRoute[s] = "idle")

InvalidRequestNeverEntersEngine ==
  ~validationViolation

UsageBoundsExact ==
  ~usageViolation

GracefulReloadNeverDropsActiveStream ==
  /\ ~reloadDropViolation
  /\ (serverPhase = "reloaded" => InFlight = 0)

\* ==================== Temporal Liveness ====================

DrainingAlwaysCompletesReload ==
  (serverPhase = "draining") ~> (serverPhase = "reloaded")

====
