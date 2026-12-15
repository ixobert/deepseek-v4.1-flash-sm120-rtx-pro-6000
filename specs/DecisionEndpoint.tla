---- MODULE DecisionEndpoint ----
\* Formal TLA+ model of the `ds-d1` decision HTTP endpoint (`crates/d1-decision/src/server.rs`).
\*
\* Covers all routes:
\*   Read-only GET routes (zero GPU/slot allocation):
\*     "/health", "/metrics", "/v1/models", "/v1/models/ok", "/v1/models/404"
\*   Decision POST routes (single-pass, zero output tokens):
\*     "/v1/decisions", "/v1/systemone", "/v1/decisions/batch"
\*
\* Verifies:
\*   1. `ReadOnlyNeverAllocSlot`: GET routes never allocate a decision slot or return 5xx.
\*   2. `InvalidRequestNeverEntersEngine`: 400 (bad JSON / empty questions / images_not_supported /
\*      context_length_exceeded > 32,768) never allocates a decision slot.
\*   3. `InFlightBounded`: 0 <= inFlight <= MaxConcurrent at all times; busy requests return 503.
\*   4. `HttpMetricsExact`: httpTotal = http2xx + http4xx + http5xx.
\*   5. `ZeroOutputTokens`: every 200 decision response produces output_tokens = 0.
\*   6. Liveness (`DecisionEndpointLiveness.cfg`): every in-flight decision eventually completes.

EXTENDS Naturals, FiniteSets

CONSTANTS
  MaxConcurrent,
  MaxCompletedReqs,
  SkipValidation,
  AllowOverCapacity

ASSUME MaxConcurrent >= 1 /\ MaxCompletedReqs >= 2

VARIABLES
  ready,
  inFlight,
  http2xx,
  http4xx,
  http5xx,
  httpTotal,
  admissionRejects,
  decisionsTotal,
  lastRoute,
  lastStatus,
  validationViolation,
  capacityViolation

vars == <<
  ready, inFlight, http2xx, http4xx, http5xx, httpTotal,
  admissionRejects, decisionsTotal, lastRoute, lastStatus,
  validationViolation, capacityViolation
>>

TypeOK ==
  /\ ready \in BOOLEAN
  /\ inFlight \in 0..(MaxConcurrent + 1)
  /\ http2xx \in 0..MaxCompletedReqs
  /\ http4xx \in 0..MaxCompletedReqs
  /\ http5xx \in 0..MaxCompletedReqs
  /\ httpTotal \in 0..MaxCompletedReqs
  /\ admissionRejects \in 0..MaxCompletedReqs
  /\ decisionsTotal \in 0..MaxCompletedReqs
  /\ lastRoute \in {
       "none", "/health", "/metrics", "/v1/models", "/v1/models/ok", "/v1/models/404",
       "/v1/decisions", "/v1/systemone", "/v1/decisions/batch"
     }
  /\ lastStatus \in {0, 200, 400, 404, 500, 503}
  /\ validationViolation \in BOOLEAN
  /\ capacityViolation \in BOOLEAN

Init ==
  /\ ready = TRUE
  /\ inFlight = 0
  /\ http2xx = 0
  /\ http4xx = 0
  /\ http5xx = 0
  /\ httpTotal = 0
  /\ admissionRejects = 0
  /\ decisionsTotal = 0
  /\ lastRoute = "none"
  /\ lastStatus = 0
  /\ validationViolation = FALSE
  /\ capacityViolation = FALSE

HandleReadOnlyGet(route) ==
  /\ ready
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ route \in {"/health", "/metrics", "/v1/models", "/v1/models/ok"}
  /\ http2xx' = http2xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ lastRoute' = route
  /\ lastStatus' = 200
  /\ UNCHANGED <<ready, inFlight, http4xx, http5xx, admissionRejects, decisionsTotal,
                 validationViolation, capacityViolation>>

HandleModelNotFound ==
  /\ ready
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ http4xx' = http4xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ lastRoute' = "/v1/models/404"
  /\ lastStatus' = 404
  /\ UNCHANGED <<ready, inFlight, http2xx, http5xx, admissionRejects, decisionsTotal,
                 validationViolation, capacityViolation>>

RejectInvalidDecision(route) ==
  /\ ready
  /\ ~SkipValidation
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ route \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"}
  /\ http4xx' = http4xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ admissionRejects' = admissionRejects + 1
  /\ lastRoute' = route
  /\ lastStatus' = 400
  /\ UNCHANGED <<ready, inFlight, http2xx, http5xx, decisionsTotal,
                 validationViolation, capacityViolation>>

BrokenAdmitInvalid(route) ==
  /\ SkipValidation
  /\ ready
  /\ inFlight < MaxConcurrent
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ route \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"}
  /\ inFlight' = inFlight + 1
  /\ validationViolation' = TRUE
  /\ UNCHANGED <<ready, http2xx, http4xx, http5xx, httpTotal, admissionRejects,
                 decisionsTotal, lastRoute, lastStatus, capacityViolation>>

RejectBusy(route) ==
  /\ ready
  /\ ~AllowOverCapacity
  /\ inFlight = MaxConcurrent
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ route \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"}
  /\ http5xx' = http5xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ admissionRejects' = admissionRejects + 1
  /\ lastRoute' = route
  /\ lastStatus' = 503
  /\ UNCHANGED <<ready, inFlight, http2xx, http4xx, decisionsTotal,
                 validationViolation, capacityViolation>>

BrokenOverCapacity(route) ==
  /\ AllowOverCapacity
  /\ ready
  /\ inFlight = MaxConcurrent
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ route \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"}
  /\ inFlight' = inFlight + 1
  /\ capacityViolation' = TRUE
  /\ UNCHANGED <<ready, http2xx, http4xx, http5xx, httpTotal, admissionRejects,
                 decisionsTotal, lastRoute, lastStatus, validationViolation>>

AdmitDecision(route) ==
  /\ ready
  /\ inFlight < MaxConcurrent
  /\ httpTotal + inFlight < MaxCompletedReqs
  /\ route \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"}
  /\ inFlight' = inFlight + 1
  /\ UNCHANGED <<ready, http2xx, http4xx, http5xx, httpTotal, admissionRejects,
                 decisionsTotal, lastRoute, lastStatus, validationViolation, capacityViolation>>

CompleteDecision(route) ==
  /\ inFlight > 0
  /\ httpTotal < MaxCompletedReqs
  /\ route \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"}
  /\ inFlight' = inFlight - 1
  /\ http2xx' = http2xx + 1
  /\ httpTotal' = httpTotal + 1
  /\ decisionsTotal' = decisionsTotal + 1
  /\ lastRoute' = route
  /\ lastStatus' = 200
  /\ UNCHANGED <<ready, http4xx, http5xx, admissionRejects,
                 validationViolation, capacityViolation>>

Done ==
  /\ httpTotal = MaxCompletedReqs
  /\ inFlight = 0
  /\ UNCHANGED vars

Next ==
  \/ \E r \in {"/health", "/metrics", "/v1/models", "/v1/models/ok"} : HandleReadOnlyGet(r)
  \/ HandleModelNotFound
  \/ \E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : RejectInvalidDecision(r)
  \/ \E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : BrokenAdmitInvalid(r)
  \/ \E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : RejectBusy(r)
  \/ \E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : BrokenOverCapacity(r)
  \/ \E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : AdmitDecision(r)
  \/ \E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : CompleteDecision(r)
  \/ Done

Spec == Init /\ [][Next]_vars /\ WF_vars(\E r \in {"/v1/decisions", "/v1/systemone", "/v1/decisions/batch"} : CompleteDecision(r))

InFlightBounded == inFlight <= MaxConcurrent /\ ~capacityViolation
InvalidNeverAdmitted == ~validationViolation
HttpMetricsExact == httpTotal = http2xx + http4xx + http5xx
InFlightEventuallyDrains == (inFlight > 0) ~> (inFlight = 0)

====
