# Request errors and autoload servability (v1)

## Status

draft

## Summary

Specifies the behavior chosen in the ADR "Treat request-caused backend 4xx as client errors and require servability evidence before autoload routing": request-caused backend `4xx` responses are returned to the caller without penalising node health, and autoload routing on router nodes requires servability evidence and a bounded load deadline. This spec defines behavior and acceptance only; implementation is a separate, later decision.

## Requirements

### Request errors

- `POST /v1/chat/completions`: when the backend responds `400`, `413` or `422`, the gateway returns that status with the backend message in `error.message`, `error.type = "invalid_request_error"` and `error.code = "backend_rejected_request"`.
- The response is not retried on another node and does not record a node or `(node, model)` failure.
- A half-open trial that ends with a request error releases the trial without closing or reopening the circuit.
- Other backend statuses keep today's classification: `5xx`, timeouts, connection errors, degenerate completions and router-reported `failed` models count as failures; `401`, `403`, `404` and `405` also count.
- Gateway-generated health probes treat every non-2xx outcome, including `4xx`, as a failure.
- `GET /v1/activity` records these outcomes with a status distinct from `failed` (proposed value `rejected`); `GET /v1/nodes` per-model `recent_failures` does not include them.

### Servability evidence

- Each router node's per-model registry entry carries a servability marker saying whether the model is known to be installed on that node (`present` | `absent` | `unknown`). Autoload routing requires `present`, or a previous successful load or attestation of that exact `(node, model)` recorded by the gateway; `absent` is never routed, and `unknown` is routed only when an operator setting explicitly allows it (default off for models that have not served on that node).
- How the marker is set (operator declaration through the registry API, or recorded after a successful load or attestation) is part of this spec's follow-up plan; the router preset list alone never counts as evidence.

### Bounded load

- A router model that stays `loading` longer than a per-model deadline (`autoload_deadline_s`, default 300) is marked failed for that `(node, model)` pair with a recorded reason, and the pair stops receiving autoload requests until an operator or a successful probe clears it. The gateway performs no unload, delete or restart on the node.
- Requests for other models on the same router node are no longer held behind the expired load.

## Acceptance scenarios

See `docs/specs/features/20261205-request-errors-and-autoload-servability.feature`.

## Open questions

- Which backend field or attestation gives a reliable weights-present signal for router nodes without trusting the preset list.
- Whether `rejected` should be a new activity status or reuse `completed` with an error flag.

## Related

- ADR: [../adr/0019-request-errors-and-autoload-servability.md](../adr/0019-request-errors-and-autoload-servability.md)
- [ADR-0016](../adr/0016-llamaserver-router-mode-awareness.md), [ADR-0017](../adr/0017-proactive-half-open-model-health-recovery.md)
