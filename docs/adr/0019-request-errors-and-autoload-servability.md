# Treat request-caused backend 4xx as client errors and require servability evidence before autoload routing

## Status

proposed

## Context and Problem Statement

[ADR-0016](0016-llamaserver-router-mode-awareness.md) and [ADR-0017](0017-proactive-half-open-model-health-recovery.md) track health per `(node, model)` pair on `llama-server` router nodes. Two real failure patterns showed that the gateway cannot tell a broken node from a request the node correctly refuses, nor a model that can be served from one that merely has a preset.

**Pattern 1: a refused request is counted as a node failure.** A model on a router node loaded in seconds and answered ordinary chat, but rejected every request carrying a JSON `response_format` with backend HTTP `400` (`Failed to initialize samplers`). The gateway mapped each backend `400` to a `503 backend_unavailable`, recorded a `(node, model)` failure, and after `failure_threshold` (3) failures marked the pair unhealthy. From then on exactly one trial request per cooldown (30 s) reached the node, every trial failed for the same request-shaped reason and restarted the cooldown, and all other requests for that model queued until `ORCHESTRATOR_DISPATCH_WAIT_TIMEOUT_S` (120 s). The caller saw failures after about 30, 60, 90 and 120 seconds instead of one immediate, actionable `400`. A request that the node refuses because of its content says nothing about the node's health, and a retryable `503` invites the caller to repeat the same request.

**Pattern 2: a preset is treated as proof that the model can be served.** The gateway builds its per-node catalog from the router's preset list, and a model with an explicit `autoload` marker is loaded on demand. A preset can name a model whose weights are not on that node and let the router download them on first load. The first request routed to such a node started a multi-gigabyte download, the one-resident-model router stayed in `loading` for about twelve minutes, and requests for other models on that node were blocked behind it. Nothing in the gateway distinguished "a preset exists" from "the weights are present and the model can be loaded in bounded time".

## Considered Options

- **Option A — Classify request-caused 4xx as client errors, and require servability evidence before autoload routing (chosen).**
  - Backend `400`, `413` and `422` are request errors: return them to the caller as the same 4xx with the backend message, `error.type = "invalid_request_error"` and `error.code = "backend_rejected_request"`; record no node or `(node, model)` failure; do not open or advance the cooldown or trial gate.
  - Autoload routing requires positive servability evidence for the `(node, model)` pair, and a load that exceeds a bounded deadline marks only that pair failed instead of blocking the router indefinitely.
- **Option B — Keep counting all backend errors as failures and tell clients not to send unsupported request shapes.** Rejected: a client cannot know which shapes a given model build supports, and the gateway would keep turning one bad request shape into a model-wide outage for every caller.
- **Option C — Never count any 4xx, including from health probes.** Rejected: a node that returns `400` for everything would stay in rotation. Gateway-generated probes (ADR-0017) are known-valid requests, so a `4xx` on a probe still counts as a failure.
- **Option D — Keep presets as the only catalog source and require operators to remove unusable models from `allowed_models`.** Rejected as the only control: it relies on a manual step that was already missed once, and a wrong declaration has the costly failure mode of blocking the whole router.

## Decision Outcome

Chosen option: **Option A**, because it makes the failure visible to the caller immediately and unambiguously, keeps one bad request from degrading a healthy model for everyone, and bounds the damage of an unservable model on a one-resident-model router.

Key contracts:

1. **Request errors are client errors.**
   - A completion that the backend rejects with `400`, `413` or `422` is returned with the same status, the backend's message and `error.code = "backend_rejected_request"`. It is not retried on another node by failover, because the same request would be refused again.
   - Such a response records no failure for the node or the `(node, model)` pair, and a half-open trial that ends this way releases `trial_in_flight` without settling the circuit.
   - All other backend errors keep their current handling: `5xx`, timeouts, connection errors, degenerate completions and router-reported `failed` models count as failures. `401`, `403`, `404` and `405` from a backend indicate configuration or catalog drift and also keep counting.
2. **Probes stay strict.** A gateway-generated probe is a known-valid request, so any non-2xx outcome including `4xx` counts as a failure and restarts the cooldown.
3. **Servability evidence before autoload.**
   - A router preset alone is necessary but not sufficient. The gateway routes an autoload request to a node only when the pair has servability evidence: an explicit per-node declaration that the model is installed (an extension of the existing explicit autoload marker), or a successful earlier load or attestation of that exact model on that node.
   - The evidence source is a per-model field in the node registry. How an operator or an attestation step fills it is specified in the linked spec; this ADR fixes only the rule that routing must not rely on the preset list alone.
4. **Bounded load.** An autoload that stays in `loading` longer than a configurable per-model deadline (default 300 s) marks only that `(node, model)` pair failed, with the reason recorded, so the pair stops receiving autoload requests and other models on the router are no longer queued behind it. The gateway does not delete or reset anything on the node.
5. **Observability.** `GET /v1/nodes` and `GET /v1/activity` expose the new rejection class (`backend_rejected_request`) separately from failures, and the per-model entries show whether servability evidence is present.

### Consequences

- Good, because callers get an immediate `4xx` with the real reason instead of timed-out `503`s, and can fix the request.
- Good, because one unsupported request shape no longer takes a model out of rotation for every caller.
- Good, because an unservable or half-installed model can no longer block a one-resident-model router for minutes.
- Bad, because a model that rejects every request with a `4xx` stays in rotation until a probe notices (bounded by the probe cadence of ADR-0017).
- Bad, because servability evidence adds a registry field that operators must keep accurate, and a wrong declaration still fails, though now within the bounded load deadline.

## Related

- [ADR-0015](0015-per-model-node-limits.md), [ADR-0016](0016-llamaserver-router-mode-awareness.md), [ADR-0017](0017-proactive-half-open-model-health-recovery.md), [ADR-0014](0014-request-lifetimes-and-finite-progress.md)
- Spec: [../specs/20261205-request-errors-and-autoload-servability.md](../specs/20261205-request-errors-and-autoload-servability.md)
