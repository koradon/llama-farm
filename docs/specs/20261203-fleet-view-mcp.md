# Fleet View API and MCP (v1)

## Status

accepted

## Summary

Read-only visibility for fleet supervisors (Firstmate): a gateway ring buffer of recent chat
completions plus a stdio MCP server that wraps existing diagnostic endpoints (`/v1/nodes`,
`/v1/capacity`, `/v1/alerts`) without adding control plane or persistence.

## Requirements

### `GET /v1/activity`

- Returns the most recent *N* completed, failed, or loading `/v1/chat/completions` outcomes from an
  in-memory ring buffer (default capacity 500, overridable via `ORCHESTRATOR_ACTIVITY_BUFFER_SIZE`).
- Each entry includes: `at` (ISO timestamp), `model`, `node` (backend id, or `null` when dispatch
  never selected a host), `duration_ms`, `status` (`completed` | `failed` | `loading`), and `client`. `loading` marks a retryable
  "model is loading" 503 on a router host, so a model swap is not counted as a failure.
- `client` is taken from the `X-Client` request header when present; otherwise a short form of
  `User-Agent` (product token before `/`).
- Query parameters: `limit` (default 50, capped at buffer size), optional `model`, `client`, and
  `max_age_s` (1 to 31536000 seconds; larger values return 400) filters. Same auth scope as `GET /v1/nodes`.
- Recording happens at the same lifecycle points as completion metrics: non-streaming responses,
  streaming bodies (including failures and client disconnect), and routing/backend failures before
  a response is returned (excluding streams handed off to SSE).

### MCP server (`llm-home-lab-mcp`)

- Stdio transport, read-only tools:
  - `fleet_status` — compact JSON combining per-node status, loaded models (`loaded_models`: servable `loaded` or
    `sleeping`), per-model `model_states` (so a `loading` or `failed` swap is visible),
    `in_flight_by_model`,
    lease holder, `recent_failures`, per-model `/v1/capacity`, and firing `/v1/alerts`.
  - `recent_activity` — wraps `GET /v1/activity` with optional `limit`, `model`, `client`,
    `max_age_s`.
  - `capacity` — wraps `GET /v1/capacity` with optional `model`.
- Uses `ORCHESTRATOR_BASE_URL` (gateway origin, not `/v1`) and `ORCHESTRATOR_API_KEY`.
- Official Python `mcp` package (stdio server); no write or lease tools in v1.

### `llm-ask`

- Sends `X-Client: llm-ask` on chat completion requests; no other behaviour changes.

## Acceptance scenarios (BDD)

See `docs/specs/features/20261203-fleet-view-mcp.feature`.

## Related

- Spec: [20260719-tui-operator-dashboard](20260719-tui-operator-dashboard.md) — same node/alerts
  data sources the TUI already polls.
- Spec: [2026-08-10-capacity-summary-endpoint](2026-08-10-capacity-summary-endpoint.md) —
  `capacity` MCP tool reuses this contract.
- Issue: GitHub tracking via planhub sync (`Closes #<issue>` on merge).
