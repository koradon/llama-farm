# llm-home-lab

A local LLM orchestrator: one OpenAI-compatible API endpoint (`/v1/chat/completions`) that
routes requests across one or more local model backends (LM Studio and llama.cpp's
`llama-server`, with more backends possible later). Point your agent/tool at the orchestrator
instead of directly at a model server, and it handles routing, failover, capacity limits, and
auth for you.

```text
Agent (OpenCode / other)  --Bearer key-->  Orchestrator  -->  LM Studio / llama-server (one or more hosts)
```

## Quickstart

### 1. Set up LM Studio (the model backend)

1. Open LM Studio, load a model.
2. Go to the **Local Server** tab (the `<->` icon in the left sidebar) and click **Start Server**.
3. Note the port shown — it defaults to `1234`. LM Studio now serves an OpenAI-compatible API at
   `http://localhost:1234/v1`.

### 2. Create an API key for the orchestrator

The orchestrator requires a Bearer token on every request except the health endpoints. Create
`config/api_keys.json`:

```json
{
  "clients": [
    {
      "client_id": "my-agent",
      "allowed_path_prefixes": ["/v1/chat/completions"],
      "keys": [{"key": "sk-dev-changeme", "expires_at": null}]
    }
  ]
}
```

Pick your own key value (e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`).
See [docs/security-baseline.md](docs/security-baseline.md) for the full format, how to add more
clients, and how to rotate a key later.

**Just testing locally and don't want to deal with keys yet?** Set `ORCHESTRATOR_AUTH_ENABLED=false`
and skip this step entirely — every request is admitted with no key required. Don't do this
outside your own machine.

### 3. Start the orchestrator

Both options explicitly set `LMSTUDIO_BASE_URL` to register an LM Studio host; leave it unset to use only persisted or API-registered hosts.

**Option A — uv (runs natively on your machine):**

```bash
uv sync
LMSTUDIO_BASE_URL=http://localhost:1234 uv run llm-home-lab
```

**Option B — Docker:**

```bash
docker compose up --build
```

`docker-compose.yml` points `LMSTUDIO_BASE_URL` at `host.docker.internal` by default, since LM
Studio runs on your host machine, not inside the container. Adjust it if LM Studio runs
elsewhere on your network.

Either way, the orchestrator listens on `:8080` (override with `ORCHESTRATOR_PORT`).

### 4. Send a request

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-dev-changeme" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "any-model-name",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

If you get `401`, check your `Authorization` header and that `config/api_keys.json` exists and
matches `ORCHESTRATOR_API_KEYS_FILE` (see below). If you get `503`, LM Studio's server isn't
reachable at `LMSTUDIO_BASE_URL` — check step 1. If you get `400 model_not_available`, the model
you named isn't currently loaded in LM Studio — see the note on `allowed_models` below for why the
orchestrator won't just load it for you.

### Generation parameters

Besides `model`, `messages`, and the function tool-calling fields below, the request accepts these
optional generation parameters. The gateway forwards supplied values to the indicated backends and
omits unset fields.

| Field | Type | Notes |
| --- | --- | --- |
| `temperature` | number, 0–2 | Sampling temperature. |
| `thinking_budget_tokens` | integer, −1 to 2³¹−1 | llama-server only. −1 allows unrestricted thinking, and 0 ends thinking immediately. |
| `top_p` | finite number, 0–1 | llama-server only. Nucleus sampling threshold. |
| `top_k` | signed 32-bit integer | llama-server only. Nonpositive values disable top-k filtering. |
| `max_tokens` | integer > 0 | Generation cap (a runaway guard); no upper bound. |
| `chat_template_kwargs` | object | llama-server nodes only, e.g. `{"enable_thinking": false}` to switch Gemma-4 thinking off per call. Never sent to LM Studio nodes. |
| `response_format` | object | e.g. `{"type": "json_object"}` or a `json_schema` format. |
| `reasoning_effort` | non-empty string | llama-server nodes only, e.g. `"off"` or `"no_think"`. Never sent to LM Studio nodes. |

Invalid values return `400 invalid_request_error`. Other unrecognized fields (`stop`, `seed`, …)
are still ignored. The response exposes the backend's `finish_reason` (`choices[0].finish_reason`,
or on the final streamed delta), so a generation cut off by `max_tokens` shows `"length"`.

> **Deploying this change:** clients that already send `temperature`/`max_tokens` (facts-service
> sends `0.2` and `8000`) had them silently ignored before; they take effect the moment the
> orchestrator is restarted with this version. Deploy such a client's own parameter change first,
> or restart both together. See [ADR-0012](docs/adr/0012-forward-generation-parameters-to-backends.md).

### Function tool calling

`POST /v1/chat/completions` passes through OpenAI function tool calling (`tools`, `tool_choice`,
`parallel_tool_calls`, assistant `tool_calls`, `tool` result messages, and OpenAI `type: "text"`
content part arrays) for both streaming and non-streaming requests across `llama-server` and LM
Studio nodes. See the [function tool calling contract](docs/specs/20260711-openai-compatible-api-gateway.md#function-tool-calling)
for validation and wire details, and the [llama-server node runbook](docs/runbooks/llamaserver-node-tool-calling.md)
for `--jinja` and chat-template requirements.

## Adding more model hosts

Once the orchestrator is running, register additional LM Studio instances (other machines on
your network) without restarting it:

```bash
curl -X POST http://localhost:8080/v1/nodes/register \
  -H "Authorization: Bearer <a key allowed on /v1/nodes>" \
  -H "Content-Type: application/json" \
  -d '{
    "host_id": "gpu-box",
    "backend_type": "lmstudio",
    "base_url": "http://gpu-box.home:1234",
    "context_window": 8192,
    "max_concurrent_requests": 4
  }'
```

The orchestrator then routes and load-balances across every registered, healthy host. See
`GET /v1/nodes` to list registered hosts, `POST /v1/nodes/{host_id}/heartbeat` to keep one alive,
and `DELETE /v1/nodes/{host_id}` to remove one.

**Backend types**: `backend_type` is `"lmstudio"` or `"llamaserver"` (for a llama.cpp
`llama-server` host, standard default port `8080`). Both implement the same routing, health,
capacity, and auth contract — see
[docs/specs/20260804-llamaserver-backend-adapter.md](docs/specs/20260804-llamaserver-backend-adapter.md)
for what differs under the hood. There's no env var to auto-register a default `llamaserver` host
at startup (unlike `LMSTUDIO_BASE_URL` below) — register one explicitly via the API above or the
TUI.

**Changing a parameter on an already-registered host** doesn't require re-sending the whole
payload above — `PATCH /v1/nodes/{host_id}` accepts just the fields you're changing and leaves
everything else as-is:

```bash
curl -X PATCH http://localhost:8080/v1/nodes/gpu-box \
  -H "Authorization: Bearer <a key allowed on /v1/nodes>" \
  -H "Content-Type: application/json" \
  -d '{"max_concurrent_requests": 8}'
```

Or press `e` on a selected row in the [TUI dashboard](#terminal-dashboard-tui) to edit a node's
parameters interactively, without touching `curl` at all.

**Avoiding surprise model loads**: LM Studio will just-in-time load any model in its catalog the
moment it's requested — even one you never intended to run, which can silently eat all your RAM
if a client sends an unexpected `model` value. Without an explicit `allowed_models` list, the
orchestrator asks LM Studio which models are *currently loaded* and only routes to those,
rejecting anything else with `400`. Pin it down further (or skip that extra check per-request)
by registering with a fixed list:

```json
{ "host_id": "gpu-box", "...": "...", "allowed_models": ["qwen2.5-coder-14b-instruct-mlx"] }
```

**Per-model concurrency and context limits**: when a node switches between models whose safe slot
count or context window differs (such as a `llama-server` router node with `--models-max 1`),
declare `model_limits` alongside `allowed_models`:

```json
{
  "host_id": "mini-3",
  "backend_type": "llamaserver",
  "base_url": "http://mini-3.local:8081",
  "context_window": 8192,
  "max_concurrent_requests": 4,
  "allowed_models": ["gemma-4-26B-A4B"],
  "model_limits": {
    "gemma-4-26B-A4B": {"max_concurrent_requests": 8, "context_window": 16384},
    "Hy-MT2-30B-A3B": {"max_concurrent_requests": 6, "context_window": 16384}
  }
}
```

Dispatch gating, routing context-window checks, and `/v1/capacity?model=<name>` use the per-model value when
set and fall back to the node-level `max_concurrent_requests` / `context_window` otherwise. On a
single-model node (`allowed_models` of length 1), flipping `allowed_models` via
`PATCH /v1/nodes/{host_id}` changes the served model and its effective limits together without a
second PATCH. `GET /v1/nodes` exposes `model_limits`, `effective_max_concurrent_requests`, and
`effective_context_window`. The TUI shows the effective concurrency limit, badges per-model slot
overrides in the `models` column, and lets you view and edit `model_limits` in the Nodes form
(see [Terminal dashboard](#terminal-dashboard-tui)). See
[ADR-0015](docs/adr/0015-per-model-node-limits.md).

**`llama-server` router mode (`swap_mode: "router"`)**: when a `llamaserver` host runs in
`llama-server` router mode (for example `--models-preset ... --models-max 1`), register or patch
it with `"swap_mode": "router"` (default `"none"`):

```json
{
  "host_id": "mini-3",
  "backend_type": "llamaserver",
  "swap_mode": "router",
  "base_url": "http://mini-3.local:8081",
  "context_window": 8192,
  "max_concurrent_requests": 4,
  "allowed_models": ["gemma-4-26B-A4B"],
  "model_limits": {
    "gemma-4-26B-A4B": {"max_concurrent_requests": 8, "context_window": 16384},
    "Hy-MT2-30B-A3B": {"max_concurrent_requests": 6, "context_window": 16384}
  }
}
```

For router-mode nodes:
- Probes read `GET /models` for the router catalog and states (`loaded`, `loading`, `sleeping`,
  `unloaded`, `failed`) and query `GET /slots?model=<name>` for the loaded model (else a sleeping
  one) instead of parameterless `GET /slots` (which returns `400` in router mode), restoring
  `external_load` slot counts and `tasks/h/slot`.
- Model failures are isolated per `(node, model)`: a broken preset takes only that model out of
  routing and reports `0` in `GET /v1/capacity?model=<broken>` until it recovers, while the node
  stays `online` and its other models keep serving. After the cooldown window, periodic host
  probing automatically runs a single minimal one-token recovery trial for an unhealthy model that
  is `loaded` and allowed on an unleased router node (never loading/evicting unloaded models), so
  idle pairs recover without waiting for client traffic. See
  [ADR-0017](docs/adr/0017-proactive-half-open-model-health-recovery.md).
- `GET /v1/nodes` exposes `swap_mode` and `models` (per-model `id`, `state`, `healthy`,
  `recent_failures`), and the TUI displays router model states in a `models` column.
- Requests arriving for a model that is currently `loading` return `503 model_loading` with a
  `Retry-After` header rather than a generic error or failure count.
- Non-router nodes (`swap_mode: "none"`, the default) behave identically to before. See
  [ADR-0016](docs/adr/0016-llamaserver-router-mode-awareness.md).

If you actually *want* on-demand loading (rather than requiring everything pre-loaded), declare a
memory budget instead — LM Studio has no API to report model size or host memory usage, so you
provide rough estimates yourself. A not-loaded model is only let through if it (plus whatever's
already loaded) fits the budget; anything with an unknown size is rejected rather than risked:

```json
{
  "host_id": "gpu-box",
  "...": "...",
  "memory_budget_gb": 32,
  "model_sizes_gb": {
    "qwen2.5-coder-14b-instruct-mlx": 8.5,
    "google/gemma-4-e4b": 8.0
  }
}
```

There's no forced eviction — LM Studio has no unload API either, so this is a ceiling on what the
orchestrator will *trigger*, not an active memory manager. Over budget → `503
model_capacity_exceeded` (distinct from the flat `400` above — this one might work later if you
free something up manually).

## External node load visibility (optional)

`in_flight` on `GET /v1/nodes` only counts requests the orchestrator itself dispatched — it can't
see load on a node caused by something else hitting LM Studio directly (another tool, a manual
`curl`, LM Studio's own UI playground). If you install LM Studio's `lms` CLI on the machine
running the orchestrator, `GET /v1/nodes` additionally reports each
node's *actual* queue/status straight from LM Studio, regardless of who caused it:

```bash
curl -fsSL https://lmstudio.ai/cli/install.sh | bash
```

This is entirely optional — everything else works without it, and a missing or non-functional
`lms` binary just makes `external_load` report `unavailable` rather than failing any request. See
[docs/adr/0005-lms-cli-for-external-node-load-visibility.md](docs/adr/0005-lms-cli-for-external-node-load-visibility.md)
for why `lms` is required (LM Studio's REST API doesn't expose load/queue data itself).

`llamaserver` nodes get the same `external_load` API visibility with no extra install: single-model
nodes are probed via parameterless `GET /slots` over plain HTTP; router-mode nodes use
`GET /slots?model=<name>` (see router mode above). The API reports `busy_slots` and `total_slots`;
`queued` is a busy-slot count, not a queue depth.

The Nodes table also shows `tasks/h` (completed tasks per hour over a rolling window, 1 hour by
default) and `tasks/h/slot` (that rate divided by the host's slot count, `n/a` when the slot
count is unknown). A task is one successful completion; failed and degenerate completions are
not counted. See [docs/specs/20260810-per-host-task-throughput.md](docs/specs/20260810-per-host-task-throughput.md).

## Running one model as multiple parallel instances (full context each)

LM Studio's **Max Concurrent Predictions** setting serves several requests at once via
continuous batching, but every concurrent slot shares the model's *one* configured context
window — more concurrency means less context per request. If you'd rather keep the full context
window on every request and still get real parallelism, load the same model twice under
different identifiers instead: each loaded instance gets its own independent context/KV cache,
and LM Studio can run both at once. You don't need headless mode, a second server process, or a
second port for this — both instances run inside the one already-running LM Studio app/server on
its existing port; the `lms` CLI just talks to it remotely.

```bash
lms load google/gemma-4-e4b --identifier gemma-a --context-length 8192
lms load google/gemma-4-e4b --identifier gemma-b --context-length 8192
lms ps   # confirm both are listed as loaded, independently, each with its own context
```

The `--identifier` values are arbitrary — pick whatever names make sense to you.
`--context-length` is optional; omit it to use the model's default. Both instances also show up
in the desktop app itself (the "My Models"/loaded models panel), not just on the command line —
`lms` is just remote-controlling the same running app.

Register the one node that's actually serving them (same `base_url` — it's the same physical host
and GPU/RAM either way) with `allowed_models` set to the name your callers will actually send, and
`model_aliases` mapping that name to the real loaded identifiers behind it. Set
`max_concurrent_requests` to the number of instances it can genuinely run at once:

```bash
curl -X POST http://localhost:8080/v1/nodes/register \
  -H "Authorization: Bearer <a key allowed on /v1/nodes>" \
  -H "Content-Type: application/json" \
  -d '{
    "host_id": "gpu-box",
    "backend_type": "lmstudio",
    "base_url": "http://localhost:1234",
    "context_window": 8192,
    "max_concurrent_requests": 2,
    "allowed_models": ["google/gemma-4-e4b"],
    "model_aliases": {"google/gemma-4-e4b": ["gemma-a", "gemma-b"]}
  }'
```

Callers keep sending `"model": "google/gemma-4-e4b"` exactly as before — nothing changes on their
end. The orchestrator round-robins across `model_aliases["google/gemma-4-e4b"]` on every request
and rewrites the outgoing `model` field to whichever identifier it picked
(`LMStudioBackend._resolve_model`) before it reaches LM Studio; the response still reports the
original name back to the caller. It's a plain alternating counter, not per-instance load
tracking — `max_concurrent_requests` still caps the *shared* total across both instances, so the
node won't be overloaded, but a given moment could still send more to whichever instance happens
to be slower. A node with no `model_aliases` entry for a model behaves exactly as before.

## Configuration reference

| Var | Default | Purpose |
| --- | --- | --- |
| `ORCHESTRATOR_HOST` | `0.0.0.0` | Gateway bind address |
| `ORCHESTRATOR_PORT` | `8080` | Gateway port |
| `ORCHESTRATOR_API_KEYS_FILE` | `./config/api_keys.json` | Client/key/authorization config |
| `ORCHESTRATOR_AUTH_ENABLED` | `true` | Set `false` to disable auth entirely (local testing only) |
| `LMSTUDIO_BASE_URL` | unset | LM Studio host registered at startup only when explicitly set |
| `LMSTUDIO_TIMEOUT` | `1800` | Per-chunk read timeout to LM Studio (seconds) — see note below |
| `LMSTUDIO_CONNECT_TIMEOUT` | `10` | TCP connect timeout to LM Studio (seconds) — separate from `LMSTUDIO_TIMEOUT`, see note below |
| `LMSTUDIO_POOL_TIMEOUT` | `10` | Connection-pool acquisition timeout (seconds), independent of inference reads |
| `LMSTUDIO_WRITE_TIMEOUT` | `60` | Maximum gap while uploading request bytes (seconds) |
| `LMSTUDIO_MAX_RETRIES` | `2` | Retry count for a connection failure before any chunk arrives — see note below |
| `LMSTUDIO_CONTEXT_WINDOW` | `8192` | Context window advertised for routing |
| `LMSTUDIO_MAX_CONCURRENT_REQUESTS` | `4` | Capacity used by the scheduling queue |
| `LLAMASERVER_TIMEOUT` | `1800` | Per-chunk read timeout to a `llamaserver` host (seconds) — same gap-timeout semantics as `LMSTUDIO_TIMEOUT` above |
| `LLAMASERVER_CONNECT_TIMEOUT` | `10` | TCP connect timeout to a `llamaserver` host (seconds) |
| `LLAMASERVER_POOL_TIMEOUT` | `10` | Connection-pool acquisition timeout (seconds), independent of inference reads |
| `LLAMASERVER_WRITE_TIMEOUT` | `60` | Maximum gap while uploading request bytes (seconds) |
| `LLAMASERVER_MAX_RETRIES` | `2` | Retry count for a connection failure before any chunk arrives, for `llamaserver` hosts |
| `ORCHESTRATOR_DISPATCH_WAIT_TIMEOUT_S` | `120` | How long a queued request waits for a free host slot before failing with `503` |
| `ORCHESTRATOR_THROUGHPUT_WINDOW_S` | `3600` | Rolling window (seconds) behind the `tasks/h` and `tasks/h/slot` columns; kept in memory; after an orchestrator restart the rate is computed over the time observed so far (at least 60 s, at most the window), so it is usable from the first completions |
| `ORCHESTRATOR_ACTIVITY_BUFFER_SIZE` | `500` | Capacity of the in-memory ring buffer behind `GET /v1/activity`; lost on restart |
| `ORCHESTRATOR_LMS_BINARY_PATH` | `lms` | Path to the optional `lms` CLI for external node load visibility — see below |
| `ORCHESTRATOR_EXTERNAL_LOAD_PROBE_INTERVAL_S` | `2` | Cache TTL (seconds) for external load probes; raise it if the `lms` subprocess overhead matters more than freshness for your setup |
| `ORCHESTRATOR_LEASE_TTL_S` | `180` | Short node-lease length. A heartbeat renews it; a dead holder loses the node when it expires |
| `ORCHESTRATOR_LEASE_CEILING_S` | `10800` | Default hard ceiling (3 hours) on a reservation that does not set its own |
| `ORCHESTRATOR_LEASE_MAX_CEILING_S` | `10800` | Longest ceiling a reservation may request. Must be at least `ORCHESTRATOR_LEASE_CEILING_S` |
| `ORCHESTRATOR_LEASE_MIN_ACTIVE_NODES` | `1` | Healthy unleased nodes that must stay in ordinary routing |

**Long-running generations**: the orchestrator always talks to LM Studio via its streaming
protocol internally, even for a non-streaming caller — so `LMSTUDIO_TIMEOUT` is a *gap* timeout
(max silence between received bytes), not a cap on total generation time. A response that's just slow to
produce is never retried on timeout: read silence does not establish whether the backend is
still generating or stalled, and resending the same prompt could compound the wait.
`LMSTUDIO_MAX_RETRIES` only covers a connection failure before any output has arrived at all
(e.g. LM Studio not running yet).

`LMSTUDIO_TIMEOUT` and `LLAMASERVER_TIMEOUT` default to **1800 seconds of read silence**,
covering the first response bytes and later gaps. This generous ceiling permits multi-minute
prefill and does not limit total generation duration while bytes keep arriving. Increase it for
workloads needing more than 30 minutes of prefill. Explicit `""`, `"0"`, or `"none"` (any case)
preserves unbounded reads; unset now selects the finite default. A healthy `/health/ready` does
not prove that older inference exchanges are progressing (see
[ADR-0014](docs/adr/0014-request-lifetimes-and-finite-progress.md)).

**Independent transport bounds**: `*_CONNECT_TIMEOUT`, `*_POOL_TIMEOUT` and `*_WRITE_TIMEOUT`
default to 10, 10 and 60 seconds. Health checks retain an independent 10-second timeout. These
bounds remain finite when reads are explicitly unbounded. Timeouts fail without retry and return
`504 backend_timeout` before response headers; an already-started stream closes on error.

Disconnecting the inbound client cancels and awaits backend work before returning its node slot,
for both response modes. Queue waits and streaming bodies closed before first iteration also
clean up their ownership. The slot is released exactly once, after active response cleanup.

For genuinely long responses, also prefer **streaming** (`"stream": true` in the request body):
the client gets tokens as they're generated instead of waiting in silence for the whole response.
Note that the concurrency slot is held for a request's entire duration either way (streaming or
not) — a long generation still occupies one of `LMSTUDIO_MAX_CONCURRENT_REQUESTS` for as long as
it runs; register more hosts if you need to run many long generations at once.

## API surface

- `POST /v1/chat/completions` — OpenAI-compatible chat completions (streaming and non-streaming).
- `POST /v1/nodes/register`, `PATCH /v1/nodes/{host_id}`, `POST /v1/nodes/{host_id}/heartbeat`,
  `DELETE /v1/nodes/{host_id}`, `GET /v1/nodes` — manage model hosts.
- `GET /v1/capacity` — configured node-level `max_concurrent_requests` summed across online hosts. Pass
  `?model=<name>` to return the effective capacity for that model only, across online, unleased
  hosts that can serve it.
- `GET /v1/activity` — recent completed, failed, or loading chat completions from an in-memory ring buffer
  (`limit`, optional `model`, `client`, `max_age_s`). Clients should set `X-Client` (for example
  `llm-ask`) so operators can tell workers apart.
- `POST /v1/node-leases`, `POST /v1/node-leases/heartbeat`, `DELETE /v1/node-leases`,
  `POST /v1/node-leases/force-release` — reserve a node for a real-LLM check. See below.
- `GET /v1/e4/runtime`, `POST /v1/e4/input-tokens` — read-only runtime attestation and rendered
  prompt token counts on a leased `llama-server` router. See
  [the node test lease spec](docs/specs/20261025-node-test-lease.md#e4-runtime-attestation-and-input-token-counts).
- `GET /health/live`, `GET /health/ready` — liveness/readiness (no auth required).

## Reserving a node for a real-LLM check

`llm-home-lab-run` takes one node out of ordinary routing, runs a command, and puts the node
back. Tests keep calling this orchestrator. The wrapper sets the command's `OPENAI_BASE_URL`
and `ORCHESTRATOR_BASE_URL` to a leased base that ends in `/v1` and carries the token in the
path. A client that only uses that base, including one that posts `{base}/chat/completions` and
reads `{base}/capacity`, lands on the reserved node without sending a custom header. Sending
`X-LLM-Node-Lease` to the normal origin still pins the same way. Other callers do not get that
node. A crashed wrapper stops heartbeating and the node returns within
`ORCHESTRATOR_LEASE_TTL_S` (3 minutes). The hold cannot run past its hard ceiling: 3 hours by
default (`ORCHESTRATOR_LEASE_CEILING_S`), or the `ceiling_s` the reservation requested, which
cannot exceed `ORCHESTRATOR_LEASE_MAX_CEILING_S`.

```bash
uv run llm-home-lab-run --model google/gemma-4-e4b -- python check_real_model.py
uv run llm-home-lab-run --node gpu-box --ceiling-seconds 7200 -- uv run pytest tests/test_live.py
```

From another repository's worktree, run the wrapper out of a llm-home-lab checkout. Do not
install it with `uv tool` or `pipx`. `ORCHESTRATOR_BASE_URL` (origin, or a base that already
ends in `/v1`) and `ORCHESTRATOR_API_KEY` are read from the environment:

```bash
uv run --project "$LLM_HOME_LAB_REPO" -- llm-home-lab-run --node "$NODE" -- pytest
```

The command's `ORCHESTRATOR_BASE_URL` and `OPENAI_BASE_URL` are then the leased base. Use that
value as the client base. Do not append another `/v1`.

A refusal exits 2 and prints which nodes exist, who holds them, and until when. An unreachable
orchestrator exits 3. The command's own exit code is passed through. `--node` and `--model`
choose the node. Details, including force-release, are in
[the node test lease spec](docs/specs/20261025-node-test-lease.md).

An API key used both to reserve and to call `/v1/chat/completions` needs a path prefix that
covers `/v1/node-leases` and `/v1/chat/completions` (a prefix of `/v1/` does).

## Asking the local model from a shell (`llm-ask`)

`llm-ask` sends one plain-text prompt and prints only the answer, with thinking off by default so
a call costs roughly 800-2000 tokens instead of risking a runaway reasoning loop. It always
uses `gemma-4-26B-A4B-it` and reads `ORCHESTRATOR_BASE_URL` (default `http://127.0.0.1:8080/v1`)
and `ORCHESTRATOR_API_KEY`. A bare gateway origin uses the `/v1` API prefix.
Requests go directly to the gateway and ignore proxy environment variables.
Run it from a checkout with `uv run llm-ask`.

```bash
uv run llm-ask "Explain what a mutex is in one sentence"
uv run llm-ask < question.txt
{ echo "summarise with citations:"; cat log.txt; } | uv run llm-ask
uv run llm-ask --think "Find the bug in this algorithm: ..."
```

The command reads stdin only when you omit the positional prompt and stdin is not a terminal.

The default request uses temperature 0 and a 4096-token cap. With `--think`, the request uses
a fixed budget of 2048 tokens with temperature 1.0, top_p 0.95, top_k 64, and a 4548-token cap.

Inside a node lease, the wrapper sets `ORCHESTRATOR_BASE_URL`, so nothing else changes:
`uv run llm-home-lab-run --model gemma-4-26B-A4B-it -- uv run llm-ask "..."`.

Cold loading requires `autoload: true` for the model. On a `503 model_loading` response,
`llm-ask` follows the gateway retry delay, makes a final check at the 600-second deadline,
and reports the gateway message if that check still returns `model_loading`.
Exit code 0 indicates success, and exit code 1 reports an error on stderr.
The command accepts plain text and prints the answer text.

## Fleet view MCP (`llm-home-lab-mcp`)

Read-only stdio MCP server for fleet supervisors. It wraps `GET /v1/nodes`, `/v1/capacity`,
`/v1/alerts`, and `/v1/activity` — no lease, load, or control tools. Install the package from a
checkout (`uv sync`), then register the server in your MCP harness (Firstmate registers it after
merge). Uses `ORCHESTRATOR_BASE_URL` (gateway origin, default `http://127.0.0.1:8080`) and
`ORCHESTRATOR_API_KEY`.

```bash
uv run llm-home-lab-mcp   # stdio — for harnesses that launch the command themselves
```

Claude Code:

```bash
claude mcp add --transport stdio llm-home-lab -- uv run --project /path/to/llm-home-lab llm-home-lab-mcp
```

Cursor (user `mcp.json`):

```json
"llm-home-lab": {
  "command": "uv",
  "args": ["run", "--project", "/path/to/llm-home-lab", "llm-home-lab-mcp"],
  "env": {
    "ORCHESTRATOR_BASE_URL": "http://127.0.0.1:8080",
    "ORCHESTRATOR_API_KEY": "your-key"
  }
}
```

Tools: `fleet_status`, `recent_activity` (optional `limit`, `model`, `client`, `max_age_s`),
`capacity` (optional `model`). Spec:
[docs/specs/20261203-fleet-view-mcp.md](docs/specs/20261203-fleet-view-mcp.md).

## Terminal dashboard (TUI)

A terminal dashboard shows live node health, completion metrics, and node load —
comparable to `docker stats`. It's a separate client that doesn't need to run on the same machine
as the orchestrator. The Nodes panel is a full registration UI, not just a viewer: press `n` or
click "+ New Node" to register a new node, select a row and press `e` to edit its parameters in
place, or press `x` to deregister it (after a confirmation dialog). The form has one models table for names, optional slot and context overrides, aliases, and
an allowed toggle. The “Restrict routing to checked models” checkbox enables the allowlist,
preventing requests for other models from reaching the node. Existing disallowed model rows stay
unchecked. With restriction enabled, at least one model must be checked; turn it off for
unrestricted routing, even when model rows are present.
Registration uses the largest specified slot and context values as node fallbacks, or 1 slot
and 4096 tokens respectively when none are specified; editing leaves existing fallbacks unchanged. Multi-model nodes expand into a summary row plus indented per-model child rows
starting at the `status` column (showing live per-model `in_flight/slots`, state colours, errors,
throughput, and completion metrics, with compact per-model sub-charts under **Node Load** toggled
via `m`). For sorting and changing the saved node order, see the
[node order controls](docs/specs/20260719-tui-operator-dashboard.md#behavior).
A node reserved for a real-LLM check shows `reserved` (or `expiring`) with the holder and the
hard ceiling, in a colour that is not the online or offline colour. A reserved node that is
also offline keeps both colours. See
[node-lease-states.svg](docs/specs/assets/node-lease-states.svg).

```bash
uv sync
uv run llm-home-lab-tui --base-url http://localhost:8080 --api-key sk-dev-changeme
```

Add a client entry to `config/api_keys.json` scoped to what the dashboard reads:

```json
{
  "client_id": "tui-dashboard",
  "allowed_path_prefixes": ["/v1/nodes"],
  "keys": [{"key": "sk-dev-changeme", "expires_at": null}]
}
```

Path-prefix authorization doesn't distinguish HTTP methods, so the same `/v1/nodes` scope above
already permits the dashboard's register/edit/deregister requests — there's no separate write
scope to add.

`--base-url`/`ORCHESTRATOR_BASE_URL` and `--api-key`/`ORCHESTRATOR_API_KEY` are interchangeable
(flag or env var); `--interval` controls the poll frequency in seconds (default `2`). The Node
Load panel charts each node's `in_flight / effective_max_concurrent_requests` on one fixed 0..1 scale.
Full utilization is the desired lab state. Alerts and Queue & Tokens panels are not displayed.

Refreshes read recorded state without triggering host probes. Keep the orchestrator's
[background health poller](docs/adr/0006-background-health-poller.md) enabled for fresh health
readings; the dashboard no longer drives readiness checks. For refresh errors
and timeouts, see the [TUI behavior reference](docs/specs/20260719-tui-operator-dashboard.md#behavior).

## Demo workload script

`scripts/demo_workload.py` generates a burst of concurrent chat completion requests against the
orchestrator, for exercising and observing routing across multiple registered nodes — pair it
with the TUI dashboard (above) in another terminal to watch live request distribution:

```bash
uv run python scripts/demo_workload.py \
  --base-url http://localhost:8080 --api-key sk-dev-changeme \
  --model google/gemma-4-e4b --concurrency 8 --count 40
```

The orchestrator routes each request to the least-loaded healthy node (by current
`in_flight / max_concurrent_requests`), so with `--concurrency` above 1 you should see load
spread across all your registered nodes rather than piling onto just one — that's what to point
at in the TUI's node table. `--base-url`/`ORCHESTRATOR_BASE_URL` and
`--api-key`/`ORCHESTRATOR_API_KEY` work the same as for the TUI. `--model` must match a model
actually loaded/allowed on your nodes.

## How it works

- **Routing**: a policy-scored engine picks the best available host per request (e.g. lowest
  latency), with sticky sessions so a conversation stays on the same host.
- **Health**: hosts that fail health checks are excluded from routing until they recover.
- **Capacity**: requests queue (priority + fair scheduling across clients) when every eligible
  host is already at its concurrency limit, instead of failing outright.
- **Auth**: every client has its own key(s) and is restricted to the endpoints it needs; every
  decision is audit-logged.

Design docs and specs for each piece live in `docs/specs/` and `docs/plans/`, and project
planning/issue tracking lives in `.plan/` (synced to GitHub via Planhub) if you want the deeper
detail — none of that is needed to just run the thing.
