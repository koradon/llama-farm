# Per-host task throughput and busy/total slot display

## Status

draft

## Summary

Per-host `tasks/h` and `tasks/h/slot` metrics are exposed on `GET /v1/nodes` and in the TUI.
Busy/total slot counts remain available through the API. Dashboard layout is owned by
[tui-operator-dashboard](20260719-tui-operator-dashboard.md).

## User stories

- As the operator, I want tasks per hour, and tasks per hour per slot, for each host, so I can
  judge how well each machine performs relative to its parallelism.

## Requirements

- `ExternalLoadStatus` gains `total_slots` and `busy_slots` (both `None` by default).
  `LlamaCPPServerLoadProbe` sets them to the `/slots` list length and the `is_processing` count;
  `ExternalLoadProbe` (LM Studio) leaves them `None`. `queued` is unchanged (backward compatible).
- `GET /v1/nodes` `external_load` adds `total_slots` and `busy_slots`.
- **A processed task** is one healthy completion under the same `_completion_is_healthy` condition
  as `MetricsRegistry.record_host_completion` (see
  [per-node-throughput-and-token-metrics](2026-08-10-per-node-throughput-and-token-metrics.md)). A
  `BackendError`, an empty or truncated completion, and a stream without a healthy finish are
  **not** counted. A streaming completion counts even if the backend reported no usage.
- Completions are recorded in an in-memory `CompletionLog` (a per-host deque of completion
  timestamps), at the same call sites as `record_host_completion`. Nothing is persisted.
- **Window:** the trailing `window` (default 1 hour, `ORCHESTRATOR_THROUGHPUT_WINDOW_S`) ending
  at the query time, half-open: a completion at exactly `now - window` is out, one at `now` is in.
  Completions older than the window are dropped on write.
- `tasks_per_hour = count_in_window * 1h / observed`, where `observed = min(window, max(now - started_at,
  MIN_OBSERVED))`: `started_at` is when the orchestrator created the log (tracking started),
  `MIN_OBSERVED` is 60 s, and the window cap wins for windows shorter than 60 s. After a full window
  it equals `count * 1h / window`.
- `tasks_per_hour_per_slot = tasks_per_hour / total_slots`, or `null` (rendered `n/a`) when
  `total_slots` is unknown (`None`) or zero.
- `GET /v1/nodes` adds, per node, `throughput: {window_s, tasks_per_hour,
  tasks_per_hour_per_slot}`. The TUI renders `tasks/h` and `tasks/h/slot` after `errors`, one
  decimal; a missing value renders `n/a`.

## Behavior

**No completions in the window** gives `tasks_per_hour == 0.0` and, with a known slot count,
`tasks_per_hour_per_slot == 0.0` — never a division by zero. The only divisor is `total_slots`,
and it is guarded.

**Unknown slot count is not guessed.** LM Studio hosts report no slot pool, so their per-slot
rate is `n/a`; `max_concurrent_requests` is a routing cap, not a slot count, and is not
substituted.

**Early window after a restart.** The log is in memory only, so a restarted orchestrator starts
with no completions and reports `0.0` (not `n/a`) from the moment it is tracking. The rate divides
by the time observed since start rather than the full window, so it is usable from the first
completions. The observed time is floored at 60 s to avoid extrapolating a single completion
seconds after start; below that floor the rate is a lower bound. Tracking starts at orchestrator
start for every host, so a host registered later reads low until a window has passed. The per-slot
rate stays `n/a` when the slot count is unknown.

## Acceptance scenarios (BDD)

`docs/specs/features/20260810-per-host-task-throughput.feature`.

## Related

- Spec: [llamaserver-backend-adapter](20260804-llamaserver-backend-adapter.md) — load probe
  whose open question this resolves
- Spec: [per-node-throughput-and-token-metrics](2026-08-10-per-node-throughput-and-token-metrics.md)
  — the cumulative in-memory counters; this spec adds the in-memory windowed rate beside them
- ADR: [0011-in-memory-completion-log-for-windowed-throughput](../adr/0011-in-memory-completion-log-for-windowed-throughput.md)
- Module: `src/llm_home_lab/observability/completion_log.py`

## Open Questions

- Follow-up: per-slot rate for LM Studio hosts, if a slot-like count becomes available.
- Follow-up: warm the window after a restart (e.g. from a durable log) so history survives restarts.
- Follow-up: windowed token throughput (tokens per hour) from the same log.
