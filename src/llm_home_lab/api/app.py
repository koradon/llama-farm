import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.types import Receive

from llm_home_lab.api.e4 import E4_ALIASES, gateway_build, runtime_body
from llm_home_lab.api.lifetime import RequestLifetimeMiddleware, SlotStream, SlotStreamingResponse
from llm_home_lab.api.models import ChatCompletionRequest, Message
from llm_home_lab.backends.base import (
    BackendConnectionError,
    BackendError,
    BackendResponse,
    BackendResponseError,
    BackendTimeoutError,
    ChatBackend,
    RouterModelState,
)
from llm_home_lab.backends.http_stream import closing_chunks
from llm_home_lab.backends.llamaserver import LlamaCPPServerBackend, ModelNotResidentError
from llm_home_lab.health.monitor import HealthMonitor
from llm_home_lab.leases.book import NodeLeaseBook
from llm_home_lab.leases.models import (
    LEASE_HEADER,
    LeaseEndedError,
    LeaseInvalidError,
    LeaseNotFoundError,
    LeaseNotHeldError,
    LeaseRefusedError,
    LeaseSettings,
    NodeLease,
    ReservableHost,
)
from llm_home_lab.leases.path import rewrite_lease_path
from llm_home_lab.observability.activity_log import (
    MAX_ACTIVITY_AGE_S,
    ActivityLog,
    ActivityStatus,
    client_label_from_headers,
)
from llm_home_lab.observability.alerts import AlertEvaluator
from llm_home_lab.observability.completion_log import CompletionLog
from llm_home_lab.observability.metrics import MetricsRegistry
from llm_home_lab.registry.external_load import ExternalLoadProbe, ExternalLoadStatus, LoadProbe
from llm_home_lab.registry.models import (
    HostCapabilities,
    HostCapacity,
    HostInfo,
    HostNotRegisteredError,
    ModelLimits,
    SwapMode,
)
from llm_home_lab.registry.registry import HostRegistry
from llm_home_lab.routing.engine import RoutingEngine
from llm_home_lab.routing.models import NoAvailableBackendError, RoutingCandidate
from llm_home_lab.scheduling.queue import SchedulingQueue
from llm_home_lab.security.key_store import ApiKeyStore

access_logger = logging.getLogger("llm_home_lab.access")
audit_logger = logging.getLogger("llm_home_lab.audit")
health_logger = logging.getLogger("llm_home_lab.health")

AUTH_EXEMPT_PATHS = {"/health/live", "/health/ready", "/metrics"}


DEFAULT_MODEL_LOADING_RETRY_AFTER_S = 5


class ModelNotAvailableError(Exception):
    """No registered host serves the requested model."""


class ModelCapacityExceededError(Exception):
    """A host could serve the model but loading it now would exceed its memory budget."""


class ModelLoadingError(Exception):
    """The requested model is currently loading on the target router node(s)."""

    def __init__(
        self, message: str, retry_after_s: int = DEFAULT_MODEL_LOADING_RETRY_AFTER_S
    ) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ModelLimitsPayload(BaseModel):
    max_concurrent_requests: int | None = Field(default=None, gt=0)
    context_window: int | None = Field(default=None, gt=0)
    autoload: bool = False


class NodeRegistrationRequest(BaseModel):
    host_id: str
    backend_type: str
    context_window: int
    base_url: str
    max_concurrent_requests: int
    allowed_models: list[str] | None = None
    memory_budget_gb: float | None = None
    model_sizes_gb: dict[str, float] | None = None
    model_aliases: dict[str, list[str]] | None = None
    position: int | None = None
    model_limits: dict[str, ModelLimitsPayload] | None = None
    swap_mode: SwapMode = "none"


class NodeLeaseCreateRequest(BaseModel):
    holder: str
    host_id: str | None = None
    model: str | None = None
    ceiling_s: int | None = None


class NodeLeaseForceReleaseRequest(BaseModel):
    host_id: str


class NodeUpdateRequest(BaseModel):
    backend_type: str | None = None
    context_window: int | None = None
    base_url: str | None = None
    max_concurrent_requests: int | None = None
    allowed_models: list[str] | None = None
    memory_budget_gb: float | None = None
    model_sizes_gb: dict[str, float] | None = None
    model_aliases: dict[str, list[str]] | None = None
    position: int | None = None
    model_limits: dict[str, ModelLimitsPayload] | None = None
    swap_mode: SwapMode | None = None


_NODE_CAPABILITY_FIELDS = {
    "backend_type",
    "context_window",
    "base_url",
    "allowed_models",
    "memory_budget_gb",
    "model_sizes_gb",
    "model_aliases",
    "position",
    "model_limits",
    "swap_mode",
}
_NODE_CAPACITY_FIELDS = {"max_concurrent_requests"}


def _to_model_limits(
    raw: dict[str, ModelLimitsPayload] | None,
) -> dict[str, ModelLimits] | None:
    if raw is None:
        return None
    return {
        model: ModelLimits(
            max_concurrent_requests=entry.max_concurrent_requests,
            context_window=entry.context_window,
            autoload=entry.autoload,
        )
        for model, entry in raw.items()
    }


def _serialize_model_limits(
    limits: dict[str, ModelLimits] | None,
) -> dict[str, dict[str, int | bool]] | None:
    if limits is None:
        return None
    return {model: entry.to_dict() for model, entry in limits.items()}


def _error_response(status_code: int, message: str, error_type: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type, "code": code}},
    )


def create_app(
    registry: HostRegistry,
    router: RoutingEngine,
    health_monitor: HealthMonitor,
    scheduling_queue: SchedulingQueue,
    backend_factories: Mapping[str, Callable[[HostCapabilities], ChatBackend]],
    metrics_registry: MetricsRegistry,
    alert_evaluator: AlertEvaluator,
    key_store: ApiKeyStore | None = None,
    auth_enabled: bool = True,
    dispatch_wait_timeout: float = 30.0,
    dispatch_poll_interval: float = 0.1,
    external_load_probe: LoadProbe | None = None,
    health_poll_interval: float | None = None,
    completion_log: CompletionLog | None = None,
    activity_log: ActivityLog | None = None,
    lease_book: NodeLeaseBook | None = None,
    lease_settings: LeaseSettings | None = None,
    lease_clock: Callable[[], datetime] | None = None,
    health_clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    if auth_enabled and key_store is None:
        raise ValueError("key_store is required when auth_enabled is True")

    external_load_probe = external_load_probe or ExternalLoadProbe()
    completion_log = completion_log or CompletionLog()
    activity_log = activity_log or ActivityLog()
    lease_book = lease_book or NodeLeaseBook(lease_settings)
    e4_gateway_build = gateway_build()

    def _lease_now() -> datetime:
        if lease_clock is None:
            return datetime.now(UTC)
        return lease_clock()

    def _health_now() -> datetime:
        if health_clock is None:
            return datetime.now(UTC)
        return health_clock()

    backends_by_id: dict[str, ChatBackend] = {}
    backend_capabilities_by_id: dict[str, HostCapabilities] = {}

    def _backend_for(host_id: str, capabilities: HostCapabilities) -> ChatBackend:
        backend = backends_by_id.get(host_id)
        if backend is None or backend_capabilities_by_id[host_id] != capabilities:
            backend = backend_factories[capabilities.backend_type](capabilities)
            # The registry's host_id, not whatever the factory assigned, is the identifier
            # routing/health/scheduling key on everywhere else.
            backend.backend_id = host_id
            backends_by_id[host_id] = backend
            backend_capabilities_by_id[host_id] = capabilities
        return backend

    def _prune_backend_cache() -> None:
        live_ids = {host.host_id for host in registry.hosts()}
        for stale_id in set(backends_by_id) - live_ids:
            del backends_by_id[stale_id]
            del backend_capabilities_by_id[stale_id]
        for stale_id in set(external_loads) - live_ids:
            del external_loads[stale_id]
        for stale_id in set(router_models) - live_ids:
            del router_models[stale_id]
        router_models_available.intersection_update(live_ids)

    router_models: dict[str, list[RouterModelState]] = {}
    router_models_available: set[str] = set()

    def _router_model_map(host_id: str) -> dict[str, RouterModelState]:
        return {entry.id: entry for entry in router_models.get(host_id, ())}

    def _is_router_model_failed(host: HostInfo, model: str) -> bool:
        if host.capabilities.swap_mode != "router":
            return False
        entry = _router_model_map(host.host_id).get(model)
        return entry is not None and (entry.failed or entry.state == "failed")

    def _is_router_model_loading(host: HostInfo, model: str) -> bool:
        if host.capabilities.swap_mode != "router":
            return False
        entry = _router_model_map(host.host_id).get(model)
        return entry is not None and entry.state == "loading"

    def _is_host_model_healthy(host: HostInfo, model: str | None, at: datetime) -> bool:
        if model is None or host.capabilities.swap_mode != "router":
            return True
        return health_monitor.is_model_healthy(host.host_id, model, at) and not (
            _is_router_model_failed(host, model)
        )

    def _host_model_may_admit(host: HostInfo, model: str | None, at: datetime) -> bool:
        if model is None or host.capabilities.swap_mode != "router":
            return True
        if _is_router_model_failed(host, model):
            return False
        return health_monitor.may_admit_model(host.host_id, model, at)

    def _sync_router_models(host: HostInfo, states: list[RouterModelState] | None) -> None:
        if states is None:
            router_models_available.discard(host.host_id)
        else:
            router_models[host.host_id] = states
            router_models_available.add(host.host_id)

    def _model_throughput_dict(host: HostInfo, model_id: str, at: datetime) -> dict[str, object]:
        slots = host.effective_max_concurrent_requests(model_id)
        return {
            "window_s": completion_log.window.total_seconds(),
            "tasks_per_hour": completion_log.tasks_per_hour_for_model(host.host_id, model_id, at),
            "tasks_per_hour_per_slot": completion_log.tasks_per_hour_per_slot_for_model(
                host.host_id, model_id, at, slots
            ),
        }

    def _serialize_node_models(host: HostInfo, at: datetime) -> list[dict[str, object]] | None:
        if host.capabilities.swap_mode != "router" or host.host_id not in router_models_available:
            return None
        seen: set[str] = set()
        items: list[dict[str, object]] = []
        for entry in router_models.get(host.host_id, ()):
            seen.add(entry.id)
            items.append(
                {
                    "id": entry.id,
                    "state": entry.state,
                    "healthy": _is_host_model_healthy(host, entry.id, at),
                    "recent_failures": health_monitor.model_failure_count(host.host_id, entry.id),
                    "in_flight": host.in_flight_by_model.get(entry.id, 0),
                    "max_concurrent_requests": host.effective_max_concurrent_requests(entry.id),
                    "throughput": _model_throughput_dict(host, entry.id, at),
                }
            )
        for tracked_model in health_monitor.tracked_models(host.host_id):
            if tracked_model in seen:
                continue
            items.append(
                {
                    "id": tracked_model,
                    "state": "unknown",
                    "healthy": _is_host_model_healthy(host, tracked_model, at),
                    "recent_failures": health_monitor.model_failure_count(
                        host.host_id, tracked_model
                    ),
                    "in_flight": host.in_flight_by_model.get(tracked_model, 0),
                    "max_concurrent_requests": host.effective_max_concurrent_requests(
                        tracked_model
                    ),
                    "throughput": _model_throughput_dict(host, tracked_model, at),
                }
            )
        return items

    def _serialize_model_throughput(host: HostInfo, at: datetime) -> dict[str, dict[str, object]]:
        models: set[str] = set(host.in_flight_by_model) | set(
            completion_log.tracked_models(host.host_id)
        )
        if host.capabilities.model_limits:
            models.update(host.capabilities.model_limits)
        return {model_id: _model_throughput_dict(host, model_id, at) for model_id in sorted(models)}

    def _any_loading_router_host(hosts: Sequence[HostInfo], model: str, at: datetime) -> bool:
        return any(
            host.capabilities.swap_mode == "router"
            and health_monitor.is_healthy(host.host_id, at)
            and _host_model_may_admit(host, model, at)
            and (
                host.capabilities.allowed_models is None
                or model in host.capabilities.allowed_models
            )
            and _is_router_model_loading(host, model)
            for host in hosts
        )

    def _fits_in_budget(host: HostInfo, model: str, loaded: list[str]) -> bool:
        budget = host.capabilities.memory_budget_gb
        if budget is None:
            return False  # no on-demand-loading budget configured: strict default applies

        sizes = host.capabilities.model_sizes_gb or {}
        requested_size = sizes.get(model)
        if requested_size is None:
            return False  # can't verify it fits: fail closed

        current_usage = 0.0
        for loaded_model in loaded:
            size = sizes.get(loaded_model)
            if size is None:
                return False  # can't verify current headroom: fail closed
            current_usage += size

        return current_usage + requested_size <= budget

    def _router_autoload_models(host: HostInfo) -> set[str]:
        caps = host.capabilities
        if (
            caps.swap_mode != "router"
            or caps.allowed_models is not None
            or caps.memory_budget_gb is not None
        ):
            return set()
        return {model for model, limits in (caps.model_limits or {}).items() if limits.autoload}

    def _reserve_model_slot(host: HostInfo, model: str) -> None:
        if model in _router_autoload_models(host) and model not in host.in_flight_by_model:
            host.router_inventory_epoch = object()
        registry.acquire_slot_for_model(host.host_id, model=model)

    def _release_model_slot(host: HostInfo, model: str) -> None:
        try:
            current = registry.get(host.host_id)
        except HostNotRegisteredError:
            return
        if current.registration_id is not host.registration_id:
            return
        if current.in_flight_by_model.get(model) == 1 and (
            model in _router_autoload_models(host) or model in _router_autoload_models(current)
        ):
            current.router_inventory_epoch = object()
        registry.release_owned_slot(host.host_id, host.registration_id, model=model)

    async def _model_capable_hosts(
        model: str,
        hosts: Sequence[HostInfo] | None = None,
        *,
        require_known: bool = False,
        observations: dict[str, object] | None = None,
    ) -> tuple[list[HostInfo], bool]:
        observed = {} if observations is None else observations

        async def discover(host: HostInfo) -> tuple[HostInfo | None, bool]:
            epoch = host.router_inventory_epoch
            conflicting_work = _router_has_conflicting_work(host, model)
            loaded = None
            known_unloaded = False
            if host.capabilities.allowed_models is None:
                backend = _backend_for(host.host_id, host.capabilities)
                list_states = (
                    getattr(backend, "list_model_states", None)
                    if host.capabilities.swap_mode == "router"
                    else None
                )
                if list_states is not None:
                    try:
                        if require_known:
                            states = await asyncio.wait_for(
                                list_states(raise_on_timeout=True),
                                timeout=getattr(backend, "health_timeout", 10.0),
                            )
                        else:
                            states = await list_states(raise_on_timeout=True)
                    except (TimeoutError, BackendTimeoutError):
                        if not conflicting_work and host.router_inventory_epoch is epoch:
                            _sync_router_models(host, None)
                        if require_known:
                            health_logger.warning(
                                "Model inventory timed out for host %s", host.host_id
                            )
                            return None, False
                    else:
                        if not conflicting_work and host.router_inventory_epoch is epoch:
                            _sync_router_models(host, states)
                        if states is not None:
                            loaded = [
                                entry.id
                                for entry in states
                                if not entry.failed and entry.state in ("loaded", "sleeping")
                            ]
                            known_unloaded = any(
                                entry.id == model and entry.state == "unloaded" and not entry.failed
                                for entry in states
                            )
                else:
                    list_models = getattr(backend, "list_models", None)
                    if list_models is not None:
                        try:
                            if require_known:
                                loaded = await asyncio.wait_for(
                                    list_models(), timeout=getattr(backend, "health_timeout", 10.0)
                                )
                            else:
                                loaded = await list_models()
                        except (TimeoutError, BackendTimeoutError):
                            if require_known:
                                health_logger.warning(
                                    "Model inventory timed out for host %s", host.host_id
                                )
                                return None, False
            current = next((h for h in registry.hosts() if h.host_id == host.host_id), None)
            if current is None:
                return None, False
            allowed = current.capabilities.allowed_models
            if allowed is not None:
                return (current if model in allowed else None), False
            if (current.capabilities.backend_type, current.capabilities.base_url) != (
                host.capabilities.backend_type,
                host.capabilities.base_url,
            ) or host.capabilities.allowed_models is not None:
                return await discover(current)
            autoload_models = _router_autoload_models(current)
            if autoload_models and current is not host:
                return await discover(current)
            if autoload_models:
                observed[host.host_id] = (
                    object() if conflicting_work and observations is not None else epoch
                )
            if loaded is None:
                return (None if require_known or autoload_models else current), False
            if known_unloaded and model in autoload_models:
                return current, False
            if model in loaded or _fits_in_budget(current, model, loaded):
                return current, False
            return None, current.capabilities.memory_budget_gb is not None

        tasks = [
            asyncio.create_task(discover(host))
            for host in (registry.hosts() if hosts is None else hosts)
        ]
        if not tasks:
            return [], False
        try:
            done, _ = await asyncio.wait(tasks)
            results = [task.result() for task in done]
            matching = [
                host
                for host, _ in results
                if host is not None
                and (
                    observations is not None
                    or observed.get(host.host_id, host.router_inventory_epoch)
                    is host.router_inventory_epoch
                )
            ]
            return matching, any(blocked for _, blocked in results)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _node_status(host_id: str, at: datetime) -> str:
        if not health_monitor.has_probe_history(host_id):
            return "unknown"
        return "online" if health_monitor.is_healthy(host_id, at) else "offline"

    def _node_health(host_id: str) -> dict[str, int]:
        return {"recent_failures": health_monitor.failure_count(host_id)}

    def _router_has_conflicting_work(host: HostInfo, model: str) -> bool:
        autoload_models = _router_autoload_models(host)
        return host.in_flight > host.in_flight_by_model.get(model, 0) and (
            model in autoload_models
            or any(active in autoload_models for active in host.in_flight_by_model)
        )

    def _other_autoload_model_is_loading(host: HostInfo, model: str) -> bool:
        autoload_models = _router_autoload_models(host)
        return any(
            entry.id != model
            and entry.id in autoload_models
            and entry.state == "loading"
            and not entry.failed
            for entry in router_models.get(host.host_id, ())
        )

    def _router_swap_blocks(host: HostInfo, model: str) -> bool:
        return _router_has_conflicting_work(host, model) or _other_autoload_model_is_loading(
            host, model
        )

    def _eligible_candidates(
        hosts: list[HostInfo], at: datetime, model: str | None = None
    ) -> list[RoutingCandidate]:
        candidates = []
        for host in hosts:
            if not health_monitor.is_healthy(host.host_id, at):
                continue
            if not _host_model_may_admit(host, model, at):
                continue
            if model is not None and _is_router_model_loading(host, model):
                continue
            if model is not None and _router_swap_blocks(host, model):
                continue
            effective_max = host.effective_max_concurrent_requests(model)
            if host.in_flight >= effective_max:
                continue
            # No real latency measurement yet (see routing spec's Open Questions), so use
            # each host's current load relative to its own capacity as a least-connections
            # proxy — otherwise every request ties and falls back to alphabetical backend_id,
            # filling one host before ever trying the others.
            load_ratio = host.in_flight / effective_max
            candidates.append(
                RoutingCandidate(
                    backend=_backend_for(host.host_id, host.capabilities),
                    latency_ms=load_ratio,
                    context_window=host.effective_context_window(model),
                )
            )
        return candidates

    async def _reservable_hosts(model: str | None) -> list[ReservableHost]:
        capable_ids: set[str] | None
        if model is None:
            capable_ids = None
        else:
            capable, _budget_blocked = await _model_capable_hosts(model)
            capable_ids = {host.host_id for host in capable}
        now = _lease_now()
        return [
            ReservableHost(
                host_id=host.host_id,
                status=_node_status(host.host_id, now),
                healthy=health_monitor.is_healthy(host.host_id, now),
                serves_requested_model=capable_ids is None or host.host_id in capable_ids,
            )
            for host in registry.hosts()
        ]

    # Last external-load result per host, written only by _probe_all_hosts. /v1/nodes serves
    # this instead of probing inline so a slow host (`lms ps --host` can take its full timeout)
    # never delays the dashboard's request; a host not probed yet reports "unavailable".
    external_loads: dict[str, ExternalLoadStatus] = {}

    async def _probe_unhealthy_router_models(
        host: HostInfo,
        backend: ChatBackend,
        states: Sequence[RouterModelState],
        epoch: object,
    ) -> None:
        if not callable(getattr(backend, "complete", None)):
            return
        probe_timeout = getattr(backend, "health_timeout", 10.0)
        for entry in states:
            if entry.failed or entry.state != "loaded":
                continue
            current = next((h for h in registry.hosts() if h.host_id == host.host_id), None)
            if (
                current is None
                or current is not host
                or current.router_inventory_epoch is not epoch
                or current.capabilities.swap_mode != "router"
                or backends_by_id.get(host.host_id) is not backend
            ):
                return
            allowed = current.capabilities.allowed_models
            if allowed is not None and entry.id not in allowed:
                continue
            if lease_book.is_held(host.host_id, _lease_now()):
                return
            probe_now = _health_now()
            if not health_monitor.is_healthy(host.host_id, probe_now):
                return
            if current.in_flight >= current.effective_max_concurrent_requests(entry.id):
                continue

            trial_owned = False
            reserved_host: HostInfo | None = None
            try:
                if not health_monitor.claim_unhealthy_model_trial(
                    host.host_id, entry.id, probe_now
                ):
                    continue
                trial_owned = True

                live = next((h for h in registry.hosts() if h.host_id == host.host_id), None)
                if (
                    live is None
                    or live is not current
                    or _router_swap_blocks(live, entry.id)
                    or live.capabilities.swap_mode != "router"
                    or backends_by_id.get(host.host_id) is not backend
                    or lease_book.is_held(host.host_id, _lease_now())
                ):
                    continue
                try:
                    _reserve_model_slot(live, entry.id)
                except KeyError:
                    continue
                reserved_host = registry.get(host.host_id)
                if reserved_host is not current:
                    return

                probe_request = ChatCompletionRequest(
                    model=entry.id,
                    messages=[Message(role="user", content="hi")],
                    max_tokens=1,
                )
                probe_outcome: str | None = None
                try:
                    result = await asyncio.wait_for(
                        backend.complete(probe_request), timeout=probe_timeout
                    )
                except BackendError as exc:
                    probe_outcome = "loading" if _is_loading_response_error(exc) else "failure"
                except TimeoutError:
                    probe_outcome = "failure"
                except Exception:
                    probe_outcome = "failure"
                else:
                    probe_outcome = "success" if _is_healthy_probe_completion(result) else "failure"

                after = next((h for h in registry.hosts() if h.host_id == host.host_id), None)
                if (
                    after is None
                    or after is not reserved_host
                    or after.capabilities.swap_mode != "router"
                    or backends_by_id.get(host.host_id) is not backend
                    or lease_book.is_held(host.host_id, _lease_now())
                ):
                    health_monitor.release_model_trial(host.host_id, entry.id)
                    trial_owned = False
                    return

                if probe_outcome == "loading":
                    health_monitor.release_model_trial(host.host_id, entry.id)
                else:
                    health_monitor.record_model_probe(
                        host.host_id,
                        entry.id,
                        healthy=probe_outcome == "success",
                        at=_health_now(),
                    )
                trial_owned = False
            finally:
                if reserved_host is not None:
                    _release_model_slot(reserved_host, entry.id)
                if trial_owned:
                    health_monitor.release_model_trial(host.host_id, entry.id)

    async def _probe_one_host(host: HostInfo) -> dict[str, object]:
        backend = _backend_for(host.host_id, host.capabilities)
        health = await backend.check_health()
        now = _health_now()
        health_monitor.record_probe(host.host_id, health.healthy, now)
        if host.capabilities.swap_mode == "router":
            list_states = getattr(backend, "list_model_states", None)
            epoch = (
                object()
                if _router_autoload_models(host).intersection(host.in_flight_by_model)
                else host.router_inventory_epoch
            )
            states = await list_states() if list_states is not None else None
            if host.router_inventory_epoch is epoch:
                _sync_router_models(host, states)
            slot_models: list[str] = []
            if states is not None:
                slot_models = [entry.id for entry in states if entry.state == "loaded"]
                if not slot_models:
                    slot_models = [entry.id for entry in states if entry.state == "sleeping"]
            probe_models_fn = getattr(external_load_probe, "probe_models", None)
            if probe_models_fn is not None:
                external_loads[host.host_id] = await probe_models_fn(
                    host.host_id, host.capabilities.base_url, slot_models, now
                )
            else:
                external_loads[host.host_id] = ExternalLoadStatus(
                    available=False, status=None, queued=None, checked_at=now
                )
            if (
                health.healthy
                and health_monitor.is_healthy(host.host_id, now)
                and states is not None
            ):
                await _probe_unhealthy_router_models(host, backend, states, epoch)
        else:
            router_models.pop(host.host_id, None)
            router_models_available.discard(host.host_id)
            external_loads[host.host_id] = await external_load_probe.probe(
                host.host_id, host.capabilities.base_url, now
            )
        return {"id": host.host_id, "healthy": health.healthy, "detail": health.detail}

    async def _probe_all_hosts() -> list[dict[str, object]]:
        """Probe every registered host once, recording results into health_monitor and
        external_load_probe. Shared by /health/ready (on-demand) and the background poll
        loop below (continuous) so health state never depends on which of the two — or
        whether either — happens to run (see docs/adr/0006-background-health-poller.md).

        Hosts are probed concurrently, not sequentially: each backend's check_health() is
        already individually bounded (see health_timeout in llamaserver.py/lmstudio.py), but
        one dead-on-arrival host still shouldn't delay every other host's probe behind it —
        with N unreachable hosts, a sequential loop pays N times the per-host timeout instead
        of paying it once.
        """
        _prune_backend_cache()
        reports = list(await asyncio.gather(*(_probe_one_host(host) for host in registry.hosts())))
        alert_now = datetime.now(UTC)
        alert_evaluator.evaluate(
            metrics_registry.snapshot(alert_now, registry, scheduling_queue), alert_now
        )
        return reports

    async def _health_poll_loop(interval: float) -> None:
        while True:
            try:
                await _probe_all_hosts()
            except Exception:
                # One bad tick (a host timing out, an unexpected error) must not kill the
                # loop — that would silently reintroduce the exact bug this poller fixes.
                health_logger.exception("background health poll tick failed; retrying")
            await asyncio.sleep(interval)

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task: asyncio.Task[None] | None = None
        if health_poll_interval is not None:
            task = asyncio.create_task(_health_poll_loop(health_poll_interval))
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(lifespan=_lifespan)
    app.state.registry = registry
    app.state.router = router
    app.state.health_monitor = health_monitor
    app.state.scheduling_queue = scheduling_queue
    app.state.auth_enabled = auth_enabled
    app.state.dispatch_wait_timeout = dispatch_wait_timeout
    app.state.external_load_probe = external_load_probe

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()

        response = await call_next(request)

        latency_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        access_logger.info(
            "request_id=%s method=%s path=%s status=%d latency_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        metrics_registry.record_request(
            request.url.path, response.status_code, latency_ms, datetime.now(UTC)
        )
        return response

    @app.middleware("http")
    async def enforce_auth(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not auth_enabled:
            return await call_next(request)
        assert key_store is not None  # enforced by the create_app entry check above

        path = request.url.path
        if path in AUTH_EXEMPT_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("authorization", "")
        token = auth_header.removeprefix("Bearer ") if auth_header.startswith("Bearer ") else None
        identity = key_store.authenticate(token, datetime.now(UTC)) if token else None

        if identity is None:
            reason = "missing_token" if token is None else "invalid_token"
            audit_logger.info(
                "client_id=%s method=%s path=%s outcome=%s reason=%s",
                "unknown",
                request.method,
                path,
                "blocked",
                reason,
            )
            return _error_response(
                401, "missing or invalid API key", "invalid_request_error", reason
            )

        if not key_store.is_authorized(identity, path):
            audit_logger.info(
                "client_id=%s method=%s path=%s outcome=%s reason=%s",
                identity.client_id,
                request.method,
                path,
                "blocked",
                "path_not_allowed",
            )
            return _error_response(
                403,
                "client is not authorized for this path",
                "invalid_request_error",
                "path_not_allowed",
            )

        audit_logger.info(
            "client_id=%s method=%s path=%s outcome=%s reason=%s",
            identity.client_id,
            request.method,
            path,
            "allowed",
            "ok",
        )
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(400, str(exc.errors()), "invalid_request_error", "invalid_request")

    @app.exception_handler(BackendTimeoutError)
    async def on_backend_timeout(request: Request, exc: BackendTimeoutError) -> JSONResponse:
        return _error_response(504, str(exc), "backend_error", "backend_timeout")

    @app.exception_handler(BackendError)
    async def on_backend_error(request: Request, exc: BackendError) -> JSONResponse:
        return _error_response(503, str(exc), "backend_error", "backend_unavailable")

    @app.exception_handler(NoAvailableBackendError)
    async def on_no_available_backend(
        request: Request, exc: NoAvailableBackendError
    ) -> JSONResponse:
        return _error_response(503, str(exc), "backend_error", "no_available_backend")

    @app.exception_handler(HostNotRegisteredError)
    async def on_host_not_registered(request: Request, exc: HostNotRegisteredError) -> JSONResponse:
        return _error_response(404, str(exc), "invalid_request_error", "host_not_registered")

    @app.exception_handler(ModelNotAvailableError)
    async def on_model_not_available(request: Request, exc: ModelNotAvailableError) -> JSONResponse:
        return _error_response(400, str(exc), "invalid_request_error", "model_not_available")

    @app.exception_handler(ModelCapacityExceededError)
    async def on_model_capacity_exceeded(
        request: Request, exc: ModelCapacityExceededError
    ) -> JSONResponse:
        return _error_response(503, str(exc), "backend_error", "model_capacity_exceeded")

    @app.exception_handler(ModelLoadingError)
    async def on_model_loading(request: Request, exc: ModelLoadingError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": str(exc.retry_after_s)},
            content={
                "error": {
                    "message": str(exc),
                    "type": "backend_error",
                    "code": "model_loading",
                }
            },
        )

    @app.exception_handler(LeaseRefusedError)
    async def on_lease_refused(request: Request, exc: LeaseRefusedError) -> JSONResponse:
        return _error_response(409, str(exc), "invalid_request_error", "lease_refused")

    @app.exception_handler(LeaseInvalidError)
    async def on_lease_invalid(request: Request, exc: LeaseInvalidError) -> JSONResponse:
        return _error_response(400, str(exc), "invalid_request_error", "lease_invalid")

    @app.exception_handler(LeaseNotHeldError)
    async def on_lease_not_held(request: Request, exc: LeaseNotHeldError) -> JSONResponse:
        return _error_response(403, str(exc), "invalid_request_error", "lease_not_held")

    @app.exception_handler(LeaseEndedError)
    async def on_lease_ended(request: Request, exc: LeaseEndedError) -> JSONResponse:
        return _error_response(409, str(exc), "invalid_request_error", "lease_ended")

    @app.exception_handler(LeaseNotFoundError)
    async def on_lease_not_found(request: Request, exc: LeaseNotFoundError) -> JSONResponse:
        return _error_response(404, str(exc), "invalid_request_error", "lease_not_found")

    @app.post("/v1/nodes/register")
    async def register_node(payload: NodeRegistrationRequest) -> dict[str, str]:
        registry.register(
            payload.host_id,
            HostCapabilities(
                backend_type=payload.backend_type,
                context_window=payload.context_window,
                base_url=payload.base_url,
                allowed_models=payload.allowed_models,
                memory_budget_gb=payload.memory_budget_gb,
                model_sizes_gb=payload.model_sizes_gb,
                model_aliases=payload.model_aliases,
                position=payload.position,
                model_limits=_to_model_limits(payload.model_limits),
                swap_mode=payload.swap_mode,
            ),
            HostCapacity(max_concurrent_requests=payload.max_concurrent_requests),
            at=datetime.now(UTC),
        )
        if payload.swap_mode != "router":
            router_models.pop(payload.host_id, None)
            router_models_available.discard(payload.host_id)
        return {"status": "registered"}

    @app.patch("/v1/nodes/{host_id:path}")
    async def update_node(host_id: str, payload: NodeUpdateRequest) -> dict[str, str]:
        existing = registry.get(host_id)
        fields = payload.model_dump(exclude_unset=True)
        capabilities = replace(
            existing.capabilities,
            **{k: v for k, v in fields.items() if k in _NODE_CAPABILITY_FIELDS},
        )
        capacity = replace(
            existing.capacity,
            **{k: v for k, v in fields.items() if k in _NODE_CAPACITY_FIELDS},
        )
        registry.register(host_id, capabilities, capacity, at=datetime.now(UTC))
        if capabilities.swap_mode != "router":
            router_models.pop(host_id, None)
            router_models_available.discard(host_id)
        return {"status": "updated"}

    @app.post("/v1/nodes/{host_id:path}/heartbeat")
    async def heartbeat_node(host_id: str) -> dict[str, str]:
        registry.heartbeat(host_id, at=datetime.now(UTC))
        return {"status": "ok"}

    @app.delete("/v1/nodes/{host_id:path}")
    async def deregister_node(host_id: str) -> dict[str, str]:
        registry.deregister(host_id)
        _prune_backend_cache()
        return {"status": "deregistered"}

    def _lease_body(lease: NodeLease, now: datetime, *, include_token: bool) -> dict[str, object]:
        remaining = min(lease.expires_at, lease.hard_expires_at) - now
        return lease.public_dict(
            include_token=include_token,
            expiring_soon=remaining <= lease_book.settings.expiring_soon,
        )

    @app.post("/v1/node-leases", status_code=201)
    async def create_node_lease(payload: NodeLeaseCreateRequest) -> dict[str, object]:
        hosts = await _reservable_hosts(payload.model)
        now = _lease_now()
        ceiling = None if payload.ceiling_s is None else timedelta(seconds=payload.ceiling_s)
        lease = lease_book.reserve(
            holder=payload.holder,
            hosts=hosts,
            host_id=payload.host_id,
            model=payload.model,
            ceiling=ceiling,
            now=now,
        )
        return _lease_body(lease, now, include_token=True)

    @app.post("/v1/node-leases/heartbeat")
    async def heartbeat_node_lease(http_request: Request) -> dict[str, object]:
        now = _lease_now()
        lease = lease_book.heartbeat(http_request.headers.get(LEASE_HEADER, ""), now)
        return _lease_body(lease, now, include_token=False)

    @app.delete("/v1/node-leases")
    async def release_node_lease(http_request: Request) -> dict[str, str]:
        lease_book.release(http_request.headers.get(LEASE_HEADER, ""), _lease_now())
        return {"status": "released"}

    @app.post("/v1/node-leases/force-release")
    async def force_release_node_lease(payload: NodeLeaseForceReleaseRequest) -> dict[str, str]:
        lease_book.force_release(payload.host_id, _lease_now())
        return {"status": "force_released"}

    def _e4_leased_host(token: str) -> HostInfo:
        try:
            lease = lease_book.require(token, _lease_now())
        except LeaseEndedError:
            raise LeaseEndedError("lease has ended") from None
        return registry.get(lease.host_id)

    def _e4_target(
        http_request: Request,
    ) -> tuple[HostInfo, LlamaCPPServerBackend, Callable[[], None]]:
        tokens = set(http_request.headers.getlist(LEASE_HEADER))
        if len(tokens) > 1:
            raise LeaseNotHeldError("conflicting lease headers")
        token = next(iter(tokens), "")
        host = _e4_leased_host(token)
        if (
            host.capabilities.backend_type != "llamaserver"
            or host.capabilities.swap_mode != "router"
        ):
            raise BackendError("E4 requires a leased llama-server router")
        backend = _backend_for(host.host_id, host.capabilities)
        if not isinstance(backend, LlamaCPPServerBackend):
            raise BackendError("leased backend does not support E4")

        def check_lease() -> None:
            if _e4_leased_host(token) is not host:
                raise BackendError("leased node registration changed during the request")

        return host, backend, check_lease

    @app.get("/v1/e4/runtime")
    async def e4_runtime(http_request: Request, response: Response) -> dict[str, object]:
        host, backend, check_lease = _e4_target(http_request)
        allowed = host.capabilities.allowed_models
        aliases = E4_ALIASES if allowed is None else E4_ALIASES.intersection(allowed)
        attestation = await backend.attest_router(set(aliases), check_lease)
        response.headers["Cache-Control"] = "no-store"
        return runtime_body(
            host, attestation, e4_gateway_build, lease_book.settings, _router_autoload_models(host)
        )

    @app.post("/v1/e4/input-tokens", response_model=None)
    async def e4_input_tokens(
        http_request: Request, response: Response
    ) -> dict[str, object] | JSONResponse:
        host, backend, check_lease = _e4_target(http_request)
        try:
            payload = ChatCompletionRequest.model_validate_json(await http_request.body())
        except ValidationError:
            return _error_response(
                400, "invalid chat completion payload", "invalid_request_error", "invalid_request"
            )
        check_lease()
        allowed = host.capabilities.allowed_models
        if payload.model not in E4_ALIASES or (
            allowed is not None and payload.model not in allowed
        ):
            raise ModelNotAvailableError("requested model is not enabled for E4 on the leased node")
        try:
            count = await backend.count_input_tokens(payload, check_lease)
        except ModelNotResidentError as exc:
            return _error_response(409, str(exc), "invalid_request_error", "model_not_resident")
        response.headers["Cache-Control"] = "no-store"
        return {"host_id": host.host_id, "model": payload.model, "input_tokens": count}

    @app.get("/v1/nodes")
    async def list_nodes() -> dict[str, list[dict[str, object]]]:
        at = _health_now()
        lease_at = _lease_now()
        # sorted() is stable, so unpositioned nodes keep registration order after positioned ones.
        hosts = sorted(
            registry.hosts(),
            key=lambda h: (h.capabilities.position is None, h.capabilities.position or 0),
        )
        unprobed = ExternalLoadStatus(available=False, status=None, queued=None, checked_at=at)
        return {
            "nodes": [
                {
                    "host_id": host.host_id,
                    "backend_type": host.capabilities.backend_type,
                    "context_window": host.capabilities.context_window,
                    "effective_context_window": host.effective_context_window(),
                    "base_url": host.capabilities.base_url,
                    "allowed_models": host.capabilities.allowed_models,
                    "memory_budget_gb": host.capabilities.memory_budget_gb,
                    "model_sizes_gb": host.capabilities.model_sizes_gb,
                    "model_aliases": host.capabilities.model_aliases,
                    "model_limits": _serialize_model_limits(host.capabilities.model_limits),
                    "swap_mode": host.capabilities.swap_mode,
                    "models": _serialize_node_models(host, at),
                    "position": host.capabilities.position,
                    "max_concurrent_requests": host.capacity.max_concurrent_requests,
                    "effective_max_concurrent_requests": host.effective_max_concurrent_requests(),
                    "in_flight": host.in_flight,
                    "in_flight_by_model": dict(host.in_flight_by_model),
                    "model_throughput": _serialize_model_throughput(host, at),
                    "last_seen": host.last_seen.isoformat(),
                    "status": _node_status(host.host_id, at),
                    "health": _node_health(host.host_id),
                    "external_load": {
                        "available": load.available,
                        "status": load.status,
                        "queued": load.queued,
                        "total_slots": load.total_slots,
                        "busy_slots": load.busy_slots,
                    },
                    "throughput": {
                        "window_s": completion_log.window.total_seconds(),
                        "tasks_per_hour": completion_log.tasks_per_hour(host.host_id, at),
                        "tasks_per_hour_per_slot": completion_log.tasks_per_hour_per_slot(
                            host.host_id, at, load.total_slots
                        ),
                    },
                    "lease": lease_book.view(host.host_id, lease_at),
                }
                for host in hosts
                for load in [external_loads.get(host.host_id, unprobed)]
            ]
        }

    @app.get("/v1/capacity")
    async def get_capacity(model: str | None = None) -> dict[str, int]:
        at = _health_now()
        if model is None:
            total = sum(
                host.capacity.max_concurrent_requests
                for host in registry.hosts()
                if _node_status(host.host_id, at) == "online"
            )
            return {"total_max_concurrent_requests": total}

        lease_at = _lease_now()
        online_unleased = [
            host
            for host in registry.hosts()
            if _node_status(host.host_id, at) == "online"
            and not lease_book.is_held(host.host_id, lease_at)
            and _is_host_model_healthy(host, model, at)
        ]
        capable, _budget_blocked = await _model_capable_hosts(
            model, hosts=online_unleased, require_known=True
        )
        at = _health_now()
        lease_at = _lease_now()
        current_hosts = registry.hosts()
        total = sum(
            host.effective_max_concurrent_requests(model)
            for host in capable
            if any(host is current for current in current_hosts)
            and _node_status(host.host_id, at) == "online"
            and not lease_book.is_held(host.host_id, lease_at)
            and _is_host_model_healthy(host, model, at)
        )
        return {"total_max_concurrent_requests": total}

    @app.get("/v1/alerts")
    async def list_alerts() -> dict[str, list[dict[str, object]]]:
        return {
            "alerts": [
                {
                    "rule_name": event.rule_name,
                    "severity": event.severity,
                    "state": event.state,
                    "value": event.value,
                    "threshold_value": event.threshold_value,
                    "runbook_url": event.runbook_url,
                    "at": event.at.isoformat(),
                }
                for event in alert_evaluator.current_state()
            ]
        }

    @app.get("/v1/activity", response_model=None)
    async def list_activity(
        limit: int = 50,
        model: str | None = None,
        client: str | None = None,
        max_age_s: int | None = None,
    ) -> JSONResponse | dict[str, object]:
        if limit < 1:
            return _error_response(
                400, "limit must be >= 1", "invalid_request_error", "invalid_request"
            )
        if limit > activity_log.max_entries:
            limit = activity_log.max_entries
        if max_age_s is not None and not 1 <= max_age_s <= MAX_ACTIVITY_AGE_S:
            return _error_response(
                400,
                f"max_age_s must be between 1 and {MAX_ACTIVITY_AGE_S}",
                "invalid_request_error",
                "invalid_request",
            )
        max_age = None if max_age_s is None else timedelta(seconds=max_age_s)
        at = _health_now()
        records = activity_log.recent(
            limit=limit,
            model=model,
            client=client,
            max_age=max_age,
            at=at,
        )
        return {
            "activity": [entry.to_dict() for entry in records],
            "limit": limit,
            "buffer_max": activity_log.max_entries,
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        body = metrics_registry.render_prometheus(datetime.now(UTC), registry, scheduling_queue)
        return Response(content=body, media_type="text/plain; version=0.0.4")

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        reports = await _probe_all_hosts()
        all_healthy = all(report["healthy"] for report in reports)
        return JSONResponse(
            status_code=200 if all_healthy else 503,
            content={
                "status": "ok" if all_healthy else "unavailable",
                "backends": reports,
            },
        )

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest,
        response: Response,
        http_request: Request,
    ) -> StreamingResponse | dict[str, object]:
        started = time.perf_counter()
        client_label = client_label_from_headers(
            x_client=http_request.headers.get("X-Client"),
            user_agent=http_request.headers.get("user-agent"),
        )

        activity_recorded = False

        def _record_activity(status: ActivityStatus, *, node: str | None) -> None:
            nonlocal activity_recorded
            if activity_recorded:
                return
            activity_recorded = True
            activity_log.record(
                at=datetime.now(UTC),
                model=request.model,
                node=node,
                duration_ms=(time.perf_counter() - started) * 1000,
                status=status,
                client=client_label,
            )

        activity_node_holder: dict[str, str | None] = {"node": None}
        try:
            return await _chat_completions_inner(
                request,
                response,
                http_request,
                activity_node_holder,
                lambda status: _record_activity(status, node=activity_node_holder["node"]),
            )
        except ModelLoadingError:
            _record_activity("loading", node=activity_node_holder["node"])
            raise
        except BaseException:
            _record_activity("failed", node=activity_node_holder["node"])
            raise

    async def _chat_completions_inner(
        request: ChatCompletionRequest,
        response: Response,
        http_request: Request,
        activity_node_holder: dict[str, str | None],
        record_activity: Callable[[ActivityStatus], None],
    ) -> StreamingResponse | dict[str, object]:
        def _set_activity_node(node_id: str) -> None:
            activity_node_holder["node"] = node_id

        now = _health_now()
        lease_now = _lease_now()
        token = http_request.headers.get(LEASE_HEADER)
        pinned = lease_book.require(token, lease_now) if token else None
        probed_hosts = {host.host_id: host for host in registry.hosts()}
        observations: dict[str, object] = {}
        model_hosts, budget_blocked = await _model_capable_hosts(
            request.model, observations=observations
        )
        lease_now = _lease_now()
        pinned = lease_book.require(token, lease_now) if token else None
        known_model_hosts = {host.host_id: host for host in model_hosts}
        if pinned is not None:
            # A leased request stays on that one node. Model matching is unchanged,
            # and a miss does not fall through to any other host.
            model_hosts = [host for host in model_hosts if host.host_id == pinned.host_id]
            if not model_hosts:
                pinned_hosts = [h for h in registry.hosts() if h.host_id == pinned.host_id]
                if _any_loading_router_host(pinned_hosts, request.model, now):
                    raise ModelLoadingError(
                        f"model {request.model!r} is currently loading; retry shortly"
                    )
                raise ModelNotAvailableError(
                    f"leased node {pinned.host_id!r} does not serve model {request.model!r}"
                )
        else:
            open_hosts = []
            leased_any = False
            for host in model_hosts:
                if lease_book.is_held(host.host_id, lease_now):
                    leased_any = True
                    continue
                open_hosts.append(host)
            if not open_hosts:
                if leased_any:
                    raise NoAvailableBackendError(
                        "every host that serves this model is reserved for a test"
                    )
                unleased_hosts = [
                    h for h in registry.hosts() if not lease_book.is_held(h.host_id, lease_now)
                ]
                if _any_loading_router_host(unleased_hosts, request.model, now):
                    raise ModelLoadingError(
                        f"model {request.model!r} is currently loading; retry shortly"
                    )
                if budget_blocked:
                    raise ModelCapacityExceededError(
                        f"model {request.model!r} would exceed a host's memory budget right now"
                    )
                raise ModelNotAvailableError(f"no registered host serves model {request.model!r}")
            model_hosts = open_hosts

        failover_in_play = any(
            not health_monitor.is_healthy(host.host_id, now)
            or not _is_host_model_healthy(host, request.model, now)
            for host in model_hosts
        )

        def catalog_is_current(host: HostInfo) -> bool:
            autoload_models = _router_autoload_models(host)
            return (
                not autoload_models or observations.get(host.host_id) is host.router_inventory_epoch
            )

        def lease_eligible_hosts() -> list[HostInfo]:
            at = _lease_now()
            live = lease_book.require(token, at) if token else None
            return [
                host
                for host in registry.hosts()
                if (
                    host.host_id == live.host_id
                    if live
                    else not lease_book.is_held(host.host_id, at)
                )
            ]

        def current_matching_hosts() -> list[HostInfo]:
            return [
                host
                for host in lease_eligible_hosts()
                if (
                    request.model in host.capabilities.allowed_models
                    if host.capabilities.allowed_models is not None
                    else known_model_hosts.get(host.host_id) is host and catalog_is_current(host)
                )
            ]

        def current_candidates() -> list[RoutingCandidate]:
            return _eligible_candidates(
                current_matching_hosts(), _health_now(), model=request.model
            )

        def queued_host_ids() -> set[str]:
            try:
                return {candidate.backend.backend_id for candidate in current_candidates()}
            except (LeaseEndedError, LeaseNotHeldError):
                return set()

        candidates = current_candidates()
        if not candidates:
            check_now = _health_now()
            matching_now = current_matching_hosts()
            healthy_matching = [
                host
                for host in matching_now
                if health_monitor.is_healthy(host.host_id, check_now)
                and _host_model_may_admit(host, request.model, check_now)
            ]
            if healthy_matching and all(
                _is_router_model_loading(host, request.model) for host in healthy_matching
            ):
                raise ModelLoadingError(
                    f"model {request.model!r} is currently loading; retry shortly"
                )
            request_id = uuid.uuid4().hex
            queue_session_id = request.session_id or request_id
            deadline = time.monotonic() + dispatch_wait_timeout
            scheduling_queue.enqueue(
                request_id,
                session_id=queue_session_id,
                priority=0,
                at=now,
                eligible_host_ids=queued_host_ids,
                model=request.model,
            )
            discovery_tasks: dict[
                str, tuple[HostInfo, asyncio.Task[tuple[list[HostInfo], bool]]]
            ] = {}
            decision = None
            reserved_host = None
            try:
                while (remaining := deadline - time.monotonic()) > 0:
                    await asyncio.sleep(min(dispatch_poll_interval, remaining))
                    for host_id, (probed_host, task) in list(discovery_tasks.items()):
                        if task.done():
                            refreshed_hosts, _ = task.result()
                            if not refreshed_hosts and _router_autoload_models(probed_host):
                                probed_hosts.pop(host_id, None)
                            else:
                                probed_hosts[host_id] = probed_host
                            known_model_hosts.pop(host_id, None)
                            known_model_hosts.update(
                                {host.host_id: host for host in refreshed_hosts}
                            )
                            del discovery_tasks[host_id]
                    for host in registry.hosts():
                        if (
                            host.capabilities.allowed_models is None
                            and (
                                probed_hosts.get(host.host_id) is not host
                                or not catalog_is_current(host)
                                or _other_autoload_model_is_loading(host, request.model)
                            )
                            and host.host_id not in discovery_tasks
                            and not _router_has_conflicting_work(host, request.model)
                        ):
                            known_model_hosts.pop(host.host_id, None)
                            discovery_tasks[host.host_id] = (
                                host,
                                asyncio.create_task(
                                    _model_capable_hosts(
                                        request.model, hosts=[host], observations=observations
                                    )
                                ),
                            )
                    candidates = current_candidates()
                    if (
                        time.monotonic() <= deadline
                        and candidates
                        and scheduling_queue.dispatch(
                            registry,
                            datetime.now(UTC),
                            available_host_ids={c.backend.backend_id for c in candidates},
                            request_id=request_id,
                            model=request.model,
                        )
                        == request_id
                    ):
                        break
                else:
                    timeout_now = _health_now()
                    if _any_loading_router_host(lease_eligible_hosts(), request.model, timeout_now):
                        raise ModelLoadingError(
                            f"model {request.model!r} is currently loading; retry shortly"
                        )
                    if failover_in_play:
                        metrics_registry.record_failover_outcome(False, timeout_now)
                    raise NoAvailableBackendError(
                        "no host became available before the dispatch timeout"
                    )
                decision = router.select_backend(request, candidates, session_id=request.session_id)
                reserved_host = registry.get(decision.backend_id)
                _reserve_model_slot(reserved_host, request.model)
                observations[decision.backend_id] = reserved_host.router_inventory_epoch
                reserved_backend = backends_by_id[decision.backend_id]
            finally:
                for _, task in discovery_tasks.values():
                    task.cancel()
                scheduling_queue.cancel(request_id, session_id=queue_session_id, priority=0)
                try:
                    await asyncio.gather(
                        *(task for _, task in discovery_tasks.values()), return_exceptions=True
                    )
                except BaseException:
                    if decision is not None and reserved_host is not None:
                        _release_model_slot(reserved_host, request.model)
                    raise
            assert reserved_host is not None
            try:
                current = next(
                    (h for h in registry.hosts() if h.host_id == decision.backend_id), None
                )
                at = _lease_now()
                live = lease_book.require(token, at) if token else None
                revalidate_now = _health_now()
                if (
                    current is not reserved_host
                    or backends_by_id.get(decision.backend_id) is not reserved_backend
                    or not health_monitor.is_healthy(decision.backend_id, revalidate_now)
                    or not _host_model_may_admit(current, request.model, revalidate_now)
                    or _is_router_model_loading(current, request.model)
                    or not catalog_is_current(current)
                    or _router_swap_blocks(current, request.model)
                    or (live is not None and live.host_id != decision.backend_id)
                    or (live is None and lease_book.is_held(decision.backend_id, at))
                ):
                    raise NoAvailableBackendError("reserved host changed before dispatch")
            except BaseException:
                _release_model_slot(reserved_host, request.model)
                raise
        else:
            decision = router.select_backend(request, candidates, session_id=request.session_id)
            reserved_host = registry.get(decision.backend_id)
            _reserve_model_slot(reserved_host, request.model)

        backend = backends_by_id[decision.backend_id]
        _set_activity_node(decision.backend_id)
        is_router_host = reserved_host.capabilities.swap_mode == "router"
        if is_router_host and not health_monitor.claim_model_trial(
            decision.backend_id, request.model, _health_now()
        ):
            _release_model_slot(reserved_host, request.model)
            raise NoAvailableBackendError("no healthy backend available for model trial")

        if request.stream:

            def _release_stream_slot() -> None:
                _release_model_slot(reserved_host, request.model)
                record_activity("failed")

            chunks = SlotStream(
                _stream_chunks(
                    backend,
                    request,
                    metrics_registry,
                    completion_log,
                    health_monitor,
                    decision.backend_id,
                    router_mode=is_router_host,
                    health_clock=health_clock,
                    on_activity_finish=record_activity,
                ),
                _release_stream_slot,
            )
            if is_router_host:
                try:
                    await chunks.prefetch()
                except BackendError as exc:
                    await chunks.aclose()
                    if _is_loading_response_error(exc):
                        health_monitor.release_model_trial(decision.backend_id, request.model)
                        raise ModelLoadingError(
                            f"model {request.model!r} is currently loading; retry shortly"
                        ) from exc
                    if isinstance(exc, BackendConnectionError):
                        if health_monitor.has_model_trial(decision.backend_id, request.model):
                            health_monitor.record_model_probe(
                                decision.backend_id,
                                request.model,
                                healthy=False,
                                at=_health_now(),
                            )
                        else:
                            health_monitor.release_model_trial(decision.backend_id, request.model)
                    if failover_in_play:
                        metrics_registry.record_failover_outcome(False, datetime.now(UTC))
                    raise
                except BaseException:
                    await chunks.aclose()
                    health_monitor.release_model_trial(decision.backend_id, request.model)
                    raise
            if failover_in_play:
                metrics_registry.record_failover_outcome(True, datetime.now(UTC))
            return SlotStreamingResponse(
                chunks,
                media_type="text/event-stream",
                headers={"X-Backend-Id": decision.backend_id},
            )

        backend_call_start = time.perf_counter()
        try:
            try:
                result = await backend.complete(request)
            except BackendError as exc:
                if is_router_host and _is_loading_response_error(exc):
                    health_monitor.release_model_trial(decision.backend_id, request.model)
                    raise ModelLoadingError(
                        f"model {request.model!r} is currently loading; retry shortly"
                    ) from exc
                if failover_in_play:
                    metrics_registry.record_failover_outcome(False, datetime.now(UTC))
                if is_router_host and (
                    not isinstance(exc, BackendConnectionError)
                    or health_monitor.has_model_trial(decision.backend_id, request.model)
                ):
                    health_monitor.record_model_probe(
                        decision.backend_id, request.model, healthy=False, at=_health_now()
                    )
                else:
                    if is_router_host:
                        health_monitor.release_model_trial(decision.backend_id, request.model)
                    health_monitor.record_probe(
                        decision.backend_id, healthy=False, at=_health_now()
                    )
                raise
            finally:
                _release_model_slot(reserved_host, request.model)
            backend_call_latency_ms = (time.perf_counter() - backend_call_start) * 1000

            if failover_in_play:
                metrics_registry.record_failover_outcome(True, datetime.now(UTC))
            metrics_registry.record_token_usage(
                decision.backend_id,
                result.prompt_tokens,
                result.completion_tokens,
                datetime.now(UTC),
            )
            is_healthy_completion = _completion_is_healthy(
                bool(result.content and result.content.strip()),
                bool(result.tool_calls),
                result.finish_reason,
            )
            if is_healthy_completion:
                metrics_registry.record_host_completion(
                    decision.backend_id,
                    backend_call_latency_ms,
                    result.prompt_tokens,
                    result.completion_tokens,
                    datetime.now(UTC),
                    model=request.model,
                )
                completion_log.record(decision.backend_id, datetime.now(UTC), model=request.model)
            if is_router_host:
                health_monitor.record_model_probe(
                    decision.backend_id,
                    request.model,
                    healthy=is_healthy_completion,
                    at=_health_now(),
                )
            else:
                health_monitor.record_probe(
                    decision.backend_id, healthy=is_healthy_completion, at=_health_now()
                )

            response.headers["X-Backend-Id"] = decision.backend_id
            record_activity("completed" if is_healthy_completion else "failed")
            message: dict[str, object] = {"role": "assistant", "content": result.content}
            if result.tool_calls:
                message["tool_calls"] = result.tool_calls
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": result.model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.prompt_tokens + result.completion_tokens,
                },
            }
        finally:
            if is_router_host and health_monitor.has_model_trial(
                decision.backend_id, request.model
            ):
                health_monitor.release_model_trial(decision.backend_id, request.model)

    class _LeasePathMiddleware:
        """Outermost on purpose: auth and routing see the path with the token removed."""

        def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
            self._app = app

        async def __call__(
            self,
            scope: dict[str, object],
            receive: Receive,
            send: Callable[[object], Awaitable[None]],
        ) -> None:
            if scope.get("type") == "http":
                rewrite_lease_path(scope)
                path = scope.get("path")
                if isinstance(path, str) and path.startswith("/lease/"):
                    await Response(status_code=404)(scope, receive, send)
                    return
            await self._app(scope, receive, send)

    app.add_middleware(RequestLifetimeMiddleware)
    app.add_middleware(_LeasePathMiddleware)
    return app


def _completion_is_healthy(
    saw_content: bool, saw_tool_calls: bool, finish_reason: str | None
) -> bool:
    return (saw_content and finish_reason == "stop") or (
        saw_tool_calls and finish_reason == "tool_calls"
    )


def _is_healthy_probe_completion(result: BackendResponse) -> bool:
    saw_content = bool(result.content and result.content.strip())
    if result.finish_reason == "stop":
        return saw_content
    if result.finish_reason == "length":
        return saw_content or result.completion_tokens > 0
    return False


def _is_loading_response_error(exc: BackendError) -> bool:
    return (
        isinstance(exc, BackendResponseError)
        and exc.status_code == 503
        and "loading" in exc.body.lower()
    )


async def _stream_chunks(
    backend: ChatBackend,
    request: ChatCompletionRequest,
    metrics_registry: MetricsRegistry,
    completion_log: CompletionLog,
    health_monitor: HealthMonitor,
    backend_id: str,
    *,
    router_mode: bool = False,
    health_clock: Callable[[], datetime] | None = None,
    on_activity_finish: Callable[[ActivityStatus], None] | None = None,
) -> AsyncGenerator[str, None]:
    def _health_now() -> datetime:
        if health_clock is None:
            return datetime.now(UTC)
        return health_clock()

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    usage: dict[str, int] | None = None
    saw_content = False
    saw_tool_calls = False
    last_finish_reason: str | None = None

    def _finish_activity(status: ActivityStatus) -> None:
        if on_activity_finish is not None:
            on_activity_finish(status)

    stream_start = time.perf_counter()
    try:
        try:
            async with closing_chunks(backend.stream(request)) as chunks:
                async for chunk in chunks:
                    if chunk.usage is not None:
                        usage = chunk.usage
                    if chunk.content and chunk.content.strip():
                        saw_content = True
                    if chunk.tool_calls:
                        saw_tool_calls = True
                    if chunk.finish_reason is not None:
                        last_finish_reason = chunk.finish_reason
                    if not (chunk.content or chunk.tool_calls) and chunk.finish_reason is None:
                        # Usage-only chunks update metrics without producing a client delta.
                        continue

                    delta: dict[str, object] = {"role": "assistant", "content": chunk.content}
                    if chunk.tool_calls:
                        delta["tool_calls"] = chunk.tool_calls
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": chunk.finish_reason,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
        except BackendError as exc:
            if router_mode:
                if _is_loading_response_error(exc):
                    health_monitor.release_model_trial(backend_id, request.model)
                elif isinstance(exc, BackendConnectionError):
                    if health_monitor.has_model_trial(backend_id, request.model):
                        health_monitor.record_model_probe(
                            backend_id, request.model, healthy=False, at=_health_now()
                        )
                    else:
                        health_monitor.release_model_trial(backend_id, request.model)
                        health_monitor.record_probe(backend_id, healthy=False, at=_health_now())
                else:
                    health_monitor.record_model_probe(
                        backend_id, request.model, healthy=False, at=_health_now()
                    )
            _finish_activity(
                "loading" if router_mode and _is_loading_response_error(exc) else "failed"
            )
            raise

        stream_latency_ms = (time.perf_counter() - stream_start) * 1000
        is_healthy_completion = _completion_is_healthy(
            saw_content, saw_tool_calls, last_finish_reason
        )
        if usage is not None:
            metrics_registry.record_token_usage(
                backend_id, usage["prompt_tokens"], usage["completion_tokens"], datetime.now(UTC)
            )
            if is_healthy_completion:
                metrics_registry.record_host_completion(
                    backend_id,
                    stream_latency_ms,
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                    datetime.now(UTC),
                    model=request.model,
                )
        if is_healthy_completion:
            completion_log.record(backend_id, datetime.now(UTC), model=request.model)
        if router_mode:
            health_monitor.record_model_probe(
                backend_id, request.model, healthy=is_healthy_completion, at=_health_now()
            )
        else:
            health_monitor.record_probe(backend_id, healthy=is_healthy_completion, at=_health_now())

        _finish_activity("completed" if is_healthy_completion else "failed")
        yield "data: [DONE]\n\n"
    finally:
        if router_mode and health_monitor.has_model_trial(backend_id, request.model):
            health_monitor.release_model_trial(backend_id, request.model)
