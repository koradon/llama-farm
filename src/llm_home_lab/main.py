import logging
import os
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI

from llm_home_lab.api.app import create_app
from llm_home_lab.backends.base import ChatBackend
from llm_home_lab.backends.llamaserver import LlamaCPPServerBackend
from llm_home_lab.backends.lmstudio import LMStudioBackend
from llm_home_lab.health.monitor import HealthMonitor
from llm_home_lab.leases.settings import lease_settings_from_env
from llm_home_lab.observability.activity_log import DEFAULT_ACTIVITY_BUFFER_SIZE, ActivityLog
from llm_home_lab.observability.alerts import AlertEvaluator
from llm_home_lab.observability.completion_log import CompletionLog
from llm_home_lab.observability.metrics import MetricsRegistry
from llm_home_lab.registry.external_load import ExternalLoadProbe
from llm_home_lab.registry.llamaserver_load import LlamaCPPServerLoadProbe
from llm_home_lab.registry.models import HostCapabilities, HostCapacity
from llm_home_lab.registry.multi_backend_load_probe import MultiBackendLoadProbe
from llm_home_lab.registry.registry import HostRegistry
from llm_home_lab.routing.engine import RoutingEngine
from llm_home_lab.routing.models import PolicyRule, RoutingPolicy
from llm_home_lab.scheduling.queue import SchedulingQueue
from llm_home_lab.security.key_store import ApiKeyStore

DEFAULT_API_KEYS_FILE = "./config/api_keys.json"
DEFAULT_ALERT_RULES_FILE = "./config/alert_rules.json"
DEFAULT_HOST_REGISTRY_DB_PATH = "./data/host_registry.db"

logger = logging.getLogger(__name__)


def _auth_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_AUTH_ENABLED", "true").strip().lower() not in (
        "false",
        "0",
        "no",
    )


def _load_key_store() -> ApiKeyStore:
    path = os.environ.get("ORCHESTRATOR_API_KEYS_FILE", DEFAULT_API_KEYS_FILE)
    if not os.path.exists(path):
        # No clients configured yet: every non-exempt request is unauthorized until an
        # operator creates this file (see docs/security-baseline.md), rather than failing
        # to start.
        return ApiKeyStore([])
    return ApiKeyStore.from_file(path)


def _parse_gap_timeout(raw: str | None) -> float | None:
    """First-byte/byte-gap bound; explicit sentinels preserve unbounded reads (ADR-0014)."""
    if raw is None:
        return 1800.0
    if raw.strip().lower() in ("", "0", "none"):
        return None
    return float(raw)


def _load_alert_evaluator() -> AlertEvaluator:
    path = os.environ.get("ORCHESTRATOR_ALERT_RULES_FILE", DEFAULT_ALERT_RULES_FILE)
    if not os.path.exists(path):
        # No alert rules configured yet: /metrics still reports SLIs normally, nothing alerts
        # until an operator adds this file.
        return AlertEvaluator([])
    return AlertEvaluator.from_file(path)


BACKEND_FACTORIES: Mapping[str, Callable[[HostCapabilities], ChatBackend]] = {
    "lmstudio": lambda caps: LMStudioBackend(
        base_url=caps.base_url,
        timeout=_parse_gap_timeout(os.environ.get("LMSTUDIO_TIMEOUT")),
        max_retries=int(os.environ.get("LMSTUDIO_MAX_RETRIES", "2")),
        connect_timeout=float(os.environ.get("LMSTUDIO_CONNECT_TIMEOUT", "10")),
        pool_timeout=float(os.environ.get("LMSTUDIO_POOL_TIMEOUT", "10")),
        write_timeout=float(os.environ.get("LMSTUDIO_WRITE_TIMEOUT", "60")),
        health_timeout=float(os.environ.get("LMSTUDIO_HEALTH_TIMEOUT", "10")),
        model_aliases=caps.model_aliases,
    ),
    "llamaserver": lambda caps: LlamaCPPServerBackend(
        base_url=caps.base_url,
        timeout=_parse_gap_timeout(os.environ.get("LLAMASERVER_TIMEOUT")),
        max_retries=int(os.environ.get("LLAMASERVER_MAX_RETRIES", "2")),
        connect_timeout=float(os.environ.get("LLAMASERVER_CONNECT_TIMEOUT", "10")),
        pool_timeout=float(os.environ.get("LLAMASERVER_POOL_TIMEOUT", "10")),
        write_timeout=float(os.environ.get("LLAMASERVER_WRITE_TIMEOUT", "60")),
        health_timeout=float(os.environ.get("LLAMASERVER_HEALTH_TIMEOUT", "10")),
        swap_mode=caps.swap_mode,
    ),
}


def create_default_app() -> FastAPI:
    registry = HostRegistry(
        os.environ.get("ORCHESTRATOR_HOST_REGISTRY_DB_PATH", DEFAULT_HOST_REGISTRY_DB_PATH)
    )
    base_url = os.environ.get("LMSTUDIO_BASE_URL")
    if base_url is not None:
        position = next(
            (host.capabilities.position for host in registry.hosts() if host.host_id == base_url),
            None,
        )
        registry.register(
            base_url,
            HostCapabilities(
                backend_type="lmstudio",
                context_window=int(os.environ.get("LMSTUDIO_CONTEXT_WINDOW", "131072")),
                base_url=base_url,
                position=position,
            ),
            HostCapacity(
                max_concurrent_requests=int(os.environ.get("LMSTUDIO_MAX_CONCURRENT_REQUESTS", "1"))
            ),
            at=datetime.now(UTC),
        )
    policy = RoutingPolicy(
        rules=[PolicyRule(name="prefer-lower-latency", score_fn=lambda c, ctx: -c.latency_ms)]
    )
    router = RoutingEngine(policy)
    health_monitor = HealthMonitor()
    auth_enabled = _auth_enabled()
    if not auth_enabled:
        logger.warning(
            "ORCHESTRATOR_AUTH_ENABLED=false: authentication is disabled, every request is "
            "admitted unchecked. Do not use this in production."
        )
    return create_app(
        registry=registry,
        router=router,
        health_monitor=health_monitor,
        scheduling_queue=SchedulingQueue(),
        backend_factories=BACKEND_FACTORIES,
        metrics_registry=MetricsRegistry(),
        alert_evaluator=_load_alert_evaluator(),
        key_store=_load_key_store() if auth_enabled else None,
        auth_enabled=auth_enabled,
        dispatch_wait_timeout=float(os.environ.get("ORCHESTRATOR_DISPATCH_WAIT_TIMEOUT_S", "120")),
        external_load_probe=MultiBackendLoadProbe(
            registry=registry,
            probes_by_backend_type={
                "lmstudio": ExternalLoadProbe(
                    lms_binary=os.environ.get("ORCHESTRATOR_LMS_BINARY_PATH", "lms"),
                    cache_ttl=timedelta(
                        seconds=int(
                            os.environ.get("ORCHESTRATOR_EXTERNAL_LOAD_PROBE_INTERVAL_S", "2")
                        )
                    ),
                ),
                "llamaserver": LlamaCPPServerLoadProbe(
                    cache_ttl=timedelta(
                        seconds=int(
                            os.environ.get("ORCHESTRATOR_EXTERNAL_LOAD_PROBE_INTERVAL_S", "2")
                        )
                    ),
                ),
            },
        ),
        health_poll_interval=float(os.environ.get("ORCHESTRATOR_HEALTH_POLL_INTERVAL_S", "5")),
        completion_log=CompletionLog(
            window=timedelta(
                seconds=float(os.environ.get("ORCHESTRATOR_THROUGHPUT_WINDOW_S", "3600"))
            ),
        ),
        activity_log=ActivityLog(
            max_entries=int(
                os.environ.get(
                    "ORCHESTRATOR_ACTIVITY_BUFFER_SIZE",
                    str(DEFAULT_ACTIVITY_BUFFER_SIZE),
                )
            )
        ),
        lease_settings=lease_settings_from_env(),
    )


app = create_default_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("ORCHESTRATOR_HOST", "0.0.0.0"),
        port=int(os.environ.get("ORCHESTRATOR_PORT", "8080")),
    )


if __name__ == "__main__":
    run()
