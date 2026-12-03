from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from registry_test_helpers import inert_external_load_probe, new_registry_db_path

from llm_home_lab.api.app import create_app
from llm_home_lab.backends.base import (
    BackendChunk,
    BackendConnectionError,
    BackendResponse,
    BackendTimeoutError,
)
from llm_home_lab.health.monitor import HealthMonitor
from llm_home_lab.observability.activity_log import ActivityLog
from llm_home_lab.observability.alerts import AlertEvaluator
from llm_home_lab.observability.metrics import MetricsRegistry
from llm_home_lab.registry.models import HostCapabilities, HostCapacity
from llm_home_lab.registry.registry import HostRegistry
from llm_home_lab.routing.engine import RoutingEngine
from llm_home_lab.routing.models import PolicyRule, RoutingPolicy
from llm_home_lab.scheduling.queue import SchedulingQueue
from llm_home_lab.security.key_store import ApiKeyStore
from llm_home_lab.security.models import ApiKey, ClientConfig

AUTH_HEADERS = {"Authorization": "Bearer test-key"}
_FLAT_ROUTER = RoutingEngine(
    RoutingPolicy(rules=[PolicyRule(name="flat", score_fn=lambda c, ctx: 0.0)])
)


def _permissive_key_store() -> ApiKeyStore:
    return ApiKeyStore(
        [
            ClientConfig(
                client_id="test-client",
                allowed_path_prefixes=["/"],
                keys=[ApiKey(key="test-key", expires_at=None)],
            )
        ]
    )


class FakeBackend:
    backend_id = "fake-backend"

    async def complete(self, request):
        return BackendResponse(
            model=request.model,
            content="Hello!",
            finish_reason="stop",
            prompt_tokens=5,
            completion_tokens=2,
        )

    async def stream(self, request):
        yield BackendChunk(content="Hi", finish_reason=None)
        yield BackendChunk(content="", finish_reason="stop")


@pytest.fixture
def activity_app():
    activity_log = ActivityLog(max_entries=5)
    registry = HostRegistry(new_registry_db_path())
    registry.register(
        "fake-backend",
        HostCapabilities(backend_type="fake", context_window=8192, base_url="unused"),
        HostCapacity(max_concurrent_requests=10),
        at=datetime.now(UTC),
    )
    backend = FakeBackend()
    app = create_app(
        registry=registry,
        router=_FLAT_ROUTER,
        health_monitor=HealthMonitor(),
        scheduling_queue=SchedulingQueue(),
        backend_factories={"fake": lambda caps, b=backend: b},
        metrics_registry=MetricsRegistry(),
        alert_evaluator=AlertEvaluator([]),
        key_store=_permissive_key_store(),
        external_load_probe=inert_external_load_probe(),
        activity_log=activity_log,
    )
    return TestClient(app, headers=AUTH_HEADERS), activity_log


def test_chat_completion_records_client_label_and_lists_activity(activity_app):
    client, activity_log = activity_app
    payload = {
        "model": "gemma-4",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": False,
    }

    response = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={**AUTH_HEADERS, "X-Client": "llm-ask"},
    )

    assert response.status_code == 200
    activity = client.get("/v1/activity", params={"limit": 5}).json()

    assert len(activity["activity"]) == 1
    entry = activity["activity"][0]
    assert entry["client"] == "llm-ask"
    assert entry["model"] == "gemma-4"
    assert entry["node"] == "fake-backend"
    assert entry["status"] == "completed"
    assert activity_log.max_entries == 5


def test_activity_endpoint_filters_by_client(activity_app):
    client, _ = activity_app

    client.post(
        "/v1/chat/completions",
        json={
            "model": "m1",
            "messages": [{"role": "user", "content": "x"}],
        },
        headers={**AUTH_HEADERS, "X-Client": "lease-run"},
    )
    client.post(
        "/v1/chat/completions",
        json={
            "model": "m2",
            "messages": [{"role": "user", "content": "y"}],
        },
        headers={**AUTH_HEADERS, "X-Client": "llm-ask"},
    )

    filtered = client.get("/v1/activity", params={"client": "llm-ask", "limit": 10}).json()

    assert len(filtered["activity"]) == 1
    assert filtered["activity"][0]["client"] == "llm-ask"


def test_failed_completion_records_failed_status(activity_app):
    client, _ = activity_app

    class FailingBackend(FakeBackend):
        async def complete(self, request):
            raise BackendTimeoutError("timed out")

    registry = HostRegistry(new_registry_db_path())
    registry.register(
        "fail-backend",
        HostCapabilities(backend_type="fake", context_window=8192, base_url="unused"),
        HostCapacity(max_concurrent_requests=10),
        at=datetime.now(UTC),
    )
    failing = FailingBackend()
    failing.backend_id = "fail-backend"
    app = create_app(
        registry=registry,
        router=_FLAT_ROUTER,
        health_monitor=HealthMonitor(),
        scheduling_queue=SchedulingQueue(),
        backend_factories={"fake": lambda caps, b=failing: b},
        metrics_registry=MetricsRegistry(),
        alert_evaluator=AlertEvaluator([]),
        key_store=_permissive_key_store(),
        external_load_probe=inert_external_load_probe(),
        activity_log=ActivityLog(max_entries=10),
    )
    fail_client = TestClient(app, headers=AUTH_HEADERS)

    response = fail_client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma",
            "messages": [{"role": "user", "content": "z"}],
        },
        headers={**AUTH_HEADERS, "X-Client": "bench"},
    )

    assert response.status_code == 504
    activity = fail_client.get("/v1/activity").json()

    assert activity["activity"][0]["status"] == "failed"
    assert activity["activity"][0]["client"] == "bench"


def _client_for(backend) -> TestClient:
    registry = HostRegistry(new_registry_db_path())
    registry.register(
        backend.backend_id,
        HostCapabilities(backend_type="fake", context_window=8192, base_url="unused"),
        HostCapacity(max_concurrent_requests=10),
        at=datetime.now(UTC),
    )
    app = create_app(
        registry=registry,
        router=_FLAT_ROUTER,
        health_monitor=HealthMonitor(),
        scheduling_queue=SchedulingQueue(),
        backend_factories={"fake": lambda caps, b=backend: b},
        metrics_registry=MetricsRegistry(),
        alert_evaluator=AlertEvaluator([]),
        key_store=_permissive_key_store(),
        external_load_probe=inert_external_load_probe(),
        activity_log=ActivityLog(max_entries=10),
    )
    return TestClient(app, headers=AUTH_HEADERS)


def test_degenerate_non_stream_completion_records_failed():
    class EmptyBackend(FakeBackend):
        async def complete(self, request):
            return BackendResponse(
                model=request.model,
                content="",
                finish_reason="stop",
                prompt_tokens=5,
                completion_tokens=0,
            )

    client = _client_for(EmptyBackend())

    response = client.post(
        "/v1/chat/completions",
        json={"model": "gemma", "messages": [{"role": "user", "content": "z"}]},
    )

    assert response.status_code == 200
    activity = client.get("/v1/activity").json()["activity"]
    assert [entry["status"] for entry in activity] == ["failed"]


def test_stream_completion_records_one_completed_row(activity_app):
    client, _ = activity_app

    response = client.post(
        "/v1/chat/completions",
        json={"model": "gemma", "messages": [{"role": "user", "content": "z"}], "stream": True},
    )

    assert response.status_code == 200
    activity = client.get("/v1/activity").json()["activity"]
    assert [entry["status"] for entry in activity] == ["completed"]


def test_failing_stream_records_exactly_one_failed_row():
    class BrokenStreamBackend(FakeBackend):
        async def stream(self, request):
            raise BackendConnectionError("connection refused")
            yield BackendChunk(content="", finish_reason=None)

    client = _client_for(BrokenStreamBackend())

    with pytest.raises(Exception):  # noqa: B017, PT011
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "gemma", "messages": [{"role": "user", "content": "z"}], "stream": True},
        ) as response:
            list(response.iter_text())

    activity = client.get("/v1/activity").json()["activity"]
    assert [entry["status"] for entry in activity] == ["failed"]


@pytest.mark.parametrize("max_age_s", [0, 31_536_001, 10**16])
def test_activity_rejects_out_of_range_max_age(activity_app, max_age_s):
    client, _ = activity_app

    response = client.get("/v1/activity", params={"max_age_s": max_age_s})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_activity_accepts_largest_max_age(activity_app):
    client, _ = activity_app

    response = client.get("/v1/activity", params={"max_age_s": 31_536_000})

    assert response.status_code == 200
