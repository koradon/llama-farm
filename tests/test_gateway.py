import json
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from registry_test_helpers import inert_external_load_probe, new_registry_db_path

from llm_home_lab.api.app import create_app
from llm_home_lab.backends.base import (
    BackendChunk,
    BackendConnectionError,
    BackendResponse,
    BackendResponseError,
    BackendTimeoutError,
)
from llm_home_lab.health.monitor import HealthMonitor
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


def _app_for(backend):
    registry = HostRegistry(new_registry_db_path())
    registry.register(
        backend.backend_id,
        HostCapabilities(backend_type="fake", context_window=8192, base_url="unused"),
        HostCapacity(max_concurrent_requests=1000),
        at=datetime.now(UTC),
    )
    policy = RoutingPolicy(rules=[PolicyRule(name="flat", score_fn=lambda c, ctx: 0.0)])
    return create_app(
        registry=registry,
        router=RoutingEngine(policy),
        health_monitor=HealthMonitor(),
        scheduling_queue=SchedulingQueue(),
        backend_factories={"fake": lambda caps, b=backend: b},
        metrics_registry=MetricsRegistry(),
        alert_evaluator=AlertEvaluator([]),
        key_store=_permissive_key_store(),
        external_load_probe=inert_external_load_probe(),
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
        yield BackendChunk(content="Hel", finish_reason=None)
        yield BackendChunk(content="lo!", finish_reason=None)
        yield BackendChunk(content="", finish_reason="stop")


def test_valid_non_streaming_request_returns_openai_shaped_response():
    client = TestClient(_app_for(FakeBackend()), headers=AUTH_HEADERS)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": False,
    }

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "test-model"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello!"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }
    assert "id" in body
    assert "created" in body
    assert response.headers["x-backend-id"] == "fake-backend"


def test_missing_messages_field_is_rejected_with_error_envelope():
    client = TestClient(_app_for(FakeBackend()), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "stream": False}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert "message" in body["error"]
    assert "code" in body["error"]


def test_empty_messages_array_is_rejected():
    client = TestClient(_app_for(FakeBackend()), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "messages": [], "stream": False}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unrecognized_top_level_field_is_tolerated():
    client = TestClient(_app_for(FakeBackend()), headers=AUTH_HEADERS)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stop": ["END"],
    }

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200


def test_backend_timeout_is_surfaced_as_gateway_error():
    class TimingOutBackend:
        backend_id = "timing-out-backend"

        async def complete(self, request):
            raise BackendTimeoutError("backend did not respond in time")

    client = TestClient(_app_for(TimingOutBackend()), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 504
    body = response.json()
    assert body["error"]["type"] == "backend_error"
    assert "message" in body["error"]


def test_backend_connection_failure_is_surfaced_as_service_unavailable():
    class UnreachableBackend:
        backend_id = "unreachable-backend"

        async def complete(self, request):
            raise BackendConnectionError("All connection attempts failed")

    client = TestClient(_app_for(UnreachableBackend()), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["type"] == "backend_error"
    assert "message" in body["error"]


def test_backend_response_error_is_surfaced_as_service_unavailable():
    class FailingBackend:
        backend_id = "failing-backend"

        async def complete(self, request):
            raise BackendResponseError(500, "internal error from backend")

    client = TestClient(_app_for(FailingBackend()), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["type"] == "backend_error"
    assert "message" in body["error"]


def test_malformed_json_body_is_rejected():
    client = TestClient(_app_for(FakeBackend()), headers=AUTH_HEADERS)

    response = client.post(
        "/v1/chat/completions",
        content="{not valid json",
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_streaming_request_returns_sse_chunks_ending_in_done():
    client = TestClient(_app_for(FakeBackend()), headers=AUTH_HEADERS)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
    }

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-backend-id"] == "fake-backend"
    lines = [line for line in response.text.split("\n\n") if line]
    assert lines[-1] == "data: [DONE]"
    first_chunk = json.loads(lines[0].removeprefix("data: "))
    assert first_chunk["object"] == "chat.completion.chunk"
    assert first_chunk["choices"][0]["delta"] == {"role": "assistant", "content": "Hel"}
    last_data_chunk = json.loads(lines[-2].removeprefix("data: "))
    assert last_data_chunk["choices"][0]["finish_reason"] == "stop"


def test_non_router_streaming_commits_headers_before_upstream_error():
    class FailingStreamBackend:
        backend_id = "failing-stream"

        async def complete(self, request):
            return BackendResponse(
                model=request.model,
                content="unused",
                finish_reason="stop",
                prompt_tokens=1,
                completion_tokens=1,
            )

        async def stream(self, request):
            raise BackendResponseError(503, "loading")
            yield  # pragma: no cover — async generator shape

    client = TestClient(
        _app_for(FailingStreamBackend()),
        headers=AUTH_HEADERS,
        raise_server_exceptions=False,
    )
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-backend-id"] == "failing-stream"


class CapturingBackend(FakeBackend):
    def __init__(self):
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        return await super().complete(request)

    async def stream(self, request):
        self.requests.append(request)
        async for chunk in super().stream(request):
            yield chunk


FACTS_SERVICE_GENERATION_PARAMS = {
    "temperature": 1.0,
    "max_tokens": 20000,
    "chat_template_kwargs": {"enable_thinking": False},
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "facts", "schema": {"type": "object"}},
    },
    "reasoning_effort": "off",
}


@pytest.mark.parametrize("stream", [False, True])
def test_generation_parameters_reach_the_backend_request(stream):
    backend = CapturingBackend()
    client = TestClient(_app_for(backend), headers=AUTH_HEADERS)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": stream,
        "thinking_budget_tokens": 2048,
        "top_p": 0.95,
        "top_k": 64,
    } | FACTS_SERVICE_GENERATION_PARAMS

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    (request,) = backend.requests
    assert request.temperature == 1.0
    assert request.max_tokens == 20000
    assert request.chat_template_kwargs == {"enable_thinking": False}
    assert request.response_format == FACTS_SERVICE_GENERATION_PARAMS["response_format"]
    assert request.reasoning_effort == "off"
    assert (request.thinking_budget_tokens, request.top_p, request.top_k) == (2048, 0.95, 64)


def test_generation_parameters_default_to_unset():
    backend = CapturingBackend()
    client = TestClient(_app_for(backend), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    (request,) = backend.requests
    assert request.unset_generation_fields() == {
        "temperature",
        "thinking_budget_tokens",
        "top_p",
        "top_k",
        "max_tokens",
        "chat_template_kwargs",
        "response_format",
        "reasoning_effort",
    }


@pytest.mark.parametrize(
    "invalid",
    [
        {"max_tokens": 0},
        {"max_tokens": -5},
        {"max_tokens": "many"},
        {"max_tokens": 1.5},
        {"temperature": -0.1},
        {"temperature": 2.5},
        {"temperature": "hot"},
        {"thinking_budget_tokens": False},
        {"top_p": True},
        {"top_k": True},
        {"thinking_budget_tokens": -2},
        {"thinking_budget_tokens": 2**31},
        {"top_p": "NaN"},
        {"top_p": "Infinity"},
        {"top_p": -0.01},
        {"top_p": 1.01},
        {"top_k": -(2**31) - 1},
        {"top_k": 2**31},
        {"chat_template_kwargs": "enable_thinking"},
        {"chat_template_kwargs": ["enable_thinking"]},
        {"response_format": "json"},
        {"reasoning_effort": ""},
        {"reasoning_effort": 123},
    ],
)
def test_invalid_generation_parameters_are_rejected_before_dispatch(invalid):
    backend = CapturingBackend()
    client = TestClient(_app_for(backend), headers=AUTH_HEADERS)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]} | invalid

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert backend.requests == []
