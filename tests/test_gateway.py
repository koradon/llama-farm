import json
from datetime import UTC, datetime

import httpx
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
from llm_home_lab.backends.llamaserver import LlamaCPPServerBackend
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


def _app_for(backend, *, swap_mode="none", context_window=8192):
    registry = HostRegistry(new_registry_db_path())
    registry.register(
        backend.backend_id,
        HostCapabilities(
            backend_type="fake",
            context_window=context_window,
            base_url="unused",
            swap_mode=swap_mode,
        ),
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


PRIOR_TOOL_CALL = {
    "id": "call_earlier",
    "type": "function",
    "function": {"name": "lookup", "arguments": '{ "query": "previous" }'},
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("swap_mode", ["none", "router"])
def test_llamaserver_tool_call_round_trip(stream, swap_mode):
    definitions = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a value",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": ["string", "null"], "default": None}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Look up a value"},
        {"role": "assistant", "content": None, "tool_calls": [PRIOR_TOOL_CALL]},
        {"role": "tool", "content": "private tool result", "tool_call_id": "call_earlier"},
        {
            "role": "assistant",
            "tool_calls": [PRIOR_TOOL_CALL | {"id": "call_second"}],
        },
        {
            "role": "tool",
            "content": [{"type": "text", "text": ""}],
            "tool_call_id": "call_second",
            "name": "lookup",
        },
    ]
    tool_choice = {"type": "function", "function": {"name": "lookup"}}
    payload = {
        "model": "test-model",
        "messages": messages,
        "tools": definitions,
        "tool_choice": tool_choice,
        "parallel_tool_calls": not stream,
        "stream": stream,
    }
    first_call = {"index": 0, "id": "call_first", "type": "function"}
    second_call = {"index": 1, "id": "call_next", "type": "function"}
    deltas = [
        {"tool_calls": [first_call | {"function": {"name": "lookup", "arguments": "{"}}]},
        {
            "content": None,
            "tool_calls": [
                second_call | {"function": {"name": "look", "arguments": '{ "query": '}},
                {"index": 0, "function": {"arguments": '"query": null}'}},
            ],
        },
        {"tool_calls": [{"index": 1, "function": {"name": "up", "arguments": '"secret"}'}}]},
        {},
    ]
    reasons = [None, None, None, "tool_calls"]
    upstream = [
        {"choices": [{"delta": delta, "finish_reason": reason}]}
        for delta, reason in zip(deltas, reasons, strict=True)
    ] + [{"choices": [], "usage": {"prompt_tokens": 25, "completion_tokens": 10}}]
    captured = []

    def handler(http_request):
        if http_request.url.path == "/models":
            return httpx.Response(
                200, json={"data": [{"id": "test-model", "status": {"value": "loaded"}}]}
            )
        if http_request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        assert http_request.url.path == "/v1/chat/completions"
        captured.append(json.loads(http_request.content))
        sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in upstream)
        return httpx.Response(200, text=sse + "data: [DONE]\n\n")

    backend = LlamaCPPServerBackend(
        base_url="http://fake-backend",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
        swap_mode=swap_mode,
    )
    backend.backend_id = "fake-backend"
    client = TestClient(_app_for(backend, swap_mode=swap_mode), headers=AUTH_HEADERS)

    response = client.post("/v1/chat/completions", json=payload)
    activity = client.get("/v1/activity")
    metrics = client.get("/metrics").text
    nodes = client.get("/v1/nodes").json()["nodes"]

    assert response.status_code == 200
    assert captured == [
        payload
        | {
            "session_id": None,
            "task_type": None,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]
    if stream:
        *lines, done = response.text.strip().split("\n\n")
        choices = [json.loads(line.removeprefix("data: "))["choices"][0] for line in lines]
        assert [choice["delta"].get("tool_calls") for choice in choices] == [
            delta.get("tool_calls") for delta in deltas
        ]
        assert [choice["finish_reason"] for choice in choices] == reasons
        assert done == "data: [DONE]"
    else:
        body = response.json()
        assert body["choices"] == [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_first",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"query": null}'},
                        },
                        {
                            "id": "call_next",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{ "query": "secret"}'},
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
        assert body["usage"] == {
            "prompt_tokens": 25,
            "completion_tokens": 10,
            "total_tokens": 35,
        }
    assert activity.status_code == 200
    (record,) = activity.json()["activity"]
    assert record["status"] == "completed"
    assert record["model"] == "test-model"
    assert record["node"] == "fake-backend"
    assert "private tool result" not in activity.text
    assert "previous" not in activity.text
    assert "secret" not in activity.text
    assert 'llm_home_lab_host_completions_total{host_id="fake-backend"} 1' in metrics
    assert nodes[0]["in_flight"] == 0


@pytest.mark.parametrize(
    "message",
    [
        {"role": "tool", "content": "value"},
        {"role": "tool", "content": "value", "tool_call_id": " "},
        {"role": "tool", "content": None, "tool_call_id": "call_earlier"},
        {"role": "tool", "content": [{"type": "text"}], "tool_call_id": "call_earlier"},
        {"role": "user", "content": "value", "tool_call_id": "call_earlier"},
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "assistant", "content": "value", "tool_call_id": "call_earlier"},
        {"role": "assistant", "tool_calls": [PRIOR_TOOL_CALL | {"function": {"name": "lookup"}}]},
        {"role": "user", "content": "value", "tool_calls": [PRIOR_TOOL_CALL]},
        {
            "role": "user",
            "content": [{"type": "text", "text": "value"}],
            "tool_calls": [PRIOR_TOOL_CALL],
        },
        {
            "role": "system",
            "content": [{"type": "text", "text": "rules"}],
            "tool_call_id": "call_earlier",
        },
        {"role": "user", "content": []},
        {"role": "system", "content": []},
        {"role": "assistant", "content": []},
        {"role": "unknown", "content": [{"type": "text", "text": "value"}]},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}],
        },
        {
            "role": "system",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        },
        {
            "role": "assistant",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        },
        {
            "role": "assistant",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
            "tool_calls": [PRIOR_TOOL_CALL],
        },
        {
            "role": "tool",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
            "tool_call_id": "call_earlier",
        },
    ],
)
def test_malformed_tool_messages_are_rejected(message):
    backend = CapturingBackend()
    client = TestClient(_app_for(backend), headers=AUTH_HEADERS)

    response = client.post(
        "/v1/chat/completions", json={"model": "test-model", "messages": [message]}
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert backend.requests == []


def test_text_parts_are_forwarded_for_chat_and_tool_roles():
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Be concise."}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "First block"},
                {"type": "text", "text": "Second block"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Plain reply"}]},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Calling lookup"}],
            "tool_calls": [PRIOR_TOOL_CALL],
        },
        {
            "role": "tool",
            "content": [{"type": "text", "text": "lookup result"}],
            "tool_call_id": "call_earlier",
        },
    ]
    captured = []

    def handler(http_request):
        if http_request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        assert http_request.url.path == "/v1/chat/completions"
        captured.append(json.loads(http_request.content))
        sse = (
            'data: {"choices": [{"delta": {"content": "Done"}, "finish_reason": "stop"}]}\n\n'
            'data: {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse)

    backend = LlamaCPPServerBackend(
        base_url="http://fake-backend",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    )
    backend.backend_id = "fake-backend"
    client = TestClient(_app_for(backend), headers=AUTH_HEADERS)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": messages,
            "tools": None,
            "tool_choice": None,
            "parallel_tool_calls": None,
        },
    )

    assert response.status_code == 200
    assert captured == [
        {
            "model": "test-model",
            "messages": messages,
            "session_id": None,
            "task_type": None,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]


def test_tool_schemas_and_history_count_toward_context_window():
    client = TestClient(_app_for(FakeBackend(), context_window=64), headers=AUTH_HEADERS)
    baseline = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}
    schema = {"type": "function", "function": {"name": "lookup", "description": "word " * 100}}
    call = PRIOR_TOOL_CALL | {"function": {"name": "lookup", "arguments": "word " * 100}}

    plain = client.post("/v1/chat/completions", json=baseline)
    large_schema = client.post("/v1/chat/completions", json=baseline | {"tools": [schema]})
    large_history = client.post(
        "/v1/chat/completions",
        json=baseline | {"messages": [{"role": "assistant", "tool_calls": [call]}]},
    )
    large_text_parts = client.post(
        "/v1/chat/completions",
        json=baseline
        | {"messages": [{"role": "user", "content": [{"type": "text", "text": "word " * 100}]}]},
    )

    assert plain.status_code == 200
    for rejected in (large_schema, large_history, large_text_parts):
        assert rejected.status_code == 503
        assert "context window" in rejected.json()["error"]["message"]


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
