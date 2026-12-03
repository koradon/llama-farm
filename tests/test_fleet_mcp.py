import json
import threading
from datetime import UTC, datetime

import httpx
import mcp.types as types
import pytest
from fastapi.testclient import TestClient
from registry_test_helpers import inert_external_load_probe, new_registry_db_path

from llm_home_lab.api.app import create_app
from llm_home_lab.backends.base import BackendHealth, BackendResponse
from llm_home_lab.health.monitor import HealthMonitor
from llm_home_lab.mcp.gateway_client import GatewayClient, compact_fleet_status, fleet_status_json
from llm_home_lab.mcp.server import _call_tool, _list_tools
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


def _build_test_app():
    registry = HostRegistry(new_registry_db_path())
    registry.register(
        "mini-1",
        HostCapabilities(
            backend_type="fake",
            context_window=8192,
            base_url="unused",
            allowed_models=["gemma"],
        ),
        HostCapacity(max_concurrent_requests=4),
        at=datetime.now(UTC),
    )

    class FakeBackend:
        backend_id = "mini-1"

        async def check_health(self) -> BackendHealth:
            return BackendHealth(healthy=True, detail="ok")

        async def complete(self, request):
            return BackendResponse(
                model=request.model,
                content="ok",
                finish_reason="stop",
                prompt_tokens=1,
                completion_tokens=1,
            )

    backend = FakeBackend()
    return create_app(
        registry=registry,
        router=_FLAT_ROUTER,
        health_monitor=HealthMonitor(),
        scheduling_queue=SchedulingQueue(),
        backend_factories={"fake": lambda caps, b=backend: b},
        metrics_registry=MetricsRegistry(),
        alert_evaluator=AlertEvaluator([]),
        key_store=ApiKeyStore(
            [
                ClientConfig(
                    client_id="mcp-test",
                    allowed_path_prefixes=["/"],
                    keys=[ApiKey(key="test-key", expires_at=None)],
                )
            ]
        ),
        external_load_probe=inert_external_load_probe(),
        health_poll_interval=0.01,
    )


@pytest.fixture
def gateway_client():
    app = _build_test_app()
    test_client = TestClient(app, headers=AUTH_HEADERS)
    test_client.get("/health/ready")

    def _handler(request: httpx.Request) -> httpx.Response:
        response = test_client.request(
            request.method,
            request.url.path,
            params=dict(request.url.params),
            headers=dict(request.headers),
            content=request.content,
        )
        try:
            body = response.json()
            return httpx.Response(response.status_code, json=body, headers=response.headers)
        except ValueError:
            return httpx.Response(
                response.status_code,
                content=response.content,
                headers=response.headers,
            )

    http = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://test")
    with GatewayClient(client=http) as client:
        yield client


@pytest.mark.asyncio
async def test_list_tools_exposes_fleet_view_tools():
    result = await _list_tools(None, None)

    names = {tool.name for tool in result.tools}

    assert names == {"fleet_status", "recent_activity", "capacity"}


@pytest.mark.asyncio
async def test_capacity_tool_wraps_gateway(gateway_client, monkeypatch):
    class _FixedClient:
        def __enter__(self):
            return gateway_client

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("llm_home_lab.mcp.server.GatewayClient", _FixedClient)

    result = await _call_tool(
        None,
        types.CallToolRequestParams(name="capacity", arguments={"model": "gemma"}),
    )

    body = json.loads(result.content[0].text)

    assert body["total_max_concurrent_requests"] == 4


@pytest.mark.asyncio
async def test_recent_activity_tool_wraps_gateway(gateway_client, monkeypatch):
    class _FixedClient:
        def __enter__(self):
            return gateway_client

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("llm_home_lab.mcp.server.GatewayClient", _FixedClient)

    gateway_client._client.post(
        "/v1/chat/completions",
        json={"model": "gemma", "messages": [{"role": "user", "content": "hi"}]},
        headers={**AUTH_HEADERS, "X-Client": "mcp-test"},
    )

    result = await _call_tool(
        None,
        types.CallToolRequestParams(
            name="recent_activity",
            arguments={"limit": 5, "client": "mcp-test"},
        ),
    )

    payload = json.loads(result.content[0].text)

    assert len(payload["activity"]) == 1
    assert payload["activity"][0]["client"] == "mcp-test"


def test_compact_fleet_status_summarizes_nodes():
    summary = compact_fleet_status(
        {
            "nodes": [
                {
                    "host_id": "mini-1",
                    "status": "online",
                    "allowed_models": ["gemma"],
                    "in_flight": 1,
                    "in_flight_by_model": {"gemma": 1},
                    "health": {"recent_failures": 2},
                    "lease": {"holder": "bench"},
                    "effective_max_concurrent_requests": 4,
                }
            ],
            "alerts": [{"rule_name": "load", "state": "firing"}],
            "capacity_by_model": {"gemma": 4},
        }
    )

    assert summary["nodes"][0]["lease_holder"] == "bench"
    assert summary["alerts_firing"] == 1
    assert summary["capacity_by_model"]["gemma"] == 4


def test_compact_fleet_status_lists_only_servable_router_models_as_loaded():
    summary = compact_fleet_status(
        {
            "nodes": [
                {
                    "host_id": "mini-1",
                    "status": "online",
                    "models": [
                        {"id": "gemma", "state": "loaded"},
                        {"id": "qwen", "state": "sleeping"},
                        {"id": "swapping", "state": "loading"},
                        {"id": "broken", "state": "failed"},
                        {"id": "stale", "state": "unknown"},
                        {"id": "idle", "state": "unloaded"},
                    ],
                }
            ],
            "alerts": [],
        }
    )

    assert summary["nodes"][0]["loaded_models"] == ["gemma", "qwen"]
    assert summary["nodes"][0]["model_states"] == {
        "gemma": "loaded",
        "qwen": "sleeping",
        "swapping": "loading",
        "broken": "failed",
        "stale": "unknown",
        "idle": "unloaded",
    }


def test_compact_fleet_status_does_not_guess_loaded_model_for_unprobed_router_host():
    summary = compact_fleet_status(
        {
            "nodes": [
                {
                    "host_id": "mini-1",
                    "status": "online",
                    "swap_mode": "router",
                    "allowed_models": ["gemma"],
                    "models": None,
                }
            ],
            "alerts": [],
        }
    )

    assert summary["nodes"][0]["loaded_models"] == []
    assert summary["nodes"][0]["model_states"] == {}


def test_fleet_status_fetches_per_model_capacity_concurrently():
    models = ["a", "b", "c"]
    barrier = threading.Barrier(len(models), timeout=5)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/nodes":
            return httpx.Response(
                200, json={"nodes": [{"host_id": "mini-1", "allowed_models": models}]}
            )
        if request.url.path == "/v1/alerts":
            return httpx.Response(200, json={"alerts": []})
        barrier.wait()
        return httpx.Response(
            200, json={"total_max_concurrent_requests": ord(request.url.params["model"])}
        )

    http = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://test")
    with GatewayClient(client=http) as client:
        summary = json.loads(fleet_status_json(client))

    assert summary["capacity_by_model"] == {"a": 97, "b": 98, "c": 99}
