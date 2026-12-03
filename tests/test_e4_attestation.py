import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from registry_test_helpers import inert_external_load_probe, new_registry_db_path

from llm_home_lab.api.app import create_app
from llm_home_lab.backends.llamaserver import LlamaCPPServerBackend
from llm_home_lab.health.monitor import HealthMonitor
from llm_home_lab.leases.book import NodeLeaseBook
from llm_home_lab.leases.models import LEASE_HEADER_NAME, LeaseSettings, ReservableHost
from llm_home_lab.leases.path import rewrite_lease_path
from llm_home_lab.observability.alerts import AlertEvaluator
from llm_home_lab.observability.metrics import MetricsRegistry
from llm_home_lab.registry.registry import HostRegistry
from llm_home_lab.routing.engine import RoutingEngine
from llm_home_lab.routing.models import RoutingPolicy
from llm_home_lab.scheduling.queue import SchedulingQueue

ROUTES = {
    "e4b": "gemma-4-e4b",
    "gemma26": "gemma-4-26B-A4B-it",
    "hy": "Hy-MT2-30B-A3B",
    "euro": "EuroLLM-22B-Instruct-2512",
}
E4B = ROUTES["e4b"]
RUNTIME = "/v1/e4/runtime"
COUNT = "/v1/e4/input-tokens"
PIN_FIELDS = {"weights", "tokenizer", "chat_template", "launch_config"}
PAYLOAD = {
    "model": E4B,
    "messages": [
        {"role": "system", "content": "Use the supplied text."},
        {"role": "user", "content": "A synthetic Czech or Slovak place."},
    ],
    "temperature": 0,
    "max_tokens": 64,
    "chat_template_kwargs": {"enable_thinking": False},
    "stream": False,
    "seed": 20261202,
}


class FakeRouter:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.loaded = E4B
        self.state = "loaded"
        self.props = {"role": "router", "build_info": "b1234-abcdef0", "max_instances": 1}
        self.now = datetime(2026, 12, 3, tzinfo=UTC)
        self.expire_on_render = False
        self.token_result: list[object] = [1, 23, 45, 99]
        self.refuse: str | None = None
        self.child_sleeping = False
        self.evict_on_tokenize = False
        self.model_pins: dict[str, object] = {
            "weights": "a" * 64,
            "launch_config": "/private/config",
        }
        self.child_props_extra: dict[str, object] = {"pins": {"chat_template": "b" * 64}}

    def send(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.url.host == "router-a.invalid"
        assert LEASE_HEADER_NAME not in request.headers
        route = (request.method, request.url.path)
        query = dict(request.url.params)
        if route == ("GET", "/models"):
            assert not query
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": alias,
                            "path": "/private/model.gguf",
                            "status": {"value": self.state if alias == self.loaded else "unloaded"},
                            "pins": self.model_pins,
                        }
                        for alias in ROUTES.values()
                    ]
                },
            )
        if route == ("GET", "/props") and not query:
            return httpx.Response(200, json=self.props | {"connect_code": "private-connect-code"})
        if route == ("GET", "/props"):
            assert query == {"model": self.loaded, "autoload": "false"}
            return httpx.Response(
                200,
                json={
                    "model_alias": self.loaded,
                    "is_sleeping": self.child_sleeping,
                    "chat_template": "private template bytes",
                }
                | self.child_props_extra,
            )
        assert query == {"autoload": "false"}
        body = json.loads(request.content)
        assert body["model"] == self.loaded
        if request.url.path == self.refuse:
            return httpx.Response(502, json={"error": "private upstream path /private/model.gguf"})
        if route == ("POST", "/apply-template"):
            assert body["messages"] == PAYLOAD["messages"]
            if self.loaded == E4B:
                assert body["chat_template_kwargs"] == {"enable_thinking": False}
            else:
                assert body["reasoning_effort"] == "no_think"
            assert "seed" not in body
            if self.expire_on_render:
                self.now += timedelta(minutes=3)
            return httpx.Response(200, json={"prompt": "<bos> synthetic rendered prompt"})
        assert route == ("POST", "/tokenize")
        if self.evict_on_tokenize:
            return httpx.Response(400, json={"error": {"message": "model is not loaded"}})
        assert body == {
            "model": self.loaded,
            "content": "<bos> synthetic rendered prompt",
            "add_special": True,
            "parse_special": True,
        }
        return httpx.Response(200, json={"tokens": self.token_result})


@pytest.fixture
def gateway():
    fake = FakeRouter()
    book = NodeLeaseBook(LeaseSettings(ttl=timedelta(seconds=30), max_ceiling=timedelta(hours=4)))
    client = TestClient(
        create_app(
            registry=HostRegistry(new_registry_db_path()),
            router=RoutingEngine(RoutingPolicy(rules=[])),
            health_monitor=HealthMonitor(),
            scheduling_queue=SchedulingQueue(),
            backend_factories={
                "llamaserver": lambda caps: LlamaCPPServerBackend(
                    caps.base_url,
                    timeout=None,
                    transport=httpx.MockTransport(fake.send),
                    swap_mode=caps.swap_mode,
                )
            },
            metrics_registry=MetricsRegistry(),
            alert_evaluator=AlertEvaluator([]),
            external_load_probe=inert_external_load_probe(),
            auth_enabled=False,
            lease_book=book,
            lease_clock=lambda: fake.now,
        )
    )
    for host_id in ("router-a", "router-b"):
        result = client.post(
            "/v1/nodes/register",
            json={
                "host_id": host_id,
                "backend_type": "llamaserver",
                "swap_mode": "router",
                "base_url": f"http://{host_id}.invalid",
                "context_window": 8192,
                "max_concurrent_requests": 4,
                "model_limits": {
                    E4B: {"context_window": 131072, "max_concurrent_requests": 8, "autoload": True},
                    ROUTES["hy"]: {"autoload": True},
                },
            },
        )
        assert result.status_code == 200
    lease = book.reserve(
        holder="fixture",
        host_id="router-a",
        hosts=[ReservableHost(host, "online", True, True) for host in ("router-a", "router-b")],
        model=None,
        ceiling=None,
        now=fake.now,
    )
    return client, fake, lease.token


@pytest.mark.parametrize(("method", "path"), [("GET", RUNTIME), ("POST", COUNT)])
@pytest.mark.parametrize(
    ("lease_state", "status"), [("missing", 403), ("wrong", 403), ("expired", 409)]
)
def test_e4_requires_a_valid_lease_before_contacting_the_node(
    gateway, method, path, lease_state, status
):
    client, fake, token = gateway
    if lease_state == "wrong":
        path = f"/lease/unknown{path}"
    elif lease_state == "expired":
        path = f"/lease/{token}{path}"
        fake.now += timedelta(seconds=31)

    result = client.request(method, path, json=PAYLOAD if method == "POST" else None)

    assert result.status_code == status
    assert fake.requests == []
    assert token not in result.text


def test_runtime_returns_lab_model_keys_and_only_observed_digests(gateway):
    client, fake, token = gateway

    result = client.get(f"/lease/{token}{RUNTIME}", headers={LEASE_HEADER_NAME: token})

    assert result.status_code == 200
    body = result.json()
    assert body == {
        "schema": "e4-gateway-runtime-v1",
        "host_id": "router-a",
        "backend_type": "llamaserver",
        "router_max_resident_models": 1,
        "forwards_seed": False,
        "gateway": body["gateway"],
        "llama_server": "b1234-abcdef0",
        "lease_settings": {"ttl_seconds": 30, "max_ceiling_seconds": 14400, "min_active_nodes": 1},
        "models": body["models"],
    }
    assert body["gateway"].startswith("sha256:") and len(body["gateway"]) == 71
    assert {key: entry["alias"] for key, entry in body["models"].items()} == ROUTES
    assert body["models"]["e4b"] == {
        "alias": E4B,
        "identity": E4B,
        "context": 131072,
        "slot_class": "8x131072",
        "slots": 8,
        "autoload": True,
        "pins": {
            "weights": "a" * 64,
            "chat_template": "b" * 64,
            "tokenizer": None,
            "launch_config": None,
        },
    }
    hy = body["models"]["hy"]
    assert hy["identity"] == "Hy-MT2-30B-A3B Q4_K_M"
    assert hy["pins"] == dict.fromkeys(PIN_FIELDS) | {"weights": "a" * 64}
    assert hy["context"] == 8192 and hy["slots"] == 4 and hy["autoload"] is True
    assert body["models"]["euro"]["autoload"] is False
    assert [request.url.path for request in fake.requests] == ["/props", "/models", "/props"]
    assert result.headers["cache-control"] == "no-store"
    assert all(
        value not in result.text
        for value in (token, "/private/", "private-connect-code", "private template")
    )


@pytest.mark.parametrize("model_key", ["e4b", "hy"])
def test_token_count_uses_the_held_nodes_rendered_template_and_tokenizer(gateway, model_key):
    client, fake, token = gateway
    fake.loaded = ROUTES[model_key]
    request = PAYLOAD | {"model": fake.loaded}
    if model_key == "hy":
        request.pop("chat_template_kwargs")
        request["reasoning_effort"] = "no_think"

    result = client.post(f"/lease/{token}{COUNT}", json=request)

    assert result.status_code == 200
    assert result.json() == {"host_id": "router-a", "model": fake.loaded, "input_tokens": 4}
    assert [sent.url.path for sent in fake.requests] == [
        "/models",
        "/props",
        "/apply-template",
        "/tokenize",
    ]


@pytest.mark.parametrize("state", ["unloaded", "loading", "sleeping", "failed"])
def test_nonresident_model_is_refused_even_when_autoload_is_enabled(gateway, state):
    client, fake, token = gateway
    fake.state = state

    result = client.post(COUNT, headers={LEASE_HEADER_NAME: token}, json=PAYLOAD)

    assert result.status_code == 409
    assert result.json()["error"]["code"] == "model_not_resident"
    assert [request.url.path for request in fake.requests] == ["/models"]


def test_lease_expiring_during_render_stops_before_tokenization(gateway):
    client, fake, token = gateway
    fake.expire_on_render = True

    result = client.post(f"/lease/{token}{COUNT}", json=PAYLOAD)

    assert result.status_code == 409
    assert result.json()["error"]["code"] == "lease_ended"
    assert [request.url.path for request in fake.requests] == [
        "/models",
        "/props",
        "/apply-template",
    ]


def test_sleeping_child_is_refused_when_router_inventory_still_says_loaded(gateway):
    client, fake, token = gateway
    fake.child_sleeping = True

    result = client.post(f"/lease/{token}{COUNT}", json=PAYLOAD)

    assert result.status_code == 409
    assert result.json()["error"]["code"] == "model_not_resident"
    assert [request.url.path for request in fake.requests] == ["/models", "/props"]


def test_model_eviction_between_render_and_tokenization_is_refused_without_retry(gateway):
    client, fake, token = gateway
    fake.evict_on_tokenize = True

    result = client.post(f"/lease/{token}{COUNT}", json=PAYLOAD)

    assert result.status_code == 409
    assert result.json()["error"]["code"] == "model_not_resident"
    assert [request.url.path for request in fake.requests] == [
        "/models",
        "/props",
        "/apply-template",
        "/tokenize",
    ]


def test_token_count_does_not_echo_payload_validation_or_upstream_errors(gateway):
    client, fake, token = gateway
    fake.refuse = "/tokenize"
    path = f"/lease/{token}{COUNT}"

    malformed = client.post(path, json=PAYLOAD | {"messages": token})
    upstream = client.post(path, json=PAYLOAD)

    assert malformed.status_code == 400
    assert token not in malformed.text
    assert upstream.status_code == 503
    assert "/private/" not in upstream.text


def test_conflicting_path_and_header_do_not_select_another_node(gateway):
    client, fake, token = gateway

    result = client.get(f"/lease/another-token{RUNTIME}", headers={LEASE_HEADER_NAME: token})

    assert result.status_code == 404
    assert fake.requests == []


def test_runtime_ignores_flat_sha256_pin_aliases(gateway):
    client, fake, token = gateway
    fake.child_props_extra = {"chat_template_sha256": "b" * 64}

    result = client.get(f"/lease/{token}{RUNTIME}")

    assert result.status_code == 200
    assert result.json()["models"]["e4b"]["pins"]["chat_template"] is None


@pytest.mark.parametrize(
    "model_pins",
    [
        {"weights": "a" * 64},
        {
            "weights": "a" * 64,
            "tokenizer": "c" * 64,
            "chat_template": "d" * 64,
            "launch_config": "e" * 64,
        },
    ],
)
def test_runtime_rejects_conflicting_pins_between_models_and_props(gateway, model_pins):
    client, fake, token = gateway
    fake.model_pins = model_pins
    fake.child_props_extra = {"pins": {"weights": "f" * 64}}

    result = client.get(f"/lease/{token}{RUNTIME}")

    assert result.status_code == 503
    assert result.json()["error"]["code"] == "backend_unavailable"


@pytest.mark.parametrize(("method", "path"), [("GET", RUNTIME), ("POST", COUNT)])
def test_duplicate_conflicting_lease_headers_are_rejected_on_e4_routes(gateway, method, path):
    client, fake, token = gateway
    headers = [(LEASE_HEADER_NAME, token), (LEASE_HEADER_NAME, "other-token")]
    kwargs = {"json": PAYLOAD} if method == "POST" else {}

    prefixed = client.request(method, f"/lease/{token}{path}", headers=headers, **kwargs)
    unprefixed = client.request(method, path, headers=headers, **kwargs)

    assert prefixed.status_code == 404
    assert unprefixed.status_code == 403
    assert unprefixed.json()["error"]["code"] == "lease_not_held"
    assert token not in unprefixed.text
    assert fake.requests == []


def test_rewrite_lease_path_ignores_truncated_header_tuple():
    scope: dict[str, object] = {
        "method": "GET",
        "path": f"/lease/tok-a{RUNTIME}",
        "headers": [(b"x-llm-node-lease",)],
    }

    rewrite_lease_path(scope)

    assert scope["path"] == RUNTIME
    assert (b"x-llm-node-lease", b"tok-a") in scope["headers"]
