"""Read-only HTTP client for the orchestrator gateway (used by the fleet-view MCP)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
MAX_CAPACITY_WORKERS = 8


def gateway_base_url(env: Mapping[str, str] | None = None) -> str:
    raw = (env or os.environ).get("ORCHESTRATOR_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
    if raw.endswith("/v1"):
        return raw[: -len("/v1")]
    return raw


def _auth_headers(env: Mapping[str, str] | None = None) -> dict[str, str]:
    key = (env or os.environ).get("ORCHESTRATOR_API_KEY", "").strip()
    if not key:
        return {}
    return {"Authorization": f"Bearer {key}"}


class GatewayClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        env: Mapping[str, str] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._env = env or os.environ
        origin = base_url or gateway_base_url(self._env)
        self._origin = origin.rstrip("/")
        self._client = client or httpx.Client(
            base_url=self._origin,
            headers=_auth_headers(self._env),
            timeout=httpx.Timeout(30.0, connect=5.0),
            trust_env=False,
        )
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> GatewayClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def get_json(self, path: str, *, params: dict[str, str] | None = None) -> dict[str, Any]:
        response = self._client.get(path, params=params)
        response.raise_for_status()
        return cast(dict[str, Any], response.json())

    def nodes(self) -> dict[str, Any]:
        return self.get_json("/v1/nodes")

    def alerts(self) -> dict[str, Any]:
        return self.get_json("/v1/alerts")

    def capacity(self, model: str | None = None) -> dict[str, Any]:
        params = {"model": model} if model else None
        return self.get_json("/v1/capacity", params=params)

    def activity(
        self,
        *,
        limit: int = 50,
        model: str | None = None,
        client: str | None = None,
        max_age_s: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {"limit": str(limit)}
        if model:
            params["model"] = model
        if client:
            params["client"] = client
        if max_age_s is not None:
            params["max_age_s"] = str(max_age_s)
        return self.get_json("/v1/activity", params=params)


def compact_fleet_status(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce ``GET /v1/nodes`` plus optional alerts/capacity maps to one supervisor snapshot."""
    nodes_in = payload.get("nodes", [])
    if not isinstance(nodes_in, list):
        nodes_in = []
    alerts_in = payload.get("alerts", [])
    if not isinstance(alerts_in, list):
        alerts_in = []
    capacity_by_model = payload.get("capacity_by_model", {})
    if not isinstance(capacity_by_model, dict):
        capacity_by_model = {}

    nodes: list[dict[str, Any]] = []
    for raw in nodes_in:
        if not isinstance(raw, dict):
            continue
        host_id = raw.get("host_id")
        lease = raw.get("lease")
        holder = None
        if isinstance(lease, dict):
            holder = lease.get("holder")
        health_raw = raw.get("health")
        health = health_raw if isinstance(health_raw, dict) else {}
        models = raw.get("models")
        loaded_models: list[str] = []
        model_states: dict[str, Any] = {}
        if isinstance(models, list):
            for entry in models:
                if not isinstance(entry, dict):
                    continue
                model_id = entry.get("id")
                if not isinstance(model_id, str):
                    continue
                model_states[model_id] = entry.get("state")
                if entry.get("state") in ("loaded", "sleeping"):
                    loaded_models.append(model_id)
        elif raw.get("swap_mode") != "router" and raw.get("allowed_models"):
            allowed = raw.get("allowed_models")
            if isinstance(allowed, list) and len(allowed) == 1:
                loaded_models = [str(allowed[0])]

        nodes.append(
            {
                "host_id": host_id,
                "status": raw.get("status"),
                "loaded_models": loaded_models,
                "model_states": model_states,
                "in_flight": raw.get("in_flight"),
                "in_flight_by_model": raw.get("in_flight_by_model"),
                "lease_holder": holder,
                "recent_failures": health.get("recent_failures", 0),
                "effective_max_concurrent_requests": raw.get("effective_max_concurrent_requests"),
            }
        )

    firing = [a for a in alerts_in if isinstance(a, dict) and a.get("state") == "firing"]
    return {
        "nodes": nodes,
        "alerts_firing": len(firing),
        "alerts": firing,
        "capacity_by_model": capacity_by_model,
    }


def fleet_status_json(client: GatewayClient) -> str:
    nodes_body = client.nodes()
    alerts_body = client.alerts()
    nodes = nodes_body.get("nodes", [])
    models: set[str] = set()
    if isinstance(nodes, list):
        for node in nodes:
            if not isinstance(node, dict):
                continue
            by_model = node.get("in_flight_by_model")
            if isinstance(by_model, dict):
                models.update(str(k) for k in by_model if by_model[k])
            allowed = node.get("allowed_models")
            if isinstance(allowed, list):
                models.update(str(m) for m in allowed)
            model_rows = node.get("models")
            if isinstance(model_rows, list):
                for row in model_rows:
                    if isinstance(row, dict) and row.get("id"):
                        models.add(str(row["id"]))

    ordered_models = sorted(models)
    if ordered_models:
        with ThreadPoolExecutor(max_workers=min(MAX_CAPACITY_WORKERS, len(ordered_models))) as pool:
            capacities = list(pool.map(client.capacity, ordered_models))
    else:
        capacities = []
    capacity_by_model = {
        model: capacity.get("total_max_concurrent_requests", 0)
        for model, capacity in zip(ordered_models, capacities, strict=True)
    }
    summary = compact_fleet_status(
        {
            "nodes": nodes,
            "alerts": alerts_body.get("alerts", []),
            "capacity_by_model": capacity_by_model,
        }
    )
    return json.dumps(summary, indent=2, sort_keys=True)
