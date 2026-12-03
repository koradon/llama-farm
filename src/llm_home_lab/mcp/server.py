"""Stdio MCP server exposing read-only llm-home-lab fleet visibility tools."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from llm_home_lab.mcp.gateway_client import GatewayClient, fleet_status_json
from llm_home_lab.observability.activity_log import MAX_ACTIVITY_AGE_S

logger = logging.getLogger(__name__)


async def _list_tools(
    _ctx: object, _params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name="fleet_status",
                description=(
                    "Compact fleet snapshot: per-node online/offline, loaded models, "
                    "per-model state, in_flight_by_model, lease holder, recent failures, "
                    "per-model capacity, "
                    "and firing /v1/alerts."
                ),
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            types.Tool(
                name="recent_activity",
                description=(
                    "Recent completed, failed, or loading chat completions from GET /v1/activity."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
                        "model": {"type": "string"},
                        "client": {"type": "string"},
                        "max_age_s": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_ACTIVITY_AGE_S,
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            types.Tool(
                name="capacity",
                description="Wrap GET /v1/capacity for one model or total unscoped capacity.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "model": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            ),
        ]
    )


def _tool_text(payload: Any) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload, indent=2, sort_keys=True))]
    )


async def _call_tool(_ctx: object, params: types.CallToolRequestParams) -> types.CallToolResult:
    name = params.name
    arguments: dict[str, Any] = params.arguments or {}
    with GatewayClient() as client:
        if name == "fleet_status":
            text = fleet_status_json(client)
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)])
        if name == "recent_activity":
            limit = int(arguments.get("limit", 50))
            body = client.activity(
                limit=limit,
                model=arguments.get("model"),
                client=arguments.get("client"),
                max_age_s=arguments.get("max_age_s"),
            )
            return _tool_text(body)
        if name == "capacity":
            body = client.capacity(arguments.get("model"))
            return _tool_text(body)
    return types.CallToolResult(
        is_error=True,
        content=[types.TextContent(type="text", text=f"unknown tool: {name}")],
    )


def build_server() -> Server:
    return Server(
        "llm-home-lab",
        version="0.1.0",
        instructions="Read-only visibility into the local llm-home-lab orchestrator.",
        on_list_tools=_list_tools,
        on_call_tool=_call_tool,
    )


async def run_stdio_server() -> None:
    server = build_server()
    init_options = server.create_initialization_options()
    async with stdio_server() as streams:
        await server.run(streams[0], streams[1], init_options)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_stdio_server())


if __name__ == "__main__":
    main()
