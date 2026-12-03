"""Handle streamed inference and close responses before releasing capacity."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx

from llm_home_lab.backends.base import BackendChunk, BackendResponse


async def collect_completion(
    iterator: AsyncIterator[BackendChunk], *, model: str, backend_id: str, logger: logging.Logger
) -> BackendResponse:
    """Assemble a non-streaming response from an OpenAI SSE stream."""
    content_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    tool_function_parts: dict[int, dict[str, list[str]]] = {}
    finish_reason = "stop"
    usage: dict[str, int] | None = None

    async with closing_chunks(iterator) as chunks:
        async for chunk in chunks:
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
            if chunk.usage is not None:
                usage = chunk.usage
            for delta in chunk.tool_calls or ():
                index = delta["index"]
                call = tool_calls.setdefault(index, {})
                for key, value in delta.items():
                    if key in ("index", "function") or value is None:
                        continue
                    if value == "" and call.get(key):
                        continue
                    call[key] = value
                if function := delta.get("function"):
                    parts = tool_function_parts.setdefault(index, {})
                    for field, fragment in function.items():
                        if fragment is not None:
                            parts.setdefault(field, []).append(fragment)

    if usage is None:
        logger.warning(
            "backend %s did not report usage for this completion; recording 0 tokens",
            backend_id,
        )
        usage = {"prompt_tokens": 0, "completion_tokens": 0}

    for index, parts in tool_function_parts.items():
        tool_calls[index]["function"] = {field: "".join(values) for field, values in parts.items()}

    return BackendResponse(
        model=model,
        content="".join(content_parts) if content_parts or not tool_calls else None,
        finish_reason=finish_reason,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        tool_calls=[tool_calls[index] for index in sorted(tool_calls)] or None,
    )


@asynccontextmanager
async def inference_response(
    client: httpx.AsyncClient, payload: dict[str, object]
) -> AsyncIterator[httpx.Response]:
    async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        try:
            yield response
        finally:
            # StreamingResponse cancellation uses an AnyIO cancel scope. Its repeated
            # cancellation must not interrupt socket/pool cleanup at an await point.
            with anyio.CancelScope(shield=True):
                await response.aclose()


@asynccontextmanager
async def closing_chunks(
    iterator: AsyncIterator[BackendChunk],
) -> AsyncIterator[AsyncIterator[BackendChunk]]:
    """Close streaming adapters explicitly, including when paused at a yield."""
    try:
        yield iterator
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            with anyio.CancelScope(shield=True):
                await close()
