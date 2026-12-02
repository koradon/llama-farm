"""``llm-ask``: one plain-text prompt in, the answer text out, with minimal token overhead."""

import argparse
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TextIO
from urllib.parse import urlsplit

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
MODEL = "gemma-4-26B-A4B-it"
DEFAULT_MAX_TOKENS = 4096
THINK_BUDGET = 2048
LOADING_WINDOW_S = 600.0
# Room for the visible answer on top of the thinking budget.
ANSWER_HEADROOM_TOKENS = 2500
THINK_SAMPLING: Mapping[str, float | int] = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
RETRY_FALLBACK_S = 5.0
RETRY_MAX_S = 30.0
REQUEST_TIMEOUT = httpx.Timeout(1800.0, connect=10.0)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_TRUNCATED = 3


class AskError(Exception):
    """A failure to report as one short stderr line."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-ask",
        allow_abbrev=False,
        description="Send one prompt to the local model and print only the answer text. "
        "Thinking is off by default. Endpoint: ORCHESTRATOR_BASE_URL, key: ORCHESTRATOR_API_KEY.",
    )
    parser.add_argument("prompt", nargs="?", help="prompt text or - to read stdin")
    parser.add_argument(
        "stdin_marker", nargs="?", choices=("-",), metavar="-", help="append stdin to the prompt"
    )
    parser.add_argument("--think", action="store_true", help="enable thinking with a fixed budget")
    return parser


def build_body(*, prompt: str, think: bool) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
    if think:
        body.update(THINK_SAMPLING)
        body["thinking_budget_tokens"] = THINK_BUDGET
        body["max_tokens"] = THINK_BUDGET + ANSWER_HEADROOM_TOKENS
    else:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["temperature"] = 0
        body["max_tokens"] = DEFAULT_MAX_TOKENS
    return body


def _error_info(response: httpx.Response) -> tuple[str, str]:
    """Return ``(code, message)`` from an OpenAI-style error body, tolerating junk."""
    try:
        error = response.json()["error"]
        return str(error.get("code") or ""), str(error.get("message") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return "", response.text.strip()[:200]


def _retry_delay(response: httpx.Response) -> float:
    try:
        delay = float(response.headers["Retry-After"])
    except (KeyError, ValueError):
        return RETRY_FALLBACK_S
    return min(max(delay, 1.0), RETRY_MAX_S)


def post_with_retry(
    client: httpx.Client,
    url: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any],
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> httpx.Response:
    deadline = clock() + LOADING_WINDOW_S
    while True:
        try:
            response = client.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise AskError(f"gateway unreachable: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 503:
            return response
        code, message = _error_info(response)
        if code != "model_loading":
            return response
        delay = _retry_delay(response)
        if clock() + delay < deadline:
            sleep(delay)
            if clock() < deadline:
                continue
        raise AskError(
            f"gave up after {LOADING_WINDOW_S:g}s: model still loading: {message}".rstrip(": ")
        )


def _answer(response: httpx.Response) -> tuple[str, str | None, int]:
    """Return ``(text, finish_reason, completion_tokens)``; never any reasoning content."""
    try:
        payload = response.json()
        choice = payload["choices"][0]
        text = choice["message"].get("content") or ""
        usage = payload.get("usage") or {}
        return str(text), choice.get("finish_reason"), int(usage.get("completion_tokens") or 0)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise AskError("unexpected response shape from gateway") from exc


def run(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    try:
        args = _parser().parse_intermixed_args(list(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    prompt = args.prompt or ""
    if args.prompt == "-" or (args.prompt is None and not stdin.isatty()):
        prompt = stdin.read()
    elif args.stdin_marker == "-":
        piped = stdin.read()
        if piped:
            prompt = f"{prompt}\n\n{piped}"

    try:
        if not prompt.strip():
            raise AskError("no prompt: pass text as an argument or pipe it on stdin")
        body = build_body(prompt=prompt, think=args.think)
        base = (env.get("ORCHESTRATOR_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        if not urlsplit(base).path:
            base += "/v1"
        headers = {"Content-Type": "application/json"}
        if env.get("ORCHESTRATOR_API_KEY"):
            headers["Authorization"] = f"Bearer {env['ORCHESTRATOR_API_KEY']}"
        with httpx.Client(transport=transport, timeout=REQUEST_TIMEOUT) as client:
            response = post_with_retry(
                client,
                f"{base}/chat/completions",
                headers,
                body,
                sleep=sleep,
                clock=clock,
            )
        if response.status_code >= 400:
            code, message = _error_info(response)
            if code == "model_not_available":
                raise AskError(f"no node serves model {MODEL!r}: {message}")
            raise AskError(f"HTTP {response.status_code}: {message or 'request failed'}")
        text, finish_reason, tokens = _answer(response)
    except AskError as exc:
        stderr.write(f"llm-ask: {str(exc).splitlines()[0] if str(exc) else 'error'}\n")
        return EXIT_ERROR

    stdout.write(text if text.endswith("\n") else text + "\n")
    if finish_reason == "length":
        stderr.write(f"llm-ask: truncated at {tokens or body['max_tokens']} tokens\n")
        return EXIT_TRUNCATED
    return EXIT_OK


def main() -> None:
    sys.exit(
        run(sys.argv[1:], env=os.environ, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
    )
