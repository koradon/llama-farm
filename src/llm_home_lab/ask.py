"""``llm-ask``: one plain-text prompt in, the answer text out, with minimal token overhead."""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TextIO

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "gemma-4-26B-A4B-it"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_THINK_BUDGET = 2048
DEFAULT_WAIT_S = 600.0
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
        description="Send one prompt to the local model and print only the answer text. "
        "Thinking is off by default. Endpoint: ORCHESTRATOR_BASE_URL, key: ORCHESTRATOR_API_KEY.",
    )
    parser.add_argument("prompt", nargs="*", help="prompt text; stdin is appended when piped")
    parser.add_argument("-s", "--system", help="system instruction")
    parser.add_argument(
        "--think",
        nargs="?",
        type=int,
        const=DEFAULT_THINK_BUDGET,
        default=None,
        metavar="BUDGET",
        help=f"enable thinking with a token budget (default {DEFAULT_THINK_BUDGET})",
    )
    parser.add_argument("--max", type=int, dest="max_tokens", metavar="N", help="max_tokens")
    parser.add_argument(
        "--model",
        default=None,
        help=f"model name (env LLM_ASK_MODEL, else {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="override the temperature (0 is refused together with --think)",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=DEFAULT_WAIT_S,
        metavar="SECONDS",
        help="keep retrying this long while the model is loading or the gateway answers 503",
    )
    parser.add_argument("--raw", action="store_true", help="print the full JSON response")
    return parser


def build_body(
    *,
    model: str,
    prompt: str,
    system: str | None,
    think: int | None,
    max_tokens: int | None,
    temperature: float | None,
) -> dict[str, Any]:
    if think is not None and think <= 0:
        raise AskError("--think budget must be a positive number of tokens")
    if think is not None and temperature is not None and temperature == 0:
        raise AskError(
            "temperature 0 with thinking on can loop forever; drop --temperature or --think"
        )
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {"model": model, "messages": messages}
    if think is None:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["temperature"] = 0 if temperature is None else temperature
        body["max_tokens"] = max_tokens or DEFAULT_MAX_TOKENS
    else:
        body["thinking_budget_tokens"] = think
        body.update(THINK_SAMPLING)
        if temperature is not None:
            body["temperature"] = temperature
        body["max_tokens"] = max_tokens or think + ANSWER_HEADROOM_TOKENS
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
    wait_s: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> httpx.Response:
    deadline = clock() + wait_s
    while True:
        try:
            response = client.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise AskError(f"gateway unreachable: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 503:
            return response
        code, message = _error_info(response)
        delay = _retry_delay(response)
        if clock() + delay > deadline:
            what = "model still loading" if code == "model_loading" else "gateway busy (503)"
            raise AskError(f"gave up after {wait_s:g}s: {what}: {message}".rstrip(": "))
        sleep(delay)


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
        args = _parser().parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    parts = [" ".join(args.prompt)] if args.prompt else []
    if not stdin.isatty():
        piped = stdin.read()
        if piped.strip():
            parts.append(piped)
    prompt = "\n\n".join(parts)

    try:
        if not prompt.strip():
            raise AskError("no prompt: pass text as an argument or pipe it on stdin")
        model = args.model or env.get("LLM_ASK_MODEL") or DEFAULT_MODEL
        body = build_body(
            model=model,
            prompt=prompt,
            system=args.system,
            think=args.think,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        base = (env.get("ORCHESTRATOR_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        headers = {"Content-Type": "application/json"}
        if env.get("ORCHESTRATOR_API_KEY"):
            headers["Authorization"] = f"Bearer {env['ORCHESTRATOR_API_KEY']}"
        with httpx.Client(transport=transport, timeout=REQUEST_TIMEOUT) as client:
            response = post_with_retry(
                client,
                f"{base}/chat/completions",
                headers,
                body,
                wait_s=args.wait,
                sleep=sleep,
                clock=clock,
            )
        if response.status_code >= 400:
            code, message = _error_info(response)
            if code == "model_not_available":
                raise AskError(f"no node serves model {model!r}: {message}")
            raise AskError(f"HTTP {response.status_code}: {message or 'request failed'}")
        text, finish_reason, tokens = _answer(response)
    except AskError as exc:
        stderr.write(f"llm-ask: {str(exc).splitlines()[0] if str(exc) else 'error'}\n")
        return EXIT_ERROR

    if args.raw:
        stdout.write(json.dumps(response.json(), ensure_ascii=False) + "\n")
    else:
        stdout.write(text if text.endswith("\n") else text + "\n")
    if finish_reason == "length":
        stderr.write(f"llm-ask: truncated at {tokens or body['max_tokens']} tokens\n")
        return EXIT_TRUNCATED
    return EXIT_OK


def main() -> None:
    sys.exit(
        run(sys.argv[1:], env=os.environ, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
    )
