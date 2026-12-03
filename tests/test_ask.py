import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import httpx
import pytest

from llm_home_lab.ask import EXIT_ERROR, EXIT_USAGE, run


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _ok(text: str = "hello") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"content": text, "reasoning_content": "SECRET THOUGHTS"},
                }
            ],
        },
    )


def _error(status: int, code: str, message: str, retry_after: str | None = None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return httpx.Response(
        status, headers=headers, json={"error": {"code": code, "message": message}}
    )


class _Harness:
    def __init__(self, responses, *, stdin: str | None = None, env=None) -> None:
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []
        self.now = 0.0
        self._responses = list(responses)
        self.stdin = _Tty() if stdin is None else io.StringIO(stdin)
        self.env = env or {}
        self.out = io.StringIO()
        self.err = io.StringIO()

    def _handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def invoke(self, *argv: str) -> int:
        return run(
            argv,
            env=self.env,
            stdin=self.stdin,
            stdout=self.out,
            stderr=self.err,
            transport=httpx.MockTransport(self._handler),
            sleep=self._sleep,
            clock=lambda: self.now,
        )

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)


def test_default_request_turns_thinking_off_with_temperature_zero():
    h = _Harness([_ok()])

    code = h.invoke("say hi")

    assert code == 0
    assert str(h.requests[0].url) == "http://127.0.0.1:8080/v1/chat/completions"
    assert h.requests[0].headers["X-Client"] == "llm-ask"
    assert h.body == {
        "model": "gemma-4-26B-A4B-it",
        "messages": [{"role": "user", "content": "say hi"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 4096,
    }


@pytest.mark.parametrize("argv", [("--think", "hard question"), ("hard question", "--think")])
def test_think_sends_budget_sampling_and_headroom(argv):
    h = _Harness([_ok()])

    code = h.invoke(*argv)

    assert code == 0
    assert h.body["thinking_budget_tokens"] == 2048
    assert (h.body["temperature"], h.body["top_p"], h.body["top_k"]) == (1.0, 0.95, 64)
    assert h.body["max_tokens"] == 2048 + 2500
    assert "chat_template_kwargs" not in h.body


@pytest.mark.parametrize(
    "options",
    [
        ("--think", "1000"),
        ("--temperature", "0"),
        ("--max", "3000"),
        ("--model", "other"),
        ("--raw",),
        ("--system", "instruction"),
        ("--wait", "25"),
    ],
)
def test_removed_options_are_rejected(options):
    h = _Harness([])

    code = h.invoke("q", *options)

    assert code == EXIT_USAGE
    assert h.requests == []
    assert h.out.getvalue() == ""


@pytest.mark.parametrize("prompt", ["summarize", "-"])
def test_positional_prompt_does_not_read_an_inherited_pipe(prompt):
    class UnreadablePipe(io.StringIO):
        def read(self, size: int = -1) -> str:
            raise AssertionError("stdin should never be read")

    h = _Harness([_ok()])
    h.stdin = UnreadablePipe()

    code = h.invoke(prompt)

    assert code == 0
    assert h.body["messages"] == [{"role": "user", "content": prompt}]


def test_second_positional_argument_is_rejected():
    h = _Harness([], stdin="file body\n")

    code = h.invoke("--think", "summarize:", "-")

    assert code == EXIT_USAGE
    assert h.requests == []


def test_stdin_alone_is_the_prompt():
    h = _Harness([_ok()], stdin="only stdin")

    code = h.invoke()

    assert code == 0
    assert h.body["messages"] == [{"role": "user", "content": "only stdin"}]


def test_model_is_fixed_even_with_an_inherited_model_setting():
    h = _Harness([_ok()], env={"LLM_ASK_MODEL": "other"})

    h.invoke("q")

    assert h.body["model"] == "gemma-4-26B-A4B-it"


def test_bare_gateway_origin_uses_v1():
    h = _Harness([_ok()], env={"ORCHESTRATOR_BASE_URL": "http://127.0.0.1:8081/"})

    h.invoke("q")

    assert h.requests[0].url.path == "/v1/chat/completions"


def test_base_url_and_bearer_key_from_env():
    h = _Harness(
        [_ok()],
        env={
            "ORCHESTRATOR_BASE_URL": "http://127.0.0.1:8080/lease/tok/v1/",
            "ORCHESTRATOR_API_KEY": "k1",
        },
    )

    h.invoke("q")

    assert str(h.requests[0].url) == "http://127.0.0.1:8080/lease/tok/v1/chat/completions"
    assert h.requests[0].headers["Authorization"] == "Bearer k1"


def test_inherited_http_proxy_is_ignored(monkeypatch):
    class GatewayHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(_ok("direct answer").content)

    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    h = _Harness([])
    with HTTPServer(("127.0.0.1", 0), GatewayHandler) as server:
        server_thread = Thread(target=server.serve_forever)
        server_thread.start()
        try:
            code = run(
                ["q"],
                env={"ORCHESTRATOR_BASE_URL": f"http://127.0.0.1:{server.server_port}"},
                stdin=h.stdin,
                stdout=h.out,
                stderr=h.err,
            )
        finally:
            server.shutdown()
            server_thread.join()

    assert code == 0
    assert h.out.getvalue() == "direct answer\n"


def test_no_auth_header_without_key():
    h = _Harness([_ok()])

    h.invoke("q")

    assert "Authorization" not in h.requests[0].headers


def test_stdout_is_only_the_answer_never_reasoning():
    h = _Harness([_ok("the answer")])

    code = h.invoke("q")

    assert code == 0
    assert h.out.getvalue() == "the answer\n"
    assert h.err.getvalue() == ""
    assert "SECRET" not in h.out.getvalue() + h.err.getvalue()


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_answer_reports_error(text):
    h = _Harness([_ok(text)])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert h.out.getvalue() == ""
    assert h.err.getvalue() == "llm-ask: gateway returned an empty answer\n"


def test_model_loading_is_retried_then_succeeds():
    loading = _error(503, "model_loading", "loading", retry_after="7")
    h = _Harness([loading, loading, _ok("ready")])

    code = h.invoke("q")

    assert code == 0
    assert h.out.getvalue() == "ready\n"
    assert h.sleeps == [7.0, 7.0]
    assert len(h.requests) == 3


@pytest.mark.parametrize("error_code", ["", "model_capacity_exceeded", "backend_unavailable"])
def test_other_503_responses_are_not_retried(error_code):
    h = _Harness([_error(503, error_code, "unavailable")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert len(h.requests) == 1
    assert h.sleeps == []
    assert h.err.getvalue() == "llm-ask: HTTP 503: unavailable\n"


@pytest.mark.parametrize("ready", [True, False])
def test_final_loading_check_at_deadline(ready):
    loading = _error(503, "model_loading", "initial loading state", retry_after="31")
    final = (
        _ok("ready") if ready else _error(503, "model_loading", "still loading", retry_after="31")
    )
    h = _Harness([loading] * 20 + [final])

    code = h.invoke("q")

    assert len(h.requests) == 21
    assert h.sleeps == [31] * 19 + [11]
    assert h.now == 600
    if ready:
        assert code == 0
        assert h.out.getvalue() == "ready\n"
        assert h.err.getvalue() == ""
    else:
        assert code == EXIT_ERROR
        assert h.out.getvalue() == ""
        assert h.err.getvalue() == "llm-ask: model still loading after 600s: still loading\n"


def test_http_error_shows_body_message():
    h = _Harness([_error(401, "invalid_api_key", "bad key")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert h.err.getvalue() == "llm-ask: HTTP 401: bad key\n"


def test_http_error_without_structured_message_shows_status():
    h = _Harness([httpx.Response(502, text="<html>Bad gateway</html>")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert h.err.getvalue() == "llm-ask: HTTP 502: request failed\n"


def test_unreachable_gateway():
    h = _Harness([httpx.ConnectError("refused")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert "gateway unreachable" in h.err.getvalue()
    assert h.out.getvalue() == ""


def test_transport_error_does_not_expose_credentials():
    key = "test-bearer-secret"
    base = "http://127.0.0.1:8080/lease/test-lease-secret/v1"
    error = httpx.LocalProtocolError(f"Invalid Authorization: Bearer {key} for {base}")
    h = _Harness([error], env={"ORCHESTRATOR_API_KEY": key, "ORCHESTRATOR_BASE_URL": base})

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert h.err.getvalue() == "llm-ask: gateway unreachable: LocalProtocolError\n"
    assert h.out.getvalue() == ""


def test_empty_prompt_is_an_error():
    h = _Harness([])

    code = h.invoke()

    assert code == EXIT_ERROR
    assert "no prompt" in h.err.getvalue()
    assert h.requests == []
