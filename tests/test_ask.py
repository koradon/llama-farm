import io
import json

import httpx

from llm_home_lab.ask import EXIT_ERROR, EXIT_TRUNCATED, run


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _ok(text: str = "hello", finish: str = "stop", tokens: int = 7) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"content": text, "reasoning_content": "SECRET THOUGHTS"},
                    "finish_reason": finish,
                }
            ],
            "usage": {"completion_tokens": tokens},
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
    assert h.body == {
        "model": "gemma-4-26B-A4B-it",
        "messages": [{"role": "user", "content": "say hi"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 4096,
    }


def test_think_sends_budget_sampling_and_headroom():
    h = _Harness([_ok()])

    code = h.invoke("hard question", "--think")

    assert code == 0
    assert h.body["thinking_budget_tokens"] == 2048
    assert (h.body["temperature"], h.body["top_p"], h.body["top_k"]) == (1.0, 0.95, 64)
    assert h.body["max_tokens"] == 2048 + 2500
    assert "chat_template_kwargs" not in h.body


def test_think_budget_and_explicit_max():
    h = _Harness([_ok()])

    h.invoke("q", "--think", "1000", "--max", "3000")

    assert h.body["thinking_budget_tokens"] == 1000
    assert h.body["max_tokens"] == 3000


def test_think_with_temperature_zero_is_refused_without_a_request():
    h = _Harness([])

    code = h.invoke("q", "--think", "--temperature", "0")

    assert code == EXIT_ERROR
    assert h.requests == []
    assert "temperature 0" in h.err.getvalue()
    assert h.out.getvalue() == ""


def test_stdin_is_appended_after_argument_and_system_is_sent():
    h = _Harness([_ok()], stdin="file body\n")

    h.invoke("summarize:", "-s", "be terse")

    assert h.body["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "summarize:\n\nfile body\n"},
    ]


def test_stdin_alone_is_the_prompt():
    h = _Harness([_ok()], stdin="only stdin")

    h.invoke("-s", "classify")

    assert h.body["messages"][-1] == {"role": "user", "content": "only stdin"}


def test_model_from_env_and_flag_wins():
    h = _Harness([_ok(), _ok()], env={"LLM_ASK_MODEL": "env-model"})

    h.invoke("a")
    h.invoke("b", "--model", "flag-model")

    assert [json.loads(r.content)["model"] for r in h.requests] == ["env-model", "flag-model"]


def test_base_url_and_bearer_key_from_env():
    h = _Harness(
        [_ok()],
        env={
            "ORCHESTRATOR_BASE_URL": "http://gateway:8080/lease/tok/v1/",
            "ORCHESTRATOR_API_KEY": "k1",
        },
    )

    h.invoke("q")

    assert str(h.requests[0].url) == "http://gateway:8080/lease/tok/v1/chat/completions"
    assert h.requests[0].headers["Authorization"] == "Bearer k1"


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


def test_raw_prints_full_json():
    h = _Harness([_ok("x")])

    h.invoke("q", "--raw")

    assert json.loads(h.out.getvalue())["choices"][0]["message"]["content"] == "x"


def test_model_loading_is_retried_then_succeeds():
    loading = _error(503, "model_loading", "loading", retry_after="7")
    h = _Harness([loading, loading, _ok("ready")])

    code = h.invoke("q")

    assert code == 0
    assert h.out.getvalue() == "ready\n"
    assert h.sleeps == [7.0, 7.0]
    assert len(h.requests) == 3


def test_retry_window_exhausted():
    loading = _error(503, "model_loading", "loading", retry_after="10")
    h = _Harness([loading] * 10)

    code = h.invoke("q", "--wait", "25")

    assert code == EXIT_ERROR
    assert len(h.requests) == 3
    assert h.out.getvalue() == ""
    assert "gave up after 25s" in h.err.getvalue()
    assert h.err.getvalue().count("\n") == 1


def test_truncation_prints_text_warns_and_exits_3():
    h = _Harness([_ok("partial", finish="length", tokens=4096)])

    code = h.invoke("q")

    assert code == EXIT_TRUNCATED
    assert h.out.getvalue() == "partial\n"
    assert h.err.getvalue() == "llm-ask: truncated at 4096 tokens\n"


def test_model_not_available_reports_no_node():
    h = _Harness([_error(400, "model_not_available", "Model 'x' is not available")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert "no node serves model" in h.err.getvalue()
    assert h.out.getvalue() == ""


def test_http_error_shows_body_message():
    h = _Harness([_error(401, "invalid_api_key", "bad key")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert h.err.getvalue() == "llm-ask: HTTP 401: bad key\n"


def test_unreachable_gateway():
    h = _Harness([httpx.ConnectError("refused")])

    code = h.invoke("q")

    assert code == EXIT_ERROR
    assert "gateway unreachable" in h.err.getvalue()
    assert h.out.getvalue() == ""


def test_empty_prompt_is_an_error():
    h = _Harness([])

    code = h.invoke()

    assert code == EXIT_ERROR
    assert "no prompt" in h.err.getvalue()
    assert h.requests == []
