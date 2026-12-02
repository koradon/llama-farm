import contextlib
import json
import socket
import subprocess as sp
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

root = Path.cwd()
scratch = root / ".live-ask"
model = "gemma-4-26B-A4B-it"
other = "lmstudio-disposable"
key = "fixture-only-key"
mode = sys.argv[1]
env = {
    "PATH": str(root / ".venv/bin") + ":/usr/bin:/bin",
    "HOME": str(scratch),
    "PYTHONDONTWRITEBYTECODE": "1",
    "LANG": "en_US.UTF-8",
}
received = []
state = "loading" if mode == "deadline" else "loaded"
load_started = threading.Event()
answer = "A mutex limits access to one holder at a time."


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value, status=200, content_type="application/json"):
        data = (json.dumps(value) if content_type == "application/json" else value).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send({"status": "ok"})
        elif self.path.startswith("/slots"):
            self.send([{"id": 0, "is_processing": False}])
        elif self.path == "/models":
            self.send({"data": [{"id": model, "status": {"value": state}}]})
        elif self.path in ("/v1/models", "/api/v0/models"):
            self.send({"data": [{"id": name, "state": "loaded"} for name in (model, other)]})
        else:
            self.send({}, 404)

    def do_POST(self):
        global state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        received.append(body)
        if body["model"] == model and state in ("unloaded", "loading"):
            state = "loading"
            load_started.set()
            self.send({"error": {"message": "Loading model"}}, 503)
            return
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "Private fixture reasoning."}}]},
            {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 12}},
        ]
        self.send(
            "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
            content_type="text/event-stream",
        )


def emit(label, value):
    print(label, json.dumps(value, ensure_ascii=False), flush=True)


def result(proc):
    return {"exit": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def run(base, args=(), input="", api_key=key, timeout=15):
    return sp.run(
        ["llm-ask", *args],
        env=env
        | {
            "ORCHESTRATOR_BASE_URL": base,
            "ORCHESTRATOR_API_KEY": api_key,
            "HTTP_PROXY": "http://127.0.0.1:1",
            "NO_PROXY": "",
            "OPENAI_MODEL": "different-model",
        },
        input=input,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def ok(proc):
    assert result(proc) == {"exit": 0, "stdout": answer + "\n", "stderr": ""}, result(proc)


@contextlib.contextmanager
def product():
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    gateway = f"http://127.0.0.1:{port}"
    keys = scratch / f"{mode}-keys.json"
    keys.write_text(
        json.dumps(
            {
                "clients": [
                    {
                        "client_id": "live-fixture",
                        "allowed_path_prefixes": ["/"],
                        "keys": [{"key": key, "expires_at": None}],
                    }
                ]
            }
        )
    )
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Backend) as node,
        (scratch / f"{mode}-gateway.log").open("w+") as log,
    ):
        threading.Thread(target=node.serve_forever, daemon=True).start()
        proc = sp.Popen(
            ["llm-home-lab"],
            env=env
            | {
                "ORCHESTRATOR_HOST": "127.0.0.1",
                "ORCHESTRATOR_PORT": str(port),
                "ORCHESTRATOR_API_KEYS_FILE": str(keys),
                "ORCHESTRATOR_HOST_REGISTRY_DB_PATH": str(scratch / f"{mode}.db"),
                "ORCHESTRATOR_LEASE_MIN_ACTIVE_NODES": "0",
                "ORCHESTRATOR_LMS_BINARY_PATH": str(scratch / "disabled-lms"),
            },
            cwd=scratch,
            stdout=log,
            stderr=sp.STDOUT,
        )
        try:
            with httpx.Client(
                base_url=gateway,
                trust_env=False,
                headers={"Authorization": f"Bearer {key}"},
            ) as client:
                for _ in range(100):
                    try:
                        if client.get("/health/live").is_success:
                            break
                    except httpx.ConnectError:
                        time.sleep(0.1)
                else:
                    log.seek(0)
                    raise RuntimeError(log.read())
                yield gateway, client, f"http://127.0.0.1:{node.server_port}", log
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            node.shutdown()


with product() as (base, api, node_url, log):

    def register(host, backend, name, **options):
        resp = api.post(
            "/v1/nodes/register",
            json={
                "host_id": host,
                "backend_type": backend,
                "context_window": 8192,
                "max_concurrent_requests": 2,
                "allowed_models": [name],
                "base_url": node_url,
                **options,
            },
        )
        assert resp.status_code == 200, resp.text

    messages = [{"role": "user", "content": "What is a mutex?"}]
    request = {"model": model, "messages": messages}
    register(
        "router", "llamaserver", model, swap_mode="router", model_limits={model: {"autoload": True}}
    )
    assert api.get("/health/ready").is_success
    if mode == "deadline":
        probe = api.post("/v1/chat/completions", json=request)
        assert probe.json()["error"]["code"] == "model_loading", probe.text
        emit(
            "Persistent loading response",
            {
                "status": probe.status_code,
                "retry_after": probe.headers["Retry-After"],
                "body": probe.json(),
            },
        )
        start = time.monotonic()
        proc = run(base, ("Wait for model",), timeout=625)
        elapsed = time.monotonic() - start
        log.seek(0)
        attempts = sum(
            "POST /v1/chat/completions HTTP/1.1" in line and "503" in line for line in log
        )
        emit(
            "llm-ask after persistent loading",
            result(proc)
            | {
                "elapsed_s": round(elapsed, 2),
                "cli_503_responses": attempts - 1,
            },
        )
        assert 599.5 <= elapsed <= 620 and attempts > 2
        assert (
            proc.returncode == 1 and not proc.stdout and "still loading after 600s" in proc.stderr
        )
        sys.exit(0)

    proc = run(base, ("What is a mutex?",), input="must not append")
    emit("llm-ask positional prompt with inherited stdin and proxy settings", result(proc))
    emit("llama-server request", received[-1])
    ok(proc)
    assert received[-1] == request | {
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 4096,
    }

    prompt = "Wyjaśnij mutex.\nUżyj jednego zdania.\n"
    proc = run(base + "/v1", ("--think",), input=prompt)
    emit("llm-ask --think with piped input", result(proc))
    emit("llama-server request", received[-1])
    ok(proc)
    controls = {
        "thinking_budget_tokens": 2048,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": 4548,
    }
    assert received[-1] == {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        **controls,
    }

    count = len(received)
    for args, data in [
        (("--think", "--temperature", "0", "test"), ""),
        (("--model", other, "test"), ""),
        ((), "  \n"),
        (("first", "second"), ""),
    ]:
        proc = run(base, args, data)
        emit(f"Rejected input {args!r}", result(proc))
        assert proc.returncode and not proc.stdout and len(received) == count
    proc = run(base, ("hello",), api_key="wrong-fixture-key")
    emit("llm-ask with wrong bearer key", result(proc))
    assert (
        proc.returncode == 1
        and not proc.stdout
        and "HTTP 401" in proc.stderr
        and len(received) == count
    )

    answer_original = answer
    answer = ""
    proc = run(base, ("Reasoning without an answer",))
    emit("llm-ask when backend provides only reasoning", result(proc))
    assert proc.returncode == 1 and not proc.stdout and "empty answer" in proc.stderr
    answer = answer_original

    state = "unloaded"

    def ready():
        if load_started.wait(10):
            time.sleep(0.3)
            globals()["state"] = "loaded"

    thread = threading.Thread(target=ready, daemon=True)
    thread.start()
    start = time.monotonic()
    proc = run(base, ("Cold load",))
    elapsed = time.monotonic() - start
    emit("llm-ask cold load", result(proc) | {"elapsed_s": round(elapsed, 2)})
    ok(proc)
    assert load_started.is_set() and 4.9 <= elapsed <= 12
    log.seek(0)
    cold = [
        line.strip().split('"')[1:3] for line in log if "POST /v1/chat/completions HTTP/" in line
    ]
    emit("Gateway status sequence around cold load", cold[-2:])
    assert "503" in cold[-2][1] and "200" in cold[-1][1]

    proc = sp.run(
        ["llm-home-lab-run", "--node", "router", "--", "llm-ask", "Inside a lease"],
        env=env | {"ORCHESTRATOR_BASE_URL": base, "ORCHESTRATOR_API_KEY": key},
        text=True,
        capture_output=True,
        timeout=20,
    )
    emit("llm-home-lab-run --node router -- llm-ask", result(proc))
    assert proc.returncode == 0 and proc.stdout == answer + "\n", result(proc)
    node = api.get("/v1/nodes").json()["nodes"][0]
    assert not node.get("lease"), node

    count = len(received)
    for invalid in [
        {"thinking_budget_tokens": False},
        {"top_p": True},
        {"top_k": True},
        {"thinking_budget_tokens": -2},
        {"top_p": 1.01},
        {"top_p": "NaN"},
        {"top_k": 2**31},
        {"max_tokens": 0},
    ]:
        resp = api.post("/v1/chat/completions", json=request | invalid)
        emit(f"HTTP validation {invalid}", {"status": resp.status_code, "body": resp.json()})
        assert resp.status_code == 400 and resp.json()["error"]["type"] == "invalid_request_error"
    assert len(received) == count

    stream = api.post("/v1/chat/completions", json=request | controls | {"stream": True})
    emit("Streaming llama-server response", {"status": stream.status_code, "body": stream.text})
    emit("Streaming llama-server request", received[-1])
    assert stream.status_code == 200 and answer in stream.text and "[DONE]" in stream.text
    assert all(received[-1][k] == v for k, v in controls.items())

    register("lm", "lmstudio", other)
    standard = {"temperature": 1.0, "max_tokens": 4548, "response_format": {"type": "json_object"}}
    for streaming in (False, True):
        resp = api.post(
            "/v1/chat/completions",
            json=request
            | controls
            | standard
            | {
                "stream": streaming,
                "model": other,
                "reasoning_effort": "off",
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        emit(f"LM Studio request, client stream={streaming}", received[-1])
        assert resp.status_code == 200, resp.text
        assert received[-1] == {
            "model": other,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            **standard,
        }
    resp = api.post(
        "/v1/chat/completions",
        json=request | {"thinking_budget_tokens": None, "top_p": None, "top_k": None},
    )
    emit("llama-server request with unset or null controls", received[-1])
    assert resp.status_code == 200 and received[-1] == request | {
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    api.delete("/v1/nodes/router").raise_for_status()
    api.delete("/v1/nodes/lm").raise_for_status()
    start = time.monotonic()
    proc = run(base, ("No nodes are available",))
    elapsed = time.monotonic() - start
    emit("llm-ask on non-loading 503", result(proc) | {"elapsed_s": round(elapsed, 2)})
    assert proc.returncode == 1 and not proc.stdout and "HTTP 503" in proc.stderr and elapsed < 4
