"""Tests for HTTP prep connection pooling and reading-start pre-open (L2)."""

from __future__ import annotations

import base64
import http.server
import json
import socket
import ssl
import subprocess
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import api, catalog, pipeline, prep
from fari.adapters.contract import CancelToken
from fari.adapters.http_transport import PersistentHttpPool, PersistentHttpsClient


class _CountingKeepAliveServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.count_lock = threading.Lock()
        self.connections_accepted = 0
        self.connection_timestamps: list[float] = []
        self.requests_handled = 0
        self.request_timestamps: list[float] = []
        self._ssl_context = ssl_context
        super().__init__(server_address, handler_cls)

    def get_request(self) -> tuple[socket.socket, Any]:
        sock, addr = super().get_request()
        with self.count_lock:
            self.connections_accepted += 1
            self.connection_timestamps.append(time.monotonic())
        if self._ssl_context is not None:
            sock = self._ssl_context.wrap_socket(sock, server_side=True)
        return sock, addr


    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _start_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
    *,
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[_CountingKeepAliveServer, str]:
    server = _CountingKeepAliveServer(("127.0.0.1", 0), handler_cls, ssl_context=ssl_context)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    scheme = "https" if ssl_context is not None else "http"
    return server, f"{scheme}://127.0.0.1:{server.server_port}"


def _make_self_signed_tls(tmp_path: Path) -> tuple[ssl.SSLContext, ssl.SSLContext]:
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    client_ctx = ssl.create_default_context(cafile=str(cert_path))
    return server_ctx, client_ctx


def _openrouter_prep_handler(
    *,
    delay: float = 0.0,
    barrier: threading.Barrier | None = None,
    status_code: int = 200,
    close_after_first: bool = False,
) -> type[http.server.BaseHTTPRequestHandler]:
    state = {"seen": 0, "lock": threading.Lock()}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
                self.server.request_timestamps.append(time.monotonic())  # type: ignore[attr-defined]
            with state["lock"]:
                state["seen"] += 1
                req_no = state["seen"]

            if barrier is not None:
                try:
                    barrier.wait(timeout=3.0)
                except threading.BrokenBarrierError:
                    pass
            if delay > 0.0:
                time.sleep(delay)

            if status_code >= 400:
                payload = json.dumps({"error": {"message": "upstream overloaded"}}).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            user_text = ""
            for msg in body.get("messages", []):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    user_text = str(msg.get("content", ""))
            content = json.dumps({"text": user_text, "title": "Test"})
            payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            if close_after_first and req_no == 1:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
                self.server.request_timestamps.append(time.monotonic())  # type: ignore[attr-defined]
            if status_code >= 400:
                payload = b'{"error":"not found"}'
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            payload = json.dumps({"data": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def _gemini_speech_handler(
    *,
    pcm_seconds: float = 0.5,
    on_request: Any = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    pcm_bytes = b"\x01\x00" * int(24000 * pcm_seconds)
    encoded_pcm = base64.b64encode(pcm_bytes).decode("ascii")

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
                self.server.request_timestamps.append(time.monotonic())  # type: ignore[attr-defined]
            if callable(on_request):
                on_request()
            resp_obj = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/L16;rate=24000",
                                        "data": encoded_pcm,
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 32},
            }
            payload = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def _isolated_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_STATE_HOME", "state"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_RUNTIME_DIR", "runtime"),
    ):
        path = tmp_path / sub
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(var, str(path))


@pytest.fixture(autouse=True)
def _clean_prep_pool():
    prep.close_http_pool()
    yield
    prep.close_http_pool()


def test_sequential_prep_chunks_reuse_single_connection(monkeypatch):
    server, base_url = _start_server(_openrouter_prep_handler())
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{base_url}/api/v1/chat/completions")
        monkeypatch.setattr(prep, "GROQ_ENDPOINT", f"{base_url}/openai/v1/chat/completions")
        monkeypatch.setattr(prep, "OPENAI_ENDPOINT", f"{base_url}/v1/chat/completions")
        monkeypatch.setattr(prep, "OPENROUTER_API_BASE", f"{base_url}/api/v1")

        chunks = [f"Sentence number {i} for sequential prep reuse." for i in range(6)]
        results = list(
            prep.prepare_stream(
                chunks,
                "openrouter",
                "deepseek/deepseek-v4.1-flash-1214",
                concurrency=1,
                max_in_flight=1,
                api_keys={"openrouter": "sk-test-key"},
                expression="clean",
            )
        )
        assert len(results) == 6
        assert all(item.accepted and item.applied_backend == "openrouter" for item in results)
        # Also verify Groq, OpenAI, and _get_json reuse the same pooled connection to this host.
        groq_out = prep.groq("Another sentence.", "qwen/qwen3-32b", 5.0, api_key="sk-g")
        assert isinstance(groq_out, prep.PrepOutput) and groq_out.text.strip() == "Another sentence."
        openai_out = prep.openai("Final sentence.", "gpt-4o-mini", 5.0, api_key="sk-o")
        assert isinstance(openai_out, prep.PrepOutput) and openai_out.text.strip() == "Final sentence."
        assert prep._get_json(f"{base_url}/api/v1/endpoints/zdr", {}, 5.0) == {"data": []}

        assert server.requests_handled == 9
        assert server.connections_accepted == 1
    finally:
        prep.close_http_pool()
        server.shutdown()
        server.server_close()


def test_sequential_gemini_prep_reuses_single_connection(monkeypatch):
    class GeminiPrepHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
            text = body["contents"][0]["parts"][0]["text"]
            payload = json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": json.dumps({"text": text})}]}}
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server, base_url = _start_server(GeminiPrepHandler)
    try:
        monkeypatch.setattr(prep, "GEMINI_HOST", base_url)
        chunks = [f"Gemini chunk {i} with clean prose." for i in range(4)]
        results = list(
            prep.prepare_stream(
                chunks,
                "gemini",
                "gemini-3.5-flash-lite",
                concurrency=1,
                max_in_flight=1,
                api_keys={"gemini": "AIza-test"},
                expression="clean",
            )
        )
        assert len(results) == 4
        assert all(item.accepted for item in results)
        assert server.requests_handled == 4
        assert server.connections_accepted == 1
    finally:
        prep.close_http_pool()
        server.shutdown()
        server.server_close()


def test_concurrent_prep_chunks_bounded_by_window_size(monkeypatch):
    window = 3
    barrier = threading.Barrier(window)
    server, base_url = _start_server(_openrouter_prep_handler(delay=0.02, barrier=barrier))
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{base_url}/api/v1/chat/completions")
        chunks = [f"Concurrent chunk {i} staying within the window." for i in range(9)]
        results = list(
            prep.prepare_stream(
                chunks,
                "openrouter",
                "deepseek/deepseek-v4.1-flash-1214",
                concurrency=window,
                max_in_flight=window,
                api_keys={"openrouter": "sk-test-key"},
                expression="clean",
            )
        )
        assert [r.text.strip() for r in results] == chunks
        assert all(r.accepted for r in results)
        assert server.requests_handled == 9
        assert 1 <= server.connections_accepted <= window
    finally:
        prep.close_http_pool()
        server.shutdown()
        server.server_close()


def test_prep_error_mapping_timeout_and_cancellation(monkeypatch):
    err_server, err_url = _start_server(_openrouter_prep_handler(status_code=503))
    try:
        with pytest.raises(ValueError, match=r"request failed \(503\):"):
            prep._post(f"{err_url}/api/v1/chat/completions", {"messages": []}, {}, 5.0)
        with pytest.raises(ValueError, match=r"OpenRouter request failed \(503\):"):
            prep._get_json(f"{err_url}/api/v1/endpoints/zdr", {}, 5.0)
    finally:
        prep.close_http_pool()
        err_server.shutdown()
        err_server.server_close()

    slow_server, slow_url = _start_server(_openrouter_prep_handler(delay=0.5))
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{slow_url}/api/v1/chat/completions")
        # Warm one connection with a generous timeout, then verify a short per-call timeout fires.
        assert prep.preconnect("openrouter", timeout=5.0) is True
        with pytest.raises(TimeoutError):
            prep._post(f"{slow_url}/api/v1/chat/completions", {"messages": []}, {}, 0.08)

        # Verify cancellation shuts down the active socket promptly.
        token = CancelToken()

        def _cancel_soon() -> None:
            time.sleep(0.05)
            token.cancel()

        canceller = threading.Thread(target=_cancel_soon, daemon=True)
        canceller.start()
        started = time.monotonic()
        with pytest.raises(InterruptedError):
            prep.prepare(
                "Cancel this in-flight prep request.",
                "openrouter",
                "deepseek/deepseek-v4.1-flash-1214",
                timeout=5.0,
                api_keys={"openrouter": "sk-test"},
                cancel=token,
            )
        assert time.monotonic() - started < 0.4
    finally:
        prep.close_http_pool()
        slow_server.shutdown()
        slow_server.server_close()


def test_tls_preconnect_once_and_first_request_reuses_connection(tmp_path):
    server_ctx, client_ctx = _make_self_signed_tls(tmp_path)
    server, base_url = _start_server(_openrouter_prep_handler(), ssl_context=server_ctx)
    client = PersistentHttpsClient(base_url, timeout=5.0, ssl_context=client_ctx)
    try:
        assert client.preconnect() is True
        assert client.preconnect() is True
        assert server.connections_accepted == 1
        assert server.requests_handled == 0

        for idx in range(3):
            body = json.dumps(
                {"messages": [{"role": "user", "content": f"TLS chunk {idx}"}]}
            ).encode("utf-8")
            with client.request_stream(
                "POST",
                "/api/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                body=body,
                max_retries=0,
            ) as (head, resp):
                assert head.status == 200
                _ = resp.read()

        assert server.requests_handled == 3
        assert server.connections_accepted == 1
    finally:
        client.close()
        server.shutdown()
        server.server_close()


def test_in_flight_preconnect_is_adopted_by_first_request(monkeypatch):
    server, base_url = _start_server(_openrouter_prep_handler())
    client = PersistentHttpsClient(base_url, timeout=5.0)
    entered_connect = threading.Event()
    release_connect = threading.Event()
    real_new_conn = client._pool._new_connection

    def _slow_new_conn(timeout: float):
        conn = real_new_conn(timeout)
        orig_connect = conn.connect

        def _delayed_connect() -> None:
            entered_connect.set()
            release_connect.wait(timeout=3.0)
            orig_connect()

        conn.connect = _delayed_connect  # type: ignore[method-assign]
        return conn

    monkeypatch.setattr(client._pool, "_new_connection", _slow_new_conn)
    try:
        pre_thread = threading.Thread(target=client.preconnect, daemon=True)
        pre_thread.start()
        assert entered_connect.wait(timeout=2.0)

        done = threading.Event()
        errors: list[BaseException] = []

        def _do_req() -> None:
            try:
                body = json.dumps({"messages": [{"role": "user", "content": "Hello"}]}).encode("utf-8")
                with client.request_stream(
                    "POST",
                    "/api/v1/chat/completions",
                    headers={"Content-Type": "application/json"},
                    body=body,
                    max_retries=0,
                ) as (head, resp):
                    assert head.status == 200
                    _ = resp.read()
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()

        req_thread = threading.Thread(target=_do_req, daemon=True)
        req_thread.start()
        time.sleep(0.03)
        release_connect.set()
        assert done.wait(timeout=3.0)
        pre_thread.join(timeout=2.0)
        assert not errors
        assert server.requests_handled == 1
        assert server.connections_accepted == 1
    finally:
        release_connect.set()
        client.close()
        server.shutdown()
        server.server_close()


def test_pipeline_preconnects_prep_and_speech_hosts_concurrently_and_reuses(tmp_path, monkeypatch):
    _isolated_xdg(tmp_path, monkeypatch)
    prep_server, prep_url = _start_server(_openrouter_prep_handler(delay=0.15))
    speech_server, speech_url = _start_server(_gemini_speech_handler(pcm_seconds=1.5))
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{prep_url}/api/v1/chat/completions")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-paid")

        route_id = "gemini:gemini-3.8-flash-lite-tts"
        spec = catalog.RouteSpec(
            route=route_id,
            adapter="gemini",
            provider="gemini",
            base_url=f"{speech_url}/v1beta",
            auth_host="generativelanguage.googleapis.com",
            env_vars=("GEMINI_API_KEY",),
            model="gemini-3.8-flash-lite-tts",
            sample_rate=24000,
            max_chars=4000,
            chunk_chars=60,
            first_chunk_chars=60,
            chars_per_second=15.0,
            price_unit="per_token",
            standard_input_price=0.000001,
            standard_price=0.000012,
            price_observed_on=date.today(),
            default_voice="Kore",
            privacy=catalog.PrivacyClaims(
                training_claim="none",
                retention_claim="zero",
                observed_on=date.today(),
            ),
        )
        cfg = api.default_config()
        cfg["speech"]["route"] = route_id
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["expression"] = "clean"
        cfg["speech"]["max_in_flight"] = 1
        cfg["prep"]["enabled"] = True
        cfg["prep"]["backend"] = "openrouter"
        cfg["prep"]["model"] = "deepseek/deepseek-v4.1-flash-1214"
        cfg["prep"]["concurrency"] = 1
        cfg["prep"]["max_in_flight"] = 1
        cfg["library"]["keep"] = "nothing"

        res = pipeline.speak(
            "The harbour was still at first light, and the ferry horn carried across the bay.",
            cfg,
            route_catalog={route_id: spec},
        )
        assert res.audio_seconds > 0.5
        assert prep_server.requests_handled == 1
        assert prep_server.connections_accepted == 1
        assert speech_server.requests_handled == 1
        assert speech_server.connections_accepted == 1
        # Speech TCP connection was opened before the first speech HTTP request arrived.
        assert speech_server.connection_timestamps[0] < speech_server.request_timestamps[0]
        assert (speech_server.request_timestamps[0] - speech_server.connection_timestamps[0]) >= 0.08
    finally:
        prep.close_http_pool()
        prep_server.shutdown()
        prep_server.server_close()
        speech_server.shutdown()
        speech_server.server_close()


def test_pipeline_same_host_prep_and_speech_opens_one_connection(tmp_path, monkeypatch):
    _isolated_xdg(tmp_path, monkeypatch)
    pcm_bytes = b"\x01\x00" * 24000

    class CombinedOpenRouterHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
            if self.path.endswith("/chat/completions"):
                body = json.loads(raw.decode("utf-8"))
                user_text = body["messages"][-1]["content"]
                payload = json.dumps(
                    {"choices": [{"message": {"content": json.dumps({"text": user_text})}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm_bytes)))
                self.end_headers()
                self.wfile.write(pcm_bytes)

    server, base_url = _start_server(CombinedOpenRouterHandler)
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{base_url}/api/v1/chat/completions")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        # Cache ZDR model list so OpenAISpeechAdapter does not fire a separate /endpoints/zdr fetch.
        from fari.adapters import openai_speech

        monkeypatch.setattr(
            openai_speech,
            "fetch_openrouter_zdr_models",
            lambda *a, **k: {"hexgrad/kokoro-82m"},
        )

        route_id = "openrouter:kokoro-82m"
        spec = catalog.RouteSpec(
            route=route_id,
            adapter="openai_speech",
            provider="openrouter",
            base_url=f"{base_url}/api/v1",
            auth_host="openrouter.ai",
            env_vars=("OPENROUTER_API_KEY",),
            model="hexgrad/kokoro-82m",
            sample_rate=24000,
            max_chars=4000,
            chunk_chars=1200,
            first_chunk_chars=300,
            chars_per_second=15.0,
            price_unit="per_char",
            standard_price=0.000001,
            price_observed_on=date.today(),
            default_voice="af_heart",
            privacy=catalog.PrivacyClaims(
                training_claim="none",
                retention_claim="zero",
                observed_on=date.today(),
            ),
        )
        cfg = api.default_config()
        cfg["speech"]["route"] = route_id
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["expression"] = "clean"
        cfg["prep"]["enabled"] = True
        cfg["prep"]["backend"] = "openrouter"
        cfg["prep"]["model"] = "deepseek/deepseek-v4.1-flash-1214"
        cfg["library"]["keep"] = "nothing"

        res = pipeline.speak(
            "Short sentence sharing one host for prep and speech.",
            cfg,
            route_catalog={route_id: spec},
        )
        assert res.audio_seconds > 0.5
        assert server.requests_handled == 2
        assert server.connections_accepted == 1
    finally:
        prep.close_http_pool()
        server.shutdown()
        server.server_close()


def test_failed_preconnect_falls_back_silently(tmp_path, monkeypatch):
    _isolated_xdg(tmp_path, monkeypatch)

    # 1. Direct preconnect to a refused localhost port returns False silently.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    closed_port = probe.getsockname()[1]
    probe.close()
    pool = PersistentHttpPool(timeout=1.0)
    try:
        assert pool.preconnect(f"http://127.0.0.1:{closed_port}/v1") is False
    finally:
        pool.close()

    # 2. Failed preconnect during pipeline.speak does not surface errors and requests succeed.
    speech_server, speech_url = _start_server(_gemini_speech_handler(pcm_seconds=1.0))
    try:
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-paid")
        route_id = "gemini:gemini-3.8-flash-lite-tts"
        spec = catalog.RouteSpec(
            route=route_id,
            adapter="gemini",
            provider="gemini",
            base_url=f"{speech_url}/v1beta",
            auth_host="generativelanguage.googleapis.com",
            env_vars=("GEMINI_API_KEY",),
            model="gemini-3.8-flash-lite-tts",
            sample_rate=24000,
            max_chars=4000,
            chunk_chars=1200,
            first_chunk_chars=300,
            chars_per_second=15.0,
            price_unit="per_token",
            standard_input_price=0.000001,
            standard_price=0.000012,
            price_observed_on=date.today(),
            default_voice="Kore",
            privacy=catalog.PrivacyClaims(
                training_claim="none",
                retention_claim="zero",
                observed_on=date.today(),
            ),
        )
        preconnect_attempts = {"count": 0}

        def _failing_preconnect(self, *, cancel=None, timeout=None):
            preconnect_attempts["count"] += 1
            raise OSError("simulated transient pre-open failure")

        monkeypatch.setattr(PersistentHttpsClient, "preconnect", _failing_preconnect)

        cfg = api.default_config()
        cfg["speech"]["route"] = route_id
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["prep"]["enabled"] = False
        cfg["library"]["keep"] = "nothing"

        res = pipeline.speak(
            "Fallback path still works when pre-open fails.",
            cfg,
            route_catalog={route_id: spec},
        )
        assert res.audio_seconds > 0.5
        assert res.notices == []
        assert speech_server.requests_handled == 1
        assert speech_server.connections_accepted == 1
        assert preconnect_attempts["count"] == 1
    finally:
        speech_server.shutdown()
        speech_server.server_close()


def test_no_preconnect_for_local_fixture_prep_none_or_cancelled(tmp_path, monkeypatch):
    _isolated_xdg(tmp_path, monkeypatch)
    calls: list[tuple[str, str, int]] = []

    def _spy_preconnect(self, *, cancel=None, timeout=None):
        calls.append(self.origin)
        return True

    monkeypatch.setattr(PersistentHttpsClient, "preconnect", _spy_preconnect)

    # 1. Fixture route + prep none -> zero pre-open calls.
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False
    cfg["library"]["keep"] = "nothing"
    pipeline.speak("Fixture silence with prep none.", cfg)
    assert calls == []

    # 2. Local Kokoro route + prep none -> zero pre-open calls.
    class _FakeSynth:
        source = "oneshot"
        use_daemon = False

        class _Voice:
            voice = "af_heart"
            lang = "a"
            speed = 1.0

        voice = _Voice()

        def ping(self) -> bool:
            return False

        def frames(self, text: str, **kwargs: Any):
            from contextlib import contextmanager

            @contextmanager
            def _cm():
                yield iter([b"\x00\x00" * 2400])

            return _cm()

    monkeypatch.setattr("fari.synth.build", lambda *a, **k: _FakeSynth())
    local_cfg = api.default_config()
    local_cfg["speech"]["route"] = "local:kokoro"
    local_cfg["speech"]["play"] = False
    local_cfg["daemon"]["enabled"] = False
    local_cfg["prep"]["enabled"] = False
    local_cfg["library"]["keep"] = "nothing"
    pipeline.speak("Local route with prep none.", local_cfg)
    assert calls == []

    # 3. Cancelled reading skips pre-open for both cloud speech and HTTP prep.
    speech_server, speech_url = _start_server(_gemini_speech_handler(pcm_seconds=0.5))
    prep_server, prep_url = _start_server(_openrouter_prep_handler())
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{prep_url}/api/v1/chat/completions")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-paid")
        route_id = "gemini:gemini-3.8-flash-lite-tts"
        spec = catalog.RouteSpec(
            route=route_id,
            adapter="gemini",
            provider="gemini",
            base_url=f"{speech_url}/v1beta",
            auth_host="generativelanguage.googleapis.com",
            env_vars=("GEMINI_API_KEY",),
            model="gemini-3.8-flash-lite-tts",
            sample_rate=24000,
            max_chars=4000,
            chunk_chars=1200,
            first_chunk_chars=300,
            chars_per_second=15.0,
            price_unit="per_token",
            standard_input_price=0.000001,
            standard_price=0.000012,
            price_observed_on=date.today(),
            default_voice="Kore",
            privacy=catalog.PrivacyClaims(
                training_claim="none",
                retention_claim="zero",
                observed_on=date.today(),
            ),
        )
        cloud_cfg = api.default_config()
        cloud_cfg["speech"]["route"] = route_id
        cloud_cfg["speech"]["play"] = False
        cloud_cfg["speech"]["local_fallback"] = False
        cloud_cfg["prep"]["enabled"] = True
        cloud_cfg["prep"]["backend"] = "openrouter"
        cloud_cfg["prep"]["model"] = "deepseek/deepseek-v4.1-flash-1214"
        cloud_cfg["library"]["keep"] = "nothing"

        cancelled = CancelToken()
        cancelled.cancel()
        res = pipeline.speak(
            "Cancelled before pre-open starts.",
            cloud_cfg,
            cancel=cancelled,
            route_catalog={route_id: spec},
        )
        assert res.stopped is True
        assert calls == []
        assert speech_server.connections_accepted == 0
        assert prep_server.connections_accepted == 0
    finally:
        prep.close_http_pool()
        speech_server.shutdown()
        speech_server.server_close()
        prep_server.shutdown()
        prep_server.server_close()


def test_stale_idle_connection_recovers_transparently(monkeypatch):
    # Server silently drops the first keep-alive socket right after responding
    # (without sending Connection: close), simulating an upstream idle timeout.
    state = {"req": 0}

    class DroppingIdleHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state["req"] += 1
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
            text = body["messages"][-1]["content"]
            payload = json.dumps(
                {"choices": [{"message": {"content": json.dumps({"text": text})}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            if state["req"] == 1:
                self.close_connection = True

    server, base_url = _start_server(DroppingIdleHandler)
    try:
        monkeypatch.setattr(prep, "OPENROUTER_ENDPOINT", f"{base_url}/api/v1/chat/completions")
        first = prep.openrouter("Chunk one.", "deepseek/deepseek-v4.1-flash-1214", 5.0, api_key="sk")
        assert isinstance(first, str) and first.strip() == "Chunk one."
        time.sleep(0.05)
        second = prep.openrouter("Chunk two.", "deepseek/deepseek-v4.1-flash-1214", 5.0, api_key="sk")
        assert isinstance(second, str) and second.strip() == "Chunk two."
        assert server.requests_handled == 2
        assert server.connections_accepted == 2
    finally:
        prep.close_http_pool()
        server.shutdown()
        server.server_close()


def test_cli_prep_backends_skip_http_preconnect():
    for backend in ("none", "claude", "codex", "antigravity", "pi"):
        assert prep.http_origin_url(backend) is None
        assert prep.http_client_for(backend) is None
        assert prep.preconnect(backend) is False
