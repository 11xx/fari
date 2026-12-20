"""Tests for cloud transient retry backoff and regular-file stdin prefetching."""

from __future__ import annotations

import base64
import http.client
import http.server
import io
import json
import os
import ssl
import struct
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

import pytest

from fari import adapters, api, catalog, cli, credentials, pipeline, policy, script
from fari.adapters import http_transport
from fari.adapters.contract import CancelToken, SynthesisRequest
from fari.adapters.elevenlabs import ElevenLabsAdapter
from fari.adapters.gemini import GeminiTTSAdapter
from fari.adapters.http_transport import (
    DEFAULT_MAX_RETRIES,
    HttpRequestError,
    PersistentHttpsClient,
    QuotaExhaustedError,
    _sleep_cancellable,
)
from fari.adapters.openai_speech import OpenAISpeechAdapter


def _make_req(text: str, voice: str = "alloy") -> SynthesisRequest:
    seg = script.Segment(id="seg-0001", render_key="k1", text=text, speaker="narrator")
    return SynthesisRequest(segments=(seg,), voice=voice, lang="a")


def _make_cred(provider: str, secret: str = "sk-test-12345") -> credentials.ResolvedCredential:
    return credentials.ResolvedCredential(
        provider=provider,
        secret=secret,
        source=f"env:{provider.upper()}_API_KEY",
        fingerprint=credentials.fingerprint(secret),
        declared_tier="paid",
    )


def _start_server(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class _FakeConn:
    def __init__(self, steps):
        self._steps = steps
        self.timeout = 60.0
        self.sock = None

    def request(self, method, path, body=None, headers=None):
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        self._resp = step

    def getresponse(self):
        if isinstance(self._resp, BaseException):
            raise self._resp
        return self._resp

    def close(self):
        return None


class _FakeResp:
    def __init__(self, status: int, body: bytes | BaseException = b"", headers=None):
        self.status = status
        self._body = body
        self._headers = list((headers or {}).items())
        self.will_close = False
        self._closed = False

    def getheaders(self):
        return self._headers

    def read(self, amt=None):
        self._closed = True
        if isinstance(self._body, BaseException):
            raise self._body
        return self._body

    def isclosed(self):
        return self._closed


def test_stream_input_regular_file_returns_str_and_pipe_streams(tmp_path, monkeypatch):
    # Regular file stdin returns full str so pipeline enables the render window.
    staged = tmp_path / "overlay-compose.txt"
    staged.write_text("First sentence.\n\nSecond sentence.\n", encoding="utf-8")
    with staged.open("r", encoding="utf-8") as fh:
        monkeypatch.setattr(sys, "stdin", fh)
        result = cli.stream_input("-")
        assert isinstance(result, str)
        assert result == "First sentence.\n\nSecond sentence.\n"

    # Pipe stdin keeps streaming lazily.
    r_fd, w_fd = os.pipe()
    try:
        with os.fdopen(r_fd, "r", encoding="utf-8") as pipe_in:
            os.close(w_fd)
            w_fd = -1
            monkeypatch.setattr(sys, "stdin", pipe_in)
            result = cli.stream_input("-")
            assert not isinstance(result, str)
            assert isinstance(result, Iterator)
    finally:
        if w_fd >= 0:
            os.close(w_fd)

    # StringIO (no fileno) keeps streaming iterator behavior cleanly.
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\n"))
    result = cli.stream_input("-")
    assert not isinstance(result, str)
    assert isinstance(result, Iterator)


def test_regular_file_stdin_enables_concurrent_cloud_prefetch(tmp_path, monkeypatch):
    staged = tmp_path / "overlay.txt"
    staged.write_text(
        "First paragraph for prefetch testing.\n\n"
        "Second paragraph for prefetch testing.\n\n"
        "Third paragraph for prefetch testing.\n",
        encoding="utf-8",
    )
    orig = catalog.load_catalog()["openrouter:kokoro-82m"]
    cloud_spec = catalog.RouteSpec(**{**orig.__dict__, "chunk_chars": 40, "first_chunk_chars": 30})
    routes = {cloud_spec.route: cloud_spec}

    active_calls = 0
    peak_calls = 0
    lock = threading.Lock()
    two_in_flight = threading.Event()

    class ConcurrentFakeCloud:
        spec = cloud_spec
        route = cloud_spec.route
        sample_rate = 24000
        source = "cloud:openrouter"
        use_daemon = False

        def __init__(self):
            self.last_cost_usd = 0.0
            self.on_retry = None

        def identity(self):
            return {"engine": "fake", "model": cloud_spec.model, "voice": "v"}

        def privacy_claims(self):
            return {"training": "none", "retention": "zero"}

        def declared_tier(self):
            return "paid"

        def cost_basis(self):
            return "metered"

        def render_params(self):
            return {}

        def ping(self):
            return True

        @contextmanager
        def frames(self, request, cancel=None):
            nonlocal active_calls, peak_calls
            with lock:
                active_calls += 1
                peak_calls = max(peak_calls, active_calls)
                if active_calls >= 2:
                    two_in_flight.set()

            def _gen():
                nonlocal active_calls
                try:
                    two_in_flight.wait(timeout=1.5)
                    yield b"\x01\x00" * 24000
                finally:
                    with lock:
                        active_calls -= 1

            yield _gen()

    fake = ConcurrentFakeCloud()
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: fake)

    cfg = api.default_config()
    cfg["speech"]["route"] = cloud_spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3
    cfg["speech"]["local_fallback"] = False
    cfg["prep"]["enabled"] = False

    with staged.open("r", encoding="utf-8") as fh:
        monkeypatch.setattr(sys, "stdin", fh)
        source_text = cli.stream_input("-")
        assert isinstance(source_text, str)
        res = pipeline.speak(source_text, cfg, today=date(2026, 12, 20), route_catalog=routes)

    assert len(res.segments) >= 2
    assert peak_calls >= 2


@pytest.mark.parametrize(
    "err_factory",
    [
        lambda: TimeoutError("read timed out"),
        lambda: ssl.SSLError("EOF occurred in violation of protocol"),
        lambda: ConnectionResetError("connection reset by peer"),
    ],
)
def test_request_stream_retries_transient_errors_with_backoff(monkeypatch, err_factory):
    sleeps: list[float] = []
    retries: list[BaseException] = []
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    client = PersistentHttpsClient("https://example.test")
    steps = [err_factory(), err_factory(), _FakeResp(200, b"ok")]
    monkeypatch.setattr(client._pool, "_new_connection", lambda timeout: _FakeConn(steps))

    with client.request_stream(
        "POST",
        "/audio/speech",
        headers={},
        body=b"{}",
        on_retry=retries.append,
    ) as (head, resp):
        assert head.status == 200
        assert resp.read() == b"ok"

    assert len(retries) == 2
    assert sleeps == pytest.approx([0.4, 0.8])
    client.close()


def test_request_stream_stale_idle_retry_is_instant_and_separate(monkeypatch):
    sleeps: list[float] = []
    retries: list[BaseException] = []
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    client = PersistentHttpsClient("https://example.test")
    stale_conn = _FakeConn([http.client.RemoteDisconnected("stale keep-alive")])
    fresh_conn = _FakeConn([TimeoutError("slow"), _FakeResp(200, b"ok")])
    client._pool._idle.append(stale_conn)
    monkeypatch.setattr(client._pool, "_new_connection", lambda timeout: fresh_conn)

    with client.request_stream(
        "POST",
        "/audio/speech",
        headers={},
        body=b"{}",
        max_retries=1,
        on_retry=retries.append,
    ) as (head, resp):
        assert head.status == 200
        assert resp.read() == b"ok"

    # Stale idle reconnect used no sleep and did not consume the single retry budget.
    assert len(retries) == 1
    assert sleeps == pytest.approx([0.4])
    client.close()


@pytest.mark.parametrize(
    "status,body,expected_exc",
    [
        (401, b'{"error":{"message":"bad key"}}', HttpRequestError),
        (403, b'{"error":{"message":"forbidden"}}', HttpRequestError),
        (400, b'{"error":{"message":"API key not valid"}}', HttpRequestError),
        (404, b'{"error":{"message":"not found"}}', HttpRequestError),
        (410, b'{"error":{"message":"gone"}}', HttpRequestError),
        (402, b'{"error":{"message":"payment required"}}', policy.PrepayExhaustedError),
        (429, b'{"error":{"message":"insufficient_quota"}}', QuotaExhaustedError),
    ],
)
def test_request_stream_hard_failures_have_zero_retries(monkeypatch, status, body, expected_exc):
    sleeps: list[float] = []
    retries: list[BaseException] = []
    calls = 0
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    client = PersistentHttpsClient("https://example.test")

    def _new_conn(timeout):
        nonlocal calls
        calls += 1
        return _FakeConn([_FakeResp(status, body)])

    monkeypatch.setattr(client._pool, "_new_connection", _new_conn)

    with pytest.raises(expected_exc):
        with client.request_stream(
            "POST",
            "/audio/speech",
            headers={},
            body=b"{}",
            on_retry=retries.append,
        ):
            pass

    assert calls == 1
    assert retries == []
    assert sleeps == []
    client.close()


def test_request_stream_truncated_401_body_still_fails_without_retry(monkeypatch):
    sleeps: list[float] = []
    calls = 0
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    client = PersistentHttpsClient("https://example.test")

    def _new_conn(timeout):
        nonlocal calls
        calls += 1
        return _FakeConn([_FakeResp(401, http.client.IncompleteRead(b'{"error":"unauth'))])

    monkeypatch.setattr(client._pool, "_new_connection", _new_conn)

    with pytest.raises(HttpRequestError) as exc_info:
        with client.request_stream("POST", "/audio/speech", headers={}, body=b"{}"):
            pass

    assert exc_info.value.status == 401
    assert calls == 1
    assert sleeps == []
    client.close()


@pytest.mark.parametrize(
    "err",
    [
        PermissionError("denied"),
        ssl.SSLCertVerificationError("certificate verify failed"),
    ],
)
def test_request_stream_non_transient_errors_have_zero_retries(monkeypatch, err):
    sleeps: list[float] = []
    calls = 0
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    client = PersistentHttpsClient("https://example.test")

    def _new_conn(timeout):
        nonlocal calls
        calls += 1
        return _FakeConn([err])

    monkeypatch.setattr(client._pool, "_new_connection", _new_conn)

    with pytest.raises(type(err)):
        with client.request_stream("POST", "/audio/speech", headers={}, body=b"{}"):
            pass

    assert calls == 1
    assert sleeps == []
    client.close()


def test_sleep_cancellable_aborts_promptly():
    cancel = CancelToken()
    timer = threading.Timer(0.05, cancel.cancel)
    timer.start()
    start = time.monotonic()
    try:
        with pytest.raises(InterruptedError):
            _sleep_cancellable(5.0, cancel)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 1.0


def test_openai_adapter_retries_pre_audio_incomplete_read_but_not_midstream(monkeypatch):
    sleeps: list[float] = []
    retries: list[BaseException] = []
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    pcm = b"\x02\x00" * 1200
    state = {"mode": "pre_audio", "calls": 0}

    class CleanHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            state["calls"] += 1
            if state["mode"] == "pre_audio" and state["calls"] == 1:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", "4096")
                self.end_headers()
                self.close_connection = True
                return
            if state["mode"] == "mid_stream":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", "8192")
                self.end_headers()
                self.wfile.write(b"\x02\x00" * 200)
                self.wfile.flush()
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_server(CleanHandler)
    try:
        orig = catalog.load_catalog()["openrouter:kokoro-82m"]
        spec = catalog.RouteSpec(**{**orig.__dict__, "base_url": base_url})
        adapter = OpenAISpeechAdapter(
            spec,
            _make_cred("openrouter"),
            zdr=True,
            zdr_fetcher=lambda *a, **k: {"data": [{"model_id": spec.model}]},
        )
        adapter.on_retry = retries.append
        req = _make_req("Hello retry.")

        # Pre-audio truncation retries cleanly and returns complete PCM.
        with adapter.frames(req) as stream:
            assert b"".join(stream) == pcm
        assert state["calls"] == 2
        assert len(retries) == 1
        assert sleeps == pytest.approx([0.4])

        # Mid-stream truncation after PCM bytes does NOT retry.
        state["mode"] = "mid_stream"
        state["calls"] = 0
        retries.clear()
        sleeps.clear()
        got: list[bytes] = []
        with pytest.raises((http.client.HTTPException, OSError)):
            with adapter.frames(req) as stream:
                for frame in stream:
                    got.append(frame)
        assert b"".join(got) == b"\x02\x00" * 200
        assert state["calls"] == 1
        assert retries == []
        assert sleeps == []
    finally:
        server.shutdown()
        server.server_close()


def test_elevenlabs_adapter_retries_pre_audio_incomplete_read(monkeypatch):
    sleeps: list[float] = []
    retries: list[BaseException] = []
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    pcm = b"\x03\x00" * 800
    calls = {"n": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            calls["n"] += 1
            if calls["n"] == 1:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", "4096")
                self.end_headers()
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_server(Handler)
    try:
        orig = next(s for s in catalog.load_catalog().values() if s.provider == "elevenlabs")
        spec = catalog.RouteSpec(**{**orig.__dict__, "base_url": base_url})
        adapter = ElevenLabsAdapter(spec, _make_cred("elevenlabs"), caps_path=None)
        adapter.on_retry = retries.append
        with adapter.frames(_make_req("Hello ElevenLabs.")) as stream:
            assert b"".join(stream) == pcm
        assert calls["n"] == 2
        assert len(retries) == 1
        assert sleeps == pytest.approx([0.4])
    finally:
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_adapter_retries_pre_audio_sse_incomplete_read(monkeypatch):
    sleeps: list[float] = []
    retries: list[BaseException] = []
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    pcm = struct.pack("<h", 42) * 480
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/l16;rate=24000",
                                "data": base64.b64encode(pcm).decode("ascii"),
                            }
                        }
                    ]
                }
            }
        ]
    }
    sse_bytes = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
    calls = {"n": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            calls["n"] += 1
            if calls["n"] == 1:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", "4096")
                self.end_headers()
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse_bytes)))
            self.end_headers()
            self.wfile.write(sse_bytes)

    server, base_url = _start_server(Handler)
    try:
        orig = next(s for s in catalog.load_catalog().values() if s.provider == "gemini")
        spec = catalog.RouteSpec(**{**orig.__dict__, "base_url": base_url})
        adapter = GeminiTTSAdapter(spec, _make_cred("gemini"))
        adapter.on_retry = retries.append
        with adapter.frames(_make_req("Hello Gemini.", voice="Kore")) as stream:
            assert b"".join(stream) == pcm
        assert calls["n"] == 2
        assert len(retries) == 1
        assert sleeps == pytest.approx([0.4])
    finally:
        adapter.close()
        server.shutdown()
        server.server_close()


def test_persistent_transient_failure_warms_kokoro_and_falls_back(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(http_transport, "_sleep_cancellable", lambda d, c: sleeps.append(d))

    calls = {"n": 0}
    pinged = threading.Event()

    class Always503Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            calls["n"] += 1
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"transient overload"}}')

    server, base_url = _start_server(Always503Handler)
    try:
        orig = catalog.load_catalog()["openrouter:kokoro-82m"]
        cloud_spec = catalog.RouteSpec(**{**orig.__dict__, "base_url": base_url})
        local_spec = catalog.load_catalog()["local:kokoro"]
        routes = {cloud_spec.route: cloud_spec, local_spec.route: local_spec}

        class _FakeKokoro:
            spec = local_spec
            route = local_spec.route
            sample_rate = 24000
            source = "daemon"
            use_daemon = True

            def __init__(self):
                self.last_cost_usd = 0.0

            def identity(self):
                return {"engine": "kokoro", "model": local_spec.model, "voice": "v"}

            def privacy_claims(self):
                return {"training": "none", "retention": "zero"}

            def declared_tier(self):
                return "local"

            def cost_basis(self):
                return "free"

            def render_params(self):
                return {}

            def ping(self):
                pinged.set()
                return True

            @contextmanager
            def frames(self, request, cancel=None):
                yield iter([b"\x01\x00" * 2400])

        kokoro_fake = _FakeKokoro()

        def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
            if cfg["speech"]["route"] == "local:kokoro":
                return kokoro_fake
            return OpenAISpeechAdapter(
                cloud_spec,
                _make_cred("openrouter"),
                zdr=True,
                zdr_fetcher=lambda *a, **k: {"data": [{"model_id": cloud_spec.model}]},
            )

        monkeypatch.setattr(adapters, "resolve", _resolve)
        cfg = api.default_config()
        cfg["speech"]["route"] = cloud_spec.route
        cfg["speech"]["local_fallback"] = True
        cfg["speech"]["play"] = False
        cfg["daemon"]["enabled"] = True
        cfg["daemon"]["idle_timeout"] = 60.0

        res = pipeline.speak(
            "Fallback after bounded retries.",
            cfg,
            today=date(2026, 12, 20),
            route_catalog=routes,
        )
        assert calls["n"] == DEFAULT_MAX_RETRIES + 1
        assert sleeps == pytest.approx([0.4, 0.8])
        assert pinged.wait(timeout=2.0)
        assert [s.route for s in res.segments] == ["local:kokoro"]
    finally:
        server.shutdown()
        server.server_close()
