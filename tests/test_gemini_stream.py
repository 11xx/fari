"""Tests for streaming Gemini TTS over :streamGenerateContent?alt=sse."""

from __future__ import annotations

import base64
import http.server
import json
import socket
import struct
import threading
import time
from datetime import date
from typing import Any

import pytest

from fari import adapters, api, catalog, credentials, pipeline, policy, script, status as status_mod
from fari.adapters.contract import CancelToken, SynthesisRequest
from fari.adapters.gemini import GeminiTTSAdapter
from fari.adapters.http_transport import (
    HttpRequestError,
    PersistentHttpsClient,
    QuotaExhaustedError,
    RateLimitError,
)


class _CountingThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_cls):
        self.count_lock = threading.Lock()
        self.connections_accepted = 0
        self.requests_handled = 0
        super().__init__(server_address, handler_cls)

    def get_request(self):
        sock, addr = super().get_request()
        with self.count_lock:
            self.connections_accepted += 1
        return sock, addr


def _start_sse_server(handler_cls):
    server = _CountingThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1beta"


def _write_chunk(wfile, payload: bytes) -> None:
    wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
    wfile.flush()


def _sse_event(obj: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode("utf-8")


def _audio_event(
    data: bytes,
    *,
    mime_type: str = "audio/l16; rate=24000; channels=1",
    prompt_tokens: int | None = None,
    candidate_tokens: int | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": base64.b64encode(data).decode("ascii"),
                            }
                        }
                    ]
                }
            }
        ]
    }
    if prompt_tokens is not None or candidate_tokens is not None:
        usage: dict[str, int] = {}
        if prompt_tokens is not None:
            usage["promptTokenCount"] = prompt_tokens
        if candidate_tokens is not None:
            usage["candidatesTokenCount"] = candidate_tokens
        event["usageMetadata"] = usage
    return event


def _wav(
    pcm: bytes,
    *,
    channels: int = 1,
    bits: int = 16,
    rate: int = 24000,
    extra: bytes = b"",
    data_size_override: int | None = None,
) -> bytes:
    block = channels * bits // 8
    fmt = (
        (1).to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + rate.to_bytes(4, "little")
        + (rate * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + bits.to_bytes(2, "little")
    )
    declared_size = len(pcm) if data_size_override is None else data_size_override
    chunks = b"fmt " + len(fmt).to_bytes(4, "little") + fmt + extra
    chunks += b"data" + declared_size.to_bytes(4, "little") + pcm
    return b"RIFF" + (4 + len(chunks)).to_bytes(4, "little") + b"WAVE" + chunks


def _make_adapter(
    base_url: str,
    *,
    route_id: str = "gemini:gemini-3.8-flash-lite-tts",
    voice: str = "Kore",
    style: str = "",
    cast: dict[str, dict[str, Any]] | None = None,
    timeout: float = 10.0,
) -> GeminiTTSAdapter:
    spec = catalog.load_catalog()[route_id]
    local_spec = catalog.RouteSpec(**{**spec.__dict__, "base_url": base_url})
    cred = credentials.ResolvedCredential(
        provider="gemini",
        secret="gm-test-secret",
        source="env:GEMINI_API_KEY",
        fingerprint=credentials.fingerprint("gm-test-secret"),
        declared_tier="paid",
    )
    return GeminiTTSAdapter(
        local_spec,
        cred,
        voice=voice,
        style=style,
        cast=cast,
        timeout=timeout,
    )


def _seg(n: int, text: str, speaker: str = "narrator", style: str = "") -> script.Segment:
    return script.Segment(
        id=f"seg-{n:04d}",
        render_key=f"k{n}",
        text=text,
        speaker=speaker,
        style=style,
    )


def test_gemini_sse_yields_frames_incrementally_before_stream_ends():
    part1 = struct.pack("<h", 111) * 720  # 1440 bytes (30 ms at 24 kHz)
    part2 = struct.pack("<h", 222) * 1920  # 3840 bytes (80 ms at 24 kHz)
    release_part2 = threading.Event()
    part2_sent = threading.Event()
    received_req: list[tuple[str, str | None, str | None, dict[str, Any]]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_req.append(
                (
                    self.path,
                    self.headers.get("x-goog-api-key"),
                    self.headers.get("Accept"),
                    body,
                )
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(self.wfile, b": keep-alive\n\n")
            _write_chunk(
                self.wfile,
                _sse_event(_audio_event(part1, prompt_tokens=18, candidate_tokens=2)),
            )
            assert release_part2.wait(timeout=3.0), "client never received part 1 before EOF"
            _write_chunk(
                self.wfile,
                _sse_event(_audio_event(part2, prompt_tokens=18, candidate_tokens=10)),
            )
            _write_chunk(
                self.wfile,
                _sse_event(
                    {
                        "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 18, "candidatesTokenCount": 143},
                    }
                ),
            )
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            part2_sent.set()

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(base_url)
    try:
        req = SynthesisRequest(segments=(_seg(1, "Harbour light."),), voice="Kore", lang="a")
        collected: list[bytes] = []
        with adapter.frames(req) as stream:
            first_frame = next(stream)
            assert first_frame == part1
            assert not part2_sent.is_set(), "first frame arrived only after stream ended"
            collected.append(first_frame)
            release_part2.set()
            for frame in stream:
                collected.append(frame)

        assert b"".join(collected) == part1 + part2
        assert received_req[0][0] == "/v1beta/models/gemini-3.8-flash-lite-tts:streamGenerateContent?alt=sse"
        assert received_req[0][1] == "gm-test-secret"
        assert received_req[0][2] == "text/event-stream"
        assert adapter.last_usage["input_tokens"] == 18
        assert adapter.last_usage["output_tokens"] == 143
        assert adapter.last_usage["audio_seconds"] == pytest.approx(
            len(part1 + part2) / (24000 * 2), abs=1e-3
        )
        assert adapter.last_cost_usd is not None and adapter.last_cost_usd > 0
    finally:
        release_part2.set()
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_sse_strips_wav_header_per_part():
    pcm1 = struct.pack("<h", 321) * 600
    pcm2 = struct.pack("<h", -456) * 800
    odd_chunk = b"LIST" + (3).to_bytes(4, "little") + b"abc" + b"\x00"
    wav1 = _wav(pcm1, extra=odd_chunk)
    wav2 = _wav(pcm2, data_size_override=0xFFFFFFFF)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(self.wfile, _sse_event(_audio_event(wav1, mime_type="audio/wav")))
            _write_chunk(self.wfile, _sse_event(_audio_event(wav2, mime_type="audio/wav")))
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(base_url)
    try:
        req = SynthesisRequest(segments=(_seg(1, "Strip WAV per part."),), voice="Kore", lang="a")
        with adapter.frames(req) as stream:
            output = b"".join(stream)
        assert output == pcm1 + pcm2
        assert b"RIFF" not in output
        assert b"WAVE" not in output
    finally:
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_sse_preserves_multispeaker_request_body():
    received_bodies: list[dict[str, Any]] = []
    pcm = struct.pack("<h", 77) * 2400

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received_bodies.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(
                self.wfile,
                _sse_event(_audio_event(pcm, prompt_tokens=25, candidate_tokens=64)),
            )
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(
        base_url,
        voice="Kore",
        style="warm narrator",
        cast={"Alice": {"voices": {"gemini": "Leda"}}, "Bob": {"voices": {"gemini": "Puck"}}},
    )
    try:
        req = SynthesisRequest(
            segments=(
                _seg(1, "Hello Bob.", speaker="Alice", style="calm"),
                _seg(2, "Hi Alice.", speaker="Bob"),
            ),
            voice="Kore",
            lang="a",
            style="warm narrator",
        )
        expected = adapter.build_payload(req)
        with adapter.frames(req) as stream:
            assert b"".join(stream) == pcm

        assert received_bodies == [expected]
        speech_cfg = received_bodies[0]["generationConfig"]["speechConfig"]
        assert speech_cfg == {
            "multiSpeakerVoiceConfig": {
                "speakerVoiceConfigs": [
                    {"speaker": "Alice", "voiceConfig": {"voice": "Leda"}},
                    {"speaker": "Bob", "voiceConfig": {"voice": "Puck"}},
                ]
            }
        }
        assert received_bodies[0]["contents"][0]["parts"] == [
            {"text": "Hello Bob.", "speechMetadata": {"speaker": "Alice", "style": "warm narrator; calm"}},
            {"text": "Hi Alice.", "speechMetadata": {"speaker": "Bob", "style": "warm narrator"}},
        ]
    finally:
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_sse_cancel_mid_stream_closes_socket():
    part1 = struct.pack("<h", 42) * 720
    client_got_first = threading.Event()
    server_saw_close = threading.Event()
    release_server = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(self.wfile, _sse_event(_audio_event(part1)))
            # Hold the stream open until the client cancels and closes the socket.
            self.connection.settimeout(0.05)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not release_server.is_set():
                try:
                    data = self.connection.recv(1)
                    if data == b"":
                        server_saw_close.set()
                        return
                except socket.timeout:
                    pass
                except OSError:
                    server_saw_close.set()
                    return

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(base_url, timeout=10.0)
    token = CancelToken()
    try:
        req = SynthesisRequest(segments=(_seg(1, "Cancel mid stream."),), voice="Kore", lang="a")

        def _cancel_shortly() -> None:
            assert client_got_first.wait(timeout=3.0)
            time.sleep(0.03)
            token.cancel()

        canceller = threading.Thread(target=_cancel_shortly, daemon=True)
        canceller.start()

        t0 = time.monotonic()
        got_frames: list[bytes] = []
        try:
            with adapter.frames(req, cancel=token) as stream:
                for frame in stream:
                    got_frames.append(frame)
                    client_got_first.set()
        except InterruptedError:
            pass
        elapsed = time.monotonic() - t0
        canceller.join(timeout=2.0)

        assert got_frames == [part1]
        assert elapsed < 1.5
        assert server_saw_close.wait(timeout=2.0), "server did not observe closed socket on cancel"
    finally:
        release_server.set()
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_sse_early_exit_closes_socket_without_pooling():
    part1 = struct.pack("<h", 42) * 720
    server_saw_close = threading.Event()
    release_server = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(self.wfile, _sse_event(_audio_event(part1)))
            self.connection.settimeout(0.05)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not release_server.is_set():
                try:
                    data = self.connection.recv(1)
                    if data == b"":
                        server_saw_close.set()
                        return
                except socket.timeout:
                    pass
                except OSError:
                    server_saw_close.set()
                    return

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(base_url, timeout=10.0)
    try:
        req = SynthesisRequest(segments=(_seg(1, "Break early."),), voice="Kore", lang="a")
        with adapter.frames(req) as stream:
            first = next(stream)
            assert first == part1
        assert server_saw_close.wait(timeout=2.0), "server did not observe closed socket on early exit"
    finally:
        release_server.set()
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_sse_errors_map_as_before(monkeypatch):
    mode: dict[str, Any] = {"kind": "400"}
    attempts: dict[str, int] = {"count": 0}
    pcm = struct.pack("<h", 99) * 480

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            attempts["count"] += 1
            kind = mode["kind"]
            if kind == "400":
                blob = json.dumps(
                    {"error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT"}}
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            elif kind == "402":
                blob = json.dumps({"error": {"code": 402, "message": "Billing required"}}).encode("utf-8")
                self.send_response(402)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            elif kind == "429_quota":
                blob = json.dumps(
                    {
                        "error": {
                            "code": 429,
                            "message": "You exceeded your current quota, check billing.",
                            "status": "RESOURCE_EXHAUSTED",
                        }
                    }
                ).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            elif kind == "429_rate_once":
                if attempts["count"] == 1:
                    blob = json.dumps(
                        {
                            "error": {
                                "code": 429,
                                "message": "Rate limit exceeded, too many requests per minute.",
                                "status": "RESOURCE_EXHAUSTED",
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Retry-After", "0.01")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    _write_chunk(self.wfile, _sse_event(_audio_event(pcm)))
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            elif kind == "503":
                blob = json.dumps({"error": {"code": 503, "message": "Service unavailable"}}).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            elif kind == "in_stream_error":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                _write_chunk(
                    self.wfile,
                    _sse_event(
                        {
                            "error": {
                                "code": 429,
                                "message": "Daily quota exhausted",
                                "status": "RESOURCE_EXHAUSTED",
                            }
                        }
                    ),
                )
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(base_url)
    req = SynthesisRequest(segments=(_seg(1, "Error checks."),), voice="Kore", lang="a")
    try:
        # 400: non-retriable HttpRequestError with route attached.
        attempts["count"] = 0
        mode["kind"] = "400"
        with pytest.raises(HttpRequestError) as exc_400:
            with adapter.frames(req) as stream:
                list(stream)
        assert exc_400.value.status == 400
        assert exc_400.value.retriable is False
        assert exc_400.value.route == "gemini:gemini-3.8-flash-lite-tts"
        assert attempts["count"] == 1

        # 402: PrepayExhaustedError with zero retries.
        attempts["count"] = 0
        mode["kind"] = "402"
        with pytest.raises(policy.PrepayExhaustedError):
            with adapter.frames(req) as stream:
                list(stream)
        assert attempts["count"] == 1

        # 429 quota: QuotaExhaustedError with zero retries and route attached.
        attempts["count"] = 0
        mode["kind"] = "429_quota"
        with pytest.raises(QuotaExhaustedError) as exc_quota:
            with adapter.frames(req) as stream:
                list(stream)
        assert exc_quota.value.route == "gemini:gemini-3.8-flash-lite-tts"
        assert attempts["count"] == 1

        # 429 rate limit: retries once and succeeds.
        attempts["count"] = 0
        mode["kind"] = "429_rate_once"
        retried: list[BaseException] = []
        adapter.on_retry = retried.append
        with adapter.frames(req) as stream:
            assert b"".join(stream) == pcm
        assert attempts["count"] == 2
        assert len(retried) == 1 and isinstance(retried[0], RateLimitError)

        # 503: retries twice then raises retriable HttpRequestError with route attached.
        monkeypatch.setattr("fari.adapters.http_transport._sleep_cancellable", lambda *a, **k: None)
        attempts["count"] = 0
        mode["kind"] = "503"
        with pytest.raises(HttpRequestError) as exc_503:
            with adapter.frames(req) as stream:
                list(stream)
        assert exc_503.value.status == 503
        assert exc_503.value.retriable is True
        assert exc_503.value.route == "gemini:gemini-3.8-flash-lite-tts"
        assert attempts["count"] == 3

        # In-stream SSE JSON error maps through classify_error with route attached.
        attempts["count"] = 0
        mode["kind"] = "in_stream_error"
        with pytest.raises(QuotaExhaustedError) as exc_stream:
            with adapter.frames(req) as stream:
                list(stream)
        assert exc_stream.value.route == "gemini:gemini-3.8-flash-lite-tts"
    finally:
        adapter.close()
        server.shutdown()
        server.server_close()


def test_gemini_sse_reuses_pooled_connection_and_preconnect():
    pcm = struct.pack("<h", 55) * 480

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            with self.server.count_lock:  # type: ignore[attr-defined]
                self.server.requests_handled += 1  # type: ignore[attr-defined]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(self.wfile, _sse_event(_audio_event(pcm)))
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    server, base_url = _start_sse_server(Handler)
    adapter = _make_adapter(base_url)
    req = SynthesisRequest(segments=(_seg(1, "Keep alive check."),), voice="Kore", lang="a")
    try:
        assert adapter.preconnect() is True
        with adapter.frames(req) as s1:
            assert b"".join(s1) == pcm
        with adapter.frames(req) as s2:
            assert b"".join(s2) == pcm
        assert server.requests_handled == 2
        assert server.connections_accepted == 1
    finally:
        adapter.close()
        server.shutdown()
        server.server_close()


def test_pipeline_emits_first_audio_before_gemini_sse_chunk_completes(tmp_path, monkeypatch):
    part1 = struct.pack("<h", 120) * 12000  # 0.5 s
    part2 = struct.pack("<h", 240) * 24000  # 1.0 s
    first_audio_seen = threading.Event()
    part2_released = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunk(
                self.wfile,
                _sse_event(_audio_event(part1, prompt_tokens=12, candidate_tokens=16)),
            )
            assert first_audio_seen.wait(timeout=3.0), "pipeline did not emit first_audio before SSE EOF"
            part2_released.set()
            _write_chunk(
                self.wfile,
                _sse_event(_audio_event(part2, prompt_tokens=12, candidate_tokens=48)),
            )
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    server, base_url = _start_sse_server(Handler)
    try:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-paid")

        route_id = "gemini:gemini-3.8-flash-lite-tts"
        spec = catalog.RouteSpec(
            route=route_id,
            adapter="gemini",
            provider="gemini",
            base_url=base_url,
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
        events: list[dict[str, Any]] = []

        def _sink(ev: dict[str, Any]) -> None:
            events.append(ev)
            if ev.get("event") == "first_audio":
                assert not part2_released.is_set()
                first_audio_seen.set()

        cfg = api.default_config()
        cfg["speech"]["route"] = route_id
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["max_in_flight"] = 3
        cfg["prep"]["enabled"] = False
        cfg["library"]["keep"] = "nothing"

        res = pipeline.speak(
            "Streaming first audio arrives early.",
            cfg,
            route_catalog={route_id: spec},
            status=status_mod.StatusEmitter(sink=_sink),
        )
        assert first_audio_seen.is_set()
        assert part2_released.is_set()
        assert res.audio_seconds == pytest.approx(1.5, abs=0.02)
        assert res.timings.first_audio is not None
        assert res.timings.completed is not None
        assert res.timings.first_audio <= res.timings.completed
    finally:
        first_audio_seen.set()
        server.shutdown()
        server.server_close()
