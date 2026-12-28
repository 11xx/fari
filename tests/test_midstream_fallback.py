"""Tests for mid-stream fallback across the render window and sequential paths."""

from __future__ import annotations

import array
import json
import struct
import threading
import time
import wave
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import (
    adapters,
    api,
    catalog,
    pipeline,
    prep,
    status as status_mod,
    telemetry,
    usage,
)
from fari.adapters.http_transport import HttpRequestError, RateLimitError

TEST_DATE = date(2026, 12, 18)


def _make_cloud_spec(
    route: str,
    *,
    provider: str = "openrouter",
    sample_rate: int = 24000,
    standard_price: float = 0.00001,
    chunk_chars: int = 45,
    first_chunk_chars: int = 45,
    default_voice: str = "Kore",
    voices: tuple[str, ...] = ("Kore", "Puck"),
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="openai_speech",
        provider=provider,
        model=f"{provider}/model",
        base_url="https://example.invalid/v1",
        auth_host="example.invalid",
        env_vars=("TEST_API_KEY",),
        sample_rate=sample_rate,
        max_chars=4000,
        chunk_chars=chunk_chars,
        first_chunk_chars=first_chunk_chars,
        chars_per_second=15.0,
        price_unit="per_char",
        standard_price=standard_price,
        price_observed_on=TEST_DATE,
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=TEST_DATE,
        ),
        default_voice=default_voice,
        voices=voices,
    )


def _local_spec() -> catalog.RouteSpec:
    return catalog.load_catalog()["local:kokoro"]


def _three_chunks() -> str:
    return (
        "Chunk 1 opens the reading cleanly.\n\n"
        "Chunk 2 carries the interrupted sentence.\n\n"
        "Chunk 3 finishes the reading cleanly."
    )


def _chunk_num(text: str) -> int:
    head = text.strip().split()
    for idx, tok in enumerate(head):
        if tok == "Chunk" and idx + 1 < len(head):
            return int(head[idx + 1])
    return 1


def _pcm_constant(value: int, samples: int) -> bytes:
    return struct.pack("<h", value) * samples


def _read_wav_samples(path: Path) -> tuple[int, list[int]]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = array.array("h")
    arr.frombytes(raw)
    return rate, list(arr)


def _read_timeline(run_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (run_path / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _StreamingFakeAdapter:
    """Fake streaming adapter that yields PCM frames and can raise mid-stream."""

    def __init__(
        self,
        spec: catalog.RouteSpec,
        *,
        is_local: bool = False,
        source: str = "cloud:stream-fake",
        sample_value_by_chunk: dict[int, int] | None = None,
        duration_seconds: float = 1.0,
        midstream_failures: dict[int, tuple[list[bytes], BaseException, float | None]] | None = None,
        wait_before_raise: dict[int, threading.Event] | None = None,
        block_until_cancel: set[int] | None = None,
        cost_by_chunk: dict[int, float | None] | None = None,
    ) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = spec.default_voice or "Kore"
        self.source = source
        self.is_local = is_local
        self.use_daemon = False
        self.sample_value_by_chunk = dict(sample_value_by_chunk or {})
        self.duration_seconds = duration_seconds
        self.midstream_failures = dict(midstream_failures or {})
        self.wait_before_raise = dict(wait_before_raise or {})
        self.block_until_cancel = set(block_until_cancel or ())
        self.cost_by_chunk = dict(cost_by_chunk or {})
        self._tls = threading.local()
        self._last_cost_usd: float | None = None
        self._lock = threading.Lock()
        self.calls: list[int] = []
        self.call_texts: list[str] = []
        self.cancelled_chunks: list[int] = []

    @property
    def last_cost_usd(self) -> float | None:
        return getattr(self._tls, "last_cost_usd", self._last_cost_usd)

    @last_cost_usd.setter
    def last_cost_usd(self, value: float | None) -> None:
        self._tls.last_cost_usd = value
        self._last_cost_usd = value

    def identity(self) -> dict[str, Any]:
        return {
            "engine": "fake-stream",
            "route": self.route,
            "model": self.spec.model,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
        }

    def privacy_claims(self) -> dict[str, Any]:
        return self.spec.privacy.as_dict()

    def declared_tier(self) -> str:
        return "local" if self.is_local else "paid"

    def cost_basis(self) -> str:
        return "local" if self.is_local else "metered"

    def render_params(self) -> dict[str, Any]:
        return {}

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return

    @contextmanager
    def frames(self, request, cancel=None):
        idx = _chunk_num(request.text)
        with self._lock:
            self.calls.append(idx)
            self.call_texts.append(request.text)
        self.last_cost_usd = None

        def _gen():
            if idx in self.block_until_cancel:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if cancel is not None and cancel.is_cancelled:
                        with self._lock:
                            self.cancelled_chunks.append(idx)
                        raise InterruptedError("cancelled")
                    time.sleep(0.01)
                raise AssertionError(f"chunk {idx} was never cancelled")

            if idx in self.midstream_failures:
                partial_frames, exc, partial_cost = self.midstream_failures[idx]
                gate = self.wait_before_raise.get(idx)
                for pos, frame in enumerate(partial_frames):
                    if cancel is not None and cancel.is_cancelled:
                        raise InterruptedError("cancelled")
                    yield frame
                    if pos == 0 and gate is not None:
                        assert gate.wait(timeout=3.0), f"chunk {idx} never started streaming"
                self.last_cost_usd = partial_cost
                raise exc

            val = self.sample_value_by_chunk.get(idx, 100 * idx)
            samples = max(1, int(round(self.duration_seconds * self.sample_rate)))
            pcm = _pcm_constant(val, samples)
            mid = (len(pcm) // 2) & ~1
            yield pcm[:mid]
            yield pcm[mid:]
            if idx in self.cost_by_chunk:
                self.last_cost_usd = self.cost_by_chunk[idx]

        yield _gen()


def test_window_midstream_availability_failure_keeps_audio_marks_partial_and_repeats_on_fallback(
    monkeypatch,
):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-lite-tts", provider="gemini")
    fallback_spec = _make_cloud_spec(
        "openai:gpt-4o-mini-tts",
        provider="openai",
        default_voice="coral",
        voices=("coral",),
    )
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }

    chunk2_started = threading.Event()
    partial_frame_1 = _pcm_constant(222, 6000)  # 0.25 s
    partial_frame_2 = _pcm_constant(222, 6000)  # 0.25 s -> 0.50 s total before drop

    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        sample_value_by_chunk={1: 111},
        duration_seconds=1.0,
        midstream_failures={
            2: ([partial_frame_1, partial_frame_2], ConnectionError("mid-stream reset"), 0.003),
        },
        wait_before_raise={2: chunk2_started},
        block_until_cancel={3},
        cost_by_chunk={1: 0.005},
    )
    fallback_ad = _StreamingFakeAdapter(
        fallback_spec,
        sample_value_by_chunk={2: 333, 3: 444},
        duration_seconds=1.0,
        cost_by_chunk={2: 0.004, 3: 0.004},
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            return primary_ad
        if route == fallback_spec.route:
            return fallback_ad
        raise AssertionError(f"unexpected route {route}")

    monkeypatch.setattr(adapters, "resolve", _resolve)

    status_events: list[dict[str, Any]] = []

    def _sink(ev: dict[str, Any]) -> None:
        status_events.append(ev)
        if ev.get("event") == "text" and ev.get("index") == 2:
            chunk2_started.set()

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    res = pipeline.speak(
        _three_chunks(),
        cfg,
        today=TEST_DATE,
        route_catalog=routes,
        status=status_mod.StatusEmitter(sink=_sink),
    )

    # Order and audio continuity: chunk 1 (primary) + chunk 2 partial (primary) + chunk 2 (fallback) + chunk 3 (fallback).
    assert fallback_ad.calls == [2, 3]
    assert res.run_path is not None
    rate, samples = _read_wav_samples(res.run_path / "audio.wav")
    assert rate == 24000
    assert len(samples) == 98400  # 3.5 s of audio plus one 0.6 s gap.
    assert samples[0] == 111 and samples[23999] == 111
    assert samples[24000] == 222 and samples[35999] == 222
    assert samples[36000] == 333 and samples[59999] == 333
    assert samples[60000:74400] == [0] * 14400
    assert samples[74400] == 444 and samples[98399] == 444
    assert res.audio_seconds == pytest.approx(4.1, abs=0.01)

    # Only the last two amplitudes clear the silence floor.
    timeline_rows = _read_timeline(res.run_path)
    assert len(timeline_rows) == 4
    assert [(r["segment_id"], r["route"], r["start_sample"], r["end_sample"], r.get("partial", False)) for r in timeline_rows] == [
        ("seg-0001", primary_spec.route, 0, 24000, False),
        ("seg-0002", primary_spec.route, 24000, 36000, True),
        ("seg-0002", fallback_spec.route, 36000, 60000, False),
        ("seg-0003", fallback_spec.route, 74400, 98400, False),
    ]
    assert "partial" not in timeline_rows[0]
    assert timeline_rows[1]["partial"] is True
    assert "partial" not in timeline_rows[2]
    assert [e.partial for e in res.timeline] == [False, True, False, False]

    # Segments, speech.txt, and text status events have no duplicates for the repeated chunk.
    assert [(s.id, s.route) for s in res.segments] == [
        ("seg-0001", primary_spec.route),
        ("seg-0002", fallback_spec.route),
        ("seg-0003", fallback_spec.route),
    ]
    assert res.speech.count("Chunk 2 carries the interrupted sentence.") == 1
    text_events = [e for e in status_events if e["event"] == "text"]
    assert [e["index"] for e in text_events] == [1, 2, 3]

    # Notice text and S4b short form.
    expected_notice = "Voice failed mid-sentence, repeating on GPT-4o mini"
    assert expected_notice in res.notices
    notice_evs = [e for e in status_events if e["event"] == "notice"]
    assert len(notice_evs) == 1
    assert notice_evs[0]["route"] == fallback_spec.route
    assert notice_evs[0]["from_route"] == primary_spec.route
    assert notice_evs[0]["chunk_index"] == 2
    assert notice_evs[0]["message"] == expected_notice
    assert notice_evs[0]["short"] == "Network error, repeating on GPT-4o mini"
    assert "reason" not in notice_evs[0]

    # Telemetry and manifest preserve the underlying reason.
    fb_events = [e for e in telemetry.read_events() if e.get("event") == "speech_fallback"]
    assert len(fb_events) == 1
    assert fb_events[0]["reason"] == "network error"
    assert fb_events[0]["chunk_index"] == 2

    # In-flight chunk 3 on primary was cancelled.
    deadline = time.monotonic() + 1.0
    while 3 not in primary_ad.cancelled_chunks and time.monotonic() < deadline:
        time.sleep(0.01)
    assert 3 in primary_ad.cancelled_chunks

    # Partial cost settled on primary (0.005 + 0.003) and re-issue + remainder settled on fallback (0.004 + 0.004).
    synth_receipts = {r["route"]: r for r in usage.read_all() if r["stage"] == "synth"}
    assert synth_receipts[primary_spec.route]["actual_usd"] == pytest.approx(0.008)
    assert synth_receipts[fallback_spec.route]["actual_usd"] == pytest.approx(0.008)


def test_window_fast_midstream_failure_falls_back_to_kokoro_sequentially(monkeypatch):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-lite-tts", provider="gemini")
    local_spec = _local_spec()
    routes = {primary_spec.route: primary_spec, local_spec.route: local_spec}

    partial_frames = [_pcm_constant(150, 4800), _pcm_constant(150, 4800)]  # 0.4 s
    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        midstream_failures={
            1: (partial_frames, HttpRequestError(503, "HTTP 503: stream aborted", retriable=True), 0.002),
        },
        block_until_cancel={2, 3},
    )
    local_ad = _StreamingFakeAdapter(
        local_spec,
        is_local=True,
        source="daemon",
        sample_value_by_chunk={1: 501, 2: 502, 3: 503},
        duration_seconds=1.0,
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == primary_spec.route:
            return primary_ad
        return local_ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    status_events: list[dict[str, Any]] = []
    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    res = pipeline.speak(
        _three_chunks(),
        cfg,
        today=TEST_DATE,
        route_catalog=routes,
        status=status_mod.StatusEmitter(sink=status_events.append),
    )

    assert local_ad.calls == [1, 2, 3]
    assert res.run_path is not None
    _, samples = _read_wav_samples(res.run_path / "audio.wav")
    assert len(samples) == 9600 + 24000 * 3 + 14400 * 2
    assert samples[0] == 150 and samples[9599] == 150
    assert samples[9600] == 501 and samples[33599] == 501
    assert samples[33600:48000] == [0] * 14400
    assert samples[48000] == 502 and samples[71999] == 502
    assert samples[72000:86400] == [0] * 14400
    assert samples[86400] == 503 and samples[-1] == 503

    timeline_rows = _read_timeline(res.run_path)
    assert [(r["segment_id"], r["route"], r["start_sample"], r["end_sample"], r.get("partial", False)) for r in timeline_rows] == [
        ("seg-0001", primary_spec.route, 0, 9600, True),
        ("seg-0001", "local:kokoro", 9600, 33600, False),
        ("seg-0002", "local:kokoro", 48000, 72000, False),
        ("seg-0003", "local:kokoro", 86400, 110400, False),
    ]
    assert "Voice failed mid-sentence, repeating on Kokoro" in res.notices
    notice_evs = [e for e in status_events if e["event"] == "notice"]
    assert len(notice_evs) == 1
    assert notice_evs[0]["message"] == "Voice failed mid-sentence, repeating on Kokoro"
    assert notice_evs[0]["short"] == "Voice failed, repeating on Kokoro"

    synth_receipts = {r["route"]: r for r in usage.read_all() if r["stage"] == "synth"}
    assert synth_receipts[primary_spec.route]["actual_usd"] == pytest.approx(0.002)


def test_sequential_midstream_availability_failure_keeps_audio_resamples_and_repeats(monkeypatch):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-tts", provider="gemini", sample_rate=24000)
    fallback_spec = _make_cloud_spec(
        "openrouter:eleven-v4-turbo",
        provider="openrouter",
        sample_rate=16000,
        default_voice="Puck",
    )
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }

    partial_frames = [_pcm_constant(250, 6000), _pcm_constant(250, 6000)]  # 0.5 s at 24 kHz
    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        sample_value_by_chunk={1: 120},
        duration_seconds=1.0,
        midstream_failures={
            2: (partial_frames, TimeoutError("stream read timed out"), 0.0025),
        },
        cost_by_chunk={1: 0.006},
    )
    fallback_ad = _StreamingFakeAdapter(
        fallback_spec,
        sample_value_by_chunk={2: 360, 3: 480},
        duration_seconds=1.0,
        cost_by_chunk={2: 0.003, 3: 0.003},
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == primary_spec.route:
            return primary_ad
        if cfg["speech"]["route"] == fallback_spec.route:
            return fallback_ad
        raise AssertionError(f"unexpected route {cfg['speech']['route']}")

    monkeypatch.setattr(adapters, "resolve", _resolve)

    status_events: list[dict[str, Any]] = []
    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["play"] = False
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    # Passing an iterator forces the sequential path (render window off).
    stream_input = iter([part + "\n\n" for part in _three_chunks().split("\n\n")])
    res = pipeline.speak(
        stream_input,
        cfg,
        today=TEST_DATE,
        route_catalog=routes,
        status=status_mod.StatusEmitter(sink=status_events.append),
    )

    assert primary_ad.calls == [1, 2]
    assert fallback_ad.calls == [2, 3]
    assert res.run_path is not None
    rate, samples = _read_wav_samples(res.run_path / "audio.wav")
    assert rate == 24000
    assert len(samples) == 98400  # 3.5 s after resampling plus one 0.6 s gap.
    assert samples[0] == 120 and samples[23999] == 120
    assert samples[24000] == 250 and samples[35999] == 250
    assert samples[36000] == 360 and samples[59999] == 360
    assert samples[60000:74400] == [0] * 14400
    assert samples[74400] == 480 and samples[98399] == 480

    timeline_rows = _read_timeline(res.run_path)
    assert [(r["segment_id"], r["route"], r["start_sample"], r["end_sample"], r.get("partial", False)) for r in timeline_rows] == [
        ("seg-0001", primary_spec.route, 0, 24000, False),
        ("seg-0002", primary_spec.route, 24000, 36000, True),
        ("seg-0002", fallback_spec.route, 36000, 60000, False),
        ("seg-0003", fallback_spec.route, 74400, 98400, False),
    ]
    assert [(s.id, s.route) for s in res.segments] == [
        ("seg-0001", primary_spec.route),
        ("seg-0002", fallback_spec.route),
        ("seg-0003", fallback_spec.route),
    ]
    assert res.speech.count("Chunk 2 carries the interrupted sentence.") == 1
    assert [e["index"] for e in status_events if e["event"] == "text"] == [1, 2, 3]

    expected_notice = "Voice failed mid-sentence, repeating on Eleven v4 Turbo"
    assert expected_notice in res.notices
    notice_evs = [e for e in status_events if e["event"] == "notice"]
    assert len(notice_evs) == 1
    assert notice_evs[0]["message"] == expected_notice
    assert notice_evs[0]["short"] == "Timed out, repeating on Eleven v4 Turbo"
    assert "reason" not in notice_evs[0]

    synth_receipts = {r["route"]: r for r in usage.read_all() if r["stage"] == "synth"}
    assert synth_receipts[primary_spec.route]["actual_usd"] == pytest.approx(0.0085)
    assert synth_receipts[fallback_spec.route]["actual_usd"] == pytest.approx(0.006)


@pytest.mark.parametrize("use_stream", [False, True])
def test_unknown_partial_cost_keeps_reservation_before_reissue_on_both_paths(
    monkeypatch, use_stream
):
    # Each chunk is ~35 chars at $0.0005/char -> ~$0.0175 per chunk.
    # Single chunk preflight with 1.5x headroom is ~$0.02625.
    # Ceiling $0.035 passes primary preflight ($0.02625 <= $0.035), reserves ~$0.0175 on primary.
    # After primary fails mid-stream with unknown cost (last_cost_usd=None), keeping the $0.0175
    # reservation leaves ~$0.0175 remaining, which is below paid fallback's $0.02625 preflight,
    # so the paid cloud fallback must be skipped and Kokoro takes over instead.
    primary_spec = _make_cloud_spec(
        "gemini:gemini-3.8-flash-lite-tts",
        provider="gemini",
        standard_price=0.0005,
        chunk_chars=60,
        first_chunk_chars=60,
    )
    paid_fb_spec = _make_cloud_spec(
        "openai:gpt-4o-mini-tts",
        provider="openai",
        standard_price=0.0005,
        chunk_chars=60,
        first_chunk_chars=60,
        default_voice="coral",
        voices=("coral",),
    )
    local_spec = _local_spec()
    routes = {
        primary_spec.route: primary_spec,
        paid_fb_spec.route: paid_fb_spec,
        local_spec.route: local_spec,
    }

    text = "Chunk 1 keeps its reservation on drop."

    paid_fb_called = False
    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        midstream_failures={
            1: ([_pcm_constant(90, 4800)], ConnectionError("drop with unknown cost"), None),
        },
    )
    local_ad = _StreamingFakeAdapter(
        local_spec,
        is_local=True,
        source="daemon",
        sample_value_by_chunk={1: 180},
        duration_seconds=1.0,
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        nonlocal paid_fb_called
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            return primary_ad
        if route == paid_fb_spec.route:
            paid_fb_called = True
            return _StreamingFakeAdapter(paid_fb_spec)
        return local_ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = paid_fb_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 2
    cfg["routing"]["max_cost_usd"] = 0.035

    source_input: str | Any = iter([text]) if use_stream else text
    res = pipeline.speak(source_input, cfg, today=TEST_DATE, route_catalog=routes)

    # Paid fallback was skipped at preflight because primary's reservation was kept.
    assert not paid_fb_called or res.segments[0].route == "local:kokoro"
    assert [s.route for s in res.segments] == ["local:kokoro"]
    assert "Voice failed mid-sentence, repeating on Kokoro" in res.notices

    # Primary's kept reservation is recorded in usage receipts rather than zeroed out.
    expected_reserved = primary_spec.estimate_usd(len(res.segments[0].text), today=TEST_DATE)
    synth_receipts = {r["route"]: r for r in usage.read_all() if r["stage"] == "synth"}
    assert synth_receipts[primary_spec.route]["actual_usd"] == pytest.approx(
        expected_reserved, abs=1e-6
    )


@pytest.mark.parametrize("use_stream", [False, True])
def test_non_availability_midstream_error_fails_with_partial_timeline_closed(
    monkeypatch, tmp_path, use_stream
):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-lite-tts", provider="gemini")
    local_spec = _local_spec()
    routes = {primary_spec.route: primary_spec, local_spec.route: local_spec}

    fallback_called = False
    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        midstream_failures={
            1: (
                [_pcm_constant(77, 4800), _pcm_constant(77, 4800)],
                HttpRequestError(400, "HTTP 400: malformed stream payload"),
                0.0015,
            ),
        },
        block_until_cancel={2},
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        nonlocal fallback_called
        if cfg["speech"]["route"] == primary_spec.route:
            return primary_ad
        fallback_called = True
        return _StreamingFakeAdapter(local_spec, is_local=True)

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 2
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    dest = tmp_path / "run-http400"
    text = "Chunk 1 fails with HTTP 400 mid-stream.\n\nChunk 2 should never play."
    source_input: str | Any = iter([p + "\n\n" for p in text.split("\n\n")]) if use_stream else text
    with pytest.raises(HttpRequestError, match="HTTP 400"):
        pipeline.speak(
            source_input,
            cfg,
            destination=dest,
            today=TEST_DATE,
            route_catalog=routes,
        )

    assert not fallback_called
    timeline_rows = _read_timeline(dest)
    assert len(timeline_rows) == 1
    assert timeline_rows[0]["segment_id"] == "seg-0001"
    assert timeline_rows[0]["route"] == primary_spec.route
    assert timeline_rows[0]["start_sample"] == 0
    assert timeline_rows[0]["end_sample"] == 9600
    assert timeline_rows[0]["partial"] is True

    _, samples = _read_wav_samples(dest / "audio.wav")
    assert len(samples) == 9600
    assert samples[0] == 77 and samples[-1] == 77

    synth_receipts = [r for r in usage.read_all() if r["stage"] == "synth"]
    assert synth_receipts[-1]["outcome"] == "failed"
    assert synth_receipts[-1]["actual_usd"] == pytest.approx(0.0015)


@pytest.mark.parametrize("use_stream", [False, True])
def test_midstream_availability_error_without_fallback_fails_with_partial_timeline_closed(
    monkeypatch, tmp_path, use_stream
):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-lite-tts", provider="gemini")
    routes = {primary_spec.route: primary_spec, "local:kokoro": _local_spec()}

    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        midstream_failures={
            1: ([_pcm_constant(88, 6000)], ConnectionError("socket closed"), 0.001),
        },
    )
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: primary_ad)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["local_fallback"] = False
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 2
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    dest = tmp_path / "run-no-fallback"
    text = "Chunk 1 fails with no fallback."
    source_input: str | Any = iter([text]) if use_stream else text
    status_events: list[dict[str, Any]] = []
    with pytest.raises(ConnectionError, match="socket closed"):
        pipeline.speak(
            source_input,
            cfg,
            destination=dest,
            today=TEST_DATE,
            route_catalog=routes,
            status=status_mod.StatusEmitter(sink=status_events.append),
        )

    assert not [e for e in status_events if e["event"] == "notice"]
    timeline_rows = _read_timeline(dest)
    assert len(timeline_rows) == 1
    assert timeline_rows[0]["start_sample"] == 0
    assert timeline_rows[0]["end_sample"] == 6000
    assert timeline_rows[0]["partial"] is True


def test_window_midstream_rate_limit_falls_back_instead_of_silent_retry(monkeypatch):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-lite-tts", provider="gemini")
    local_spec = _local_spec()
    routes = {primary_spec.route: primary_spec, local_spec.route: local_spec}

    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        midstream_failures={
            1: ([_pcm_constant(66, 4800)], RateLimitError("HTTP 429 mid-stream"), 0.001),
        },
        block_until_cancel={2},
    )
    local_ad = _StreamingFakeAdapter(
        local_spec,
        is_local=True,
        source="daemon",
        sample_value_by_chunk={1: 601, 2: 602},
        duration_seconds=1.0,
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == primary_spec.route:
            return primary_ad
        return local_ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    status_events: list[dict[str, Any]] = []
    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3

    res = pipeline.speak(
        "Chunk 1 hits 429 mid-stream.\n\nChunk 2 follows on Kokoro.",
        cfg,
        today=TEST_DATE,
        route_catalog=routes,
        status=status_mod.StatusEmitter(sink=status_events.append),
    )

    # Primary chunk 1 was NOT retried in-place; Kokoro repeated chunk 1 and rendered chunk 2.
    assert primary_ad.calls.count(1) == 1
    assert local_ad.calls == [1, 2]
    assert [e.partial for e in res.timeline] == [True, False, False]
    notice_evs = [e for e in status_events if e["event"] == "notice"]
    assert len(notice_evs) == 1
    assert notice_evs[0]["message"] == "Voice failed mid-sentence, repeating on Kokoro"
    assert notice_evs[0]["short"] == "Rate limited, repeating on Kokoro"


@pytest.mark.parametrize("use_stream", [False, True])
def test_cascading_midstream_failures_record_each_partial_and_finish_on_kokoro(
    monkeypatch, use_stream
):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-lite-tts", provider="gemini")
    cloud_fb_spec = _make_cloud_spec(
        "openai:gpt-4o-mini-tts",
        provider="openai",
        default_voice="coral",
        voices=("coral",),
    )
    local_spec = _local_spec()
    routes = {
        primary_spec.route: primary_spec,
        cloud_fb_spec.route: cloud_fb_spec,
        local_spec.route: local_spec,
    }

    primary_ad = _StreamingFakeAdapter(
        primary_spec,
        midstream_failures={
            1: ([_pcm_constant(11, 2400)], ConnectionError("primary drop"), 0.001),
        },
        block_until_cancel={2},
    )
    cloud_fb_ad = _StreamingFakeAdapter(
        cloud_fb_spec,
        midstream_failures={
            1: ([_pcm_constant(22, 3600)], TimeoutError("cloud fallback timed out"), 0.002),
        },
        block_until_cancel={2},
    )
    local_ad = _StreamingFakeAdapter(
        local_spec,
        is_local=True,
        source="daemon",
        sample_value_by_chunk={1: 33, 2: 44},
        duration_seconds=1.0,
    )

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            return primary_ad
        if route == cloud_fb_spec.route:
            return cloud_fb_ad
        return local_ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = cloud_fb_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 2
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    text = "Chunk 1 cascades twice before Kokoro.\n\nChunk 2 completes on Kokoro."
    source_input: str | Any = iter([p + "\n\n" for p in text.split("\n\n")]) if use_stream else text
    res = pipeline.speak(source_input, cfg, today=TEST_DATE, route_catalog=routes)

    assert local_ad.calls == [1, 2]
    assert res.run_path is not None
    timeline_rows = _read_timeline(res.run_path)
    assert [(r["segment_id"], r["route"], r["start_sample"], r["end_sample"], r.get("partial", False)) for r in timeline_rows] == [
        ("seg-0001", primary_spec.route, 0, 2400, True),
        ("seg-0001", cloud_fb_spec.route, 2400, 6000, True),
        ("seg-0001", "local:kokoro", 6000, 30000, False),
        ("seg-0002", "local:kokoro", 30000, 54000, False),
    ]
    assert [(s.id, s.route) for s in res.segments] == [
        ("seg-0001", "local:kokoro"),
        ("seg-0002", "local:kokoro"),
    ]
    assert res.speech.count("Chunk 1 cascades twice before Kokoro.") == 1
    assert "Voice failed mid-sentence, repeating on GPT-4o mini" in res.notices
    assert "Voice failed mid-sentence, repeating on Kokoro" in res.notices

    synth_receipts = {r["route"]: r for r in usage.read_all() if r["stage"] == "synth"}
    assert synth_receipts[primary_spec.route]["actual_usd"] == pytest.approx(0.001)
    assert synth_receipts[cloud_fb_spec.route]["actual_usd"] == pytest.approx(0.002)


def test_chunks_prepared_after_a_fallback_are_written_for_the_new_route(monkeypatch):
    primary_spec = _make_cloud_spec("gemini:gemini-3.8-flash-tts", provider="gemini")
    fallback_spec = _make_cloud_spec("openai:gpt-4o-mini-tts", provider="openai", default_voice="Puck")
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }
    adapters_by_route = {
        primary_spec.route: _StreamingFakeAdapter(
            primary_spec, midstream_failures={1: ([], TimeoutError("timed out"), 0.0)}
        ),
        fallback_spec.route: _StreamingFakeAdapter(fallback_spec),
    }
    monkeypatch.setattr(
        adapters, "resolve", lambda cfg, **_: adapters_by_route[cfg["speech"]["route"]]
    )
    instructions: list[str] = []

    def backend(user_text, model, timeout, instruction=None):
        instructions.append(instruction)
        chunk = user_text.rsplit("CHUNK:\n", 1)[1].strip()
        return prep.PrepOutput(
            text=json.dumps({"segments": [{"speaker": "narrator", "text": chunk}]})
        )

    monkeypatch.setitem(prep.CORRECTORS, "groq", backend)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    cfg = api.default_config()
    cfg["speech"].update(
        route=primary_spec.route, fallback_route=fallback_spec.route, play=False, expression="directed"
    )
    cfg["prep"].update(
        enabled=True, backend="groq", first_chunk_chars=45, chunk_chars=45, max_in_flight=1
    )
    stream_input = iter([part + "\n\n" for part in _three_chunks().split("\n\n")])
    res = pipeline.speak(stream_input, cfg, today=TEST_DATE, route_catalog=routes)
    assert len(res.segments) == 3
    assert "(Gemini)" in instructions[0]
    assert "(OpenAI)" in instructions[-1]
