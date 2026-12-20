"""Tests for S9: bounded parallel cloud rendering window, cost, stop, rate limits, and fallback."""

from __future__ import annotations

import struct
import threading
import time
from contextlib import contextmanager
from datetime import date
from typing import Any

import pytest

from fari import (
    adapters,
    api,
    catalog,
    pipeline,
    policy,
    status as status_mod,
    telemetry,
    usage,
)
from fari.adapters.contract import CancelToken
from fari.adapters.http_transport import HttpRequestError, RateLimitError


def _make_cloud_spec(
    route: str = "openrouter:parallel-test",
    *,
    provider: str = "openrouter",
    sample_rate: int = 24000,
    price_unit: str = "per_char",
    standard_price: float = 0.00001,
    chunk_chars: int = 40,
    first_chunk_chars: int = 40,
    chars_per_second: float = 15.0,
    default_voice: str = "Kore",
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="openai_speech",
        provider=provider,
        model=f"{provider}/parallel-model",
        base_url="https://example.invalid/v1",
        auth_host="example.invalid",
        env_vars=("TEST_API_KEY",),
        sample_rate=sample_rate,
        max_chars=4000,
        chunk_chars=chunk_chars,
        first_chunk_chars=first_chunk_chars,
        chars_per_second=chars_per_second,
        price_unit=price_unit,
        standard_price=standard_price,
        price_observed_on=date(2026, 12, 18),
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
        default_voice=default_voice,
        voices=(default_voice, "Puck"),
    )


def _local_spec() -> catalog.RouteSpec:
    return catalog.load_catalog()["local:kokoro"]


def _chunks_text(n: int, *, words_per_chunk: int = 5) -> str:
    # Each paragraph is ~30-45 chars so it stays cleanly in one chunk.
    tail = " ".join(f"word{w}" for w in range(words_per_chunk))
    return "\n\n".join(f"Chunk {i:02d} {tail}." for i in range(1, n + 1))


def _chunk_num(text: str) -> int:
    head = text.strip().split()
    return int(head[1])


class ControllableCloudAdapter:
    """Thread-safe fake cloud adapter with controllable release gates, errors, and telemetry."""

    def __init__(
        self,
        spec: catalog.RouteSpec,
        *,
        gates: dict[int, threading.Event] | None = None,
        delays: dict[int, float] | None = None,
        fail_attempts: dict[tuple[int, int], BaseException] | None = None,
        cost_by_chunk: dict[int, float] | None = None,
        default_cost: float | None = None,
        duration_seconds: float = 2.0,
        block_until_cancel: set[int] | None = None,
        on_start: Any = None,
    ) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = spec.default_voice or "Kore"
        self.source = f"cloud:{spec.provider}"
        self.use_daemon = False
        self.on_retry = None

        self.gates = dict(gates or {})
        self.delays = dict(delays or {})
        self.fail_attempts = dict(fail_attempts or {})
        self.cost_by_chunk = dict(cost_by_chunk or {})
        self.default_cost = default_cost
        self.duration_seconds = duration_seconds
        self.block_until_cancel = set(block_until_cancel or ())
        self.on_start = on_start

        self._lock = threading.Lock()
        self._tls = threading.local()
        self._last_cost: float | None = None
        self.active_now = 0
        self.peak_in_flight = 0
        self.in_flight_history: list[tuple[int, int]] = []
        self.started_order: list[int] = []
        self.completed_order: list[int] = []
        self.cancelled_chunks: list[int] = []
        self.requests_by_chunk: dict[int, list[adapters.SynthesisRequest]] = {}
        self.attempts_by_chunk: dict[int, int] = {}
        self.started_events: dict[int, threading.Event] = {}
        self.any_started = threading.Condition(self._lock)

    @property
    def last_cost_usd(self) -> float | None:
        return getattr(self._tls, "last_cost_usd", self._last_cost)

    @last_cost_usd.setter
    def last_cost_usd(self, value: float | None) -> None:
        self._tls.last_cost_usd = value
        self._last_cost = value

    def wait_until_started(self, count: int, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._lock:
            while len(self.started_order) < count:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self.any_started.wait(timeout=rem)
            return True

    def wait_until_chunk_started(self, chunk_idx: int, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._lock:
            while chunk_idx not in self.started_order:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self.any_started.wait(timeout=rem)
            return True

    def identity(self) -> dict[str, Any]:
        return {
            "engine": "fake",
            "route": self.route,
            "model": self.spec.model,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
        }

    def privacy_claims(self) -> dict[str, Any]:
        return self.spec.privacy.as_dict()

    def declared_tier(self) -> str:
        return "paid"

    def cost_basis(self) -> str:
        return "metered"

    def render_params(self) -> dict[str, Any]:
        return {"provider": self.spec.provider}

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return

    @contextmanager
    def frames(self, request: adapters.SynthesisRequest, cancel: CancelToken | None = None):
        idx = _chunk_num(request.text)
        with self._lock:
            self.active_now += 1
            if self.active_now > self.peak_in_flight:
                self.peak_in_flight = self.active_now
            self.in_flight_history.append((idx, self.active_now))
            self.started_order.append(idx)
            self.requests_by_chunk.setdefault(idx, []).append(request)
            attempt = self.attempts_by_chunk.get(idx, 0) + 1
            self.attempts_by_chunk[idx] = attempt
            ev = self.started_events.setdefault(idx, threading.Event())
            ev.set()
            self.any_started.notify_all()
        if self.on_start is not None:
            self.on_start(idx, attempt)

        def _gen():
            try:
                if idx in self.block_until_cancel:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if cancel is not None and cancel.is_cancelled:
                            with self._lock:
                                self.cancelled_chunks.append(idx)
                            raise InterruptedError(f"chunk {idx} cancelled")
                        time.sleep(0.01)
                gate = self.gates.get(idx)
                if gate is not None:
                    while not gate.wait(timeout=0.01):
                        if cancel is not None and cancel.is_cancelled:
                            with self._lock:
                                self.cancelled_chunks.append(idx)
                            raise InterruptedError(f"chunk {idx} cancelled at gate")
                delay = self.delays.get(idx, 0.0)
                if delay > 0.0:
                    deadline = time.monotonic() + delay
                    while time.monotonic() < deadline:
                        if cancel is not None and cancel.is_cancelled:
                            with self._lock:
                                self.cancelled_chunks.append(idx)
                            raise InterruptedError(f"chunk {idx} cancelled in delay")
                        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
                if cancel is not None and cancel.is_cancelled:
                    with self._lock:
                        self.cancelled_chunks.append(idx)
                    raise InterruptedError(f"chunk {idx} cancelled before response")

                exc = self.fail_attempts.get((idx, attempt))
                if exc is not None:
                    raise exc

                # Distinct amplitude per chunk so byte-for-byte ordering is verifiable.
                samples = int(round(self.duration_seconds * self.sample_rate))
                pcm = struct.pack("<h", 500 + idx * 100) * samples
                cost = self.cost_by_chunk.get(idx, self.default_cost)
                self.last_cost_usd = cost
                with self._lock:
                    self.completed_order.append(idx)
                yield pcm[: len(pcm) // 2]
                yield pcm[len(pcm) // 2 :]
            finally:
                with self._lock:
                    self.active_now -= 1

        yield _gen()


class RecordingPlayer:
    """Fake player with controllable playhead and captured PCM output."""

    def __init__(self, *, playhead: float = 0.0, stop_after_writes: int | None = None) -> None:
        self.stopped = False
        self.playhead = playhead
        self.stop_after_writes = stop_after_writes
        self.chunks_written: list[bytes] = []
        self._writes = 0

    def write(self, data: bytes) -> None:
        self.chunks_written.append(data)
        self._writes += 1
        if self.stop_after_writes is not None and self._writes >= self.stop_after_writes:
            self.stopped = True

    def playhead_seconds(self) -> float:
        return self.playhead

    def close(self) -> None:
        return

    def wait(self) -> int:
        return 0


def test_out_of_order_completion_writes_strictly_in_order_and_matches_sequential(monkeypatch, tmp_path):
    spec = _make_cloud_spec(chunk_chars=45, first_chunk_chars=45)
    routes = {spec.route: spec, "local:kokoro": _local_spec()}
    text = _chunks_text(5)

    # 1. Sequential baseline (max_in_flight = 1)
    seq_adapter = ControllableCloudAdapter(spec, duration_seconds=1.5)
    seq_player = RecordingPlayer(playhead=1000.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: seq_adapter)
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: seq_player)

    cfg_seq = api.default_config()
    cfg_seq["speech"]["route"] = spec.route
    cfg_seq["speech"]["style"] = "warm, steady"
    cfg_seq["speech"]["play"] = True
    cfg_seq["speech"]["max_in_flight"] = 1
    cfg_seq["library"]["keep"] = "everything"

    res_seq = pipeline.speak(
        text,
        cfg_seq,
        destination=tmp_path / "seq",
        today=date(2026, 12, 18),
        route_catalog=routes,
    )

    # 2. Parallel run (max_in_flight = 3) forcing chunk 3, then chunk 2, then chunk 1 to finish.
    gates = {1: threading.Event(), 2: threading.Event(), 3: threading.Event()}
    par_adapter = ControllableCloudAdapter(spec, gates=gates, duration_seconds=1.5)
    par_player = RecordingPlayer(playhead=1000.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: par_adapter)
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: par_player)

    def _release_out_of_order():
        assert par_adapter.wait_until_started(3)
        gates[3].set()
        time.sleep(0.03)
        gates[2].set()
        time.sleep(0.03)
        gates[1].set()

    releaser = threading.Thread(target=_release_out_of_order, daemon=True)
    releaser.start()

    cfg_par = api.default_config()
    cfg_par["cache"]["enabled"] = False
    cfg_par["speech"]["route"] = spec.route
    cfg_par["speech"]["style"] = "warm, steady"
    cfg_par["speech"]["play"] = True
    cfg_par["speech"]["max_in_flight"] = 3
    cfg_par["library"]["keep"] = "everything"

    res_par = pipeline.speak(
        text,
        cfg_par,
        destination=tmp_path / "par",
        today=date(2026, 12, 18),
        route_catalog=routes,
    )
    releaser.join(timeout=2.0)

    # Completions occurred out of order, yet PCM output and timeline match sequential identically.
    assert par_adapter.completed_order[:3] == [3, 2, 1]
    assert par_adapter.peak_in_flight == 3
    assert b"".join(par_player.chunks_written) == b"".join(seq_player.chunks_written)
    assert [(t.segment_id, t.start_sample, t.end_sample, t.route) for t in res_par.timeline] == [
        (t.segment_id, t.start_sample, t.end_sample, t.route) for t in res_seq.timeline
    ]
    assert [s.text for s in res_par.segments] == [s.text for s in res_seq.segments]

    # Continuity: voice, style, and previous_text/next_text match sequential for every chunk.
    for idx in range(1, 6):
        seq_req = seq_adapter.requests_by_chunk[idx][0]
        par_req = par_adapter.requests_by_chunk[idx][0]
        assert par_req.voice == seq_req.voice
        assert par_req.style == seq_req.style
        assert par_req.previous_text == seq_req.previous_text
        assert par_req.next_text == seq_req.next_text


def test_concurrency_respects_max_in_flight_and_horizon_ahead_of_playhead(monkeypatch):
    # 30-char chunks at 15 chars/sec -> estimated audio = 2.0s per chunk.
    spec = _make_cloud_spec(chunk_chars=35, first_chunk_chars=35, chars_per_second=15.0)
    routes = {spec.route: spec, "local:kokoro": _local_spec()}
    text = "\n\n".join(f"Chunk {i:02d} short words here now." for i in range(1, 7))

    # 1. Bounded by max_in_flight = 3 when horizon is wide.
    ad_cap = ControllableCloudAdapter(spec, delays={i: 0.04 for i in range(1, 7)}, duration_seconds=2.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad_cap)
    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3
    pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert ad_cap.peak_in_flight == 3

    # 2. Bounded by horizon_seconds = 5.0 with max_in_flight = 4: at playhead=0, at most 2 chunks (4.0s <= 5.0s) run.
    gates = {1: threading.Event(), 2: threading.Event()}
    ad_hor = ControllableCloudAdapter(spec, gates=gates, duration_seconds=2.0)
    player = RecordingPlayer(playhead=0.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad_hor)
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: player)

    observed_before_advance: list[int] = []

    def _drive_playhead():
        assert ad_hor.wait_until_started(2)
        time.sleep(0.08)
        observed_before_advance.extend(ad_hor.started_order)
        gates[1].set()
        gates[2].set()
        time.sleep(0.08)
        # Synthesized is now 4.0s at playhead=0.0; chunk 3 (est 2.0s) still exceeds horizon=5.0s.
        assert len(ad_hor.started_order) == 2
        player.playhead = 100.0

    driver = threading.Thread(target=_drive_playhead, daemon=True)
    driver.start()

    cfg_h = api.default_config()
    cfg_h["cache"]["enabled"] = False
    cfg_h["speech"]["route"] = spec.route
    cfg_h["speech"]["play"] = True
    cfg_h["speech"]["max_in_flight"] = 4
    cfg_h["speech"]["horizon_seconds"] = 5.0
    res = pipeline.speak(text, cfg_h, today=date(2026, 12, 18), route_catalog=routes)
    driver.join(timeout=3.0)

    assert observed_before_advance == [1, 2]
    assert len(res.segments) == 6
    assert ad_hor.peak_in_flight <= 4


def test_stop_early_cancels_window_and_never_issues_beyond_window(monkeypatch):
    spec = _make_cloud_spec(chunk_chars=45, first_chunk_chars=45)
    routes = {spec.route: spec, "local:kokoro": _local_spec()}
    text = _chunks_text(10)

    # Chunk 1 blocks until cancel, chunk 2 completes quickly (its spend must still be recorded),
    # chunk 3 blocks until cancel; chunks 4..10 must NEVER be issued.
    ad = ControllableCloudAdapter(
        spec,
        block_until_cancel={1, 3},
        cost_by_chunk={2: 0.0042},
        duration_seconds=2.0,
    )
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad)
    token = CancelToken()

    def _stop_once_window_active():
        assert ad.wait_until_started(3)
        # Wait briefly for chunk 2 to finish so we also verify completed spend is recorded.
        deadline = time.monotonic() + 2.0
        while 2 not in ad.completed_order and time.monotonic() < deadline:
            time.sleep(0.01)
        token.cancel()

    stopper = threading.Thread(target=_stop_once_window_active, daemon=True)
    stopper.start()

    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3

    t0 = time.monotonic()
    res = pipeline.speak(text, cfg, cancel=token, today=date(2026, 12, 18), route_catalog=routes)
    elapsed = time.monotonic() - t0
    stopper.join(timeout=2.0)

    assert res.stopped is True
    assert elapsed < 1.5
    # Window size is 3: no request beyond chunk 3 was ever issued.
    assert set(ad.started_order) <= {1, 2, 3}
    assert 4 not in ad.started_order
    # Completed chunk 2's spend is recorded in usage receipts.
    receipts = [r for r in usage.read_all() if r["stage"] == "synth"]
    assert receipts[-1]["actual_usd"] == pytest.approx(0.0042, abs=1e-6)


def test_cost_reservations_block_past_ceiling_and_continue_on_kokoro(monkeypatch):
    # Each chunk is ~38 chars; at $0.0005/char each chunk reserves ~$0.019.
    # Ceiling $0.045 allows 2 reservations (~$0.038), blocks chunk 3 (~$0.057 > $0.045) BEFORE issuing.
    # Preflight checks whole text * 1.5x, so use clip or a spec whose actual cost matches estimate
    # while chunks 1+2 settle slightly above preflight? No: even cleaner, test BOTH:
    # (a) mid-reading reservation blocking when actual chunk 1 settles higher than estimate, and
    # (b) direct reservation blocking when two concurrent reservations consume the remaining ceiling.
    spec = _make_cloud_spec(
        route="openrouter:cost-window",
        chunk_chars=40,
        first_chunk_chars=40,
        standard_price=0.0002,
    )
    local_spec = _local_spec()
    routes = {spec.route: spec, local_spec.route: local_spec}
    text = _chunks_text(5)  # ~190 chars total; est ~$0.038; with 1.5x headroom ~$0.057

    # 1. With max_cost_usd = 0.060 (passes preflight ~$0.057), chunks 1 & 2 settle at $0.028 each ($0.056);
    # actually test pure reservation blocking BEFORE any chunk settles by using a tiny ceiling after chunk 1:
    # Even better: test CostGuard.reserve_synth_chunk directly for concurrent reservations AND end-to-end with Kokoro!
    guard = policy.CostGuard(route=spec, max_cost_usd=0.015, today=date(2026, 12, 18))
    r1 = guard.reserve_synth_chunk(30)  # $0.006
    r2 = guard.reserve_synth_chunk(30)  # $0.006 -> reserved $0.012
    with pytest.raises(policy.CostLimitError):
        guard.reserve_synth_chunk(30)  # $0.018 > $0.015 blocked before issuing!
    guard.settle_synth_chunk(r1, 0.005)
    guard.release_synth_chunk(r2)
    assert guard.actual_synth_usd == pytest.approx(0.005)
    assert guard.reserved_synth_usd == pytest.approx(0.0)

    # 2. End-to-end with max_in_flight = 3: ceiling $0.065 passes preflight ($0.0609 <= $0.065).
    # Chunk 1 finishes first at $0.045 while chunks 2 & 3 are STILL IN FLIGHT holding $0.008
    # reservations each ($0.045 + $0.016 = $0.061). Reserving chunk 4 ($0.008 -> $0.069 > $0.065)
    # MUST be blocked BEFORE issuing chunk 4, even before chunks 2 & 3 finish!
    gates = {2: threading.Event(), 3: threading.Event()}
    cloud_ad = ControllableCloudAdapter(
        spec,
        gates=gates,
        cost_by_chunk={1: 0.045, 2: 0.009, 3: 0.009, 4: 0.009, 5: 0.009},
        duration_seconds=1.5,
    )
    local_calls: list[str] = []

    class FakeLocalAdapter:
        route = local_spec.route
        sample_rate = 24000
        source = "daemon"
        use_daemon = False

        def __init__(self):
            self.spec = local_spec
            self.last_cost_usd = 0.0

        def identity(self):
            return {"engine": "kokoro", "model": "kokoro", "voice": "af_heart", "sample_rate": 24000}

        def privacy_claims(self):
            return {"training": "none", "retention": "zero"}

        def declared_tier(self):
            return "local"

        def cost_basis(self):
            return "local"

        def render_params(self):
            return {}

        def ping(self):
            return True

        def close(self):
            return

        @contextmanager
        def frames(self, req, cancel=None):
            local_calls.append(req.text)
            yield iter([struct.pack("<h", 200) * 24000])

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == spec.route:
            return cloud_ad
        return FakeLocalAdapter()

    monkeypatch.setattr(adapters, "resolve", _resolve)

    def _release_two_and_three():
        assert cloud_ad.wait_until_started(3)
        deadline = time.monotonic() + 2.0
        while 1 not in cloud_ad.completed_order and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        # Chunk 4 must NOT have been issued while 2 & 3 hold reservations!
        assert 4 not in cloud_ad.started_order
        gates[2].set()
        gates[3].set()

    releaser = threading.Thread(target=_release_two_and_three, daemon=True)
    releaser.start()

    cfg = api.default_config()
    cfg["cache"]["enabled"] = False
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3
    cfg["routing"]["max_cost_usd"] = 0.065

    res = pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    releaser.join(timeout=2.0)
    assert len(res.segments) == 5
    # Chunk 4 and 5 were never issued to the cloud adapter because reservation crossed $0.065.
    assert set(cloud_ad.started_order) == {1, 2, 3}
    assert [s.route for s in res.segments] == [
        spec.route,
        spec.route,
        spec.route,
        "local:kokoro",
        "local:kokoro",
    ]
    assert len(local_calls) == 2
    assert any("Continuing on local:kokoro: cost ceiling reached" in n for n in res.notices)

    # With local_fallback = False, raises CostLimitError and still never issues chunk 4.
    cloud_ad2 = ControllableCloudAdapter(
        spec,
        cost_by_chunk={1: 0.045, 2: 0.009, 3: 0.009, 4: 0.009, 5: 0.009},
        duration_seconds=1.5,
    )
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: cloud_ad2)
    cfg["speech"]["local_fallback"] = False
    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert set(cloud_ad2.started_order) == {1, 2, 3}


def test_max_in_flight_one_reproduces_sequential_request_sequence(monkeypatch):
    spec = _make_cloud_spec(chunk_chars=45, first_chunk_chars=45)
    routes = {spec.route: spec, "local:kokoro": _local_spec()}
    text = _chunks_text(4)

    events: list[tuple[str, int]] = []

    class TrackingSequentialAdapter(ControllableCloudAdapter):
        @contextmanager
        def frames(self, request, cancel=None):
            idx = _chunk_num(request.text)
            events.append(("start", idx))
            with super().frames(request, cancel) as s:
                frames = list(s)
            events.append(("end", idx))
            yield iter(frames)

    ad = TrackingSequentialAdapter(spec, delays={i: 0.02 for i in range(1, 5)}, duration_seconds=1.5)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad)

    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 1

    res = pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert ad.peak_in_flight == 1
    assert len(res.segments) == 4
    assert events == [
        ("start", 1),
        ("end", 1),
        ("start", 2),
        ("end", 2),
        ("start", 3),
        ("end", 3),
        ("start", 4),
        ("end", 4),
    ]


def test_rate_limit_shrinks_window_retries_and_grows_back_after_four_successes(monkeypatch):
    spec = _make_cloud_spec(chunk_chars=45, first_chunk_chars=45)
    routes = {spec.route: spec, "local:kokoro": _local_spec()}
    # 8 chunks: chunk 2 hits 429 on attempt 1 -> shrinks 3 -> 1, retries chunk 2 and succeeds;
    # chunks 1, 2(retry), 3, 4 are 4 consecutive successes -> grows back 1 -> 2 for chunks 5..8!
    text = _chunks_text(8)

    ad = ControllableCloudAdapter(
        spec,
        delays={i: 0.03 for i in range(1, 9)},
        fail_attempts={(2, 1): RateLimitError("HTTP 429 rate limited", retry_after=0.01)},
        duration_seconds=1.5,
    )
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad)

    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3

    res = pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert len(res.segments) == 8
    assert all(s.route == spec.route for s in res.segments)
    assert ad.attempts_by_chunk[2] == 2
    # After 4 consecutive successes at limit 1, concurrency grows back to 2 on later chunks.
    late_concurrency = [active for idx, active in ad.in_flight_history if idx >= 6]
    assert any(c >= 2 for c in late_concurrency), f"expected limit recovery on later chunks, got {ad.in_flight_history}"


def test_mid_window_availability_failure_cancels_remaining_and_reissues_on_fallback(monkeypatch):
    primary_spec = _make_cloud_spec(route="openrouter:primary-win", chunk_chars=45, first_chunk_chars=45)
    fallback_spec = _make_cloud_spec(
        route="openrouter:fallback-win",
        chunk_chars=45,
        first_chunk_chars=45,
        default_voice="Puck",
    )
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }
    text = _chunks_text(4)

    # Chunk 1 succeeds quickly on primary; chunk 2 raises 503; chunk 3 is still in flight on primary
    # and must be cancelled when switching at chunk 2. Fallback renders chunks 2, 3, 4 in order.
    primary_ad = ControllableCloudAdapter(
        primary_spec,
        fail_attempts={(2, 1): HttpRequestError(503, "HTTP 503: backend down", retriable=True)},
        block_until_cancel={3},
        cost_by_chunk={1: 0.002},
        duration_seconds=1.5,
    )
    fallback_ad = ControllableCloudAdapter(
        fallback_spec,
        cost_by_chunk={2: 0.001, 3: 0.001, 4: 0.001},
        duration_seconds=1.5,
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
    emitter = status_mod.StatusEmitter(sink=status_events.append)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3

    res = pipeline.speak(
        text,
        cfg,
        today=date(2026, 12, 18),
        route_catalog=routes,
        status=emitter,
    )

    assert len(res.segments) == 4
    assert [s.route for s in res.segments] == [
        primary_spec.route,
        fallback_spec.route,
        fallback_spec.route,
        fallback_spec.route,
    ]
    assert set(fallback_ad.started_order) == {2, 3, 4}
    assert any(
        f"Continuing on {fallback_spec.route}: provider error (HTTP 503)" in n for n in res.notices
    )
    notice_events = [e for e in status_events if e.get("event") == "notice"]
    assert len(notice_events) == 1
    assert notice_events[0]["chunk_index"] == 2
    assert notice_events[0]["route"] == fallback_spec.route

    # Wait briefly for cancelled worker thread on primary chunk 3 to observe cancellation.
    deadline = time.monotonic() + 1.0
    while 3 not in primary_ad.cancelled_chunks and time.monotonic() < deadline:
        time.sleep(0.01)
    assert 3 in primary_ad.cancelled_chunks


def test_telemetry_records_max_in_flight_peak_and_rate_limit_shrinks(monkeypatch):
    spec = _make_cloud_spec(chunk_chars=45, first_chunk_chars=45)
    routes = {spec.route: spec, "local:kokoro": _local_spec()}
    text = _chunks_text(6)

    # 1. Parallel run with one 429 shrink.
    ad = ControllableCloudAdapter(
        spec,
        delays={i: 0.03 for i in range(1, 7)},
        fail_attempts={(2, 1): RateLimitError("HTTP 429 rate limited", retry_after=0.01)},
        duration_seconds=1.5,
    )
    original_resolve = adapters.resolve
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad)

    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 3

    pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    run_events = [e for e in telemetry.read_events() if e.get("event") is None]
    last = run_events[-1]
    assert last["speech_max_in_flight"] == 3
    assert last["speech_peak_in_flight"] == 3
    assert last["speech_rate_limit_shrinks"] == 1

    # 2. Local fixture route stays sequential (speech_max_in_flight == 1, shrinks == 0).
    cfg_local = api.default_config()
    cfg_local["speech"]["route"] = "fixture:silence"
    cfg_local["speech"]["play"] = False
    cfg_local["speech"]["max_in_flight"] = 4
    monkeypatch.setattr(adapters, "resolve", original_resolve)
    pipeline.speak("Local telemetry check.", cfg_local)
    run_events2 = [e for e in telemetry.read_events() if e.get("event") is None]
    last2 = run_events2[-1]
    assert last2["speech_max_in_flight"] == 1
    assert last2["speech_peak_in_flight"] == 1
    assert last2["speech_rate_limit_shrinks"] == 0

