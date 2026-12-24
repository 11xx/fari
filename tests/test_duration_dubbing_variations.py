"""Offline tests for duration fitting, provider dubbing, and per-line variations."""

from __future__ import annotations

import json
import math
import struct
import sys
import wave
from contextlib import contextmanager
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari.adapters.fixture import FixtureAdapter
from fari import (
    cache,
    catalog,
    cli,
    config,
    credentials,
    dubbing,
    duration,
    errors,
    ids,
    library,
    pipeline,
    script,
    script_text,
    variations,
)
from fari.adapters import elevenlabs as elevenlabs_adapter
from fari.adapters.contract import SynthesisRequest
from fari.adapters.fixture import FixtureAdapter
from fari.adapters.http_transport import HttpResponseHead, MissingPermissionError, QuotaExhaustedError
from fari.protocol import SAMPLE_RATE, SAMPLE_WIDTH


def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    xdg_config = tmp_path / "xdg_config"
    xdg_data = tmp_path / "xdg_data"
    xdg_state = tmp_path / "xdg_state"
    xdg_cache = tmp_path / "xdg_cache"
    xdg_runtime = tmp_path / "xdg_runtime"
    for p in (xdg_config, xdg_data, xdg_state, xdg_cache, xdg_runtime):
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_config))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg_runtime))
    monkeypatch.delenv("FARI_ROOT", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    return {
        "config": xdg_config,
        "data": xdg_data,
        "state": xdg_state,
        "cache": xdg_cache,
        "runtime": xdg_runtime,
    }


def _tone_pcm(seconds: float, sample_rate: int = SAMPLE_RATE, freq: float = 440.0) -> bytes:
    count = max(1, int(round(seconds * sample_rate)))
    return b"".join(
        struct.pack("<h", int(8000 * math.sin(2.0 * math.pi * freq * i / sample_rate)))
        for i in range(count)
    )


def _write_wav(path: Path, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def _make_synthetic_take(
    root: Path,
    segments: list[script.Segment],
    seg_durations: list[float],
    *,
    sample_rate: int = SAMPLE_RATE,
    speed: float = 1.0,
) -> tuple[library.Reading, library.Take]:
    library.init_root(root, lossless=True)
    reading = library.create_reading(root, kind="speak", source="text", title_text="Duration Test")
    script_id = ids.new_id("script")
    sdir = reading.add_script(script_id)
    script.write_script(sdir / "script.json", segments)
    brief = script.DocumentBrief(
        narrator="narrator",
        cast=[script.CastMember(name=seg.speaker) for seg in segments],
    )
    script.write_brief(sdir / "brief.json", brief)

    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything",
        settings={},
        synthesizer={
            "route": "fixture:tone",
            "model": "fixture:tone",
            "sample_rate": sample_rate,
            "gen_speed": speed,
        },
        audio_meta={
            "format": "wav",
            "sample_rate": sample_rate,
        },
        source="text",
        title_text="Duration Test",
    )
    take.manifest["state"] = "complete"
    take.manifest.setdefault("artifacts", {})["audio"] = "audio.wav"
    take.write_manifest()
    pcm_parts: list[bytes] = []
    writer = script.TimelineWriter(take.path / "timeline.jsonl")
    cursor = 0
    try:
        for idx, (seg, dur) in enumerate(zip(segments, seg_durations)):
            seg_pcm = _tone_pcm(dur, sample_rate=sample_rate, freq=330.0 + idx * 110.0)
            seg_samples = len(seg_pcm) // SAMPLE_WIDTH
            writer.append(
                script.TimelineEntry(
                    segment_id=seg.id,
                    render_key=seg.render_key,
                    sample_rate=sample_rate,
                    start_sample=cursor,
                    end_sample=cursor + seg_samples,
                    speaker=seg.speaker,
                    kind=seg.kind,
                    route="fixture:tone",
                    line_id=seg.line_id,
                    alias=seg.alias,
                    group=seg.group,
                    group_title=seg.group_title,
                )
            )
            pcm_parts.append(seg_pcm)
            cursor += seg_samples
    finally:
        writer.close()

    _write_wav(take.path / "audio.wav", b"".join(pcm_parts), sample_rate=sample_rate)
    return reading, take


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> tuple[int, dict[str, Any]]:
    monkeypatch.setattr(sys, "argv", ["fari", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert len(lines) == 1, f"expected 1 JSON line, got stdout={captured.out!r} stderr={captured.err!r}"
    return int(exc.value.code), json.loads(lines[0])


# ---------------------------------------------------------------------------
# 1. Duration fitting (duration.py + fari fit)
# ---------------------------------------------------------------------------


def test_atempo_chain_and_engine_resolution(monkeypatch: pytest.MonkeyPatch):
    assert duration.atempo_chain(1.25) == "atempo=1.250000"
    assert duration.atempo_chain(2.5) == "atempo=2.0,atempo=1.250000"
    assert duration.atempo_chain(4.0) == "atempo=2.0,atempo=2.000000"
    assert duration.atempo_chain(0.25) == "atempo=0.5,atempo=0.500000"
    assert duration.atempo_chain(0.4) == "atempo=0.5,atempo=0.800000"

    duration.has_rubberband.cache_clear()
    monkeypatch.setattr(duration, "has_rubberband", lambda _ffmpeg: False)
    _, engine = duration.resolve_engine("auto")
    assert engine == "atempo"
    with pytest.raises(errors.DependencyError):
        duration.resolve_engine("rubberband")

    monkeypatch.setattr(duration, "has_rubberband", lambda _ffmpeg: True)
    _, engine_auto = duration.resolve_engine("auto")
    assert engine_auto == "rubberband"
    _, engine_at = duration.resolve_engine("atempo")
    assert engine_at == "atempo"


@pytest.mark.parametrize("engine", ["atempo", "rubberband"])
def test_fit_whole_take_speedup_and_slowdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str):
    _isolate_env(tmp_path, monkeypatch)
    if engine == "rubberband":
        duration.has_rubberband.cache_clear()
        _, avail = duration.resolve_engine("auto")
        if avail != "rubberband":
            pytest.skip("local ffmpeg built without rubberband")

    root = tmp_path / "proj"
    lid = ids.new_id("line")
    seg = script.Segment(id="seg-0001", render_key="rk1", text="Testing tempo.", line_id=lid, alias="test-01")
    _, take = _make_synthetic_take(root, [seg], [2.0], speed=1.0)
    orig_manifest = take.manifest

    # Speed up: 2.0s -> 1.6s (ratio = 1.25, inside [0.75, 1.35])
    fast_out = tmp_path / f"fast-{engine}.wav"
    res_fast = duration.fit_take(take, target_seconds=1.6, out=fast_out, engine=engine)
    assert res_fast["schema"] == "fari.fit/1"
    assert res_fast["engine"] == engine
    assert res_fast["ok"] is True
    assert res_fast["misfits"] == []
    assert abs(_wav_duration(fast_out) - 1.6) <= 0.06
    assert res_fast["clips"][0]["status"] == "fitted"
    assert abs(res_fast["clips"][0]["applied_ratio"] - 1.25) < 0.01

    # Slow down: 2.0s -> 2.5s (ratio = 0.80, inside [0.75, 1.35])
    slow_out = tmp_path / f"slow-{engine}.wav"
    res_slow = duration.fit_take(take, target_seconds=2.5, out=slow_out, engine=engine)
    assert res_slow["ok"] is True
    assert abs(_wav_duration(slow_out) - 2.5) <= 0.06
    assert abs(res_slow["clips"][0]["applied_ratio"] - 0.80) < 0.01

    # Model speed parameter on take manifest must never be modified.
    reloaded = library.find_take_for_ref(root, take.id)
    assert reloaded.manifest["synthesizer"]["gen_speed"] == orig_manifest["synthesizer"]["gen_speed"] == 1.0


def test_fit_tolerance_misfit_modes_and_strict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _isolate_env(tmp_path, monkeypatch)
    root = tmp_path / "proj"
    lid = ids.new_id("line")
    seg = script.Segment(id="seg-0001", render_key="rk1", text="Line one.", line_id=lid, alias="one-01")
    _, take = _make_synthetic_take(root, [seg], [2.0])

    # Within tolerance (15ms <= 25ms) -> unchanged
    out_tol = tmp_path / "tol.wav"
    res_tol = duration.fit_take(take, target_seconds=2.015, out=out_tol, tolerance_ms=25.0, engine="atempo")
    assert res_tol["ok"] is True
    assert res_tol["clips"][0]["status"] == "unchanged"
    assert res_tol["clips"][0]["applied_ratio"] == 1.0

    # Too long for max_ratio (2.0s -> 1.0s => ratio 2.0 > 1.35)
    out_clamp = tmp_path / "clamp.wav"
    res_clamp = duration.fit_take(take, target_seconds=1.0, out=out_clamp, misfit="clamp", engine="atempo")
    assert res_clamp["ok"] is False
    assert len(res_clamp["misfits"]) == 1
    m = res_clamp["misfits"][0]
    assert m["reason"] == "too_long_for_max_ratio"
    assert abs(m["required_ratio"] - 2.0) < 0.01
    assert abs(m["applied_ratio"] - 1.35) < 0.01
    assert abs(_wav_duration(out_clamp) - (2.0 / 1.35)) <= 0.06

    # Too short for min_ratio with skip mode (2.0s -> 4.0s => ratio 0.5 < 0.75)
    out_skip = tmp_path / "skip.wav"
    res_skip = duration.fit_take(take, target_seconds=4.0, out=out_skip, misfit="skip", engine="atempo")
    assert res_skip["ok"] is False
    assert res_skip["misfits"][0]["reason"] == "too_short_for_min_ratio"
    assert res_skip["misfits"][0]["applied_ratio"] == 1.0
    assert abs(_wav_duration(out_skip) - 2.0) <= 0.01

    # Strict/fail refuses to write output file.
    out_fail = tmp_path / "fail.wav"
    with pytest.raises(errors.FariError) as exc:
        duration.fit_take(take, target_seconds=1.0, out=out_fail, strict=True, engine="atempo")
    assert exc.value.code == errors.INVALID_REQUEST
    assert "too_long_for_max_ratio" in exc.value.message
    assert not out_fail.exists()

    # Invalid ratio bounds rejected
    with pytest.raises(errors.FariError):
        duration.validate_bounds(min_ratio=1.2, max_ratio=1.5)


def test_fit_cli_from_script_targets_and_split_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    _isolate_env(tmp_path, monkeypatch)
    root = tmp_path / "proj"
    l1 = ids.new_id("line")
    l2 = ids.new_id("line")
    l3 = ids.new_id("line")
    s1 = script.Segment(id="seg-0001", render_key="r1", text="First.", line_id=l1, alias="alice-01", target_seconds=1.6)
    s2 = script.Segment(id="seg-0002", render_key="r2", text="Second.", line_id=l2, alias="bob-01", target_seconds=2.4)
    s3 = script.Segment(id="seg-0003", render_key="r3", text="Third.", line_id=l3, alias="carol-01")
    _, take = _make_synthetic_take(root, [s1, s2, s3], [2.0, 2.0, 1.0])

    # target_seconds must not alter render_key
    rk_without = script.render_key(
        route="fixture:tone",
        model="fixture:tone",
        model_revision="",
        sample_rate=24000,
        lang="a",
        voice_spec="fixture",
        render_params={},
        style="",
        cues=(),
        text="First.",
    )
    rk_same = script.render_key(
        route="fixture:tone",
        model="fixture:tone",
        model_revision="",
        sample_rate=24000,
        lang="a",
        voice_spec="fixture",
        render_params={},
        style="",
        cues=(),
        text="First.",
        variant=0,
        seed=None,
    )
    assert rk_without == rk_same

    out_script = tmp_path / "from-script.wav"
    code, env = _run_cli(
        [
            "fit",
            take.id,
            "--root",
            str(root),
            "--from-script",
            "--split",
            "lines",
            "--engine",
            "atempo",
            "--out",
            str(out_script),
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code == 0
    assert env["ok"] is True
    res = env["result"]
    assert res["schema"] == "fari.fit/1"
    assert res["ok"] is True
    assert len(res["clips"]) == 3
    assert res["clips"][0]["status"] == "fitted"
    assert res["clips"][1]["status"] == "fitted"
    assert res["clips"][2]["status"] == "unchanged"
    # Sample offsets must be contiguous and match assembled file length
    assert res["clips"][0]["start_sample"] == 0
    assert res["clips"][1]["start_sample"] == res["clips"][0]["end_sample"]
    assert res["clips"][2]["start_sample"] == res["clips"][1]["end_sample"]
    split_dir = Path(res["clips_directory"])
    assert (split_dir / "clips.json").is_file()
    for clip in res["clips"]:
        clip_path = split_dir / clip["file"]
        assert clip_path.is_file()
        expected_s = (clip["end_sample"] - clip["start_sample"]) / SAMPLE_RATE
        assert abs(_wav_duration(clip_path) - expected_s) < 0.001

    # Overwrite refused without --force
    code_ow, env_ow = _run_cli(
        [
            "fit",
            take.id,
            "--root",
            str(root),
            "--from-script",
            "--out",
            str(out_script),
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_ow == 2
    assert env_ow["ok"] is False

    # --targets JSON map matching line_id, alias, and segment_id
    targets_json = tmp_path / "targets.json"
    targets_json.write_text(
        json.dumps({l1: 1.8, "bob-01": 1.6, "seg-0003": 1.2}),
        encoding="utf-8",
    )
    out_targets = tmp_path / "by-targets.wav"
    code_t, env_t = _run_cli(
        [
            "fit",
            take.id,
            "--root",
            str(root),
            "--targets",
            str(targets_json),
            "--engine",
            "atempo",
            "--out",
            str(out_targets),
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_t == 0
    assert env_t["result"]["ok"] is True
    assert abs(_wav_duration(out_targets) - 4.6) <= 0.12


# ---------------------------------------------------------------------------
# 2. Provider dubbing (adapters/elevenlabs.py + dubbing.py + fari dub)
# ---------------------------------------------------------------------------


class _FakeResp:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body


class _FakeHttpsClient:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    @contextmanager
    def request_stream(self, method: str, path: str, *, headers: dict[str, str], body: bytes | None = None, **kwargs):
        self.calls.append({"method": method, "path": path, "headers": dict(headers), "body": body})
        result = self._handler(method, path, headers, body)
        if isinstance(result, BaseException):
            raise result
        status, payload = result
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        yield HttpResponseHead(status=status, headers={}), _FakeResp(raw)

    def close(self) -> None:
        self.closed = True


def _elevenlabs_spec() -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route="elevenlabs:eleven-v4",
        adapter="elevenlabs",
        provider="elevenlabs",
        model="eleven_v4",
        base_url="https://api.elevenlabs.io/v1",
        auth_host="api.elevenlabs.io",
        env_vars=("ELEVENLABS_API_KEY",),
        sample_rate=24000,
        capabilities=("streaming", "multi_speaker_10", "audio_tags"),
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="retained",
            observed_on=date.today(),
            requires_paid_tier=True,
        ),
        free_tier_privacy=catalog.PrivacyClaims(
            training_claim="allowed",
            retention_claim="retained",
            observed_on=date.today(),
        ),
    )


def _elevenlabs_cred(tier: str = "paid") -> credentials.ResolvedCredential:
    return credentials.ResolvedCredential(
        provider="elevenlabs",
        secret="xi-test-secret",
        source="env:ELEVENLABS_API_KEY",
        fingerprint=credentials.fingerprint("xi-test-secret"),
        declared_tier=tier,
    )


def test_elevenlabs_dubbing_adapter_methods_and_zdr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _isolate_env(tmp_path, monkeypatch)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    def _handler(method: str, path: str, headers: dict[str, str], body: bytes | None):
        assert headers["xi-api-key"] == "xi-test-secret"
        if method == "POST" and path.startswith("/dubbing"):
            assert "multipart/form-data; boundary=" in headers["Content-Type"]
            assert body is not None
            assert b'name="target_lang"' in body and b"es" in body
            assert b'name="drop_background_audio"' in body and b"true" in body
            assert b'name="file"; filename="clip.mp4"' in body
            return 200, {"dubbing_id": "dub_abc123", "expected_duration_sec": 12.5}
        if method == "GET" and path == "/dubbing/dub_abc123":
            return 200, {"dubbing_id": "dub_abc123", "status": "dubbed", "target_languages": ["es"]}
        if method == "GET" and path == "/dubbing/dub_abc123/audio/es":
            return 200, b"ID3-FAKE-MP3-DATA"
        if method == "GET" and path == "/dubbing/dub_abc123/transcript/es?format_type=webvtt":
            return 200, b"WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHola\n"
        if method == "DELETE" and path == "/dubbing/dub_abc123":
            return 200, {"status": "ok"}
        raise AssertionError(f"unexpected {method} {path}")

    fake = _FakeHttpsClient(_handler)
    adapter = elevenlabs_adapter.ElevenLabsAdapter(
        _elevenlabs_spec(),
        _elevenlabs_cred(tier="zdr_enterprise"),
        zdr=True,
        client=fake,
        caps_path=tmp_path / "caps.json",
    )
    created = adapter.create_dubbing(
        file_path=media,
        target_lang="es",
        source_lang="en",
        num_speakers=2,
        start_time=1,
        end_time=10,
        drop_background_audio=True,
        name="demo",
    )
    assert created["dubbing_id"] == "dub_abc123"
    assert fake.calls[0]["path"] == "/dubbing?enable_logging=false"

    status = adapter.dubbing_status("dub_abc123")
    assert status["status"] == "dubbed"

    out_mp3 = tmp_path / "out.mp3"
    adapter.download_dubbed_audio("dub_abc123", "es", out_mp3)
    assert out_mp3.read_bytes() == b"ID3-FAKE-MP3-DATA"

    vtt = adapter.download_dubbed_transcript("dub_abc123", "es", fmt="webvtt")
    assert vtt.startswith("WEBVTT")

    deleted = adapter.delete_dubbing("dub_abc123")
    assert deleted["status"] == "ok"

    # Paid (non-ZDR enterprise) must omit enable_logging=false
    paid_fake = _FakeHttpsClient(_handler)
    paid_adapter = elevenlabs_adapter.ElevenLabsAdapter(
        _elevenlabs_spec(),
        _elevenlabs_cred(tier="paid"),
        zdr=False,
        client=paid_fake,
        caps_path=tmp_path / "caps2.json",
    )
    paid_adapter.create_dubbing(
        file_path=media,
        target_lang="es",
        drop_background_audio=True,
    )
    assert paid_fake.calls[0]["path"] == "/dubbing"


def test_elevenlabs_dubbing_error_classification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _isolate_env(tmp_path, monkeypatch)
    caps_path = tmp_path / "caps.json"

    def _perm_handler(method, path, headers, body):
        return MissingPermissionError(
            "missing dubbing permission",
            permission="dubbing_write",
            feature="dubbing",
        )

    adapter = elevenlabs_adapter.ElevenLabsAdapter(
        _elevenlabs_spec(),
        _elevenlabs_cred("paid"),
        zdr=False,
        client=_FakeHttpsClient(_perm_handler),
        caps_path=caps_path,
    )
    with pytest.raises(MissingPermissionError):
        adapter.create_dubbing(source_url="https://example.com/a.mp4", target_lang="fr")

    def _quota_handler(method, path, headers, body):
        return QuotaExhaustedError("quota exceeded")

    adapter_q = elevenlabs_adapter.ElevenLabsAdapter(
        _elevenlabs_spec(),
        _elevenlabs_cred("paid"),
        zdr=False,
        client=_FakeHttpsClient(_quota_handler),
        caps_path=caps_path,
    )
    with pytest.raises(QuotaExhaustedError):
        adapter_q.dubbing_status("dub_1")


def test_dubbing_orchestration_poll_failure_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    _isolate_env(tmp_path, monkeypatch)
    root = tmp_path / "proj"
    library.init_root(root)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "xi-test-key")

    spec = _elevenlabs_spec()
    cat = {spec.route: spec}
    cfg = deepcopy(config.DEFAULTS)
    cfg["routing"]["zdr"] = False
    cfg["keys"] = {"api.elevenlabs.io": {"tier": "paid", "key_fingerprint": credentials.fingerprint("xi-test-key")}}

    poll_states = ["dubbing", "dubbed"]

    def _poll_handler(method, path, headers, body):
        if method == "POST" and path == "/dubbing":
            return 200, {"dubbing_id": "dub_job1", "expected_duration_sec": 5.0}
        if method == "GET" and path == "/dubbing/dub_job1":
            st = poll_states.pop(0) if poll_states else "dubbed"
            return 200, {"dubbing_id": "dub_job1", "status": st, "target_languages": ["de"]}
        if method == "GET" and path == "/dubbing/dub_job1/audio/de":
            return 200, b"DUBBED-AUDIO"
        if method == "GET" and path == "/dubbing/dub_job1/transcript/de?format_type=srt":
            return 200, b"1\n00:00:00,000 --> 00:00:01,000\nHallo\n"
        if method == "DELETE" and path == "/dubbing/dub_job1":
            return 200, {"status": "deleted"}
        raise AssertionError(f"unexpected {method} {path}")

    fake = _FakeHttpsClient(_poll_handler)
    out_audio = tmp_path / "de.mp3"
    record = dubbing.submit_dub(
        cfg,
        root,
        source_url="https://example.com/in.mp4",
        target_lang="de",
        wait=True,
        poll_interval=0.01,
        timeout=5.0,
        out=out_audio,
        transcript="srt",
        route_catalog=cat,
        client=fake,
        sleep_fn=lambda _s: None,
        today=date.today(),
    )
    assert record["schema"] == "fari.dub/1"
    assert record["status"] == "dubbed"
    assert out_audio.read_bytes() == b"DUBBED-AUDIO"
    assert out_audio.with_suffix(".srt").read_text(encoding="utf-8").startswith("1\n")
    persisted = dubbing.read_dub_record(root, "dub_job1")
    assert persisted is not None and persisted["status"] == "dubbed"

    # Timeout path sets retryable=True
    clock_vals = iter([0.0, 0.0, 10.0])

    def _always_dubbing(method, path, headers, body):
        if method == "POST":
            return 200, {"dubbing_id": "dub_slow"}
        return 200, {"dubbing_id": "dub_slow", "status": "dubbing"}

    with pytest.raises(errors.FariError) as exc_to:
        dubbing.submit_dub(
            cfg,
            root,
            source_url="https://example.com/slow.mp4",
            target_lang="de",
            wait=True,
            poll_interval=0.01,
            timeout=5.0,
            route_catalog=cat,
            client=_FakeHttpsClient(_always_dubbing),
            sleep_fn=lambda _s: None,
            clock_fn=lambda: next(clock_vals),
            today=date.today(),
        )
    assert exc_to.value.code == errors.PROVIDER_FAILED
    assert exc_to.value.retryable is True

    # Failure state raises PROVIDER_FAILED and persists error
    def _fail_handler(method, path, headers, body):
        if method == "POST":
            return 200, {"dubbing_id": "dub_fail"}
        return 200, {"dubbing_id": "dub_fail", "status": "failed", "error": "unsupported codec"}

    with pytest.raises(errors.FariError) as exc_fail:
        dubbing.submit_dub(
            cfg,
            root,
            source_url="https://example.com/bad.mp4",
            target_lang="de",
            wait=True,
            poll_interval=0.01,
            timeout=5.0,
            route_catalog=cat,
            client=_FakeHttpsClient(_fail_handler),
            sleep_fn=lambda _s: None,
            today=date.today(),
        )
    assert exc_fail.value.code == errors.PROVIDER_FAILED
    assert "unsupported codec" in exc_fail.value.message

    # Privacy refusal with zdr=True on non-enterprise retained route
    cfg_zdr = deepcopy(config.DEFAULTS)
    cfg_zdr["routing"]["zdr"] = True
    cfg_zdr["keys"] = cfg["keys"]
    with pytest.raises(policy_exc_tuple()):
        dubbing.submit_dub(
            cfg_zdr,
            root,
            source_url="https://example.com/in.mp4",
            target_lang="de",
            route_catalog=cat,
            client=_FakeHttpsClient(_poll_handler),
            today=date.today(),
        )

    # Path traversal refused on dubbing_id
    with pytest.raises(errors.FariError):
        dubbing.validate_dubbing_id("../etc/passwd")

    # CLI wiring via monkeypatched PersistentHttpsClient and isolated config.toml
    fari_cfg_dir = tmp_path / "xdg_config" / "fari"
    fari_cfg_dir.mkdir(parents=True, exist_ok=True)
    fp = credentials.fingerprint("xi-test-key")
    (fari_cfg_dir / "config.toml").write_text(
        f'[keys."api.elevenlabs.io"]\ntier = "paid"\nkey_fingerprint = "{fp}"\n',
        encoding="utf-8",
    )
    poll_states.extend(["dubbed"])
    cli_fake = _FakeHttpsClient(_poll_handler)
    monkeypatch.setattr(
        elevenlabs_adapter,
        "PersistentHttpsClient",
        lambda *_a, **_kw: cli_fake,
    )
    monkeypatch.setattr(catalog, "load_catalog", lambda: cat)
    code_c, env_c = _run_cli(
        [
            "dub",
            "create",
            "--url",
            "https://example.com/in.mp4",
            "--target-lang",
            "de",
            "--no-zdr",
            "--route",
            "elevenlabs:eleven-v4",
            "--root",
            str(root),
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_c == 0, env_c
    assert env_c["result"]["dubbing_id"] == "dub_job1"

    code_s, env_s = _run_cli(
        ["dub", "status", "dub_job1", "--root", str(root), "--json"],
        capsys,
        monkeypatch,
    )
    assert code_s == 0, env_s
    assert env_s["result"]["status"] == "dubbed"

    dl_path = tmp_path / "cli-de.mp3"
    code_dl, env_dl = _run_cli(
        [
            "dub",
            "download",
            "dub_job1",
            "--lang",
            "de",
            "--out",
            str(dl_path),
            "--transcript",
            "srt",
            "--root",
            str(root),
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_dl == 0, env_dl
    assert dl_path.read_bytes() == b"DUBBED-AUDIO"
    assert env_dl["result"]["artifacts"]["transcript_format"] == "srt"

    code_del, env_del = _run_cli(
        ["dub", "delete", "dub_job1", "--root", str(root), "--json"],
        capsys,
        monkeypatch,
    )
    assert code_del == 0, env_del
    assert env_del["result"]["status"] == "deleted"


def policy_exc_tuple():
    from fari import policy

    return (policy.PolicyError,)


# ---------------------------------------------------------------------------
# 3. Per-line variations, seeds, fari-script/1 round-trip, and picks
# ---------------------------------------------------------------------------


def test_render_key_and_script_text_roundtrip():
    base = dict(
        route="elevenlabs:eleven-v4",
        model="eleven_v4",
        model_revision="v4",
        sample_rate=24000,
        lang="en",
        voice_spec="Sarah",
        render_params={"output": "pcm_24000"},
        style="calm",
        cues=(),
        text="Good evening.",
    )
    k0 = script.render_key(**base)
    assert script.render_key(**base, variant=0, seed=None) == k0
    assert script.render_key(**base, variant=1) != k0
    assert script.render_key(**base, variant=2) != script.render_key(**base, variant=1)
    assert script.render_key(**base, seed=123) != k0

    # Default Segment.to_dict omits target_seconds, variant, and variations.
    plain_seg = script.Segment(id="seg-0001", render_key=k0, text="Good evening.")
    plain_dict = plain_seg.to_dict()
    assert "target_seconds" not in plain_dict
    assert "variant" not in plain_dict
    assert "variations" not in plain_dict

    lid1 = ids.new_id("line")
    lid2 = ids.new_id("line")
    segs = [
        script.Segment(
            id="seg-0001",
            render_key=k0,
            text="Good evening.",
            speaker="Alice",
            style="warm",
            line_id=lid1,
            alias="alice-01",
            variant=2,
            target_seconds=3.2,
            variations=(script.LineVariation(variant=2, render_key="sha256:abc", audio_seconds=1.5, seed=77),),
        ),
        script.Segment(
            id="seg-0002",
            render_key=k0,
            text="Hello there.",
            speaker="Bob",
            line_id=lid2,
            alias="bob-01",
        ),
    ]
    txt = script_text.to_text(segs)
    assert f"@{segs[0].alias} #{lid1} variant=2 target=3.2s" in txt
    assert "variant=" not in txt.splitlines()[-2]
    assert "target=" not in txt.splitlines()[-2]

    parsed = script_text.from_text(txt)
    assert parsed[0].variant == 2
    assert parsed[0].target_seconds == pytest.approx(3.2)
    assert parsed[0].line_id == lid1
    assert parsed[1].variant == 0
    assert parsed[1].target_seconds is None

    # Parse error cases
    with pytest.raises(script_text.ScriptParseError):
        script_text.from_text("[Alice] variant=-1\nHello.\n")
    with pytest.raises(script_text.ScriptParseError):
        script_text.from_text("[Alice] target=0s\nHello.\n")
    with pytest.raises(script_text.ScriptParseError):
        script_text.from_text("[Alice] target=3s target=4s\nHello.\n")

    # ElevenLabsAdapter.build_request passes seed only when set
    adapter = elevenlabs_adapter.ElevenLabsAdapter(_elevenlabs_spec(), _elevenlabs_cred("paid"), zdr=False)
    s_no_seed = script.Segment(id="seg-0001", render_key="r", text="One.", speaker="Alice")
    s_two = script.Segment(id="seg-0002", render_key="r2", text="Two.", speaker="Bob")
    _, body_plain = adapter.build_request(SynthesisRequest(segments=(s_no_seed,), voice="Sarah", lang="en"))
    assert "seed" not in body_plain
    _, body_seed = adapter.build_request(SynthesisRequest(segments=(s_no_seed,), voice="Sarah", lang="en", seed=42))
    assert body_seed["seed"] == 42
    _, body_dlg = adapter.build_request(
        SynthesisRequest(segments=(s_no_seed, s_two), voice="Sarah", lang="en", seed=99)
    )
    assert body_dlg["seed"] == 99


def test_every_seed_has_its_own_fixture_tone():
    tone = FixtureAdapter("fixture:tone")
    takes = {tone._synthesize_pcm("Are you awake yet?", seed=7 + 12 * i) for i in range(20)}
    assert len(takes) == 20


def test_script_vary_and_pick_cache_hit_and_non_packing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    _isolate_env(tmp_path, monkeypatch)
    root = tmp_path / "proj"
    library.init_root(root)
    l1 = ids.new_id("line")
    l2 = ids.new_id("line")
    reading = library.create_reading(root, kind="speak", source="text", title_text="Scene")
    s0 = ids.new_id("script")
    sdir = reading.add_script(s0)
    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="Are you awake yet?",
            speaker="Alice",
            line_id=l1,
            alias="alice-01",
            group=1,
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="Barely, give me a minute.",
            speaker="Bob",
            line_id=l2,
            alias="bob-01",
            group=1,
        ),
    ]
    script.write_script(sdir / "script.json", segs)
    script.write_brief(
        sdir / "brief.json",
        script.DocumentBrief(
            narrator="Alice",
            cast=[script.CastMember(name="Alice"), script.CastMember(name="Bob")],
        ),
    )

    preview_dir = tmp_path / "previews"
    code_v, env_v = _run_cli(
        [
            "script",
            "vary",
            reading.id,
            "--root",
            str(root),
            "--line",
            l1,
            "--count",
            "2",
            "--out-dir",
            str(preview_dir),
            "--route",
            "fixture:tone",
            "--no-play",
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_v == 0
    v_res = env_v["result"]
    assert v_res["schema"] == "fari.variations/1"
    assert v_res["line_id"] == l1
    assert len(v_res["variations"]) == 2
    v1, v2 = v_res["variations"]
    assert v1["variant"] == 1 and v2["variant"] == 2
    assert v1["render_key"] != v2["render_key"]
    p1, p2 = Path(v1["path"]), Path(v2["path"])
    assert p1.is_file() and p2.is_file()
    assert p1.read_bytes() != p2.read_bytes()
    assert cache.get_audio(v1["cache_key"], SAMPLE_RATE) is not None
    assert cache.get_audio(v2["cache_key"], SAMPLE_RATE) is not None

    # Verify other line was untouched in new script revision
    updated_segs = script.read_script(reading.script_dir(v_res["script_id"]) / "script.json")
    assert len(updated_segs[0].variations) == 2
    assert updated_segs[1].variations == ()
    assert updated_segs[1].variant == 0

    # Incremental second vary continues numbering at variant=3
    code_v2, env_v2 = _run_cli(
        [
            "script",
            "vary",
            reading.id,
            "--root",
            str(root),
            "--line",
            "alice-01",
            "--count",
            "1",
            "--route",
            "fixture:tone",
            "--no-play",
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_v2 == 0
    assert env_v2["result"]["variations"][0]["variant"] == 3

    # Picking unrecorded variant fails with exit 2
    code_bad, env_bad = _run_cli(
        [
            "script",
            "pick",
            reading.id,
            "--root",
            str(root),
            "--line",
            "alice-01",
            "--variant",
            "99",
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_bad == 2
    assert env_bad["ok"] is False

    # Pick variant 2 and render immediately -> must hit cache for the picked line!
    code_p, env_p = _run_cli(
        [
            "script",
            "pick",
            reading.id,
            "--root",
            str(root),
            "--line",
            "alice-01",
            "--variant",
            "2",
            "--render",
            "--route",
            "fixture:tone",
            "--no-play",
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_p == 0, env_p
    p_res = env_p["result"]
    assert p_res["picked_variant"] == 2
    assert p_res["render_key"] == v2["render_key"]
    assert p_res["cached_segments"] >= 1
    picked_segs = script.read_script(reading.script_dir(p_res["script_id"]) / "script.json")
    assert picked_segs[0].variant == 2
    assert "variant=2" in script_text.to_text(picked_segs)

    # Picking 0 reverts cleanly to original
    code_r, env_r = _run_cli(
        [
            "script",
            "pick",
            reading.id,
            "--root",
            str(root),
            "--line",
            "seg-0001",
            "--variant",
            "0",
            "--json",
        ],
        capsys,
        monkeypatch,
    )
    assert code_r == 0
    assert env_r["result"]["picked_variant"] == 0
    reverted_segs = script.read_script(reading.script_dir(env_r["result"]["script_id"]) / "script.json")
    assert reverted_segs[0].variant == 0
