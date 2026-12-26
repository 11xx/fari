"""Tests for L5 content reuse: acoustic render keys, audio/prep caches, chunking, and CLI."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import threading
import time
import wave
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import (
    adapters,
    api,
    cache,
    catalog,
    cli,
    config,
    credentials,
    dialects,
    pipeline,
    policy,
    prep,
    protocol,
    script,
    synth,
    telemetry,
    usage,
)
from fari.adapters.contract import CancelToken
from fari.adapters.http_transport import HttpRequestError


class _RecordingPlayer:
    """Fake player capturing every PCM write and supporting scripted early stops."""

    def __init__(self, *, stop_after_writes: int | None = None, playhead: float = 1000.0) -> None:
        self.stopped = False
        self.playhead = playhead
        self.stop_after_writes = stop_after_writes
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.writes.append(data)
        if self.stop_after_writes is not None and len(self.writes) >= self.stop_after_writes:
            self.stopped = True

    def playhead_seconds(self) -> float:
        return self.playhead

    def close(self) -> None:
        return

    def wait(self) -> int:
        return 0


def _make_cloud_spec(
    route: str = "openrouter:cache-test",
    *,
    provider: str = "openrouter",
    sample_rate: int = 24000,
    chunk_chars: int = 40,
    first_chunk_chars: int = 40,
    max_chars: int = 4000,
    standard_price: float = 0.00001,
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="openai_speech",
        provider=provider,
        model=f"{provider}/cache-model",
        base_url="https://example.invalid/v1",
        auth_host="example.invalid",
        env_vars=("TEST_API_KEY",),
        sample_rate=sample_rate,
        max_chars=max_chars,
        chunk_chars=chunk_chars,
        first_chunk_chars=first_chunk_chars,
        chars_per_second=15.0,
        price_unit="per_char",
        standard_price=standard_price,
        price_observed_on=date(2026, 12, 18),
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
        default_voice="Kore",
        voices=("Kore", "Puck"),
    )


class _CountingFixtureAdapter(adapters.FixtureAdapter):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[str] = []

    @contextmanager
    def frames(self, request: adapters.SynthesisRequest, cancel: CancelToken | None = None):
        self.calls.append(request.text)
        with super().frames(request, cancel) as stream:
            yield stream


class _CountingCloudAdapter:
    """Thread-safe fake cloud adapter with optional delays, failures, or implausible audio."""

    def __init__(
        self,
        spec: catalog.RouteSpec,
        *,
        duration_seconds: float = 2.0,
        delays: dict[int, float] | None = None,
        fail_on_call: int | None = None,
        partial_before_fail: bool = False,
        cost_per_call: float = 0.005,
        amplitude_base: int = 400,
    ) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = spec.default_voice or "Kore"
        self.source = f"cloud:{spec.provider}"
        self.use_daemon = False
        self.on_retry = None
        self.duration_seconds = duration_seconds
        self.delays = dict(delays or {})
        self.fail_on_call = fail_on_call
        self.partial_before_fail = partial_before_fail
        self.cost_per_call = cost_per_call
        self.amplitude_base = amplitude_base
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._last_cost: float | None = None
        self.calls: list[str] = []

    @property
    def last_cost_usd(self) -> float | None:
        return getattr(self._tls, "last_cost_usd", self._last_cost)

    @last_cost_usd.setter
    def last_cost_usd(self, value: float | None) -> None:
        self._tls.last_cost_usd = value
        self._last_cost = value

    def identity(self) -> dict[str, Any]:
        return {
            "engine": self.spec.adapter,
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
        return {"output": self.spec.output, "style": ""}

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return

    @contextmanager
    def frames(self, request: adapters.SynthesisRequest, cancel: CancelToken | None = None):
        with self._lock:
            self.calls.append(request.text)
            call_num = len(self.calls)

        def _gen():
            delay = self.delays.get(call_num, 0.0)
            if delay > 0.0:
                time.sleep(delay)
            if self.fail_on_call == call_num:
                if self.partial_before_fail:
                    yield struct.pack("<h", 321) * (self.sample_rate // 4)
                raise HttpRequestError(503, "HTTP 503: upstream unavailable", retriable=True)
            samples = max(1, int(round(self.duration_seconds * self.sample_rate)))
            # Deterministic per-text amplitude so ordering is verifiable byte-for-byte.
            amp = self.amplitude_base + (sum(ord(ch) for ch in request.text) % 200)
            pcm = struct.pack("<h", amp) * samples
            self.last_cost_usd = self.cost_per_call
            step = self.sample_rate * protocol.SAMPLE_WIDTH // 5
            for off in range(0, len(pcm), step):
                if cancel is not None and cancel.is_cancelled:
                    break
                yield pcm[off : off + step]

        yield _gen()


# ---------------------------------------------------------------------------
# 1. Acoustic render keys
# ---------------------------------------------------------------------------


def test_render_key_version_and_acoustic_adapter_params():
    assert script.KEY_VERSION == "fari/render-key-2"

    loaded = catalog.load_catalog()
    cred_paid = credentials.ResolvedCredential(
        provider="openrouter",
        secret="sk-test-secret-value-1",
        source="env:TEST",
        fingerprint=credentials.fingerprint("sk-test-secret-value-1"),
        declared_tier="paid",
    )
    cred_free = credentials.ResolvedCredential(
        provider="openrouter",
        secret="sk-test-secret-value-2",
        source="authinfo",
        fingerprint=credentials.fingerprint("sk-test-secret-value-2"),
        declared_tier="free",
    )

    # OpenRouter (OpenAISpeechAdapter): zdr, provider, credentials, and tier excluded.
    or_spec = loaded["openrouter:gemini-3.8-flash-lite-tts"]
    or_zdr = adapters.OpenAISpeechAdapter(or_spec, cred_paid, zdr=True, voice="Kore", style="calm")
    or_nozdr = adapters.OpenAISpeechAdapter(or_spec, cred_free, zdr=False, voice="Kore", style="calm")
    assert or_zdr.render_params() == or_nozdr.render_params()
    for forbidden in ("provider", "zdr", "tier", "secret", "fingerprint", "pin", "enable_logging"):
        assert forbidden not in or_zdr.render_params()

    # OpenAI direct (OpenAISpeechAdapter)
    oa_spec = loaded["openai:gpt-4o-mini-tts"]
    oa_a = adapters.OpenAISpeechAdapter(oa_spec, cred_paid, zdr=True, voice="sage")
    oa_b = adapters.OpenAISpeechAdapter(oa_spec, cred_free, zdr=False, voice="sage")
    assert oa_a.render_params() == oa_b.render_params()
    assert "provider" not in oa_a.render_params()
    assert "zdr" not in oa_a.render_params()

    # Gemini direct (GeminiTTSAdapter)
    gm_spec = loaded["gemini:gemini-3.8-flash-tts"]
    gm_a = adapters.GeminiTTSAdapter(gm_spec, cred_paid, voice="Kore", style="steady")
    gm_b = adapters.GeminiTTSAdapter(gm_spec, cred_free, voice="Kore", style="steady")
    assert gm_a.render_params() == gm_b.render_params()
    assert "provider" not in gm_a.render_params()

    # ElevenLabs direct (ElevenLabsAdapter): zdr / logging / provider excluded; voice_settings kept.
    el_spec = loaded["elevenlabs:eleven-v4"]
    el_zdr = adapters.ElevenLabsAdapter(el_spec, cred_paid, zdr=True, voice="Sarah")
    el_nozdr = adapters.ElevenLabsAdapter(el_spec, cred_free, zdr=False, voice="Sarah")
    assert el_zdr.render_params() == el_nozdr.render_params()
    assert "provider" not in el_zdr.render_params()
    assert "zdr" not in el_zdr.render_params()
    el_vs = adapters.ElevenLabsAdapter(
        el_spec, cred_paid, zdr=True, voice="Sarah", voice_settings={"stability": 0.4}
    )
    assert el_vs.render_params() != el_zdr.render_params()

    # Local Kokoro and Fixture adapters expose only acoustic fields.
    fake_synth = synth.Synthesizer(
        voice=synth.Voice(voice="af_heart", speed=1.0, lang="a", device="cpu"),
        python=Path("/usr/bin/python3"),
        use_daemon=False,
    )
    kokoro = adapters.LocalKokoroAdapter(fake_synth)
    assert kokoro.render_params() == {"gen_speed": 1.0}
    fx = adapters.FixtureAdapter(route="fixture:tone", speed=1.0)
    assert fx.render_params() == {"gen_speed": 1.0, "chars_per_second": 15.0}

    # End-to-end key comparison: changing zdr or OpenRouter provider pin leaves render_key equal.
    base_key_a = script.render_key(
        route=or_spec.route,
        model=or_spec.model,
        model_revision=or_spec.model_revision,
        sample_rate=or_spec.sample_rate,
        lang="a",
        voice_spec="Kore",
        render_params=or_zdr.render_params(),
        style="calm",
        cues=(),
        text="The harbour was still.",
    )
    base_key_b = script.render_key(
        route=or_spec.route,
        model=or_spec.model,
        model_revision=or_spec.model_revision,
        sample_rate=or_spec.sample_rate,
        lang="a",
        voice_spec="Kore",
        render_params=or_nozdr.render_params(),
        style="calm",
        cues=(),
        text="The harbour was still.",
    )
    assert base_key_a == base_key_b


def test_render_key_sensitivity_and_whole_word_lexicon():
    base = dict(
        route="local:kokoro",
        model="kokoro",
        model_revision="v1.0",
        sample_rate=24000,
        lang="a",
        voice_spec="af_heart",
        render_params={"gen_speed": 1.0},
        style="measured",
        cues=(script.PointCue(at=5, cue="pause"),),
        text="Pneuma walked past the catalogue.",
    )
    k0 = script.render_key(**base)

    # Every acoustic input changes the key.
    assert script.render_key(**{**base, "voice_spec": "bf_emma"}) != k0
    assert script.render_key(**{**base, "style": "urgent"}) != k0
    assert script.render_key(**{**base, "cues": ()}) != k0
    assert script.render_key(**{**base, "text": "Pneuma walked past the harbour."}) != k0
    assert script.render_key(**{**base, "model": "kokoro-v2"}) != k0
    assert script.render_key(**{**base, "render_params": {"gen_speed": 1.15}}) != k0

    # Lexicon word absent from text (including substring "cat" inside "catalogue") leaves key equal.
    assert script.render_key(**base, lexicon={"Xyris": "ZYE-riss", "cat": "KAT"}) == k0

    # Lexicon word present (case-insensitive whole-word match) changes key.
    k_lex1 = script.render_key(**base, lexicon={"pneuma": "NOO-muh"})
    assert k_lex1 != k0

    # Editing an unrelated word leaves the key equal to k_lex1.
    k_lex1_plus_unrelated = script.render_key(
        **base,
        lexicon={"pneuma": "NOO-muh", "Oakhaven": "OAK-hay-ven"},
    )
    assert k_lex1_plus_unrelated == k_lex1

    # Editing the matching word's respelling changes the key.
    k_lex2 = script.render_key(**base, lexicon={"pneuma": "NYOO-muh"})
    assert k_lex2 != k_lex1


# ---------------------------------------------------------------------------
# 2. Segment audio cache (sequential + render window + keep + eviction)
# ---------------------------------------------------------------------------


def test_audio_cache_sequential_hit_receipt_manifest_mtime_and_voice_miss(monkeypatch):
    adapters_created: list[_CountingFixtureAdapter] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        sp = cfg["speech"]
        ad = _CountingFixtureAdapter(
            route=sp["route"],
            voice=str(sp["gen_voice"]),
            lang=str(sp["gen_lang"]),
            speed=float(sp["gen_speed"]),
        )
        adapters_created.append(ad)
        return ad

    monkeypatch.setattr(adapters, "resolve", _resolve)
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    players: list[_RecordingPlayer] = []
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: players.append(_RecordingPlayer()) or players[-1])

    text = "First harbour sentence for cache verification.\n\nSecond harbour sentence follows."
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:tone"
    cfg["speech"]["play"] = True
    cfg["speech"]["wait"] = False
    cfg["prep"]["first_chunk_chars"] = 50
    cfg["prep"]["chunk_chars"] = 50

    res1 = pipeline.speak(text, cfg)
    assert len(adapters_created[0].calls) == 2
    pcm1 = b"".join(players[0].writes)
    assert len(pcm1) > 0

    # Verify cached WAV files exist under $XDG_CACHE_HOME/fari/audio/<hex2>/<hex>.wav.
    wav_files = list(cache.audio_cache_dir().rglob("*.wav"))
    assert len(wav_files) == 2
    for wf_path in wav_files:
        assert len(wf_path.parent.name) == 2
        assert wf_path.stem.startswith(wf_path.parent.name)
        with wave.open(str(wf_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == protocol.SAMPLE_WIDTH
            assert wf.getframerate() == protocol.SAMPLE_RATE

    # Backdate mtime so we can verify the hit touches it.
    old_mtime = time.time() - 3600.0
    for wf_path in wav_files:
        os.utime(wf_path, (old_mtime, old_mtime))

    # Second identical reading hits cache: zero adapter calls, identical PCM & timeline,
    # zero-cost receipt, segments marked cached in take.json, and mtime touched.
    res2 = pipeline.speak(text, cfg)
    assert len(adapters_created[1].calls) == 0
    pcm2 = b"".join(players[1].writes)
    assert pcm2 == pcm1
    assert [(t.segment_id, t.render_key, t.start_sample, t.end_sample) for t in res2.timeline] == [
        (t.segment_id, t.render_key, t.start_sample, t.end_sample) for t in res1.timeline
    ]
    assert res2.run_path is not None
    take2 = json.loads((res2.run_path / "take.json").read_text(encoding="utf-8"))
    assert all(seg.get("cached") is True for seg in take2["segments"])
    assert len(take2["segments"]) == 2
    assert take2["usage"]["chars"] == 0
    assert take2["usage"]["synth_usd"] == 0.0

    receipts = [r for r in usage.read_all() if r["stage"] == "synth"]
    assert receipts[-1]["actual_units"]["chars"] == 0
    assert receipts[-1]["actual_usd"] == 0.0
    for wf_path in wav_files:
        assert wf_path.stat().st_mtime > old_mtime + 100.0

    # Changing voice misses the cache and invokes the adapter.
    cfg_other_voice = copy.deepcopy(cfg)
    cfg_other_voice["speech"]["gen_voice"] = "bf_emma"
    pipeline.speak(text, cfg_other_voice)
    assert len(adapters_created[2].calls) == 2

    # An audio cache write failure only adds a notice and never fails the reading.
    monkeypatch.setattr(
        cache,
        "put_audio",
        lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")),
    )
    res_err = pipeline.speak("Fresh uncached text hitting write error.", cfg)
    assert any("could not write audio cache" in n for n in res_err.notices)


def test_audio_cache_fixture_silence_and_keep_levels_and_disabled(monkeypatch):
    adapters_created: list[_CountingFixtureAdapter] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        sp = cfg["speech"]
        ad = _CountingFixtureAdapter(
            route=sp["route"],
            voice=str(sp["gen_voice"]),
            lang=str(sp["gen_lang"]),
            speed=float(sp["gen_speed"]),
        )
        adapters_created.append(ad)
        return ad

    monkeypatch.setattr(adapters, "resolve", _resolve)
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    # 1. fixture:silence writes nothing.
    cfg_sil = api.default_config()
    cfg_sil["speech"]["route"] = "fixture:silence"
    cfg_sil["speech"]["play"] = False
    pipeline.speak("Silence never caches.", cfg_sil)
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []

    # 2. keep = "text" writes nothing.
    text = "Keep level gating sentence."
    cfg_text = api.default_config()
    cfg_text["speech"]["route"] = "fixture:tone"
    cfg_text["speech"]["play"] = False
    cfg_text["library"]["keep"] = "text"
    pipeline.speak(text, cfg_text)
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []
    assert len(adapters_created[-1].calls) == 1

    # 3. keep = "nothing" writes nothing.
    cfg_nothing = copy.deepcopy(cfg_text)
    cfg_nothing["library"]["keep"] = "nothing"
    pipeline.speak(text, cfg_nothing)
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []
    assert len(adapters_created[-1].calls) == 1

    # 4. Populate cache with keep = "everything".
    cfg_all = copy.deepcopy(cfg_text)
    cfg_all["library"]["keep"] = "everything"
    pipeline.speak(text, cfg_all)
    assert len(list(cache.audio_cache_dir().rglob("*.wav"))) == 1
    assert len(adapters_created[-1].calls) == 1

    # 5. keep = "text" READS from the cache (0 adapter calls).
    pipeline.speak(text, cfg_text)
    assert len(adapters_created[-1].calls) == 0

    # 6. keep = "nothing" does NOT read from the cache (calls adapter).
    pipeline.speak(text, cfg_nothing)
    assert len(adapters_created[-1].calls) == 1

    # 7. [cache] enabled = false does not read or write.
    cfg_off = copy.deepcopy(cfg_all)
    cfg_off["cache"]["enabled"] = False
    pipeline.speak(text, cfg_off)
    assert len(adapters_created[-1].calls) == 1
    pipeline.speak("Disabled cache writes nothing.", cfg_off)
    assert len(list(cache.audio_cache_dir().rglob("*.wav"))) == 1


def test_audio_cache_never_writes_on_clip_stop_midstream_fallback_or_failure(monkeypatch):
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    # 1. Clip-truncated reading writes nothing.
    cfg_clip = api.default_config()
    cfg_clip["speech"]["route"] = "fixture:tone"
    cfg_clip["speech"]["play"] = False
    cfg_clip["speech"]["clip"] = "0.2s"
    pipeline.speak("A long enough sentence that takes well over one second to speak cleanly.", cfg_clip)
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []

    # 2. Stopped player writes nothing.
    stopper = _RecordingPlayer(stop_after_writes=1)
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: stopper)
    cfg_stop = api.default_config()
    cfg_stop["speech"]["route"] = "fixture:tone"
    cfg_stop["speech"]["play"] = True
    cfg_stop["speech"]["wait"] = False
    res_stop = pipeline.speak(
        "Another long sentence that will be stopped by the player right after the first write.",
        cfg_stop,
    )
    assert res_stop.stopped is True
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []

    # 3. Mid-stream fallback repeat writes nothing.
    cloud_spec = _make_cloud_spec(route="openrouter:midfail", chunk_chars=120, first_chunk_chars=120)
    routes = dict(catalog.load_catalog())
    routes[cloud_spec.route] = cloud_spec

    def _resolve_mid(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == cloud_spec.route:
            return _CountingCloudAdapter(cloud_spec, fail_on_call=1, partial_before_fail=True)
        return _CountingFixtureAdapter(route="fixture:tone")

    monkeypatch.setattr(adapters, "resolve", _resolve_mid)
    cfg_fb = api.default_config()
    cfg_fb["speech"]["route"] = cloud_spec.route
    cfg_fb["speech"]["fallback_route"] = "fixture:tone"
    cfg_fb["speech"]["local_fallback"] = False
    cfg_fb["speech"]["play"] = False
    cfg_fb["speech"]["max_in_flight"] = 1
    res_fb = pipeline.speak(
        "Sentence failing mid stream and repeating on fallback.",
        cfg_fb,
        today=date(2026, 12, 18),
        route_catalog=routes,
    )
    assert any("repeating on" in n for n in res_fb.notices)
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []

    # 4. Adapter failure writes nothing.
    monkeypatch.setattr(
        adapters,
        "resolve",
        lambda *a, **k: _CountingCloudAdapter(cloud_spec, fail_on_call=1, partial_before_fail=False),
    )
    cfg_fail = api.default_config()
    cfg_fail["speech"]["route"] = cloud_spec.route
    cfg_fail["speech"]["local_fallback"] = False
    cfg_fail["speech"]["play"] = False
    cfg_fail["speech"]["max_in_flight"] = 1
    with pytest.raises(HttpRequestError):
        pipeline.speak(
            "This request fails before any audio.",
            cfg_fail,
            today=date(2026, 12, 18),
            route_catalog=routes,
        )
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []

    # 5. Audio plausibility failure writes nothing.
    monkeypatch.setattr(
        adapters,
        "resolve",
        lambda *a, **k: _CountingCloudAdapter(cloud_spec, duration_seconds=0.05),
    )
    with pytest.raises(policy.PlausibilityError):
        pipeline.speak(
            "A long sentence whose synthesized audio is far too short to pass plausibility checks cleanly.",
            cfg_fail,
            today=date(2026, 12, 18),
            route_catalog=routes,
        )
    assert list(cache.audio_cache_dir().rglob("*.wav")) == []


def test_audio_cache_render_window_hit_and_mixed_ordering(monkeypatch):
    spec = _make_cloud_spec(chunk_chars=45, first_chunk_chars=45)
    routes = {spec.route: spec, "local:kokoro": catalog.load_catalog()["local:kokoro"]}
    text = "\n\n".join(
        [
            "Chunk one spoken through window cleanly.",
            "Chunk two spoken through window cleanly.",
            "Chunk three spoken through window cleanly.",
        ]
    )

    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))
    players: list[_RecordingPlayer] = []
    monkeypatch.setattr(
        pipeline.audio,
        "Player",
        lambda **kw: players.append(_RecordingPlayer()) or players[-1],
    )

    ad1 = _CountingCloudAdapter(spec, duration_seconds=2.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad1)
    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = True
    cfg["speech"]["wait"] = False
    cfg["speech"]["max_in_flight"] = 3
    cfg["speech"]["local_fallback"] = False

    res1 = pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert len(ad1.calls) == 3
    pcm1 = b"".join(players[0].writes)

    # Full window hit: zero adapter calls, zero cost, byte-identical PCM & timeline, cached=true.
    ad2 = _CountingCloudAdapter(spec, duration_seconds=2.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad2)
    res2 = pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert len(ad2.calls) == 0
    assert b"".join(players[1].writes) == pcm1
    assert [(t.segment_id, t.start_sample, t.end_sample) for t in res2.timeline] == [
        (t.segment_id, t.start_sample, t.end_sample) for t in res1.timeline
    ]
    assert res2.run_path is not None
    take2 = json.loads((res2.run_path / "take.json").read_text(encoding="utf-8"))
    assert all(seg.get("cached") is True for seg in take2["segments"])
    assert take2["usage"]["synth_usd"] == 0.0
    assert take2["usage"]["chars"] == 0
    synth_receipts = [r for r in usage.read_all() if r["stage"] == "synth"]
    assert synth_receipts[-1]["actual_units"]["chars"] == 0
    assert synth_receipts[-1]["actual_usd"] == 0.0

    # Mixed hit + miss in render window: delete chunk 1's cache entry and delay its synthesis;
    # chunk 2 & 3 hit immediately in ready_slots, yet head-of-line order stays identical to pcm1!
    seg1_key = cache.audio_cache_key(protocol.SAMPLE_RATE, [res1.segments[0].render_key])
    cache.audio_entry_path(seg1_key).unlink()
    ad3 = _CountingCloudAdapter(spec, duration_seconds=2.0, delays={1: 0.08})
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: ad3)
    res3 = pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert len(ad3.calls) == 1
    assert "Chunk one" in ad3.calls[0]
    assert b"".join(players[2].writes) == pcm1
    assert res3.run_path is not None
    take3 = json.loads((res3.run_path / "take.json").read_text(encoding="utf-8"))
    assert [bool(seg.get("cached")) for seg in take3["segments"]] == [False, True, True]


def test_audio_and_prep_cache_lru_eviction_to_ninety_percent():
    # Audio cache eviction: 5 WAV files of ~10,044 bytes each (~50,220 bytes total), cap 40,000 ->
    # trims oldest mtime entries down to <= 36,000 bytes (90% of 40,000).
    pcm_chunk = b"\x01\x00" * 5000  # 10,000 PCM bytes -> ~10,044 byte WAV
    keys = [cache.audio_cache_key(24000, [f"sha256:seg-{i}"]) for i in range(5)]
    base_time = time.time() - 500.0
    for idx, key in enumerate(keys):
        p = cache.put_audio(key, 24000, pcm_chunk, evict=False)
        assert p is not None
        t = base_time + idx * 10.0
        os.utime(p, (t, t))

    # Touch keys[0] via get_audio so it becomes newest and survives eviction!
    assert cache.get_audio(keys[0], 24000) == pcm_chunk

    cap = 40_000
    removed_count, _ = cache.evict_audio(max_bytes=cap)
    assert removed_count >= 2
    remaining = cache.cache_info()["audio"]
    assert remaining["bytes"] <= int(cap * 0.9)
    assert cache.audio_entry_path(keys[0]).exists()
    assert not cache.audio_entry_path(keys[1]).exists()

    # Prep cache eviction follows the exact same 90% LRU rule.
    pkeys = [
        cache.prep_cache_key(
            text=f"chunk {i}",
            should_unwrap=True,
            backend="openrouter",
            model="m",
            effort="lowest",
            entry_id="openrouter:m",
            expression="directed",
            dialect_name="plain",
            dialect_version=1,
            is_first=True,
            prompt_version=prep.PREP_PROMPT_VERSION,
        )
        for i in range(5)
    ]
    for idx, pkey in enumerate(pkeys):
        path = cache.put_prep(
            pkey,
            {"text": "x" * 900, "applied_backend": "openrouter", "model": "m", "prep_entry": "openrouter:m", "segments": []},
            evict=False,
        )
        t = base_time + idx * 10.0
        os.utime(path, (t, t))
    assert cache.get_prep(pkeys[0]) is not None
    prep_cap = 3500
    removed_p, _ = cache.evict_prep(max_bytes=prep_cap)
    assert removed_p >= 2
    assert cache.cache_info()["prep"]["bytes"] <= int(prep_cap * 0.9)
    assert cache.prep_entry_path(pkeys[0]).exists()
    assert not cache.prep_entry_path(pkeys[1]).exists()


# ---------------------------------------------------------------------------
# 3. Prep cache + dialect versions + prompt-template digest guard
# ---------------------------------------------------------------------------


def test_prep_prompt_template_digest_guard():
    """Fail if any prep prompt template string changes without bumping PREP_PROMPT_VERSION."""
    expected_digests = {
        1: "aa2f36c4b19b4589284b2059dd85b24de645d35f14be44d09ec98fea99b1d0ff",
        2: "d430e57dd2f5a0af3efe5dced25ed0277da60b008201407350c11da47375c085",
    }
    plain = dialects.load_dialect("plain")
    snapshot = {
        "INSTRUCTION": prep.INSTRUCTION,
        "TITLE_INSTRUCTION": prep.TITLE_INSTRUCTION,
        "JSON_SHAPE": prep.JSON_SHAPE,
        "HARNESS_SYSTEM_PROMPT": prep.HARNESS_SYSTEM_PROMPT,
        "EXPRESSIVE_BASE_INSTRUCTION": prep.EXPRESSIVE_BASE_INSTRUCTION,
        "TEXT_SCHEMA": prep.TEXT_SCHEMA,
        "EXPRESSIVE_GEMINI_SCHEMA": prep.EXPRESSIVE_GEMINI_SCHEMA,
        "EXPRESSIVE_CODEX_SCHEMA": prep.EXPRESSIVE_CODEX_SCHEMA,
        "expressive_instructions": {
            f"{expr}:{first}": prep.build_expressive_instruction(expr, plain, is_first=first)
            for expr in ("speakers", "directed")
            for first in (True, False)
        },
        "expressive_user_texts": {
            "excerpt": prep.build_expressive_user_text("SAMPLE", opening_excerpt="EXCERPT"),
            "brief": prep.build_expressive_user_text(
                "SAMPLE", brief_context=script.DocumentBrief(kind="prose")
            ),
            "plain": prep.build_expressive_user_text("SAMPLE"),
        },
    }
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    assert prep.PREP_PROMPT_VERSION in expected_digests, (
        f"Record the new prompt digest for PREP_PROMPT_VERSION={prep.PREP_PROMPT_VERSION}: {digest}"
    )
    assert digest == expected_digests[prep.PREP_PROMPT_VERSION], (
        "Prep prompt template changed without bumping PREP_PROMPT_VERSION! "
        f"Bump PREP_PROMPT_VERSION and update expected_digests with {digest}"
    )


def test_prep_cache_expressive_hit_telemetry_and_invalidation(monkeypatch):
    for name in ("elevenlabs", "gemini", "kokoro", "openai", "plain"):
        assert dialects.load_dialect(name).version == 1

    calls: list[str] = []

    def fake_openrouter(text, model, timeout, **kwargs):
        calls.append(text)
        if "First chapter" in text:
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "title": "Harbour Night",
                        "brief": {
                            "kind": "short fiction",
                            "register": "calm",
                            "narrator": "narrator",
                            "cast": [
                                {"name": "narrator", "voice_hint": ""},
                                {"name": "Mara", "voice_hint": "female, warm"},
                            ],
                            "lexicon": {"Oakhaven": "OAK-hay-ven"},
                        },
                        "segments": [
                            {
                                "speaker": "narrator",
                                "delivery": "",
                                "kind": "prose",
                                "text": "First chapter opens at Oakhaven.",
                                "cues": [],
                            },
                            {
                                "speaker": "Mara",
                                "delivery": "quiet, tense",
                                "kind": "dialogue",
                                "text": "Stay close.",
                                "cues": [],
                            },
                        ],
                    }
                )
            )
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {"cast": [], "lexicon": {}},
                    "segments": [
                        {
                            "speaker": "narrator",
                            "delivery": "",
                            "kind": "prose",
                            "text": "Second chapter continues the watch.",
                            "cues": [],
                        }
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    source_text = (
        "First chapter opens at Oakhaven. Stay close.\n\n"
        "Second chapter continues the watch."
    )
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["prep"].update(enabled=True, backend="openrouter", first_chunk_chars=50, chunk_chars=50)

    res1 = pipeline.speak(source_text, cfg)
    assert len(calls) == 2
    assert res1.brief is not None
    assert res1.brief.lexicon == {"Oakhaven": "OAK-hay-ven"}

    # Second identical expressive reading: zero backend calls, same script & brief,
    # zero prep receipts added, telemetry records prep stage as cached.
    prep_receipts_before = [r for r in usage.read_all() if r["stage"] == "prep"]
    res2 = pipeline.speak(source_text, cfg)
    assert len(calls) == 2
    assert [(s.speaker, s.style, s.text, s.cues) for s in res2.segments] == [
        (s.speaker, s.style, s.text, s.cues) for s in res1.segments
    ]
    assert res2.brief is not None
    assert res2.brief.to_dict() == res1.brief.to_dict()
    assert all(p.cached for p in res2.preparations)
    prep_receipts_after = [r for r in usage.read_all() if r["stage"] == "prep"]
    assert len(prep_receipts_after) == len(prep_receipts_before)

    events = [e for e in telemetry.read_events() if e.get("outcome") == "complete"]
    assert events[-1]["prep_backend"] == "cached"
    assert events[-1].get("prep_cached") is True

    # Provider pin and zdr changes do NOT invalidate prep cache.
    cfg_nozdr = copy.deepcopy(cfg)
    cfg_nozdr["routing"]["zdr"] = False
    cfg_nozdr["prep_entries"] = {
        "openrouter:deepseek/deepseek-v4.1-flash-1214": {
            "backend": "openrouter",
            "model": "deepseek/deepseek-v4.1-flash-1214",
            "effort": "lowest",
            "pin_tag": "modal/fast",
            "pin_state": "active",
        }
    }
    pipeline.speak(source_text, cfg_nozdr)
    assert len(calls) == 2

    # Key invalidation tests via prep.prepare directly:
    plain_v1 = dialects.load_dialect("plain")
    plain_v2 = replace(plain_v1, version=2)
    chunk = "First chapter opens at Oakhaven. Stay close."
    calls_before = len(calls)
    # 1. Hit on matching parameters (with cache_read=True).
    r_hit = prep.prepare(
        chunk,
        "openrouter",
        expression="directed",
        dialect=plain_v1,
        opening_excerpt=source_text[: prep.OPENING_EXCERPT_CHARS],
        is_first=True,
        cache_read=True,
        cache_write=True,
    )
    assert r_hit.cached is True
    assert len(calls) == calls_before

    # 2. Dialect version change misses.
    r_v2 = prep.prepare(
        chunk,
        "openrouter",
        expression="directed",
        dialect=plain_v2,
        opening_excerpt=source_text[: prep.OPENING_EXCERPT_CHARS],
        is_first=True,
        cache_read=True,
        cache_write=True,
    )
    assert r_v2.cached is False
    assert len(calls) == calls_before + 1

    # 3. Expression level change misses.
    r_sp = prep.prepare(
        chunk,
        "openrouter",
        expression="speakers",
        dialect=plain_v1,
        opening_excerpt=source_text[: prep.OPENING_EXCERPT_CHARS],
        is_first=True,
        cache_read=True,
        cache_write=True,
    )
    assert r_sp.cached is False
    assert len(calls) == calls_before + 2

    # 4. Entry id change misses.
    r_entry = prep.prepare(
        chunk,
        "openrouter",
        entry_id="openrouter:custom-entry",
        expression="directed",
        dialect=plain_v1,
        opening_excerpt=source_text[: prep.OPENING_EXCERPT_CHARS],
        is_first=True,
        cache_read=True,
        cache_write=True,
    )
    assert r_entry.cached is False
    assert len(calls) == calls_before + 3

    # 5. PREP_PROMPT_VERSION change misses.
    monkeypatch.setattr(prep, "PREP_PROMPT_VERSION", prep.PREP_PROMPT_VERSION + 1)
    r_pv = prep.prepare(
        chunk,
        "openrouter",
        expression="directed",
        dialect=plain_v1,
        opening_excerpt=source_text[: prep.OPENING_EXCERPT_CHARS],
        is_first=True,
        cache_read=True,
        cache_write=True,
    )
    assert r_pv.cached is False
    assert len(calls) == calls_before + 4


def test_prep_cache_skips_deterministic_fallback_degraded_and_keep_nothing(monkeypatch):
    # 1. Deterministic fallback on backend error is never cached.
    monkeypatch.setitem(
        prep.CORRECTORS,
        "groq",
        lambda t, m, o, **k: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    res_fb = prep.prepare("Fallback chunk.", "groq", "m", cache_read=True, cache_write=True)
    assert res_fb.applied_backend == "deterministic"
    assert list(cache.prep_cache_dir().rglob("*.json")) == []

    # 2. Degraded expressive output (word-preservation validation failure) is never cached.
    monkeypatch.setitem(
        prep.CORRECTORS,
        "groq",
        lambda t, m, o, **k: prep.PrepOutput(
            text=json.dumps(
                {
                    "segments": [
                        {
                            "speaker": "narrator",
                            "delivery": "",
                            "kind": "prose",
                            "text": "Completely fabricated replacement words.",
                            "cues": [],
                        }
                    ]
                }
            )
        ),
    )
    res_deg = prep.prepare(
        "The original harbour text must not be rewritten.",
        "groq",
        "m",
        expression="directed",
        dialect="plain",
        cache_read=True,
        cache_write=True,
    )
    assert res_deg.validation_notice is not None
    assert list(cache.prep_cache_dir().rglob("*.json")) == []

    # 3. keep = "text" writes and reads prep cache; keep = "nothing" neither writes nor reads.
    good_calls = 0

    def fake_good(text, model, timeout, **kwargs):
        nonlocal good_calls
        good_calls += 1
        return prep.PrepOutput(text="Cleaned cleanly.\n")

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_good)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "clean"
    cfg["prep"].update(enabled=True, backend="openrouter")

    cfg_nothing = copy.deepcopy(cfg)
    cfg_nothing["library"]["keep"] = "nothing"
    pipeline.speak("Keep nothing text.", cfg_nothing)
    assert good_calls == 1
    assert list(cache.prep_cache_dir().rglob("*.json")) == []

    cfg_text = copy.deepcopy(cfg)
    cfg_text["library"]["keep"] = "text"
    pipeline.speak("Keep text cacheable.", cfg_text)
    assert good_calls == 2
    assert len(list(cache.prep_cache_dir().rglob("*.json"))) == 1

    # Second keep="text" run hits prep cache.
    pipeline.speak("Keep text cacheable.", cfg_text)
    assert good_calls == 2

    # keep="nothing" does not read the cached prep entry.
    pipeline.speak("Keep text cacheable.", cfg_nothing)
    assert good_calls == 3


# ---------------------------------------------------------------------------
# 4. Route-independent prep chunking & segment splitting with rebased cues
# ---------------------------------------------------------------------------


def test_prep_chunking_independent_of_route_and_overlong_segment_split(monkeypatch):
    # Build a document long enough (~1,400 chars) that default prep (first=600, chunk=2400)
    # differs from a cloud route's route sizes (first=250, chunk=1000).
    paragraphs = [
        f"Paragraph {i:02d} has enough prose about the quiet northern harbour and its lantern towers."
        for i in range(1, 18)
    ]
    source_text = "\n\n".join(paragraphs)

    seen_local: list[str] = []
    seen_cloud: list[str] = []
    active_sink: list[str] = seen_local

    def fake_prep(text, model, timeout, **kwargs):
        active_sink.append(text)
        return prep.PrepOutput(text=text)

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_prep)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    cloud_spec = _make_cloud_spec(
        route="openrouter:small-chunks",
        chunk_chars=300,
        first_chunk_chars=150,
        max_chars=4000,
    )
    routes = dict(catalog.load_catalog())
    routes[cloud_spec.route] = cloud_spec

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == cloud_spec.route:
            return _CountingCloudAdapter(cloud_spec, duration_seconds=45.0)
        return _CountingFixtureAdapter(route="fixture:silence")

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg_local = api.default_config()
    cfg_local["cache"]["enabled"] = False
    cfg_local["speech"]["route"] = "fixture:silence"
    cfg_local["speech"]["play"] = False
    cfg_local["speech"]["expression"] = "clean"
    cfg_local["prep"].update(enabled=True, backend="openrouter")
    pipeline.speak(source_text, cfg_local, today=date(2026, 12, 18), route_catalog=routes)

    active_sink = seen_cloud
    cfg_cloud = copy.deepcopy(cfg_local)
    cfg_cloud["speech"]["route"] = cloud_spec.route
    cfg_cloud["speech"]["max_in_flight"] = 1
    cfg_cloud["routing"]["max_cost_usd"] = 1.0
    pipeline.speak(source_text, cfg_cloud, today=date(2026, 12, 18), route_catalog=routes)

    assert len(seen_local) >= 2
    assert seen_local == seen_cloud

    # With prep disabled, route-sized chunking stays active for cloud routes.
    cloud_no_prep_ad = _CountingCloudAdapter(cloud_spec, duration_seconds=12.0)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: cloud_no_prep_ad)
    cfg_noprep = copy.deepcopy(cfg_cloud)
    cfg_noprep["prep"]["enabled"] = False
    pipeline.speak(source_text, cfg_noprep, today=date(2026, 12, 18), route_catalog=routes)
    assert len(cloud_no_prep_ad.calls) > len(seen_cloud)


def test_split_text_with_cues_sentence_word_and_pipeline_integration(monkeypatch):
    # Direct unit test: sentence boundary split + cue rebasing.
    text = "First sentence here. Second sentence follows. Third sentence ends."
    cues = (
        script.PointCue(at=5, cue="sigh"),
        script.PointCue(at=20, cue="pause"),  # end of "First sentence here."
        script.PointCue(at=28, cue="laugh"),  # inside "Second sentence follows." (offset 7)
        script.PointCue(at=52, cue="gasp"),  # inside "Third sentence ends." (offset 6)
    )
    pieces = script.split_text_with_cues(text, cues, max_chars=26)
    assert [p for p, _ in pieces] == [
        "First sentence here.",
        "Second sentence follows.",
        "Third sentence ends.",
    ]
    assert pieces[0][1] == (script.PointCue(at=5, cue="sigh"), script.PointCue(at=20, cue="pause"))
    assert pieces[1][1] == (script.PointCue(at=7, cue="laugh"),)
    assert pieces[2][1] == (script.PointCue(at=6, cue="gasp"),)

    # Word boundary fallback when a single sentence exceeds max_chars.
    long_sentence = "alpha bravo charlie delta echo foxtrot"
    word_pieces = script.split_text_with_cues(
        long_sentence,
        (script.PointCue(at=20, cue="pause"),),  # right at "delta"
        max_chars=16,
    )
    assert all(len(p) <= 16 for p, _ in word_pieces)
    assert " ".join(p for p, _ in word_pieces) == long_sentence
    reconstructed_cues = [(p, cs) for p, cs in word_pieces if cs]
    assert len(reconstructed_cues) == 1
    piece_text, piece_cues = reconstructed_cues[0]
    assert piece_text[piece_cues[0].at :].startswith("delta")

    # End-to-end pipeline test: prep emits one segment longer than active route's max_chars;
    # synthesis splits it keeping speaker, delivery, and rebased cues.
    seg_text = "First sentence at the pier. Second sentence by the foghorn. Third sentence fades out."
    cue_in_second = seg_text.index("foghorn")

    def fake_prep(text, model, timeout, **kwargs):
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "title": "Pier Fog",
                    "brief": {
                        "kind": "drama",
                        "register": "low",
                        "narrator": "Mara",
                        "cast": [{"name": "Mara", "voice_hint": "female"}],
                        "lexicon": {},
                    },
                    "segments": [
                        {
                            "speaker": "Mara",
                            "delivery": "quiet, tense",
                            "kind": "dialogue",
                            "text": seg_text,
                            "cues": [
                                {"at": 5, "cue": "pause"},
                                {"at": cue_in_second, "cue": "pause"},
                            ],
                        }
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_prep)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    tiny_route = catalog.RouteSpec(
        route="local:kokoro",
        adapter="local_kokoro",
        provider="local",
        model="kokoro",
        sample_rate=24000,
        max_chars=36,
        chunk_chars=2400,
        first_chunk_chars=600,
        chars_per_second=15.0,
        price_unit="none",
        standard_price=0.0,
        price_observed_on=date(2026, 12, 18),
        privacy=catalog.PrivacyClaims("none", "zero", observed_on=date(2026, 12, 18)),
        default_voice="af_heart",
        voices=("af_heart",),
    )
    routes = dict(catalog.load_catalog())
    routes["local:kokoro"] = tiny_route

    class FakeKokoroAdapter:
        route = "local:kokoro"
        sample_rate = 24000
        source = "daemon"
        use_daemon = False

        def __init__(self):
            self.spec = tiny_route
            self.requests: list[adapters.SynthesisRequest] = []

        def identity(self):
            return {"engine": "kokoro", "model": "kokoro", "voice": "af_heart", "lang": "a", "gen_speed": 1.0}

        def privacy_claims(self):
            return {"training": "none", "retention": "zero"}

        def declared_tier(self):
            return "local"

        def cost_basis(self):
            return "local"

        def render_params(self):
            return {"gen_speed": 1.0}

        def ping(self):
            return True

        @contextmanager
        def frames(self, request, cancel=None):
            self.requests.append(request)
            yield iter([struct.pack("<h", 100) * 12000])

    fake_ad = FakeKokoroAdapter()
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: fake_ad)

    cfg = api.default_config()
    cfg["cache"]["enabled"] = False
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["prep"].update(enabled=True, backend="openrouter")

    res = pipeline.speak(seg_text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert len(res.segments) == 3
    assert all(len(s.text) <= 36 for s in res.segments)
    assert all(s.speaker == "Mara" for s in res.segments)
    assert all(s.style == "quiet, tense" for s in res.segments)
    assert res.segments[0].cues == (script.PointCue(at=5, cue="pause"),)
    second_piece = res.segments[1]
    assert second_piece.cues == (script.PointCue(at=second_piece.text.index("foghorn"), cue="pause"),)


def test_mid_reading_fallback_never_repreps_prepared_text(monkeypatch):
    prep_calls: list[str] = []

    def fake_prep(text, model, timeout, **kwargs):
        prep_calls.append(text)
        return prep.PrepOutput(text=text)

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_prep)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    primary_spec = _make_cloud_spec(route="openrouter:primary-fb", max_chars=200)
    fallback_spec = _make_cloud_spec(route="openrouter:narrow-fb", max_chars=45)
    routes = dict(catalog.load_catalog())
    routes[primary_spec.route] = primary_spec
    routes[fallback_spec.route] = fallback_spec

    primary_ad = _CountingCloudAdapter(primary_spec, fail_on_call=1, partial_before_fail=False)
    fallback_ad = _CountingCloudAdapter(fallback_spec, duration_seconds=2.5)

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == primary_spec.route:
            return primary_ad
        return fallback_ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    source_text = "First sentence here cleanly. Second sentence follows cleanly."
    cfg = api.default_config()
    cfg["cache"]["enabled"] = False
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["local_fallback"] = False
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 2
    cfg["speech"]["expression"] = "clean"
    cfg["prep"].update(enabled=True, backend="openrouter", first_chunk_chars=200, chunk_chars=200)

    res = pipeline.speak(source_text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    # Prep ran exactly once; fallback split the already-prepared text without re-prepping.
    assert len(prep_calls) == 1
    assert len(fallback_ad.calls) == 2
    assert all(len(s.text) <= 45 for s in res.segments)


# ---------------------------------------------------------------------------
# 5. CLI commands: fari cache info, fari cache clear, fari doctor
# ---------------------------------------------------------------------------


def test_cli_cache_info_clear_and_doctor(tmp_path, monkeypatch, capsys):
    # Populate both caches.
    akey = cache.audio_cache_key(24000, ["sha256:abc"])
    cache.put_audio(akey, 24000, b"\x02\x00" * 1200)
    pkey = cache.prep_cache_key(
        text="hello",
        should_unwrap=True,
        backend="openrouter",
        model="m",
        effort="lowest",
        entry_id="openrouter:m",
        expression="clean",
        dialect_name="",
        dialect_version=0,
        is_first=True,
        prompt_version=prep.PREP_PROMPT_VERSION,
    )
    cache.put_prep(
        pkey,
        {"text": "hello\n", "applied_backend": "openrouter", "model": "m", "prep_entry": "openrouter:m", "segments": []},
    )

    cfg = api.default_config()
    parser = cli.build_parser(tmp_path / "config.toml", cfg)

    # 1. `fari cache info --json`
    args_info = parser.parse_args(["cache", "info", "--json"])
    assert args_info.handler(args_info, cfg) == 0
    info = json.loads(capsys.readouterr().out)["result"]
    assert info["enabled"] is True
    assert info["audio"]["path"] == str(cache.audio_cache_dir())
    assert info["audio"]["entries"] == 1
    assert info["audio"]["bytes"] > 0
    assert info["audio"]["max_mb"] == 2048
    assert info["prep"]["path"] == str(cache.prep_cache_dir())
    assert info["prep"]["entries"] == 1
    assert info["prep"]["bytes"] > 0
    assert info["prep"]["max_mb"] == 256

    # 2. `fari cache info` (text form)
    args_info_txt = parser.parse_args(["cache", "info"])
    assert args_info_txt.handler(args_info_txt, cfg) == 0
    out_txt = capsys.readouterr().out
    assert "audio:" in out_txt and "cap 2048 MB" in out_txt
    assert "prep:" in out_txt and "cap 256 MB" in out_txt

    # 3. `fari doctor` prints both cache sizes.
    monkeypatch.setattr(cli.synth, "interpreter", lambda p: "/usr/bin/python3")
    monkeypatch.setattr(cli.runtime, "inspect", lambda interp, sp: {"python": "3.12"})
    monkeypatch.setattr(
        cli.credentials,
        "inspect_configured_keys",
        lambda *a, **k: ([], [], []),
    )
    args_doc = parser.parse_args(["doctor"])
    args_doc.config_path = tmp_path / "config.toml"
    cli.doctor(args_doc, cfg)
    doc_out = capsys.readouterr().out
    assert f"audio cache: {info['audio']['bytes']} bytes" in doc_out
    assert f"prep cache: {info['prep']['bytes']} bytes" in doc_out

    # 4. `fari cache clear --audio --json` clears only audio.
    args_clear_audio = parser.parse_args(["cache", "clear", "--audio", "--json"])
    assert args_clear_audio.handler(args_clear_audio, cfg) == 0
    clr_a = json.loads(capsys.readouterr().out)["result"]
    assert clr_a["audio"]["cleared"] is True
    assert clr_a["audio"]["removed_entries"] == 1
    assert clr_a["prep"]["cleared"] is False
    assert cache.cache_info()["audio"]["entries"] == 0
    assert cache.cache_info()["prep"]["entries"] == 1

    # 5. Re-populate audio, clear only --prep.
    cache.put_audio(akey, 24000, b"\x02\x00" * 1200)
    args_clear_prep = parser.parse_args(["cache", "clear", "--prep", "--json"])
    assert args_clear_prep.handler(args_clear_prep, cfg) == 0
    clr_p = json.loads(capsys.readouterr().out)["result"]
    assert clr_p["audio"]["cleared"] is False
    assert clr_p["prep"]["cleared"] is True
    assert clr_p["prep"]["removed_entries"] == 1
    assert cache.cache_info()["audio"]["entries"] == 1
    assert cache.cache_info()["prep"]["entries"] == 0

    # 6. Re-populate prep, `fari cache clear` with neither flag clears both.
    cache.put_prep(
        pkey,
        {"text": "hello\n", "applied_backend": "openrouter", "model": "m", "prep_entry": "openrouter:m", "segments": []},
    )
    args_clear_both = parser.parse_args(["cache", "clear", "--json"])
    assert args_clear_both.handler(args_clear_both, cfg) == 0
    clr_both = json.loads(capsys.readouterr().out)["result"]
    assert clr_both["audio"]["cleared"] is True
    assert clr_both["prep"]["cleared"] is True
    assert clr_both["removed_entries"] == 2
    assert cache.cache_info()["audio"]["entries"] == 0
    assert cache.cache_info()["prep"]["entries"] == 0
