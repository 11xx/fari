"""Tests for S4: speech fallback chain, resampling continuity, retry warmup, and visibility."""

from __future__ import annotations

import array
import http.server
import json
import math
import struct
import threading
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
    cli,
    config,
    credentials,
    library,
    pipeline,
    playback,
    policy,
    region,
    status as status_mod,
    telemetry,
    usage,
)
from fari.adapters.http_transport import HttpRequestError, QuotaExhaustedError, RateLimitError
from fari.adapters.openai_speech import OpenAISpeechAdapter
from fari.protocol import SAMPLE_WIDTH


def _make_cloud_spec(
    route: str,
    *,
    provider: str = "openrouter",
    sample_rate: int = 24000,
    price_unit: str = "per_char",
    standard_price: float = 0.00001,
    chunk_chars: int = 35,
    first_chunk_chars: int = 35,
    zdr: bool = True,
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
        price_unit=price_unit,
        standard_price=standard_price,
        price_observed_on=date(2026, 12, 18),
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero" if zdr else "limited",
            observed_on=date(2026, 12, 18),
        ),
        default_voice=default_voice,
        voices=voices,
    )


class _FakeAdapter:
    """Configurable test adapter supporting scripted failures, rates, costs, and voices."""

    def __init__(
        self,
        spec: catalog.RouteSpec,
        *,
        voice: str = "",
        source: str = "cloud:fake",
        is_local: bool = False,
        fail_on_calls: dict[int, BaseException] | None = None,
        cost_per_chunk: float | None = None,
        duration_seconds: float = 1.0,
        use_daemon: bool = False,
        secret: str | None = None,
    ) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = voice or spec.default_voice or "voice"
        self.source = source
        self.is_local = is_local
        self.use_daemon = use_daemon
        self.fail_on_calls = dict(fail_on_calls or {})
        self.cost_per_chunk = cost_per_chunk
        self.duration_seconds = duration_seconds
        self.calls: list[str] = []
        self.voices_seen: list[str] = []
        self.last_cost_usd: float | None = None
        self.pinged = threading.Event()
        self.closed = False
        self.on_retry = None
        if secret is not None:
            self.credential = credentials.ResolvedCredential(
                provider=spec.provider,
                secret=secret,
                source="env:TEST",
                fingerprint=credentials.fingerprint(secret),
                declared_tier="paid",
            )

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
        return "local" if self.is_local else "paid"

    def cost_basis(self) -> str:
        return "local" if self.is_local else "metered"

    def render_params(self) -> dict[str, Any]:
        return {}

    def ping(self) -> bool:
        self.pinged.set()
        return True

    def close(self) -> None:
        self.closed = True

    @contextmanager
    def frames(self, request, cancel=None):
        call_num = len(self.calls) + 1
        self.calls.append(request.text)
        self.voices_seen.append(request.voice)
        if call_num in self.fail_on_calls:
            raise self.fail_on_calls[call_num]
        self.last_cost_usd = self.cost_per_chunk
        samples = max(1, int(round(self.duration_seconds * self.sample_rate)))
        pcm = struct.pack("<h", 1000) * samples
        # Yield in two uneven slices to exercise streaming frame handling.
        split = (len(pcm) // 3) & ~1
        yield iter([pcm[:split], pcm[split:]])


def _local_spec() -> catalog.RouteSpec:
    return catalog.load_catalog()["local:kokoro"]


def _three_chunk_text() -> str:
    return (
        "First paragraph spoken cleanly here.\n\n"
        "Second paragraph spoken cleanly here.\n\n"
        "Third paragraph spoken cleanly here."
    )


def test_config_layers_cli_and_region_plumbing(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[speech]\nfallback_route = "gemini:gemini-3.8-flash-lite-tts"\nlocal_fallback = false\n',
        encoding="utf-8",
    )
    settings_path = tmp_path / "settings.toml"
    loaded, _ = config.load(cfg_path, {"FARI_SETTINGS": str(settings_path)})
    assert loaded["speech"]["fallback_route"] == "gemini:gemini-3.8-flash-lite-tts"
    assert loaded["speech"]["local_fallback"] is False

    # settings.toml overrides config.toml
    config.set_setting(
        "speech.fallback_route", "openai:gpt-4o-mini-tts", path=settings_path, environ={}
    )
    config.set_setting("speech.local_fallback", "true", path=settings_path, environ={})
    loaded_s, _ = config.load(cfg_path, {"FARI_SETTINGS": str(settings_path)})
    assert loaded_s["speech"]["fallback_route"] == "openai:gpt-4o-mini-tts"
    assert loaded_s["speech"]["local_fallback"] is True

    # Environment overrides settings.toml
    loaded_env, _ = config.load(
        cfg_path,
        {
            "FARI_SETTINGS": str(settings_path),
            "FARI_SPEECH_FALLBACK_ROUTE": "openrouter:kokoro-82m",
            "FARI_SPEECH_LOCAL_FALLBACK": "0",
        },
    )
    assert loaded_env["speech"]["fallback_route"] == "openrouter:kokoro-82m"
    assert loaded_env["speech"]["local_fallback"] is False

    # CLI flags override everything for speak and config explain
    parser = cli.build_parser(cfg_path, loaded_env)
    args = parser.parse_args(
        [
            "speak",
            "--fallback-route",
            "gemini:gemini-3.8-flash-tts",
            "--no-local-fallback",
            "hello",
        ]
    )
    cli.apply_overrides(loaded_env, args)
    assert loaded_env["speech"]["fallback_route"] == "gemini:gemini-3.8-flash-tts"
    assert loaded_env["speech"]["local_fallback"] is False

    explain = config.explain(
        cfg_path,
        {"FARI_SETTINGS": str(settings_path)},
        cli_overrides=cli._collect_cli_overrides(loaded_s, args),
    )
    assert explain["values"]["speech.fallback_route"]["origin"] == "cli"
    assert explain["values"]["speech.fallback_route"]["value"] == "gemini:gemini-3.8-flash-tts"
    assert explain["values"]["speech.fallback_route"]["config_value"] == "gemini:gemini-3.8-flash-lite-tts"
    assert explain["values"]["speech.local_fallback"]["origin"] == "cli"
    assert explain["values"]["speech.local_fallback"]["value"] is False

    # Region subcommands accept --fallback-route and --no-local-fallback
    reg_args = parser.parse_args(
        [
            "region",
            "single",
            "--geometry",
            "0,0 10x10",
            "--route",
            "openrouter:kokoro-82m",
            "--fallback-route",
            "gemini:gemini-3.8-flash-lite-tts",
            "--no-local-fallback",
        ]
    )
    reg_cfg = api.default_config()
    cli.apply_overrides(reg_cfg, reg_args)
    reg_cfg["region"]["route"] = reg_args.region_route
    reg_speech = region.build_region_speech_config(reg_cfg)
    assert reg_speech["speech"]["route"] == "openrouter:kokoro-82m"
    assert reg_speech["speech"]["fallback_route"] == "gemini:gemini-3.8-flash-lite-tts"
    assert reg_speech["speech"]["local_fallback"] is False


def test_chunk2_network_error_falls_back_sticky_records_telemetry_and_manifest_and_resets_next_run(
    monkeypatch,
):
    primary_spec = _make_cloud_spec("openrouter:primary-test")
    fallback_spec = _make_cloud_spec("openrouter:fallback-test", default_voice="Puck")
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }

    run_adapters: list[tuple[_FakeAdapter, _FakeAdapter]] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            # First run fails on chunk 2; second run succeeds on all chunks.
            fail_map = {2: ConnectionError("connection reset")} if len(run_adapters) == 0 else {}
            ad = _FakeAdapter(primary_spec, fail_on_calls=fail_map, cost_per_chunk=0.005, secret="sk-primary-secret-123456")
            run_adapters.append((ad, None))  # type: ignore[arg-type]
            return ad
        if route == fallback_spec.route:
            ad = _FakeAdapter(fallback_spec, cost_per_chunk=0.004, secret="sk-fallback-secret-123456")
            run_adapters[-1] = (run_adapters[-1][0], ad)
            return ad
        raise AssertionError(f"unexpected route {route}")

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 1

    status_events: list[dict[str, Any]] = []
    emitter = status_mod.StatusEmitter(sink=status_events.append)
    result = pipeline.speak(
        _three_chunk_text(),
        cfg,
        today=date(2026, 12, 18),
        route_catalog=routes,
        status=emitter,
    )

    primary_ad, fallback_ad = run_adapters[0]
    assert len(primary_ad.calls) == 2  # chunk 1 ok, chunk 2 failed; never called for chunk 3
    assert len(fallback_ad.calls) == 2  # sticky for chunk 2 and chunk 3
    assert [s.route for s in result.segments] == [
        primary_spec.route,
        fallback_spec.route,
        fallback_spec.route,
    ]
    assert any(
        f"Continuing on {fallback_spec.route}: network error" in n for n in result.notices
    )

    # Notice event emitted on the status channel
    notice_evs = [ev for ev in status_events if ev["event"] == "notice"]
    assert len(notice_evs) == 1
    assert notice_evs[0]["route"] == fallback_spec.route
    assert notice_evs[0]["from_route"] == primary_spec.route
    assert notice_evs[0]["chunk_index"] == 2
    assert f"Continuing on {fallback_spec.route}: network error" in notice_evs[0]["message"]

    # Telemetry has exactly one speech_fallback event with redacted fields
    events = telemetry.read_events()
    fb_events = [e for e in events if e.get("event") == "speech_fallback"]
    assert len(fb_events) == 1
    assert fb_events[0]["from"] == primary_spec.route
    assert fb_events[0]["to"] == fallback_spec.route
    assert fb_events[0]["reason"] == "network error"
    assert fb_events[0]["chunk_index"] == 2
    assert fb_events[0]["run_id"] is not None
    assert "fallback" in telemetry.format_event(fb_events[0])

    # Run record (take.json, script.json, timeline.jsonl) records route per segment
    assert result.run_path is not None
    take = library.Take.open_path(result.run_path)
    manifest = json.loads((result.run_path / "take.json").read_text(encoding="utf-8"))
    assert [seg["route"] for seg in manifest["segments"]] == [
        primary_spec.route,
        fallback_spec.route,
        fallback_spec.route,
    ]
    assert manifest["speech_fallbacks"] == [
        {
            "from": primary_spec.route,
            "to": fallback_spec.route,
            "reason": "network error",
            "chunk_index": 2,
        }
    ]
    assert take.script_path is not None
    script_data = json.loads(take.script_path.read_text(encoding="utf-8"))
    assert [seg["route"] for seg in script_data["segments"]] == [
        primary_spec.route,
        fallback_spec.route,
        fallback_spec.route,
    ]
    timeline_rows = [
        json.loads(line)
        for line in (result.run_path / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["route"] for row in timeline_rows] == [
        primary_spec.route,
        fallback_spec.route,
        fallback_spec.route,
    ]

    # Per-route usage receipts recorded accurately
    synth_receipts = [r for r in usage.read_all() if r["stage"] == "synth"]
    by_route = {r["route"]: r for r in synth_receipts}
    assert by_route[primary_spec.route]["actual_usd"] == pytest.approx(0.005)
    assert by_route[fallback_spec.route]["actual_usd"] == pytest.approx(0.008)

    # Next reading starts on the primary again (not sticky across readings)
    cfg["cache"]["enabled"] = False
    result2 = pipeline.speak(
        _three_chunk_text(),
        cfg,
        today=date(2026, 12, 18),
        route_catalog=routes,
    )
    primary_ad2, fallback_ad2 = run_adapters[1]
    assert len(primary_ad2.calls) == 3
    assert fallback_ad2 is None
    assert [s.route for s in result2.segments] == [primary_spec.route] * 3


@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (ConnectionError("reset"), "network error"),
        (TimeoutError("timed out"), "request timed out"),
        (HttpRequestError(503, "HTTP 503: unavailable", retriable=True), "provider error (HTTP 503)"),
        (RateLimitError("HTTP 429 rate limited"), "rate limited"),
        (QuotaExhaustedError("HTTP 429 quota exhausted"), "quota exhausted"),
        (HttpRequestError(401, "HTTP 401: bad key"), "rejected API key (HTTP 401)"),
        (HttpRequestError(403, "HTTP 403: forbidden"), "rejected API key (HTTP 403)"),
        (
            HttpRequestError(400, "HTTP 400: API key not valid. Please pass a valid API key."),
            "rejected API key (HTTP 400)",
        ),
        (HttpRequestError(404, "HTTP 404: model gone"), "provider route unavailable (HTTP 404)"),
    ],
)
def test_availability_errors_cascade_through_cloud_fallback_to_kokoro_and_respect_no_local_fallback(
    monkeypatch, exc, expected_reason
):
    primary_spec = _make_cloud_spec("openrouter:primary-err")
    fallback_spec = _make_cloud_spec("openrouter:fallback-err")
    local_spec = _local_spec()
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        local_spec.route: local_spec,
    }

    local_calls: list[str] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            return _FakeAdapter(primary_spec, fail_on_calls={1: exc})
        if route == fallback_spec.route:
            return _FakeAdapter(fallback_spec, fail_on_calls={1: TimeoutError("fallback timed out")})
        if route == local_spec.route:
            ad = _FakeAdapter(local_spec, source="daemon", is_local=True, use_daemon=True)
            local_calls_ref = local_calls

            orig_frames = ad.frames

            @contextmanager
            def _tracked(req, cancel=None):
                local_calls_ref.append(req.text)
                with orig_frames(req, cancel) as s:
                    yield s

            ad.frames = _tracked  # type: ignore[method-assign]
            return ad
        raise AssertionError(f"unexpected route {route}")

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False

    res = pipeline.speak("Hello fallback chain.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert len(local_calls) == 1
    assert [s.route for s in res.segments] == ["local:kokoro"]
    assert any(expected_reason in n for n in res.notices)
    assert any("Continuing on local:kokoro: request timed out" in n for n in res.notices)

    # With local_fallback = False, both cloud routes failing fails the run as today.
    local_calls.clear()
    cfg["speech"]["local_fallback"] = False
    with pytest.raises(TimeoutError, match="fallback timed out"):
        pipeline.speak("Hello fallback chain.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert local_calls == []


def test_http_400_does_not_trigger_fallback(monkeypatch):
    primary_spec = _make_cloud_spec("openrouter:bad-req")
    routes = {primary_spec.route: primary_spec, "local:kokoro": _local_spec()}
    seen: list[str] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        seen.append(cfg["speech"]["route"])
        return _FakeAdapter(primary_spec, fail_on_calls={1: HttpRequestError(400, "HTTP 400: bad voice")})

    monkeypatch.setattr(adapters, "resolve", _resolve)
    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False

    with pytest.raises(HttpRequestError, match="HTTP 400"):
        pipeline.speak("Hello world.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert seen == [primary_spec.route]


def test_policy_refusal_on_primary_never_falls_through(monkeypatch):
    non_zdr_spec = _make_cloud_spec("openrouter:non-zdr", zdr=False)
    fallback_spec = _make_cloud_spec("openrouter:zdr-ok", zdr=True)
    routes = {
        non_zdr_spec.route: non_zdr_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }
    resolved_routes: list[str] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        resolved_routes.append(route)
        return _FakeAdapter(routes[route])

    monkeypatch.setattr(adapters, "resolve", _resolve)

    # 1. Privacy/ZDR policy refusal on primary does not fall through.
    cfg = api.default_config()
    cfg["speech"]["route"] = non_zdr_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["routing"]["zdr"] = True

    with pytest.raises(policy.PolicyError, match="zero data retention"):
        pipeline.speak("Private text.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert resolved_routes == [non_zdr_spec.route]
    assert not any(e.get("event") == "speech_fallback" for e in telemetry.read_events())

    # 2. Cost preflight refusal on primary does not fall through.
    resolved_routes.clear()
    cfg2 = api.default_config()
    cfg2["speech"]["route"] = fallback_spec.route
    cfg2["speech"]["local_fallback"] = True
    cfg2["speech"]["play"] = False
    cfg2["routing"]["max_cost_usd"] = 0.000001
    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        pipeline.speak("A" * 500, cfg2, today=date(2026, 12, 18), route_catalog=routes)
    assert resolved_routes == [fallback_spec.route]


def test_cloud_fallback_failing_preflight_is_skipped_straight_to_kokoro(monkeypatch):
    primary_spec = _make_cloud_spec("openrouter:primary-zdr", zdr=True)
    bad_fb_spec = _make_cloud_spec("openrouter:fallback-non-zdr", zdr=False)
    local_spec = _local_spec()
    routes = {
        primary_spec.route: primary_spec,
        bad_fb_spec.route: bad_fb_spec,
        local_spec.route: local_spec,
    }
    fb_called = False

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        nonlocal fb_called
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            return _FakeAdapter(primary_spec, fail_on_calls={1: ConnectionError("down")})
        if route == bad_fb_spec.route:
            ad = _FakeAdapter(bad_fb_spec)

            @contextmanager
            def _never(req, cancel=None):
                nonlocal fb_called
                fb_called = True
                yield iter(())

            ad.frames = _never  # type: ignore[method-assign]
            return ad
        return _FakeAdapter(local_spec, source="daemon", is_local=True)

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = bad_fb_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["routing"]["zdr"] = True

    res = pipeline.speak("Hello ZDR check.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert not fb_called
    assert [s.route for s in res.segments] == ["local:kokoro"]
    fb_events = [e for e in telemetry.read_events() if e.get("event") == "speech_fallback"]
    assert len(fb_events) == 1
    assert fb_events[0]["from"] == primary_spec.route
    assert fb_events[0]["to"] == "local:kokoro"


def test_primary_missing_key_or_quota_at_preflight_starts_directly_on_fallback(monkeypatch):
    routes = catalog.load_catalog()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # 1. Missing OPENROUTER_API_KEY at preflight starts directly on fixture/local fallback.
    local_spec = _local_spec()
    local_ad = _FakeAdapter(local_spec, source="daemon", is_local=True)
    orig_resolve = adapters.resolve

    def _resolve_with_fake_kokoro(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == "local:kokoro":
            return local_ad
        return orig_resolve(cfg, kokoro_builder=kokoro_builder, route_catalog=route_catalog)

    monkeypatch.setattr(adapters, "resolve", _resolve_with_fake_kokoro)

    cfg = api.default_config()
    cfg["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False

    res = pipeline.speak("Start on fallback.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert [s.route for s in res.segments] == ["local:kokoro"]
    assert any("Continuing on local:kokoro: no API key configured" in n for n in res.notices)
    fb_events = [e for e in telemetry.read_events() if e.get("event") == "speech_fallback"]
    assert len(fb_events) == 1
    assert fb_events[0]["from"] == "openrouter:gemini-3.8-flash-lite-tts"
    assert fb_events[0]["to"] == "local:kokoro"
    assert fb_events[0]["chunk_index"] == 0

    # 2. Without local_fallback or fallback_route, missing key fails as today.
    cfg_no_fb = api.default_config()
    cfg_no_fb["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
    cfg_no_fb["speech"]["local_fallback"] = False
    cfg_no_fb["speech"]["play"] = False
    with pytest.raises(credentials.MissingCredentialError, match="no API key configured"):
        pipeline.speak("No fallback.", cfg_no_fb, today=date(2026, 12, 18), route_catalog=routes)

    # 3. Primary raising QuotaExhaustedError at preflight starts directly on fallback.
    def _resolve_quota(cfg, *, kokoro_builder=None, route_catalog=None):
        if cfg["speech"]["route"] == "openrouter:gemini-3.8-flash-lite-tts":
            raise QuotaExhaustedError("quota known exhausted")
        return _FakeAdapter(local_spec, source="daemon", is_local=True)

    monkeypatch.setattr(adapters, "resolve", _resolve_quota)
    res_q = pipeline.speak("Quota preflight.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert [s.route for s in res_q.segments] == ["local:kokoro"]
    assert any("Continuing on local:kokoro: quota exhausted" in n for n in res_q.notices)


def test_cost_ceiling_mid_reading_continues_on_kokoro_with_notice_and_stops_when_disabled(monkeypatch):
    primary_spec = _make_cloud_spec("openrouter:costly", standard_price=0.00001, chunk_chars=35, first_chunk_chars=35)
    cloud_fb_spec = _make_cloud_spec("openrouter:unused-cloud-fb")
    local_spec = _local_spec()
    routes = {
        primary_spec.route: primary_spec,
        cloud_fb_spec.route: cloud_fb_spec,
        local_spec.route: local_spec,
    }

    cloud_fb_called = False
    primary_ads: list[_FakeAdapter] = []
    local_ads: list[_FakeAdapter] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        nonlocal cloud_fb_called
        route = cfg["speech"]["route"]
        if route == primary_spec.route:
            ad = _FakeAdapter(primary_spec, cost_per_chunk=0.015)
            primary_ads.append(ad)
            return ad
        if route == cloud_fb_spec.route:
            cloud_fb_called = True
            return _FakeAdapter(cloud_fb_spec)
        ad = _FakeAdapter(local_spec, source="daemon", is_local=True)
        local_ads.append(ad)
        return ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    four_paras = "\n\n".join(
        f"Paragraph number {i} has several words to speak cleanly." for i in range(4)
    )
    cfg = api.default_config()
    cfg["cache"]["enabled"] = False
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = cloud_fb_spec.route
    cfg["speech"]["local_fallback"] = True
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 1
    # Allows 2 chunks ($0.030), blocks chunk 3 mid-reading.
    cfg["routing"]["max_cost_usd"] = 0.030

    res = pipeline.speak(four_paras, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert not cloud_fb_called  # Decision 3 goes straight to Kokoro, not another paid cloud route
    assert len(primary_ads[-1].calls) == 2
    assert len(local_ads[-1].calls) == 2
    assert len(res.segments) == 4
    assert [s.route for s in res.segments] == [
        primary_spec.route,
        primary_spec.route,
        "local:kokoro",
        "local:kokoro",
    ]
    assert "Paragraph number 2" in local_ads[-1].calls[0]
    assert "Paragraph number 3" in local_ads[-1].calls[1]
    assert any("Continuing on local:kokoro: cost ceiling reached" in n for n in res.notices)

    # Also verify streaming input (no lookahead path) continues on Kokoro cleanly.
    stream_res = pipeline.speak(
        iter([p + "\n\n" for p in four_paras.split("\n\n")]),
        cfg,
        today=date(2026, 12, 18),
        route_catalog=routes,
    )
    assert len(stream_res.segments) == 4
    assert stream_res.segments[0].route == primary_spec.route
    assert stream_res.segments[-1].route == "local:kokoro"

    # With local_fallback = False, keep today's behavior (raise CostLimitError).
    cfg["speech"]["local_fallback"] = False
    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        pipeline.speak(four_paras, cfg, today=date(2026, 12, 18), route_catalog=routes)


def test_pcm_resampler_streaming_and_rate_conversion_accuracy():
    # Generate 1.0s of 440 Hz sine wave at 16 kHz.
    src_rate = 16000
    dst_rate = 24000
    src_samples = [
        int(round(12000 * math.sin(2.0 * math.pi * 440.0 * i / src_rate)))
        for i in range(src_rate)
    ]
    raw = array.array("h", src_samples).tobytes()

    # Single-shot via PcmResampler
    r_one = playback.PcmResampler(src_rate, dst_rate)
    out_one = r_one.process(raw) + r_one.flush()
    assert len(out_one) == dst_rate * SAMPLE_WIDTH

    # Split into arbitrary chunks including odd byte boundaries: output must match byte-for-byte.
    r_stream = playback.PcmResampler(src_rate, dst_rate)
    pieces = []
    pos = 0
    step = 137  # odd byte size
    while pos < len(raw):
        pieces.append(r_stream.process(raw[pos : pos + step]))
        pos += step
    pieces.append(r_stream.flush())
    out_stream = b"".join(pieces)
    assert out_stream == out_one

    # Verify sine frequency is preserved (check zero-crossings ~880 per second).
    out_arr = array.array("h")
    out_arr.frombytes(out_stream)
    crossings = sum(
        1 for i in range(1, len(out_arr)) if (out_arr[i - 1] <= 0 < out_arr[i]) or (out_arr[i - 1] >= 0 > out_arr[i])
    )
    assert 875 <= crossings <= 885

    # Downsampling 44.1 kHz -> 24 kHz produces exact 1.0s output (24000 samples).
    r_down = playback.PcmResampler(44100, 24000)
    pcm_44k = b"\x10\x00" * 44100
    out_down = r_down.process(pcm_44k[:1001]) + r_down.process(pcm_44k[1001:]) + r_down.flush()
    assert len(out_down) == 24000 * SAMPLE_WIDTH


def test_fallback_at_different_sample_rate_resamples_frames_to_run_rate_and_uses_route_voice(
    monkeypatch,
):
    primary_spec = _make_cloud_spec(
        "openrouter:rate-24k",
        sample_rate=24000,
        default_voice="Kore",
        voices=("Kore", "Puck"),
    )
    fallback_spec = _make_cloud_spec(
        "openrouter:rate-16k",
        sample_rate=16000,
        default_voice="coral",
        voices=("coral", "sage"),
    )
    routes = {
        primary_spec.route: primary_spec,
        fallback_spec.route: fallback_spec,
        "local:kokoro": _local_spec(),
    }

    fallback_ad_holder: list[_FakeAdapter] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        spec = routes[route]
        voice = catalog.resolve_route_voice(spec, cfg["speech"])
        if route == primary_spec.route:
            return _FakeAdapter(spec, voice=voice, fail_on_calls={2: ConnectionError("drop")}, duration_seconds=1.0)
        ad = _FakeAdapter(spec, voice=voice, duration_seconds=1.0)
        fallback_ad_holder.append(ad)
        return ad

    monkeypatch.setattr(adapters, "resolve", _resolve)

    cfg = api.default_config()
    cfg["speech"]["route"] = primary_spec.route
    cfg["speech"]["fallback_route"] = fallback_spec.route
    cfg["speech"]["voices"] = {
        primary_spec.route: "Puck",
        fallback_spec.route: "sage",
    }
    cfg["speech"]["play"] = False
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))

    res = pipeline.speak(
        "First paragraph here.\n\nSecond paragraph here.",
        cfg,
        today=date(2026, 12, 18),
        route_catalog=routes,
    )
    # Voice resolution honored [speech.voices] per route.
    assert fallback_ad_holder[0].voices_seen == ["sage"]

    # Retained WAV is 24 kHz with 2.0s total (1.0s primary + 1.0s resampled 16 kHz fallback).
    assert res.run_path is not None
    with wave.open(str(res.run_path / "audio.wav"), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnframes() == 48000
    assert res.audio_seconds == pytest.approx(2.0, abs=0.01)
    assert len(res.timeline) == 2
    assert res.timeline[0].sample_rate == 24000
    assert res.timeline[1].sample_rate == 24000
    assert res.timeline[1].start_sample == 24000
    assert res.timeline[1].end_sample == 48000


def test_kokoro_daemon_warms_on_primary_first_retry(monkeypatch):
    attempts = {"count": 0}

    class RetryThenOkHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            attempts["count"] += 1
            if attempts["count"] == 1:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"transient overload"}}')
                return
            pcm = b"\x01\x00" * 24000
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RetryThenOkHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        orig = catalog.load_catalog()["openrouter:kokoro-82m"]
        local_cloud_spec = catalog.RouteSpec(**{**orig.__dict__, "base_url": base_url})
        local_spec = _local_spec()
        routes = {local_cloud_spec.route: local_cloud_spec, local_spec.route: local_spec}
        kokoro_fake = _FakeAdapter(local_spec, source="daemon", is_local=True, use_daemon=True)
        cred = credentials.ResolvedCredential(
            provider="openrouter",
            secret="sk-or-retry-test",
            source="env:OPENROUTER_API_KEY",
            fingerprint=credentials.fingerprint("sk-or-retry-test"),
            declared_tier="paid",
        )

        def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
            if cfg["speech"]["route"] == "local:kokoro":
                return kokoro_fake
            return OpenAISpeechAdapter(
                local_cloud_spec,
                cred,
                zdr=True,
                zdr_fetcher=lambda *a, **k: {"data": [{"model_id": local_cloud_spec.model}]},
            )

        monkeypatch.setattr(adapters, "resolve", _resolve)
        monkeypatch.setattr("fari.adapters.http_transport._sleep_cancellable", lambda *a, **k: None)

        cfg = api.default_config()
        cfg["speech"]["route"] = local_cloud_spec.route
        cfg["speech"]["local_fallback"] = True
        cfg["speech"]["play"] = False
        cfg["daemon"]["enabled"] = True
        cfg["daemon"]["idle_timeout"] = 60.0

        res = pipeline.speak("Retry triggers warmup.", cfg, today=date(2026, 12, 18), route_catalog=routes)
        assert attempts["count"] == 2
        assert [s.route for s in res.segments] == [local_cloud_spec.route]
        assert kokoro_fake.pinged.wait(timeout=2.0)
    finally:
        server.shutdown()


def test_local_primary_never_falls_back_to_cloud(monkeypatch):
    cloud_spec = _make_cloud_spec("openrouter:never-called")
    local_spec = _local_spec()
    routes = {cloud_spec.route: cloud_spec, local_spec.route: local_spec}
    seen: list[str] = []

    def _resolve(cfg, *, kokoro_builder=None, route_catalog=None):
        route = cfg["speech"]["route"]
        seen.append(route)
        if route == "local:kokoro":
            return _FakeAdapter(local_spec, is_local=True, fail_on_calls={1: OSError("daemon socket error")})
        return _FakeAdapter(cloud_spec)

    monkeypatch.setattr(adapters, "resolve", _resolve)
    cfg = api.default_config()
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["fallback_route"] = cloud_spec.route
    cfg["speech"]["play"] = False

    with pytest.raises(OSError, match="daemon socket error"):
        pipeline.speak("Keep local private.", cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert seen == ["local:kokoro"]
